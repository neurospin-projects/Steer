# EXP42 stage A: FactorCL audit, STEER comparison and numerical equivalence (2026-12-21)

**Sources:**
- official repository `pliang279/FactorCL` (commit `0f9f740`, read-only clone): `critic_objectives.py`, `multibench_model.py`, `synthetic_model.py`, `Synthetic/synthetic_example.ipynb`, `Multibench/multibench_example.ipynb`;
- paper arXiv:2306.05268;
- our code: `pareto_ssl/factorcl.py`, `steer_v2/exp08_steer_preference/train.py`, `steer_v2/exp40_fast_club/fast40.py`, `pareto_ssl/benchmark.py` (V1 image methods), `pareto_ssl/multibench/benchmark_multibench.py` (V1 MultiBench FactorCL).

## 1. How FactorCL learns shared and unique information (Q1)

FactorCL factorises task-relevant information into a shared part S and unique parts U1 and U2. In the self-supervised version (FactorCL-SSL), the unknown task Y is replaced by augmentations X′ (the "optimal multiview" assumption), so information "relevant to Y" becomes information shared with an augmented view.

```
S  = I(X1; X2) − I(X1; X2 | X1′, X2′)
U1 = I(X1; X1′) − [ I(X1; X2) − I(X1; X2 | X1′, X2′) ]
U2 = I(X2; X2′) − [ I(X1; X2) − I(X1; X2 | X1′, X2′) ]
```

Each mutual-information (MI) term is estimated with a learned critic:
- **MI maximised:** an NCE lower bound with a concat-MLP critic, `InfoNCECritic.forward = −lower_bound`.
- **MI minimised:** an upper bound, NCE-CLUB, using `CLUBInfoNCECritic.forward = mean T0 − mean T1`.

The code (`FactorCLSSL.forward`, `multibench_model.py`) minimises the **sum of six terms**, each on its **own dedicated projection head pair**:

| term | estimator | inputs | sign in the loss |
|---|---|---|---|
| I(X1; X2) | InfoNCE critic `infonce_x1x2` | heads `linears_infonce_x1x2[0](h1)`, `[1](h2)` | maximised |
| I(X1; X2) | NCE-CLUB critic `club_x1x2` | heads `linears_club_x1x2[0](h1)`, `[1](h2)` | **minimised, cross-modal** |
| I(X1; X1′) | InfoNCE `infonce_x1y` | one head on h1 and h1′ (shared weights) | maximised |
| I(X2; X2′) | InfoNCE `infonce_x2y` | one head on h2 and h2′ | maximised |
| I(X1; X2 \| X1′, X2′) | InfoNCE `infonce_x1x2_cond` | `[head(h1), head(h1′)]` vs `[head(h2), head(h2′)]` (concatenated) | maximised |
| I(X1; X2 \| X1′, X2′) | NCE-CLUB `club_x1x2_cond` | `[head(h1), head(h1′)]` vs `[head(h2), head(h2′)]` | minimised |

- **Representation:** `get_embedding` concatenates the **five** heads of each modality (infonce_x1x2, club_x1x2, infonce_x1y, infonce_x1x2_cond, club_x1x2_cond), unnormalised. 10 heads in total.
- **Why dedicated heads:** maximised and minimised MI terms act on different head pairs, so a CLUB penalty never directly fights an InfoNCE term on the same vector. The terms interact **only through the shared backbone**.
- **Architecture:**

```
X1 ─ backbone_1 ─ h1 ─┬─ head_infonce_x1x2 ─┐ InfoNCE(·,·) max          (critic: concat MLP, trained WITH the encoder)
                       ├─ head_club_x1x2 ────┤ NCE-CLUB(·,·) min         (critic: concat MLP, trained SEPARATELY)
                       ├─ head_x1y (h1, h1′) ┘ InfoNCE(h1-head, h1′-head) max
                       ├─ head_infonce_cond ── [·(h1), ·(h1′)] InfoNCE max
                       └─ head_club_cond ───── [·(h1), ·(h1′)] NCE-CLUB min
X2 ─ backbone_2 ─ h2 ─ (mirror heads; X1′ / X2′ go through the same backbone and head)
embedding(X1) = concat of the 5 heads of h1 (unnormalised); the same for X2
```

**How CLUB acts on the encoder:**
- The NCE-CLUB value is minimised with respect to **both** modalities' CLUB heads and backbones. There is **no stop-gradient**: neither side is a frozen reference.
- The penalty is **not clamped** at 0.
- The critic parameters receive gradients from the encoder loss, but those are discarded: the critic optimiser zero-grads before its own step.

**How the critics are optimised:**
- The InfoNCE (maximisation) critics are ordinary parameters of the encoder optimiser.
- The two CLUB critics have their own Adam optimisers (lr 1e-4).
- After **each encoder step**, the code runs `num_club_iter` CLUB-critic steps on `learning_loss`, **recomputing the embeddings with the just-updated encoder** (`learning_loss` calls the backbones again).
- The official notebooks pass **`num_club_iter=1`** for both SUP and SSL. The library default in `synthetic_model.train_sup_model` is 5, but it is not used by the notebooks.
- In the synthetic notebook, each critic step draws a **fresh batch** (`dataset.sample_batch`). In MultiBench SSL it reuses the current batch.

## 2. Is the unique objective fundamentally different from STEER's?

**Yes.**

| | STEER | FactorCL-SSL |
|---|---|---|
| U_k | NT-Xent(u_k, u_k′) + β · λ_Uk · max(0, CLUB(u_k, sg r_k)) | its own head maximises I(X_k; X_k′) |
| dependence removed | u_k vs its *own* modality's shared head r_k, which is a frozen reference | I(X1; X2) on separate CLUB heads, cross-modal, gradients to both modalities |
| conditional terms | none | adds back the part of I(X1; X2) that is task-relevant: I(X1; X2 \| X1′, X2′) |
| where it acts | the same u vector the SSL objective trains | heads separate from the maximised ones |

FactorCL never penalises a representation against another head of the *same* modality.

STEER's existing "FactorCL" baselines are not FactorCL:
- **Exp30 `factorcl_heads` (Trifeature, V1 `pareto_ssl/benchmark.py`):** STEER's within-modal CLUB without preferences.
- **`pareto_ssl/multibench/benchmark_multibench.py`** contains a **faithful 6-loss FactorCLSSL** with an `--factorcl_official` recipe (Adam 1e-4, no decay, no clip, no scheduler, main-then-critic, unnormalised heads), MultiBench only. Stage D ports it to Trifeature AlexNet encoders.

## 3. Line-by-line comparison of the CLUB mechanism (§2)

| item | FactorCL (official SSL) | STEER V2 (Trifeature, exp29 / Exp40) | V1 `factorcl_heads` (Exp30) |
|---|---|---|---|
| critic class | `CLUBInfoNCECritic` | **identical code**: our `pareto_ssl/factorcl.py` differs only in CRLF line endings | identical |
| critic learning loss | −[mean T0 − (mean_i logsumexp_j T1 − log N)] | same | same |
| encoder penalty | CLUB = mean T0 − mean T1, **not clamped** | **max(0, CLUB)**, × β × λ_Uk (preference-weighted) | max(0, CLUB) × 0.5 |
| critic inputs | dedicated CLUB heads of **X1 and X2** (cross-modal); the conditional critic takes [h, h′] concatenations | (u_k, **sg r_k**): unique and shared heads of the **same** modality, the same heads as the SSL losses | (u_k, sg r_k) of the same modality |
| positives / negatives | the same sample i / all j ≠ i in the batch (N = batch) | the same sample at the same preference / **all 1,920 rows pooled over the 15 preferences** (cross-preference negatives) | batch 128 |
| critic architecture | concat MLP: Linear(A+B, 512) − ReLU − Linear(512, 512) − ReLU − Linear(512, 1); PyTorch default init | same | same |
| head normalisation | **none** (`mlp_head` = Linear − ReLU − Linear) | **L2-normalised** heads (unit sphere) | L2-normalised |
| temperature / score scale | none (the `temperature` kwarg is ignored by the critics) | critic: none. SSL losses use dot-product NT-Xent / InfoNCE with T = 0.1 | same |
| MI-maximisation estimator | concat-MLP InfoNCE critics | dot-product NT-Xent / cross InfoNCE (no critic) | dot product |
| critic optimiser / lr | Adam, **1e-4**, no weight decay, **no scheduler** | Adam, **3e-4**, no wd, **cosine** schedule | AdamW 3e-4, wd 1e-4, cosine |
| gradient clipping | none (encoder or critic) | none (Trifeature exp29 path) | 1.0 on both |
| critic steps per encoder step | 1 (notebooks) | 1 (V2.0); 5 in K / FK | 1 |
| update order | **encoder first, then critic** | **critic first, then encoder** | critic first, then encoder |
| critic inputs recomputed after the encoder update | **yes** (learning_loss re-runs the backbones) | no: the critic is fitted on the pre-update representations of the same batch, and the encoder is then optimised against that critic | no |
| detachment / freezing | critic step: grads into the encoder discarded (only critic optimisers step). Encoder step: critic grads discarded | critic step on detached inputs. Encoder step: the critic is not in the optimiser; **the target r_k is stop-gradient** | same as STEER |
| dedicated heads | yes: 10 heads; CLUB heads separate from InfoNCE heads | no: CLUB acts on the u_k / r_k heads that the SSL objectives also train | no |

## 4. Numerical equivalence (§3; `eq42.py`, identical tensors and critic parameters)

| comparison | strict fp32 | TF32 (H100 default) |
|---|---|---|
| ours (`pareto_ssl.factorcl`) vs official: loss, gradients wrt critic parameters and inputs | **0.0 (bit-exact)** | 0.0 |
| Exp40 fast decomposition vs official: pairwise scores | ≤ 6e-7 relative | ≤ 2e-5 |
| fast / blockwise learning loss: gradients wrt critic parameters, x, y | 3.7–5.2e-5 relative | 3e-4 – 4e-3 |
| fast CLUB penalty: gradients wrt critic parameters and x | 3.6–9.4e-5 | 7e-4 – 4e-3 |
| one Adam step (official lr 1e-4), official vs blockwise | parameters within 9e-5 (< lr; first-step sign effect on near-zero gradients) | within 2e-4 |

Our critic **is** FactorCL's critic, and the Exp40 optimisations preserve it to floating-point summation order. **No implementation error was found.**

All the differences above are **methodological, not numerical**. Six are the hypotheses to test:
1. cross-modal vs within-modal target;
2. stop-gradient reference vs two-sided penalty;
3. CLUB on dedicated heads vs on the SSL heads;
4. clamping;
5. critic-first on stale representations vs encoder-first with recomputed inputs;
6. cross-preference pooled negatives (P0).

## 5. Implications for stages B–C (hypotheses, not yet results)

- **H-order.** STEER fits the critic, then moves the encoder against it on the same batch. The critic therefore always lags one update behind the representation it scores. FactorCL refits right after the move. With 5 critic steps (K) the critic overfits the stale batch, and the encoder gradient against an overfitted critic is large and misdirected. This is consistent with Exp39's 150–5,000× CLUB / SSL ratio.
- **H-pool.** Pooled negatives across 15 preferences include the same sample at other preferences. The critic can discriminate pairs by preference instead of by semantic dependence. Tested by P0–P4.
- **H-target.** The within-modal target r_k carries modality-k-specific information. Penalising u_k against it can remove useful unique information. The cross-modal targets C1 / C2 remove only what the other modality can predict. Tested in stage C.
- **H-heads.** STEER puts CLUB on the SSL heads, so the penalty competes directly with NT-Xent on the same vector. FactorCL separates them.
- **H-clamp.** max(0, ·) zeroes the encoder gradient whenever the estimate is negative, so the penalty acts intermittently.
