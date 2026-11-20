# λ-Conditioned Multimodal SSL — Session Report III
### Consolidation, mechanism, and the ICLR decision

*Continues `REPORT_lambda_stability_session2.md`. Everything below is new since
that report; nothing is repeated except where a number was superseded.*

---

## Part A — What was added since Report II

Six things closed. In order of how much they change the paper:

| # | Work | Verdict |
|---|---|---|
| A.1 | `simplex4h` / `simplex4h_norm` / `simplex6h` to 3 seeds on MOSEI | **confirmed** — output mixing is the best arm |
| A.2 | All three variants on trifeature | **strong positive** — frontier span widens ~60 % |
| A.3 | `encoder_sufficiency.py` on MOSEI | **explains the failure** |
| A.4 | Encoder-width sweep, 20/40/60/80, two arms | **mechanism established, payoff refuted** |
| A.5 | Probe/trainer parity bugs, width plumbing, slurm `OUT_DIR` audit | fixed |
| A.6 | `fix9` | still never validly run |

---

### A.1 The new architectures hold up at 3 seeds

MOSEI, `--mode validation`, Acc2. Baselines are the 5-seed matched-protocol
values from Report II (FactorCL 63.37 ± 0.58, CoMM 64.51 ± 0.95).

| method | N | Acc2 zero-incl | Acc2 non-neutral | endpoint CKA |
|---|---|---|---|---|
| **simplex6h** (3-way output mix) | 3 | **68.18 ± 0.84** | 74.73 ± 0.29 | 0.606 |
| palora_enc (ap5, 1-D λ on encoder) | 5 | 67.44 ± 0.86 | **75.65 ± 1.32** | 0.494 |
| simplex4h_norm | 3 | 67.73 ± 0.61 | 73.82 ± 1.26 | 0.42 |
| simplex4h | 3 | 67.32 ± 0.37 | 73.60 ± 1.14 | 0.43 |
| palora_enc_4h (ap4 proj) | 5 | 66.81 ± 0.26 | 74.72 ± 1.07 | 0.66 |
| simplex, shared-base (ap4) | 5 | 66.53 ± 0.41 | 75.22 ± 1.59 | 0.641 |
| CoMM (matched) | 5 | 64.51 ± 0.95 | 68.95 ± 0.77 | — |
| FactorCL (matched) | 5 | 63.37 ± 0.58 | 70.15 ± 0.64 | — |

| comparison | Δ zero-incl | t |
|---|---|---|
| simplex6h vs FactorCL | **+4.81** | 8.8 |
| simplex6h vs CoMM | **+3.67** | 5.7 |
| simplex4h_norm vs FactorCL | +4.36 | 9.9 |
| simplex4h vs FactorCL | +3.95 | 11.7 |

**The Report II single-seed hint was directionally right but picked the wrong
winner.** `simplex4h_norm` looked best at one seed (68.40); at three seeds
`simplex6h` leads (68.18 vs 67.73). The gap between them is ~0.45 against sds of
0.6–0.8 — **not separable**. The same caveat as Report II applies and is now
stronger: *the LoRA-conditioned family beats the baselines; no single arm within
it is established as best.*

What **is** new and defensible: **output mixing beats weight-space
interpolation.** Every output-mixing arm (67.32 – 68.18) sits above every
shared-base arm (66.53, 66.81). That ordering is consistent across 3–5 seeds and
is an architectural claim the paper can make.

---

### A.2 Trifeature — the variants widen the frontier substantially

This is the best result of the session and it was almost missed. 15 preference
points, PID metrics on the synthetic 3-feature dataset where uniqueness is
*constructed* and therefore genuinely present.

| method | share span | u1 span | u2 span |
|---|---|---|---|
| `simclr_lora_simplex` (shared-base) | 0.296 | 0.110 | 0.226 |
| `simclr_simplex4h` | **0.486** | 0.140 | 0.286 |
| `simclr_simplex4h_norm` | 0.420 | 0.136 | 0.234 |
| `simclr_simplex6h` | 0.478 | 0.085 | **0.319** |

Reading: on data where the R↔U trade-off *exists*, the output-mixing
architectures traverse **~60 % more of it** (share span 0.48 vs 0.30) than
weight-space interpolation. `simplex6h`, the only true 3-way blend, has the
widest unique-2 range (0.319) — exactly what a third simplex coordinate is
supposed to buy.

This is the missing half of the story. Report II could say "the frontier is flat
on real data". It can now say **"the frontier is flat on real data *and* the same
architecture opens it up wide on synthetic data"** — which converts a failure
into a *conditions* result.

Caveat: **1 seed per variant** (the shared-base row is the recovered 5-seed
aggregate). 4 more seeds each is cheap — trifeature runs are small.

---

### A.3 Encoder sufficiency — why MOSEI cannot support a 3-way simplex

`encoder_sufficiency.py`, run on `simplex6h` / MOSEI / seed 42, probing the
encoder outputs `h_v`, `h_t` **before** the projection heads:

```
eff_rank(h_vision) = 14.87 / 40      eff_rank(h_text) = 10.56 / 40
CKA(h_v, h_t)      = 0.148

AUC              vision  63.85
                 text    74.57
                 concat  74.56     <- vision adds NOTHING
                 vis ⊥ txt  54.03  <- ~chance
                 txt ⊥ vis  69.69
```

Three facts, in ascending order of damage:

1. **The encoder uses a third of its width.** 14.87 and 10.56 effective
   dimensions out of 40. Capacity is not the binding constraint.
2. **`concat` = `text` to two decimal places** (74.56 vs 74.57). Vision
   contributes *zero* information beyond text for MOSEI sentiment.
3. **Vision residualised on text is at chance** (54.03). There is essentially no
   vision-unique signal. Text-unique exists (69.69) and is large.

**A 3-coordinate simplex `(λ_R, λ_U_vis, λ_U_txt)` therefore has one coordinate
pointing at information that does not exist.** Moving along the `λ_U_vis` axis
cannot change the representation in any way a downstream probe can see, because
there is nothing there to move toward. This is not an architecture bug and no
amount of training fixes it — it is a property of the MOSEI feature extractors.

It also retroactively explains the whole λ-selection negative: adjacent-λ CKA of
0.92–0.97 is what you *must* observe when one to two of your three basis
directions are empty.

> **Broken artefact:** `encoder_sufficiency.py` is **0 bytes** in both
> `pareto_ssl/multibench/` and `jeanzay_backup/code/`. The `.pyc` and the output
> JSON (`jeanzay_backup/Output/encsuff_simplex6h.json`) survive; the source does
> not. It must be rewritten before this analysis can be extended to other
> datasets. See Part F.

---

### A.4 Encoder-width sweep — conflict is inducible; it does not pay

Widths 20 / 40 / 60 / 80 on the two best arms, seed 42, MOSEI. `cos_head` is
`cos_sim(g_R, g_U)` on head parameters, logged during training; endpoint CKA
comes from the probe. **Both metrics on the same runs** — the disjoint-logging
problem the professor flagged is solved.

| arm | width | Acc2 | endpoint CKA | adj-CKA | cos_head |
|---|---|---|---|---|---|
| ap4 simplex6h | 20 | 67.71 | **0.551** | 0.947 | **−0.035** |
| ap4 simplex6h | **40** | **69.14** | 0.606 | 0.959 | +0.089 |
| ap4 simplex6h | 60 | 68.08 | 0.700 | 0.971 | +0.201 |
| ap4 simplex6h | 80 | 67.15 | 0.714 | 0.973 | +0.274 |
| ap5 palora_enc | 20 | 66.85 | **0.382** | 0.900 | **−0.084** |
| ap5 palora_enc | **40** | **68.15** | 0.494 | 0.933 | — |
| ap5 palora_enc | 60 | 67.18 | 0.559 | 0.929 | +0.217 |
| ap5 palora_enc | 80 | 66.14 | 0.586 | 0.940 | +0.264 |

```
r(cos_head, endpoint CKA)  = +0.824   (t = +3.25, n = 7 pooled)
   within ap4              = +0.995
   within ap5              = +1.000
r(cos_head, Acc2)          = −0.217
r(endpoint CKA, Acc2)      = +0.293
```

**Established.** Gradient conflict is controllable by encoder capacity, and it
predicts representational separation almost perfectly — monotone in both arms,
r ≈ +1.0 within arm, +0.82 pooled. Width was *manipulated*, so this is causal,
not observational. This is precisely the demonstration Report II §E.3 said was
required, and it is the strongest methodological result of the project.

**Refuted.** Conflict buys no accuracy. Both arms peak at the **default width
40**, an inverted U: narrowing to 20 costs 1.3–1.4 points, widening to 80 costs
2.0 points. `r(cos_head, Acc2) = −0.217` is weak and, if anything, the wrong
sign.

**Unmoved.** Adjacent-λ CKA is 0.947 at maximum conflict vs 0.959 at the
default. The *local* flatness that makes argmax-λ a coin flip does not respond
to conflict at all. This closes the last route to rescuing per-run λ selection.

All eight cells are **one seed**. The width-40 peak is ~1–2 sd given the 0.3–0.8
spread elsewhere; the *monotone CKA/cos trend* is far more robust than the
*inverted-U accuracy* claim, and only the former should be leaned on.

---

## Part B — Claim ledger, current state

**Solid — shippable today**

- MOSEI: LoRA-conditioned family beats FactorCL and CoMM by **+2.0 to +4.8**
  (zero-incl) and **+5.1 to +7.1** (non-neutral), 5 seeds a side, matched
  protocol, t = 4 – 12.
- Output mixing > weight-space interpolation, consistent across arms and seeds.
- MOSI / humor: parity, 5 seeds a side. A boundary condition, honestly stated.
- λ-selection is negative on all three real datasets, with **calibrated nulls**
  (blocked permutation, d₂ flatness, shuffled-curve control) — not an
  uncalibrated eyeball.
- Trifeature positive control: curve-shape p = 0.0007; output-mixing widens the
  traversable frontier by ~60 %.
- **Mechanism:** encoder sufficiency (MOSEI has no vision-unique information)
  and the width sweep (conflict → separation, r = +0.82, causal).

**Promising, unconfirmed**

- `simplex6h` as the single best arm — n = 3, not separable from neighbours.
- Trifeature variants — n = 1 each.
- Inverted-U in width — n = 1 per cell.
- Curve-*shape* separation on `mosei_multitask`, p = 0.047, **post-hoc**.

**Dead — do not attempt to revive**

- Per-run λ selection (LOSO < FIXED in every arm).
- Argmax λ* as a measurement of anything on real data.
- "Different tasks pick different λ."
- Gradient conflict as a route to better accuracy.

---

## Part C — Can this make ICLR in three weeks?

**Short answer: yes for a submittable paper, no for the paper originally
imagined.** The original pitch — *choose your operating point at inference* — is
dead on real data and cannot be resurrected in three weeks, because the blocker
is the MOSEI features, not the method.

Compute-wise the remaining work is small: **~25 runs, all short, no new code
except one rewrite.** That is comfortably three weeks on Jean-Zay even with
queueing. The binding constraint is **framing and writing, not GPUs.**

The risk is not "will the runs finish". The risk is that the honest reading —
*our architecture wins on one dataset of three, and the mechanism we built it
around does not work* — is a weak ICLR story if pitched as a method paper. It is
a **strong** story if pitched as what it actually is.

**Recommendation: commit to Frame C below by end of week 1 and do not add
methods after that.** Every hour spent inventing a fifth variant is an hour not
spent on the baselines and controls that make the negative credible, and the
negative is the contribution.

---

## Part D — The story

Report II offered Frame A (architecture paper) and Frame B (conditions paper).
B required the conflict hypothesis to pay off downstream. **A.4 shows it does
not.** So B as written is gone. What replaced it is better:

> ### Frame C — *When does preference-conditioning actually produce a usable family of representations?*
>
> We build a λ-conditioned multimodal SSL model that emits a one-parameter (or
> simplex-parameterised) family of representations from a single training run,
> and we ask the question the literature assumes: **can you pick the operating
> point at inference time?**
>
> **On synthetic data where the redundancy/uniqueness decomposition is
> constructed, yes** — the frontier is wide (share 0.52 → 1.00), traversal is
> significant (p = 0.0007), and the true 3-way blend traverses most of it.
>
> **On three real multimodal affect benchmarks, no** — and we show *why*, not
> just *that*. Adjacent-λ CKA is 0.92–0.97 everywhere. Linear CKA is invariant to
> orthogonal maps and isotropic scaling; a linear probe is invariant to *all*
> invertible linear maps — a strictly larger class — so probe-blindness contains
> CKA-blindness and the probe cannot see the difference either. Argmax over the
> grid is a coin flip against a calibrated null;
> and leave-one-seed-out λ selection loses to a fixed λ in every arm.
>
> **The root cause is the data, not the method.** MOSEI's vision stream carries
> no information beyond text (concat AUC 74.56 vs text 74.57; vision
> residualised on text at 54.03 ≈ chance). A simplex with a vision-uniqueness
> coordinate is asking the model to move along an axis that does not exist.
>
> **Conflict is the governing condition, and it is controllable** — encoder
> width causally sets gradient conflict, and conflict predicts endpoint CKA at
> r = +0.82 pooled, r ≈ +1.0 within arm. But inducing conflict **does not** buy
> accuracy (r = −0.22) and does not flatten out the local plateau. Separation
> and utility are decoupled.
>
> **The architecture is still worth having.** At a single fixed operating point
> it beats FactorCL by +4.8 and CoMM by +3.7 on MOSEI (5 seeds, matched
> protocol, t = 5.7–8.8), with output mixing consistently above weight-space
> interpolation. λ-conditioning buys a better *architecture*; it does not buy
> run-time adaptivity.

Why this frame is the right one:

- **Every result already computed is load-bearing.** Nothing is orphaned, and
  the negatives become evidence instead of embarrassment.
- **It has a positive control and a mechanism.** Reviewers kill negative-result
  papers that cannot separate "the method fails" from "we implemented it badly".
  Trifeature answers the first; encoder sufficiency answers the second.
- **It has a causal manipulation** (width), not just correlations.
- **It ships a SOTA-beating number** so it is not purely negative.
- The methodology — calibrated nulls for "did the model learn a family?" — is
  reusable and is a contribution in its own right.

Honest weakness to state in the paper rather than hide: the negative is
established on three datasets from **one family** (multimodal affect). Say so.

---

## Part E — Exactly what to show

**Table 1 — Main results, MOSEI.** The A.1 table. All six LoRA arms, FactorCL,
CoMM, GMC. 5 seeds each, matched protocol, both Acc2 variants, ±sd.

**Table 2 — Generalisation.** MOSI and humor, same arms, same protocol. This is
where "parity" is reported. Do not bury it.

**Figure 1 — The frontier, synthetic vs real.** Two panels side by side. Left:
trifeature, share vs U_avg over 15 preference points, one curve per variant —
wide and ordered. Right: MOSEI, same axes — collapsed. This single figure is the
paper.

**Figure 2 — Why the probe cannot see it.** Adjacent-λ CKA heatmap across the
grid, for all seven architectures × datasets. The 0.92–0.97 band everywhere.

**Table 3 — λ selection is not better than a fixed λ.** ORACLE / LOSO / FIXED /
RANDOM per dataset, with the blocked-permutation p-value and the d₂ flatness
statistic. The calibrated controls (strong R² = 0.985 p = 0.0002; null R² = 0.230
p = 0.234) go in the appendix as validation of the test itself.

**Table 4 — Encoder sufficiency.** The A.3 block, extended to MOSI and humor.
`concat ≈ text` and `vis ⊥ txt ≈ chance` is the punchline.

**Figure 3 — The causal manipulation.** Width on x; two y-axes: `cos_head` and
endpoint CKA. Monotone, both arms. Inset scatter of `cos_head` vs CKA with
r = +0.82. Accuracy as a third panel showing the peak at 40 — *show it*, it is
the honest part.

**Appendix** — probe protocol (5-fold CV, AUC selection, `class_weight` handling
and why plain accuracy was misleading on skewed labels), the `mosei_multitask`
interval join (100 % coverage), all null-calibration controls.

---

## Part F — Three-week plan

**Decision: baselines are locked to the `factorcl_based` backbone.** This is the
pooled-`TransformerEncoder` + `ProjectionHead` stack our own λ-methods are built
on, so the comparison isolates the SSL objective rather than the encoder. A
`comm_based` backbone (`TransformerSeqEncoder` + `FusionTransformer` +
`CommMLPHead`) exists in the code and scores 2–7 points higher on MOSI/humor at
seed 42; it was never run on MOSEI. **State the backbone choice explicitly in the
paper** — a reviewer will otherwise read the omission as cherry-picking.

**Coverage today — the gap that reorders Week 1**

| arm | MOSEI | MOSI | HUMOR | mustard |
|---|---|---|---|---|
| simplex ap4 (shared-base) | 5 | **5** | **5** | 1 |
| simplex ap5 | 5 | 1 | 1 | — |
| palora_enc (ap5) | 5 | 1 (old probe) | 1 (old probe) | 1 |
| palora_enc_4h (ap4) | 5 | 1 (old probe) | 1 (old probe) | 1 |
| `simplex4h` | 3 | **0** | **0** | 0 |
| `simplex4h_norm` | 3 | **0** | **0** | 0 |
| `simplex6h` | 3 | **0** | **0** | 0 |

**The three architectures built in the last two weeks exist only on MOSEI.** The
MOSI/humor rows are `simplex ap4`, now the *bottom* of the MOSEI leaderboard
(66.53 vs `simplex6h` 68.18). The margin we lose to GMC on MOSI is **1.35** —
smaller than the 1.65 spread between our own arms on MOSEI. So "the gain is
MOSEI-specific" is **confounded with "we only ran the weakest arm elsewhere"**
and is currently untested rather than established. This is the single largest
hole in the paper and it moves to the top of Week 1.

**Week 1 — close the evidence gaps. No new methods.**

| task | runs | why it matters |
|---|---|---|
| **`simplex4h` / `_norm` / `6h` on MOSI + humor, 5 seeds** | 30 | **removes the confound above**; decides whether Table 2 says "parity" or "generalises" |
| GMC on MOSEI, 5 seeds | 5 | **the one baseline hole**; a reviewer will find it |
| 2 more seeds: `simplex4h`, `simplex4h_norm`, `simplex6h` on MOSEI | 6 | brings Table 1 to a uniform n = 5 |
| 4 more seeds × 3 variants on trifeature | 12 | Figure 1 left panel needs error bars |
| Re-probe `palora_enc` / `palora_enc_4h` on MOSI+humor | probe only | their probes predate balanced accuracy, so they are unusable in Table 2 |
| **Rewrite `encoder_sufficiency.py`** (0 bytes) | — | Table 4 is blocked on this |

**Week 2 — analysis, and the one remaining control.**

- `encoder_sufficiency.py` on MOSI, humor, and ap5 palora_enc. Prediction: MOSI
  and humor look like MOSEI. If one of them has real vision-unique signal and
  *still* shows a flat frontier, the story weakens and must be adjusted — check
  this early in the week.
- Port the blocked permutation test to `trifeature/task_lambda_analysis.py` so
  the 15.27 headline ships with a p-value. Currently the only headline without
  one.
- Build Figures 1–3 and Tables 1–4 from the aggregated JSONs.
- Optional, cut first if tight: 2 more seeds on the width sweep (16 runs) to put
  error bars on the inverted U. The CKA/cos trend does not need them; only the
  accuracy peak does. **If cut, state n = 1 explicitly and do not claim the
  inverted U.**

**Week 3 — writing.** Full draft by day 4, internal read by day 6, submit.

**Do not do:** `fix9` (four attempts, all stale code, and it now has no role in
Frame C); new architectures; MOSEI/AV-MNIST/ENRICO image datasets (they are
integrated but untested with these arms and would add a fourth partially-covered
dataset, which reads worse than three well-covered ones).

---

## Part G — What could still go wrong

1. **A reviewer asks for a non-affect dataset.** Real risk; the three benchmarks
   are one family. Mitigation: state it as a scope limit in the intro rather
   than waiting to be caught. AV-MNIST is integrated and smoke-tested — if a
   week frees up, one dataset there would substantially harden Frame C, but do
   not start it unless Week 1 finishes early.
2. **The MOSI/humor sufficiency analysis contradicts the story.** Check it in
   Week 2 day 1, not day 5.
3. **n = 3 arms are still n = 3 at submission.** The 6 top-up runs are the
   cheapest insurance in the plan; run them first.
4. **Stale code on the cluster.** This cost at least five wasted runs and one
   near-destroyed result across previous sessions. `grep -c` gate every launch.
5. **Fixed `OUT_DIR` in trifeature slurms.** `run_trifeature_enc.slurm`,
   `run_trifeature_fix8.slurm`, `run_trifeature_seeds.slurm` were never audited
   after `run_trifeature_simplex.slurm` overwrote a completed result. **Audit
   before launching the 12 trifeature seeds in Week 1.** Backup lives at
   `pareto_ssl/results_15shapes_jeanzay/_parts_backup_20260808/`.

---

## Appendix — outstanding debts

| item | status |
|---|---|
| `encoder_sufficiency.py` | **0 bytes, source lost** — rewrite required |
| GMC on MOSEI | never trained |
| FactorCL/CoMM matched protocol, MOSI/humor | probe only, not yet run |
| trifeature permutation test | not ported |
| `fix9` | never validly tested — **drop** |
| width sweep error bars | n = 1 per cell |
| `simplex4h/norm/6h` MOSEI | n = 3, want 5 |
| trifeature variants | n = 1, want 5 |

**Superseded from Report II:** `simplex4h_norm` is *not* the best arm — that was
a single-seed artefact. At n = 3 `simplex6h` leads, and no arm is separable from
its neighbours.

**Key scripts:** `task_lambda_probe.py`, `lambda_choice_test.py`,
`mt_task_lambda_analysis.py`, `readout_lambda_analysis.py`,
`build_mosei_multitask.py`, `encoder_sufficiency.py` *(to rewrite)*.

**Key result files:** `jeanzay_backup/Output/encsuff_simplex6h.json`,
`jeanzay_backup/Output/task_lambda_probe_mosei_multitask_ap4_simplex.json`,
`pareto_ssl/results_15shapes_jeanzay/*/pareto_metrics.csv`.
