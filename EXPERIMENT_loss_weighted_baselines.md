# Loss-weighted baseline sweeps (GMC / CoMM / FactorCL)

Reviewer control for the question *"why train one preference-conditioned model when you
could just train N baselines with different loss weightings?"* — and the per-task version,
*"a weighting sweep already gives you a family of representations, so what does the
preference axis add?"*

Everything here is MOSEI, seed 42, matched probe protocol. Written 2026-09-18; the
condensed version lives in `RESULTS.md`, this file carries the experimental detail.

---

## 1. What was trained

For each baseline, **15 separately trained models**, each with a different weighting of
that method's own loss terms. Nothing else differs between the 15 — same data, same
epochs (200 for MOSEI), same width, same seed.

| method | terms weighted | grid | width flag |
|---|---|---|---|
| GMC | vision→joint, text→joint | `w_vision ∈ {0, 1/14, 2/14, …, 1}`, `w_text = 1 − w_vision` | `--fusion_out 64` |
| CoMM | vision→joint, text→joint (same two-term structure) | same 15-point line | `--fusion_out 64` |
| FactorCL | six terms grouped by the paper's Eqs. 8–9 into (R, U_v, U_t) | PRISM's own 15-point simplex, side 5 | `--factorcl_official --proj_dim 7` |

**FactorCL grouping** (`benchmark_multibench.py`, the `_OFF` branch): `r` and `ccl` carry
`w_R`; `u_v` carries `w_U1`; `u_t` carries `w_U2`; `cl` and `cr` appear in BOTH unique
terms and therefore carry `(w_U1 + w_U2)/2`. That grouping is a modelling decision, not
something the FactorCL paper specifies — state it if the sweep is reported.

Implementation: `weights=` argument on `gmc_loss` / `comm_loss` in `pareto_ssl/losses.py`
(`None` = uniform average, bit-identical to the pre-existing behaviour), and `--loss_w` in
`benchmark_multibench.py`, which validates arity per method (2 for GMC/CoMM, 3 for
FactorCL) and refuses otherwise.

Training (per weighting, per method):

```
bash pareto_ssl/multibench/jeanzay/launch_film_fixed.sh --dataset mosei --approach 2 \
     --method gmc --film none --fusion_out 64 --loss_w 0.214,0.786 --seed 42
```

The weighting appears in the run tag as `_lw<a>-<b>` (e.g. `lw0214-0786`), so the 45 runs
are addressable by name: `Output/multibench/mosei/approach2/{gmc,comm,factorcl}_filmnone_lw*`.

Probing, with the run tag carried through:

```
bash pareto_ssl/multibench/jeanzay/launch_probe_baselines.sh --dataset mosei --run_tag lw0214-0786
```

---

## 2. Selection protocol

A sweep is only a fair comparison if its winner is chosen the way PRISM's λ is chosen —
on validation, never on test. Each method's weighting is picked by `val_cv`: 5-fold
cross-validation **inside the validation split**, test read once at that choice.

`val_cv` predicts test accuracy well across the 15 models: r = **+0.94** (GMC),
**+0.80** (CoMM), **+0.93** (FactorCL). So the protocol is not throwing away a good
weighting by accident.

---

## 3. Result 1 — single-label MOSEI: PRISM vs the best of 15

| method | chosen weights | acc2 | non-neutral | AUC |
|---|---|---|---|---|
| **PRISM** (consensus λ, 5 seeds) | — | **66.41** | **72.81** | 71.83 |
| GMC, best of 15 | 0.214 / 0.786 | 65.91 | 70.69 | 71.65 |
| CoMM, best of 15 | 0.071 / 0.929 | 65.30 | 69.25 | 70.76 |
| FactorCL, best of 15 | 0.25 / 0 / 0.75 | 62.44 | 70.19 | 65.44 |

PRISM wins every cell. Against the strongest baseline (GMC) the margins are +0.50 acc2,
**+2.12 non-neutral**, +0.18 AUC — and only the non-neutral margin clears PRISM's own seed
noise (±0.70 acc2, ±1.33 AUC).

**The selection protocol carries the result.** Choosing on test instead (oracle) gives GMC
66.59 acc2, *above* PRISM. Under that oracle PRISM still wins non-neutral (72.81 vs 71.35).
Any version of this claim has to name the selection rule.

---

## 4. Result 2 — per-task structure on `mosei_multitask`

The stronger reviewer argument is structural: *a weighting sweep already yields a per-task
family, so the preference axis is not needed.* Tested directly.

Representations dumped with `probe.py --save_z`, analysed by
`pareto_ssl/multibench/sweep_representation_analysis.py` (validated first on synthetic
sweeps with planted structure — see §6). Balanced accuracy on test; weighting chosen per
task by CV inside valid. A weighting is **acceptable** for a task when its validation score
is within ε of that task's best, ε = median CV standard error — the same ε-rule as PRISM's
consensus.

| method | CKA mean (min) | acceptable weightings per task | common to all 5 tasks |
|---|---|---|---|
| GMC | 0.514 (0.027) | 1 / 7 / 5 / 8 / 7 | **0** |
| CoMM | 0.490 (0.025) | 6 / 8 / 6 / 1 / 2 | **0** |
| FactorCL | 0.955 (0.824) | 3 / 6 / 2 / 4 / 7 | **0** |

Per-task winners (balanced accuracy; `spread` = range across the 15 models, `oracle` =
best test rather than best validation):

| method | task | winning weights | val_cv | test | oracle | ε | n acceptable | spread |
|---|---|---|---|---|---|---|---|---|
| GMC | sentiment | 0.214/0.786 | 66.40 | 65.84 | 66.57 | 0.90 | 1 | 9.25 |
| GMC | happy | 0.214/0.786 | 64.33 | 63.88 | 66.37 | 1.46 | 7 | 7.31 |
| GMC | sad | 0.286/0.714 | 61.29 | 60.18 | 61.31 | 0.81 | 5 | 6.10 |
| GMC | anger | 0.214/0.786 | 60.61 | 58.45 | 59.33 | 1.84 | 8 | 6.88 |
| GMC | disgust | 0.5/0.5 | 69.73 | 66.30 | 68.98 | 0.98 | 7 | 12.93 |
| CoMM | sentiment | 0.071/0.929 | 64.90 | 65.32 | 65.32 | 0.96 | 6 | 7.95 |
| CoMM | happy | 0.929/0.071 | 62.78 | 63.95 | 65.02 | 1.24 | 8 | 9.11 |
| CoMM | sad | 0.929/0.071 | 59.27 | 60.35 | 60.58 | 0.89 | 6 | 5.77 |
| CoMM | anger | 0.357/0.643 | 62.84 | 58.39 | 58.63 | 1.42 | 1 | 5.73 |
| CoMM | disgust | 0.071/0.929 | 70.32 | 67.21 | 67.32 | 0.96 | 2 | 12.93 |
| FactorCL | sentiment | .25/.25/.5 | 62.87 | 61.49 | 62.69 | 1.01 | 3 | 7.11 |
| FactorCL | happy | 0/.25/.75 | 61.35 | 59.46 | 61.67 | 1.12 | 6 | 5.84 |
| FactorCL | sad | 0/.25/.75 | 59.30 | 57.84 | 58.48 | 1.20 | 2 | 4.60 |
| FactorCL | anger | 0/1/0 | 59.39 | 53.48 | 58.48 | 1.19 | 4 | 5.44 |
| FactorCL | disgust | 0/.75/.25 | 67.82 | 65.96 | 67.85 | 1.19 | 7 | 10.89 |

### Verdict: the structural rebuttal does NOT hold

For all three baselines, **no single weighting is acceptable for all five tasks**
(`common_acceptable = []` everywhere). A loss-weighted sweep really does provide a per-task
family of representations, so "these baselines cannot express a per-task trade-off" is
false and must not be claimed.

CoMM is the clearest counter-example: happy and sad prefer near-pure vision (0.929), while
sentiment and disgust prefer near-pure text (0.071). Test spreads across the 15 models are
4.6–12.9 points, far above probe seed noise (±0.7–1.6), so this is not a one-seed artifact.

FactorCL is the weakest case for the reviewer: its 15 representations nearly coincide
(CKA 0.955, min 0.824 — consistent with its CLUB terms being inert), and its per-task
winners sit mostly at degenerate corners such as pure U_v.

---

## 5. Claims not to make

- ~~"GMC/CoMM have no uniqueness term, so they cannot express the trade-off"~~ — the
  vision/text weighting alone yields task-specific representations (§4).
- ~~"15 GMCs cost 15× the compute"~~ — GMC trains in ~8 min on MOSEI against PRISM's 6 h 41,
  so 15 GMCs (~2 h) are *cheaper* than one PRISM.
- ~~"different tasks pick different weightings, therefore the sweep is unstable"~~ — a raw
  count of distinct per-task winners reported 5 distinct winners on a synthetic sweep of 15
  **identical** models. Only ε-acceptance discriminates.

What survives: PRISM beats the validation-selected best of 15 on every metric for every
baseline, from **one** trained model instead of 15, and without knowing the task list in
advance.

---

## 6. Method validation and caveats

- The analysis script was validated on synthetic sweeps with planted structure before being
  trusted. Three bugs were found that way: i.i.d. latents, a sinusoid phase error, and
  per-split random directions. The "distinct winners" metric was replaced by ε-acceptance
  after it reported 5 winners on 15 identical models.
- **Single seed (42) for all 45 baseline runs.** PRISM's numbers are 5 seeds. Spreads are
  large relative to probe noise, but the per-task winners themselves are n=1.
- The FactorCL term grouping (§1) is our choice, not the paper's.
- CKA is reported only as a description of representation spread. It does not predict
  accuracy, λ-selectability or frontier quality anywhere in this project.

## 7. Open

Whether PRISM's single model matches or beats the **per-task** best of 15, like-for-like.
Not yet tested: PRISM's existing multitask numbers come from `task_lambda_probe.py`, a
different metric and split. Next step is to dump PRISM's 15 z(λ) on `mosei_multitask` and
run them through the same per-task ε-acceptance selection used here.

---

### Files

| what | where |
|---|---|
| loss weighting | `pareto_ssl/losses.py` (`gmc_loss`, `comm_loss` `weights=`), `benchmark_multibench.py` (`--loss_w`) |
| training launcher | `pareto_ssl/multibench/jeanzay/launch_film_fixed.sh --loss_w a,b[,c]` |
| probe launcher | `pareto_ssl/multibench/jeanzay/launch_probe_baselines.sh --run_tag lw...` |
| analysis | `pareto_ssl/multibench/sweep_representation_analysis.py` |
| analysis output | `sweep_analysis.json`, `sweep_analysis.log` (repo root) |
| trained runs | `Output/multibench/mosei/approach2/{gmc,comm,factorcl}_filmnone_lw*` |
| probe outputs | `Output/probe/multibench/mosei{,_multitask}/approach2/*_lw*` |
