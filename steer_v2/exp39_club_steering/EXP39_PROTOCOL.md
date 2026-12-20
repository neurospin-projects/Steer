# EXPERIMENT 39 — CLUB formulation and semantic steering on real data (protocol, 2026-12-20)

**Datasets:** MOSEI multitask and UR-FUNNY (`humor`) only.
**Infrastructure:** Jean Zay (standing instruction; the spec said TGCC).
**Not used:** residual pathways, covariance penalties, FiLM, new adapters or adaptive read-outs.

## Part I — Audit of the current CLUB (code + saved configurations)

Both datasets have the same configuration, read from the Exp31 `train_meta.json` files and from `train_mb_v2.py`:

| item | value |
|---|---|
| β | **0.25** (`lam_club` in both metas) |
| critic | V1 `CLUBInfoNCECritic(64, 64, hidden 512, 1 layer, relu)`, one per modality |
| critic optimiser | Adam lr 3e-4, cosine over the epochs, gradient clip 1.0 |
| critic updates | **1 per encoder step**, on the detached head outputs pooled over the step's 15 preferences (chunked exact step) |
| CLUB term | `max(0, CLUB_k(u_k, stopgrad r_k))`, added **inside** L_Uk |
| weighting | the term is multiplied by λ_Uk (`loss_weight = pref`), and each preference term is divided by the number of preferences |
| routing (exclusive) | L_Uk + CLUB_k → base_k, the U adapters of modality k and the u_k head |
| epochs | MOSEI-mt 200 (25,400 updates); UR-FUNNY 100 (6,300 updates) |
| annealing | **V1 power annealing**, not PaLoRA, so the Exp31 conditional runs are *not* comparable main controls |

**What is already in STEER V2, verified numerically by `verify39.py`:**
- **Asymmetric CLUB** (spec arm C): r_k is detached. CLUB never reaches either r head.
- **Preference-weighted CLUB** (spec arm D): λ_Uk · β. At (1, 0, 0) there is no CLUB term; at (0, 1, 0) only CLUB_1.
- Arms C and D are therefore **the same model as A**, and no redundant arm is trained.

**Indirect path (verified):**
- Before routing, CLUB_k reaches the R adapters through h_k.
- Exclusive routing drops that gradient, but **base_k keeps it**. This is the only route by which CLUB can touch the shared representation.

**Genuinely new in Exp39:**
- global (preference-blind) CLUB;
- CLUB with no backbone gradient;
- progressive CLUB, with and without critic warm-up;
- a cap on the gradient ratio;
- critic K = 5 under PaLoRA;
- a preference-independent model with the modified CLUB;
- UR-FUNNY fixed-preference specialists, which never existed before.

**Prior gradient diagnostic (Exp35):**
- At β = 0.25 the CLUB / unique-SSL gradient ratio on MOSEI-mt U adapters is already 9–15×.
- Every cap c ≤ 0.5 therefore binds. β_eff ≈ 0.25 · c / ρ, i.e. CLUB is cut 20–150×.
- Two caps are trained to bracket the range: c = 0.1 and c = 0.5. c = 0.3 is dropped.
- The UR-FUNNY ratio is measured by the smoke run (`LOGGED` line) and during training.

## Implementation (`train_mb_v2.py --exp39`)

- **CLUB as a separate term.** CLUB_k is computed as a separate routed term, coef_k · max(0, CLUB_k), with coef_k = α(t) · λ_Uk (pref) or α(t) (global). Its gradient is accumulated in a separate buffer over all preferences of the step.
- **Applying β.** β_k is applied once to the *accumulated* routed gradient:
  - β_k = β without a cap;
  - with a cap, β_k = min(β_max, c · ‖g_Uk‖ / ‖g_CLUBk‖), on modality k's U-adapter family;
  - β_k = 0 when g_Uk = 0;
  - all of these are plain floats, so nothing is differentiated through the norms.
- **Capping order.** Capping each preference separately and then accumulating does *not* give ratio c (verify: 0.47–0.49 for c = 0.5). The accumulated gradient is capped instead.
- **Equivalence and optimiser.** At its defaults, the `--exp39` path equals the original gradients (max relative diff 1.3e-6). The global gradient clip (1.0) and AdamW are unchanged, and so is the number of encoder steps.
- **Logged per epoch:**
  - α;
  - β_eff,k;
  - raw ratios on U adapters, the u head and the base (base: against the whole routed SSL gradient);
  - the AdamW-preconditioned ratio on U adapters, i.e. the update ratio, not only the raw ratio;
  - number of critic updates;
  - the Exp36 `--epoch-diag` set (critic validation loss, CLUB, CKA(u, r), effective rank, unweighted ratio and cosine).
- **Progressive schedule α(t):**
  - 0 for t ≤ 0.1;
  - linear to 1 at t = 0.3, i.e. MOSEI epochs 20 → 60 and UR-FUNNY 10 → 30.
- **Critic warm-up `off`:** no critic update while α = 0.
- **Checkpoint selection:** cwes is unchanged. Its validation L_Uk includes β · CLUB, as in the reference, so cwes is not used for comparisons. **The primary checkpoint is the final weights** (as in Exp33–37).
- **Snapshots:** taken at 10 / 20 / 30 / 50 % with critics and the critic optimiser (`snap_eNNN/`), plus the final checkpoint.

## Grid (PaLoRA annealing for every conditional arm, 15 preferences, exclusive, 3 seeds, 2 datasets)

| arm | formulation | answers |
|---|---|---|
| A | original STEER V2 CLUB (asym + pref; = spec C = D) | reference |
| B | no CLUB (the critic is fitted but never applied) | |
| G | global CLUB, β 0.25 | weighting at the same β (Q2) |
| P | pref CLUB, β 0.75: budget-matched to G (mean λ_Uk = 1/3 exactly; the full symmetric grid every step) | weighting at the same budget (Q2) |
| NB | A, CLUB blocked from the base (U adapters + u head only) | Q1, backbone protection |
| E | A + progressive + critic warm-up (primary progressive) | Q3 |
| E0 | A + progressive, critic idle during the delay | Q4 |
| F01 / F05 | E + cap c = 0.1 / 0.5 (β_max 0.25) | Q5 |
| K | A + 5 critic steps (critic-only control; Exp36 cs5 used V1 annealing, so it is not reusable) | Q6 |
| FK | F05 + 5 critic steps | Q6 |
| X | F05 configuration, preference-independent (fixedC, centroid) | Q10 |

- **Reused, and comparable because there is no annealing in pinned models:**
  - Exp31 `V2_matched` (the original preference-independent model);
  - MOSEI-mt Exp34 specialists `B2_matched_{R,U1,U2}`.
- **Newly trained:** the UR-FUNNY specialists `B2_matched_{R,U1,U2}` (9 runs, into the Exp34 tree).
- `V2_exclusive` (Exp31, V1 annealing) is evaluated only as a descriptive anchor.
- **Totals:**
  - 81 trainings.
  - Evaluations: downstream (landscape, components, low-label), encoder diagnostics, dependence (`real35`), raw objectives (`obj39`), CLUB gradients with the runs' own critics (`clubgrad35 --critic original`) and critic reliability (`critic36`).
  - Snapshots are evaluated for the 9 CLUB arms that have them.

## Prespecified decision rules (final weights; test split at validation-selected points; mean over 3 seeds, "consistent" = same sign in ≥ 2/3 seeds)

1. **Shared degradation (Q1).**
   - A degrades the shared representation if R̂ / r probes (validation-selected and at R) or r1↔r2 retrieval fall below B by > 1 pp, consistently.
   - NB "protects" if it recovers ≥ 50 % of that A − B gap.
2. **Weighting (Q2).**
   - Pref beats global if P (same budget) has a larger own-vertex − centroid improvement of the raw L_Uk *and* of the u_k downstream probes than G, consistently.
   - In addition, the centroid absolute performance must not drop by more than 1 pp.
   - A vs G is reported as the same-β comparison.
3. **Progressive (Q3).** E is preferable to A if it improves the validation-selected test score by ≥ 0.5 pp, or the specialisation of rule 2, with no collapse (rule 5).
4. **Warm-up (Q4).** At the 30 % snapshot and at the final weights, E vs E0 is compared on:
   - critic paired-vs-shuffled discrimination;
   - agreement with a refitted critic (cos of the CLUB gradients).

   Warm-up helps if both are better, consistently, *and* rule 3 favours E over E0.
5. **Collapse (Q5).**
   - A u_k head is collapsed if its effective rank is < 50 % of B's or it has > 25 % dead dimensions.
   - The cap prevents collapse if F has no collapsed head where A or E has one.
6. **Critic (Q6).** K vs A and FK vs F05 use rules 2, 3 and 5. "Helps when controlled" means FK improves on F05 while K does not improve on A (or is worse than it).
7. **Objective response (Q7, Q8, Q9).**
   - L_k responds if it decreases monotonically along its own coordinate (R, U1, U2 vertex vs the centroid vs the opposite vertices), consistently.
   - All three objectives are judged equally.
   - The fraction of the specialist gap closed is (L_k(centroid) − L_k(own vertex)) / (L_k(centroid of B2_C) − L_k(B2_k)), where B2_C = the matched centroid.
8. **Steering vs destruction (rule for every span).**
   - A larger preference span counts only if the maximum over preferences does not decrease.
   - A span grown by a lower minimum is classed as degradation.
9. **Conditional vs preference-independent (Q10).**
   - F05 (conditional) vs X (preference-independent) on the own-vertex − centroid response of rules 7–8.
   - Controllability is credited only if F05 exceeds X by more than the seed SD.
10. **Competitive (Q11).** Within 1 pp of B on every task's validation-selected test metric.
11. **Necessity (Q12).**
    - A component is necessary only if removing it (the adjacent arm of the cumulative chain) fails a rule that the fuller arm passes.
    - The recommendation is the smallest arm that passes the most rules. If none passes rules 2 / 7 beyond A, the recommendation is β = 0 (B), as Exp35 proposed.

## Launch (Jean Zay)

1. **On neurospin:**
   ```
   bash steer_v2/jeanzay/push_exp08.sh
   ```
2. **On Jean Zay:**
   ```
   J=$(sbatch --parsable --time=03:00:00 --export=ALL,MODE=smoke,EXP39_DATE=20261220 steer_v2/jeanzay/exp39.slurm) && AFTER=$J EXP39_DATE=20261220 bash steer_v2/jeanzay/submit_exp39.sh
   ```
3. **Pull:**
   ```
   bash steer_v2/jeanzay/pull_exp39.sh
   ```

**Stop condition:** report, then wait. STEER V2 is not replaced automatically, and no other dataset is launched.

**Note on Exp36:**
- The Exp36 training grid (awaiting a/b/c) is superseded on MOSEI-mt by Exp39 A (= `_anpalora`) and K (= `cs5` under PaLoRA).
- Only its AV-MNIST arms remain unique, and Exp39 excludes that dataset.
