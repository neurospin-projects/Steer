# Online CLUB optimisation audit (Experiment 36, Phase B §8, §11–12 — `train_mb_v2.py`, 2026-12-19)

## Exact order of one training step (conditional STEER V2, MultiBench)

1. **Preferences.** Draw 15 grid preferences from the balanced `PrefCycle`, then anneal them (`--anneal-schedule`, default v1).
2. **Critic inputs, under `torch.no_grad()`.** For each preference: encoder forward on view a, then the heads, giving u_k and r_k. These are pooled over the 15 preferences: N = 15 × 128 = 1920 pairs per modality, all detached.
3. **K critic updates (`--critic-steps`, default 1).** Each update does:
   - `opt_c.zero_grad()`;
   - exact chunked InfoNCE `learning_loss` backward for club_v and club_t;
   - a joint gradient-norm clip at 1.0;
   - one Adam step (lr = model lr with the cosine schedule `sch_c`).

   All K updates reuse the **same** pooled representations of step 2 (no new batch, no new forward). This is the cheapest faithful reading of "K critic steps per encoder step". It makes the critic fit this batch more tightly; it does not show it more data.
4. **Encoder update, with the critic just updated.**
   - `step_accumulate` evaluates, per preference, L_R, L_U1 = NT-Xent + β·max(0, CLUB_1(u1, r1.detach())), and L_U2 likewise.
   - Each term is routed with `autograd.grad` onto its permitted groups (exclusive routing) and accumulated into `.grad`.
   - Then clip at 1.0 and one AdamW step.
   - The critic parameters are in no encoder parameter group and receive no `.grad` from the routed step.
5. **End of epoch:** `sch.step(); sch_c.step()`; label-free validation; with `--epoch-diag`, the diagnostics below.

## Numerical check (`verify36.py`, AV-MNIST, local, 2026-12-19)

| check | result |
|---|---|
| 3 critic updates change the encoder / adapters / heads | max change **0.0** (must be 0) |
| … and change the critic | 9.0e-4 (> 0) |
| the encoder step changes the critic | **0.0**, and no critic `.grad` is written |
| CLUB reaches the U adapters through u_k (representation not detached on the encoder side) | routed gradient norm 1.2e-5 (> 0) |

Verdict: **ALTERNATION PASS**. Steps 2–4 behave as an alternating optimisation, with no accidental coupling.

## Per-epoch logging added (`--epoch-diag`, used by all Exp36 trainings)

Every row of `train_log.json` now also has:
- the mean critic gradient norm before clipping;
- the annealed preferences of the first batch;
- at the centroid, on validation views:
  - critic validation InfoNCE loss and CLUB estimate per modality;
  - linear CKA(u_k, r_k);
  - effective rank and mean norm of the four heads;
- on one validation batch: the unweighted CLUB and SSL gradient norms in each modality's routed U group, β·‖CLUB‖ / ‖SSL‖, and their cosine.

Already logged: total and per-objective training losses, the label-free validation L_R / L_U1 / L_U2 at their own vertices, and the cwes epoch.

## Questions §8 answered from the code

| question | answer |
|---|---|
| critic updates per encoder update | 1 (Exp31–35); K with `--critic-steps` |
| same or new batch | the same pooled batch as the encoder step that follows |
| critic sees all preferences of the step | yes, pooled (one critic per modality, not per preference) |
| critic lr | model lr 3e-4, cosine-decayed with the epochs (≈ 0 at the end) |
| gradient clipping | 1.0 on the critic (MultiBench); none on Trifeature |
| does the critic track a moving representation? | measured: per-epoch critic validation loss in the Exp36 runs; original vs refit on Exp36 snapshots (`critic_new`) |
