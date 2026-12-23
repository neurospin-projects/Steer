# EXP49 extension protocol: why CLUB works on u2 and not on u1

Frozen 2026-12-23, before any run. Trifeature V2, seed 42, pilot. Code: `train49.py` (new options, off by default; the original behaviour was checked to be unchanged), `analyze49ext.py`. Background: [Exp49 report](EXP49_report_CLUB_removes_most_shape_from_u2_and_keeps_texture_but_fails_on_u1_and_D_stopped_at_3_updates.md).

## Questions

1. Does mining during stage B prevent CLUB from removing shape from u1?
2. Does the removal in u2 continue up to 300 updates?
3. With trained encoders, does CLUB remove shape from the encoder itself, or only from the heads?

## Runs

All start from Exp48 F with beta 0.5, 3e-4 with a 20-update warm-up, the same batches and augmentations, and 300 updates.

| code | mining in stage B | CLUB | encoders, shared heads | source |
|---|---|---|---|---|
| A | on | no | frozen | Exp49 A, reused |
| B | on | yes | frozen | Exp49 B, reused up to 165, then **continued** to 300 |
| C | off | no | frozen | new |
| D | off | yes | frozen | new |
| EC | on | no | trained | Exp49 C repeated, to add the evaluation at 165 |
| EB | on | yes | trained | new; replaces Exp49 D, which stopped at 3 updates |

These codes follow the factorial design of this extension. In the original Exp49, C and D were the trained-encoder runs.

- **Mining off:** L_U1 is the conditional SimCLR loss of Exp48 E, with the ordinary augmented positive only. The mined partners disappear completely, including as extra negatives for other images. Values of L_U1 are therefore not comparable between runs with and without mining. u2 is not affected.
- **Continuation of B:** starts from the model of update 165. The first 165 batches are skipped, so batches match A. The optimiser state was not saved, so the optimiser restarts with a warm-up, and the critics are new. D provides an uninterrupted u2 run to compare with. Both directions continue: with frozen encoders, u1 and u2 share no trained parameter, so u1 cannot affect u2.

## One reliability gate per direction

- **Unchanged:** critic architecture, two critics per direction, adaptive refresh, blocks of 1-5 updates, thresholds (cosine >= 0.7, norm ratio in [0.5, 2], loss gap <= 0.1 nats), independent audit every 25 updates, at most 3 repair attempts.
- **New:** a direction that cannot be repaired is **suspended**. Its CLUB term is off and its contrastive loss continues. The other direction goes on.
- **Return:** at each following audit (every 25 updates) a suspended direction may try new critics, by the same thresholds. It becomes active again only if they pass.
- **No rollback:** the model is not restored at a suspension, because this would also change the other direction when the encoders are trained. Every update with CLUB was made with critics that had passed the last check. The model at the first suspension of each direction is saved and evaluated.
- **Routing:** when active, CLUB(u1, r2) reaches head u1 and, in EB, encoder 1; CLUB(u2, r1) reaches head u2 and, in EB, encoder 2. When suspended, it reaches nothing. Suspensions, returns and the number of updates with CLUB active are reported.

## Evaluation

At 0, 50, 100, 165 and 300 updates: linear (primary) and MLP probes of both encoders and all four heads, fresh critics, effective rank, mean cosine. Held-out 3,000 and test 200. Training quantities at the same counts: signed CLUB, contrastive losses, gradient norm ratio and cosine, critic repairs.

## Prespecified reading (held-out)

**Per unique head, as in Exp49,** against F and against the matched control at the same update: linear shape at least -15; MLP shape at least -10 and fresh-critic AUC at least -0.05 against F; wanted factor at most 3 points below F (linear); shape in r1 and r2 at least 95; no collapse. The last common update decides. A run whose CLUB was mostly suspended is read as "not tested", not as a failure of CLUB.

| question | reading |
|---|---|
| 1. mining | D removes shape from u1 and B does not: mining obstructs removal. Neither does: mining is not the main obstacle, and entanglement of shape and deformation in encoder 1 becomes the leading explanation. D removes shape but loses deformation: mining was protecting deformation |
| 2. u2 | continues if both probes fall by at least 5 more points between 165 and 300 with texture within 3 points of F |
| 3. encoder | shape removed from an encoder: at least -15 linear and -10 MLP in h1 or h2 against EC. Removal in u only, with h unchanged: the heads do the work |

The interaction (D - C) - (B - A) on shape in u1 is reported with question 1.

## Expectations written beforehand

- Encoder shape will probably stay high in EB, because L_R needs shape for r1 and r2.
- Deformation in u1 may fall in C and D: without mining, the objective of Exp48 E held only 46 / 65 in u1.
- One seed: all results are pilot results. After this, stop for discussion.
