# Exp86 protocol: repairing 54E on AV-MNIST, with 5 and with 15 preferences per update

Requested on 2026-12-27. Written before any training of this experiment. The failure: in all six 54E runs (Exp72 with 15 preferences, Exp85 with 5) the held-out L_U1 at the centroid is higher at the end than at the first validation. The training check asks that it is not.

## What the diagnostic found (existing checkpoints, no digit label, no test sample)
1. Not a direct reward for an offset: adding a common offset to healthy A1 outputs changes the penalised share W/V by at most 0.007 in the three seeds (large offsets raise it), and a common shift is at most 0.5 % of its gradient.
2. Not batch norm: with the statistics of each preference instead of the pooled ones, the variance at the centroid stays below 0.03.
3. The penalty does pay for concentration once aligned directions exist. At R, with the bandwidth of the training, W/V of the image encoder is 0.976 in A1 and 0.900 in 54E, but 0.943 when the same 54E outputs are centred (audio: 0.993, 0.905, 0.963).
4. The head suffers from it: a new u1 head on the frozen 54E encoder reaches a centroid loss of 0.90 to 1.10, and 0.39 with centred inputs (A1: 0.32 to 0.33).
Points 3 and 4 are correlational. The training below is the test.

## The change (54Ec)
The same penalty, computed on hc = normalise(h - batch mean of h), for each preference. Bandwidth and calibration of gamma on hc as well. No new loss, no new weight, no change of the network, the heads or the evaluation. AV-MNIST only.

## Step 1: pilot, seed 41 (not a reported seed), training and validation recordings only
Runs: 54Ec with 5 and 15 preferences; original 54E with 5, to verify that seed 41 shows the failure.
- 54Ec is adopted if both pilots pass the unchanged training check (`health72.py`).
- If one fails: 54Ec is reported as failed, and centring the input of the heads is tested next, under an addition to this protocol.
- No digit accuracy of a pilot on the test set is computed or used.

## Step 2: seeds 42, 43, 44, with 5 and with 15 preferences (six runs)
Same data, schedule and evaluation as Exp72 and Exp85. All runs are reported, whatever the check says.
1. **Main question: is the failure repaired?** Yes if all three seeds pass the unchanged check, separately for 5 and 15.
2. **Is steering kept?** Span, V1 selection on two seeds applied to the third, rank correlation, against original 54E and A1. If 54Ec loses the span of 54E, this is reported: the span of 54E on AV-MNIST was a loss near U1 and U2, so a smaller span is not by itself a worse model.
3. **Digit accuracy**, four heads, 100 % of the labels (5 and 10 % second): 54Ec against original 54E, A1, P and the baselines, paired bootstrap over test recordings as in Exp72.
4. Variance and L_U1 at the 16 preferences: does the concentration disappear?

## Limits fixed in advance
- The change was designed after seeing the AV-MNIST failure. A pass shows that the failure can be repaired, not that 54Ec is a better method.
- For the paper, 54Ec cannot replace 54E on one dataset only. That would need all datasets again; it is not part of this experiment.

# Addition 1 (2026-12-27, written before any training of 54Ew)
Seen at this point: the pilots of step 1 up to epoch 70 (5 preferences) and 50 (15 preferences), and their snapshots (`diag86c.py`, training recordings only). The pilots are still running; their final check is reported whatever it says.
- 54Ec, 5 preferences: L_U1 at the centroid 0.388, 0.397, 0.482, 0.510 at epochs 10, 30, 50, 70 (original penalty 0.388, 0.433, 0.529, 0.577). The rise is smaller, not repaired. With 15 preferences: 0.378, 0.375, 0.378.
- 54Ec restores the variance (image encoder, centroid, 5 preferences, epoch 70: 0.35 against 0.05), but at R every run, 54Ec included, has an effective number of directions (participation ratio) of 1.0 to 1.1, and the last R adapter grows to about 3 times the base weights.
- The gradient of the penalty is not stronger on the adapters than on the base, on which gamma is calibrated.

Reading: W/V on centred outputs is a ratio of traces. It is lowered most cheaply by amplifying the one direction that the reference predicts best. Centring cannot prevent this, neither in the penalty nor at the input of the heads. For this reason the fallback of step 1 (centring the input of the heads) is replaced, before any run of it.

**54Ew**: the same penalty on whitened outputs, hw = normalise((h - mean) S^-1/2), S = batch covariance at that preference + 0.01 x mean eigenvalue x identity (fixed now, not tuned). Bandwidth and calibration on hw. No new loss, no new weight in the objective, no change of the network or the evaluation.

Pilot: seed 41, 5 and 15 preferences, training check only. 54Ew is adopted if both pass. If one fails, no further variant is started without the user. Step 2 is unchanged, with 54Ew in the place of 54Ec.

# Addition 2 (2026-12-27, written before any training of 54Eh; requested by the user after the report of step 1)
Seen at this point: the five pilots and the controls of `diag86d.py` (see the EXP86 report). The damage is carried by the shared (R) adapters, which the penalty enlarges.

**54Eh**: the original penalty of 54E, on the original outputs, with half the strength. gamma_i = 0.5 x the value of the unchanged calibration rule, limits included. The factor 0.5 is the only value tested. Nothing else changes.

Pilot: seed 41, 5 and 15 preferences, training check only, limit of 0.02 unchanged. No digit accuracy.
- Both pass: 54Eh goes to step 2, unchanged (seeds 42 to 44, 5 and 15 preferences, all runs reported). The steering question of step 2 matters most here: a weaker penalty can pass simply because it steers less, like A1. A pass with the span of A1 is not reported as a repair of 54E.
- One fails: AV-MNIST is closed, the original 54E is kept and the failure is reported as a limitation. No other strength is tried.
- `diag86d.py` is run on both pilots in either case (exploratory).
- The original penalty was not run on seed 41 with 15 preferences: the 15-preference pilot is compared with seeds 42 to 44 (+0.134 to +0.378).
