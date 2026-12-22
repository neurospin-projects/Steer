"""Exp08 training: the reported STEER objective on the frozen Exp07 benchmark, three arms.

    cond   8B  reported STEER (V1 simclr_simplex_enc_decomp_R, ablation full): LoRA encoder
               (rank 4, alpha 8, LoRA lr x10), all 15 side-5 grid preferences every step,
               power annealing from the centroid (Q = 1), loss = mean_p sum_k l_k L_k
    fixed  8A  same architecture and loss, ONE preference held constant for every batch, no
               annealing (--lam R|U1|U2|C|RU1|RU2|U1U2)
    off        preference off (V1 ablation `neither` = Exp07 steer_fixed): plain encoders,
               uniform loss (L_R + L_U1 + L_U2) / 3; retrained here for the same checkpoint rule
Everything else is Exp07 / V1: TrifeatureTrainDataset (datasets._AUG on both modalities), batch 128,
drop_last, AdamW(3e-4, wd 1e-4), cosine per epoch over 100 epochs, Adam critic step on the detached
heads before every encoder step, lam_club 0.5, temperature 0.1 (losses.py defaults).

Checkpoint rule (identical for every arm): `best_*` = epoch with the lowest validation objective,
`*` = final epoch. Validation objective = the arm's own training objective on 200 validation records
with a fixed augmentation draw: cond -> mean over the 15 target grid preferences (no annealing);
fixed -> its preference; off -> uniform. Test data is never read here.

    python steer_v2/exp08_steer_preference/train.py --arm fixed --lam U1 --seed 42

Exp09 (training-time capacity): --exp exp09 --latent 64 --proj 32 changes ONLY the encoder output and head
dimensions; checkpoint exp09_d<latent>x<proj>_<arm>[_<lam>]_s<seed>. Defaults reproduce Exp08 exactly.

Exp10 (conditional-training diagnosis): --exp exp10 --arm cond --regime stoch samples ONE preference per
optimisation step, uniformly from the same 15 annealed grid preferences that regime `all` (default, = Exp08)
averages, and optimises only that preference's loss (critic step on the same preference). Everything else is
unchanged: batches (the sampler has its own generator, so the data order is identical to `all`), steps,
optimisers, schedule, validation objective (mean over the 15 grid preferences) and checkpoint rule. Both
regimes push the same images through the trunk; `all` evaluates the LoRA layer and heads 15 times per step,
`stoch` once (logged as head_evals). Checkpoint exp10_cond_stoch_s<seed>.

Exp10a (annealing and gradient updates): --exp exp10a --arm cond --schedule steer|fixed|palora changes ONLY the
preference vectors averaged at each step (common.schedule_prefs; steer = the current code, the default), with the
same 15 grid points, steps, loss, optimiser and checkpoint rule. --diag records, at 0 / 25 / 50 / 75 / 100 % of the
optimisation steps and before that step's update, the gradient diagnostics of exp10a_annealing_gradients/gradlib.py
on 4 fixed training minibatches (own data generator; RNG, gradients and optimiser state restored / untouched), for
the schedule's current preference set and for the raw grid, with the AdamW update, plus adapter contributions on
16 fixed validation images -> grad_diag.json. Checkpoint exp10a_cond_<schedule>_s<seed>.

Exp11 (adapter placement and strength; STEER V2 uses the PaLoRA schedule from here on, so --exp exp11 requires
--schedule palora): --placement final|late|all (conv4-5 / conv1-5 adapters in addition to the final layer,
exp11_adapter_placement/multilora.py), --lora-alpha (adapter scale alpha / rank, default 8 -> 2.0),
--lora-lr-mult (default 10), --adapter-init steer|palora, --pref-agg mean|sum (sum = PaLoRA's Algorithm 1; the
validation objective stays the mean). Checkpoint exp11_cond_<variant>_s<seed>. Defaults reproduce Exp10a exactly.

Exp13 (U1 shape-shortcut diagnostic; fixed arm): --exp exp13 --u1-loss shapeneg replaces ONLY the NT-Xent part of
L_U1 by a shape-weighted NT-Xent: same positives (two views of the same M1 image), same similarity (cosine / 0.1), but
each negative j of anchor i is weighted w_ij = n_neg * softmax_j(cos(e_i, e_j) / 0.1), e = the label-free CLIP shape
embedding of the TRAINING image (exp13_u1_hard_negatives/assets, frozen, seed-matched), so negatives that share the
image's shape dominate the denominator (sum of weights = number of negatives, as in the unweighted loss). CLUB, L_R,
L_U2, critic, optimiser and data are unchanged; the validation objective (checkpoint rule) keeps the ORIGINAL loss.
Generator labels are read only to log, per epoch, where the negative weight falls (same R / same U1 share).
Checkpoint exp13_fixed_<u1loss>_<lam>_s<seed>; --u1-loss ntxent (default) is the original loss.

Exp18 (U1 objective follow-up; fixed arm, everything else as Exp13): --exp exp18 with
  --u1-loss shapeneg --shape-temp T   the Exp13 shape-weighted NT-Xent at a softer weighting temperature T (Exp13 used 0.1;
                                      0.3 / 1.0 put 33 % / 13 % of the negative weight on same-shape images vs 71 % / 6.6 %
                                      uniform, calibrated on the frozen embeddings before any run)
  --u1-loss nnpos --nn-weight A       NEW POSITIVES: L_U1 = NT-Xent + A * L_nn + CLUB. For every anchor view, the extra positive
                                      is its nearest neighbour in the current u1 space (selection without gradient) among the
                                      OTHER view of batch images whose label-free CLIP shape cosine is < --nn-thresh (0.5;
                                      same shape 0.94, different 0.17), i.e. a cross-image positive with a DIFFERENT shape:
                                      only what is shared across shapes (deformation, or nuisance) can make it close.
                                      L_nn = cross-entropy over the other view's batch (own view excluded), cosine / 0.1,
                                      symmetric. A ramps linearly from 0 over the first --nn-warmup (10) epochs.
  The validation objective (checkpoint rule) keeps the ORIGINAL loss; generator labels are read only to LOG where the
  negative weight / the chosen positives fall. Checkpoint exp18_fixed_<shapeneg_t<T> | nnpos_a<A>>_<lam>_s<seed>.

Exp19 (ORACLE diagnostic, uses labels during training -- an upper bound, never a method): --exp exp19 --u1-loss oracle
  --nn-weight A: exactly the Exp18 nnpos term, but each anchor's extra positive is a RANDOM batch image with the SAME U1
  class and a DIFFERENT shape class (generator labels), drawn independently per direction and step; anchors without
  such an image get no extra term. Everything else (NT-Xent, CLUB, warm-up, validation with the original loss) as Exp18.
  Checkpoint exp19_fixed_oracle_a<A>_<lam>_s<seed>.

Exp20 (strength of the U1 uniqueness penalty): --exp exp20 --club-u1 X sets the weight of the U1 CLUB term only
  (L_U1 = NT-Xent + X * max(0, CLUB(z_u1, z_r1))); the U2 term keeps 0.5 and the critic is trained as always, so the CLUB
  estimate is still measured at X = 0. Fixed arms: checkpoint exp20_fixed_club<X>_<lam>_s<seed> (Exp08 settings).
  Conditional arm: the Exp14 9,600-pair B_all recipe (--schedule palora --placement all --cwes --extra-train ...
  --samples-per-epoch 2400 --variant <tag>), checkpoint exp20_cond_<variant>_s<seed>. Every run logs the raw CLUB
  estimates (validation, train_eval: CLUB_U1 / CLUB_U2, before clamp and weight) per epoch.

Exp22 (label-free mined U1 positives; fixed arm, Exp18/19 recipe): --exp exp22 --u1-loss mined --mine-mode M
  --nn-weight 1.0 (A, 10-epoch ramp). The original NT-Xent stays; the mined partner is an ADDITIONAL positive with the
  Exp18/19 term. Partners come from exp22_mined_positives/assets/mining_s<seed>.npz (training images only; residual-
  profile descriptor; different shape = CLIP cosine < 0.5; no labels):
    batch     nearest different-shape batch image by descriptor (as Exp18/19: partner = the other view of a batch image)
    full      nearest different-shape image of the WHOLE training set (coverage 100 %)
    mutual    full-set partners that are mutual nearest neighbours (coverage about 14-19 %); other anchors: no extra term
    fullsub   full-set partners on a random anchor subset of the mutual size (coverage-matched control)
    oracle    LABEL oracle control: with probability --oracle-prec P a random same-U1 / different-R batch image, otherwise a
              random different-U1 / different-R batch image (precision matched to the batch miner; realised value logged)
  full / mutual / fullsub: the partner image is NOT in the batch, so the dataset returns one extra augmented M1 view of
  it (MinedViews) and the step runs ONE EXTRA M1 forward per sample (M1 forwards 2 -> 3 per sample; same optimiser
  updates, same data order). The term averages over anchors WITH a partner (equal per-pair weight across conditions; total
  extra-positive mass = coverage x A, logged). Labels are read only to LOG partner precision (and to draw oracle partners).
  Checkpoint exp22_fixed_<mode>_<lam>_s<seed>.

Exp24 (conditional B_all with full-set mined U1 positives): exactly the Exp14 9,600-pair B recipe (--arm cond --schedule
  palora --placement all --epochs 200 --cwes --extra-train ... --samples-per-epoch 2400 --variant <tag>) plus
  --u1-loss mined --mine-mode full --nn-weight 1.0: the Exp22 full-set partner term (partner = nearest different-shape
  image of the 9,600 TRAINING pairs by the residual-profile descriptor; exp22_mined_positives/assets/mining9600_s<seed>.npz;
  no labels) is added INSIDE L_U1, so in every preference it is weighted by that preference's lambda_U1 (it vanishes at
  lambda_U1 = 0, e.g. the R and U2 vertices). The partner's M1 trunk is computed once per step and its head is evaluated
  per preference (+1 M1 trunk forward per sample). Validation / checkpoint rules use the original loss. Checkpoint
  exp24_cond_<variant>_s<seed>.

Exp25 (preference-specific gradient routing of the mined term): exactly the Exp24 recipe and forward pass, plus --route R:
  the ORIGINAL losses (L_R, the original L_U1 = NT-Xent + CLUB, L_U2) back-propagate everywhere as before; the ADDITIONAL
  mined-positive term (its lambda_U1-weighted share of the objective, MINED_TERM) is differentiated separately with
  torch.autograd.grad w.r.t. the permitted parameters only (first, retaining the graph) and added to their .grad after the
  ordinary backward of the original losses (which then frees the graph progressively, as in Exp24):
    u1ad_head   M1 U-branch adapters (every A_u / B_u of enc_m1: conv1-5 and final layer) + the u1 projection head
    u1ad        M1 U-branch adapters only
  Excluded parameters (shared conv weights, shared final linear, R adapters, heads r1 / r2 / u2, M2 encoder) receive exactly
  zero gradient from the mined term (unit-checked). Optimiser, learning rates (adapters x10), weight decay, preference
  schedule and data are unchanged; AdamW's decoupled weight decay does not depend on gradients. Every 100 steps the norms of
  the routed mined gradient and of the original gradient on the permitted groups are logged. Checkpoint exp25_cond_<variant>_s<seed>.

--prefs-per-step K (exp14 / exp24 / exp25 conditional runs; the `_m5`-style arm): at every optimisation step, K of the 15
  scheduled (PaLoRA-annealed) preferences are drawn uniformly WITHOUT replacement from an own random stream
  (rng([seed, 25]); data order unchanged) and the objective averages over those K only (also the critic step). Validation,
  checkpoint rules and evaluation still use the full grid. Default: all 15 (unchanged behaviour). Counts are logged.

Exp26 (one U1 contrastive objective; fixed arm, the Exp22 full-set recipe): --exp exp26 --arm fixed --u1-loss mined
  --mine-mode full --nn-weight 1.0 --u1-form F replaces "NT-Xent + A * mined term" by ONE softmax per anchor view over the
  union of candidates {the other 2B-1 instance views} U {the B partner views}, temperature 0.1:
    mineonly       positive = the anchor's mined partner only; the anchor's OWN other view is neither positive nor negative
                   (masked); positive weight 2 (= the total positive weight of the current formulation, 1 + A)
    unified        positives = the anchor's other view (weight 1) + its mined partner (weight A, ramped like the current A):
                   L = -[log p(instance) + A log p(partner)] with a SHARED denominator
    unifiedconf    as unified, partner weight A * c_i, c_i = label-free confidence = percentile rank of the descriptor
                   similarity between image i and its partner over the training set (in [0, 1])
  In all three, candidates that are the SAME image as a positive are removed from the negatives: the instance views of the
  partner image when it is in the batch, partner views of other anchors that share the partner or are the anchor itself.
  CLUB, data, augmentation, optimiser and budgets unchanged; validation / checkpoint rule use the ORIGINAL loss (as Exp22).
  Checkpoint exp26_fixed_<form>_<lam>_s<seed>.

Exp27 (exclusive objective-specific adapter gradient routing, with unrestricted backbone learning): --exp exp27 --routing
  exclusive, on the Exp14 9,600-pair B recipe (no mining) or the Exp24 recipe (--u1-loss mined --mine-mode full). The
  forward pass, the preference schedule (15 annealed preferences per step) and the loss L = sum_p lambda_R L_R + lambda_U1
  L_U1 + lambda_U2 L_U2 (mean over p) are unchanged; gradients are accumulated preference by preference (one graph per
  preference; identical to the joint graph because the B_all path has no BatchNorm / dropout -- verified) and each
  objective is differentiated only w.r.t. its permitted parameters, then ONE optimiser step:
      L_R  -> base M1 + base M2 (every non-adapter encoder parameter) + R adapters of M1 and M2 + heads r1, r2
      L_U1 -> base M1 + U adapters of M1 (= U1) + head u1      (all L_U1 terms: NT-Xent, mined term if any, CLUB)
      L_U2 -> base M2 + U adapters of M2 (= U2) + head u2      (NT-Xent, CLUB)
  Base and head gradients are numerically identical to unrestricted STEER; only the cross-objective ADAPTER gradients are
  removed. CLUB: L_U1 contains 0.5 max(0, CLUB(z_u1, z_r1.detach())) -- it depends on z_u1 (so on base M1, the U1 AND R
  adapters through the forward mix, head u1) and on the critic; under exclusive routing it follows L_U1 (R adapters
  excluded); the critic keeps its own optimiser and training step (unchanged). Checkpoint exp27_cond_<variant>_s<seed>.
  --routing none: the same per-preference accumulation WITHOUT routing (unrestricted control with an identical code path).
  --u1-form unified (with mining): the Exp26 one-softmax U1 objective -- adopted as the STEER V2 U1 objective from 2026-12-14.

Exp14 (training-set size; same flags as exp11 otherwise): --extra-train DIR appends the 7,200 extra training pairs of
exp14_datascale (metadata_train_extra.json) to the original 2,400; --samples-per-epoch N draws N training pairs per
epoch without replacement (RandomSampler num_samples=N), so 9,600 pairs at N = 2400 give exactly the original number
of optimiser updates, epochs, validation cadence and learning-rate / preference schedules. --save-epochs E ... also
saves epEEE_* weights and reference embeddings ref_epEEE.pt at those epochs (milestone probes). Checkpoint
exp14_cond_<variant>_s<seed>.

--cwes (fixed 2026-12-11 before any run that uses it): component-wise early-stopping checkpoint.
Each SSL component k in {R, U1, U2} is tracked by its own-vertex validation loss (the arm's loss at lambda = vertex k,
logged every epoch on the 200 validation records), smoothed with a trailing 5-epoch mean. A component counts until it
stops improving: whenever ANY component's smoothed loss reaches a new minimum (by more than 0.2 % relative), the model
is saved as cwes_*. The final cwes_* is therefore the last epoch at which some not-yet-overfitting component still
improved; components past their minimum (e.g. the overfitting cross-modal R loss) no longer move the choice.
best_* (lowest mean objective) and the final epoch are still saved; nothing in training changes.
For the training-matched references (2026-12-12) the same rule runs on --arm fixed / off: the tracked components are
the losses the arm actually trains (validation parts L_R / L_U1 / L_U2 with non-zero weight; all three for off).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATA, PREFS, LAM_CLUB, LORA_RANK, LORA_ALPHA, LORA_LR_MULT, ANNEAL_Q, SIMPLEX_SIDE, schedule_prefs,  # noqa: E402
                    build, trunk, head, mix, reference_embeddings, lam_key)
from pareto_ssl.losses import nt_xent, infonce_cross                       # noqa: E402
from pareto_ssl.datasets import TrifeatureTrainDataset, N_TRAIN, _EVAL     # noqa: E402
from pareto_ssl.benchmark import set_seed, simplex_grid, anneal_simplex    # noqa: E402
from lib.paths import run_dir                                              # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp37_unique_objectives"))
import objectives37 as O37                                                 # noqa: E402  (Experiment 37 objectives)
from common import load                                                    # noqa: E402

LORA_KEYS = ("A_r", "B_r", "A_u", "B_u")
GRID = simplex_grid(SIMPLEX_SIDE)


class IndexedViews(TrifeatureTrainDataset):
    """training views plus the record index (exp13: looks up the label-free shape embedding of the batch)."""
    def __getitem__(self, idx):
        return super().__getitem__(idx), idx


class MinedViews(TrifeatureTrainDataset):
    """exp22: training views, the record index, ONE extra augmented M1 view of the mined partner (own image if none) and
    the partner index (-1 = no partner)."""
    def __init__(self, data_dir, partners):
        super().__init__(data_dir)
        self.partners = partners

    def __getitem__(self, idx):
        from pareto_ssl.datasets import _remap, _aug_for, PAIR
        p = int(self.partners[idx])
        r = self.records[p if p >= 0 else idx]
        img = Image.open(_remap(r["M1_path"], self.data_dir)).convert("RGB")
        if XRES_ON:                                       # exp41: the partner's own M2 view, for its cross-modal residual
            img2 = Image.open(_remap(r["M2_path"], self.data_dir)).convert("RGB")
            return super().__getitem__(idx), idx, _aug_for(PAIR[0])(img), p, _aug_for(PAIR[1])(img2)
        return super().__getitem__(idx), idx, _aug_for(PAIR[0])(img), p


class ExpandedTrain(TrifeatureTrainDataset):
    """the original training split plus the exp14 extra pairs (absolute image paths; same augmentation)."""
    def __init__(self, data, extra_dir):
        super().__init__(data)
        extra = json.load(open(os.path.join(extra_dir, "metadata_train_extra.json")))
        root = os.path.abspath(extra_dir)
        self.records = list(self.records) + [dict(r, M1_path=os.path.join(root, r["M1_path"]), M2_path=os.path.join(root, r["M2_path"]))
                                             for r in extra]


class MinedExpanded(ExpandedTrain):
    """exp24: the 9,600 training pairs (ExpandedTrain order) with, per item, the record index, ONE extra augmented M1 view of
    its mined full-set partner (own image if none) and the partner index (-1 = none)."""
    def __init__(self, data, extra_dir, partners):
        super().__init__(data, extra_dir)
        self.partners = partners

    def __getitem__(self, idx):
        from pareto_ssl.datasets import _remap, _aug_for, PAIR
        p = int(self.partners[idx])
        r = self.records[p if p >= 0 else idx]
        img = Image.open(_remap(r["M1_path"], self.data_dir)).convert("RGB")
        if XRES_ON:                                       # exp41: the partner's own M2 view, for its cross-modal residual
            img2 = Image.open(_remap(r["M2_path"], self.data_dir)).convert("RGB")
            return super().__getitem__(idx), idx, _aug_for(PAIR[0])(img), p, _aug_for(PAIR[1])(img2)
        return super().__getitem__(idx), idx, _aug_for(PAIR[0])(img), p


class EvalViews(TrifeatureTrainDataset):
    def __init__(self, data, lo, hi):
        super().__init__(data, n_train=hi)
        self.records = self.records[lo:hi]


U1_SHAPE_SIM = None       # exp13: (B, B) shape-embedding cosine of the current training batch, else None (original loss)
U1_MODE, SHAPE_TEMP, NN_ALPHA, NN_THRESH, NN_LAST = "shapeneg", 0.1, 0.0, 0.5, None   # exp18 (set in main)
LAM_CLUB_U1 = LAM_CLUB    # exp20: weight of the U1 CLUB term (set in main)
CAPTURE_U1ORIG = False    # exp25 audit only: when True, objective() also stores U1ORIG_TERM (never during training)
U1ORIG_TERM = None        # exp25 audit: the ORIGINAL L_U1 share (NT-Xent + CLUB, lambda_U1-weighted) of the last objective()
MINED_TERM = None         # exp25: the mined-positive share of the last objective() value (tensor), for gradient routing
CAPTURE_TERMS = False     # exp27: objective() stores OBJ_TERMS = (lambda_R L_R, lambda_U1 L_U1, lambda_U2 L_U2) of a one-preference call
OBJ_TERMS = None
U1_FORM = None            # exp26: None (current two-term) | mineonly | unified | unifiedconf
CLUB_OFF = False          # exp29 --lam-club 0: no CLUB term and no critic training (the only change of arm C1)
FIXED = {"Rh": (0.5, 0.25, 0.25), "U1h": (0.25, 0.5, 0.25), "U2h": (0.25, 0.25, 0.5)}   # exp29 mixed-preference specialists
MINED_IDX = None          # exp26: (batch record indices, partner indices, partner confidence) of the current step
U1_PARTS = None           # exp26 audit: (instance-associated term, mined-associated term) of the last objective()
MINED_P = None            # exp22 full/mutual/fullsub: (partner M1 views on device, has-partner mask)
# Experiment 37 (unique-objective redesign; defaults leave every earlier experiment unchanged)
U_OBJ = "contrastive"     # residual: L_Uk = || u_k - stopgrad(e_k) ||^2 on unit vectors (objectives37.residual_loss)
RES_T = None              # (targets M1, targets M2): (9600 training pairs + 200 validation records, d) unit vectors
RES_IDX = None            # global target rows of the current batch (training: record index; validation: 9600 + offset)
COV_G = 0.0               # gamma of the asymmetric cross-covariance penalty inside each L_Uk
COVREF = None             # trained-reference control: (frozen model dict, its fixed preference)
# Experiment 38 (end-to-end residual pathway): u_k = proj_uk(h_k - alpha * stopgrad(P_k(r_k))), P_k = m["pred_k"] (linear)
RESID_ON = False          # the pathway exists (m has pred_1 / pred_2)
FAST = None               # exp40 / exp41: dict of the optimised-step configuration (steer_v2/exp40_fast_club/fast40.py), else None
XRES_ON, XRES_ALPHA = False, 0.0   # exp41: cross-modal residual e_1 = h_1 - alpha sg(P_21(h_2)), e_2 = h_2 - alpha sg(P_12(h_1))
RESID_ALPHA = 0.0         # alpha(t): residualisation strength (1 at inference for residual models; lambda-independent)
TBH = None                # exp43 Stage A: TensorBoard monitoring hook (steer_v2/exp43_disentangle/hookA.py); None = inert


def resid(m, h, zr, k):
    """e = h - alpha * stopgrad(P_k(r)): no gradient reaches P_k or the shared head through the predicted component."""
    if not RESID_ON or RESID_ALPHA == 0.0:
        return h
    return h - RESID_ALPHA * m[f"pred_{k}"](zr).detach()


def alpha_schedule(kind, t):
    """Exp38 prespecified schedules, t = training fraction in [0, 1]."""
    if kind == "immediate":
        return 1.0
    if kind == "delayed":
        return 0.0 if t <= 0.1 else 1.0
    if kind == "progressive":
        return 0.0 if t <= 0.1 else (1.0 if t >= 0.3 else (t - 0.1) / 0.2)
    return 0.0                                            # noresid: the NoCLUB reference with a shadow predictor
ORACLE_J = None           # exp19: (j_ab, j_ba, has) label-chosen cross-shape same-U1 partners of the current batch


def shape_ntxent(z1, z2, S_img, temperature=0.1, w_temperature=0.1):
    """NT-Xent with negatives weighted by image-level shape similarity (positives unchanged, sum of weights = n_neg)."""
    B = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.T) / temperature
    idx = torch.cat([torch.arange(B), torch.arange(B)]).to(z.device)
    pos = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    ar = torch.arange(2 * B, device=z.device)
    neg = torch.ones(2 * B, 2 * B, dtype=torch.bool, device=z.device)
    neg[ar, ar] = False
    neg[ar, pos] = False
    Ws = S_img[idx][:, idx] / w_temperature
    Ws = Ws.masked_fill(~neg, float("-inf"))
    w = torch.softmax(Ws, dim=1) * neg.sum(1, keepdim=True)                     # mean weight 1 over negatives
    log_den = torch.logsumexp(torch.where(neg, sim + torch.log(w.clamp_min(1e-12)), torch.full_like(sim, float("-inf"))), dim=1)
    s_pos = sim[ar, pos]
    return (torch.logaddexp(s_pos, log_den) - s_pos).mean()


def oracle_at_precision(lab_u, lab_r, p, gen):
    """exp22 control: per anchor, with probability p a random same-U1 / different-R batch image, else a random
    different-U1 / different-R one (both directions use the same partner, as the label-free batch miner)."""
    B = len(lab_u)
    good = (lab_u[:, None] == lab_u[None]) & (lab_r[:, None] != lab_r[None])
    bad = (lab_u[:, None] != lab_u[None]) & (lab_r[:, None] != lab_r[None])
    u = torch.rand(B, B, generator=gen).to(lab_u.device)
    jg, jb = u.masked_fill(~good, -1.0).argmax(1), u.masked_fill(~bad, -1.0).argmax(1)
    pick = (torch.rand(B, generator=gen).to(lab_u.device) < p) & good.any(1)
    j = torch.where(pick, jg, jb)
    return j, j, good.any(1) | bad.any(1)


def oracle_partners(lab_u, lab_r, gen):
    """exp19: for every anchor, a random batch index with the same U1 and a different R (two independent draws)."""
    B = len(lab_u)
    cand = (lab_u[:, None] == lab_u[None]) & (lab_r[:, None] != lab_r[None])
    has = cand.any(1)
    out = []
    for _ in range(2):
        u = torch.rand(B, B, generator=gen, device="cpu").to(lab_u.device)
        out.append(u.masked_fill(~cand, -1.0).argmax(1))
    return out[0], out[1], has


def nn_positive(z1, z2, S_img, thresh=0.5, temperature=0.1, oracle=None):
    """exp18: cross-image positives with a different shape. z1, z2 = L2-normalised u1 projections of the two views (B, d);
    S_img = (B, B) label-free shape cosine. Returns the symmetric loss and the chosen partner of each view-1 anchor."""
    B = z1.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=z1.device)
    cand = (S_img < thresh) & ~eye
    with torch.no_grad():
        if oracle is not None:
            j_ab, j_ba, has = oracle
        else:
            j_ab = (z1 @ z2.T).masked_fill(~cand, float("-inf")).argmax(1)
            j_ba = (z2 @ z1.T).masked_fill(~cand, float("-inf")).argmax(1)
            has = cand.any(1)
    la = (z1 @ z2.T / temperature).masked_fill(eye, float("-inf"))
    lb = (z2 @ z1.T / temperature).masked_fill(eye, float("-inf"))
    if not bool(has.any()):
        return z1.sum() * 0.0, j_ab
    ce = torch.nn.functional.cross_entropy
    return 0.5 * (ce(la[has], j_ab[has]) + ce(lb[has], j_ba[has])), j_ab


def objective(m, views, prefs, uniform, device, comps=False):
    """Mean over prefs of the per-preference STEER loss (benchmark.py:1386-1441, verbatim maths)."""
    global NN_LAST
    x = [views[0][0], views[0][1], views[1][0], views[1][1]]
    f1a, f1b, f2a, f2b = [trunk(m[e], v.to(device)) for e, v in zip(("enc_m1",) * 2 + ("enc_m2",) * 2, x)]
    global MINED_TERM, U1ORIG_TERM, U1_PARTS, OBJ_TERMS
    fxp = trunk(m["enc_m1"], MINED_P[0]) if (U1_MODE == "mined_full" and MINED_P is not None and U1_SHAPE_SIM is not None and U_OBJ != "residual") else None
    if U_OBJ == "residual":
        idx = torch.as_tensor(RES_IDX, device=device)
        tgt1, tgt2 = RES_T[0][idx], RES_T[1][idx]
    if COV_G > 0 and COVREF is not None:              # exp37 trained-reference control: frozen shared heads at their own preference
        with torch.no_grad():
            (ra, rb), (rc, rd) = mix(COVREF[1])
            ref1 = COVREF[0]["proj_r1"](head(COVREF[0]["enc_m1"], trunk(COVREF[0]["enc_m1"], x[0].to(device)), ra, rb))
            ref2 = COVREF[0]["proj_r2"](head(COVREF[0]["enc_m2"], trunk(COVREF[0]["enc_m2"], x[2].to(device)), rc, rd))
    tot, parts, mined_acc, u1o_acc = 0.0, {}, None, 0.0
    for lam in prefs:
        (a, b), (c, d) = mix(lam)
        h1a, h1b = head(m["enc_m1"], f1a, a, b), head(m["enc_m1"], f1b, a, b)
        h2a, h2b = head(m["enc_m2"], f2a, c, d), head(m["enc_m2"], f2b, c, d)
        zr1, zr2 = m["proj_r1"](h1a), m["proj_r2"](h2a)
        if XRES_ON and XRES_ALPHA > 0:                   # exp41: unique heads read the cross-modal residual
            zu1, zu1b = m["proj_u1"](h1a - XRES_ALPHA * m["pred_21"](h2a).detach()), m["proj_u1"](h1b - XRES_ALPHA * m["pred_21"](h2b).detach())
            zu2, zu2b = m["proj_u2"](h2a - XRES_ALPHA * m["pred_12"](h1a).detach()), m["proj_u2"](h2b - XRES_ALPHA * m["pred_12"](h1b).detach())
        elif RESID_ON and RESID_ALPHA > 0:               # exp38: unique heads read the residual (each view with its own r)
            zu1, zu1b = m["proj_u1"](resid(m, h1a, zr1, 1)), m["proj_u1"](resid(m, h1b, m["proj_r1"](h1b), 1))
            zu2, zu2b = m["proj_u2"](resid(m, h2a, zr2, 2)), m["proj_u2"](resid(m, h2b, m["proj_r2"](h2b), 2))
        else:
            zu1, zu1b = m["proj_u1"](h1a), m["proj_u1"](h1b)
            zu2, zu2b = m["proj_u2"](h2a), m["proj_u2"](h2b)
        L_R = infonce_cross(zr1, zr2)
        if U_OBJ == "residual":                          # exp37: residual regression replaces the unique contrastive objective
            nt, l_nn = O37.residual_loss(zu1, zu1b, tgt1), zu1.new_zeros(())
        elif U1_SHAPE_SIM is None:
            nt = nt_xent(zu1, zu1b)
        elif U1_MODE == "shapeneg":
            nt = shape_ntxent(zu1, zu1b, U1_SHAPE_SIM, w_temperature=SHAPE_TEMP)
        elif U1_MODE == "mined_full" and U1_FORM is not None:   # exp26: one U1 contrastive objective
            hp = head(m["enc_m1"], fxp, a, b)
            zp = m["proj_u1"](resid(m, hp, m["proj_r1"](hp), 1))
            nt, ti, tm = unified_u1(zu1, zu1b, zp, MINED_P[1], MINED_IDX[0], MINED_IDX[1], U1_FORM, NN_ALPHA, MINED_IDX[2], parts=True)
            U1_PARTS = (ti, tm) if CAPTURE_U1ORIG else None      # audit only (holds the graph)
            l_nn = tm
        elif U1_MODE == "mined_full":                    # exp22: partner image outside the batch (extra M1 forward)
            has = MINED_P[1]
            zp = m["proj_u1"](head(m["enc_m1"], fxp, a, b))         # partner trunk computed once per step
            if bool(has.any()):
                tgt = torch.arange(len(has), device=zp.device)[has]
                ce = torch.nn.functional.cross_entropy
                l_nn = 0.5 * (ce(zu1[has] @ zp.T / 0.1, tgt) + ce(zu1b[has] @ zp.T / 0.1, tgt))
            else:
                l_nn = zp.sum() * 0.0
            nt_i = nt_xent(zu1, zu1b)
            nt = nt_i + NN_ALPHA * l_nn
            if CAPTURE_U1ORIG:                                       # exp26 audit of the current two-term form
                U1_PARTS = (nt_i, NN_ALPHA * l_nn)
            wm = (1.0 / 3.0 if uniform else lam[1]) * NN_ALPHA * l_nn       # this preference's mined share of the objective
            mined_acc = wm if mined_acc is None else mined_acc + wm
        else:                                            # exp18 nnpos / exp19 oracle / exp22 batch + oracle
            l_nn, NN_LAST = nn_positive(zu1, zu1b, U1_SHAPE_SIM, NN_THRESH, oracle=ORACLE_J if U1_MODE in ("oracle", "mined") else None)
            nt = nt_xent(zu1, zu1b) + NN_ALPHA * l_nn
        ct = FAST["club_target"] if FAST is not None else "own"          # exp42 cross-modal CLUB targets (validation objective too)
        if FAST is not None and FAST.get("fcl"):          # STEER-FactorCL-C1: the validation objective logs the SSL terms only
            ct = None
        t1_, t2_ = {"own": (zr1, zr2), "other_r": (zr2, zr1), "other_h": (h2a, h1a), None: (zr1, zr2)}[ct]
        c1, c2 = (zu1.new_zeros(()), zu2.new_zeros(())) if (CLUB_OFF or ct is None) else (m["club_1"](zu1, t1_.detach()), m["club_2"](zu2, t2_.detach()))
        L_U1 = nt + LAM_CLUB_U1 * torch.clamp(c1, min=0.0)
        if CAPTURE_U1ORIG:
            u1o_acc = u1o_acc + (1.0 / 3.0 if uniform else lam[1]) * (L_U1 - (NN_ALPHA * l_nn if U1_MODE == "mined_full" and U1_SHAPE_SIM is not None else 0.0))
        L_U2 = (O37.residual_loss(zu2, zu2b, tgt2) if U_OBJ == "residual" else nt_xent(zu2, zu2b)) + LAM_CLUB * torch.clamp(c2, min=0.0)
        if COV_G > 0:                                    # exp37: asymmetric cross-covariance penalty, part of each L_Uk
            cv1 = O37.cov_loss(ref1 if COVREF is not None else zr1, zu1, "asym"); cv2 = O37.cov_loss(ref2 if COVREF is not None else zr2, zu2, "asym")
            L_U1, L_U2 = L_U1 + COV_G * cv1, L_U2 + COV_G * cv2
            if comps:
                parts["L_cov1"] = parts.get("L_cov1", 0.0) + float(cv1) / len(prefs); parts["L_cov2"] = parts.get("L_cov2", 0.0) + float(cv2) / len(prefs)
        pl = (L_R + L_U1 + L_U2) / 3.0 if uniform else lam[0] * L_R + lam[1] * L_U1 + lam[2] * L_U2
        tot = tot + pl
        if CAPTURE_TERMS:
            w_ = (1.0 / 3.0,) * 3 if uniform else lam             # the same weights as `pl` (uniform: exp29 A1 / A3)
            OBJ_TERMS = (w_[0] * L_R, w_[1] * L_U1, w_[2] * L_U2)
        if comps:
            parts[lam_key(lam)] = float(pl)
            for k, v in (("L_R", L_R), ("L_U1", L_U1), ("L_U2", L_U2), ("CLUB_U1", c1), ("CLUB_U2", c2)):
                parts[k] = parts.get(k, 0.0) + float(v) / len(prefs)
    MINED_TERM = None if mined_acc is None else mined_acc / len(prefs)
    U1ORIG_TERM = u1o_acc / len(prefs) if CAPTURE_U1ORIG else None
    return tot / len(prefs), parts


def unified_u1(z1, z2, zp, has, bidx, pidx, form, alpha, conf=None, temperature=0.1, parts=False):
    """exp26: one softmax per anchor view over [z1; z2; zp] (2B instance views + B partner views).
    Returns the loss (mean over the 2B anchor views) and, if parts, the instance- and mined-positive terms separately."""
    B = z1.shape[0]
    dev = z1.device
    Z = torch.cat([z1, z2, zp], 0)                                   # (3B, d)
    A_ = torch.cat([z1, z2], 0)                                      # anchors (2B, d)
    sim = A_ @ Z.T / temperature                                     # (2B, 3B)
    r = torch.arange(2 * B, device=dev)
    img = torch.cat([torch.arange(B, device=dev)] * 2)               # batch image of each anchor row
    inst_col = torch.cat([torch.arange(B, 2 * B, device=dev), torch.arange(0, B, device=dev)])
    mined_col = 2 * B + img
    bi, pi = bidx.to(dev), pidx.to(dev)
    col_img = torch.cat([bi, bi, torch.where(pi >= 0, pi, bi)])      # record id behind every candidate column (no partner: own image)
    anchor_img, partner_img = bi[img], pi[img]
    same_anchor = col_img[None] == anchor_img[:, None]               # columns showing the anchor's own image
    same_partner = (col_img[None] == partner_img[:, None]) & (partner_img[:, None] >= 0)
    excl = same_anchor | same_partner                                # identical images: never negatives
    keep = ~excl
    keep[r, r] = False                                               # the anchor itself
    hasr = has.to(dev)[img]
    keep[r, mined_col] = hasr                                        # the partner view itself (positive)
    if form != "mineonly":
        keep[r, inst_col] = True                                     # the other view (positive)
    logp = sim.masked_fill(~keep, float("-inf")).log_softmax(1)
    lp_inst = logp[r, inst_col]
    lp_mined = torch.where(hasr, logp[r, mined_col], torch.zeros_like(lp_inst))
    if form == "mineonly":
        t_inst, t_mined = torch.zeros_like(lp_inst), -2.0 * lp_mined
    else:
        w = alpha * (conf.to(dev)[img] if form == "unifiedconf" else 1.0)
        t_inst, t_mined = -lp_inst, -w * lp_mined
    loss = (t_inst + t_mined).mean()
    return (loss, t_inst.mean(), t_mined.mean()) if parts else loss


def exclusive_groups(m):
    """exp27: parameters each objective may update (exclusive adapter routing, unrestricted base / backbone)."""
    ad = ("A_r", "B_r", "A_u", "B_u")
    base = {e: [p for n, p in m[e].named_parameters() if not any(k in n for k in ad)] for e in ("enc_m1", "enc_m2")}
    rad = {e: [p for n, p in m[e].named_parameters() if any(k in n for k in ("A_r", "B_r"))] for e in ("enc_m1", "enc_m2")}
    uad = {e: [p for n, p in m[e].named_parameters() if any(k in n for k in ("A_u", "B_u"))] for e in ("enc_m1", "enc_m2")}
    return {"R": base["enc_m1"] + base["enc_m2"] + rad["enc_m1"] + rad["enc_m2"] + list(m["proj_r1"].parameters()) + list(m["proj_r2"].parameters()),
            "U1": base["enc_m1"] + uad["enc_m1"] + list(m["proj_u1"].parameters()),
            "U2": base["enc_m2"] + uad["enc_m2"] + list(m["proj_u2"].parameters())}


def exclusive_step(m, views, prefs, uniform, device, groups, scale, exclusive=True):
    """exp27: accumulate the routed gradients preference by preference into .grad (no optimiser step). Returns the loss value.
    exclusive=False: the same per-preference accumulation without routing (unrestricted STEER, memory-efficient)."""
    global CAPTURE_TERMS, OBJ_TERMS
    tot = 0.0
    for lam in prefs:
        if not exclusive:
            l1, _ = objective(m, views, [lam], uniform, device)
            (l1 * scale).backward()
            tot += float(l1) * scale
            del l1
            continue
        CAPTURE_TERMS = True
        l1, _ = objective(m, views, [lam], uniform, device)
        CAPTURE_TERMS = False
        terms, OBJ_TERMS = OBJ_TERMS, None
        for t, gname in zip(terms, ("R", "U1", "U2")):
            ps = groups[gname]
            if TBH is not None:                       # exp43 monitoring: read-only (raw gradients on diagnostic steps)
                TBH.pre_term(gname, t, scale)
            gs = torch.autograd.grad(t * scale, ps, retain_graph=gname != "U2", allow_unused=True)
            if TBH is not None:
                TBH.term(gname, t, lam, ps, gs)
            for q, g_ in zip(ps, gs):
                if g_ is not None:
                    q.grad = g_.clone() if q.grad is None else q.grad + g_
        tot += float(l1) * scale
        del l1, terms
    return torch.tensor(tot)


def route_groups(m):
    """exp25: parameter groups of the M1 path (name -> list of parameters)."""
    g = {"backbone": [], "final_linear": [], "R_adapters": [], "U1_adapters": []}
    for n, p in m["enc_m1"].named_parameters():
        if any(k in n for k in ("A_u", "B_u")):
            g["U1_adapters"].append(p)
        elif any(k in n for k in ("A_r", "B_r")):
            g["R_adapters"].append(p)
        elif n.startswith("classifier."):
            g["final_linear"].append(p)
        else:
            g["backbone"].append(p)
    g["head_r1"] = list(m["proj_r1"].parameters()); g["head_u1"] = list(m["proj_u1"].parameters())
    return g


ROUTES = {"u1ad_head": ("U1_adapters", "head_u1"), "u1ad": ("U1_adapters",)}


def critic_step(m, opt, views, prefs, device):
    with torch.no_grad():
        f1a, f2a = trunk(m["enc_m1"], views[0][0].to(device)), trunk(m["enc_m2"], views[1][0].to(device))
        u1, r1, u2, r2 = [], [], [], []
        for lam in prefs:
            (a, b), (c, d) = mix(lam)
            h1, h2 = head(m["enc_m1"], f1a, a, b), head(m["enc_m2"], f2a, c, d)
            u1.append(m["proj_u1"](h1)); r1.append(m["proj_r1"](h1))
            u2.append(m["proj_u2"](h2)); r2.append(m["proj_r2"](h2))
    opt.zero_grad()
    cl = m["club_1"].learning_loss(torch.cat(u1), torch.cat(r1)) + m["club_2"].learning_loss(torch.cat(u2), torch.cat(r2))
    cl.backward(); opt.step()
    return float(cl.item())


@torch.no_grad()
def eval_objective(m, ds, prefs, uniform, report, device):
    """Validation objective over `prefs`, plus the per-preference loss at every `report` preference."""
    for v in m.values():
        v.eval()
    torch.manual_seed(0)
    tot, per, n = 0.0, {}, 0
    global RES_IDX
    ids = getattr(ds, "exp37_ids", None)
    for bi, views in enumerate(DataLoader(ds, batch_size=100, shuffle=False, num_workers=4)):
        if U_OBJ == "residual":
            RES_IDX = ids[bi * 100: bi * 100 + len(views[0][0])]
        t, _ = objective(m, views, prefs, uniform, device)
        _, p = objective(m, views, report, uniform, device, comps=True)
        tot += float(t); n += 1
        for k, v in p.items():
            per[k] = per.get(k, 0.0) + v
    for v in m.values():
        v.train()
    RES_IDX = None
    return {"total": tot / n, **{k: v / n for k, v in per.items()}}


def pred_step(m, opt_p, views, prefs, device):
    """exp38: ONE Adam step of the predictors on MSE(stopgrad(h_k), P_k(stopgrad(r_k))), pooled over the step's preferences
    (view a of each modality). Only P_k is updated. Returns the mean per-sample squared error over the two modalities."""
    with torch.no_grad():
        f1, f2 = trunk(m["enc_m1"], views[0][0].to(device)), trunk(m["enc_m2"], views[1][0].to(device))
        H1, R1, H2, R2 = [], [], [], []
        for lam_ in prefs:
            (a_, b_), (c_, d_) = mix(lam_)
            h1_, h2_ = head(m["enc_m1"], f1, a_, b_), head(m["enc_m2"], f2, c_, d_)
            H1.append(h1_); R1.append(m["proj_r1"](h1_)); H2.append(h2_); R2.append(m["proj_r2"](h2_))
        H1, R1, H2, R2 = (torch.cat(x) for x in (H1, R1, H2, R2))
    opt_p.zero_grad()
    lp = ((m["pred_1"](R1) - H1) ** 2).sum(1).mean() + ((m["pred_2"](R2) - H2) ** 2).sum(1).mean()
    lp.backward(); opt_p.step()
    return float(lp) / 2


@torch.no_grad()
def resid_diag(m, ds, device):
    """exp38 per-epoch: on validation images at the centroid, per modality: held-out predictor MSE (per sample), mean norms of
    h, P(r) and e = h - P(r) (alpha = 1), ||e|| / ||h||, and the variance of h explained by P(r)."""
    for v in m.values():
        v.eval()
    X = next(iter(DataLoader(ds, batch_size=200, shuffle=False, num_workers=4)))
    out = {}
    (a_, b_), (c_, d_) = mix(PREFS["C"])
    for k, (enc, x, w) in ((1, ("enc_m1", X[0][0], (a_, b_))), (2, ("enc_m2", X[1][0], (c_, d_)))):
        h = head(m[enc], trunk(m[enc], x.to(device)), *w); s = m[f"pred_{k}"](m[f"proj_r{k}"](h)); e = h - s
        out[f"m{k}"] = dict(pred_val_mse=float(((s - h) ** 2).sum(1).mean()), norm_h=float(h.norm(dim=1).mean()), norm_pred=float(s.norm(dim=1).mean()),
                            norm_resid=float(e.norm(dim=1).mean()), resid_ratio=float((e.norm(dim=1) / h.norm(dim=1)).mean()),
                            r2_h_from_pred=float(1 - ((h - s) ** 2).sum() / ((h - h.mean(0)) ** 2).sum()))
    for v in m.values():
        v.train()
    return out


@torch.no_grad()
def xres_diag(m, ds, device):
    """exp41 per-epoch, validation images at the centroid: held-out predictor MSE and R^2 of h_k from the cross-modal prediction,
    norms of h, prediction and e (alpha = 1), ||e|| / ||h||."""
    for v in m.values():
        v.eval()
    X = next(iter(DataLoader(ds, batch_size=200, shuffle=False, num_workers=4)))
    (a_, b_), (c_, d_) = mix(PREFS["C"])
    h1 = head(m["enc_m1"], trunk(m["enc_m1"], X[0][0].to(device)), a_, b_); h2 = head(m["enc_m2"], trunk(m["enc_m2"], X[1][0].to(device)), c_, d_)
    out = {}
    for k, h, s in ((1, h1, m["pred_21"](h2)), (2, h2, m["pred_12"](h1))):
        e = h - s
        out[f"m{k}"] = dict(pred_val_mse=float(((s - h) ** 2).sum(1).mean()), norm_h=float(h.norm(dim=1).mean()), norm_pred=float(s.norm(dim=1).mean()),
                            norm_resid=float(e.norm(dim=1).mean()), resid_ratio=float((e.norm(dim=1) / h.norm(dim=1)).mean()),
                            r2_h_from_pred=float(1 - ((h - s) ** 2).sum() / ((h - h.mean(0)) ** 2).sum()))
    for v in m.values():
        v.train()
    return out


def dw_ratio(enc):
    if not hasattr(getattr(enc, "classifier", None), "A_r"):          # plain AlexNet / ResNet-18 (exp17): no LoRA
        return None
    l = enc.classifier
    w = float(l.linear.weight.norm())
    return {"r": float((l.scale * l.A_r @ l.B_r).norm()) / w, "u": float((l.scale * l.A_u @ l.B_u).norm()) / w}


def main():
    global U1_SHAPE_SIM, U1_MODE, SHAPE_TEMP, NN_ALPHA, NN_THRESH, ORACLE_J, LAM_CLUB_U1, MINED_P, MINED_TERM, U1_FORM, MINED_IDX, LAM_CLUB, CLUB_OFF
    global U_OBJ, RES_T, RES_IDX, COV_G, COVREF, RESID_ON, RESID_ALPHA, FAST, XRES_ON, XRES_ALPHA
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["cond", "fixed", "off"], required=True)
    ap.add_argument("--lam", choices=list(PREFS) + list(FIXED), default=None, help="fixed arm (exp29: also the plain `off` specialist)")
    ap.add_argument("--loss-weight", choices=["pref", "uniform"], default="pref", help="exp29 ablation A: uniform = (L_R + L_U1 + L_U2) / 3")
    ap.add_argument("--base-lr-mult", type=float, default=None,
                    help="exp29 / Experiment 31C: learning-rate multiplier of the BASE encoder parameters only (adapters and heads keep "
                         "their original rates); also logs the per-epoch parameter-update norms of base / adapters / heads")
    ap.add_argument("--lam-club", type=float, default=None, help="exp29 ablation C: CLUB weight of BOTH unique objectives (0 = CLUB off)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--exp", choices=["exp08", "exp09", "exp10", "exp10a", "exp11", "exp13", "exp14", "exp17", "exp18", "exp19", "exp20", "exp22", "exp24", "exp25", "exp26", "exp27", "exp29", "exp37", "exp38", "exp40", "exp41", "exp42"], default="exp08",
                    help="exp37 = the exp29 recipe (arm D: all-layer LoRA, 9,600 pairs, mined unified U1, exclusive routing, PaLoRA) with the "
                         "Exp37 unique-objective options below")
    ap.add_argument("--resid-schedule", choices=["noresid", "immediate", "delayed", "progressive"], default=None,
                    help="exp38: residual pathway schedule alpha(t) (noresid = NoCLUB reference with a shadow predictor)")
    ap.add_argument("--pred-lr", type=float, default=1e-3, help="exp38: Adam lr of the linear shared-component predictors (constant)")
    ap.add_argument("--dry-run", action="store_true", help="TEST ONLY (exp37 smoke): allow a shorter budget than the exp29 recipe")
    ap.add_argument("--u-objective", choices=["contrastive", "residual"], default="contrastive", help="exp37: residual regression onto --res-targets")
    ap.add_argument("--res-targets", default=None, help="exp37: npz from prep37.py (train_v/train_t: 9,600 pairs in trainer order; valid_v/valid_t: 200)")
    ap.add_argument("--cov-gamma", type=float, default=0.0, help="exp37: weight of the asymmetric cross-covariance penalty inside each L_Uk")
    ap.add_argument("--cov-gamma-from", default=None, help="exp37: calib37.py json; with --cov-level picks gamma")
    ap.add_argument("--cov-level", choices=["weak", "moderate", "strong"], default=None)
    ap.add_argument("--cov-ref", default=None, help="exp37 trained-reference control: checkpoint dir (cwes) of a frozen fixed-preference model")
    ap.add_argument("--routing", choices=["exclusive", "none"], default=None,
                    help="exp27: exclusive objective-specific adapter routing, or none (unrestricted; same per-preference accumulation)")
    ap.add_argument("--u1-form", choices=["mineonly", "unified", "unifiedconf"], default=None, help="exp26: one U1 contrastive objective")
    ap.add_argument("--prefs-per-step", type=int, default=None, help="cond: sample K of the scheduled preferences per step")
    ap.add_argument("--route", choices=["u1ad_head", "u1ad"], default=None, help="exp25: parameters the mined term may update")
    ap.add_argument("--mine-mode", choices=["batch", "full", "mutual", "fullsub", "oracle"], default=None, help="exp22 partner rule")
    ap.add_argument("--oracle-prec", type=float, default=None, help="exp22 oracle: probability of a correct partner")
    ap.add_argument("--club-u1", type=float, default=None, help="exp20: weight of the U1 CLUB term (default 0.5 = LAM_CLUB)")
    ap.add_argument("--encoder", choices=["lora_alexnet", "alexnet", "resnet18"], default="lora_alexnet",
                    help="exp17: plain AlexNet / ResNet-18 encoders for the fixed-preference diagnostic (no LoRA)")
    ap.add_argument("--placement", choices=["final", "late", "all"], default="final")
    ap.add_argument("--lora-alpha", type=float, default=LORA_ALPHA)
    ap.add_argument("--lora-lr-mult", type=float, default=LORA_LR_MULT)
    ap.add_argument("--adapter-init", choices=["steer", "palora"], default="steer")
    ap.add_argument("--pref-agg", choices=["mean", "sum"], default="mean")
    ap.add_argument("--variant", default=None, help="exp11 run tag, e.g. B_all")
    ap.add_argument("--cwes", action="store_true", help="also save the component-wise early-stopping checkpoint (cond)")
    ap.add_argument("--u1-loss", choices=["ntxent", "shapeneg", "nnpos", "oracle", "mined"], default="ntxent", help="exp13 / exp18 / exp19: U1 NT-Xent variant")
    ap.add_argument("--shape-temp", type=float, default=0.1, help="exp18: shape-weighting temperature of shapeneg (Exp13: 0.1)")
    ap.add_argument("--nn-weight", type=float, default=1.0, help="exp18 nnpos: weight A of the cross-shape positive term")
    ap.add_argument("--nn-thresh", type=float, default=0.5, help="exp18 nnpos: shape cosine below which a batch image is a candidate")
    ap.add_argument("--nn-warmup", type=int, default=10, help="exp18 nnpos: epochs of linear ramp of A from 0")
    ap.add_argument("--extra-train", default=None, help="exp14: directory with metadata_train_extra.json")
    ap.add_argument("--samples-per-epoch", type=int, default=None, help="exp14: training pairs drawn per epoch")
    ap.add_argument("--save-epochs", nargs="*", type=int, default=[], help="exp14: also save weights at these epochs")
    ap.add_argument("--schedule", choices=["steer", "fixed", "palora"], default="steer",
                    help="cond preference schedule (exp10a): steer = current annealing (default), fixed = raw grid, palora = official PaLoRA")
    ap.add_argument("--diag", action="store_true", help="exp10a: gradient diagnostics at 0/25/50/75/100%% of the steps")
    ap.add_argument("--regime", choices=["all", "stoch"], default="all",
                    help="cond: all = mean over the 15 grid preferences every step (Exp08); stoch = one sampled preference per step")
    ap.add_argument("--latent", type=int, default=512, help="encoder output dimension (V1 512)")
    ap.add_argument("--proj", type=int, default=256, help="each head's output dimension (V1 256)")
    ap.add_argument("--head-hidden", type=int, default=None, help="head hidden width (V1: = --latent)")
    g40 = ap.add_argument_group("exp40 / exp41 optimised step and CLUB variants (steer_v2/exp40_fast_club/fast40.py)")
    g40.add_argument("--batch-prefs", action="store_true", help="exp40: one stacked forward for all preferences (factored LoRA)")
    g40.add_argument("--group-backward", action="store_true", help="exp40: one autograd.grad per routed group instead of per group and preference")
    g40.add_argument("--fast-club", action="store_true", help="exp40: exact decomposition of the CLUB critic's first layer")
    g40.add_argument("--club-weight", choices=["pref", "global"], default="pref"); g40.add_argument("--club-route", choices=["base", "nobase"], default="base")
    g40.add_argument("--club-ramp", choices=["const", "progressive"], default="const"); g40.add_argument("--critic-warmup", choices=["on", "off"], default="on")
    g40.add_argument("--club-cap", type=float, default=0.0); g40.add_argument("--club-beta-max", type=float, default=None)
    g40.add_argument("--critic-steps", type=int, default=1)
    g40.add_argument("--fcl-c1", action="store_true", help="exp42: STEER-FactorCL-C1 (steer_v2/exp42_factorcl/fcl42.py): dedicated unnormalised CLUB heads, "
                     "cross-modal C1 targets without stop-gradient, conditional NCE / NCE-CLUB on views (a, b), signed CLUB, encoder-then-critic "
                     "(1 step, Adam 1e-4, recomputed inputs), within-preference negatives")
    g40.add_argument("--club-target", choices=["own", "other_r", "other_h"], default="own",
                     help="exp42: CLUB_k(u_k, sg target): own = r_k (STEER V2, within-modal); other_r = the OTHER modality's shared head; "
                          "other_h = the OTHER modality's encoder output (cross-modal CLUB)")
    g40.add_argument("--val-every", type=int, default=1, help="exp40/41: validation / train-eval objectives every N epochs (+ epoch 1 and the last); "
                     "training is unaffected (the RNG state is restored around the evaluation); best / cwes only use evaluated epochs")
    g40.add_argument("--pref-chunk", type=int, default=0, help="exp40: preferences per grouped forward/backward chunk (0 = all; exact, bounds memory)")
    g40.add_argument("--critic-chunk", type=int, default=256, help="exp40 --fast-club: rows per exact critic backward block")
    g40.add_argument("--xres-schedule", choices=["immediate", "progressive", "noresid"], default=None, help="exp41: cross-modal residual alpha(t)")
    g40.add_argument("--xres-shuffle", action="store_true", help="exp41 control G: predictors fitted on randomly re-paired (h_1, h_2)")
    ap.add_argument("--tb", default=None, help="exp43 Stage A: TensorBoard log dir (monitoring only; exp29 exclusive legacy path)")
    ap.add_argument("--tb-every", type=int, default=10, help="exp43: scalar logging interval (optimiser steps)")
    ap.add_argument("--tb-diag-every", type=int, default=200, help="exp43: routing check / update norms interval (steps)")
    a = ap.parse_args()
    EXP_NAME = a.exp
    global TBH
    if a.exp in ("exp40", "exp41", "exp42"):   # exp40 / 41 / 42 = the exp29 recipe through the optimised step (fast40.train_step)
        assert a.lam_club is not None and a.routing == "exclusive" and a.u1_form == "unified", "exp40/41: --lam-club, exclusive routing, unified U1"
        assert a.exp != "exp41" or (a.lam_club == 0 and a.xres_schedule is not None), "exp41: --lam-club 0 and --xres-schedule"
        assert a.exp == "exp41" or (a.xres_schedule is None and not a.xres_shuffle), "--xres-* belong to exp41"
        assert (a.exp != "exp42") or (a.lam_club > 0 and ((a.club_target != "own") != a.fcl_c1)), "exp42: --lam-club > 0 and exactly one of --club-target other_* / --fcl-c1"
        assert a.exp == "exp42" or (a.club_target == "own" and not a.fcl_c1), "--club-target other_* / --fcl-c1 are exp42"
        assert not a.fcl_c1 or (a.club_cap == 0 and a.club_ramp == "const" and a.club_weight == "pref" and a.club_route == "base" and a.critic_steps == 1), \
            "--fcl-c1 uses the official FactorCL optimisation: no cap, no ramp, no global weighting / nobase, 1 critic step"
        XRES_ON = a.exp == "exp41"
        FAST = dict(batch=a.batch_prefs, group=a.group_backward, fastclub=a.fast_club, club=a.lam_club > 0, beta=a.lam_club,
                    beta_max=a.lam_club if a.club_beta_max is None else a.club_beta_max, cap=a.club_cap, club_weight=a.club_weight,
                    club_route=a.club_route, club_ramp=a.club_ramp, critic_warmup=a.critic_warmup == "on", critic_steps=a.critic_steps,
                    club_alpha=1.0, xres=XRES_ON, xres_alpha=0.0, pref_chunk=a.pref_chunk, critic_chunk=a.critic_chunk, club_target=a.club_target,
                    fcl=a.fcl_c1)
        a.exp = "exp29"
    else:
        assert (a.batch_prefs, a.group_backward, a.fast_club, a.club_weight, a.club_route, a.club_ramp, a.critic_warmup, a.club_cap, a.critic_steps,
                a.xres_schedule, a.xres_shuffle, a.pref_chunk, a.val_every, a.club_target, a.fcl_c1) == (False, False, False, "pref", "base", "const", "on", 0.0, 1, None, False, 0, 1, "own", False), "exp40/41 options need --exp exp40/exp41"
    if a.exp == "exp38":                       # exp38 = the exp29 recipe + the residual pathway (CLUB off, no other change)
        assert a.lam_club == 0 and a.resid_schedule is not None, "exp38: --lam-club 0 and --resid-schedule are required"
        a.exp, RESID_ON = "exp29", True
    elif a.exp == "exp37":                       # exp37 runs the exp29 code path unchanged except the unique objectives
        a.exp = "exp29"
        if a.cov_gamma_from:
            a.cov_gamma = float(json.load(open(a.cov_gamma_from))["gamma"][a.cov_level])
        assert a.lam_club == 0, "exp37 removes CLUB: pass --lam-club 0"
        assert (a.u_objective == "residual") == (a.res_targets is not None)
        U_OBJ, COV_G = a.u_objective, a.cov_gamma
        if a.res_targets:
            z = np.load(a.res_targets)
            RES_T = tuple(torch.tensor(np.concatenate([z[f"train_{k}"], z[f"valid_{k}"]]), device=a.device) for k in ("v", "t"))
            assert len(RES_T[0]) == 9800, "residual targets must cover the 9,600 training pairs + 200 validation records"
        if a.cov_ref:
            rm, rcfg = load(a.cov_ref, "cwes", a.device)
            for v_ in rm.values():
                v_.eval(); [p_.requires_grad_(False) for p_ in v_.parameters()]
            COVREF = (rm, tuple(rcfg.get("train_lam") or PREFS["C"]))
    else:
        assert a.u_objective == "contrastive" and a.cov_gamma == 0 and not a.cov_ref, "--u-objective / --cov-* belong to --exp exp37"
    assert (EXP_NAME == "exp38") == (a.resid_schedule is not None), "--resid-schedule belongs to --exp exp38"
    assert (a.arm == "fixed") == (a.lam is not None) or (a.exp == "exp29" and a.arm == "off" and a.lam is not None), \
        "--lam is required for, and only for, --arm fixed (exp29: also --arm off, the plain specialist)"
    assert a.lam not in FIXED or a.exp == "exp29", "mixed-preference specialists belong to --exp exp29"
    assert (a.loss_weight == "pref" and a.lam_club is None and a.base_lr_mult is None) or a.exp == "exp29", "--loss-weight / --lam-club / --base-lr-mult belong to --exp exp29"
    assert a.regime == "all" or (a.arm == "cond" and a.exp == "exp10"), "--regime stoch belongs to --exp exp10 --arm cond"
    assert (a.schedule == "steer" and not a.diag) or (a.arm == "cond" and a.exp in ("exp10a", "exp11", "exp14", "exp20", "exp24", "exp25", "exp27", "exp29")), "--schedule / --diag belong to --exp exp10a/exp11/exp14/exp20/exp24 --arm cond"
    custom = (a.placement, a.lora_alpha, a.lora_lr_mult, a.adapter_init, a.pref_agg) != ("final", LORA_ALPHA, LORA_LR_MULT, "steer", "mean")
    assert not custom or a.exp in ("exp11", "exp14", "exp20", "exp24", "exp25", "exp27", "exp29"), "--placement / --lora-* / --adapter-init / --pref-agg belong to --exp exp11 / exp14"
    assert (a.extra_train is None and a.samples_per_epoch is None and not a.save_epochs) or a.exp in ("exp14", "exp20", "exp24", "exp25", "exp27", "exp29"), "data-size options belong to --exp exp14 / exp20 / exp24"
    assert a.exp != "exp14" or (a.arm == "cond" and a.schedule == "palora" and a.variant), "exp14: --arm cond --schedule palora --variant <tag>"
    assert (a.club_u1 is not None) == (a.exp == "exp20"), "--club-u1 is required for, and only for, --exp exp20"
    assert a.exp != "exp20" or a.arm == "fixed" or (a.schedule == "palora" and a.variant), "exp20 cond: --schedule palora --variant <tag>"
    if a.club_u1 is not None:
        LAM_CLUB_U1 = a.club_u1
    assert a.exp != "exp11" or (a.variant and (a.arm != "cond" or a.schedule == "palora")), "exp11: --variant <tag>; cond needs --schedule palora"
    assert a.u1_loss != "nnpos" or a.exp == "exp18", "--u1-loss nnpos belongs to --exp exp18"
    assert (a.routing is not None) == (a.exp in ("exp27", "exp29")), "--routing is required for, and only for, --exp exp27 / exp29"
    assert a.exp != "exp29" or ((a.placement == "all" or (a.placement == "final" and a.arm == "cond" and a.routing == "none" and a.schedule == "steer"))
                                and (a.epochs == 200 or a.dry_run) and a.cwes and a.extra_train and (a.samples_per_epoch == 2400 or a.dry_run)
                                and a.variant and a.prefs_per_step is None and a.nn_weight == 1.0
                                and ((a.u1_loss == "mined" and a.mine_mode == "full" and a.u1_form == "unified")
                                     or (a.u1_loss == "ntxent" and a.mine_mode is None and a.u1_form is None))
                                and (a.arm != "cond" or a.schedule == "palora" or a.placement == "final") and (a.arm == "cond" or a.schedule == "steer")
                                and (a.arm != "off" or (a.routing == "none" and a.loss_weight == "pref"))
                                and (a.arm != "fixed" or a.loss_weight == "pref")), \
        "exp29 = the Exp27 D recipe (9,600 pairs, 200 epochs, cwes, 15 preferences per step) with only the ablated component changed; U1 either unified-mined or native NT-Xent; placement final only for the STEER V1 control (cond, unrestricted, V1 annealing)"
    assert a.exp != "exp27" or (a.arm == "cond" and a.schedule == "palora" and a.placement == "all" and a.epochs == 200 and a.cwes and a.extra_train
                                and a.samples_per_epoch == 2400 and a.variant and a.prefs_per_step in (None, 5)
                                and ((a.u1_loss == "ntxent" and a.mine_mode is None) or (a.u1_loss == "mined" and a.mine_mode == "full"))), \
        "exp27 = the Exp14 B recipe (optionally + the Exp24 full-set mining) with --routing exclusive, 15 preferences per step"
    assert (a.exp != "exp26" or (a.u1_form is not None and a.arm == "fixed" and a.mine_mode == "full")) \
        and (a.u1_form is None or a.exp == "exp26" or (a.exp in ("exp27", "exp29") and a.u1_loss == "mined" and a.u1_form == "unified")), \
        "--u1-form: exp26 (fixed, full mining) or exp27 with --u1-loss mined --u1-form unified"
    assert a.exp in ("exp27", "exp29") or (a.u1_loss == "mined") == (a.exp in ("exp22", "exp24", "exp25", "exp26")) == (a.mine_mode is not None)
    assert (a.exp not in ("exp22", "exp26") or a.arm == "fixed"), \
        "exp22 = --arm fixed --u1-loss mined --mine-mode <rule>"
    assert a.exp not in ("exp24", "exp25") or (a.arm == "cond" and a.mine_mode == "full" and a.extra_train and a.schedule == "palora" and a.variant
                                and a.cwes and a.samples_per_epoch == 2400 and a.placement == "all" and a.epochs == 200), \
        "exp24 = the Exp14 B recipe (--arm cond --schedule palora --placement all --epochs 200 --cwes --extra-train <dir> --samples-per-epoch 2400 --variant <tag>) + --u1-loss mined --mine-mode full"
    assert (a.oracle_prec is not None) == (a.mine_mode == "oracle"), "--oracle-prec is required for, and only for, --mine-mode oracle"
    assert (a.u1_loss == "oracle") == (a.exp == "exp19") and (a.exp != "exp19" or a.arm == "fixed"), \
        "exp19 = the label ORACLE diagnostic: --arm fixed --u1-loss oracle (and only exp19 uses labels in training)"
    assert a.u1_loss == "ntxent" or a.exp in ("exp13", "exp18", "exp19", "exp22", "exp24", "exp25", "exp26", "exp27", "exp29"), "--u1-loss shapeneg belongs to --exp exp13 / exp18"
    assert a.exp != "exp18" or (a.arm == "fixed" and a.u1_loss != "ntxent"), "exp18 = --arm fixed with --u1-loss shapeneg | nnpos"
    assert (a.shape_temp, a.nn_weight, a.nn_thresh, a.nn_warmup) == (0.1, 1.0, 0.5, 10) or a.exp in ("exp18", "exp19", "exp22", "exp24", "exp25", "exp26", "exp27", "exp29"), "loss doses belong to --exp exp18 / exp19 / exp22 / exp24"
    U1_MODE, SHAPE_TEMP, NN_THRESH = a.u1_loss, a.shape_temp, a.nn_thresh
    if a.exp in ("exp22", "exp24", "exp25", "exp26") or (a.exp in ("exp27", "exp29") and a.u1_loss == "mined"):
        U1_MODE = "mined_full" if a.mine_mode in ("full", "mutual", "fullsub") else "mined"
    assert a.exp != "exp13" or a.arm == "fixed", "exp13 is the fixed-preference diagnostic (--arm fixed)"
    assert (a.encoder == "lora_alexnet") == (a.exp != "exp17") and (a.exp != "exp17" or a.arm == "fixed"), \
        "exp17 = --arm fixed with --encoder alexnet | resnet18 (and only exp17 changes the encoder)"
    set_seed(a.seed)
    if a.head_hidden == a.latent:
        a.head_hidden = None
    default_dims = (a.latent, a.proj) == (512, 256) and a.head_hidden is None
    assert a.exp != "exp08" or default_dims, "non-default dimensions belong to --exp exp09 / exp10"
    size = f"_d{a.latent}x{a.proj}" + (f"h{a.head_hidden}" if a.head_hidden else "") \
        if a.exp == "exp09" or (a.exp == "exp10" and not default_dims) else ""
    regime = f"_{a.regime}" if a.exp == "exp10" and a.arm == "cond" else (f"_{a.schedule}" if a.exp == "exp10a" and a.arm == "cond" else "")
    if a.exp == "exp13":
        regime = f"_{a.u1_loss}"
    if a.exp in ("exp18", "exp19"):
        regime = f"_{a.u1_loss}_" + (f"t{a.shape_temp:g}" if a.u1_loss == "shapeneg" else f"a{a.nn_weight:g}")
    if a.exp == "exp22":
        regime = f"_{a.mine_mode}"
    if a.exp == "exp26":
        regime = f"_{a.u1_form}"
    if a.exp in ("exp26", "exp27", "exp29"):
        U1_FORM = a.u1_form
    if a.lam_club is not None:                 # exp29: one CLUB weight for both unique objectives; 0 removes CLUB entirely
        LAM_CLUB_U1 = LAM_CLUB = a.lam_club
        CLUB_OFF = a.lam_club == 0
    if a.exp in ("exp11", "exp14", "exp24", "exp25", "exp27", "exp29") or (a.exp == "exp20" and a.arm == "cond"):
        regime = f"_{a.variant}"
    if a.exp == "exp20" and a.arm == "fixed":
        regime = f"_club{a.club_u1:g}"
    if a.exp == "exp17":
        regime = f"_{a.encoder}"
    name = f"{EXP_NAME}{size}_{a.arm}{regime}{'_' + a.lam if a.lam else ''}_s{a.seed}"
    ck = run_dir("checkpoints", name)
    m = build(a.arm, a.device, a.latent, a.proj, a.head_hidden, placement=a.placement, lora_alpha=a.lora_alpha,
              adapter_init=a.adapter_init, seed=a.seed, encoder=a.encoder)
    if RESID_ON:                                # exp38: linear shared-component predictors P_k: r (proj) -> h (latent)
        torch.manual_seed(a.seed + 3838)
        for k in (1, 2):
            m[f"pred_{k}"] = torch.nn.Linear(a.proj, a.latent).to(a.device)
        opt_p = optim.Adam(list(m["pred_1"].parameters()) + list(m["pred_2"].parameters()), lr=a.pred_lr)
        a.save_epochs = sorted(set(a.save_epochs) | {int(round(f * a.epochs)) for f in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)})
    if FAST is not None and FAST["club_target"] == "other_h":   # exp42: critics on (u_k, h_other): input 256 + 512
        from pareto_ssl.factorcl import CLUBInfoNCECritic
        torch.manual_seed(a.seed + 4242)
        for k_ in ("club_1", "club_2"):
            m[k_] = CLUBInfoNCECritic(a.proj, a.latent, 512, 1, "relu").to(a.device)
    if XRES_ON:                                 # exp41: linear cross-modal predictors P_21: h_2 -> h_1, P_12: h_1 -> h_2
        torch.manual_seed(a.seed + 4141)
        m["pred_21"], m["pred_12"] = torch.nn.Linear(a.latent, a.latent).to(a.device), torch.nn.Linear(a.latent, a.latent).to(a.device)
        opt_p = optim.Adam(list(m["pred_21"].parameters()) + list(m["pred_12"].parameters()), lr=a.pred_lr)
        shuf_gen = torch.Generator().manual_seed(a.seed + 4242)
    if FAST is not None:                        # exp40 / 41 diagnostic checkpoints: 0 / 5 / 10 / 20 / 30 / 50 / 75 % (+ final)
        a.save_epochs = sorted(set(a.save_epochs) | {int(round(f * a.epochs)) for f in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)})
    uniform = (a.arm == "off" and a.lam is None) or a.loss_weight == "uniform"
    LAMS = {**PREFS, **FIXED}
    if a.arm == "fixed" or (a.arm == "off" and a.lam is not None):              # exp29: plain specialist weighted by its lambda
        train_prefs = lambda tau: [LAMS[a.lam]]                                   # noqa: E731
        val_prefs = [LAMS[a.lam]]
    elif a.arm == "off":
        train_prefs = lambda tau: [PREFS["C"]]                                    # noqa: E731
        val_prefs = [PREFS["C"]]
    elif a.schedule == "steer":
        train_prefs = lambda tau: anneal_simplex(GRID, tau, ANNEAL_Q, mode="power")   # noqa: E731
        val_prefs = GRID
    else:
        train_prefs = None                                                       # exp10a: schedule_prefs(step)
        val_prefs = GRID
    report = list(PREFS.values()) if a.arm == "cond" else val_prefs
    enc_head = ["enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2"]
    if FAST is not None and FAST.get("fcl"):         # exp42 STEER-FactorCL-C1: dedicated heads + NCE critic train with the encoder
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp42_factorcl"))
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp40_fast_club"))
        import fcl42 as FCL
        FCL.build_extra(m, a.proj, a.device, a.seed)
        enc_head = enc_head + list(FCL.HEADS) + ["infonce_cond"]
    named = [(n, p) for k in enc_head for n, p in m[k].named_parameters()]
    if a.base_lr_mult is None:
        groups = [{"params": [p for n, p in named if not any(s in n for s in LORA_KEYS)], "lr": a.lr}]
    else:                                   # Experiment 31C: base encoder at lr x mult, heads at lr, adapters unchanged below
        enc_named = [(n, p) for k in ("enc_m1", "enc_m2") for n, p in m[k].named_parameters()]
        groups = [{"params": [p for n, p in enc_named if not any(s in n for s in LORA_KEYS)], "lr": a.lr * a.base_lr_mult},
                  {"params": [p for k in ("proj_r1", "proj_r2", "proj_u1", "proj_u2") for p in m[k].parameters()], "lr": a.lr}]
    FAMS = {"base": [p for k in ("enc_m1", "enc_m2") for n, p in m[k].named_parameters() if not any(s in n for s in LORA_KEYS)],
            "adapters": [p for k in ("enc_m1", "enc_m2") for n, p in m[k].named_parameters() if any(s in n for s in LORA_KEYS)],
            "heads": [p for k in ("proj_r1", "proj_r2", "proj_u1", "proj_u2") for p in m[k].parameters()]}
    lora_p = [p for n, p in named if any(s in n for s in LORA_KEYS)]
    if lora_p:
        groups.append({"params": lora_p, "lr": a.lr * a.lora_lr_mult})
    opt = optim.AdamW(groups, weight_decay=1e-4)
    opt_c = optim.Adam(list(m["club_1"].parameters()) + list(m["club_2"].parameters()), lr=a.lr)
    sch, sch_c = (optim.lr_scheduler.CosineAnnealingLR(o, T_max=a.epochs) for o in (opt, opt_c))
    if FAST is not None and FAST.get("fcl"):         # official FactorCL critic optimiser: Adam 1e-4, no weight decay, no scheduler
        opt_c = optim.Adam(FCL.critic_params(m), lr=1e-4)
        sch_c = optim.lr_scheduler.LambdaLR(opt_c, lambda e_: 1.0)
    MINED24 = a.exp in ("exp24", "exp25") or (a.exp in ("exp27", "exp29") and a.u1_loss == "mined")   # the 9,600-pair mining data path
    if a.u1_loss != "ntxent" and not MINED24:
        emb = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp13_u1_hard_negatives", "assets",
                                   f"clip_m1_train_s{a.seed}.npy")).astype(np.float32)
        emb = torch.tensor(emb, device=a.device)
        _tr = json.load(open(os.path.join(a.data, "metadata.json")))[:N_TRAIN]
        lab_R = torch.tensor([r["R"] for r in _tr], device=a.device); lab_U = torch.tensor([r["U1"] for r in _tr], device=a.device)
    oracle_gen = torch.Generator().manual_seed(int(a.seed) * 7 + 19)     # exp19: own stream, data order unchanged
    rgroups = route_groups(m) if a.exp == "exp25" else None
    egroups = exclusive_groups(m) if a.exp in ("exp27", "exp29") else None
    if a.exp in ("exp22", "exp26"):
        mz = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp22_mined_positives", "assets", f"mining_s{a.seed}.npz"))
        mine_desc = torch.tensor(mz["desc"], device=a.device)
        mine_part = mz[a.mine_mode] if a.mine_mode in ("full", "mutual", "fullsub") else None
        mine_gen = torch.Generator().manual_seed(int(a.seed) * 7 + 22)
        if a.exp == "exp26":                       # label-free partner confidence: percentile of the descriptor similarity
            dsc = mz["desc"]; fp_ = mz["full"]
            sim_p = np.where(fp_ >= 0, (dsc * dsc[np.maximum(fp_, 0)]).sum(1), -np.inf)
            mine_conf = torch.tensor(sim_p.argsort().argsort() / (len(sim_p) - 1), dtype=torch.float32)
    if MINED24:
        mine_part = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp22_mined_positives", "assets",
                                         f"mining9600_s{a.seed}.npz"))["full"]
    train_ds = MinedExpanded(a.data, a.extra_train, mine_part) if MINED24 else ExpandedTrain(a.data, a.extra_train) if a.extra_train else (MinedViews(a.data, mine_part) if a.exp in ("exp22", "exp26") and mine_part is not None else
                                                                        (IndexedViews if a.exp in ("exp13", "exp18", "exp19", "exp22", "exp26") else TrifeatureTrainDataset)(a.data))
    if MINED24:                                                     # labels of the 9,600 pairs, only to LOG partner precision
        assert len(train_ds) == len(mine_part) == 9600
        lab_R = torch.tensor([r["R"] for r in train_ds.records], device=a.device); lab_U = torch.tensor([r["U1"] for r in train_ds.records], device=a.device)
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=False, num_samples=a.samples_per_epoch) if a.samples_per_epoch else None
    loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=sampler is None, sampler=sampler,
                        num_workers=4, pin_memory=True, drop_last=True)
    val_ds = EvalViews(a.data, N_TRAIN, N_TRAIN + 200)
    trn_ds = Subset(EvalViews(a.data, 0, N_TRAIN), list(range(0, N_TRAIN, 12)))
    val_ds.exp37_ids, trn_ds.exp37_ids = np.arange(9600, 9800), np.arange(0, N_TRAIN, 12)    # rows of RES_T (exp37 residual only)
    total_steps = a.epochs * len(loader)
    pick = np.random.default_rng([a.seed, 10]) if a.regime == "stoch" else None   # own stream: data order unchanged
    pps_rng = np.random.default_rng([a.seed, 25]) if a.prefs_per_step else None      # --prefs-per-step: own stream
    head_evals, picked = 0, np.zeros(len(GRID), int)
    diag_steps, diag_log = set(), []
    if a.diag:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp10a_annealing_gradients"))
        from gradlib import audit, adapter_contribution
        rs0, cs0 = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        diag_steps = {int(round(f * (total_steps - 1))) for f in (0.0, 0.25, 0.5, 0.75, 1.0)}
        dl = DataLoader(TrifeatureTrainDataset(a.data), batch_size=a.batch_size, shuffle=True, num_workers=2,
                        drop_last=True, generator=torch.Generator().manual_seed(1234))
        diag_batches = []
        for v in dl:
            diag_batches.append(v)
            if len(diag_batches) == 4:
                break
        drecs = json.load(open(os.path.join(a.data, "metadata.json")))[N_TRAIN:N_TRAIN + 16]
        dx1 = torch.stack([_EVAL(Image.open(os.path.join(a.data, r["M1_path"])).convert("RGB")) for r in drecs]).to(a.device)
        dx2 = torch.stack([_EVAL(Image.open(os.path.join(a.data, r["M2_path"])).convert("RGB")) for r in drecs]).to(a.device)
        torch.set_rng_state(rs0); torch.cuda.set_rng_state_all(cs0)
    log, best, t0, step = [], (float("inf"), 0), time.time(), 0
    if a.arm == "cond":                     # each component at its own vertex
        CW = {"R": lam_key(PREFS["R"]), "U1": lam_key(PREFS["U1"]), "U2": lam_key(PREFS["U2"])}
    else:                                   # fixed / off: the components the arm actually trains (validation parts)
        w_ = (1 / 3, 1 / 3, 1 / 3) if a.lam is None else LAMS[a.lam]
        CW = {k: f"L_{k}" for k, wk in zip(("R", "U1", "U2"), w_) if wk > 0}
    cw_hist, cw_min, cw_on, cw_ep = {k: [] for k in CW}, {k: float("inf") for k in CW}, {k: 0 for k in CW}, 0
    assert (a.route is not None) == (a.exp == "exp25"), "--route is required for, and only for, --exp exp25"
    assert a.prefs_per_step is None or (a.arm == "cond" and a.exp in ("exp14", "exp24", "exp25", "exp27", "exp29") and 1 <= a.prefs_per_step < len(GRID)), \
        "--prefs-per-step K (1 <= K < 15) belongs to conditional exp14 / exp24 / exp25 runs"
    assert not a.cwes or a.exp in ("exp11", "exp14", "exp20", "exp24", "exp25", "exp27", "exp29"), "--cwes belongs to --exp exp11 / exp14 / exp20 / exp24"
    if RESID_ON or FAST is not None:                   # exp38 / 40 / 41: the initialisation is a diagnostic checkpoint too
        for k, v in m.items():
            torch.save(v.state_dict(), ck / f"ep000_{k}.pth")
        if RESID_ON or XRES_ON:
            torch.save(opt_p.state_dict(), ck / "ep000_opt_pred.pth")
    if FAST is not None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp40_fast_club"))
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp11_adapter_placement"))
        import fast40 as F40
        G40 = FCL.groups(sys.modules[__name__], m) if FAST.get("fcl") else F40.groups(sys.modules[__name__], m)
    if a.tb:                                    # exp43 Stage A monitoring (read-only hook)
        assert a.exp == "exp29" and a.routing == "exclusive" and FAST is None and a.arm == "fixed", "--tb: exp29 fixed, exclusive routing, legacy step"
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp43_disentangle"))
        from hookA import StageAHook
        TBH = StageAHook(a.tb, m, egroups, a.batch_size, a.tb_every, a.tb_diag_every, total_steps, a.device)
    for ep in range(1, a.epochs + 1):
        snap = {f: [p.detach().clone() for p in ps] for f, ps in FAMS.items()} if a.base_lr_mult is not None else None
        run, crit, nb = 0.0, 0.0, 0
        pmse, alphas = [], []
        f40 = {}
        negstat, nnstat, routestat = [], [], []
        NN_ALPHA = a.nn_weight * min(1.0, (ep - 1) / max(1, a.nn_warmup))
        for batch in loader:
            if (a.exp in ("exp22", "exp26") and mine_part is not None) or MINED24:
                views, bidx, xpart, pidx = batch[:4]
                xpart2 = batch[4] if XRES_ON else None
            else:
                views, bidx = batch if a.exp in ("exp13", "exp18", "exp19", "exp22") else (batch, None)
            tau = min(1.0, step / max(1, total_steps - 1)); step += 1
            prefs = train_prefs(tau) if train_prefs is not None else schedule_prefs(a.schedule, GRID, step - 1, total_steps)
            if RESID_ON:                                # exp38: one predictor step on detached (r, h) of this step's preferences
                RESID_ALPHA = alpha_schedule(a.resid_schedule, (step - 1) / max(1, total_steps))
                alphas.append(RESID_ALPHA)
                pmse.append(pred_step(m, opt_p, views, prefs, a.device))
            if (step - 1) in diag_steps:
                rs_, cs_ = torch.get_rng_state(), torch.cuda.get_rng_state_all()
                d = {"step": step - 1, "epoch": ep, "frac": (step - 1) / max(1, total_steps - 1), "prefs": [list(p) for p in prefs],
                     "current": audit(m, diag_batches, a.device, prefs, opt=opt)}
                if a.schedule != "fixed":
                    d["grid"] = audit(m, diag_batches, a.device, GRID, opt=opt)
                for v in m.values():
                    v.eval()
                d["adapter"] = adapter_contribution(m, dx1, dx2)
                for v in m.values():
                    v.train()
                diag_log.append(d)
                json.dump(diag_log, open(ck / "grad_diag.json", "w"))
                torch.set_rng_state(rs_); torch.cuda.set_rng_state_all(cs_)
                print(f"  diag step {step - 1}: mean-vs-centroid " + " ".join(
                    f"{k} {v['mean_vs_centroid']:.3f}" for k, v in d["current"].items() if v and k in ("backbone", "W", "lora_R", "lora_U1", "lora_U2", "heads")), flush=True)
            if pick is not None:
                i = int(pick.integers(len(prefs))); picked[i] += 1
                prefs = [prefs[i]]
            if pps_rng is not None:
                ii = pps_rng.choice(len(prefs), a.prefs_per_step, replace=False)
                picked[ii] += 1
                prefs = [prefs[i] for i in sorted(ii)]
            head_evals += len(prefs)
            if FAST is None:
                crit += 0.0 if CLUB_OFF else critic_step(m, opt_c, views, prefs, a.device)
            opt.zero_grad()
            if MINED24:
                U1_SHAPE_SIM = torch.zeros(1, device=a.device)       # sentinel: switches on the modified L_U1 (shape cosine unused)
                MINED_P = (xpart.to(a.device), (pidx >= 0).to(a.device)) + ((xpart2.to(a.device),) if XRES_ON else ())
                if U1_FORM is not None:                                 # unified U1 objective: record / partner indices
                    MINED_IDX = (bidx, pidx, None)
            elif a.u1_loss != "ntxent":
                e_ = emb[bidx.to(a.device)]
                U1_SHAPE_SIM = e_ @ e_.T
                with torch.no_grad():                    # labels only to LOG where the negative weight falls
                    b_ = len(bidx); off = ~torch.eye(b_, dtype=torch.bool, device=a.device)
                    w_ = torch.softmax((U1_SHAPE_SIM / SHAPE_TEMP).masked_fill(~off, float("-inf")), 1)
                    r_, u_ = lab_R[bidx.to(a.device)], lab_U[bidx.to(a.device)]
                    negstat.append([float((w_ * (r_[:, None] == r_[None])).sum(1).mean()), float((w_ * (u_[:, None] == u_[None])).sum(1).mean()),
                                    float(((r_[:, None] == r_[None]) & off).float().sum(1).mean() / (b_ - 1)),
                                    float((1.0 / (w_ ** 2).sum(1)).mean() / (b_ - 1))])
            if a.u1_loss == "oracle":
                ORACLE_J = oracle_partners(lab_U[bidx.to(a.device)], lab_R[bidx.to(a.device)], oracle_gen)
            if a.exp in ("exp22", "exp26"):
                bi = bidx.to(a.device)
                if a.mine_mode == "batch":                     # label-free: descriptor NN among different-shape batch images
                    Sd = (mine_desc[bi] @ mine_desc[bi].T).masked_fill(~((U1_SHAPE_SIM < NN_THRESH) & ~torch.eye(len(bi), dtype=torch.bool, device=a.device)), float("-inf"))
                    j = Sd.argmax(1); hs = torch.isfinite(Sd.max(1).values)
                    ORACLE_J = (j, j, hs)
                elif a.mine_mode == "oracle":                  # label oracle at a fixed precision (control)
                    ORACLE_J = oracle_at_precision(lab_U[bi], lab_R[bi], a.oracle_prec, mine_gen)
                else:
                    has_p = (pidx >= 0).to(a.device)
                    MINED_P = (xpart.to(a.device), has_p)
                    if a.exp == "exp26":
                        MINED_IDX = (bidx, pidx, mine_conf[bidx])
            if U_OBJ == "residual":
                RES_IDX = bidx.numpy()
            if FAST is not None:                           # exp40 / 41: optimised step (critic, routed gradients, CLUB beta / cap, AdamW)
                tf = (step - 1) / max(1, total_steps)
                FAST["club_alpha"] = F40.club_alpha(a.club_ramp, tf)
                if XRES_ON:
                    XRES_ALPHA = FAST["xres_alpha"] = alpha_schedule(a.xres_schedule, tf)
                    alphas.append(XRES_ALPHA)
                    pmse.append(F40.pred_step(sys.modules[__name__], m, opt_p, views, prefs, a.device, FAST["batch"], a.xres_shuffle, shuf_gen))
                if FAST.get("fcl"):
                    l40, raw40, st40, c40 = FCL.train_step(sys.modules[__name__], m, opt, opt_c, views, prefs, FAST, G40, a.device)
                else:
                    l40, raw40, st40, c40 = F40.train_step(sys.modules[__name__], m, opt, opt_c, views, prefs, FAST, G40, a.device)
                loss = torch.tensor(l40); crit += c40 or 0.0
                st40["club_alpha"] = FAST["club_alpha"]; st40["critic_active"] = float(c40 is not None)
                for k_, v_ in st40.items():
                    f40[k_] = f40.get(k_, []) + [v_]
            elif a.exp in ("exp27", "exp29"):             # exclusive routing: per-preference accumulation into .grad
                loss = exclusive_step(m, views, prefs, uniform, a.device, egroups, (len(prefs) if a.pref_agg == "sum" else 1) / len(prefs),
                                      exclusive=a.routing == "exclusive")
                if TBH is not None:
                    TBH.after_accum(m)
            else:
                loss, _ = objective(m, views, prefs, uniform, a.device)
            if a.exp in ("exp22", "exp24", "exp25", "exp26") or (a.exp in ("exp27", "exp29") and MINED24):
                with torch.no_grad():                          # labels only to LOG precision / coverage of the extra positives
                    bi = bidx.to(a.device)
                    if MINED_P is not None:
                        hp = MINED_P[1]; pp = pidx.to(a.device).clamp(min=0)
                        nnstat.append([float((lab_U[pp] == lab_U[bi])[hp].float().mean()) if bool(hp.any()) else float("nan"),
                                       float((lab_R[pp] == lab_R[bi])[hp].float().mean()) if bool(hp.any()) else float("nan"), float(hp.float().mean() * len(bi))])
                    elif ORACLE_J is not None:
                        jj, _, hs = ORACLE_J
                        nnstat.append([float((lab_U[bi][jj] == lab_U[bi])[hs].float().mean()), float((lab_R[bi][jj] == lab_R[bi])[hs].float().mean()), float(hs.float().mean() * len(bi))])
                NN_LAST = None; MINED_P = None; MINED_IDX = None
            ORACLE_J = None
            if a.u1_loss in ("nnpos", "oracle") and NN_LAST is not None and a.exp != "exp22":
                with torch.no_grad():                    # labels only to LOG what the chosen cross-shape positives share
                    r_, u_ = lab_R[bidx.to(a.device)], lab_U[bidx.to(a.device)]
                    nnstat.append([float((u_[NN_LAST] == u_).float().mean()), float((r_[NN_LAST] == r_).float().mean()),
                                   float((U1_SHAPE_SIM < NN_THRESH).float().sum(1).mean())])
            U1_SHAPE_SIM = None
            if a.pref_agg == "sum" and a.exp not in ("exp27", "exp29"):
                loss = loss * len(prefs)
            if FAST is not None:
                pass                                        # exp40 / 41: fast40.train_step already stepped the optimiser
            elif a.exp in ("exp27", "exp29"):
                opt.step()                                  # one optimiser step after accumulating every preference
                if TBH is not None:
                    TBH.after_step(opt, ep, len(loader), (pidx >= 0) if MINED24 else None)
            elif a.exp == "exp25" and MINED_TERM is not None:
                mined = MINED_TERM * (len(prefs) if a.pref_agg == "sum" else 1)
                rp = [q for gname in ROUTES[a.route] for q in rgroups[gname]]
                gm = torch.autograd.grad(mined, rp, allow_unused=True, retain_graph=True)   # mined term: permitted parameters only
                (loss - mined).backward()                  # original losses, unchanged gradient flow; frees the graph as Exp24 does
                if step % 100 == 1:
                    on = float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in rp if q.grad is not None)))
                    mn = float(torch.sqrt(sum((g_.float() ** 2).sum() for g_ in gm if g_ is not None)))
                    routestat.append([mn, on])
                for q, g_ in zip(rp, gm):
                    if g_ is not None:
                        q.grad = g_.clone() if q.grad is None else q.grad + g_
                opt.step()
                loss = loss.detach(); mined = None; gm = None           # release the retained graph before the next step
            else:
                loss.backward(); opt.step()
            MINED_TERM = None
            run += float(loss); nb += 1
        sch.step(); sch_c.step()
        rs, cs = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        if negstat:
            ns = np.mean(negstat, 0)
            neg_row = {"w_same_R": ns[0], "w_same_U1": ns[1], "uniform_same_R": ns[2], "eff_neg_frac": ns[3]}
        if RESID_ON:
            row_r = resid_diag(m, val_ds, a.device)
            row_r.update(pred_train_mse=float(np.mean(pmse)), alpha_mean=float(np.mean(alphas)), alpha_end=alphas[-1])
        do_val = ep % a.val_every == 0 or ep == 1 or ep == a.epochs
        row = {"epoch": ep, "train_running": run / nb, "critic": crit / nb,
               "val": eval_objective(m, val_ds, val_prefs, uniform, report, a.device) if do_val else None,
               "train_eval": eval_objective(m, trn_ds, val_prefs, uniform, report, a.device) if do_val else None,
               "dw_m1": dw_ratio(m["enc_m1"]), "dw_m2": dw_ratio(m["enc_m2"])}
        if RESID_ON:
            row["resid"] = row_r
        if FAST is not None:                    # exp40: per-epoch means (and cap activity) of the CLUB control quantities
            row["fast40"] = {k_: float(np.mean(v_)) for k_, v_ in f40.items()}
        if XRES_ON:
            row["xres"] = xres_diag(m, val_ds, a.device)
            row["xres"].update(pred_train_mse=float(np.mean(pmse)), alpha_mean=float(np.mean(alphas)), alpha_end=alphas[-1])
        if snap is not None:                    # actual parameter updates over the epoch (not gradient x lr)
            row["update_norms"] = {f: float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(FAMS[f], snap[f]))))
                                   for f in FAMS if FAMS[f]}
            row["param_norms"] = {f: float(torch.sqrt(sum((p.detach() ** 2).sum() for p in FAMS[f]))) for f in FAMS if FAMS[f]}
            snap = None
        if negstat and a.u1_loss == "shapeneg":
            row["u1_negatives"] = neg_row
        if routestat:
            q_ = np.mean(routestat, 0)
            row["route_grad"] = {"mined_norm": q_[0], "original_norm": q_[1], "ratio": q_[0] / max(q_[1], 1e-12)}
        if nnstat:
            q = np.mean(nnstat, 0)
            row["u1_nn_positives"] = {"same_U1": q[0], "same_R": q[1], "n_candidates": q[2], "alpha": NN_ALPHA}
            if a.exp in ("exp22", "exp24", "exp25", "exp26", "exp27", "exp29"):
                row["u1_nn_positives"].update(coverage=q[2] / a.batch_size, effective_mass=NN_ALPHA * q[2] / a.batch_size)
        if TBH is not None and do_val:
            TBH.epoch(ep, row, m, val_ds, val_prefs[0])
        torch.set_rng_state(rs); torch.cuda.set_rng_state_all(cs)
        log.append(row)
        if do_val and row["val"]["total"] < best[0]:
            best = (row["val"]["total"], ep)
            for k, v in m.items():
                torch.save(v.state_dict(), ck / f"best_{k}.pth")
        if a.cwes and do_val:
            improved = False
            for c_, key in CW.items():
                cw_hist[c_].append(row["val"][key])
                sm = float(np.mean(cw_hist[c_][-5:]))
                if sm < cw_min[c_] * (1 - 0.002):
                    cw_min[c_], cw_on[c_], improved = sm, ep, True
            if improved:
                cw_ep = ep
                for k, v in m.items():
                    torch.save(v.state_dict(), ck / f"cwes_{k}.pth")
            row["cwes"] = {"epoch": cw_ep, "component_min_epoch": dict(cw_on)}
        if ep in a.save_epochs:
            for k, v in m.items():
                torch.save(v.state_dict(), ck / f"ep{ep:03d}_{k}.pth")
            if RESID_ON or XRES_ON:
                torch.save(opt_p.state_dict(), ck / f"ep{ep:03d}_opt_pred.pth")
        if (ep % 10 == 0 or ep == 1) and do_val:
            print(f"{name} ep{ep:3d} train {row['train_running']:.4f} val {row['val']['total']:.4f} "
                  f"train-eval {row['train_eval']['total']:.4f} best@{best[1]}  {time.time()-t0:.0f}s", flush=True)
        json.dump(log, open(ck / "train_log.json", "w"))
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{k}.pth")
    if RESID_ON or XRES_ON:
        torch.save(opt_p.state_dict(), ck / "opt_pred.pth")
    # reference embeddings for the restoration check (16 validation images, eval transform)
    recs = json.load(open(os.path.join(a.data, "metadata.json")))[N_TRAIN:N_TRAIN + 16]
    x1 = torch.stack([_EVAL(Image.open(os.path.join(a.data, r["M1_path"])).convert("RGB")) for r in recs]).to(a.device)
    x2 = torch.stack([_EVAL(Image.open(os.path.join(a.data, r["M2_path"])).convert("RGB")) for r in recs]).to(a.device)
    for v in m.values():
        v.eval()
    torch.save(reference_embeddings(m, x1, x2), ck / "ref_final.pt")
    for e_ in a.save_epochs:
        for k in m:
            m[k].load_state_dict(torch.load(ck / f"ep{e_:03d}_{k}.pth", map_location=a.device, weights_only=True))
        torch.save(reference_embeddings(m, x1, x2), ck / f"ref_ep{e_:03d}.pt")
    for k in m:
        m[k].load_state_dict(torch.load(ck / f"best_{k}.pth", map_location=a.device, weights_only=True))
    torch.save(reference_embeddings(m, x1, x2), ck / "ref_best.pt")
    if a.cwes:
        for k in m:
            m[k].load_state_dict(torch.load(ck / f"cwes_{k}.pth", map_location=a.device, weights_only=True))
        torch.save(reference_embeddings(m, x1, x2), ck / "ref_cwes.pt")
    json.dump(dict(vars(a), name=name, train_lam=LAMS.get(a.lam) if a.lam else None, lam_club=LAM_CLUB, lam_club_u1=LAM_CLUB_U1, latent_dim=a.latent, proj_dim=a.proj,
                   n_params={k: sum(p.numel() for p in v.parameters()) for k, v in m.items()}, lora_rank=LORA_RANK,
                   lora_alpha=a.lora_alpha, lora_lr_mult=a.lora_lr_mult, anneal_q=ANNEAL_Q, simplex_side=SIMPLEX_SIDE,
                   n_adapter_params=sum(p.numel() for n, p in named if any(s_ in n for s_ in LORA_KEYS)),
                   anneal=("power" if a.schedule == "steer" else a.schedule) if a.arm == "cond" else None, uniform_loss=uniform,
                   steps=step, head_evals=head_evals, images_per_step=a.batch_size * 4,
                   picked_counts=picked.tolist() if (pick is not None or pps_rng is not None) else None,
                   best_epoch=best[1], best_val=best[0], minutes=(time.time() - t0) / 60,
                   cwes_epoch=cw_ep if a.cwes else None, cwes_component_min_epoch=dict(cw_on) if a.cwes else None,
                   ref_images="metadata.json records N_TRAIN..N_TRAIN+16 (validation)",
                   command=" ".join(sys.argv)), open(ck / "config.json", "w"), indent=2)
    print(f"-> {ck}  best epoch {best[1]}")


if __name__ == "__main__":
    main()
