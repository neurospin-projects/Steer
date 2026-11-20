"""Post-hoc dependence between the unique and redundant branches, on FROZEN encoders.

The accuracy ablation found beta=0 and beta=0.25 tied on MOSEI test Acc-2
(74.18 +/- 0.72 vs 74.04 +/- 0.41, paired +0.14 +/- 0.65, 3/5 seeds). That does not
settle whether the CLUB penalty works, because CLUB does not add unique information
-- it removes REDUNDANT information from the branch that is supposed to be unique:

    L_U1 = nt_xent(z_vu, z_vu_b) + lam_club * clamp(club_v(z_vu, z_vr.detach()), 0)

The unique heads are separated from the redundant ones by the OBJECTIVE (within-modality
SimCLR vs cross-modal InfoNCE), which holds at any beta. Shared content is also
augmentation-invariant within one modality, so at beta=0 nothing stops z_U from also
encoding it. A linear probe is happy to use that extra information, which is why
accuracy is unaffected: leakage costs disentanglement, not accuracy.

This script measures the leakage directly. Prediction if the account above is right:
I(z_U; z_R) is HIGHER at beta=0 than at beta=0.25 while accuracy stays tied. Equal
dependence would instead mean CLUB does nothing on any axis.

Three measures per modality, all on a HELD-OUT split (the critic and the regressor are
fit on `--fit_split` and scored on `--eval_split`, so none of them can report a number
it was optimised on):

  I_club    CLUB mutual-information UPPER bound, same critic class, same orientation
            club(z_u, z_r) and same (512, 1, relu) geometry the trainer used. Comparable
            across arms because the critic is re-fit per checkpoint from scratch.
  lin_r2    R^2 of ridge regression z_U -> z_R. Linearly decodable redundancy; needs no
            critic training, so it cannot be blamed on critic optimisation.
  cka       linear CKA(z_U, z_R). Representation-level similarity, parameter-free.

Each comes with a SHUFFLED control (z_U rows permuted), which is the measure's floor on
this data. A difference between arms is only meaningful if it is large next to that floor.

    python3 pareto_ssl/multibench/club_dependence.py \
        --enc_glob '<...>/approach5/*_lc0_m5_base_seed4*' --tag beta0 --out <dir>
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_PROG = _HERE.parent.parent
sys.path.insert(0, str(_PROG))
sys.path.insert(0, str(_PROG / "CoMM"))

import pareto_ssl.multibench.probe as P
from pareto_ssl.factorcl import CLUBInfoNCECritic


def _z_blocks(enc_dir, args, device):
    """Frozen (z_R, z_U) per modality at one preference, for both splits."""
    models = P._load_models(enc_dir, args.approach, args.dataset, args.enc_dim,
                            args.proj_dim, device, film_mode=args.film)
    enc_v, enc_t, proj_v_r, proj_t_r, proj_v_u, proj_t_u = models
    lam = tuple(float(x) for x in args.lam.split(","))
    out = {}
    for split in (args.fit_split, args.eval_split):
        h_v, h_t, _ = P._extract_backbone(enc_v, enc_t, args.dataset, split,
                                          args.batch_size, device, lam=lam)
        with torch.no_grad():
            hv, ht = h_v.to(device), h_t.to(device)
            out[split] = {
                "vision": (proj_v_r(hv).cpu().numpy(), proj_v_u(hv).cpu().numpy()),
                "text":   (proj_t_r(ht).cpu().numpy(), proj_t_u(ht).cpu().numpy()),
            }
    return out


def _fit_critic(z_u_fit, z_r_fit, dim, device, epochs, batch, lr, seed):
    """Train a fresh CLUB critic on the fitting split only."""
    torch.manual_seed(seed)
    critic = CLUBInfoNCECritic(dim, dim, 512, 1, "relu").to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr)
    u = torch.as_tensor(z_u_fit, dtype=torch.float32, device=device)
    r = torch.as_tensor(z_r_fit, dtype=torch.float32, device=device)
    n = u.shape[0]
    rng = np.random.default_rng(seed)
    critic.train()
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n - batch + 1, batch):
            b = torch.as_tensor(idx[s:s + batch], device=device)
            loss = critic.learning_loss(u[b], r[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
    return critic


def _eval_mi(critic, z_u, z_r, device, batch):
    """CLUB upper bound on held-out data, averaged over disjoint batches."""
    critic.eval()
    u = torch.as_tensor(z_u, dtype=torch.float32, device=device)
    r = torch.as_tensor(z_r, dtype=torch.float32, device=device)
    vals = []
    with torch.no_grad():
        for s in range(0, u.shape[0] - batch + 1, batch):
            vals.append(float(critic(u[s:s + batch], r[s:s + batch]).item()))
    return float(np.mean(vals)) if vals else float("nan")


def _lin_r2(u_fit, r_fit, u_ev, r_ev):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    m = Ridge(alpha=1.0).fit(u_fit, r_fit)
    return float(r2_score(r_ev, m.predict(u_ev), multioutput="uniform_average"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--enc_glob", required=True)
    p.add_argument("--tag", required=True, help="label for this arm, e.g. beta0")
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="mosei")
    p.add_argument("--approach", type=int, default=5)
    p.add_argument("--film", default="simplex_enc_decomp_R")
    p.add_argument("--enc_dim", type=int, default=40)
    p.add_argument("--proj_dim", type=int, default=64)
    p.add_argument("--lam", default="0.0,0.25,0.75", help="the consensus preference")
    p.add_argument("--fit_split", default="valid")
    p.add_argument("--eval_split", default="test")
    p.add_argument("--batch_size", type=int, default=64, help="encoder batch")
    p.add_argument("--critic_batch", type=int, default=256)
    p.add_argument("--critic_epochs", type=int, default=150)
    p.add_argument("--critic_lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    dirs = sorted(d for d in glob.glob(args.enc_glob) if os.path.isdir(d))
    if not dirs:
        print(f"no checkpoints matched {args.enc_glob}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    print(f"arm={args.tag}  {len(dirs)} checkpoints  lam={args.lam}  "
          f"fit={args.fit_split} eval={args.eval_split}  device={device}")

    rows = []
    for d in dirs:
        seed = (re.search(r"seed(\d+)$", d) or re.search(r"(\d+)$", d)).group(1)
        print(f"\n=== seed{seed}  {os.path.basename(d)}")
        P.reset_readout_state()
        Z = _z_blocks(d, args, device)
        rec = {"seed": seed, "enc_dir": d, "tag": args.tag, "lam": args.lam}
        for mod in ("vision", "text"):
            r_fit, u_fit = Z[args.fit_split][mod]
            r_ev, u_ev = Z[args.eval_split][mod]
            critic = _fit_critic(u_fit, r_fit, args.proj_dim, device,
                                 args.critic_epochs, args.critic_batch,
                                 args.critic_lr, seed=int(seed))
            mi = _eval_mi(critic, u_ev, r_ev, device, args.critic_batch)
            # shuffled control: same marginals, dependence destroyed
            perm = np.random.default_rng(int(seed)).permutation(len(u_ev))
            mi_sh = _eval_mi(critic, u_ev[perm], r_ev, device, args.critic_batch)
            r2 = _lin_r2(u_fit, r_fit, u_ev, r_ev)
            r2_sh = _lin_r2(u_fit, r_fit, u_ev[perm], r_ev)
            cka = float(P.linear_cka(u_ev, r_ev))
            cka_sh = float(P.linear_cka(u_ev[perm], r_ev))
            rec[mod] = {"I_club": mi, "I_club_shuffled": mi_sh,
                        "I_club_clamped": max(mi, 0.0),
                        "lin_r2": r2, "lin_r2_shuffled": r2_sh,
                        "cka": cka, "cka_shuffled": cka_sh,
                        "n_fit": int(len(u_fit)), "n_eval": int(len(u_ev))}
            print(f"  {mod:7s} I_club={mi:8.4f} (shuf {mi_sh:7.4f})   "
                  f"lin_r2={r2:7.4f} (shuf {r2_sh:7.4f})   cka={cka:6.4f} (shuf {cka_sh:6.4f})")
        rec["mean"] = {k: float(np.mean([rec["vision"][k], rec["text"][k]]))
                       for k in ("I_club", "lin_r2", "cka",
                                 "I_club_shuffled", "lin_r2_shuffled", "cka_shuffled")}
        rows.append(rec)
        with open(os.path.join(args.out, f"{args.tag}_seed{seed}.json"), "w") as f:
            json.dump(rec, f, indent=2)

    print(f"\n=== {args.tag}: {len(rows)} seeds, mean over modalities")
    for k in ("I_club", "lin_r2", "cka"):
        xs = np.array([r["mean"][k] for r in rows])
        sh = np.array([r["mean"][k + "_shuffled"] for r in rows])
        print(f"  {k:8s} {xs.mean():8.4f} +/- {xs.std(ddof=1):6.4f}     "
              f"shuffled {sh.mean():8.4f} +/- {sh.std(ddof=1):6.4f}")
    with open(os.path.join(args.out, f"{args.tag}_summary.json"), "w") as f:
        json.dump({"tag": args.tag, "lam": args.lam, "rows": rows}, f, indent=2)
    print(f"\nwritten -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
