"""STEER_CEILING S: the specialists of P. Same trainer, starting weights, data, schedule and weights as steer_exp50_lr P, with ONE change: L_R updates the heads r1, r2 but not the encoders.
Encoder 1 then learns only from L_U1 (deformation), encoder 2 only from L_U2 (texture); they share no parameter, so one run gives both specialists. r1, r2 must still learn, because the conditional losses use them as (detached) references.
    python3 steer_v2/steer_ceiling/train_ceiling.py --until 200"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "steer_exp50_lr"))
import train50f as Y                                               # noqa: E402

free = Y.X.free_groups; TAG = "_ceiling"


def specialists(m):
    g = free(m); return g | {"R": list(m["proj_r1"].parameters()) + list(m["proj_r2"].parameters())}


if __name__ == "__main__":
    Y.X.free_groups = specialists; sys.argv += ["--config", "P", "--tag", TAG]; Y.main()
    s = next((sys.argv[i + 1] for i, v in enumerate(sys.argv) if v == "--seed"), "42"); K = Y.E.PHASES["exp29"].parent / "checkpoints" / f"steer_exp50_lr{TAG}_P_s{s}" / "snapshots"
    for f in K.glob("ep*/config.json"):                            # so that no table mistakes it for P
        c = json.load(open(f)); c |= dict(configuration="S", encoder_objectives={"enc_m1": "L_U1", "enc_m2": "L_U2"}); json.dump(c, open(f, "w"), indent=1)
