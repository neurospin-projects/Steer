"""Exp94, official recipe: the released InfMasking entry point main_multibench.py (commit 3e10249) with the arguments of run_scripts/multibench_run.sh, one GPU, 100 epochs. Same compatibility layer as run_comm.py (Exp62): empty modules for packages never used, math attention kernel, our data paths. MOSEI was not evaluated by the authors: configuration block of Exp62 and the values of MOSI, an EXTENSION.
The released code keeps the epoch with the best probe accuracy on the TEST split (LinearProbingCallback logs the test score). Here the last epoch is the result, as for every other method; both are stored.
    python3 run_inf.py --dataset mosi --seed 42 --official <copy of the repository> --data <pkl> --out <folder> --labels <dataset name in our loaders>"""
import argparse, glob, json, os, re, runpy, shutil, sys, time, types      # noqa: E401

H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=("mosi", "mosei", "humor", "sarcasm"), required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--official", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=100, help="other values: TEST ONLY"); ap.add_argument("--workers", type=int, default=14); a = ap.parse_args(); out = os.path.join(os.path.abspath(a.out), a.dataset, f"infmasking_s{a.seed}"); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "DONE")): print("already finished", out); sys.exit()      # noqa: E701,E702
for m, names in {"sentence_transformers": ("SentenceTransformer",), "sentence_transformers.util": ("batch_to_device",), "lavis": (), "lavis.models": ("load_model",), "gdown": ()}.items():
    q = types.ModuleType(m); [setattr(q, n, None) for n in names]; sys.modules[m] = q
C = os.path.abspath(a.official); data = os.path.abspath(a.data); os.chdir(C); sys.path.insert(0, C)
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

[f(v) for f, v in ((torch.backends.cuda.enable_flash_sdp, False), (torch.backends.cuda.enable_mem_efficient_sdp, False), (torch.backends.cuda.enable_math_sdp, True))]
import dataset.multibench as MB                                      # noqa: E402
import pytorch_lightning.callbacks as K                              # noqa: E402

_load = json.load; MB.json = types.SimpleNamespace(load=lambda f: {**_load(f), a.dataset: {"path": data}}); _ck = K.ModelCheckpoint; shutil.rmtree(os.path.join(out, "InfMasking"), ignore_errors=True)


class Keep(_ck):
    """the released choice of the epoch, and the weights after the last epoch (Lightning's save_last only copies the chosen epoch)"""
    def on_train_end(s, t, m): super().on_train_end(t, m); torch.save(dict(state_dict=m.state_dict(), epoch=t.fit_loop.epoch_progress.current.completed - 1, global_step=t.global_step), os.path.join(out, "last.ckpt"))      # noqa: E702,E704


K.ModelCheckpoint = Keep
if a.dataset == "mosei":
    f = os.path.join(C, "configs", "train_multibench.yaml"); s = open(f).read()
    if "\nmosei:" not in s: p = open(os.path.join(H, "..", "exp62_official_reproduction", "patches", "comm_mosei_extension.patch")).read(); open(f, "a").write("\n\n" + "\n".join(x[1:] for x in p.splitlines() if x[:1] == "+" and x[:3] != "+++") + "\n")      # noqa: E701,E702      this run works in its own copy
ARG = dict(mosi=("0.1", "0.25", "0.8", "5"), humor=("0.05", "2", "0.5", "4"), sarcasm=("0.05", "1", "0.5", "5")); ARG["mosei"] = ARG["mosi"]; t, lam, ratio, k = ARG[a.dataset]


class Tee:
    def __init__(s, f): s.f, s.s = open(f, "w"), sys.__stdout__
    def write(s, t): s.f.write(t); s.f.flush(); return s.s.write(t)      # noqa: E702
    def flush(s): s.f.flush(); s.s.flush()      # noqa: E702
    def __getattr__(s, k): return getattr(s.s, k)


log = os.path.join(out, "stdout.txt"); sys.stdout = Tee(log); t0 = time.time()
sys.argv = ["main_multibench.py", f"data.data_module.dataset={a.dataset}", f"data.data_module.num_workers={a.workers}", "model=infmasking", "optim.lr=1e-3", f"model.model.loss_kwargs.temperature={t}", f"model.model.loss_kwargs.mask_lambda={lam}", f"+model.model.encoder.mask_ratio={ratio}", f"+model.model.encoder.num_mask={k}", *(["+model.model.loss_kwargs.weights=[1,1,1,1,5]"] if a.dataset == "humor" else ["optim.weight_decay=5e-2"] if a.dataset == "sarcasm" else []), f"trainer.max_epochs={a.epochs}", f"seed={a.seed}", f"trainer.default_root_dir={out}", "trainer.devices=1", "+trainer.enable_progress_bar=false", "trainer.strategy=auto", f"hydra.run.dir={out}/hydra"]
runpy.run_path("main_multibench.py", run_name="__main__"); sys.stdout.flush(); G = sorted(glob.glob(f"{out}/**/*.ckpt", recursive=True)); last, best = [[f for f in G if (os.path.basename(f) == "last.ckpt") == w] for w in (True, False)]; assert len(last) == len(best) == 1, G; last, best = last[0], best[0]; sd = {n: torch.load(f, map_location="cpu", weights_only=False) for n, f in (("net", last), ("best", best))}
for n, v in sd.items(): assert all(bool(torch.isfinite(q).all()) for q in v["state_dict"].values()); torch.save(v["state_dict"], os.path.join(out, n + ".pth"))      # noqa: E701,E702
v = [float(x) for x in re.findall(r"Linear probe \([^)]*\): .*?acc1=([\d.]+)", open(log).read())]; res = dict(dataset=a.dataset, method="infmasking", seed=a.seed, epochs=sd["net"]["epoch"] + 1, best_epoch=sd["best"]["epoch"] + 1, updates=sd["net"]["global_step"], parameters=sum(q.numel() for q in sd["net"]["state_dict"].values()), minutes=(time.time() - t0) / 60, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, probes=v, torch=torch.__version__); assert res["epochs"] == a.epochs
# frozen features, as features62.py
sys.path.insert(0, os.path.join(H, "..", "exp64_matched_pipelines")); import pipe64 as P      # noqa: E402,E702
from models.inffusion import InfFusion                               # noqa: E402
from models.transformer import Transformer                           # noqa: E402
from pl_modules.infmasking import InfMasking                         # noqa: E402

d = P.A.Official(dict(mosei="mosei_multitask").get(a.dataset, a.dataset), "C")
for n, f in (("net", "features"), ("best", "features_best")):
    enc = InfFusion([Transformer(d.dim[k], 40, max_seq_length=50, positional_encoding=False, return_seq=True) for k in (1, 2)], [None, None], embed_dim=40, num_mask=0); net = InfMasking(enc, InfMasking._build_mlp(40, 512, 256), {}, dict(temperature=.1)); net.load_state_dict(sd[n]["state_dict"]); net = net.cuda().eval(); o = {}
    with torch.no_grad():
        for s in ("train", "valid", "test"):
            for j in range(0, len(d.len[s]), 64):
                x = [d.clean(s, k, np.arange(j, min(j + 64, len(d.len[s]))))[..., :-1] for k in (1, 2)]; z = net.encoder(x, mask_modalities=net.gen_all_possible_masks(2))[0]
                for k, q in zip(("v", "t", "cat"), z): o.setdefault(f"{s}_{k}", []).append(q.cpu()); o.setdefault(f"{s}_p{k}", []).append(net.head(q).cpu())      # noqa: E701,E702
    np.savez_compressed(os.path.join(out, f + ".npz"), **{k: torch.cat(q).numpy() for k, q in o.items()})
json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1); open(os.path.join(out, "DONE"), "w").close(); print("RESULT", json.dumps({k: q for k, q in res.items() if k != "probes"}), flush=True)
