"""Track A: the released CoMM entry point main_multibench.py, run with the README command (100 epochs, AdamW 1e-3, weight decay 1e-2, batch 64), one GPU. The probe of the released callback (validation picks C, refit on train + validation, balanced accuracy on test) runs after every epoch; the reported number is the last epoch.
Compatibility only: sentence_transformers, lavis and gdown are replaced by empty modules (pretrained text and BLIP models, downloads: never used here); attention uses the plain "math" kernel (see run_factorcl.py); catalog.json is written with our paths. For MOSEI, which CoMM did not evaluate, patches/comm_mosei_extension.patch adds one configuration block: an EXTENSION, not a reproduction.
    python3 run_comm.py --dataset mosi --seed 42 --official <folder> --out <folder>          (data: a folder with <dataset>.json catalog given by --catalog)"""
import argparse
import json
import os
import re
import runpy
import sys
import time
import types

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=("mosi", "mosei", "humor", "sarcasm"), required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--official", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=100, help="other values: TEST ONLY"); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
out = os.path.join(os.path.abspath(a.out), a.dataset, f"comm_s{a.seed}"); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "DONE")):
    print("already finished", out); sys.exit()
for m, names in {"sentence_transformers": ("SentenceTransformer",), "sentence_transformers.util": ("batch_to_device",), "lavis": (), "lavis.models": ("load_model",), "gdown": ()}.items():
    q = types.ModuleType(m); [setattr(q, n, None) for n in names]; sys.modules[m] = q
C = os.path.join(os.path.abspath(a.official), "CoMM"); data = os.path.abspath(a.data); os.chdir(C); sys.path.insert(0, C); import torch      # noqa: E402
[f(v) for f, v in ((torch.backends.cuda.enable_flash_sdp, False), (torch.backends.cuda.enable_mem_efficient_sdp, False), (torch.backends.cuda.enable_math_sdp, True))]
import dataset.multibench as MB                                     # noqa: E402
_load = json.load; MB.json = types.SimpleNamespace(load=lambda f: {**_load(f), a.dataset: {"path": data}})      # the catalog entry, without writing into the official tree


class Tee:
    def __init__(self, f): self.f, self.s = open(f, "w"), sys.__stdout__
    def write(self, t): self.f.write(t); self.f.flush(); return self.s.write(t)
    def flush(self): self.f.flush(); self.s.flush()
    def __getattr__(self, k): return getattr(self.s, k)


log = os.path.join(out, "stdout.txt"); sys.stdout = Tee(log); t0 = time.time(); sys.argv = ["main_multibench.py", f"data.data_module.dataset={a.dataset}", f"data.data_module.num_workers={a.workers}", "model=comm", f"trainer.max_epochs={a.epochs}", "optim.lr=1e-3", "optim.weight_decay=1e-2", f"seed={a.seed}", f"trainer.default_root_dir={out}", "trainer.devices=1", "+trainer.enable_progress_bar=false", f"hydra.run.dir={out}/hydra"]
runpy.run_path("main_multibench.py", run_name="__main__"); sys.stdout.flush()
v = [dict((k, float(x)) for k, x in re.findall(r"(\w+)=([\d.]+)", ln)) for ln in open(log) if ln.startswith("Linear probe")]; assert len(v) == a.epochs + 1, f"{len(v)} probes"
import glob                                                         # noqa: E402
ck = sorted(glob.glob(f"{out}/**/*.ckpt", recursive=True), key=os.path.getmtime)[-1]; sd = torch.load(ck, map_location="cpu", weights_only=False); n = sum(q.numel() for q in sd["state_dict"].values()); assert all(bool(torch.isfinite(q).all()) for q in sd["state_dict"].values()), "non-finite weights"; torch.save(sd["state_dict"], os.path.join(out, "net.pth"))
res = dict(dataset=a.dataset, method="comm", seed=a.seed, epochs=a.epochs, checkpoint_epoch=sd["epoch"] + 1, updates=sd["global_step"], parameters=n, minutes=(time.time() - t0) / 60, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, untrained=v[0], trained=v[-1], best_epoch_on_test=max(q["acc1"] for q in v[1:]), curve=[q["acc1"] for q in v], torch=torch.__version__)
json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1); open(os.path.join(out, "DONE"), "w").close(); print("RESULT", json.dumps({k: q for k, q in res.items() if k != "curve"}), flush=True)
