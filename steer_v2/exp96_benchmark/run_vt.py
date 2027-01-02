"""Exp96, authors' code on Vision & Touch: released InfMasking repository (3e10249), its entry points and the arguments of run_scripts/multibench_run.sh, for InfMasking and for CoMM (model=comm of the same repository: temperature .1, default weights, same widths and rate).
Released split (by file: its test trajectories are in training; its validation set is its test set). One change: the samples are read from our arrays (cache96.py) instead of the h5 files; `--check` compares the two readings.
Kept: last epoch, and the epoch the released rule keeps (best score on "validation", which is the test set here). Compared with published numbers only.
    python3 run_vt.py --task visionandtouch|visionandtouch-bin --model infmasking|comm --seed 42 --official <copy of the repository> --cache <vt_full> --out <folder>"""
import argparse, json, os, re, runpy, sys, time, types      # noqa: E401

ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True, choices=("visionandtouch", "visionandtouch-bin")); ap.add_argument("--model", required=True, choices=("infmasking", "comm")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--official", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--workers", type=int, default=20); ap.add_argument("--files", type=int, default=0, help="TEST ONLY: first files of each split"); ap.add_argument("--check", default="", help="folder of the h5 files: compare and stop")
a = ap.parse_args(); out = os.path.join(os.path.abspath(a.out), a.task, f"{a.model}_s{a.seed}"); cache = os.path.abspath(a.cache); a.check = a.check and os.path.abspath(a.check); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "DONE")) and not a.check: print("already finished", out); sys.exit()      # noqa: E701,E702
for m, names in {"sentence_transformers": ("SentenceTransformer",), "sentence_transformers.util": ("batch_to_device",), "lavis": (), "lavis.models": ("load_model",), "gdown": ()}.items():
    q = types.ModuleType(m); [setattr(q, n, None) for n in names]; sys.modules[m] = q
os.chdir(a.official); sys.path.insert(0, os.getcwd())
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402
import dataset.multibench as MB                                      # noqa: E402
import dataset.robotics.multimodal_manipulation as R                 # noqa: E402

V = R.MultimodalManipulationDataset; X = {k: np.load(os.path.join(cache, k + ".npy"), mmap_mode="r") for k in ("image", "force", "proprio", "contact")}; files = json.load(open(os.path.join(cache, "files.json")))["files"]; h5 = V._get_single, V._get_filenames


def names(self, seed):
    idx = np.arange(len(files)); np.random.default_rng(seed).shuffle(idx); n = len(files) - int(self.test_ratio * len(files)); idx = idx[:n] if self.split == "train" else idx[n:]; return idx[:a.files or None]


def single(self, f, t):
    s = dict(image=R.Image.fromarray(np.array(X["image"][f, t])), force=np.array(X["force"][f, t], np.float64), proprio=np.array(X["proprio"][f, t], np.float64), ee_yaw_next=np.array(X["proprio"][f, t + 1][:self.action_dim], np.float64), contact_next=np.array(X["contact"][f, t + 1] > 0).astype(int)); return self.transform(s) if self.transform else s


if a.check:
    for sp in ("train", "test"):
        kw = dict(root=a.check, split=sp); d = V(**kw); j = [3, 57 % len(d.dataset_path)]; old = [h5[0](d, d.dataset_path[i], t) for i in j for t in (0, 31)]; nm = [os.path.basename(f) for f in d.dataset_path]; V._get_filenames, V._get_single = names, single; e = V(**kw); new = [e._get_single(e.dataset_path[i], t) for i in j for t in (0, 31)]; V._get_single, V._get_filenames = h5
        assert nm == [files[i] for i in e.dataset_path]; print(sp, len(nm), "files, same order; largest difference", {k: max(float(np.abs(np.asarray(o[k], float) - np.asarray(w[k], float)).max()) for o, w in zip(old, new)) for k in new[0]})
    sys.exit()
V._get_filenames, V._get_single = names, single; _l = json.load; MB.json = types.SimpleNamespace(load=lambda f: {**_l(f), "visionandtouch": {"path": cache}})
import evaluation.linear_probe_reg as EP                            # noqa: E402


class MSE:
    """mean squared error per output, as MeanSquaredError(num_outputs=n) of recent torchmetrics, absent from the version installed here"""
    def __init__(s, num_outputs=1): s.n = num_outputs
    def to(s, _): return s
    def reset(s): pass
    def __call__(s, p, y): e = ((p.to(torch.float64) - y.to(torch.float64)) ** 2).reshape(len(p), -1).mean(0); return e if s.n > 1 else e.mean()      # noqa: E702


class Pearson(MSE):
    """correlation per output"""
    def __call__(s, p, y): p, y = (q.to(torch.float64).reshape(len(q), -1) for q in (p, y)); p, y = p - p.mean(0), y - y.mean(0); return (p * y).sum(0) / (p.norm(dim=0) * y.norm(dim=0)).clamp(min=1e-12)      # noqa: E702


class R2(MSE):
    """mean over outputs of the coefficient of determination"""
    def __init__(s, num_outputs=1, multioutput=""): super().__init__(num_outputs)
    def __call__(s, p, y): p, y = (q.to(torch.float64).reshape(len(q), -1) for q in (p, y)); return (1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean()      # noqa: E702


EP.MeanSquaredError, EP.PearsonCorrCoef, EP.R2Score = MSE, Pearson, R2; reg = a.task == "visionandtouch"; import evaluation.linear_probe as EC; REC, W_ = [], (EP if reg else EC); ev_ = W_.evaluate_linear_probe      # noqa: E702,E402


def record(*q, **k): r = ev_(*q, **k); REC.append({n: float(v) for n, v in r.items() if np.ndim(v) == 0 or getattr(v, "ndim", 1) == 0}); return r      # noqa: E702      the released code prints three decimals only


W_.evaluate_linear_probe = record; A = [f"data.data_module.dataset={a.task}", f"model={a.model}", f"model.model.encoder.embed_dim={128 if reg else 512}", "optim.lr=1e-4", "model.model.loss_kwargs.temperature=0.1"]
if reg: A += ["linear_probing.use_sklearn=true", "linear_probing._target_=evaluation.linear_probe_reg.LinearProbingRegCallback", "~linear_probing.fastsearch"]      # noqa: E701
if a.model == "infmasking": A += ["model.model.loss_kwargs.mask_lambda=1", f"+model.model.encoder.mask_ratio={.5 if reg else .7}", f"+model.model.encoder.num_mask={4 if reg else 6}"] + ["+model.model.loss_kwargs.weights=[1,1,1,1,5]"] * reg      # noqa: E701
entry = "main_multibench_reg.py" if reg else "main_multibench.py"; log = os.path.join(out, "stdout.txt")


class Tee:
    def __init__(s, f): s.f, s.s = open(f, "w"), sys.__stdout__
    def write(s, t): s.f.write(t); s.f.flush(); return s.s.write(t)      # noqa: E702
    def flush(s): s.f.flush(); s.s.flush()      # noqa: E702
    def __getattr__(s, k): return getattr(s.s, k)


sys.stdout = Tee(log); t0 = time.time(); sys.argv = [entry] + A + [f"data.data_module.num_workers={a.workers}", f"trainer.max_epochs={a.epochs}", f"seed={a.seed}", f"trainer.default_root_dir={out}", "trainer.devices=1", "+trainer.enable_progress_bar=false", "trainer.strategy=auto", f"hydra.run.dir={out}/hydra"]
runpy.run_path(entry, run_name="__main__"); sys.stdout.flush(); key = "mse" if reg else "acc1"
v = REC; s = [q[key] for q in v]; best = (min if reg else max)(s)
import glob                                                          # noqa: E402
ck = {os.path.basename(f): re.findall(rf"{key}=([\d.]+)", f) for f in glob.glob(f"{out}/**/*.ckpt", recursive=True)}      # the file name keeps six decimals of the error
res = dict(task=a.task, model=a.model, seed=a.seed, epochs=a.epochs, metric=key, last=s[-1], best_epoch_of_released_rule=best, checkpoints=ck, curve=s, last_all=v[-1], probes=len(v), minutes=round((time.time() - t0) / 60, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), split="released: by file, test trajectories in training, validation = test"); json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1); open(os.path.join(out, "DONE"), "w").close(); print("RESULT", json.dumps({k: q for k, q in res.items() if k != "curve"}), flush=True)
