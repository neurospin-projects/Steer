"""Exp67: the released CoMM entry point main_mmimdb.py (commit f1fc87f) with the README command: +model=comm model.model.encoder.embed_dim=768 +data=mmimdb +mmimdb.encoders.1.mask_prob=0.15 trainer.max_epochs=100. One GPU.
Replaced: file reading (data67.py); the probe of the released callback, which fits 7 x 23 scikit-learn models after EVERY epoch and hands the TEST macro-F1 to ModelCheckpoint, is moved after training: the fusion block is saved after every epoch, and eval67.py computes the released probe on it (epochs 70 and 100, best on test as released, best on validation).
    python3 comm67.py --seed 42 [--epochs 100]"""
import argparse
import json
import os
import runpy
import sys
import time

import torch

import data67 as M

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=100, help="other values: TEST ONLY"); ap.add_argument("--batches", type=int, default=0, help="TEST ONLY"); a = ap.parse_args(); out = os.path.join(os.environ.get("SMOKE_OUT") or M.BASE, "comm", f"comm_s{a.seed}"); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "DONE")):
    print("already finished", out); sys.exit()
M.official(); os.chdir(M.COMM); import pytorch_lightning as pl      # noqa: E402,E702
import pytorch_lightning.callbacks as K                             # noqa: E402
import evaluation.linear_probe as LP                                # noqa: E402

t0, log = time.time(), []


class Saver(pl.Callback):
    def __init__(self, **_): pass

    def on_validation_epoch_end(self, tr, m):
        e = tr.current_epoch + 1; torch.save({k: v.cpu() for k, v in m.encoder.fusion_transformer.state_dict().items()}, os.path.join(out, f"fusion_ep{e:03d}.pth")); g = {k: float(v) for k, v in tr.callback_metrics.items() if v.numel() == 1}; log.append(dict(epoch=e, minutes=(time.time() - t0) / 60, lr=tr.optimizers[0].param_groups[0]["lr"], updates=tr.global_step, **g))
        json.dump(log, open(os.path.join(out, "train_log.json"), "w")); print("epoch", e, f"{(time.time() - t0) / 60:.1f} min", {k: round(v, 3) for k, v in g.items() if "loss" in k and "step" not in k}, "lr %.2e" % log[-1]["lr"], flush=True)
        if e == a.epochs:
            t = [n for n, p in m.named_parameters() if p.requires_grad]; torch.save({k: v.cpu() for k, v in m.head.state_dict().items()}, os.path.join(out, "head.pth")); json.dump(dict(seed=a.seed, epochs=e, updates=tr.global_step, minutes=(time.time() - t0) / 60, trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad), trainable_modules=sorted({".".join(n.split(".")[:3]) for n in t}), peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(), torch=torch.__version__, command=sys.argv, weight_decay=[(g_["weight_decay"], sum(p.numel() for p in g_["params"])) for g_ in tr.optimizers[0].param_groups]), open(os.path.join(out, "config.json"), "w"), indent=1); open(os.path.join(out, "DONE"), "w").close()


LP.LinearProbingCallback = Saver; K.ModelCheckpoint = lambda **_: pl.Callback()
sys.argv = ["main_mmimdb.py", "+model=comm", "model.model.encoder.embed_dim=768", "+data=mmimdb", "+mmimdb.encoders.1.mask_prob=0.15", f"trainer.max_epochs={a.epochs}", f"seed={a.seed}", f"trainer.default_root_dir={out}", "trainer.devices=1", "+trainer.enable_progress_bar=false", "+trainer.enable_checkpointing=false", f"data.data_module.num_workers={max(1, min(22, int(os.environ.get('SLURM_CPUS_PER_TASK', 20)) - 2))}", f"hydra.run.dir={out}/hydra"] + ([f"+trainer.limit_train_batches={a.batches}", f"+trainer.limit_val_batches={a.batches}"] if a.batches else [])
runpy.run_path("main_mmimdb.py", run_name="__main__")
