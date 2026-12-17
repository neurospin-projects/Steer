"""Environment verification (Test 2): imports, versions, a CUDA computation, precision support, memory reporting.
    python steer_v2/tgcc/verify_env.py            (in a GPU job)      python steer_v2/tgcc/verify_env.py --no-gpu  (login node)
"""
import importlib
import json
import platform
import sys

mods = ["torch", "torchvision", "numpy", "scipy", "sklearn", "pandas", "matplotlib", "yaml", "PIL", "einops", "tqdm", "joblib", "tensorboard"]
out = {"python": sys.version.split()[0], "platform": platform.platform(), "versions": {}}
for m in mods:
    try:
        out["versions"][m] = getattr(importlib.import_module(m), "__version__", "ok")
    except Exception as e:                                  # noqa: BLE001
        out["versions"][m] = f"MISSING ({type(e).__name__}: {e})"
import torch                                                 # noqa: E402
out["torch_cuda_build"] = torch.version.cuda
out["cudnn"] = torch.backends.cudnn.version()
out["cuda_arch_list"] = torch.cuda.get_arch_list() if torch.cuda.is_available() or hasattr(torch.cuda, "get_arch_list") else None
if "--no-gpu" not in sys.argv:
    assert torch.cuda.is_available(), "no CUDA device visible in this job"
    out["n_gpu"] = torch.cuda.device_count()
    p = torch.cuda.get_device_properties(0)
    out["gpu"] = dict(name=p.name, vram_gb=round(p.total_memory / 2 ** 30, 2), capability=f"{p.major}.{p.minor}", sms=p.multi_processor_count)
    out["sm70_in_build"] = "sm_70" in torch.cuda.get_arch_list()
    out["bf16_supported"] = torch.cuda.is_bf16_supported()
    out["tf32_matmul_flag"] = torch.backends.cuda.matmul.allow_tf32
    x = torch.randn(2048, 2048, device="cuda")
    ref = (x.double() @ x.double()).float()
    out["fp32_matmul_maxrel"] = float(((x @ x) - ref).abs().max() / ref.abs().max())
    out["fp16_matmul_maxrel"] = float(((x.half() @ x.half()).float() - ref).abs().max() / ref.abs().max())
    torch.cuda.reset_peak_memory_stats()
    y = torch.empty(256, 2 ** 20, device="cuda")              # 1 GiB
    out["mem_report_gib"] = dict(allocated=round(torch.cuda.memory_allocated() / 2 ** 30, 3), reserved=round(torch.cuda.memory_reserved() / 2 ** 30, 3),
                                 peak=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
    del y
    free, total = torch.cuda.mem_get_info()
    out["mem_get_info_gib"] = dict(free=round(free / 2 ** 30, 2), total=round(total / 2 ** 30, 2))
print(json.dumps(out, indent=1))
bad = [m for m, v in out["versions"].items() if str(v).startswith("MISSING")]
print("ENV OK" if not bad else f"ENV MISSING: {bad}")
