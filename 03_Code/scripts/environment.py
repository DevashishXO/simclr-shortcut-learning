"""Record the actual runtime and verify GPU arithmetic against CPU."""
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime

import psutil
import torch

root = Path(__file__).resolve().parents[2]
logs = root / "04_Results" / "logs"
logs.mkdir(parents=True, exist_ok=True)
ram = psutil.virtual_memory()
info = dict(timestamp=datetime.now().astimezone().isoformat(), python=sys.executable,
            version=platform.python_version(), os=platform.platform(),
            venv=sys.prefix if sys.prefix != sys.base_prefix else os.getenv("CONDA_PREFIX"),
            ram_total_gib=ram.total / 2**30, ram_available_gib=ram.available / 2**30,
            disk_free_gib=shutil.disk_usage(root).free / 2**30,
            cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
for package in ("torch", "torchvision", "numpy", "pandas", "sklearn", "scipy",
                "matplotlib", "seaborn", "psutil", "PIL"):
    try:
        info[package] = importlib.import_module(package).__version__
    except Exception as exc:
        info[package] = repr(exc)
if shutil.which("nvidia-smi"):
    info["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
         "--format=csv"], text=True).strip()
if torch.cuda.is_available():
    info["gpu"] = torch.cuda.get_device_name()
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    g = x.cuda()
    result = (g @ g.T).cpu()
    torch.testing.assert_close(result, x @ x.T, atol=0, rtol=0)
    info["verified_cuda_matmul_sum"] = result.sum().item()
name = "environment_local" if info["venv"] else "environment_base"
record = json.dumps(info, indent=2)
(logs / (name + ".json")).write_text(record, encoding="utf-8")
print(record)
