import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata

import psutil

from .schema import CAPS, Scenario


def doctor():
    out = dict(
        os=platform.platform(),
        arch=platform.machine(),
        python=sys.version,
        ram=psutil.virtual_memory().total,
        free=psutil.virtual_memory().available,
        disk_free=shutil.disk_usage(".").free,
        adapters=CAPS,
        model_cache=".weights",
        backend=os.getenv("MUJOCO_GL", "default"),
    )
    for name in [
        "mujoco",
        "torch",
        "lerobot",
        "hf-libero",
        "numpy",
        "pyarrow",
        "scipy",
        "robosuite",
        "transformers",
        "torchvision",
        "rollout-delta",
    ]:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        out["driver"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.free,memory.total",
                "--format=csv",
            ],
            text=True,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError) as e:
        out["driver_error"] = str(e)
    if out["torch"]:
        import torch

        out.update(cuda=torch.cuda.is_available(), runtime=torch.version.cuda)
        if out["cuda"]:
            out.update(
                compute=torch.cuda.get_device_capability(),
                gpu_memory=torch.cuda.mem_get_info(),
                cuda_test=float(torch.ones(1, device="cuda").sum()),
            )
    try:
        from .engine import execute

        out["render"] = execute(Scenario(horizon=1), render=True).arrays["rgb"].shape
    except Exception as e:
        out["render_error"] = str(e)
    return out
