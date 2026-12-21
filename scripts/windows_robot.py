"""Run ONLY inside a dedicated Windows venv with robosuite 1.4.0."""

import importlib.metadata as md
import shutil
import sys
from pathlib import Path

if (
    sys.prefix == sys.base_prefix
    or sys.platform != "win32"
    or md.version("robosuite") != "1.4.0"
):
    raise SystemExit("requires isolated Windows robot environment")
root = Path(sys.prefix) / "Lib/site-packages"
target = root / "robosuite/utils/mujoco.dll"
if not target.exists():
    shutil.copyfile(root / "mujoco/mujoco.dll", target)
f = root / "robosuite/macros.py"
text = f.read_text()
if "MUJOCO_GPU_RENDERING = True" in text:
    f.write_text(
        text.replace("MUJOCO_GPU_RENDERING = True", "MUJOCO_GPU_RENDERING = False")
    )
