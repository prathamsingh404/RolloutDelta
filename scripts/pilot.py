"""Offline checkpoint qualification with uncaught errors for debugging."""

import json
import sys
from pathlib import Path

import numpy as np

from rollout_delta.engine import execute
from rollout_delta.schema import Scenario

s = Scenario.read("configs/experiments/libero.yaml")
out = Path("runs/pilot")
out.mkdir(parents=True, exist_ok=True)
for i in map(int, sys.argv[1:] or [0]):
    ep = execute(s.change(task=i))
    print(ep.summary(), flush=True)
    (out / f"{i}.json").write_text(json.dumps(ep.summary(), indent=2))
    np.savez_compressed(out / f"{i}.npz", **ep.arrays)
