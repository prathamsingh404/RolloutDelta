"""Repeat just the three matched arms with upstream tensor strides."""

import sys
from pathlib import Path

import numpy as np

from rollout_delta.bundle import dump
from rollout_delta.engine import attempt
from rollout_delta.robot import unload
from rollout_delta.schema import Scenario

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
s = Scenario.read("configs/experiments/vision.yaml").change(policy="smolvla_contiguous")
try:
    for i in range(9):
        arm = [(), s.factors[:1], s.factors][i % 3]
        ep = attempt(s.change(task=i // 3, factors=arm))
        dump(out / f"{i}.json", ep.summary())
        print(i, ep.outcome, ep.info.get("steps"), flush=True)
        if not ep.arrays:
            raise RuntimeError(ep.info)
        np.savez_compressed(out / f"{i}.npz", **ep.arrays)
finally:
    unload()
