"""Small paired pilot. Write each trajectory before starting the next."""

import json
import sys
from pathlib import Path

import numpy as np

from rollout_delta.engine import attempt
from rollout_delta.robot import unload
from rollout_delta.schema import Scenario

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=False)
s = Scenario.read("configs/experiments/vision.yaml")
jobs = [
    s.change(task=i, factors=f)
    for i in range(3)
    for f in [(), s.factors[:1], s.factors]
]
jobs.extend(
    s.change(factors=f)
    for f in [
        s.factors[1:],
        s.factors[1:2],
        s.factors[2:],
        s.factors[:2],
        s.factors[::2],
        s.factors,
    ]
)
try:
    for i, job in enumerate(jobs):
        ep = attempt(job)
        print(i, ep.outcome, ep.info.get("steps"), ep.info.get("error"), flush=True)
        (root / f"{i}.json").write_text(json.dumps(ep.summary(), indent=2))
        if not ep.arrays:
            raise RuntimeError(ep.info)
        np.savez_compressed(root / f"{i}.npz", **ep.arrays)
finally:
    unload()
