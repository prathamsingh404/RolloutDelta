"""One controlled change to the recorded input pipeline. Run after upstream.py."""

import json
import sys
from pathlib import Path

import numpy as np

from rollout_delta.engine import execute
from rollout_delta.robot import unload
from rollout_delta.schema import Scenario

out = Path(sys.argv[1])
out.mkdir(exist_ok=False, parents=True)
try:
    ep = execute(
        Scenario.read("configs/experiments/libero.yaml").change(
            policy="smolvla_contiguous"
        )
    )
    np.savez_compressed(out / "layout.npz", **ep.arrays)
    with np.load("evidence/upstream/upstream.npz", allow_pickle=False) as ref:
        n = min(len(ep.arrays["command"]), len(ref["command"]))
        result = dict(
            **ep.summary(),
            common_steps=n,
            upstream_steps=len(ref["command"]),
            max_difference={
                k: float(np.max(abs(ep.arrays[k][:n] - ref[k][:n])))
                for k in ("obs", "command", "applied")
            },
        )
        print(result)
        (out / "summary.json").write_text(json.dumps(result, indent=2))
finally:
    unload()
