"""Recompute the wrapper comparison and matched arm results from numeric logs."""

import json
from pathlib import Path

import numpy as np

from rollout_delta.schema import Scenario

base = Path("evidence")


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


upstream = read(base / "upstream" / "upstream.npz")
for p in (base / "vla" / "0.npz", base / "layout" / "layout.npz"):
    data = read(p)
    n = min(len(data["command"]), len(upstream["command"]))
    print(
        p,
        n,
        {
            k: float(abs(data[k][:n] - upstream[k][:n]).max())
            for k in ("obs", "command", "applied")
        },
    )
    if p.parent.name == "layout":
        for k in ("obs", "command", "applied"):
            np.testing.assert_array_equal(data[k], upstream[k])
for i in range(9):
    old = json.loads((base / "vla" / f"{i}.json").read_text())
    new = json.loads((base / "matched" / f"{i}.json").read_text())
    s = Scenario.model_validate(old["scenario"]).change(policy="smolvla_contiguous")
    assert s.identity == new["identity"]
    a = read(base / "matched" / f"{i}.npz")
    assert a["applied"].shape == (new["steps"], 7)
    assert np.isfinite(a["state"]).all()
    print(i, old["outcome"], old["steps"], new["outcome"], new["steps"])
