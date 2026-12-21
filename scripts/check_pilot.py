"""Cross-check the logged arrays independently of the high-level runner."""

import json
from pathlib import Path

import numpy as np

for file in Path("runs/pilot").glob("*.json"):
    r = json.loads(file.read_text())
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as a:
        n = r["steps"]
        assert a["q"].shape[0] == n + 1
        assert a["obs"].shape == (n, 8)
        assert a["applied"].shape == (n, 7)
        np.testing.assert_array_equal(a["applied"], a["command"].clip(-1, 1))
        assert np.ptp(a["q"][:, 0]) > 0
        assert r["allocated"] > 0
        print(
            file,
            n,
            r["outcome"],
            np.percentile(a["timing"], [50, 95], axis=0),
            r["allocated"],
        )
