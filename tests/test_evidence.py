import json
import sys
from pathlib import Path

from rollout_delta.bundle import read
from rollout_delta.regression import entries
from rollout_delta.replay import replay


def test_published():
    base = Path("evidence/bench")
    assert len(entries(base / "corpus")) == 2
    for name in ("original", "reduced", "nominal", "slow"):
        read(base / name)
    # This checked-in reference was produced on Windows. Same-host exactness
    # is also required independently in test_replay on every platform.
    published = replay(base / "reduced")
    assert published["same_outcome"] and published["same_length"]
    assert published["outcome"] == "TASK_TIMEOUT" and published["steps"] == 60
    assert published["max_absolute"]["applied"] == 0.0
    if sys.platform == "win32":
        assert published["status"] == "exact"
    else:
        peak = max(published["max_absolute"].values())
        assert published["status"] == (
            "exact"
            if peak == 0
            else "within_tolerance"
            if peak <= 1e-8
            else "outcome_reproduced"
        )
        assert published["block_displacement_m"] < 0.001

    for row in json.loads((base / "summary.json").read_text())["reduction"]:
        r = json.loads((base / (row["strategy"] + ".json")).read_text())
        assert row["used"] == len(r["trials"]) <= r["limit"]
        for i, test in enumerate(r["trace"]):
            draws = [d for d in r["trials"] if d["query"] == i]
            assert test["n"] == len(draws)
            assert test["hits"] == sum(d["category"] == r["target"] for d in draws)


def test_vla_data():
    import numpy as np

    from rollout_delta.schema import Scenario

    for i in range(15):
        p = Path("evidence/vla") / str(i)
        r = json.loads(p.with_suffix(".json").read_text())
        assert Scenario.model_validate(r["scenario"]).identity == r["identity"]
        with np.load(p.with_suffix(".npz"), allow_pickle=False) as a:
            assert a["applied"].shape == (r["steps"], 7)
            assert a["image_hash"].shape == (r["steps"], 32)
            assert np.isfinite(a["state"]).all()
