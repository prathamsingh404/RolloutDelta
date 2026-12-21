import json
from pathlib import Path

from rollout_delta.bundle import read
from rollout_delta.regression import entries
from rollout_delta.replay import replay


def test_published():
    base = Path("evidence/bench")
    assert len(entries(base / "corpus")) == 2
    for name in ("original", "reduced", "nominal", "slow"):
        read(base / name)
    assert replay(base / "reduced")["status"] == "exact"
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
