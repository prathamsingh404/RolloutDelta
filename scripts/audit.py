"""Read-only checks of published records independent of plotting and selection."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from rollout_delta.bundle import read
from rollout_delta.oracle import interval
from rollout_delta.schema import Scenario

root = Path("evidence")


def get(path):
    return json.loads(path.read_text())


def summarize(path):
    r = get(path.with_suffix(".json"))
    s = Scenario.model_validate(r["scenario"])
    assert s.identity == r["identity"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as a:
        assert len(a["q"]) == 1 + r["steps"]
        assert np.max(abs(a["applied"])) <= 1
        assert np.all(np.isfinite(a["obs"]))
        assert a["image_hash"].shape == (r["steps"], 32)
        assert r["outcome"] in ("TASK_SUCCESS", "TASK_TIMEOUT")
        if r["outcome"] == "TASK_TIMEOUT":
            assert r["steps"] == s.horizon
    return r


def audit():
    for f in root.rglob("checksums.sha256"):
        read(f.parent)
    bench = root / "bench"
    for summary in get(bench / "summary.json")["reduction"]:
        r = get(bench / (summary["strategy"] + ".json"))
        assert len(r["trials"]) == r["used"] <= 200
        for i, t in enumerate(r["trace"]):
            trials = [x for x in r["trials"] if x["query"] == i]
            assert sum(x["category"] == r["target"] for x in trials) == t["hits"]
            assert len(trials) == t["n"]
        print(r["strategy"], r["retained"], r["used"], r["held"])
    study = [summarize(root / "vla" / str(i)) for i in range(15)]
    for i in range(3):
        group = study[i:9:3]
        assert len({r["scenario"]["task"] for r in group}) == 3
        print(i, Counter(r["outcome"] for r in group))
    c = root / "confirm"
    cases = get(c / "selection.json")["candidates"]
    assert len({x["identity"] for x in cases}) == 8
    selected = read(c / "selected")
    assert len(selected.scenario.factors) == min(
        len(r["scenario"]["factors"]) for r in cases if r["category"] == "timeout"
    )
    for mode in ["closed-loop", "open-loop"]:
        print(mode, get(c / (mode + ".json"))["status"])
    for arm in ["clean", "full", "selected"]:
        rows = [summarize(c / f"{seed}-{arm}") for seed in [5, 6]]
        k = sum(x["outcome"] == "TASK_TIMEOUT" for x in rows)
        print(arm, k, interval(k, len(rows)))


if __name__ == "__main__":
    audit()
