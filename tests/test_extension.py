"""The independently recorded GPU traces must be inspectable without installing PyTorch."""

import json
from pathlib import Path

import numpy as np
import pytest

from rollout_delta.bundle import digest
from rollout_delta.checkpoint import Checkpoint
from rollout_delta.engine import Episode
from rollout_delta.geometry import classify, score
from rollout_delta.oracle import interval
from rollout_delta.replay import compare
from rollout_delta.schema import Scenario

ROOT = Path("evidence/extension")


def test_transfer():
    data = json.loads((ROOT / "summary.json").read_text())
    assert data["pointwise_gate"] and not data["simultaneous_gate"]
    assert interval(12, 12)[0] > 0.7 > interval(12, 12, 1 - 0.05 / 3)[0]
    assert data["matching_diagnoses"] == 9
    rows = json.loads((ROOT / "rows.json").read_text())
    assert len(rows) == 66
    for r in rows:
        arm = r["arm"]
        folder = (
            arm
            if arm in ["stress_pair", "candidate"]
            else "layouts"
            if arm.startswith("layouts_")
            else "blocks"
        )
        stem = ROOT / folder / r["key"]
        record = json.loads(stem.with_suffix(".json").read_text())
        assert digest(stem.with_suffix(".npz")) == record["sha256"]
        assert (
            record["identity"] == Scenario.model_validate(record["scenario"]).identity
        )
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as a:
            all_frames = np.vstack([record["initial_geometry"], a["geometry"]])
            assert not any(map(score, all_frames[:-1]))
            assert score(all_frames[-1]) == r["success"]
            assert classify(all_frames, r["success"]) == r["diagnosis"]


def test_continuation():
    root = ROOT / "continuation"

    def episode(stem):
        meta = json.loads((root / (stem + ".json")).read_text())
        with np.load(root / (stem + ".npz"), allow_pickle=False) as z:
            return Episode(
                Scenario.model_validate(meta["scenario"]),
                meta["outcome"],
                meta["category"],
                dict(z),
                meta,
            )

    source, restored = episode("source"), episode("restored")
    point = Checkpoint(root, source.scenario, 37, True)
    assert len(point.data["queue"]) == 3
    assert compare(source, restored, "resume")["status"] == "exact"
    with pytest.raises(ValueError):
        Checkpoint(root, source.scenario.change(seed=1), 37, True)
    restored.arrays["obs"][8, 3] += 0.1
    result = compare(source, restored, "resume")
    assert result["observed_eef_rotation_rad"] > 0 and result["first_step"] == 8


def test_probes_and_recovery():
    probes = json.loads((ROOT / "probes.json").read_text())
    assert len(probes) == 22
    for r in probes:
        assert r["same_initial"]
        if r["probe"] in ("restored", "clean"):
            assert not any(r["different_steps"].values())
        else:
            assert r["different_steps"]["applied"] > 0
    a, b = json.loads((ROOT / "history.json").read_text())["attempts"]
    assert a["status"] == "INFRASTRUCTURE_ERROR" and b["status"] == "TASK_SUCCESS"


def test_cpu_repeat():
    def stable(p):
        obj = json.loads(p.read_text())
        for row in obj["reduction"]:
            row.pop("elapsed")
        return obj

    assert stable(ROOT / "cpu_repeat.json") == stable(
        ROOT.parent / "bench" / "summary.json"
    )
