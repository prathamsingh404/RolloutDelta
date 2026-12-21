"""Injected faults are infrastructure checks. No policy statistics."""

import sqlite3
import subprocess
import sys

import pytest

from rollout_delta.engine import attempt
from rollout_delta.scheduler import plan, resume, verify
from rollout_delta.schema import Scenario


def test_hard_exit_and_rollback(tmp_path):
    root = tmp_path / "queue"
    plan(root, [Scenario()], limit=3)
    code = """import sys,os
from rollout_delta.scheduler import resume
from rollout_delta.engine import execute
def interrupt(case):
    execute(case)
    os._exit(17)
resume(sys.argv[1], interrupt)
"""
    proc = subprocess.run([sys.executable, "-c", code, str(root)], timeout=90)
    assert proc.returncode == 17
    with sqlite3.connect(root / "jobs.sqlite") as db:
        assert db.execute("SELECT status,attempts FROM jobs").fetchone() == (
            "RUNNING",
            1,
        )
        db.execute("UPDATE jobs SET status='TASK_SUCCESS'")
        db.rollback()
        assert db.execute("SELECT status FROM jobs").fetchone() == ("RUNNING",)
    (root / "1-1").mkdir()
    (root / "1-1" / "manifest.json").write_text("{broken")
    with pytest.raises(ValueError):
        verify(root)
    assert resume(root) == {"TASK_SUCCESS": 1}
    assert verify(root)[0]["artifact"] == "1-2"
    assert (root / "1-1" / "manifest.json").exists()


def test_missing_renderer_and_policy(monkeypatch):
    from rollout_delta import push, robot
    from rollout_delta.engine import PolicyError

    def renderer(*args, **kw):
        raise OSError("no backend")

    monkeypatch.setattr(push.mj, "Renderer", renderer)
    assert attempt(Scenario(), render=True).outcome == "INFRASTRUCTURE_ERROR"

    def broken(*args, **kw):
        raise PolicyError("missing checkpoint")

    monkeypatch.setattr(robot, "libero", broken)
    assert (
        attempt(Scenario(env="libero_spatial", policy="smolvla")).outcome
        == "POLICY_ERROR"
    )


def test_wall_budget():
    from rollout_delta.engine import Budget

    b = Budget(2, 0)
    with pytest.raises(StopIteration, match="wall_budget"):
        b.charge()
    assert b.used == 0
