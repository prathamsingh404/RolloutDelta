import sqlite3

import pytest

from rollout_delta.scheduler import plan, resume, verify
from rollout_delta.schema import Scenario


def test_recovery(tmp_path):
    p = tmp_path / "jobs"
    plan(p, [Scenario(), Scenario()])

    def interrupt(s):
        raise KeyboardInterrupt()

    assert resume(p, interrupt) == {"CANCELLED": 1, "NOT_EXECUTED": 1}
    with pytest.raises(ValueError):
        verify(p)
    assert resume(p) == resume(p) == {"TASK_SUCCESS": 2}
    assert len(verify(p)) == 2
    with sqlite3.connect(p / "jobs.sqlite") as db:
        assert db.execute("select starts from budget").fetchone() == (1,)


def test_oom(tmp_path):
    p = tmp_path / "j"
    plan(p, [Scenario()])

    def oom(s):
        raise MemoryError("fixture")

    assert resume(p, oom) == {"INFRASTRUCTURE_ERROR": 1}


def test_process_loss(tmp_path):
    p = tmp_path / "j"
    plan(p, [Scenario()])

    def crash(s):
        raise SystemExit()

    with pytest.raises(SystemExit):
        resume(p, crash)
    assert resume(p) == {"TASK_SUCCESS": 1}
