import os
import sqlite3

import pytest

from rollout_delta.scheduler import plan, resume, verify
from rollout_delta.schema import Scenario


def crash(s):
    os._exit(9)


def test_pool(tmp_path):
    d = tmp_path / "workers"
    plan(d, [Scenario(seed=i) for i in range(3)])
    assert resume(d, workers=2) == {"TASK_SUCCESS": 3}
    assert len(verify(d)) == 3
    with sqlite3.connect(d / "owner.sqlite") as db:
        db.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError):
            resume(d)


def test_crash(tmp_path):
    d = tmp_path / "crash"
    plan(d, [Scenario()], limit=2)
    assert resume(d, crash, retries=1) == {"INFRASTRUCTURE_ERROR": 1}
    with sqlite3.connect(d / "jobs.sqlite") as db:
        assert db.execute("select count(*) from history").fetchone() == (2,)
        assert db.execute("select starts from budget").fetchone() == (0,)
    with pytest.raises(ValueError):
        verify(d)


def test_deadline(tmp_path):
    d = tmp_path / "clock"
    plan(d, [Scenario()])
    assert resume(d, timeout=0.001) == {"INFRASTRUCTURE_ERROR": 1}
    with sqlite3.connect(d / "jobs.sqlite") as db:
        assert "timeout" in db.execute("select result from history").fetchone()[0]
