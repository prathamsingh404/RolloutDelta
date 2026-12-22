import pytest

from rollout_delta.engine import attempt
from rollout_delta.journal import persistent
from rollout_delta.oracle import Oracle
from rollout_delta.schema import Scenario


def test_recover(tmp_path):
    s = Scenario.read("evidence/bench/original/scenario.yaml")
    calls = []

    def worker(x):
        calls.append(x.identity)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return attempt(x)

    args = (tmp_path, s, "timeout", "ddmin", 50, 600, Oracle(2, 4))
    first, _ = persistent(*args, worker=worker)
    assert first["stop"] == "cancelled"
    second, w = persistent(*args, worker=worker)
    assert second["restored"] == 2 and second["interrupted"] == 1
    assert second["starts"] == len(calls) <= 50
    assert w and calls[2] == calls[3]
    with pytest.raises(ValueError):
        persistent(*args, groups={"gain": "control"})


@pytest.mark.parametrize("invalid", ["../outside", "witness-999", "C:/unrelated"])
def test_reject_changed_witness(tmp_path, invalid):
    import sqlite3

    s = Scenario.read("evidence/bench/original/scenario.yaml")
    args = (tmp_path, s, "timeout", "ddmin", 2, 600, Oracle(2, 4))
    persistent(*args)
    with sqlite3.connect(tmp_path / "trials.sqlite") as db:
        db.execute("UPDATE draws SET witness=? WHERE id=1", (invalid,))
    with pytest.raises(ValueError, match="invalid witness path"):
        persistent(*args)
