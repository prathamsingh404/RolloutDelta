import pytest

from rollout_delta.bundle import write
from rollout_delta.engine import execute
from rollout_delta.regression import (
    Gates,
    add,
    compare_case,
    entries,
    paired,
    regression,
)
from rollout_delta.schema import Scenario


def test_decisions():
    g = Gates()
    assert paired([True] * 20, [False] * 20, g)["status"] == "regression"
    assert paired([False] * 20, [True] * 20, g)["status"] == "improvement"
    assert paired([True] * 20, [True] * 20, g)["status"] == "inconclusive"
    assert paired([True] * 200, [True] * 200, g)["status"] == "unchanged_within_margin"
    assert compare_case(Scenario(), "servo", "smolvla")["status"] == "incompatible"
    with pytest.raises(ValueError):
        paired([True], [], g)


def test_corpus(tmp_path):
    p = tmp_path / "corpus"
    a = write(execute(Scenario(policy="slow")), tmp_path / "a")
    assert add(p, a) == add(p, a)
    assert len(entries(p, "slow")) == 1
    assert regression(p, "servo", "slow", tmp_path / "results") == 1
    assert "regression" in (tmp_path / "results" / "junit.xml").read_text()
