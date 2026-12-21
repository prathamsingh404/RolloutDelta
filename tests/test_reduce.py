import pytest

from rollout_delta.engine import Episode
from rollout_delta.reduce import METHODS, reduce_case
from rollout_delta.schema import Scenario


@pytest.mark.parametrize("method", [*METHODS, "random"])
def test_reduce(method):
    s = Scenario.read("configs/experiments/stress.yaml").change(
        env="synthetic", policy="and"
    )
    r = reduce_case(s, "synthetic", method, 400)
    assert r["confirmed_reduction"] and r["retained"] == 2
    assert len(r["trials"]) == r["used"] <= 400
    assert not {x["seed"] for x in r["trials"] if x["stage"] == "search"} & {
        x["seed"] for x in r["trials"] if x["stage"] != "search"
    }


def test_budget():
    s = Scenario.read("configs/experiments/stress.yaml").change(
        env="synthetic", policy="flaky"
    )
    r = reduce_case(s, "synthetic", limit=2)
    assert r["used"] == 2 and not r["confirmed"]
    r = reduce_case(
        s, "synthetic", worker=lambda s: Episode(s, "SIMULATOR_ERROR", "unknown")
    )
    assert r["stop"] == "execution_error" and not r["confirmed"]
    r = reduce_case(s.change(policy="nonmonotone"), "synthetic", "ddmin")
    assert r["stop"] == "original_not_established"
