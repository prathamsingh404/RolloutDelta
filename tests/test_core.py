import pytest

from rollout_delta.engine import Budget, execute
from rollout_delta.schema import Scenario


def test_fixture():
    s = Scenario.read("configs/experiments/stress.yaml").change(
        env="synthetic", policy="and"
    )
    assert execute(s).category == "synthetic"
    assert execute(s.change(factors=())).category == "success"
    assert s.identity != s.change(seed=5).identity
    for bad in [
        dict(policy="servo"),
        dict(factors=[s.factors[0]] * 2),
        dict(factors=[dict(kind="mass", unit="g", value=1)]),
    ]:
        with pytest.raises(ValueError):
            s.change(**bad)
    b = Budget(1)
    b.charge()
    with pytest.raises(StopIteration):
        b.charge()
