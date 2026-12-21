import numpy as np

from rollout_delta.engine import execute
from rollout_delta.schema import Scenario


def test_push():
    s = Scenario()
    ep = execute(s)
    a = ep.arrays
    assert ep.outcome == "TASK_SUCCESS" and a["q"][-2, 1] < 0.22 <= a["q"][-1, 1]
    assert a["contacts"].max() > 4
    other = execute(s, initial=a["state"][0], actions=a["applied"])
    np.testing.assert_array_equal(a["state"], other.arrays["state"])
    assert execute(s.change(horizon=2)).outcome == "TASK_TIMEOUT"
