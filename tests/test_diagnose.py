import pytest

from rollout_delta.diagnose import contrasts, diagnose
from rollout_delta.schema import Scenario


@pytest.mark.parametrize(
    "row,effect", [([0, 0, 0, 1], 1), ([0, 1, 1, 0], -2), ([0, 1, 0, 1], 0)]
)
def test_contrast(row, effect):
    assert contrasts([row] * 10)["effect"] == effect


def test_matched():
    s = Scenario.read("configs/experiments/stress.yaml").change(
        env="synthetic", policy="and"
    )
    d = diagnose(s, 4)
    assert len(d["rows"]) == 64 and sum(p["effect"] for p in d["interactions"]) == 1
