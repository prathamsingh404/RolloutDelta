import numpy as np
import pytest

from rollout_delta.disturb import language, pixels
from rollout_delta.engine import execute
from rollout_delta.schema import FACTORS, Factor, Scenario


def factor(k, v, **kw):
    return Factor(kind=k, value=v, unit=FACTORS[k][0], **kw)


@pytest.mark.parametrize("kind", FACTORS)
def test_units(kind):
    s = (
        Scenario().change(factors=[factor(kind, 0)])
        if kind != "paraphrase"
        else Scenario(env="libero_spatial", policy="smolvla", factors=[factor(kind, 0)])
    )
    assert s.value(kind) == 0
    with pytest.raises(ValueError):
        factor(kind, FACTORS[kind][2] + 1)


def test_delays():
    s = Scenario.read("configs/experiments/stress.yaml")
    ep = execute(s)
    assert ep.category == "timeout"
    assert np.all(ep.arrays["applied"][:18] == 0)
    assert np.isclose(ep.arrays["applied"][18, 0], 0.24)
    a = execute(Scenario()).arrays
    b = execute(
        Scenario(factors=[factor("observation_delay", 2, start=5, duration=2)])
    ).arrays
    assert b["obs"][5] == a["obs"][3] and b["obs"][7] == a["obs"][7]
    for k, v in [("position", 0.03), ("mass", 0.5), ("friction", 0.5)]:
        assert not np.array_equal(
            a["state"], execute(Scenario(factors=[factor(k, v)])).arrays["state"]
        )
        np.testing.assert_array_equal(
            a["state"], execute(Scenario(factors=[factor(k, 0)])).arrays["state"]
        )


def test_pixels():
    x = np.full((8, 8, 3), 100, np.uint8)
    for k in ["brightness", "noise", "occlusion"]:
        assert not np.array_equal(x, pixels(x, Scenario(factors=[factor(k, 0.5)]), 0))
        np.testing.assert_array_equal(x, pixels(x, Scenario(factors=[factor(k, 0)]), 0))
    assert (
        language(
            "pick",
            Scenario(
                env="libero_spatial",
                policy="smolvla",
                factors=[factor("paraphrase", 1)],
            ),
            0,
        )
        == "please pick"
    )
