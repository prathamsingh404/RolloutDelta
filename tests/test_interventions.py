import numpy as np
import pytest

from rollout_delta.disturb import delay, language
from rollout_delta.engine import execute
from rollout_delta.geometry import classify, score
from rollout_delta.schema import FACTORS, Factor, Scenario


@pytest.mark.parametrize(
    "k,v,field",
    [
        pytest.param("camera", 15, "rgb", marks=pytest.mark.graphics),
        pytest.param("light", -0.95, "rgb", marks=pytest.mark.graphics),
        pytest.param("brightness", 0.4, "rgb", marks=pytest.mark.graphics),
        pytest.param("noise", 0.15, "rgb", marks=pytest.mark.graphics),
        pytest.param("occlusion", 0.35, "rgb", marks=pytest.mark.graphics),
        ("position", 0.02, "q"),
        ("mass", 0.5, "q"),
        ("friction", 2, "q"),
        ("action_jitter", 6, "applied"),
        ("action_delay", 3, "applied"),
        ("observation_delay", 4, "obs"),
        ("gain", -0.4, "applied"),
    ],
)
def test_isolation(k, v, field):
    unit, _, high, _ = FACTORS[k]
    base = Scenario(horizon=36)

    def trial(val):
        return execute(
            base.change(factors=[Factor(kind=k, unit=unit, value=val)]),
            render=field == "rgb",
        )

    with pytest.raises(ValueError):
        trial(high + 1)
    clean = execute(base, render=field == "rgb")
    stressed = trial(v)
    assert not np.array_equal(clean.arrays[field], stressed.arrays[field])
    if field == "rgb":
        np.testing.assert_array_equal(clean.arrays["q"], stressed.arrays["q"])
    if k == "light":
        np.testing.assert_allclose(
            stressed.info["light_diffuse"],
            np.array(clean.info["light_diffuse"]) * (1 + v),
            rtol=1e-6,
        )
    for reset in [trial(0), execute(base, render=field == "rgb")]:
        for name, a in clean.arrays.items():
            if name != "timing":
                np.testing.assert_array_equal(a, reset.arrays[name])


def test_scene_contract():
    s = Scenario(env="libero_spatial", policy="smolvla_plus", variant=1726)
    for change in (dict(task=2), dict(initial_index=1), dict(variant=1729)):
        with pytest.raises(ValueError):
            s.change(**change)
    assert language("lift", s, 0) == "lift"
    assert (
        language(
            "lift",
            s.change(factors=[Factor(kind="paraphrase", unit="variant", value=1)]),
            0,
        )
        == "please lift"
    )
    assert delay([1], s, 0, "action") == 1


def test_secondary_score():
    good = np.array([0, 0, 0.05, 0.01, 0, 0, 1, 1, 0])
    assert score(good)
    bad = good.copy()
    bad[6] = 0
    assert not score(bad)
    assert classify([bad, good], True) == "success"
    bad[2] = 0
    assert classify([bad, good, bad], False) == "lift_then_lower"
