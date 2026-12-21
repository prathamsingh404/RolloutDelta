import pytest
from hypothesis import given
from hypothesis import strategies as st

from rollout_delta.schema import Factor, Scenario


@given(st.integers(0, 2**32 - 1))
def test_roundtrip(seed):
    s = Scenario(seed=seed)
    assert Scenario.model_validate_json(s.model_dump_json()).identity == s.identity


@given(
    st.floats(allow_nan=False, allow_infinity=False).filter(
        lambda x: x < 0 or x > 50 or not x.is_integer()
    )
)
def test_delay_bounds(x):
    with pytest.raises(ValueError):
        Factor(kind="action_delay", unit="steps", value=x)


def test_incompatible():
    with pytest.raises(ValueError):
        Scenario(env="push", policy="smolvla")
    with pytest.raises(ValueError):
        Scenario(
            policy="smolvla",
            env="libero_spatial",
            factors=[dict(kind="mass", unit="fraction", value=0.2)],
        )
    with pytest.raises(ValueError):
        Scenario(
            factors=[
                dict(kind="mass", unit="fraction", value=0.2, requires=["position"])
            ]
        )
