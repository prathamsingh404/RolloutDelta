import pytest
from scipy.stats import binom

from rollout_delta.oracle import Oracle, Verdict


def test_exact():
    o = Oracle()
    assert o.decide(20, 20)[0] == Verdict.YES
    assert o.decide(0, 20)[0] == Verdict.NO
    assert o.decide(14, 20)[0] == Verdict.MAYBE
    assert o.decide(10, 10)[0] == Verdict.MAYBE
    assert o.decide(5, 5, True)[0] == Verdict.MAYBE
    with pytest.raises(ValueError):
        Oracle(6, 5)


@pytest.mark.parametrize("p", [0.001, 0.1, 0.5, 0.69, 0.7, 0.9, 0.999])
def test_any_look_union_bound(p):
    o = Oracle()
    total = 0.0
    for n in range(o.low, o.high + 1):
        for k in range(n + 1):
            lower, h = o.decide(k, n, True)[1]
            if p < lower or p > h:
                total += binom.pmf(k, n, p)
    assert total <= 0.05
