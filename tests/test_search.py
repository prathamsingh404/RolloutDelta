from hypothesis import given
from hypothesis import strategies as st

from rollout_delta.search import exhaustive, greedy


@given(st.sets(st.integers(0, 15)))
def test_truth_table(failing):
    failing.add(15)
    bits = (1, 2, 4, 8)

    def check(x):
        return sum(x) in failing

    result = exhaustive(bits, check)
    assert check(result) and len(result) == min(i.bit_count() for i in failing)
    local = greedy(bits, check)
    assert check(local)
    assert not any(check(tuple(i for i in local if i != j)) for j in local)


def test_multiple():
    def check(x):
        return 1 in x or {2, 3} <= set(x)

    assert greedy((1, 2, 3), check) == (2, 3)
    assert exhaustive((1, 2, 3), check) == (1,)
