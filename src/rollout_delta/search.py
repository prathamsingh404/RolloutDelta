"""Search over ordered tuples. Only accept after an affirmative verdict."""

from itertools import combinations


def subsets(xs):
    for i in range(len(xs) + 1):
        yield from combinations(xs, i)


def exhaustive(xs, accept):
    for candidate in subsets(xs):
        if accept(candidate):
            return candidate
    return xs


def greedy(xs, accept):
    while xs:
        for i in range(len(xs)):
            sub = xs[:i] + xs[i + 1 :]
            if accept(sub):
                xs = sub
                break
        else:
            break
    return xs


def ddmin(xs, accept):
    gran = 2
    while len(xs) >= 2:
        intervals = [
            (i * len(xs) // gran, (i + 1) * len(xs) // gran) for i in range(gran)
        ]
        chunks = [xs[a:b] for a, b in intervals]
        complements = [xs[:a] + xs[b:] for a, b in intervals]
        for sub in chunks + complements:
            if accept(sub):
                xs = sub
                gran = max(2, gran - 1)
                break
        else:
            if gran == len(xs):
                break
            gran = min(len(xs), gran * 2)
    if xs and accept(()):
        return ()
    return xs


def hierarchical(xs, accept, groups=None):
    from .schema import FACTORS

    def family(f):
        return (groups or {}).get(f.kind, FACTORS[f.kind][3])

    for group in dict.fromkeys(family(f) for f in xs):
        sub = tuple(f for f in xs if family(f) != group)
        if accept(sub):
            xs = sub
    return greedy(xs, accept)


def pairs(xs, accept):
    for i in (0, 1, 2):
        for sub in combinations(xs, i):
            if accept(sub):
                return sub
    return greedy(xs, accept)


def magnitude(xs, accept):
    for f in xs:
        for scale in (0.25, 0.5, 0.75):
            value = f.value * scale
            if f.unit in ("steps", "variant"):
                value = float(round(value))
            if value == 0 or abs(value) >= abs(f.value):
                continue
            sub = tuple(
                x.model_copy(update={"value": value}) if x == f else x for x in xs
            )
            if accept(sub):
                xs = sub
                break
    return greedy(xs, accept)
