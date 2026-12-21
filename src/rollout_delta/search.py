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
