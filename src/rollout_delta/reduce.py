import random
import time
from dataclasses import asdict

from . import search
from .engine import VALID, Budget, attempt
from .oracle import Oracle, Verdict, interval

METHODS = {
    "exhaustive": search.exhaustive,
    "greedy": search.greedy,
    "ddmin": search.ddmin,
    "repeated": search.ddmin,
    "statistical-ddmin": search.ddmin,
    "fixed": search.ddmin,
    "hierarchical": search.hierarchical,
    "interaction": search.pairs,
    "magnitude": search.magnitude,
}


def reduce_case(
    s,
    target,
    strategy="statistical-ddmin",
    limit=200,
    seconds=7200,
    oracle=Oracle(),
    worker=attempt,
    weights=None,
    groups=None,
):
    """Search decisions are exploratory. Holdout is never consulted by the selector."""
    if (
        strategy not in (*METHODS, "random")
        or target == "success"
        or limit < 1
        or seconds <= 0
    ):
        raise ValueError("invalid request")
    if groups and (
        set(groups) - {f.kind for f in s.factors}
        or not all(isinstance(g, str) and g for g in groups.values())
    ):
        raise ValueError("invalid grouping")
    weights = weights or {}
    if any(not 0 < w < 1e9 for w in weights.values()):
        raise ValueError("weights must be positive")

    def cost(xs):
        return sum(weights.get(f.kind, 1.0) for f in xs)

    budget = Budget(limit, seconds)
    confirm = oracle.high
    reserve = 3 * confirm if limit >= 3 * confirm + 1 else 0
    sequential = strategy == "statistical-ddmin"
    statistical = sequential or strategy == "fixed"
    draws = oracle.high if statistical else oracle.low if strategy == "repeated" else 1
    trace = []
    trials = []
    cache = {}
    best = s.factors
    stop = "search_complete"

    def evaluate(xs, stage):
        is_search = stage == "search"
        try:
            case = s.change(factors=xs)
        except ValueError:
            trace.append(
                dict(
                    stage=stage,
                    verdict=Verdict.INVALID,
                    factors=[f.kind for f in xs],
                    used=budget.used,
                )
            )
            return Verdict.INVALID
        k = n = 0
        verdict = Verdict.MAYBE
        ci = [0.0, 1.0]
        reason = None
        for j in range(draws if is_search else confirm):
            if is_search and budget.used >= limit - reserve:
                reason = "rollout_budget"
                break
            try:
                budget.charge()
            except StopIteration as e:
                reason = str(e)
                break
            seed = (s.seed + j + (0 if is_search else 2**31)) % 2**32
            ep = worker(case.change(seed=seed))
            trials.append(
                dict(
                    stage=stage,
                    query=len(trace),
                    seed=seed,
                    outcome=ep.outcome,
                    category=ep.category,
                    seconds=ep.info.get("seconds"),
                    error=ep.info.get("error"),
                )
            )
            if ep.outcome not in VALID:
                reason = "execution_error"
                break
            k += int(ep.category == target)
            n += 1
            if is_search and not statistical:
                if n == draws:
                    verdict = Verdict.YES if k / n >= oracle.threshold else Verdict.NO
                    ci = interval(k, n)
            elif n == oracle.high or (is_search and sequential and n >= oracle.low):
                verdict, ci = oracle.decide(k, n, is_search and sequential)
            if verdict != Verdict.MAYBE:
                break
        trace.append(
            dict(
                stage=stage,
                factors=[f.kind for f in xs],
                values=[f.value for f in xs],
                hits=k,
                n=n,
                interval=ci,
                verdict=verdict,
                used=budget.used,
                cost=cost(xs),
            )
        )
        if reason:
            raise StopIteration(reason)
        return verdict

    def accept(xs):
        nonlocal best
        if xs not in cache:
            cache[xs] = evaluate(xs, "search")
        if cache[xs] != Verdict.YES:
            return False
        if cost(xs) < cost(best) or (
            cost(xs) == cost(best)
            and sum(abs(f.value) for f in xs) < sum(abs(f.value) for f in best)
        ):
            best = xs
        return True

    held = {}
    try:
        try:
            if not accept(s.factors):
                stop = "original_not_established"
            elif strategy == "random":
                options = list(search.subsets(s.factors))
                random.Random(s.seed).shuffle(options)
                for xs in options:
                    accept(xs)
            elif strategy == "hierarchical":
                search.hierarchical(s.factors, accept, groups)
            elif weights and strategy == "exhaustive":
                for xs in sorted(search.subsets(s.factors), key=cost):
                    if accept(xs):
                        break
            else:
                METHODS[strategy](s.factors, accept)
        except StopIteration as e:
            stop = str(e)
        if reserve and stop not in ("execution_error", "wall_budget"):
            for stage, xs in [
                ("nominal", ()),
                ("original", s.factors),
                ("reduced", best),
            ]:
                held[stage] = evaluate(xs, stage)
    except StopIteration as e:
        stop = str(e)
    except KeyboardInterrupt:
        stop = "cancelled"
    uncertain = Verdict.MAYBE in cache.values()
    if stop == "search_complete" and uncertain:
        stop = "uncertain"
    if stop == "search_complete" and best == s.factors:
        stop = "no_smaller_found"
    verified = (
        held.get("nominal") == Verdict.NO
        and held.get("original") == held.get("reduced") == Verdict.YES
    )
    minimum = strategy == "exhaustive" and stop in (
        "search_complete",
        "no_smaller_found",
    )
    return dict(
        strategy=strategy,
        weights=weights,
        groups=groups,
        target=target,
        original=s.model_dump(mode="json"),
        reduced=s.change(factors=best).model_dump(mode="json"),
        initial=len(s.factors),
        retained=len(best),
        fraction_removed=1 - len(best) / len(s.factors) if s.factors else None,
        oracle=asdict(oracle),
        limit=limit,
        seconds_limit=seconds,
        used=budget.used,
        queries=len(trace),
        elapsed=time.monotonic() - budget.start,
        stop=stop,
        held=held,
        confirmed=verified,
        confirmed_reduction=verified and best != s.factors,
        minimality="finite_min_cost" if minimum else "not_certified",
        trace=trace,
        trials=trials,
    )
