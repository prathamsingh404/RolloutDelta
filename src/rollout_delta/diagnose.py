from itertools import combinations

import numpy as np

from .engine import VALID, attempt
from .oracle import interval


def contrasts(values, confidence=0.95):
    """Bounded paired contrasts. Hoeffding bound remains nonzero for all ties."""
    x = np.array(values, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isin(x, [0, 1]).all():
        raise ValueError("expected paired binary cells")
    effect = float((x @ [1, -1, -1, 1]).mean())
    radius = float(4 * np.sqrt(np.log(2 / (1 - confidence)) / (2 * len(x))))
    return dict(
        effect=effect,
        n=len(x),
        interval=[max(-2.0, effect - radius), min(2.0, effect + radius)],
    )


def diagnose(s, n=20, worker=attempt):
    if n < 1:
        raise ValueError("positive count required")
    groups = [()] + [(f,) for f in s.factors] + list(combinations(s.factors, 2))
    rows = []
    cells = {}
    rates = []
    pairs = []
    for g in groups:
        name = "+".join(f.kind for f in g) or "clean"
        cell = []
        for i in range(n):
            ep = worker(s.change(seed=(s.seed + i) % 2**32, factors=g))
            rows.append(
                dict(
                    cell=name,
                    seed=ep.scenario.seed,
                    outcome=ep.outcome,
                    category=ep.category,
                    seconds=ep.info.get("seconds"),
                    error=ep.info.get("error"),
                )
            )
            if ep.outcome in VALID:
                cell.append(int(ep.outcome != "TASK_SUCCESS"))
        if len(cell) == n:
            cells[g] = cell
            rates.append(
                dict(
                    name=name,
                    n=n,
                    failure=sum(cell) / n,
                    interval=interval(sum(cell), n),
                )
            )
    for a, b in combinations(s.factors, 2):
        keys = [(), (a,), (b,), (a, b)]
        if all(k in cells for k in keys):
            pairs.append(
                dict(
                    a=a.kind,
                    b=b.kind,
                    **contrasts(list(zip(*(cells[k] for k in keys)))),
                )
            )
    return dict(
        scenario=s.model_dump(mode="json"),
        rates=rates,
        interactions=pairs,
        rows=rows,
        complete=len(groups) == len(cells),
    )


def timeline(path):
    import json
    from pathlib import Path

    from .bundle import read

    ep = read(path)
    events = [
        json.loads(line)
        for line in (Path(path) / "events.jsonl").read_text().splitlines()
    ]
    return dict(
        failure_category=ep.category,
        classification_method="terminal task predicate and horizon",
        observed_events=events,
        associated_perturbations=[x.kind for x in ep.scenario.factors],
        possible_explanations=[],
        unverified_assumptions=["No subsystem cause established"],
    )
