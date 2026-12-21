"""CPU pilot with a common ceiling and separate confirmation streams."""

import json
import random
import time
from pathlib import Path

from .bundle import dump, write
from .diagnose import diagnose
from .doctor import doctor
from .engine import attempt, execute
from .reduce import METHODS, reduce_case
from .regression import add, regression
from .replay import replay
from .schema import Factor, Scenario
from .search import subsets


def discover(s, method, n):
    options = list(subsets(s.factors))
    rng = random.Random(s.seed)
    for i in range(n):
        if method == "random":
            xs = rng.choice(options)
        elif method == "grid":
            xs = options[i % len(options)]
        else:
            raise ValueError(method)
        yield s.change(factors=xs, seed=(s.seed + i) % 2**32)


def benchmark(s, out):
    if s.env != "push":
        raise ValueError("push benchmark only")
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "hardware.json", doctor())
    t = time.perf_counter()
    original = execute(s)
    if original.category != "timeout":
        raise ValueError("expected push timeout")
    write(original, out / "original")
    clean = s.change(factors=())
    write(execute(clean), out / "nominal")
    rows = []
    for method in [*METHODS, "random"]:
        r = reduce_case(s, original.category, method)
        dump(out / f"{method}.json", r)
        print(method, r["used"], r["retained"], r["confirmed"], flush=True)
        rows.append(r)
    selected = next(r for r in rows if r["strategy"] == "statistical-ddmin")
    chosen = Scenario.model_validate(selected["reduced"])
    parent = json.loads((out / "original" / "manifest.json").read_text())["run"]
    write(execute(chosen), out / "reduced", parent)
    reports = {
        mode: replay(out / "reduced", mode) for mode in ("open-loop", "closed-loop")
    }
    if chosen.factors:
        reports["counterfactual"] = replay(
            out / "reduced", "counterfactual", chosen.factors[0].kind
        )
    dump(out / "replays.json", reports)
    add(
        out / "corpus",
        out / "reduced",
        ["stress"],
        selected,
        reports["closed-loop"]["status"],
    )
    write(execute(clean.change(policy="slow")), out / "slow")
    add(out / "corpus", out / "slow", ["control"])
    regression(out / "corpus", "servo", "slow", out / "regression")
    dump(out / "diagnostics.json", diagnose(s, 40))
    with (out / "discovery.jsonl").open("w") as file:
        for method in ("random", "grid"):
            for case in discover(s, method, 64):
                ep = attempt(case)
                file.write(json.dumps(dict(method=method, **ep.summary())) + "\n")
    with (out / "curve.jsonl").open("w") as file:
        for j in (0, 5, 10, 15, 18, 19, 20, 21, 22, 25, 30):
            for i in range(20):
                ep = attempt(
                    clean.change(
                        seed=1000 + i,
                        factors=[Factor(kind="action_delay", value=j, unit="steps")],
                    )
                )
                file.write(json.dumps(ep.summary()) + "\n")
    dump(
        out / "resources.json",
        dict(
            seconds=time.perf_counter() - t,
            bytes_before_figures=sum(
                p.stat().st_size for p in out.rglob("*") if p.is_file()
            ),
        ),
    )
