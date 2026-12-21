"""Regenerate small multiples and pointwise intervals from the CPU pilot."""

import json
from collections import Counter

import numpy as np

from .bundle import dump, read
from .engine import OUTCOMES
from .oracle import interval
from .reduce import METHODS


def generate(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def get(name):
        return json.loads((root / (name + ".json")).read_text())

    def lines(name):
        return [
            json.loads(x) for x in (root / (name + ".jsonl")).read_text().splitlines()
        ]

    def count(rows):
        c = Counter(x["outcome"] for x in rows)
        return {k: c[k] for k in OUTCOMES}

    data = [get(name) for name in [*METHODS, "random"]]
    diag = get("diagnostics")
    curve = lines("curve")
    discovery = lines("discovery")
    replays = get("replays")
    reg = get("regression/report")["reports"]
    blue = "#205493"
    teal = "#007f73"
    red = "#ba482b"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.ravel()
    points = []
    for delay in sorted({x["scenario"]["factors"][0]["value"] for x in curve}):
        group = [
            x
            for x in curve
            if x["scenario"]["factors"][0]["value"] == delay
            and x["outcome"] in OUTCOMES[:3]
        ]
        n = len(group)
        k = sum(x["outcome"] != "TASK_SUCCESS" for x in group)
        if n:
            points.append((delay, k / n, *interval(k, n)))
    x, y, lows, highs = np.array(points).T
    a.plot(x, y, "o-", color=blue)
    a.fill_between(x, lows, highs, color=blue, alpha=0.15)
    a.set(
        title="Failure probability  ·  pointwise 95% intervals",
        xlabel="Action delay (control steps)",
        ylabel="Fraction",
    )
    names = [f["kind"] for f in diag["scenario"]["factors"]]
    heat = np.full((len(names), len(names)), np.nan)
    for v in diag["interactions"]:
        i, j = names.index(v["a"]), names.index(v["b"])
        heat[i, j] = heat[j, i] = v["effect"]
    b.imshow(heat, cmap="RdBu_r", vmin=-2, vmax=2)
    b.set(
        xticks=range(len(names)),
        yticks=range(len(names)),
        xticklabels=names,
        yticklabels=names,
        title="Pair interaction  ·  additive failure scale",
    )
    b.tick_params(axis="x", labelrotation=30)
    for i, j in zip(*np.where(np.isfinite(heat))):
        b.text(j, i, f"{heat[i, j]:.2f}", ha="center")
    for r in data:
        if r["strategy"] not in ("statistical-ddmin", "greedy", "ddmin", "repeated"):
            continue
        hits = [
            t
            for t in r["trace"]
            if t["stage"] == "search" and t["verdict"] == "failure_retained"
        ]
        c.step(
            [0] + [t["used"] for t in hits] + [r["used"]],
            [r["initial"]] + [len(t["factors"]) for t in hits] + [r["retained"]],
            where="post",
            label=r["strategy"],
        )
    c.set(
        title="Smallest retained case during search",
        xlabel="Rollouts, including confirmation at the end",
        ylabel="Factors",
    )
    c.legend()
    data.sort(key=lambda r: r["used"])
    d.barh(
        [r["strategy"] for r in data],
        [r["used"] for r in data],
        color=[teal if r["confirmed_reduction"] else red for r in data],
    )
    d.set(
        title="Cost per case  ·  teal indicates confirmation",
        xlabel="Started rollouts",
        xlim=(0, max(r["limit"] for r in data)),
    )
    fig.savefig(root / "reduction.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    a, b, c, d, e, f = axes.ravel()
    for mode, r in replays.items():
        a.plot(
            np.arange(len(r["curve"])) / read(root / "reduced").info["control_hz"],
            r["curve"],
            label=mode,
        )
    a.set(
        title="Largest recorded deviation",
        xlabel="Seconds",
        ylabel="Mixed native units",
    )
    a.legend()
    groups = Counter(r["category"] for r in discovery)
    b.bar(list(groups), list(groups.values()), color=blue)
    b.set_title("Discovery outcomes")
    for i, k in enumerate(["reference", "candidate"]):
        c.bar(np.arange(len(reg)) + 0.35 * i, [r[k] for r in reg], width=0.35, label=k)
    c.set(
        title="Matched success fraction",
        xticks=range(len(reg)),
        xticklabels=[r["id"][:6] for r in reg],
    )
    c.legend()
    d.bar(range(len(curve)), [r["rss"] / 2**20 for r in curve], color=teal)
    d.set(title="Resident memory at episode end", xlabel="Sweep index", ylabel="MiB")
    e.hist([r["seconds"] * 1000 for r in curve], bins=22, color=blue)
    e.set(title="Episode duration", xlabel="ms", ylabel="Count")
    r = next(r for r in data if r["strategy"] == "statistical-ddmin")
    rows = [t for t in r["trace"] if t["stage"] == "search" and t["n"]]
    f.barh(range(len(rows)), [t["hits"] / t["n"] for t in rows], color=red)
    f.set(
        yticks=range(len(rows)),
        yticklabels=[" + ".join(t["factors"]) or "clean" for t in rows],
        title="Search trials by subset",
        xlabel="Observed timeout fraction",
    )
    f.tick_params(axis="y", labelsize=7)
    fig.savefig(root / "execution.png", dpi=160)
    plt.close(fig)
    result = dict(
        reduction=[
            {
                k: v
                for k, v in r.items()
                if k
                in (
                    "strategy",
                    "initial",
                    "retained",
                    "used",
                    "confirmed_reduction",
                    "stop",
                    "elapsed",
                    "minimality",
                )
            }
            for r in data
        ],
        reduction_counts=count([t for r in data for t in r["trials"]]),
        diagnostics=count(diag["rows"]),
        sweep=count(curve),
        discovery={
            m: count([x for x in discovery if x["method"] == m])
            for m in ("random", "grid")
        },
        intervals=points,
        regression=count([x for r in reg for x in r["rows"]]),
        replays={k: v["status"] for k, v in replays.items()},
    )
    dump(root / "summary.json", result)
    return result
