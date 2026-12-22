"""Build an offline trajectory explorer and static interval figure from verified records."""

import argparse
import json
from pathlib import Path

import numpy as np
from extension import summarize
from matplotlib import pyplot as plt


def build(root, out):
    stats, rows = summarize(root)
    keys = ["clean", "full", "delay", "candidate", "stress_pair"]
    names = [
        "Reference / clean",
        "Reference / full",
        "Reference / delay",
        "Plus / clean",
        "Plus / delay",
    ]
    colors = ["#05766e", "#bf5129", "#4e50a8", "#326998", "#a02b66"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (key, c) in enumerate(zip(keys, colors)):
        data = stats["arms"][key]
        a, b = data["pointwise"]
        y = 4 - i
        ax.plot([a, b], [y, y], color=c, lw=3, solid_capstyle="round")
        ax.plot(data["timeouts"] / data["n"], y, "o", ms=9, color=c)
        if "simultaneous" in data:
            ax.plot(data["simultaneous"], [y - 0.16] * 2, color=c, lw=1, marker="|")
        ax.text(1.05, y, f"{data['timeouts']} / {data['n']}", va="center", color=c)
    ax.axvline(0.7, color="#48576a", ls="--", lw=1)
    ax.set(
        yticks=[4, 3, 2, 1, 0],
        yticklabels=names,
        xlim=(-0.03, 1.18),
        xticks=np.arange(0, 1.01, 0.1),
        ylim=(-0.5, 4.55),
        xlabel="Timeout probability",
    )
    ax.set_title(
        "Twelve matched starts per condition", loc="left", fontweight="bold", pad=12
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", alpha=0.18)
    fig.text(
        0.025,
        0.015,
        "Thick lines show exact 95% intervals. Thin lines protect the three reference arms jointly. Dashed line marks 0.70.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(out.with_suffix(".png"), dpi=175)
    blocks = []
    for i in range(12):
        group = []
        for k in keys:
            r = next(
                r for r in rows if r["arm"] == k and r["key"].startswith(f"{i:02d}-")
            )
            path = (
                root
                / (k if k in ("candidate", "stress_pair") else "blocks")
                / (r["key"] + ".npz")
            )
            with np.load(path) as z:
                a = z["geometry"]
                trace = np.column_stack(
                    [
                        np.linalg.norm(a[:, :2] - a[:, 3:5], axis=1) * 100,
                        (a[:, 2] - a[0, 2]) * 100,
                        a[:, 7],
                        z["applied"][:, -1],
                    ]
                )
            group.append(
                dict(
                    task=r["task"],
                    start=r["start"],
                    seed=r["seed"],
                    result=r["diagnosis"].replace("_", " "),
                    trace=trace.round(4).tolist(),
                )
            )
        blocks.append(group)
    payload = json.dumps(
        dict(blocks=blocks, names=names, colors=colors), separators=(",", ":")
    ).replace("<", r"\u003c")
    out.write_text(
        Path(__file__)
        .with_suffix(".html")
        .read_text(encoding="utf8")
        .replace("__DATA__", payload),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    build(a.root, a.out)
