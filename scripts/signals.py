"""Figures and systems measurements from the original finite subset ladder and held-out blocks."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from extension import summarize

from rollout_delta.bundle import dump


def plot(root):
    stats, rows = summarize(root)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1])
    )
    labels = {
        "no_target_finger_contact": "No finger contact",
        "other_bowl_contact_only": "Other bowl only",
        "contact_without_lift": "Contact, no lift",
        "lift_without_placement": "Lift, no placement",
        "lift_then_lower": "Lift then lower",
    }
    keys = [
        k
        for k in labels
        if any(stats["arms"][a]["events"].get(k, 0) for a in ("full", "delay"))
    ]
    positions = np.arange(len(keys))[::-1]
    for arm, offset, c in [("full", 0.18, "#bf5129"), ("delay", -0.18, "#4e50a8")]:
        left.barh(
            positions + offset,
            [stats["arms"][arm]["events"].get(k, 0) for k in keys],
            height=0.34,
            color=c,
            label=arm.capitalize(),
        )
    left.set(
        yticks=positions,
        yticklabels=[labels[k] for k in keys],
        xlabel="Episodes per arm",
        title="Observed events before timeout",
    )
    left.legend(frameon=False, loc="lower right")
    raw = [
        json.loads((root.parent / "vla" / f"{i}.json").read_text())
        for i in [2, 9, 10, 0]
    ]
    current = set(f["kind"] for f in raw[0]["scenario"]["factors"])
    names = ["Full"]
    for r in raw[1:]:
        retained = set(f["kind"] for f in r["scenario"]["factors"])
        (removed,) = current - retained
        names.append("Remove " + removed.replace("observation_", ""))
        current = retained
    steps = np.array([r["steps"] for r in raw])
    delta = np.diff(steps, prepend=0)
    for i, (v, n) in enumerate(zip(delta, steps)):
        right.bar(
            i, v, bottom=n - v, color="#05766e" if v < 0 else "#bf5129", width=0.62
        )
        right.text(i, n + 7, str(n), ha="center")
        if i < 3:
            right.plot([i + 0.31, i + 0.69], [n, n], color="#455760", ls=":")
    right.set(
        xticks=range(4),
        xticklabels=names,
        ylabel="Controls to termination",
        ylim=(0, max(steps) * 1.2),
        title="Pilot removal waterfall",
    )
    right.tick_params(axis="x", labelrotation=18)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(root / "signals.png", dpi=170)
    timing = {}
    for r in rows:
        folder = (
            r["arm"]
            if r["arm"] in ["candidate", "stress_pair"]
            else "layouts"
            if r["arm"].startswith("layouts_")
            else "blocks"
        )
        trace = root / folder / (r["key"] + ".npz")
        meta = trace.with_suffix(".json")
        with np.load(trace) as a:
            timing[folder + "/" + r["key"]] = dict(
                bytes=trace.stat().st_size + meta.stat().st_size,
                steps_per_wall_second=r["steps"] / r["seconds"],
                seconds_outside_step_timers=r["seconds"] - float(a["timing"].sum()),
                policy_pipeline_p95_ms=float(
                    np.percentile(a["timing"][:, 0], 95) * 1000
                ),
                sim_p95_ms=float(np.percentile(a["timing"][:, 1], 95) * 1000),
            )
    dump(root / "systems.json", timing)


if __name__ == "__main__":
    plot(Path("evidence/extension"))
