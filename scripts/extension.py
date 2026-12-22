"""Recompute outcomes, family-wise intervals and paired comparisons from raw records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from blocks import jobs
from layout_trials import plan
from stress_pair import paired_plan

from rollout_delta.bundle import digest, dump
from rollout_delta.geometry import classify, score
from rollout_delta.oracle import interval
from rollout_delta.regression import Gates, paired
from rollout_delta.robot import PLUS_REV, REV
from rollout_delta.schema import Scenario


def check(condition, label):
    if not condition:
        raise ValueError(label)


def load(root, key, s):
    stem = root / key
    row = json.loads(stem.with_suffix(".json").read_text())
    path = stem.with_suffix(".npz")
    n = row["steps"]
    check(
        digest(path) == row["sha256"]
        and s == Scenario.model_validate(row["scenario"])
        and row["identity"] == s.identity,
        key,
    )
    check(
        row["revision"] == (PLUS_REV if s.policy == "smolvla_plus" else REV)
        and row["replan"] == 10,
        key,
    )
    with np.load(path, allow_pickle=False) as data:
        a = dict(data)
    check(
        all(
            np.isfinite(v).all() and len(v) == n + int(k in ("state", "q"))
            for k, v in a.items()
        ),
        key,
    )
    check(
        a["command"].shape == a["applied"].shape == (n, 7)
        and np.max(abs(a["applied"])) <= 1,
        key,
    )
    frames = np.vstack([row["initial_geometry"], a["geometry"]])
    ok = score(frames[-1])
    check(not any(map(score, frames[:-1])) and row["geometry_mismatches"] == 0, key)
    check(
        (ok and row["outcome"] == "TASK_SUCCESS")
        or (not ok and n == s.horizon and row["outcome"] == "TASK_TIMEOUT"),
        key,
    )
    check(row["diagnosis"] == classify(frames, ok), key)
    return dict(
        key=key,
        seed=s.seed,
        task=s.task,
        start=s.initial_index,
        variant=s.variant,
        steps=n,
        success=ok,
        diagnosis=row["diagnosis"],
        allocated=row["allocated"],
        reserved=row["reserved"],
        rss=row["rss"],
        seconds=row["seconds"],
        initial=a["state"][0].tolist(),
        mean_replan_ms=float(a["timing"][::10, 0].mean() * 1000),
        mean_sim_ms=float(a["timing"][:, 1].mean() * 1000),
    )


def summarize(root):
    arms = {
        k: []
        for k in [
            "clean",
            "full",
            "delay",
            "candidate",
            "stress_pair",
            "layouts_base",
            "layouts_plus",
        ]
    }
    for folder, spec in [
        ("blocks", jobs()),
        ("candidate", jobs(True)),
        ("stress_pair", paired_plan()),
        ("layouts", plan()),
    ]:
        for key, s in spec:
            a = (
                key.split("-")[-1]
                if folder == "blocks"
                else ("layouts_plus" if s.policy == "smolvla_plus" else "layouts_base")
                if folder == "layouts"
                else folder
            )
            arms[a].append(load(root / folder, key, s))
    rows = []
    stats = {}
    for arm, series in arms.items():
        for i, r in enumerate(series):
            other = arms["layouts_base" if arm.startswith("layouts") else "clean"][i]
            check(
                all(
                    r[k] == other[k]
                    for k in ("task", "seed", "start", "variant", "initial")
                ),
                arm,
            )
            rows.append(dict(arm=arm, **{k: v for k, v in r.items() if k != "initial"}))
        n = len(series)
        k = sum(not r["success"] for r in series)
        stats[arm] = dict(
            n=n,
            timeouts=k,
            pointwise=interval(k, n),
            steps=sum(r["steps"] for r in series),
            events=dict(Counter(r["diagnosis"] for r in series)),
            median_steps=float(np.median([r["steps"] for r in series])),
            median_replan_ms=float(np.median([r["mean_replan_ms"] for r in series])),
        )
        if arm in ("clean", "full", "delay"):
            stats[arm]["simultaneous"] = interval(k, n, 1 - 0.05 / 3)

    def passed(k):
        return stats["clean"][k][1] < 0.7 and all(
            stats[a][k][0] >= 0.7 for a in ["full", "delay"]
        )

    def compare(left, right):
        return paired(
            *[[r["success"] for r in arms[a]] for a in [left, right]], Gates()
        )

    device = np.genfromtxt(root / "device.csv", delimiter=",", names=True)
    summary = dict(
        arms=stats,
        pointwise_gate=passed("pointwise"),
        simultaneous_gate=passed("simultaneous"),
        clean_comparison=compare("clean", "candidate"),
        stress_comparison=compare("delay", "stress_pair"),
        matching_diagnoses=sum(
            a["diagnosis"] == b["diagnosis"]
            for a, b in zip(arms["delay"], arms["full"])
        ),
        peak_bytes={
            k: max(r[k] for r in rows) for k in ("rss", "allocated", "reserved")
        },
        device=dict(
            samples=len(device),
            elapsed_s=float(device["elapsed_s"][-1]),
            peak_MiB=float(max(device["mem_MiB"])),
            mean_W=float(device["power_W"].mean()),
            energy_Wh=float(
                np.trapezoid(device["power_W"], device["elapsed_s"]) / 3600
            ),
        ),
    )
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    stats, rows = summarize(args.root)
    for name, obj in [("summary", stats), ("rows", rows)]:
        file = args.root / (name + ".json")
        if args.verify:
            check(json.loads(file.read_text()) == obj, name)
        else:
            dump(file, obj)
    print(json.dumps(stats, indent=2))
