"""Prespecified matched study. One directory per run. Resume complete records."""

import argparse
import json
from pathlib import Path

import numpy as np

from rollout_delta.bundle import digest, dump, revision
from rollout_delta.engine import attempt
from rollout_delta.schema import Scenario


def jobs(candidate=False):
    rng = np.random.default_rng(74311)
    base = Scenario.read("configs/experiments/vision.yaml")
    for i in range(12):
        task, init, seed = map(int, rng.integers([0, 0, 0], [3, 20, 2**31]))
        s = base.change(
            policy="smolvla_plus" if candidate else "smolvla_contiguous",
            task=task,
            initial_index=init,
            seed=seed,
        )
        for name, fs in [("clean", ()), ("full", s.factors), ("delay", s.factors[1:2])]:
            if not candidate or name == "clean":
                yield f"{i:02d}-{name}", s.change(factors=fs)


def run(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    for key, s in plan:
        log = out / (key + ".json")
        arrays = out / (key + ".npz")
        if log.exists():
            row = json.loads(log.read_text())
            if row["identity"] != s.identity or digest(arrays) != row["sha256"]:
                raise ValueError(key)
            continue
        ep = attempt(s)
        if not ep.arrays:
            dump(out / (key + ".error.json"), ep.summary())
            raise RuntimeError(ep.info)
        np.savez_compressed(arrays, **ep.arrays)
        row = dict(**ep.summary(), sha256=digest(arrays), commit=revision())
        tmp = log.with_suffix(".tmp")
        dump(tmp, row)
        tmp.replace(log)
        print(
            key,
            s.task,
            s.initial_index,
            ep.outcome,
            row["steps"],
            row.get("geometry_mismatches"),
            round(row["seconds"], 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--candidate", action="store_true")
    args = p.parse_args()
    from rollout_delta.robot import unload

    try:
        run(args.out, jobs(args.candidate))
    finally:
        unload()
