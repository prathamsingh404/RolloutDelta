"""Paired end-to-end cost. Includes model construction and optional GL context."""

import json
import sys
from pathlib import Path

import numpy as np

from rollout_delta.engine import execute
from rollout_delta.schema import FACTORS, Factor, Scenario


def profile():
    records = []
    for k, v in dict(
        camera=10,
        light=-0.8,
        action_jitter=5,
        brightness=-0.3,
        occlusion=0.3,
        noise=0.05,
        position=0.02,
        friction=0.2,
        mass=0.2,
        observation_delay=3,
        action_delay=3,
        gain=-0.25,
    ).items():
        render = FACTORS[k][3] == "visual"
        for i in range(4):
            s = Scenario(seed=i, horizon=10)
            f = Factor(kind=k, value=v, unit=FACTORS[k][0])
            for enabled in [False, True] if i % 2 else [True, False]:
                ep = execute(s.change(factors=(f,) if enabled else ()), render=render)
                records.append(
                    dict(
                        kind=k,
                        value=v,
                        enabled=enabled,
                        seed=i,
                        render=render,
                        seconds=ep.info["seconds"],
                        outcome=ep.outcome,
                    )
                )
    return records


if __name__ == "__main__":
    rows = profile()
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2))
    for k in sorted({r["kind"] for r in rows}):
        print(
            k,
            [
                round(
                    np.median(
                        [
                            r["seconds"]
                            for r in rows
                            if r["kind"] == k and r["enabled"] == b
                        ]
                    )
                    * 1000,
                    3,
                )
                for b in (False, True)
            ],
        )
