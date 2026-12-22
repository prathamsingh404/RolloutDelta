"""Run matched native object scenes or check the renderer without loading a policy."""

import argparse
from pathlib import Path

import numpy as np
from blocks import run

from rollout_delta.robot import libero, unload
from rollout_delta.schema import Scenario


def plan():
    for policy in ["smolvla_contiguous", "smolvla_plus"]:
        for v in (1726, 1727, 1728):
            yield (
                f"{policy}-{v}",
                Scenario(
                    env="libero_spatial",
                    variant=v,
                    policy=policy,
                    seed=74311,
                    horizon=220,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/layouts"))
    args = p.parse_args()
    if args.check:
        for key, s in list(plan())[:3]:
            ep = libero(s.change(horizon=2), actions=np.zeros((2, 7)))
            print(
                key,
                ep.info["objects"],
                ep.info["geometry_mismatches"],
                ep.arrays["q"].shape,
            )
    else:
        try:
            run(args.out, plan())
        finally:
            unload()
