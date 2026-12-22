"""Paired 12-step probes for intervention effects and cost, excluded from success analysis."""

import argparse
import time
from pathlib import Path

import numpy as np

from rollout_delta.bundle import dump
from rollout_delta.disturb import language
from rollout_delta.robot import libero, load, unload
from rollout_delta.schema import FACTORS, Factor, Scenario

VALUES = dict(
    light=-0.8,
    paraphrase=1,
    noise=0.05,
    occlusion=0.35,
    brightness=-0.45,
    action_delay=3,
    observation_delay=8,
    action_jitter=4,
    gain=-0.25,
)


def experiment(out):
    load(False)
    rows = []
    for seed in [780, 781]:
        s = Scenario(
            env="libero_spatial", policy="smolvla_contiguous", seed=seed, horizon=12
        )
        names = ["clean", *VALUES, "restored"]
        if seed % 2:
            names[1:-1] = reversed(names[1:-1])
        first = None
        for k in names:
            f = (
                Factor(kind=k, unit=FACTORS[k][0], value=VALUES[k])
                if k in VALUES
                else None
            )
            case = s.change(factors=[f] if f else [])
            start = time.perf_counter()
            ep = libero(case)
            elapsed = time.perf_counter() - start
            arrays = ep.arrays
            if first is None:
                first = arrays
            diff = {
                field: int(np.any(first[field] != arrays[field], axis=1).sum())
                for field in ["obs", "image_hash", "command", "applied", "state"]
            }
            instruction = language(ep.info["instruction"], case, 0)
            rows.append(
                dict(
                    probe=k,
                    scenario=case.model_dump(mode="json"),
                    elapsed=elapsed,
                    light_diffuse=ep.info["light_diffuse"],
                    instruction=instruction,
                    different_steps=diff,
                    timings=arrays["timing"].tolist(),
                    same_initial=bool(
                        np.array_equal(arrays["state"][0], first["state"][0])
                    ),
                )
            )
            dump(out, rows)
            print(seed, k, diff, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    try:
        experiment(p.parse_args().out)
    finally:
        unload()
