"""Capture at a nonempty queue, then reproduce from a fresh simulator and empty policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from blocks import jobs

from rollout_delta.bundle import dump
from rollout_delta.checkpoint import Checkpoint
from rollout_delta.replay import compare
from rollout_delta.robot import libero, unload

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--restore", action="store_true")
    args = p.parse_args()
    out = args.out
    s = dict(jobs())["00-full"]
    point = Checkpoint(out, s, 37, args.restore)
    try:
        episode = libero(s, checkpoint=point)
        key = "restored" if args.restore else "source"
        np.savez_compressed(out / (key + ".npz"), **episode.arrays)
        dump(out / (key + ".json"), episode.summary())
        if args.restore:
            from rollout_delta.engine import Episode

            r = json.loads((out / "source.json").read_text())
            with np.load(out / "source.npz", allow_pickle=False) as z:
                first = Episode(s, r["outcome"], r["category"], dict(z))
            result = compare(first, episode, "resume")
            print(result["status"], result["first_step"])
            dump(out / "comparison.json", result)
            if result["status"] != "exact":
                raise SystemExit(1)
    finally:
        unload()
