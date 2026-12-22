"""Run three replay modes against the first materialized trial."""

import argparse
from pathlib import Path

from rollout_delta.bundle import dump
from rollout_delta.regression import entries
from rollout_delta.replay import replay
from rollout_delta.robot import unload

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    source = entries(a.corpus, "00-delay")[0]["id"]
    results = {}
    try:
        for mode in ("open-loop", "closed-loop", "counterfactual"):
            row = replay(a.corpus / source / "bundle", mode, "observation_delay")
            results[mode] = row
            dump(a.out, results)
            print(mode, row["status"], row["outcome"], row["first_step"])
    finally:
        unload()
