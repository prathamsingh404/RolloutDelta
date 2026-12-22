"""Exploratory candidate comparison, additional to the preregistered clean arm."""

from pathlib import Path

from blocks import jobs, run

from rollout_delta.robot import unload


def paired_plan():
    for key, s in jobs():
        if key.endswith("-delay"):
            yield key, s.change(policy="smolvla_plus")


if __name__ == "__main__":
    try:
        run(Path("runs/stress_pair"), paired_plan())
    finally:
        unload()
