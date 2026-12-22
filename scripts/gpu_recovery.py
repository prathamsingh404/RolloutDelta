"""Controlled fault inside the first policy call of a child process we own."""

import argparse
import json
import os
import sqlite3
from functools import partial
from pathlib import Path

from rollout_delta.bundle import dump
from rollout_delta.scheduler import plan, resume, verify
from rollout_delta.schema import Scenario


def worker(s, root):
    from rollout_delta.engine import attempt
    from rollout_delta.robot import load, unload

    marker = root / "denoise.json"
    if not marker.exists():
        import torch

        policy, *_ = load(False)
        original = policy.model.denoise_step

        def stop(*args, **kwargs):
            result = original(*args, **kwargs)
            dump(
                marker,
                dict(
                    location="after first denoiser computation within sample_actions",
                    cuda_bytes=torch.cuda.memory_allocated(),
                    exit=47,
                ),
            )
            os._exit(47)
            return result

        policy.model.denoise_step = stop
    try:
        return attempt(s)
    finally:
        unload()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    s = Scenario(
        env="libero_spatial", policy="smolvla_contiguous", task=0, seed=4, horizon=220
    )
    plan(root, [s], limit=2, seconds=1200)
    result = resume(root, partial(worker, root=root), timeout=500, retries=1)
    print(result)
    with sqlite3.connect(root / "jobs.sqlite") as db:
        rows = [
            dict(attempt=i, status=k, record=json.loads(r), elapsed=t)
            for i, k, r, t in db.execute(
                "SELECT attempt,status,result,elapsed FROM history ORDER BY attempt"
            )
        ]
        starts = db.execute("SELECT starts FROM budget").fetchone()[0]
    dump(root / "history.json", dict(attempts=rows, remaining=starts))
    if (
        len(rows) != 2
        or rows[0]["record"].get("exitcode") != 47
        or starts
        or verify(root)[0]["outcome"] != "TASK_SUCCESS"
    ):
        raise ValueError("expected crash and successful retry")
