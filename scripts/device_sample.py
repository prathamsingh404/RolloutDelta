"""Measure the whole GPU while the studies overlap. Not attributable per job."""

import csv
import subprocess
import time
from pathlib import Path

import psutil

with Path("runs/device.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["elapsed_s", "power_W", "mem_MiB", "util_pct", "temp_C", "host_used_MiB"]
    )
    t = time.monotonic()
    for i in range(121):
        row = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        w.writerow(
            [
                round(time.monotonic() - t, 3),
                *map(float, row.split(",")),
                psutil.virtual_memory().used // 2**20,
            ]
        )
        f.flush()
        if i < 120:
            time.sleep(1)
