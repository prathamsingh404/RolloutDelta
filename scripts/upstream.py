"""One matched comparison with LeRobot's LiberoEnv and observation utility."""

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.envs.libero import LiberoEnv, _get_suite, get_libero_path
from lerobot.envs.utils import preprocess_observation
from lerobot.processor.env_processor import LiberoProcessorStep

from rollout_delta.bundle import dump
from rollout_delta.robot import load, unload

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
model, pre, post, digests = load()
suite = _get_suite("libero_spatial")
task = suite.tasks[0]
path = (
    Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
)
with torch.serialization.safe_globals(
    [
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
    ]
):
    starts = torch.load(path, weights_only=True)
env = LiberoEnv(
    suite, 0, "libero_spatial", init_states=False, obs_type="pixels_agent_pos"
)
env.init_states = True
env._init_states = starts


def batch(d):
    return {
        k: batch(v) if isinstance(v, dict) else np.asarray(v)[None]
        for k, v in d.items()
    }


try:
    model.reset()
    random.seed(4)
    np.random.seed(4)
    torch.manual_seed(4)
    obs, _ = env.reset(seed=4)
    assert not env._env.check_success()
    commands = []
    applied = []
    timing = []
    states = []
    for i in range(220):
        start = time.perf_counter()
        x = LiberoProcessorStep()._process_observation(
            preprocess_observation(batch(obs))
        )
        x["task"] = [task.language]
        states.append(x["observation.state"].numpy().copy()[0])
        with torch.inference_mode():
            u = post(model.select_action(pre(x))).cpu().numpy().reshape(7)
        commands.append(u)
        applied.append(np.clip(u, -1, 1))
        t = time.perf_counter()
        obs, _, term, trunc, info = env.step(applied[-1])
        timing.append([t - start, time.perf_counter() - t])
        if term or trunc:
            break
    arrays = dict(
        command=np.array(commands),
        applied=np.array(applied),
        timing=np.array(timing),
        obs=np.array(states),
    )
    np.savez_compressed(out / "upstream.npz", **arrays)
    with np.load("evidence/vla/0.npz", allow_pickle=False) as ref:
        n = min(len(commands), len(ref["command"]))
        result = dict(
            steps=len(commands),
            success=bool(info["is_success"]),
            seed=4,
            task=task.name,
            digests=digests,
            common_steps=n,
            reference_steps=len(ref["command"]),
            max_difference={
                k: float(abs(arrays[k][:n] - ref[k][:n]).max())
                for k in ["obs", "command", "applied"]
            },
            median_step=np.median(timing, axis=0).tolist(),
            reference_median_step=np.median(ref["timing"], axis=0).tolist(),
        )
        dump(out / "summary.json", result)
        print(result)
finally:
    env.close()
    unload()
