"""Optional CUDA adapter for one pinned LIBERO policy."""

import gc
import hashlib
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .engine import Episode, PolicyError
from .disturb import control, delay, pixels, language

REV = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"


@lru_cache(maxsize=1)
def load():
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if not torch.cuda.is_available():
        raise PolicyError("CUDA required")
    root = Path(".weights")
    digests = {
        p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
        for p in root.iterdir()
        if p.is_file()
    }
    if (
        digests["model.safetensors"]
        != "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"
    ):
        raise PolicyError("checkpoint mismatch")
    cfg = PreTrainedConfig.from_pretrained(root)
    cfg.vlm_model_name = str(Path(".processor").resolve())
    cfg.load_vlm_weights = False
    model = SmolVLAPolicy.from_pretrained(root, config=cfg, strict=True).eval()
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=str(root),
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": cfg.vlm_model_name}
        },
    )
    return model, pre, post, digests


def unload():
    import torch

    load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


def prepare(raw):
    import torch
    from lerobot.processor.env_processor import LiberoProcessorStep

    def batch(x):
        return torch.as_tensor(np.array(x), dtype=torch.float32).unsqueeze(0)

    obs = {
        "observation.robot_state": {
            "eef": {
                "pos": batch(raw["robot0_eef_pos"]),
                "quat": batch(raw["robot0_eef_quat"]),
            },
            "gripper": {"qpos": batch(raw["robot0_gripper_qpos"])},
        }
    }
    for k, c in zip(
        ("image", "image2"), ("agentview_image", "robot0_eye_in_hand_image")
    ):
        obs["observation.images." + k] = batch(raw[c]).permute(0, 3, 1, 2) / 255
    return LiberoProcessorStep()._process_observation(obs)


def libero(s, actions=None):
    import torch
    from lerobot.envs.libero import (
        OffScreenRenderEnv,
        _get_suite,
        get_libero_dummy_action,
        get_libero_path,
    )

    if actions is None:
        try:
            model, pre, post, digests = load()
            model.reset()
            if any(len(q) for q in model._queues.values()):
                raise PolicyError("stale policy queue")
        except Exception as e:
            raise PolicyError(str(e)) from e
    else:
        digests = {}
    random.seed(s.seed)
    np.random.seed(s.seed)
    torch.manual_seed(s.seed)
    torch.cuda.reset_peak_memory_stats()
    suite = _get_suite(s.env)
    task = suite.tasks[s.task]
    path = (
        Path(get_libero_path("init_states"))
        / task.problem_folder
        / task.init_states_file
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
        init = np.asarray(torch.load(path, weights_only=True)[0])
    env = OffScreenRenderEnv(
        bddl_file_name=str(
            Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        ),
        camera_heights=256,
        camera_widths=256,
    )
    try:
        env.seed(s.seed)
        env.env.reset()
        raw = env.set_init_state(init)
        for _ in range(10):
            raw, *_ = env.step(get_libero_dummy_action())
        if env.check_success():
            raise ValueError("goal true after settling")

        def state():
            return env.sim.get_state().flatten().copy()

        states = [state()]
        q = [env.sim.data.qpos.copy()]
        rows = []
        images = []
        observations = []
        commands = []
        for i in range(s.horizon):
            t = time.perf_counter()
            observations.append(raw)
            delayed = delay(observations, s, i, "observation").copy()
            for j, k in enumerate(("agentview_image", "robot0_eye_in_hand_image")):
                delayed[k] = pixels(delayed[k], s, i, j)
            obs = prepare(delayed)
            images.append(
                list(
                    hashlib.sha256(
                        b"".join(
                            obs[k].numpy().tobytes()
                            for k in sorted(obs)
                            if "images" in k
                        )
                    ).digest()
                )
            )
            x = obs["observation.state"].numpy()[0]
            if x.shape != (8,):
                raise ValueError("state dimensions")
            obs["task"] = [language(task.language, s, i)]
            if actions is None:
                try:
                    with torch.inference_mode():
                        cmd = (
                            post(model.select_action(pre(obs)))
                            .cpu()
                            .numpy()
                            .reshape(-1)
                        )
                except Exception as e:
                    raise PolicyError(str(e)) from e
            else:
                cmd = actions[i]
            if cmd.shape != (7,) or not np.isfinite(cmd).all():
                raise PolicyError("invalid action")
            commands.append(cmd)
            applied = control(commands, s, i, 1) if actions is None else cmd
            ts = time.perf_counter()
            raw, reward, done, _ = env.step(applied)
            ok = bool(env.check_success())
            states.append(state())
            q.append(env.sim.data.qpos.copy())
            rows.append(
                (cmd, applied, x, env.sim.data.ncon, (ts - t, time.perf_counter() - ts))
            )
            if ok or done:
                break
        data = {
            k: np.asarray(v)
            for k, v in zip(
                ("command", "applied", "obs", "contacts", "timing"), zip(*rows)
            )
        }
        data.update(
            q=np.array(q),
            state=np.array(states),
            image_hash=np.array(images, dtype=np.uint8),
        )
        return Episode(
            s,
            "TASK_SUCCESS" if ok else "TASK_FAILURE" if done else "TASK_TIMEOUT",
            "success" if ok else "unknown" if done else "timeout",
            data,
            dict(
                task_name=task.name,
                instruction=task.language,
                initial_index=0,
                steps=len(rows),
                control_hz=env.env.control_freq,
                physics_hz=1 / env.sim.model.opt.timestep,
                chunk=50,
                replan=10,
                action="relative OSC pose xyz and axis-angle plus gripper, normalized [-1,1]",
                precision="fp32",
                checkpoint="lerobot/smolvla_libero",
                revision=REV,
                digests=digests,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                device=torch.cuda.get_device_name(),
            ),
        )
    finally:
        env.close()
