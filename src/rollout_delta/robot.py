"""Optional CUDA adapter for two pinned LIBERO checkpoints."""

import gc
import hashlib
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .disturb import control, delay, language, pixels
from .engine import Episode, PolicyError

PLUS_REV = "bb424c8a430f483a7e9aafb24a1a47f5c951eae5"
REV = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"


@lru_cache(maxsize=1)
def load(plus=False):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if not torch.cuda.is_available():
        raise PolicyError("CUDA required")
    root = Path(".weights")
    from .bundle import digest

    expected = {
        "config.json": "44ad85cc2dd848a2bfa57fbc827bf28947dd0b9fe77f2676ff69c688bc259084",
        "model.safetensors": "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8",
        "policy_postprocessor.json": "3b51f092c70c710ce0213ee1b63bf51b4878ec67828dd2d67daf9ef51081a41a",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors": "b0cdde6e8a6f49a8e19eefb376728e47c09d3b3cc20ce3a97c45619fe7a732d9",
        "policy_preprocessor.json": "7beef33479fc22c9a45670154b3c7b909fb6d51dac3cd6db6f23376638b4ac11",
        "policy_preprocessor_step_5_normalizer_processor.safetensors": "b0cdde6e8a6f49a8e19eefb376728e47c09d3b3cc20ce3a97c45619fe7a732d9",
    }
    if plus:
        root = Path(".plusweights")
        expected = {
            "config.json": "115fd566c7c30af3e0339b16d0ff39d4daca51a5ba28fec4d4fb874ac4d1b6d5",
            "policy_postprocessor.json": "3b51f092c70c710ce0213ee1b63bf51b4878ec67828dd2d67daf9ef51081a41a",
            "policy_preprocessor.json": "e8b34ecae72c87dc8c31961d70d95e59b3f4a6ff4e392a4e00dc87a75398d736",
            "policy_preprocessor_step_5_normalizer_processor.safetensors": "baff19e7eecb335520501039c8740b191c5f2aa84552df1a9c59ee4cbf29e63a",
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors": "baff19e7eecb335520501039c8740b191c5f2aa84552df1a9c59ee4cbf29e63a",
            "model.safetensors": "a67a056ab0761afa5f5efef8edd45065cef4494735231b7eeeb8328e71fcfb72",
        }
    digests = {k: digest(root / k) for k in expected}
    processor = {
        "added_tokens.json": "74135b8664b56088c0006f1c8e848d79a8eba003411f72ebf1dc2ee96227be3a",
        "chat_template.json": "9bc4f36b8d064f824368648472a4a09268c4bbf9bf930f04fae47f1f596dae92",
        "config.json": "ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17",
        "generation_config.json": "34835060c9f0f74d1acb456cc72ca32746d3843d9eb5f578f9cbffac1d2eb840",
        "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
        "preprocessor_config.json": "149e315d9410368e5491455bb06e0f763426e9e56cca731c13b24404a29b6374",
        "processor_config.json": "f3ad45028447b3562b4752be0d5916d6806c1ef589091a469608dcf0faa1737c",
        "special_tokens_map.json": "2dfea2a426162316ff1567c82bc6d36d9690cd9f90455f075c77daca78b45c60",
        "tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
        "tokenizer_config.json": "8b262ec2acb7773caac7b1e59edf921671cdb4c7c815a9c714242540d3fcb531",
        "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    }
    if any(digest(Path(".processor") / k) != val for k, val in processor.items()):
        raise PolicyError("tokenizer and processor files differ")
    if digests != expected:
        raise PolicyError("checkpoint or normalization mismatch")
    cfg = PreTrainedConfig.from_pretrained(root)
    if plus:
        assert cfg.n_action_steps == 50
        cfg.n_action_steps = 10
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


def prepare(raw, contiguous=False):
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
        if contiguous:
            obs["observation.images." + k] = obs["observation.images." + k].contiguous()
    return LiberoProcessorStep()._process_observation(obs)


def libero(s, actions=None, checkpoint=None, video=None):
    import torch
    from lerobot.envs.libero import (
        OffScreenRenderEnv,
        _get_suite,
        get_libero_dummy_action,
        get_libero_path,
    )

    plus = s.policy == "smolvla_plus"
    if actions is None:
        try:
            model, pre, post, digests = load(plus)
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
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    if s.variant:
        from .layouts import layout

        path, bddl = layout(s.variant)
    with torch.serialization.safe_globals(
        [
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            np.dtypes.Float64DType,
            np.dtypes.Float32DType,
        ]
    ):
        states_in = torch.load(path, weights_only=True)
        init = (
            np.asarray(states_in).reshape(-1)
            if s.variant
            else np.asarray(states_in[s.initial_index])
        )
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=256,
        camera_widths=256,
    )
    try:
        env.seed(s.seed)
        env.env.reset()
        if (
            init.shape != env.sim.get_state().flatten().shape
            or not np.isfinite(init).all()
        ):
            raise ValueError(
                f"initial shape {init.shape} vs {env.sim.get_state().flatten().shape}"
            )
        if s.value("light"):
            env.sim.model._model.light_diffuse[:] *= 1 + s.value("light")
        raw = env.set_init_state(init)
        for _ in range(10):
            raw, *_ = env.step(get_libero_dummy_action())
        if env.check_success():
            raise ValueError("goal true after settling")

        def state():
            return env.sim.get_state().flatten().copy()

        from .geometry import classify, score, spatial_frame

        frames = [spatial_frame(env)]
        mismatches = int(score(frames[0]))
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
            obs = prepare(delayed, plus or s.policy == "smolvla_contiguous")
            if plus:
                for src, dst in [("image", "front"), ("image2", "wrist")]:
                    obs["observation.images." + dst] = obs.pop(
                        "observation.images." + src
                    )
            if video is not None:
                video.append(
                    np.concatenate(
                        [
                            np.rint(obs[k][0].permute(1, 2, 0).numpy() * 255).astype(
                                np.uint8
                            )
                            for k in sorted(obs)
                            if "images" in k
                        ],
                        axis=1,
                    )
                )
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
            if checkpoint is not None and checkpoint.step == i:
                checkpoint.apply(env, model, commands, images, digests)
            if checkpoint is not None and checkpoint.restore and i < checkpoint.step:
                cmd = checkpoint.data["commands"][i]
            elif actions is None:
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
            frames.append(spatial_frame(env))
            mismatches += int(score(frames[-1]) != ok)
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
            geometry=np.array(frames[1:]),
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
                geometry_mismatches=mismatches,
                initial_geometry=frames[0].tolist(),
                diagnosis=classify(frames, ok),
                task_name=task.name,
                variant=s.variant,
                light_diffuse=env.sim.model._model.light_diffuse.tolist(),
                objects=list(env.env.obj_body_id),
                bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),
                init_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                instruction=task.language,
                initial_index=s.initial_index,
                steps=len(rows),
                control_hz=env.env.control_freq,
                physics_hz=1 / env.sim.model.opt.timestep,
                chunk=50,
                replan=10,
                action="relative OSC pose xyz and axis-angle plus gripper, normalized [-1,1]",
                precision="fp32",
                processor_revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
                checkpoint="lerobot/smolvla_libero_plus"
                if plus
                else "lerobot/smolvla_libero",
                native_replan=50 if plus else 10,
                revision=PLUS_REV if plus else REV,
                digests=digests,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                device=torch.cuda.get_device_name(),
            ),
        )
    finally:
        env.close()
