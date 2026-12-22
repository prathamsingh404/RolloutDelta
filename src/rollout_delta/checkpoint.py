"""Trusted local continuation using numeric state, prefix reconstruction and a policy FIFO."""

import hashlib
import json
import random
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .bundle import digest, dump
from .push import STATE, snapshot


def scene(env):
    root = ET.fromstring(env.env.model.get_xml())
    files = {}
    for e in root.iter():
        path = e.get("file")
        if path:
            p = Path(path)
            token = digest(p)
            files[token] = p.name
            e.set("file", token)
    return {"scene": hashlib.sha256(ET.tostring(root)).hexdigest(), "files": files}


class Checkpoint:
    def __init__(self, path, s, step, restore=False):
        self.path = Path(path)
        self.s = s
        self.step = step
        self.restore = restore
        if not 0 < step < s.horizon:
            raise ValueError("checkpoint outside trajectory")
        if restore:
            self.meta = json.loads((self.path / "record.json").read_text())
            m = self.meta
            if (
                m["scenario"] != s.identity
                or step != m["step"]
                or digest(self.path / "state.npz") != m["sha256"]
            ):
                raise ValueError("checkpoint mismatch")
            with np.load(self.path / "state.npz", allow_pickle=False) as data:
                self.data = dict(data)

    def apply(self, env, model, commands, images, digests):
        import mujoco as mj
        import torch

        m, d = env.sim.model._model, env.sim.data._data
        state = snapshot(m, d)
        if set(model._queues) != {"action"}:
            raise ValueError("unexpected policy cache")
        q = model._queues["action"]
        if not self.restore:
            self.path.mkdir(parents=True, exist_ok=False)
            py = random.getstate()
            ns = np.random.get_state()
            queue = torch.stack(list(q)).cpu().numpy() if q else np.empty((0,))
            np.savez_compressed(
                self.path / "state.npz",
                integration=state,
                commands=np.array(commands),
                images=np.array(images, dtype=np.uint8),
                np_rng=ns[1],
                cpu=torch.get_rng_state().numpy(),
                cuda=torch.cuda.get_rng_state().numpy(),
                queue=queue,
            )
            dump(
                self.path / "record.json",
                dict(
                    scenario=self.s.identity,
                    step=self.step,
                    python=py,
                    numpy=[ns[0], *ns[2:]],
                    queue_length=len(q),
                    sha256=digest(self.path / "state.npz"),
                    assets=scene(env),
                    weights=digests,
                    torch=torch.__version__,
                    mujoco=mj.__version__,
                ),
            )
            return
        info = self.meta
        a = self.data
        if (
            info["weights"] != digests
            or info["assets"] != scene(env)
            or info["torch"] != torch.__version__
            or info["mujoco"] != mj.__version__
        ):
            raise ValueError("runtime changed")
        if not np.array_equal(a["images"], images) or not np.array_equal(
            state, a["integration"]
        ):
            raise ValueError("prefix diverged")
        mj.mj_setState(m, d, a["integration"], STATE)
        py = info["python"]
        random.setstate((py[0], tuple(py[1]), py[2]))
        ns = info["numpy"]
        np.random.set_state((ns[0], a["np_rng"], *ns[1:]))
        torch.set_rng_state(torch.from_numpy(a["cpu"]))
        torch.cuda.set_rng_state(torch.from_numpy(a["cuda"]))
        q.clear()
        q.extend(torch.from_numpy(a["queue"]).to(next(model.parameters()).device))
        if len(q) != info["queue_length"]:
            raise ValueError("queue overflow")
