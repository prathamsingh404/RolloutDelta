"""Version 1 immutable directory bundles. Hashes detect damage, not forgery."""

import hashlib
import json
import subprocess
import uuid
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

from .engine import VALID, Episode
from .schema import Scenario

FILES = set(
    "manifest.json scenario.yaml policy.json environment.json perturbations.json seed_manifest.json actions.npz initial_state.npz trajectory.npz trajectory.parquet events.jsonl verdict.json reproduction.md environment.lock".split()
)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dump(p, obj):
    p.write_text(
        json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def write(ep: Episode, path, parent=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = Path(path)
    s = ep.scenario
    a = ep.arrays
    if ep.outcome not in VALID or not a:
        raise ValueError("physical episode required")
    p.mkdir(parents=True, exist_ok=False)
    n = len(a["applied"])
    now = datetime.now(timezone.utc).isoformat()
    dump(
        p / "manifest.json",
        dict(
            schema=1,
            experiment=s.identity,
            run=uuid.uuid4().hex,
            parent=parent,
            utc=now,
            commit=revision(),
            steps=n,
        ),
    )
    (p / "scenario.yaml").write_text(
        yaml.safe_dump(s.model_dump(mode="json")), encoding="utf8"
    )
    dump(
        p / "environment.json",
        dict(
            env=s.env, task=s.task, mujoco=metadata.version("mujoco"), metadata=ep.info
        ),
    )
    dump(
        p / "policy.json",
        dict(
            policy=s.policy,
            revision=ep.info.get("revision", "builtin-1"),
            action=ep.info["action"],
            reset="fresh episode",
            queue_snapshot=None,
        ),
    )
    dump(p / "perturbations.json", s.model_dump(mode="json")["factors"])
    dump(
        p / "seed_manifest.json",
        dict(seed=s.seed, initial_rng=ep.info.get("rng"), torch_cuda_state=None),
    )
    dump(p / "verdict.json", dict(outcome=ep.outcome, category=ep.category))
    np.savez_compressed(p / "initial_state.npz", state=a["state"][0])
    np.savez_compressed(p / "actions.npz", command=a["command"], applied=a["applied"])
    np.savez_compressed(
        p / "trajectory.npz",
        **{k: v for k, v in a.items() if k not in ("command", "applied")},
    )
    pq.write_table(
        pa.table(
            dict(
                step=range(n),
                position=a["q"][1:].tolist(),
                command=a["command"].tolist(),
                applied=a["applied"].tolist(),
                contacts=a["contacts"],
                policy_pipeline_s=a["timing"][:, 0],
                simulator_s=a["timing"][:, 1],
            )
        ),
        p / "trajectory.parquet",
    )
    with (p / "events.jsonl").open("w", encoding="utf8") as f:
        for i in range(n):
            row = dict(
                step=i,
                active={x.kind: x.at(i) for x in s.factors if x.at(i)},
                inference=i % ep.info.get("replan", 1) == 0,
                contacts=int(a["contacts"][i]),
                observation=a["obs"][i].tolist(),
                command=a["command"][i].tolist(),
                applied=a["applied"][i].tolist(),
                terminal=ep.outcome if i == n - 1 else None,
            )
            if s.env == "push":
                row["block_x"] = float(a["q"][i + 1, 1])
            f.write(json.dumps(row) + "\n")
    (p / "reproduction.md").write_text(
        "From the parent directory run rollout-delta artifact validate PATH then rollout-delta replay --artifact PATH --mode closed-loop. Replace PATH with this directory. LIBERO requires the pinned local assets and CUDA.\n"
    )
    (p / "environment.lock").write_text(
        "\n".join(sorted(f"{d.name}=={d.version}" for d in metadata.distributions()))
        + "\n"
    )
    (p / "checksums.sha256").write_text(
        "".join(f"{digest(p / k)}  {k}\n" for k in sorted(FILES))
    )
    return p


def read(path):
    p = Path(path)
    if {f.name for f in p.iterdir()} != FILES | {"checksums.sha256"}:
        raise ValueError("missing or unexpected file")
    if any(
        f.is_symlink() or not f.is_file() or f.stat().st_size > 128 * 1024**2
        for f in p.iterdir()
    ):
        raise ValueError("invalid bundle member")
    expected = "".join(f"{digest(p / k)}  {k}\n" for k in sorted(FILES))
    if (p / "checksums.sha256").read_text() != expected:
        raise ValueError("checksum mismatch")

    def get(k):
        return json.loads((p / (k + ".json")).read_text(encoding="utf8"))

    m = get("manifest")
    env = get("environment")
    policy = get("policy")
    v = get("verdict")
    s = Scenario.read(p / "scenario.yaml")
    if (
        m["schema"] != 1
        or not all(m.get(k) for k in ("commit", "utc", "run"))
        or s.identity != m["experiment"]
        or env["env"] != s.env
        or env["task"] != s.task
        or env["mujoco"] != metadata.version("mujoco")
    ):
        raise ValueError("incompatible manifest")
    if (
        s.env == "synthetic"
        or policy["policy"] != s.policy
        or not policy.get("reset")
        or policy["revision"] != env["metadata"].get("revision", "builtin-1")
        or s.seed != get("seed_manifest")["seed"]
        or get("perturbations") != s.model_dump(mode="json")["factors"]
    ):
        raise ValueError("incompatible configuration")
    if v["outcome"] not in VALID or not v["category"]:
        raise ValueError("invalid verdict")

    def arrays(k):
        file = p / (k + ".npz")
        with zipfile.ZipFile(file) as z:
            if sum(i.file_size for i in z.infolist()) > 128 * 1024**2:
                raise ValueError("oversized payload")
        with np.load(file, allow_pickle=False) as data:
            return dict(data)

    a = {**arrays("trajectory"), **arrays("actions")}
    n = m["steps"]
    dim = 1 if s.env == "push" else 7
    if not 0 < n <= s.horizon or not np.array_equal(
        arrays("initial_state")["state"], a["state"][0]
    ):
        raise ValueError("invalid state")
    if any(
        len(x) != (n + int(k in ("state", "q")))
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        for k, x in a.items()
    ):
        raise ValueError("invalid arrays")
    if (
        any(a[k].shape != (n, dim) for k in ("applied", "command"))
        or a["timing"].shape != (n, 2)
        or a["obs"].shape != (n, 1 if dim == 1 else 8)
        or a["contacts"].shape != (n,)
    ):
        raise ValueError("dimensions")
    if dim == 1 and (
        a["q"].shape != (n + 1, 8)
        or (a["q"][-1, 1] >= 0.22) != (v["outcome"] == "TASK_SUCCESS")
    ):
        raise ValueError("goal mismatch")
    if n != env["metadata"]["steps"] or (
        v["outcome"] == "TASK_TIMEOUT" and n != s.horizon
    ):
        raise ValueError("termination length")
    if (v["category"] == "success") != (v["outcome"] == "TASK_SUCCESS") or (
        v["category"] == "timeout"
    ) != (v["outcome"] == "TASK_TIMEOUT"):
        raise ValueError("category mismatch")
    if np.max(abs(a["applied"])) > (0.5 if dim == 1 else 1) or np.min(a["timing"]) < 0:
        raise ValueError("unsafe action or timing")
    if dim == 7 and (
        a["image_hash"].shape != (n, 32) or not env["metadata"].get("digests")
    ):
        raise ValueError("missing image or policy provenance")
    if dim == 7 and "geometry" in a:
        from .geometry import score

        geometry = a["geometry"]
        if (
            geometry.shape != (n, 9)
            or score(env["metadata"]["initial_geometry"])
            or any(map(score, geometry[:-1]))
            or score(geometry[-1]) != (v["outcome"] == "TASK_SUCCESS")
        ):
            raise ValueError("spatial transition mismatch")
    if dim == 1 and (a["q"][:-1, 1] >= 0.22).any():
        raise ValueError("goal already satisfied")
    events = [json.loads(x) for x in (p / "events.jsonl").read_text().splitlines()]
    if len(events) != n or any(
        row["step"] != i
        or row["terminal"] != (v["outcome"] if i == n - 1 else None)
        or row["applied"] != a["applied"][i].tolist()
        or row["command"] != a["command"][i].tolist()
        or row["observation"] != a["obs"][i].tolist()
        or row["contacts"] != int(a["contacts"][i])
        for i, row in enumerate(events)
    ):
        raise ValueError("event mismatch")
    return Episode(s, v["outcome"], v["category"], a, env["metadata"])
