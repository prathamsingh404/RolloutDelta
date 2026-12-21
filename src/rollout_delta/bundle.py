"""Version 1 immutable directory bundles. Hashes detect damage, not forgery."""

from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, subprocess, uuid, zipfile
from importlib import metadata
import numpy as np
import yaml
from .schema import Scenario
from .engine import Episode, VALID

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
