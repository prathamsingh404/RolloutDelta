import numpy as np

from .bundle import read
from .engine import execute


def compare(a, b, mode, tol=1e-8):
    n = min(len(a.arrays["applied"]), len(b.arrays["applied"]))
    errors = {}
    curves = []
    for k in [
        "state",
        "q",
        "applied",
        "obs",
        "contacts",
        "geometry",
        "image_hash",
        "rgb",
        "command",
    ]:
        if k not in a.arrays or (mode == "open-loop" and k == "command"):
            continue
        x, y = a.arrays[k], b.arrays[k]
        d = np.abs(x[:n].astype(float) - y[:n]).reshape(n, -1).max(axis=1)
        if k in ("state", "q"):
            d = np.maximum(d, np.abs(x[1 : n + 1] - y[1 : n + 1]).max(axis=1))
        errors[k] = float(d.max())
        curves.append(d)
    curve = np.max(curves, axis=0)
    diff = np.where(curve > tol)[0]
    same = (a.category, a.outcome) == (b.category, b.outcome)
    equal = len(a.arrays["q"]) == len(b.arrays["q"])
    status = (
        "diverged"
        if not same
        else "outcome_reproduced"
        if not equal or len(diff)
        else "within_tolerance"
        if curve.max() > 0
        else "exact"
    )
    delta = a.arrays["q"][: n + 1] - b.arrays["q"][: n + 1]
    metrics = {
        "joint_rms": float(
            np.sqrt(np.mean(delta[:, : 1 if a.scenario.env == "push" else 7] ** 2))
        )
    }
    metrics.update(
        first_divergence_s=float(diff[0] / a.info["control_hz"])
        if len(diff) and "control_hz" in a.info
        else None,
        contact_count_disagreements=int(
            np.count_nonzero(a.arrays["contacts"][:n] != b.arrays["contacts"][:n])
        ),
    )
    if a.scenario.env == "libero_spatial":
        from scipy.spatial.transform import Rotation

        x, y = [ep.arrays["obs"][:n] for ep in (a, b)]
        metrics["observed_eef_position_m"] = float(
            np.linalg.norm(x[:, :3] - y[:, :3], axis=1).max()
        )
        metrics["observed_eef_rotation_rad"] = float(
            (Rotation.from_rotvec(x[:, 3:6]).inv() * Rotation.from_rotvec(y[:, 3:6]))
            .magnitude()
            .max()
        )
        if "geometry" in a.arrays and "geometry" in b.arrays:
            metrics["bowl_displacement_m"] = float(
                np.linalg.norm(
                    a.arrays["geometry"][:n, :3] - b.arrays["geometry"][:n, :3], axis=1
                ).max()
            )
    if a.scenario.env == "push":
        metrics["block_displacement_m"] = float(
            np.linalg.norm(delta[:, 1:4], axis=1).max()
        )
        u, v = [ep.arrays["q"][: n + 1, 4:8] for ep in (a, b)]
        metrics["block_rotation_rad"] = float(
            (
                2
                * np.arccos(
                    np.clip(
                        abs(
                            (u * v).sum(1)
                            / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
                        ),
                        0,
                        1,
                    )
                )
            ).max()
        )
    return dict(
        status=status,
        mode=mode,
        outcome=b.outcome,
        steps=len(b.arrays["applied"]),
        same_outcome=same,
        same_length=equal,
        max_absolute=errors,
        first_step=int(diff[0]) if len(diff) else n if not equal else None,
        curve=curve.tolist(),
        **metrics,
    )


def replay(path, mode="closed-loop", remove=None):
    a = read(path)
    s = a.scenario
    if mode not in ("closed-loop", "open-loop", "counterfactual"):
        raise ValueError("unknown mode")
    if mode == "counterfactual":
        if remove not in [f.kind for f in s.factors]:
            raise ValueError("missing factor")
        s = s.change(factors=[f for f in s.factors if f.kind != remove])
    if s.env == "libero_spatial":
        from .robot import PLUS_REV, REV

        if a.info["revision"] != (
            PLUS_REV if a.scenario.policy == "smolvla_plus" else REV
        ):
            return dict(status="unsupported")
    b = execute(
        s,
        actions=a.arrays["applied"] if mode == "open-loop" else None,
        initial=a.arrays["state"][0]
        if mode != "counterfactual" and s.env == "push"
        else None,
        render="rgb" in a.arrays,
    )
    if (
        s.env == "libero_spatial"
        and mode != "open-loop"
        and a.info["digests"] != b.info["digests"]
    ):
        return dict(status="unsupported", reason="model files differ")
    return compare(a, b, mode)
