"""Independent spatial goal reconstruction from MuJoCo body and contact data."""

import numpy as np


def spatial_frame(env):
    sim = env.sim
    ids = env.env.obj_body_id
    bowl = ids["akita_black_bowl_1"]
    plate = ids["plate_1"]
    model = sim.model._model
    data = sim.data._data
    a, b = data.xpos[bowl], data.xpos[plate]
    contact = False
    touched = set()
    for c in data.contact:
        i, j = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        if {i, j} == {plate, bowl}:
            contact = True
        for source, other in ((i, j), (j, i)):
            if "finger" in (model.body(source).name or ""):
                touched.add(other)
    hit = any(
        k.startswith("akita_black_bowl_") and v != bowl and v in touched
        for k, v in ids.items()
    )
    return np.array([*a, *b, contact, bowl in touched, hit], dtype=float)


def score(row):
    row = np.asarray(row)
    return bool(
        row[6] and row[2] >= row[5] and np.linalg.norm(row[:2] - row[3:5]) < 0.03
    )


def classify(frames, ok):
    if ok:
        return "success"
    x = np.asarray(frames)
    if np.any(x[:, 2] > x[0, 2] + 0.04):
        return (
            "lift_then_lower" if x[-1, 2] < x[0, 2] + 0.02 else "lift_without_placement"
        )
    if x[:, 8].any() and not x[:, 7].any():
        return "other_bowl_contact_only"
    return "contact_without_lift" if x[:, 7].any() else "no_target_finger_contact"
