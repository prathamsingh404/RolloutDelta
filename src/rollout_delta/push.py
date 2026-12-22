"""Slider pushing a free block along world X. SI units."""

import time

import mujoco as mj
import numpy as np

from .disturb import control, delay, pixels
from .engine import Episode

STATE = mj.mjtState.mjSTATE_INTEGRATION


def xml(s):
    return f"""<mujoco><option timestep="0.002" integrator="implicitfast"/>
 <worldbody>
 <light pos="0 0 1"/>
 <camera euler="0 0 {s.value("camera")}" name="top"  pos="0.1 0 0.7"/>
 <geom type="plane" size="1 1 .1" friction=".1 .005 .0001"/>
 <body name="finger" pos="-.07 0 .03"><joint type="slide" axis="1 0 0"/>
 <geom type="box" size=".015 .06 .025" mass=".5" rgba=".2 .4 .9 1"/></body>
 <body name="block" pos="0 0 .03"><freejoint/>
 <geom type="box" size=".03 .03 .03" mass="{0.15 * (1 + s.value("mass"))}"
 friction="{0.5 * (1 + s.value("friction"))} .005 .0001" rgba=".9 .4 .2 1"/></body>
 </worldbody>
 <actuator><velocity joint="pusher" kv="80" ctrlrange="-.5 .5"/></actuator>
 </mujoco>""".replace('<joint type="slide"', '<joint name="pusher" type="slide"')


def snapshot(m, d):
    a = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, a, STATE)
    return a


def push(s, render=False, actions=None, initial=None):
    model = xml(s)
    m = mj.MjModel.from_xml_string(model)
    m.light_diffuse[:] *= 1 + s.value("light")
    d = mj.MjData(m)
    rng = np.random.default_rng(s.seed)
    d.qpos[1] = rng.uniform(-0.008, 0.008) + s.value("position")
    if initial is not None:
        mj.mj_setState(m, d, initial, STATE)
    mj.mj_forward(m, d)
    states = [snapshot(m, d)]
    q = [d.qpos.copy()]
    if d.qpos[1] >= 0.22:
        raise ValueError("pre-satisfied goal")
    render = render or any(
        f.kind in ("brightness", "light", "camera", "noise", "occlusion")
        for f in s.factors
    )
    commands = []
    observations = []
    renderer = mj.Renderer(m, height=96, width=128) if render else None
    rows = []
    frames = []
    try:
        for i in range(s.horizon):
            if renderer:
                renderer.update_scene(d, camera="top")
                frames.append(pixels(renderer.render(), s, i))
            t = time.perf_counter()
            observations.append(float(d.qpos[1]))
            obs = delay(observations, s, i, "observation")
            cmd = min(0.32 if s.policy == "servo" else 0.19, max(0, 4 * (0.28 - obs)))
            commands.append(np.array([cmd]))
            u = (
                float(control(commands, s, i, 0.5)[0])
                if actions is None
                else float(actions[i, 0])
            )
            if not -0.5 <= u <= 0.5:
                raise ValueError("invalid control")
            d.ctrl[0] = u
            ts = time.perf_counter()
            mj.mj_step(m, d, nstep=10)
            if d.time < 0.019 * (i + 1) or any(w.number for w in d.warning):
                raise RuntimeError("unstable integration")
            states.append(snapshot(m, d))
            q.append(d.qpos.copy())
            rows.append([cmd, u, obs, d.ncon, ts - t, time.perf_counter() - ts])
            if d.qpos[1] >= 0.22:
                break
    finally:
        if renderer:
            renderer.close()
    a = np.array(rows)
    data = dict(
        state=np.array(states),
        q=np.array(q),
        command=a[:, 0:1],
        applied=a[:, 1:2],
        obs=a[:, 2:3],
        contacts=a[:, 3],
        timing=a[:, 4:],
    )
    if frames:
        data.update(rgb=np.array(frames))
    ok = d.qpos[1] >= 0.22
    return Episode(
        s,
        "TASK_SUCCESS" if ok else "TASK_TIMEOUT",
        "success" if ok else "timeout",
        data,
        dict(
            xml=model,
            light_diffuse=m.light_diffuse.tolist(),
            control_hz=50,
            physics_hz=500,
            steps=len(rows),
            target=0.22,
            action="world x m/s clipped [-0.5,0.5]",
            rng=rng.bit_generator.state,
        ),
    )
