from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import psutil

from .schema import Scenario

OUTCOMES = (
    "TASK_SUCCESS",
    "TASK_FAILURE",
    "TASK_TIMEOUT",
    "INVALID_SCENARIO",
    "SIMULATOR_ERROR",
    "POLICY_ERROR",
    "INFRASTRUCTURE_ERROR",
    "CANCELLED",
    "NOT_EXECUTED",
)
VALID = OUTCOMES[:3]


@dataclass
class Budget:
    limit: int
    seconds: float = 7200
    used: int = 0
    start: float = field(default_factory=time.monotonic)

    def charge(self):
        if self.used >= self.limit:
            raise StopIteration("rollout_budget")
        if time.monotonic() - self.start >= self.seconds:
            raise StopIteration("wall_budget")
        self.used += 1


@dataclass
class Episode:
    scenario: Scenario
    outcome: str
    category: str
    arrays: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def summary(self):
        return dict(
            scenario=self.scenario.model_dump(mode="json"),
            identity=self.scenario.identity,
            outcome=self.outcome,
            category=self.category,
            **self.info,
        )


class Executor(Protocol):
    def __call__(self, s: Scenario) -> Episode: ...


class PolicyError(RuntimeError):
    pass


def synthetic(s):
    active = {f.kind for f in s.factors if f.value}
    pair = {"mass", "gain"} <= active
    fail = {
        "and": pair,
        "nonmonotone": pair and "position" not in active,
        "single": "mass" in active,
        "flaky": np.random.default_rng(s.seed).random() < (0.85 if pair else 0.1),
    }[s.policy]
    return Episode(
        s,
        "TASK_FAILURE" if fail else "TASK_SUCCESS",
        "synthetic" if fail else "success",
    )


def execute(s: Scenario, *, render=False, actions=None, initial=None) -> Episode:
    t = time.perf_counter()
    if s.env == "synthetic":
        ep = synthetic(s)
    elif s.env == "push":
        from .push import push

        ep = push(s, render, actions, initial)
    else:
        from .robot import libero

        try:
            ep = libero(s, actions)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                from .robot import unload

                unload()
            raise
    if ep.outcome not in VALID or any(
        not np.isfinite(x).all() for x in ep.arrays.values()
    ):
        raise ValueError("invalid trajectory")
    ep.info.update(
        seconds=time.perf_counter() - t, rss=psutil.Process().memory_info().rss
    )
    return ep


def attempt(s: Scenario, **kwargs) -> Episode:
    try:
        return execute(s, **kwargs)
    except Exception as e:
        status = (
            "POLICY_ERROR"
            if isinstance(e, PolicyError)
            else "SIMULATOR_ERROR"
            if type(e).__module__.startswith("mujoco")
            else "INFRASTRUCTURE_ERROR"
        )
        return Episode(
            s, status, "unknown", info=dict(error=f"{type(e).__name__}: {e}")
        )
