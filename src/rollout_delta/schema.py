"""Closed set of unit-checked interventions and compatible controllers."""

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# unit, lower and upper additive change, family
FACTORS = {
    "light": ("fraction", -1, 1, "visual"),
    "action_jitter": ("steps", 0, 20, "temporal"),
    "camera": ("deg", -30, 30, "visual"),
    "brightness": ("fraction", -1, 1, "visual"),
    "occlusion": ("fraction", 0, 1, "visual"),
    "noise": ("fraction", 0, 1, "visual"),
    "position": ("m", -0.03, 0.06, "physical"),
    "friction": ("fraction", -0.9, 4, "physical"),
    "mass": ("fraction", -0.9, 4, "physical"),
    "observation_delay": ("steps", 0, 50, "temporal"),
    "action_delay": ("steps", 0, 50, "temporal"),
    "paraphrase": ("variant", 0, 1, "language"),
    "gain": ("fraction", -1, 0.5, "control"),
}
CAPS = {
    "push": dict(
        families=["physical", "visual", "temporal", "control"],
        state_capture=True,
        state_restore=True,
        object_tracking=True,
        contact_tracking=True,
        deterministic_reset=True,
        policy_state_serialization=False,
    ),
    "libero_spatial": dict(
        families=["visual", "temporal", "language", "control"],
        state_capture=True,
        state_restore=False,
        prefix_restore=True,
        object_tracking=True,
        contact_tracking=True,
        deterministic_reset=False,
        policy_state_serialization=True,
    ),
    "synthetic": dict(
        families=sorted({v[3] for v in FACTORS.values()}),
        state_capture=False,
        state_restore=False,
        object_tracking=False,
        contact_tracking=False,
        deterministic_reset=True,
        policy_state_serialization=False,
    ),
}
POLICIES = {
    "push": ["servo", "slow"],
    "libero_spatial": ["smolvla", "smolvla_contiguous", "smolvla_plus"],
    "synthetic": ["and", "nonmonotone", "flaky", "single"],
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Factor(Strict):
    kind: str
    value: float
    unit: str
    start: int = Field(default=0, ge=0)
    duration: int | None = Field(default=None, gt=0)
    requires: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check(self):
        if self.kind not in FACTORS:
            raise ValueError("unknown intervention")
        u, lower, h, g = FACTORS[self.kind]
        if (
            self.unit != u
            or not lower <= self.value <= h
            or (u in ("steps", "variant") and not self.value.is_integer())
        ):
            raise ValueError("wrong units or magnitude")
        if (g == "physical" or self.kind in ("light", "camera")) and (
            self.start or self.duration
        ):
            raise ValueError("reset only")
        return self

    def at(self, i):
        return (
            self.value
            if i >= self.start
            and (self.duration is None or i < self.start + self.duration)
            else 0.0
        )


class Scenario(Strict):
    env: Literal["push", "synthetic", "libero_spatial"] = "push"
    variant: Literal[0, 1726, 1727, 1728] = 0
    initial_index: int = Field(default=0, ge=0, le=49)
    task: int = Field(default=0, ge=0, le=9)
    policy: str = "servo"
    horizon: int = Field(default=60, ge=1, le=500)
    seed: int = Field(default=0, ge=0, lt=2**32)
    factors: tuple[Factor, ...] = ()

    @model_validator(mode="after")
    def validate_contract(self):
        if self.policy not in POLICIES[self.env] or (
            self.env != "libero_spatial" and (self.task or self.initial_index)
        ):
            raise ValueError("unsupported policy or task")
        if self.variant and (
            self.task or self.initial_index or self.env != "libero_spatial"
        ):
            raise ValueError("layout fixes task and initialization")
        seen = set()
        for f in self.factors:
            if (
                f.start >= self.horizon
                or f.kind in seen
                or not seen.issuperset(f.requires)
            ):
                raise ValueError("invalid order, timing or dependencies")
            if FACTORS[f.kind][3] not in CAPS[self.env]["families"] or (
                self.env == "libero_spatial" and f.kind == "camera"
            ):
                raise ValueError("unsupported perturbation")
            seen.add(f.kind)
        return self

    def change(self, **kw):
        return Scenario.model_validate({**self.model_dump(), **kw})

    def value(self, kind, i=0):
        return next((f.at(i) for f in self.factors if f.kind == kind), 0.0)

    @property
    def identity(self):
        return hashlib.sha256(
            json.dumps(
                self.model_dump(
                    exclude={
                        k for k in ("variant", "initial_index") if not getattr(self, k)
                    }
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()

    @classmethod
    def read(cls, path):
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf8")))
