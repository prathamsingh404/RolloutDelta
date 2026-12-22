"""Command line entry point. Output folders are never overwritten."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from .schema import CAPS, FACTORS, POLICIES, Scenario


def parser():
    p = argparse.ArgumentParser(prog="rollout-delta")
    commands = p.add_subparsers(dest="cmd", required=True)

    def cmd(name, help):
        return commands.add_parser(name, help=help, description=help)

    cmd("doctor", "Probe installed versions, RAM, disk, graphics and optional CUDA")
    for name in ("env", "policy", "perturbation"):
        cmd(name, "List supported " + name + " contracts").add_argument(
            "op", choices=["list"]
        )
    for name, choices in [
        ("scenario", ["validate"]),
        ("artifact", ["validate", "inspect", "timeline"]),
        ("experiment", ["resume", "verify"]),
        ("corpus", ["list", "add", "validate"]),
        ("report", ["generate"]),
        ("regression", ["run", "report"]),
    ]:
        a = cmd(name, f"Manage {name} data")
        a.add_argument("op", choices=choices)
        if name == "experiment":
            a.add_argument(
                "--id", dest="path", required=True, help="experiment directory"
            )
        elif name == "report":
            a.add_argument("--experiment", dest="path", required=True)
        elif name in ("corpus", "regression"):
            a.add_argument("path", nargs="?")
            a.add_argument("--corpus", default="runs/corpus")
            if name == "corpus":
                a.add_argument("--query", default="")
            else:
                for key in ["reference", "candidate", "output", "gates"]:
                    a.add_argument("--" + key)
        else:
            a.add_argument("path")
    for name in ("run", "stress", "discover", "diagnose", "benchmark"):
        a = cmd(name, "Execute " + name + " from a validated scenario")
        a.add_argument("--config", required=True)
        a.add_argument("--output", default="runs/" + name)
        if name in ("run", "stress", "discover"):
            a.add_argument(
                "--profile", choices=["smoke", "laptop", "research"], default="laptop"
            )
            a.add_argument(
                "--max-rollouts", type=int, default=32 if name == "discover" else 1
            )
            a.add_argument("--method", choices=["random", "grid"], default="random")
        if name == "diagnose":
            a.add_argument("--trials", type=int, default=20)
    a = cmd("replay", "Compare recorded episode and reproduced trajectory")
    a.add_argument("--artifact", required=True)
    a.add_argument(
        "--mode",
        choices=["open-loop", "closed-loop", "counterfactual"],
        default="closed-loop",
    )
    a.add_argument("--remove-perturbation")
    a = cmd("reduce", "Minimize a validated physical failure case")
    a.add_argument("--artifact", required=True)
    a.add_argument("--output", default="runs/reduction")
    a.add_argument(
        "--strategy",
        default="statistical-ddmin",
        help="greedy, exhaustive, ddmin, repeated, statistical-ddmin, fixed, hierarchical, interaction, magnitude, random",
    )
    for k, v in [
        ("max-rollouts", 200),
        ("seconds", 7200.0),
        ("min-trials", 5),
        ("max-trials", 20),
        ("confidence", 0.95),
        ("threshold", 0.7),
    ]:
        a.add_argument("--" + k, type=type(v), default=v)
    a.add_argument("--groups", type=json.loads)
    a.add_argument("--weights", type=json.loads)
    a.add_argument("--resume", action="store_true")
    for name in ("run", "stress", "discover", "experiment"):
        sub = commands.choices[name]
        if name != "experiment":
            sub.add_argument("--jobs", type=int)
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument(
            "--timeout",
            type=float,
            help="Seconds per isolated process including startup",
        )
        sub.add_argument("--retries", type=int, default=0)
    return p


def dispatch(a):
    from .bundle import dump, read, write
    from .engine import VALID
    from .scheduler import plan, resume, verify

    c = a.cmd
    op = getattr(a, "op", None)
    if c == "doctor":
        from .doctor import doctor

        return doctor()
    if c in ("env", "policy", "perturbation"):
        return {"env": CAPS, "policy": POLICIES, "perturbation": FACTORS}[c]
    if c == "scenario":
        return Scenario.read(a.path).model_dump(mode="json")
    if c == "artifact":
        if op == "timeline":
            from .diagnose import timeline

            return timeline(a.path)
        ep = read(a.path)
        return (
            ep.summary()
            if op == "inspect"
            else dict(valid=True, identity=ep.scenario.identity)
        )
    if c == "experiment":
        if op == "verify":
            return verify(a.path)
        return resume(a.path, workers=a.workers, timeout=a.timeout, retries=a.retries)
    if c in ("run", "stress", "discover", "diagnose", "benchmark"):
        s = Scenario.read(a.config)
        if c == "benchmark":
            from .bench import benchmark

            benchmark(s, a.output)
            return dict(directory=a.output)
        if c == "diagnose":
            from .diagnose import diagnose

            out = Path(a.output)
            out.mkdir(exist_ok=False, parents=True)
            result = diagnose(s, a.trials)
            dump(out / "diagnostics.json", result)
            if not result["complete"]:
                raise ValueError("incomplete cells")
            return result["interactions"]
        if a.max_rollouts < 1:
            raise ValueError("positive budget required")
        count = a.jobs if a.jobs is not None else a.max_rollouts
        if not 1 <= count <= a.max_rollouts:
            raise ValueError("invalid job count")
        if c == "discover":
            from .bench import discover

            jobs = discover(s, a.method, count)
        else:
            jobs = (s.change(seed=(s.seed + i) % 2**32) for i in range(count))
        plan(a.output, jobs, a.profile, a.max_rollouts)
        result = resume(
            a.output, workers=a.workers, timeout=a.timeout, retries=a.retries
        )
        if set(result) - set(VALID):
            raise ValueError(f"{result} inspect {a.output}/jobs.sqlite")
        return result
    if c == "replay":
        from .replay import replay

        return replay(a.artifact, a.mode, a.remove_perturbation)
    if c == "reduce":
        from .journal import persistent
        from .oracle import Oracle

        ep = read(a.artifact)
        out = Path(a.output)
        if a.resume and (
            not (out / "trials.sqlite").exists() or (out / "bundle").exists()
        ):
            raise ValueError("no interrupted reduction")
        out.mkdir(parents=True, exist_ok=a.resume)
        result, witnesses = persistent(
            out,
            ep.scenario,
            ep.category,
            a.strategy,
            a.max_rollouts,
            a.seconds,
            Oracle(a.min_trials, a.max_trials, a.confidence, a.threshold),
            groups=a.groups,
            weights=a.weights,
        )
        dump(out / "result.json", result)
        if result["stop"] in ("execution_error", "cancelled"):
            raise ValueError(result["stop"])
        candidate = Scenario.model_validate(result["reduced"])
        if candidate.identity in witnesses:
            parent = json.loads((Path(a.artifact) / "manifest.json").read_text())["run"]
            write(witnesses[candidate.identity], out / "bundle", parent)
        dump(out / "candidate.json", candidate.model_dump(mode="json"))
        return {k: v for k, v in result.items() if k not in ("trace", "trials")}
    if c == "report":
        from .report import generate

        return generate(Path(a.path))
    from .regression import Gates, add, entries, regression

    if c == "corpus":
        if op == "add":
            if not a.path:
                raise ValueError("artifact path required")
            return add(a.corpus, a.path)
        if op == "validate" and not entries(a.corpus):
            raise ValueError("empty corpus")
        return entries(a.corpus, a.query)
    if op == "report":
        return json.loads((Path(a.path) / "report.json").read_text())

    def config(path):
        if not path:
            raise ValueError("both policy paths required")
        return yaml.safe_load(Path(path).read_text())

    failures = regression(
        a.corpus,
        config(a.reference)["policy"],
        config(a.candidate)["policy"],
        a.output or "runs/regression",
        Gates.model_validate(config(a.gates) if a.gates else {}),
    )
    return dict(failures=failures)


def main():
    a = parser().parse_args()
    try:
        result = dispatch(a)
        print(json.dumps(result, indent=2, allow_nan=False))
        if isinstance(result, dict) and (
            result.get("failures")
            or result.get("status") in ("unsupported", "diverged", "inconclusive")
            and a.cmd == "replay"
            and a.mode != "counterfactual"
            or a.cmd == "experiment"
            and a.op == "resume"
            and set(result) - {"TASK_SUCCESS", "TASK_TIMEOUT", "TASK_FAILURE"}
        ):
            return 1
        return 0
    except Exception as exc:
        print(
            json.dumps(dict(error=str(exc), type=type(exc).__name__)), file=sys.stderr
        )
        return 2
