import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pydantic import Field
from scipy.stats import binomtest

from .bundle import digest, dump, read
from .engine import VALID, attempt
from .oracle import interval
from .schema import Strict


class Gates(Strict):
    trials: int = Field(default=20, gt=0)
    confidence: float = Field(default=0.95, gt=0, lt=1)
    margin: float = Field(default=0.1, ge=0, lt=1)
    new_failure: float = Field(default=0.05, ge=0, le=1)
    latency: float = Field(default=0.25, ge=0)
    reject_inconclusive: bool = False


def add(root, path, tags=(), reduction=None, replay_status=None):
    ep = read(path)
    p = Path(path)
    s = ep.scenario
    if ep.outcome == "TASK_SUCCESS":
        raise ValueError("failure required")
    key = hashlib.sha256(
        (
            s.identity
            + ep.category
            + digest(p / "policy.json")
            + json.dumps(ep.info.get("digests", {}), sort_keys=True)
        ).encode()
    ).hexdigest()
    dst = Path(root) / key
    if dst.exists():
        read(dst / "bundle")
        return key
    dst.mkdir(parents=True)
    shutil.copytree(p, dst / "bundle")
    m = json.loads((p / "manifest.json").read_text())
    stats = next(
        (x for x in (reduction or {}).get("trace", []) if x["stage"] == "reduced"), None
    )
    if stats and reduction["reduced"] != s.model_dump(mode="json"):
        raise ValueError("reduction mismatch")
    dump(
        dst / "entry.json",
        dict(
            id=key,
            scenario=s.model_dump(mode="json"),
            category=ep.category,
            policy_revision=json.loads((p / "policy.json").read_text())["revision"],
            tags=list(tags),
            location="bundle",
            schema=m["schema"],
            created=m["utc"],
            original=(reduction or {}).get("original"),
            reduced=(reduction or {}).get("reduced"),
            replay=replay_status,
            n=stats["n"] if stats else 1,
            estimate=stats["hits"] / stats["n"] if stats and stats["n"] else 1.0,
            interval=stats["interval"] if stats else interval(1, 1),
        ),
    )
    return key


def entries(root, query=""):
    out = []
    for f in sorted(Path(root).glob("*/entry.json")):
        r = json.loads(f.read_text())
        if (
            r["id"] != f.parent.name
            or read(f.parent / "bundle").scenario.model_dump(mode="json")
            != r["scenario"]
        ):
            raise ValueError("corpus mismatch")
        if query.casefold() in json.dumps(r).casefold():
            out.append(r)
    return out


def paired(ref, cand, g):
    if len(ref) != len(cand) or not ref:
        raise ValueError("unpaired")
    n = len(ref)
    lost = sum(a and not b for a, b in zip(ref, cand))
    won = sum(b and not a for a, b in zip(ref, cand))
    conf = 1 - (1 - g.confidence) / 2
    lower, h = interval(lost, n, conf)
    u, v = interval(won, n, conf)
    ci = [lower - v, h - u]
    status = "inconclusive"
    if ci[0] > g.margin or lower > g.new_failure:
        status = "regression"
    elif ci[1] < -g.margin:
        status = "improvement"
    elif ci[0] >= -g.margin and ci[1] <= g.margin and h <= g.new_failure:
        status = "unchanged_within_margin"
    return dict(
        status=status,
        loss=(lost - won) / n,
        interval=ci,
        new_failures=lost,
        recovered=won,
        mcnemar=float(binomtest(lost, lost + won).pvalue) if lost + won else 1.0,
        reference=sum(ref) / n,
        candidate=sum(cand) / n,
    )


def compare_case(s, ref, cand, g=Gates(), worker=attempt):
    try:
        a, b = [s.change(policy=p) for p in (ref, cand)]
    except ValueError:
        return dict(status="incompatible")
    rows = []
    for i in range(g.trials):
        for arm, case in zip(("reference", "candidate"), (a, b)):
            ep = worker(case.change(seed=(s.seed + 100000 + i) % 2**32))
            rows.append(
                dict(
                    arm=arm,
                    seed=ep.scenario.seed,
                    outcome=ep.outcome,
                    category=ep.category,
                    latency=float(np.percentile(ep.arrays["timing"][:, 0], 95))
                    if ep.arrays
                    else None,
                    error=ep.info.get("error"),
                )
            )
    if any(r["outcome"] not in VALID for r in rows):
        return dict(status="infrastructure_error", rows=rows)
    x, y = [[r["outcome"] == "TASK_SUCCESS" for r in rows[j::2]] for j in range(2)]
    result = paired(x, y, g)
    result["history"] = (
        "fixed"
        if result["status"] == "improvement"
        and interval(sum(y), len(y), g.confidence)[0] > 0.5
        else "persistent"
        if all(interval(sum(z), len(z), g.confidence)[1] < 0.5 for z in (x, y))
        else "inconclusive"
    )
    if all(r["latency"] for r in rows):
        t1, t2 = [np.median([r["latency"] for r in rows[j::2]]) for j in range(2)]
        result.update(
            p95_relative=float(t2 / t1 - 1),
            latency_warning=bool(t2 > t1 * (1 + g.latency)),
        )
    return dict(**result, rows=rows)


def regression(root, ref, cand, out, g=Gates()):
    cases = entries(root)
    if not cases:
        raise ValueError("empty corpus")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    suite = ET.Element("testsuite", name="RolloutDelta", tests=str(len(cases)))
    reports = []
    failures = 0
    for row in cases:
        s = read(Path(root) / row["id"] / "bundle").scenario
        report = compare_case(s, ref, cand, g)
        reports.append(dict(id=row["id"], **report))
        node = ET.SubElement(suite, "testcase", name=row["id"])
        status = report["status"]
        if status in ("incompatible", "regression", "infrastructure_error") or (
            g.reject_inconclusive and status == "inconclusive"
        ):
            ET.SubElement(node, "failure", message=status)
            failures += 1
        elif status == "inconclusive":
            ET.SubElement(node, "skipped", message=status)
    suite.set("failures", str(failures))
    ET.ElementTree(suite).write(out / "junit.xml")
    dump(
        out / "report.json",
        dict(
            reference=ref,
            candidate=cand,
            gates=g.model_dump(),
            reports=reports,
            failures=failures,
        ),
    )
    (out / "report.md").write_text(
        f"# {ref} versus {cand}\n\n"
        + "\n".join(f"- {r['id']} {r['status']}" for r in reports)
    )
    return failures
