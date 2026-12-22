"""Single-owner local queue. No exactly-once claim."""

import contextlib
import json
import platform
import sqlite3
import time
from pathlib import Path

from .engine import VALID, attempt
from .schema import Scenario

PROFILES = {"smoke": (4, 300), "laptop": (200, 7200), "research": (2000, 86400)}


def plan(root, jobs, profile="smoke", limit=None, seconds=None):
    n, t = PROFILES[profile]
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    with contextlib.closing(sqlite3.connect(root / "jobs.sqlite")) as db, db:
        db.execute(
            "CREATE TABLE budget (starts INTEGER, seconds REAL, host TEXT, profile TEXT)"
        )
        db.execute(
            "INSERT INTO budget VALUES(?,?,?,?)",
            (
                n if limit is None else limit,
                t if seconds is None else seconds,
                platform.platform(),
                profile,
            ),
        )
        db.execute(
            "CREATE TABLE jobs (id INTEGER PRIMARY KEY, config TEXT, status TEXT, attempts INTEGER, result TEXT, started REAL)"
        )
        db.executemany(
            "INSERT INTO jobs(config,status,attempts) VALUES (?,'NOT_EXECUTED',0)",
            [(j.model_dump_json(),) for j in jobs],
        )


def _serial(root, worker):
    from .bundle import read, write

    root = Path(root)
    if not (root / "jobs.sqlite").is_file():
        raise FileNotFoundError(root)
    with contextlib.closing(sqlite3.connect(root / "jobs.sqlite")) as db:
        for i, c, status, count, started in db.execute(
            "SELECT id,config,status,attempts,started FROM jobs WHERE status IN ('RUNNING','NOT_EXECUTED','CANCELLED') ORDER BY id"
        ).fetchall():
            s = Scenario.model_validate_json(c)
            if status == "RUNNING":
                with db:
                    db.execute(
                        "UPDATE budget SET seconds=max(0,seconds-?)",
                        (max(0, time.time() - started),),
                    )
                    db.execute("UPDATE jobs SET status='CANCELLED' WHERE id=?", (i,))
            n, t = db.execute("SELECT starts,seconds FROM budget").fetchone()
            if n <= 0 or t <= 0:
                break
            start = time.monotonic()
            with db:
                db.execute("UPDATE budget SET starts=starts-1")
                db.execute(
                    "UPDATE jobs SET attempts=attempts+1,status='RUNNING',started=? WHERE id=?",
                    (time.time(), i),
                )
            try:
                ep = worker(s)
                outcome = ep.outcome
                result = ep.summary()
                if outcome in VALID and ep.arrays:
                    dest = root / f"{i}-{count + 1}"
                    write(ep, dest)
                    read(dest)
                    result["artifact"] = dest.name
            except KeyboardInterrupt:
                outcome = "CANCELLED"
                result = {}
            except Exception as e:
                outcome = "INFRASTRUCTURE_ERROR"
                result = {"error": str(e)}
            with db:
                db.execute(
                    "UPDATE jobs SET status=?,result=? WHERE id=?",
                    (outcome, json.dumps(result), i),
                )
                db.execute(
                    "UPDATE budget SET seconds=max(0,seconds-?)",
                    (time.monotonic() - start,),
                )
            if outcome == "CANCELLED":
                break
        return dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status"))


def verify(root):
    from .bundle import read

    with contextlib.closing(
        sqlite3.connect(
            Path(root).resolve().as_uri() + "/jobs.sqlite?mode=ro", uri=True
        )
    ) as db:
        results = []
        for c, status, r in db.execute("SELECT config,status,result FROM jobs"):
            if status not in VALID:
                raise ValueError(status)
            row = json.loads(r)
            s = Scenario.model_validate_json(c)
            if s.env != "synthetic":
                name = row["artifact"]
                if Path(name).name != name:
                    raise ValueError("invalid path")
                ep = read(Path(root) / name)
                if ep.scenario != s or ep.outcome != status:
                    raise ValueError("result mismatch")
            results.append(row)
        if not results:
            raise ValueError("empty experiment")
        return results


def resume(root, worker=attempt, *, workers=1, timeout=None, retries=0):
    import math

    from .workers import isolated

    root = Path(root)
    if not (root / "jobs.sqlite").is_file():
        raise FileNotFoundError(root)
    if (
        not 1 <= workers <= 16
        or retries < 0
        or (timeout is not None and not 0 < timeout < math.inf)
    ):
        raise ValueError("invalid execution bounds")
    # A second SQLite file holds the local coordinator lock across job commits.
    with contextlib.closing(sqlite3.connect(root / "owner.sqlite", timeout=0)) as owner:
        owner.execute("BEGIN EXCLUSIVE")
        if workers == 1 and timeout is None and retries == 0:
            return _serial(root, worker)
        with contextlib.closing(sqlite3.connect(root / "jobs.sqlite")) as db:
            return isolated(db, root, worker, workers, timeout, retries)
