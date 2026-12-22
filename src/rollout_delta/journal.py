"""Deterministically rebuild search decisions from a committed trial prefix."""

import contextlib
import json
import sqlite3
import time
from dataclasses import asdict

from .bundle import read, write
from .engine import Episode, attempt
from .reduce import reduce_case


def persistent(
    out,
    s,
    target,
    strategy,
    limit,
    seconds,
    oracle,
    *,
    groups=None,
    weights=None,
    worker=attempt,
):
    key = json.dumps(
        [s.identity, target, strategy, limit, seconds, asdict(oracle), groups, weights],
        sort_keys=True,
    )
    witnesses = {}
    index = 0
    with (
        contextlib.closing(sqlite3.connect(out / "guard.sqlite", timeout=0)) as lock,
        contextlib.closing(sqlite3.connect(out / "trials.sqlite")) as db,
    ):
        lock.execute("BEGIN EXCLUSIVE")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS run(key TEXT,started REAL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS draws(id INTEGER PRIMARY KEY,identity TEXT,result TEXT,witness TEXT)"
            )
            db.execute(
                "INSERT INTO run SELECT ?,? WHERE NOT EXISTS (SELECT 1 FROM run)",
                (key, time.time()),
            )
        prev, start = db.execute("SELECT * FROM run").fetchone()
        if key != prev:
            raise ValueError("different reduction request")
        rows = db.execute(
            "SELECT id,identity,result,witness FROM draws WHERE result IS NOT NULL ORDER BY id"
        ).fetchall()
        lost = db.execute("SELECT count(*) FROM draws WHERE result IS NULL").fetchone()[
            0
        ]

        def record(case):
            nonlocal index
            if index < len(rows):
                row, identity, raw, w = rows[index]
                if case.identity != identity:
                    raise ValueError("trial prefix mismatch")
                r = json.loads(raw)
                ep = Episode(case, r["outcome"], r["category"], info=r["info"])
                if w:
                    if (
                        w != f"witness-{row}"
                        or (out / w).resolve().parent != out.resolve()
                    ):
                        raise ValueError("invalid witness path")
                    ep = read(out / w)
                    if (
                        ep.scenario != case
                        or ep.category != r["category"]
                        or ep.outcome != r["outcome"]
                    ):
                        raise ValueError("witness mismatch")
            else:
                if index + lost >= limit:
                    raise StopIteration("rollout_budget")
                if time.time() - start >= seconds:
                    raise StopIteration("wall_budget")
                with db:
                    row = db.execute(
                        "INSERT INTO draws(identity) VALUES(?)", (case.identity,)
                    ).lastrowid
                ep = worker(case)
                w = None
                if case.seed == s.seed and ep.category == target and ep.arrays:
                    w = f"witness-{row}"
                    write(ep, out / w)
                with db:
                    db.execute(
                        "UPDATE draws SET result=?, witness=? WHERE id=?",
                        (
                            json.dumps(
                                dict(
                                    outcome=ep.outcome,
                                    category=ep.category,
                                    info=ep.info,
                                )
                            ),
                            w,
                            row,
                        ),
                    )
            if w:
                witnesses[case.identity] = ep
            index += 1
            return ep

        result = reduce_case(
            s,
            target,
            strategy,
            limit,
            seconds,
            oracle,
            worker=record,
            weights=weights,
            groups=groups,
        )
        result.update(
            starts=db.execute("select count(*) from draws").fetchone()[0],
            interrupted=lost,
            restored=len(rows),
            total_elapsed=time.time() - start,
        )
        if result["starts"] > limit:
            raise RuntimeError("journal exceeds budget")
        return result, witnesses
