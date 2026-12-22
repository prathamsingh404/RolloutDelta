"""Bounded, replaceable spawned workers with one SQLite writer."""

import json
import multiprocessing as mp
import time
from pathlib import Path

from .engine import VALID
from .schema import Scenario


def _child(worker, s, dest, send):
    from .bundle import read, write

    try:
        ep = worker(s)
        result = ep.summary()
        if ep.outcome in VALID and ep.arrays:
            write(ep, dest)
            read(dest)
            result["artifact"] = dest.name
        send.send((ep.outcome, result))
    except Exception as exc:
        send.send(("INFRASTRUCTURE_ERROR", dict(error=str(exc))))
    finally:
        send.close()


def isolated(db, root, worker, workers, timeout, retries):
    ctx = mp.get_context("spawn")
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS history(job INTEGER,attempt INTEGER,status TEXT,result TEXT,elapsed REAL,PRIMARY KEY(job,attempt))"
        )
        for i, count, ts in db.execute(
            "SELECT id,attempts,started FROM jobs WHERE status='RUNNING'"
        ).fetchall():
            dt = max(0, time.time() - ts)
            db.execute("UPDATE budget SET seconds=max(0,seconds-?)", (dt,))
            db.execute(
                "INSERT INTO history VALUES(?,?,'CANCELLED','{}',?)", (i, count, dt)
            )
            db.execute("UPDATE jobs SET status='CANCELLED' WHERE id=?", (i,))
    pending = db.execute(
        "SELECT id,config,attempts FROM jobs WHERE status IN ('NOT_EXECUTED','CANCELLED') ORDER BY id"
    ).fetchall()
    pending = [
        (i, Scenario.model_validate_json(c), count, retries) for i, c, count in pending
    ]
    if workers > 1 and any(s.env == "libero_spatial" for _, s, _, _ in pending):
        raise ValueError("Only one isolated GPU worker supported")
    live = {}
    try:
        while live or pending:
            n, t = db.execute("SELECT starts,seconds FROM budget").fetchone()
            while n > 0 and t > 0 and pending and len(live) < workers:
                i, s, count, left = pending.pop(0)
                count += 1
                rx, tx = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=_child, args=(worker, s, Path(root) / f"{i}-{count}", tx)
                )
                with db:
                    db.execute("UPDATE budget SET starts=starts-1")
                    db.execute(
                        "UPDATE jobs SET status='RUNNING',attempts=?,started=? WHERE id=?",
                        (count, time.time(), i),
                    )
                n -= 1
                start = time.monotonic()
                proc.start()
                tx.close()
                live[i] = (proc, rx, start, s, count, left)
            if not live:
                break
            for i, (proc, rx, start, s, count, left) in list(live.items()):
                elapsed = time.monotonic() - start
                if rx.poll(0.02):
                    try:
                        status, result = rx.recv()
                    except EOFError:
                        proc.join(0.5)
                        status, result = (
                            "INFRASTRUCTURE_ERROR",
                            dict(error="worker exited", exitcode=proc.exitcode),
                        )
                elif timeout and elapsed >= timeout:
                    status, result = (
                        "INFRASTRUCTURE_ERROR",
                        dict(error="worker timeout"),
                    )
                    proc.kill()
                else:
                    continue
                proc.join(1)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                rx.close()
                elapsed = time.monotonic() - start
                del live[i]
                retry = (
                    left > 0
                    and status
                    in ("POLICY_ERROR", "INFRASTRUCTURE_ERROR", "SIMULATOR_ERROR")
                    and db.execute("SELECT starts FROM budget").fetchone()[0] > 0
                )
                with db:
                    record = json.dumps(result)
                    db.execute(
                        "INSERT INTO history VALUES(?,?,?,?,?)",
                        (i, count, status, record, elapsed),
                    )
                    db.execute(
                        "UPDATE jobs SET status=?,result=? WHERE id=?",
                        ("CANCELLED" if retry else status, record, i),
                    )
                    db.execute("UPDATE budget SET seconds=max(0,seconds-?)", (elapsed,))
                if retry:
                    pending.append((i, s, count, left - 1))
    finally:
        for proc, rx, *_ in live.values():
            if proc.is_alive():
                proc.kill()
            proc.join()
            rx.close()
    return dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status"))
