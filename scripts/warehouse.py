"""Create a portable local SQLite index on top of immutable numeric evidence."""

import argparse
import json
import sqlite3
from pathlib import Path

from extension import summarize

from rollout_delta.bundle import digest
from rollout_delta.schema import Scenario

DDL = """
PRAGMA foreign_keys=ON;
CREATE TABLE experiments(id TEXT PRIMARY KEY,protocol TEXT NOT NULL,sha256 TEXT NOT NULL);
CREATE TABLE policies(revision TEXT PRIMARY KEY,name TEXT,weights TEXT,replan_steps INTEGER);
CREATE TABLE scenarios(hash TEXT PRIMARY KEY,policy REFERENCES policies(revision),config TEXT);
CREATE TABLE perturbations(scenario REFERENCES scenarios(hash),ordinal INTEGER,kind TEXT,value REAL,unit TEXT,PRIMARY KEY(scenario,ordinal));
CREATE TABLE episodes(id TEXT PRIMARY KEY,experiment REFERENCES experiments(id),scenario REFERENCES scenarios(hash),outcome TEXT,control_hz REAL,steps INTEGER);
CREATE TABLE episode_metrics(episode TEXT PRIMARY KEY REFERENCES episodes(id),seconds REAL,allocated_bytes INTEGER,reserved_bytes INTEGER,rss_bytes INTEGER,mean_replan_ms REAL);
CREATE TABLE failure_events(episode TEXT REFERENCES episodes(id),step INTEGER,category TEXT,diagnosis TEXT,PRIMARY KEY(episode,step));
CREATE TABLE artifact_manifests(episode TEXT PRIMARY KEY REFERENCES episodes(id),path TEXT,sha256 TEXT,metadata_sha256 TEXT);
CREATE TABLE replay_attempts(episode TEXT REFERENCES episodes(id),mode TEXT,status TEXT,first_step INTEGER,steps INTEGER,PRIMARY KEY(episode,mode));
CREATE TABLE reduction_candidates(experiment REFERENCES experiments(id),method TEXT,query INTEGER,stage TEXT,factors TEXT,magnitudes TEXT,PRIMARY KEY(experiment,method,query));
CREATE TABLE reduction_decisions(experiment TEXT,method TEXT,query INTEGER,verdict TEXT,hits INTEGER,trials INTEGER,used INTEGER,PRIMARY KEY(experiment,method,query),FOREIGN KEY(experiment,method,query) REFERENCES reduction_candidates(experiment,method,query));
CREATE TABLE regression_comparisons(experiment REFERENCES experiments(id),arm TEXT,reference REFERENCES policies(revision),candidate REFERENCES policies(revision),n INTEGER,report TEXT,PRIMARY KEY(experiment,arm));
"""


def create(db, root):
    summary, rows = summarize(root)
    db.executescript(DDL)
    for series, file in [
        ("transfer", "extension_protocol"),
        ("push", "experiment_protocol"),
    ]:
        protocol = Path("research") / (file + ".md")
        db.execute(
            "INSERT INTO experiments VALUES(?,?,?)",
            (series, str(protocol), digest(protocol)),
        )
    revisions = {}
    for r in rows:
        arm = r["arm"]
        folder = (
            arm
            if arm in ["candidate", "stress_pair"]
            else "layouts"
            if arm.startswith("layouts_")
            else "blocks"
        )
        stem = Path(folder) / r["key"]
        key = stem.as_posix()
        meta = (root / stem).with_suffix(".json")
        data = json.loads(meta.read_text())
        s = Scenario.model_validate(data["scenario"])
        rev = data["revision"]
        revisions[arm] = rev
        db.execute(
            "INSERT OR IGNORE INTO policies VALUES(?,?,?,?)",
            (
                rev,
                data["checkpoint"],
                data["digests"]["model.safetensors"],
                data["replan"],
            ),
        )
        db.execute(
            "INSERT INTO scenarios VALUES(?,?,?)",
            (s.identity, rev, s.model_dump_json()),
        )
        db.executemany(
            "INSERT INTO perturbations VALUES(?,?,?,?,?)",
            [(s.identity, i, f.kind, f.value, f.unit) for i, f in enumerate(s.factors)],
        )
        db.execute(
            "INSERT INTO episodes VALUES(?,?,?,?,?,?)",
            (
                key,
                "transfer",
                s.identity,
                data["outcome"],
                data["control_hz"],
                r["steps"],
            ),
        )
        db.execute(
            "INSERT INTO episode_metrics VALUES(?,?,?,?,?,?)",
            (
                key,
                r["seconds"],
                r["allocated"],
                r["reserved"],
                r["rss"],
                r["mean_replan_ms"],
            ),
        )
        if not r["success"]:
            db.execute(
                "INSERT INTO failure_events VALUES(?,?,?,?)",
                (key, r["steps"] - 1, data["category"], r["diagnosis"]),
            )
        db.execute(
            "INSERT INTO artifact_manifests VALUES(?,?,?,?)",
            (key, key + ".npz", data["sha256"], digest(meta)),
        )
    for mode, item in json.loads((root / "replay_transfer.json").read_text()).items():
        db.execute(
            "INSERT INTO replay_attempts VALUES(?,?,?,?,?)",
            (
                "blocks/00-delay",
                mode,
                item["status"],
                item["first_step"],
                item["steps"],
            ),
        )
    for arm, a, b in [
        ("clean", "clean", "candidate"),
        ("stress", "delay", "stress_pair"),
    ]:
        db.execute(
            "INSERT INTO regression_comparisons VALUES(?,?,?,?,?,?)",
            (
                "transfer",
                arm,
                revisions[a],
                revisions[b],
                summary["arms"][a]["n"],
                json.dumps(summary[arm + "_comparison"]),
            ),
        )
    cpu = root.parent / "bench"
    for item in json.loads((cpu / "summary.json").read_text())["reduction"]:
        method = item["strategy"]
        case = json.loads((cpu / (method + ".json")).read_text())
        for i, row in enumerate(case["trace"]):
            db.execute(
                "INSERT INTO reduction_candidates VALUES(?,?,?,?,?,?)",
                (
                    "push",
                    method,
                    i,
                    row["stage"],
                    json.dumps(row["factors"]),
                    json.dumps(row.get("values")),
                ),
            )
            db.execute(
                "INSERT INTO reduction_decisions VALUES(?,?,?,?,?,?,?)",
                (
                    "push",
                    method,
                    i,
                    row["verdict"],
                    row.get("hits"),
                    row.get("n"),
                    row["used"],
                ),
            )
    if db.execute("PRAGMA foreign_key_check").fetchall():
        raise ValueError("foreign keys")
    return {
        name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        for (name,) in db.execute("select name from sqlite_master where type='table'")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("db", type=Path)
    args = p.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    if args.db.exists():
        raise FileExistsError(args.db)
    con = sqlite3.connect(args.db)
    try:
        with con:
            print(json.dumps(create(con, Path("evidence/extension")), indent=2))
    finally:
        con.close()
