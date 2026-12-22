"""Convert the independent confirmation records into versioned local corpus entries."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from blocks import jobs
from extension import load

from rollout_delta.bundle import read, write
from rollout_delta.engine import Episode
from rollout_delta.regression import add, entries


def materialize(root, out):
    for key, s in jobs():
        if not key.endswith("-delay"):
            continue
        load(root / "blocks", key, s)
        stem = root / "blocks" / key
        meta = json.loads(stem.with_suffix(".json").read_text())
        for k in ("scenario", "identity", "sha256"):
            meta.pop(k)
        meta["recorded_commit"] = meta.pop("commit")
        meta["derived_from"] = "blocks/" + key
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
            ep = Episode(s, meta.pop("outcome"), meta.pop("category"), dict(data), meta)
        with tempfile.TemporaryDirectory() as td:
            path = write(ep, Path(td) / "bundle", parent=s.identity)
            read(path)
            add(out, path, ["transfer", key, meta["diagnosis"]])
    return entries(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(len(materialize(a.root, a.out)))
