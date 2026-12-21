"""Re-execute recorded stress and test each candidate on fresh seeds."""

import json
import sys
from pathlib import Path

import numpy as np

from rollout_delta.bundle import dump, write
from rollout_delta.engine import Episode, attempt
from rollout_delta.replay import replay
from rollout_delta.robot import unload
from rollout_delta.schema import Scenario


def restore(p):
    meta = json.loads(p.with_suffix(".json").read_text())
    s = Scenario.model_validate(meta.pop("scenario"))
    assert meta.pop("identity") == s.identity
    with np.load(p.with_suffix(".npz"), allow_pickle=False) as a:
        return Episode(s, meta.pop("outcome"), meta.pop("category"), dict(a), meta)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    base = restore(source / "2")
    assert base.category == "timeout"
    write(base, out / "original")
    try:
        for mode in ("closed-loop", "open-loop"):
            result = replay(out / "original", mode)
            dump(out / (mode + ".json"), result)
            print(mode, result["status"], flush=True)
        options = [restore(source / str(i)) for i in [0, 1, 2, 9, 10, 11, 12, 13]]
        assert len({x.scenario.identity for x in options}) == 8
        selected = min(
            (x for x in options if x.category == base.category),
            key=lambda x: len(x.scenario.factors),
        )
        dump(
            out / "selection.json",
            dict(
                method="finite enumeration on seed 4",
                candidates=[x.summary() for x in options],
                selected=selected.scenario.identity,
            ),
        )
        write(selected, out / "selected", base.scenario.identity)
        for seed in (5, 6):
            for name, case in [
                ("clean", options[0]),
                ("full", base),
                ("selected", selected),
            ]:
                ep = attempt(case.scenario.change(seed=seed))
                print(seed, name, ep.outcome, flush=True)
                dump(out / f"{seed}-{name}.json", ep.summary())
                if ep.arrays:
                    np.savez_compressed(out / f"{seed}-{name}.npz", **ep.arrays)
                else:
                    raise RuntimeError(ep.info)
    finally:
        unload()
