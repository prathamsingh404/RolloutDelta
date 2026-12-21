import json

import pytest

from rollout_delta.bundle import FILES, digest, read, write
from rollout_delta.engine import execute
from rollout_delta.replay import replay
from rollout_delta.schema import Scenario


def test_replay(tmp_path):
    s = Scenario.read("configs/experiments/stress.yaml")
    p = write(execute(s), tmp_path / "a")
    for mode in ["open-loop", "closed-loop"]:
        assert replay(p, mode)["status"] == "exact"
    assert replay(p, "counterfactual", "action_delay")["max_absolute"]["q"] > 0
    (p / "actions.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        read(p)
    (p / "manifest.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        read(p)


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("environment", "mujoco", "0"),
        ("manifest", "schema", 2),
        ("policy", "reset", None),
    ],
)
def test_incompat(tmp_path, file, key, value):
    p = write(execute(Scenario()), tmp_path / "b")
    f = p / (file + ".json")
    f.write_text(json.dumps({**json.loads(f.read_text()), key: value}))
    (p / "checksums.sha256").write_text(
        "".join(f"{digest(p / k)}  {k}\n" for k in sorted(FILES))
    )
    with pytest.raises(ValueError):
        read(p)
