import sys

from rollout_delta.cli import main


def test_workflow(tmp_path, monkeypatch):
    def call(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["rollout-delta", *map(str, args)])
        assert main() == code

    job = tmp_path / "job"
    out = tmp_path / "reduced"
    corpus = tmp_path / "corpus"
    for name in ("env", "policy", "perturbation"):
        call(name, "list")
    call("scenario", "validate", "configs/experiments/nominal.yaml")
    call("stress", "--config", "configs/experiments/stress.yaml", "--output", job)
    call("experiment", "verify", "--id", job)
    call("experiment", "resume", "--id", job)
    call("reduce", "--artifact", job / "1-1", "--strategy", "ddmin", "--output", out)
    for op in ("inspect", "validate", "timeline"):
        call("artifact", op, out / "bundle")
    call("replay", "--artifact", out / "bundle")
    call("corpus", "add", out / "bundle", "--corpus", corpus)
    call("corpus", "validate", "--corpus", corpus)
    call("corpus", "list", "--corpus", corpus)
    call(
        "diagnose",
        "--config",
        "configs/experiments/stress.yaml",
        "--trials",
        2,
        "--output",
        tmp_path / "diag",
    )
    call(
        "discover",
        "--config",
        "configs/experiments/stress.yaml",
        "--max-rollouts",
        2,
        "--output",
        tmp_path / "d",
    )
    call(
        "regression",
        "run",
        "--reference",
        "configs/policies/reference.yaml",
        "--candidate",
        "configs/policies/candidate.yaml",
        "--corpus",
        corpus,
        "--output",
        tmp_path / "r",
    )
    call("regression", "report", tmp_path / "r")
    call("artifact", "validate", tmp_path / "missing", code=2)
