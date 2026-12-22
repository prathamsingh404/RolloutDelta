from pathlib import Path

import pytest

from scripts.upstream_audit import upstream_requirements


def test_robot_audit_preserves_every_distribution():
    source = Path("robot.lock").read_text()
    mapped = upstream_requirements(source)
    assert mapped.splitlines() == [line.split("+cu")[0] for line in source.splitlines()]
    assert "torch==" in mapped and "torchvision==" in mapped
    assert upstream_requirements(mapped) == mapped


@pytest.mark.parametrize(
    "pin", ["torch==2.10.0+other", "somepkg==1.2.3+cu128", "torch==2.10.0+cu128extra"]
)
def test_unrecognized_vendor_pin_requires_review(pin):
    with pytest.raises(ValueError):
        upstream_requirements(pin)
