"""Prepare a supplemental upstream audit without changing the installation lock."""

import re
from pathlib import Path


def upstream_requirements(text: str) -> str:
    output = []
    for line in text.splitlines():
        if "+" in line and not line.lstrip().startswith("#"):
            match = re.fullmatch(
                r"(torch(?:vision)?==[0-9]+\.[0-9]+\.[0-9]+)\+cu[0-9]+", line
            )
            if match is None:
                raise ValueError("Unrecognized local version in robotics lock")
            line = match.group(1)
        output.append(line)
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    source = Path("robot.lock").read_text(encoding="utf-8")
    Path("upstream-audit.txt").write_text(
        upstream_requirements(source), encoding="utf-8"
    )
