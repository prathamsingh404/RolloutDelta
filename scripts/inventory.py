"""Inventory recorded license expressions without making a legal determination."""

import csv
import sys
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement

with Path(sys.argv[2]).open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["package", "version", "declared_license", "license_file_count"])
    for line in Path(sys.argv[1]).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        spec = Requirement(line)
        d = distribution(spec.name)
        if not spec.specifier.contains(d.version, prereleases=True):
            raise ValueError(line)
        meta = d.metadata
        name = (
            meta.get("License-Expression")
            or meta.get("License")
            or ", ".join(
                s.split("::")[-1].strip()
                for s in meta.get_all("Classifier", [])
                if s.startswith("License ::")
            )
        )
        name = name.strip().splitlines()[0] if name else "unknown"
        writer.writerow(
            [
                spec.name,
                d.version,
                name[:120],
                sum(
                    1
                    for p in d.files or []
                    if p.name.lower().startswith(("license", "copying"))
                ),
            ]
        )
