# Dependency review for the 22 December simulation runs

The CPU and CUDA environments are deliberately separate. Their version locks give a record of the experiment. They do not provide file hashes or a vulnerability clearance. Install in an isolated environment. Use the trusted pinned model data and locally generated trajectories only. Review downloaded third-party data before making it available to the loader. The digest checks detect accidental mismatches and cannot establish trust in an unsigned archive.

## Reproduce the metadata checks

```powershell
python scripts/inventory.py requirements.lock runs/cpu-licenses.csv
.\.robot\Scripts\python scripts/inventory.py robot.lock runs/robot-licenses.csv
uvx pip-audit --disable-pip --no-deps -r requirements.lock -f json -o runs/cpu-audit.json
uvx pip-audit --disable-pip --no-deps -r robot.lock -f json -o runs/gpu-audit.json
```

The inventory checks the versions of each declared distribution against the local installation and records its license metadata and notice-file count. A missing declaration or ambiguous text requires manual review. Extra packages outside the locks, embedded assets, native drivers and operating-system libraries are outside this scan. Review individual packages before redistribution. No third-party wheel, model weights, simulator scene files or textures are shipped.

The scanner completed with findings on both locks. The [CPU inventory](../evidence/extension/cpu-licenses.csv) has 46 entries and the [robot inventory](../evidence/extension/robot-licenses.csv) has 136. The [deduplicated report](../evidence/extension/advisories.json) lists package versions and advisory identifiers. The scanner returned one CPU finding and 21 robot records across six packages, including duplicates. It could not resolve the local CUDA build tags of torch and torchvision on PyPI. These are package matches, with no determination that the affected paths are reachable through RolloutDelta.

* Pillow 13.0.0 appears in both environments. The scanner returned no fix version, and the PyPI version endpoint returned 13.0.0 during review. See the [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9).
* The fixes reported for datasets, diffusers, setuptools and several Transformers issues are outside the installed LeRobot 0.4.4 dependency constraints. The installed datasets distribution limits fsspec to 2026.2.0. Its reported fix starts at 2026.6.0. The tested lock was preserved. A future upgrade should use a separate environment and rerun adapter parity, replay and normalization checks.

The repository remains an experimental build. Avoid untrusted inputs, shared writable model caches and exposing this evaluation process as a service.

