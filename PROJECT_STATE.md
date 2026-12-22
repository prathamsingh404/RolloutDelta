# Current project state

The original 0–12 implementation now has a second local verification pass. The extension protocol was recorded at 3831ac2. The trial data are in af8a101. See [gate decisions](docs/CHECKPOINTS.md), [testing](VERIFICATION_REPORT.md), [known limits](docs/LIMITATIONS.md), [technical report](docs/REPORT.md) and [statistical summary](evidence/extension/summary.json).

The transfer result clears the original pointwise timeout threshold and misses the simultaneous threshold. The two trained checkpoints cannot be ranked by the measured terminal outcomes. The next independent study should freeze one primary decision and use a broader, preplanned task and start distribution. Keep earlier pilot results separate. Prioritize a compatible robotics dependency upgrade and a second-machine renderer check.

The current delivery is an experimental prototype. Generated models, third-party files, local databases and rendered clips stay outside Git. Rebuild them using the README commands.

## Cross-machine verification

The [hosted Linux renderer job](https://github.com/prathamsingh404/RolloutDelta/actions/runs/51013867748) passed all 86 tests at eaae53f, including five graphics interventions using Xvfb and software OpenGL. The subsequent Windows run passed 90 tests including four dependency audit tests. This verifies the rendering invariants on independent machines. Pixel equality across graphics drivers remains untested.

The strict robotics lock audit cannot identify the local CUDA wheel suffixes on PyPI. The supplemental audit checks their upstream versions and leaves the strict job intact. LeRobot 0.4.4 requires Transformers below 5. A separate Python 3.12 resolution with LeRobot 0.7.1 required Transformers below 5.23, incompatible with the tested 5.25 security floor. Keep the robotics environment isolated until a compatible stack passes replay.
