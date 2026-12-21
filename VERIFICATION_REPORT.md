# Local verification record

Windows x64, CPython 3.11.16. See evidence/tests.txt for the final unit and integration output, evidence/bench/hardware.json for the CPU environment, robot.lock for accelerator dependencies and docs/audits for five focused passes. Test coverage is CPU-only and includes unexecuted optional branches. It is not a release percentage.

| Command or equivalent | Observed |
| --- | --- |
| python -m pytest --cov=rollout_delta --cov-report=term-missing -q | 59 passed, 72% statement coverage |
| ruff check src scripts tests | clean |
| mypy src | no issues in 19 files, default checking with missing optional imports ignored |
| uv build | sdist and wheel built |
| uv pip install --python .release -c requirements.lock dist/rollout_delta-0.1.0-py3-none-any.whl | separate CPU environment installed |
| uv pip check --python .release | consistent dependencies |
| rollout-delta run --config configs/experiments/nominal.yaml --output runs/release | one success from installed wheel |
| rollout-delta replay --artifact evidence/bench/reduced --mode closed-loop | exact from installed wheel |
| rollout-delta regression run with reference against itself | two inconclusive cases, warn policy |
| python scripts/audit.py | reconciled trial counts, held-out rates, VLA evidence and replay reports |
| python scripts/profile_push.py evidence/profile.json | 80 ten-step profiles with randomized starts, four pairs per factor |
| python scripts/report_pdf.py | four pages, extracted text and visually checked rendered pages |

The full CUDA commands are in README.md. The first attempts failed on the Windows robosuite DLL lookup, forced EGL and typed config parser. See scripts/windows_robot.py. The pinned checkpoint, matching processor config and normalization files were fetched as data, without a model code checkout. For the recorded runs the model and tokenizer files were fetched via pinned resolve URLs and the assets via snapshot_download. scripts/fetch.py provides the equivalent download path for new environments. The original execution path had a one-step mismatch with the LeRobot control. The separate contiguous variant matched that reference on the inspected task. The primary 15 episodes, subset study and two-seed follow-up retain the original input layout.

## Recheck the build

```powershell
uv build
uv venv .release --python 3.11
uv pip install --python .release -c requirements.lock dist/rollout_delta-0.1.0-py3-none-any.whl
uv pip check --python .release
.\.release\Scripts\rollout-delta artifact validate evidence/confirm/original
.\.release\Scripts\rollout-delta replay --artifact evidence/bench/reduced --mode open-loop
```

The source distribution does not ship the entire benchmark corpus. Run the example commands from a clone. No Docker or cloud runner was used for the local measurements. See docs/CHECKPOINTS.md for qualifications.
