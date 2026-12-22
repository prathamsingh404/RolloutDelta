# Verification on 22 December 2026

Windows x64, CPython 3.11.16. See the [test output](evidence/extension/tests.txt), [measured extension](evidence/extension/summary.json), [dependency review](docs/DEPENDENCIES.md) and [qualification limits](docs/LIMITATIONS.md).

| Workload | Observed result |
| --- | --- |
| Local pytest with coverage | 83 passed. CPU statement coverage 68%, including optional modules. CUDA work ran outside coverage |
| Static analysis | Ruff clean, mypy clean over 24 library files |
| Clean installation | Built a wheel, installed with requirements.lock into a new Python 3.11 environment, cleared PYTHONPATH, checked the import came from site-packages and checked all 28 installed packages with uv |
| CLI from the wheel | doctor, scenario validation, clean and stressed tasks, experiment verification, isolated two-worker discovery, statistical reduction, closed-loop replay, legacy GPU artifact validation, matched reference regression and extension verification all passed |
| CPU reproduction | Ten methods repeated, summary identical after excluding elapsed seconds. Old evidence verified by scripts/audit.py |
| Trained models | 66 complete matched records across the transfer protocol and additions. See the README for interruptions. All 10,550 post-control predicates agreed with the separate score |
| Intervention checks | 96 push timing rows and 22 short VLA probes. All VLA probes preserved the initial state, each treatment changed applied controls and the final unperturbed repetitions matched |
| Recovery | CLI corpus validated twelve selected bundles. Episode and reduction interruptions, hard child exit, timeout and exclusive ownership were exercised. GPU worker exit 47 consumed a start. Its replacement reached the goal |
| Replay | Closed loop and separate continuation exact. One open-loop case matched physics with an image difference. The factor removal restored success. Both movie verification attempts are retained |
| Reporting | Verified 12 SQLite tables and foreign keys. Tested HTML in headless Chrome including block, metric, toggle, playback, 380 px viewport width and desktop rendering. Re-rendered six PDF pages and inspected layout. Decoded 220 frames in the local movie |
| Dependencies | Scanner completed with findings. No security clearance. See the dependency document for version conflicts |
| Git history | scripts/history_check.py inspects reachable blobs for selected credential formats and weight or executable file types. This pattern screen cannot certify that all sensitive data is absent |

All direct reproduction commands are in [the README](README.md). Use fresh output directories. The generated media and local SQLite files are reproducible outputs. The source arrays are kept in Git. The README documents the original two-seed result and the independent extension separately.

## Hosted runner qualification

[Run 50963913669](https://github.com/prathamsingh404/RolloutDelta/actions/runs/50963913669) passed 78 Windows tests. Five real rendering cases failed during context construction because the hosted Windows runner lacked WGL support. All five passed locally. The workflow now runs the 78 non-graphics tests on Windows and all 83 on Ubuntu with software OpenGL under Xvfb. A missing graphics implementation in the rendering job is still a failure.

[Run 50964276150](https://github.com/prathamsingh404/RolloutDelta/actions/runs/50964276150) passed Windows verification and 82 of 83 Linux tests, including every rendering case. A cross-platform replay of the Windows push bundle retained its outcome but failed a byte-exact assertion. Keep the same-platform exact checks. Test the published case separately on Linux against its recorded outcome, step count, applied controls, sub-millimeter position difference and an independent status calculation. This is a separate portability diagnostic added after observing a discrepancy. It never changes the replay classification or oracle threshold.

The [Linux follow-up](https://github.com/prathamsingh404/RolloutDelta/actions/runs/50965555982/job/157338214335) ran all 83 tests successfully. Its [raw result](evidence/extension/linux_replay.json) reports identical applied commands, eight differing contact counts and 0.515 mm maximum block displacement across operating systems. The class remains outcome_reproduced. A local attempt to start the Ubuntu WSL distribution could not attach its missing disk. No WSL changes were made. The Linux result comes from hosted execution.

## Historical pilot verification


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
