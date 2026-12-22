# 01 | Functional correctness
**High impact.** The upstream and initial adapters reached the same native goal but disagreed on step count. Compare evidence/vla/0.npz, evidence/upstream/upstream.npz and evidence/layout/layout.npz. The first eight state values agreed and commands differed from step zero. Repeating with contiguous camera tensors before the flip reproduced all 73 states and control inputs of the wrapper on that task. Preserved the original layout as its own policy configuration so its failures remain replayable. The baseline shares policy construction, preprocessing dependencies and final predicate. This does not validate other tasks or the full upstream CLI.

**High impact.** Early Windows initialization failed on DLL location, forced EGL and config type parsing. scripts/windows_robot.py confines setup to a dedicated virtual environment. The typed config loader now dispatches through PreTrainedConfig. Real policy runs subsequently completed.

**Functional coverage.** Run tests/test_cli.py for validation, stress, reduction, replay, corpus, diagnostic and regression commands. Also executed doctor, nominal, benchmark and report generation from the shell. Failure injection and property tests cover invalid units, identities, reset and recovery. See evidence/tests.txt.

## Follow-up review, 22 December 2026

Loaded the independent geometry records for 66 episodes. No sampled transition disagreed, and all three native layout checks identified the expected bodies. The corruption test rejects a changed checkpoint seed. Finger contact at a sample does not certify grasp. See [verification](../../VERIFICATION_REPORT.md).
