# RolloutDelta

Budget-aware failure reduction, replay and regression testing for simulated robot policies.

## Overview

A robot times out after the cameras get darker, part of each image is covered and observations arrive late. Which changes can you remove and still reproduce the timeout? How often does the smaller case work on new seeds?

**An eight-step observation delay was enough to reproduce the timeout in 12 of 12 fresh matched blocks.** Both models completed every clean block. Each timed out in every delay-only block. The full three-factor stress also produced 12 timeouts on the reference model. In three blocks the contact or lift pattern changed when the other two factors were removed. A repeated terminal label can hide a different sequence of events.

The pointwise 95% lower bound for timeout was 73.5% in each stressed reference arm. Protecting all three intervals together lowers that bound to 67.1%. Only the pointwise analysis clears the 70% threshold. The original two-seed pilot remains separate and inconclusive.

**Explore the evidence** · [Matched results](#follow-up-on-two-checkpoints) · [Six-page report](output/pdf/RolloutDelta.pdf) · [Offline viewer](evidence/extension/trajectories.html) · [Raw trial index](evidence/extension/rows.json) · [Verification ledger](docs/CHECKPOINTS.md)

![Measured timeout probabilities](evidence/extension/trajectories.png)


RolloutDelta is a research prototype. Start with the [CPU failure bundle](evidence/bench/reduced), the [SmolVLA bundle](evidence/confirm/original), the [technical report](docs/REPORT.md) ([PDF](output/pdf/RolloutDelta.pdf)), [verification record](VERIFICATION_REPORT.md) or [learning guide](docs/learning_guide/00_learning_roadmap.md).

## The Engineering Problem

A task success rate tells you how many goals were reached in one evaluation. It does not tell you whether the initial scene already satisfied the goal, whether the action decoder applied the right units, how two changes interacted or whether an intermittent failure can be repeated. Even identical outcomes can hide trajectories that diverge after the first command.

This project keeps the original case, records attempted simplifications, and tests the selected case on fresh draws. A simulator error has its own outcome. A timeout is a measured terminal event. It does not identify a faulty perception component or establish a physical safety issue.

## What RolloutDelta Provides

* Python SDK and command line for unit-checked scenarios, seeded execution and local SQLite job recovery.
* Reference contact simulation, pinned SmolVLA evaluation, ten search strategies and a four-way statistical oracle.
* Versioned evidence directories with commanded and applied actions, initial state, numeric trajectories, events, metadata and SHA256 checks.
* Three replay modes, paired factor diagnostics, searchable regression corpus, JSON, Markdown, JUnit and plots.

## Supported Environments and Policies

| Environment | Controller | Scope |
| --- | --- | --- |
| push | servo, slow | MuJoCo velocity control of a slider pushing a free block. CPU, optional top camera. Slow is an intentional regression fixture. |
| libero_spatial | smolvla, smolvla_contiguous, smolvla_plus | CUDA, LeRobot 0.4.4 and hf-libero 0.1.6. Tested task indices 0, 1, 2 with sampled starts, and three object layouts on task 0. Other indices remain unqualified. |
| synthetic | single, and, flaky, nonmonotone | Unit fixtures only. No physical trajectory. |

The push policy observes block X. Visual changes affect the camera stream only. SmolVLA sees two images, eight state values and the instruction. Its 50-action prediction is consumed ten steps at a time. An observation disturbance between replans may never influence a command. See [adapter notes](research/upstream_compatibility.md).

## Architecture

```mermaid
flowchart LR
    A[Validated scenario] --> B[Episode executor]
    B --> C[MuJoCo or LIBERO]
    C --> D[Terminal predicate and trajectory]
    D --> E[Versioned bundle]
    E --> F[Replay and diagnostics]
    E --> G[Candidate selector]
    G --> H[Budget and trial oracle]
    H --> B
    H --> I[Held-out confirmation]
    I --> J[Regression corpus and JUnit]
```

Each worker owns one environment at a time. The VLA loader caches a single model and resets its action queue. Search accepts an executor callable, so algorithm tests use known truth tables without loading a GPU. [API and data dictionary](docs/API.md) · [source](src/rollout_delta) · [design choices](docs/DECISIONS.md).

## Installation

The measured setup used Windows x64 and Python 3.11.16. Run from a clone so configs and example evidence are present. The wheel supplies the library and CLI. Use a new directory name for each experiment. PowerShell commands follow.

```powershell
git clone https://github.com/prathamsingh404/RolloutDelta.git
Set-Location RolloutDelta
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -c requirements.lock -e ".[dev]"
rollout-delta doctor
rollout-delta env list
rollout-delta policy list
rollout-delta perturbation list
```

With a Python 3.11 environment already active, `python -m pip install -c requirements.lock -e ".[dev]"` is the corresponding pip command. Rendering may fail on headless machines. Numeric push execution does not need a display. The CPU installation does not install torch or download a model.

## Quickstart

```powershell
rollout-delta scenario validate configs/experiments/stress.yaml
rollout-delta run --config configs/experiments/nominal.yaml --output runs/clean
rollout-delta stress --config configs/experiments/stress.yaml --output runs/stress
rollout-delta experiment verify --id runs/stress
rollout-delta artifact inspect runs/stress/1-1
rollout-delta artifact timeline runs/stress/1-1
```

The first number in 1-1 identifies the job and the second identifies the attempt. Expect a successful clean push and a stressed timeout at step 60. A completed timeout is a valid experiment. Invalid input and execution errors return nonzero.

```powershell
rollout-delta discover --config configs/experiments/stress.yaml --method grid --max-rollouts 32 --output runs/grid
rollout-delta experiment resume --id runs/grid
rollout-delta diagnose --config configs/experiments/stress.yaml --trials 40 --output runs/pairs
```

Discovery chooses feasible subsets for the supplied independent-factor fixture. Random uses sampling with replacement. Grid walks subsets in cardinality order. Profiles smoke, laptop and research choose time limits. The command's explicit rollout count sets starts. Keep one owner per database. Resume retries interrupted work within remaining budget. Use fresh output paths for failed jobs and for new searches. Reduction itself is synchronous.

### Python example

```python
from rollout_delta.schema import Scenario
from rollout_delta.engine import execute
from rollout_delta.reduce import reduce_case

s = Scenario.read("configs/experiments/stress.yaml")
trial = execute(s)
result = reduce_case(s, trial.category, limit=200)
print(result["retained"], result["held"], result["stop"])
```

## Reproducing a Failure

These examples use checked-in evidence and work without first generating a new bundle.

```powershell
rollout-delta artifact validate evidence/bench/reduced
rollout-delta replay --artifact evidence/bench/reduced --mode open-loop
rollout-delta replay --artifact evidence/bench/reduced --mode closed-loop
rollout-delta replay --artifact evidence/bench/reduced --mode counterfactual --remove-perturbation action_delay
```

Open loop feeds recorded applied commands. Closed loop re-runs the controller. Counterfactual reconstructs the initial conditions with one named factor removed. On push the first two restore the MuJoCo integration vector. LIBERO rebuilds the episode from the pinned start file, index and settling sequence. The specialized continuation experiment below also checks a mid-episode restart.

Exact means equal recorded comparison signals including state, qpos, sampled contact counts and applied actions. Closed loop includes commands. RGB arrays or image hashes participate when recorded. Wall times are excluded. Within tolerance allows maximum absolute deviation of 1e-8 in each compared numeric array. Matching termination alone gives outcome_reproduced. Disagreement gives diverged. Changed model files or unsupported revisions can prevent comparison. The status is local to the tested stack.

## Statistical Failure Reduction

```powershell
rollout-delta reduce --artifact runs/stress/1-1 --strategy statistical-ddmin --max-rollouts 200 --min-trials 5 --max-trials 20 --confidence 0.95 --threshold 0.70 --output runs/search
rollout-delta replay --artifact runs/search/bundle --mode closed-loop
Get-Content runs/search/result.json
```

Read result.json before promoting a witness. The nested bundle is a captured search-seed failure if available. The proposed configuration is also saved as candidate.json. A seed witness alone carries no frequency guarantee.

For a candidate with k matching failures in n valid trials, estimate the rate as k/n. Statistical search retains a candidate when the lower bound reaches the threshold, rejects it when the upper bound falls below, and otherwise abstains. Missing prerequisites yield an invalid scenario. An execution error interrupts the search. The fixed method uses an exact binomial interval. Sequential testing corrects for all 16 planned looks per candidate with a Bonferroni allocation. Candidate selection is exploratory. Neither repeated subsampling on common seeds nor per-candidate intervals guarantee simultaneous coverage across an adaptive search.

The default 200-start budget reserves 60 for nominal, original and selected arms. Seed i in each arm is offset by 2^31 from the search sequence modulo 2^32. Each interval is pointwise. Confirmation requires the target failure to be retained in both stressed arms and rejected in the clean arm. Short budgets can leave no confirmation. A wall limit governs admission of a new episode. It cannot interrupt native simulator calls.

| Strategy | Search rule | Starts in the push pilot, including confirmation |
| --- | --- | ---: |
| hierarchical | Remove families, then individual factors | 64 |
| greedy | Restart after each deletion | 66 |
| ddmin | Subsets, complements and increasing granularity | 68 |
| magnitude | Try quarter, half and three-quarter scales before elimination | 74 |
| exhaustive | Enumerate by increasing cost until the first qualifying subset | 77 |
| interaction | Screen empty, singles and pairs before greedy fallback | 77 |
| random | Shuffle all subsets without replacement | 92 |
| repeated | Partition with five-draw empirical threshold | 100 |
| statistical-ddmin | Partition with corrected sequential decisions | 147 |
| fixed | Partition with fixed 20-draw decisions | 200 |

Single-draw strategies use the same confirmation protocol. Only completed exhaustive search certifies minimum cost under its finite oracle. Dependencies must appear before dependents. Order affects greedy solutions. Bounded grids permit nonmonotone behavior. Exhaustive and random subset materialization are for small cases.

## Comparing Policy Versions

```powershell
rollout-delta corpus add evidence/bench/reduced --corpus runs/corpus
rollout-delta corpus add evidence/bench/slow --corpus runs/corpus
rollout-delta corpus list --corpus runs/corpus --query timeout
rollout-delta corpus validate --corpus runs/corpus
rollout-delta regression run --reference configs/policies/reference.yaml --candidate configs/policies/candidate.yaml --corpus runs/corpus --gates configs/gates.yaml --output runs/comparison
rollout-delta regression report runs/comparison
```

Expect exit 1 for the intentional slow-controller regression. Case reports include matched raw rows, losses, recovered successes, exact McNemar p-values and conservative intervals for lost minus gained probability. Both discordance probabilities use exact bounds with a two-term correction. Equivalence requires both margins to clear. Latency increases are warnings. These are engineering settings, never safety standards. See the matched SmolVLA comparison below for distinct trained releases.

## Benchmark Methodology

```powershell
rollout-delta benchmark --config configs/experiments/stress.yaml --output runs/bench
rollout-delta report generate --experiment runs/bench
python scripts/audit.py
python -m pytest --cov=rollout_delta -q
ruff check src scripts tests
mypy src
```

The report command expects a complete CPU benchmark directory. The audit script checks the published evidence. Compare [protocol](research/experiment_protocol.md), [predeclared questions](research/research_questions.md), [hypotheses](research/hypotheses.yaml) and [raw summary](evidence/bench/summary.json). The CPU run includes two 64-start discovery methods, 640 matched factorial episodes, 220 delay-sweep episodes, 965 reduction trials and 80 regression episodes. Controls, saved examples and replays are separate. Do not pool these different workloads into one success rate.

## Experimental Results

**Scripted MuJoCo.** Five factors became two. The retained delay is 18 control steps, or 360 ms of simulated time, with velocity gain reduced 25%. Held-out timeouts were 0/20 clean, 20/20 full and 20/20 reduced. All ten methods found two factors. Fixed testing exhausted its budget. The statistical method showed no efficiency advantage here. Grid found 16 timeouts in 64 starts and random found 14. The paired additive contrast for delay and gain was +1.00 on 40 matched seeds. Its pointwise Hoeffding interval was approximately [0.14, 1.86]. Ten exploratory pairs were inspected.

![Measured push sweep, interactions and cost](evidence/bench/reduction.png)

**SmolVLA on LIBERO spatial.** First three suite tasks, initial state 0, seed 4, cap 220. Steps shown below include every applied policy control up to success or timeout.

| Task index | Clean | 45% darker | Darker, delayed and occluded |
| --- | ---: | ---: | ---: |
| 0 | success 74 | success 72 | timeout 220 |
| 1 | success 114 | success 106 | timeout 220 |
| 2 | success 92 | success 94 | timeout 220 |

The combined condition adds eight observation steps of delay and masks the left 35% of both images. Task 0 saw all eight subsets. Delay alone and occlusion alone each failed on seed 4. Darkening plus occlusion succeeded. The original three-factor timeout replayed exactly in both modes. On fresh seeds 5 and 6 the clean arm succeeded twice, full stress timed out twice, and delay alone timed out once. The selected case's exact 95% interval is approximately [0.013, 0.987]. **The two-seed pilot remains inconclusive.**

[All 15 search episodes](evidence/vla) · [Confirmation and replay](evidence/confirm) · [Regression results](evidence/bench/regression/report.json) · [Resource and replay plots](evidence/bench/execution.png)

### Upstream compatibility check

The first implementation and LeRobot wrapper agreed on task-0 success but stopped at 74 and 73 controls respectively. The first state matched and the first command differed. With contiguous image tensors before the camera flip, the new smolvla_contiguous configuration matched all 73 state observations, commands and applied actions exactly. Both configurations use identical weights. This is one matched trajectory using the upstream wrapper and observation utility, with a shared policy loader. It does not establish parity for every task or every release. Repeating the nine matched episodes with contiguous inputs preserved every terminal outcome. Clean successes took 73, 115 and 93 controls. Darkened successes took 72, 105 and 95. All combined cases timed out at 220. The earlier failure bundles and all figures above retain the original input layout. [Control](evidence/upstream) · [Layout test](evidence/layout) · [Paired repeat](evidence/matched).

### A Windows recording replayed on Linux

On the [Ubuntu runner](https://github.com/prathamsingh404/RolloutDelta/actions/runs/50965555982/job/157338214335), all 83 tests passed under Mesa and Xvfb. Replaying the archived Windows push failure there reproduced the timeout in 60 controls. Applied commands matched exactly. The first difference occurred at zero-based step 35. The maximum block displacement was 0.515 mm, rotation difference reached 0.00565 rad and the contact counts disagreed on eight steps. RolloutDelta reported `outcome_reproduced`. The [raw replay report](evidence/extension/linux_replay.json) shows the discrepancy. Same-platform tests still require exact replay of locally recorded controls and states. The [verification notes](VERIFICATION_REPORT.md) describe the first failed assertion and the separate portability check.

### Follow-up on two checkpoints

We locked the [transfer protocol](research/extension_protocol.md) before running new blocks. NumPy's default generator seeded with 74311 samples a spatial task from 0–2, an initialization index from 0–19 and a fresh 31-bit policy seed with replacement. Runs within a block share all three values and the initial simulator state after ten settling controls. A block is the sampling unit. Contiguous tensors align the camera contract with the upstream check above. We kept the original horizon and the 70% timeout threshold. An eight-control delay is 400 ms of **simulated** time. It delays images and proprioception together.

| Model and condition | Completed | Timed out | Median steps | Analysis |
| --- | ---: | ---: | ---: | --- |
| SmolVLA LIBERO, clean | 12/12 | 0/12 | 88.5 | Planned control |
| SmolVLA LIBERO, full stress | 0/12 | 12/12 | 220 | Planned original |
| SmolVLA LIBERO, delay alone | 0/12 | 12/12 | 220 | Planned selection |
| SmolVLA LIBERO Plus, clean | 12/12 | 0/12 | 93 | Planned comparison |
| SmolVLA LIBERO Plus, delay alone | 0/12 | 12/12 | 220 | Exploratory comparison |
| SmolVLA LIBERO, three Plus layouts | 3/3 | 0/3 | 77 | Separate scene check |
| SmolVLA LIBERO Plus, three Plus layouts | 3/3 | 0/3 | 73 | Separate scene check |

All 66 scheduled scenario records have valid trajectories. A session interruption left 11 reference and five candidate records on disk. Those records passed identity and digest checks before restart. The original in-flight calls did not leave completed outcomes. This table counts complete blocks, excluding incomplete attempts, the 22 short cost probes, playback and a separate deliberate process failure. Reported commits identify the Git HEAD at write time. Some long runs overlapped source development. The stored inputs, raw arrays, hashes and measured versions are the evidence for each row.

**Failure retention.** The exact two-sided 95% timeout interval is [0, 0.2646] for clean and [0.7354, 1] for both stressed reference arms. Bonferroni protection for all three yields [0, 0.3290] and [0.6710, 1]. This supports pointwise retention for a selected disturbance on this mixture. The simultaneous decision remains inconclusive. No additional samples were appended to change the decision.

**Policy comparison.** Both paired analyses have no discordant outcomes. The exact McNemar p-value is 1 by convention. The conservative interval for the difference in success probabilities is about −30.6 to +30.6 percentage points. Neither equivalence nor a winner is established. The second model uses its own normalizer and camera names. Its native 50-action execution setting was overridden to match ten actions per prediction. Comparing both native schedules would answer a different question.

**Physical checks.** The separate scorer reads MuJoCo body poses and bowl–plate contacts. It checks the 3 cm horizontal condition and relative height after each control. It agreed with the native goal on all 10,550 follow-up controls. The diagnostic lift threshold is 4 cm above the settled bowl height. Finger contact, contact with a different bowl and lowering after a lift are descriptive events. A verified grasp is a stronger claim. Only 9/12 full and reduced pairs matched at the diagnostic level.

![Measured events and the original removal path](evidence/extension/signals.png)

**Replay.** On block 00 with delay, open loop repeated physical state and termination while an image hash differed at zero-based step 30. Closed loop was exact. Removing delay changed the trajectory at step 1 and restored success at control 99. A separate movie verification also detected a camera discrepancy in its first run. The second render matched all source image hashes before encoding. The code retains both observations. Treat an encoded video as a visualization.

**Recovery.** The three-factor case resumed in a separate process at control boundary 37. It reconstructed hidden controller history from recorded commands, verified the prefix and restored integration state, three queued actions, RNG streams and model identity. All 220 states and controls compared exactly, including the 183-control continuation. A separate worker exited with code 47 during sampling. The scheduler recorded an infrastructure error, spent a second start and completed a clean task. No task failure was attributed to the crash.

[Quantitative summary](evidence/extension/summary.json) · [Recovery evidence](evidence/extension/history.json) · [Replays](evidence/extension/replay_transfer.json) · [Movie discrepancy](evidence/extension/movie_attempt1.json) · [Final frame checks](evidence/extension/replay.json) · [Systems data](evidence/extension/systems.json) · [Probe timings](evidence/extension/probes.json)


## Hardware Requirements

Python 3.11 and CPU suffice for the push benchmark. The tested GPU was an RTX 5050 Laptop with 8,151 MiB reported memory, driver 621.40, Ryzen 7 260 and about 23.3 GiB visible system RAM. In the 15-run VLA pilot the PyTorch peaks reached 1,271,506,432 allocated and 1,323,302,912 reserved bytes. Maximum end-of-episode process RSS was 3,695,226,880 bytes. CUDA context and rendering memory are outside those allocator figures. The first run includes startup. A 20 Hz simulation control setting does not imply real-time inference.

## Reproducibility

Use a **separate** environment for the optional Windows CUDA path. This downloads several GB. The Windows setup script copies MuJoCo's DLL into robosuite's expected folder and disables forced EGL in that environment's robosuite macros. Never point it at a shared environment. Decline the custom dataset prompt if it appears.

```powershell
uv venv .robot --python 3.11
uv pip install --python .robot torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .robot -c robot.lock -e ".[robot]"
$env:LIBERO_CONFIG_PATH = "$PWD\.libero"
$env:HF_HUB_DISABLE_XET = "1"
.\.robot\Scripts\python scripts/windows_robot.py
.\.robot\Scripts\python scripts/fetch.py
$env:HF_HUB_OFFLINE = "1"
.\.robot\Scripts\python scripts/pilot.py
.\.robot\Scripts\python scripts/check_pilot.py
.\.robot\Scripts\python scripts/vla.py runs/vla
.\.robot\Scripts\python scripts/confirm_vla.py runs/vla runs/confirm
.\.robot\Scripts\python scripts/upstream.py runs/upstream
.\.robot\Scripts\python scripts/layout.py runs/layout
.\.robot\Scripts\python scripts/matched.py runs/matched
python scripts/check_layout.py
.\.robot\Scripts\rollout-delta replay --artifact evidence/confirm/original --mode closed-loop
```

The [checkpoint](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d) is restored strictly from local safetensors. See scripts/fetch.py for processor and asset revisions. No checkpoint or simulator assets are committed. The recorded initializations, actions and image digests support verification without video.

### Inspect the new study without a GPU

Run these in the CPU environment at the repository root. The viewer is a self-contained HTML file. Open the checked-out copy in a browser. Pick a block, compare horizontal distance, bowl rise, finger contact or gripper command, then play or scrub the trajectory. Ended episodes show a dash. No tracking service or server is involved.

```powershell
python scripts/extension.py evidence/extension --verify
python scripts/viewer.py evidence/extension runs/trajectories.html
python scripts/warehouse.py runs/results.sqlite
python scripts/materialize.py evidence/extension runs/transfer
rollout-delta corpus validate --corpus runs/transfer
```

The first command checks scenario identities, SHA256, matched starts, geometric transitions and the stored statistical decisions. The [database schema](docs/TABLES.md) describes twelve tables. Materialization converts all twelve selected reference episodes to portable corpus entries. Their bundle creation metadata reflects the packaging environment. Each metadata record retains its originating block and recorded commit. Running `python scripts/signals.py` regenerates the published event chart and systems measurements locally.

### Recreate the GPU study

Complete the optional Windows setup through `scripts/fetch.py`. Read the [dependency report](docs/DEPENDENCIES.md) before running. The [second checkpoint](https://huggingface.co/lerobot/smolvla_libero_plus/tree/bb424c8a430f483a7e9aafb24a1a47f5c951eae5) is downloaded as data only. The two Plus data scripts read [pinned task definitions](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) and selected model directories from the [official asset archive](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/dd2bd61b7d9a6fef1abc52d606e983b41886a149). They require network access and HTTP range support. No upstream Python is fetched for execution.

```powershell
$robot = ".\.robot\Scripts\python.exe"
$env:LIBERO_CONFIG_PATH = "$PWD\.libero"
$env:HF_HOME = "$PWD\.hf"
& $robot scripts/fetch_plus.py
& $robot scripts/fetch_variants.py
& $robot scripts/plus_assets.py
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $robot scripts/layout_trials.py --check
& $robot scripts/blocks.py runs/blocks
& $robot scripts/blocks.py runs/candidate --candidate
& $robot scripts/layout_trials.py
& $robot scripts/stress_pair.py
& $robot scripts/profile_robot.py runs/probes.json
& $robot scripts/continuation.py runs/continuation
& $robot scripts/continuation.py runs/continuation --restore
& $robot scripts/replay_transfer.py runs/transfer runs/replay_transfer.json
& $robot scripts/movie.py runs runs/replay.mp4
```

Use `python scripts/device_sample.py` in a second CPU terminal during the GPU workload to sample whole-device power. Then run `python scripts/extension.py runs` to compute your own summary. Preserve the original evidence tree. Use a fresh directory for a new study. Repeating a block command in an existing run skips hash-matched records. The scene adapter uses native object layouts 1726–1728 and the original task-0 instruction under hf-libero. It does not replace the upstream Plus benchmark. A Plus scene fixes the initial state.

For the optional worker fault test, `& $robot scripts/gpu_recovery.py runs/recovery` intentionally exits its first child inside policy sampling and budgets one retry. Use a dedicated output directory. The output contains the failed attempt and successful replacement if recovery worked.

### Running bounded jobs

```powershell
rollout-delta discover --config configs/experiments/stress.yaml --workers 2 --jobs 4 --max-rollouts 6 --timeout 60 --retries 1 --output runs/pool
rollout-delta experiment verify --id runs/pool
```

The coordinator serializes local ownership with SQLite. This example leaves two spare starts for retries. The time limit includes process startup. Only one isolated worker may own a CUDA job in a queue. For interrupted reduction, repeat the original `reduce` command with the same options and `--resume`. SQLite stores each charged start before launching it. Completed trials reconstruct the deterministic search prefix. Interrupted starts and downtime consume budget. An ordinary completed bundle is never overwritten. Use `--groups` with a JSON object mapping factor names to group names for hierarchical reduction, and `--weights` with positive costs for a weighted objective.

### Hardware in the follow-up

The largest process-level CUDA allocator peaks were 1,278,196,224 bytes allocated and 2,474,639,360 reserved. The largest end-of-episode RSS was 3,714,183,168 bytes. A [120-second device sample](evidence/extension/device.csv) with 110 observations during overlapping work reached 4,831 MiB, averaged 60.0 W and integrated to approximately 2.00 Wh. This sample cannot be attributed to an individual model or extrapolated to the complete experiment. Episode timers include cold starts. The warm probes are separate from the rates in the table.


## Limitations

Two checkpoints of one policy family, three spatial tasks and a custom horizon constrain the interpretation. The selected timeout test cannot establish a causal mechanism or a physical safety boundary. Frame-level differences may occur even on one machine. The partial Plus adapter, local process isolation and prefix-based restart each cover a specific subset of operations. The dependency scan returned unresolved advisories. Read the [limitations](docs/LIMITATIONS.md), [dependency findings](docs/DEPENDENCIES.md) and [checkpoint ledger](docs/CHECKPOINTS.md).

## Related Work

The closest methodological overlap is [Valle et al. on flaky cyber-physical executions](https://arxiv.org/abs/2607.25695). See also [classical delta debugging](https://www.st.cs.uni-saarland.de/papers/tse2002/), [LIBERO-MOR](https://arxiv.org/abs/2611.28867), [LIBERO-Plus](https://arxiv.org/abs/2510.13626), [Gauntlet](https://github.com/mhussainahmad/gauntlet), [RoboGate's correction](https://www.robogate.io/paper) and [AllenAI's harness](https://github.com/allenai/vla-evaluation-harness). Prior work already covers important parts of this workflow. No first-of-kind claim is made. [Research register](research/README.md) · [Follow-up comparisons](research/extension_review.md).

## Roadmap

Requalify an updated robotics stack, run the same render checks on another machine and predeclare a wider task study with native replanning schedules and a primary uncertainty target. See the [integration proposal](research/contribution_opportunities.md).

## Contributing

Include the tested versions, a small reproducible case, the original logs and a negative test. Keep threshold changes separate from benchmark results. Follow [AGENTS.md](AGENTS.md). The CPU workflow intentionally avoids model downloads.

## Citation

Cite Pratham Singh, RolloutDelta, experimental software, version 0.1.0. Include the Git commit and scenario digest used in your results. No peer-reviewed publication is implied.

## License

[MIT](LICENSE) for the original project code. Third-party software, pretrained models and assets have their own terms. See [release notes](docs/RELEASE.md).

## Maintaining the evaluation

If you change the reducer, start with `python -m pytest tests/test_journal.py tests/test_replay.py -q`. A resumed reduction must recover the same scenario, terminal outcome and trial-specific evidence directory. Changing the journal pointer to a different trial should stop the run before the loader reads that bundle.

For the full local check, run `ruff format --check src scripts tests`, `ruff check src scripts tests`, `mypy src` and `python -m pytest -q`. The latest local run passed 86 tests, including three new journal integrity cases. The earlier 83-test count refers to the published experiment revision. Linux CI exports coverage XML alongside the test report. Windows exercises non-graphics paths.

[Dependency review](.github/workflows/dependencies.yml) runs on pull requests that change dependency declarations or the audit workflow. You can also launch it manually. The two study locks have known findings. Review the JSON output and [compatibility constraints](docs/DEPENDENCIES.md) before upgrading. See [SECURITY.md](SECURITY.md) for reporting instructions.

## Reading the replay controls

The latest local check passed 86 tests. A fresh nominal run returned TASK_SUCCESS. Closed-loop replay of `evidence/bench/reduced` reproduced TASK_TIMEOUT exactly at 60 steps, and reference-against-reference regression reported zero failures. These controls verify execution and replay. They do not increase the sample size of the transfer study.
