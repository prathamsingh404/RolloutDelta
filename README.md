# RolloutDelta

Budget-aware failure reduction, replay and regression testing for simulated robot policies.

## Overview

A robot times out after the cameras get darker, part of each image is covered and observations arrive late. Which changes can you remove and still reproduce the timeout? How often does the smaller case work on new seeds?

**In the included SmolVLA experiment the answer changed with the seed.** The original failure replayed exactly. Eight steps of delay alone reproduced it on the search seed. On the two fresh seeds, that smaller case timed out once and succeeded once. That is too little evidence to certify a stable regression case.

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
| libero_spatial | smolvla, smolvla_contiguous | CUDA, LeRobot 0.4.4 and hf-libero 0.1.6. Tested task indices 0, 1, 2 at initialization 0. Others unqualified. |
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

The runner owns one environment at a time. The VLA loader caches a single model and resets its action queue. Search accepts an executor callable, so algorithm tests use known truth tables without loading a GPU. [API and data dictionary](docs/API.md) · [source](src/rollout_delta) · [design choices](docs/DECISIONS.md).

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

Open loop feeds recorded applied commands. Closed loop re-runs the controller. Counterfactual reconstructs the initial conditions with one named factor removed. On push the first two restore the MuJoCo integration vector. LIBERO rebuilds the episode from the pinned start file, index and settling sequence. It cannot resume from a middle frame.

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

Expect exit 1 for the intentional slow-controller regression. Case reports include matched raw rows, losses, recovered successes, exact McNemar p-values and conservative intervals for lost minus gained probability. Both discordance probabilities use exact bounds with a two-term correction. Equivalence requires both margins to clear. Latency increases are warnings. These are engineering settings, never safety standards. The existing VLA adapter has one revision, so distinct trained checkpoints have not been compared.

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

The combined condition adds eight observation steps of delay and masks the left 35% of both images. Task 0 saw all eight subsets. Delay alone and occlusion alone each failed on seed 4. Darkening plus occlusion succeeded. The original three-factor timeout replayed exactly in both modes. On fresh seeds 5 and 6 the clean arm succeeded twice, full stress timed out twice, and delay alone timed out once. The selected case's exact 95% interval is approximately [0.013, 0.987]. **VLA reduction remains inconclusive.**

[All 15 search episodes](evidence/vla) · [Confirmation and replay](evidence/confirm) · [Regression results](evidence/bench/regression/report.json) · [Resource and replay plots](evidence/bench/execution.png)

### Upstream compatibility check

The first implementation and LeRobot wrapper agreed on task-0 success but stopped at 74 and 73 controls respectively. The first state matched and the first command differed. With contiguous image tensors before the camera flip, the new smolvla_contiguous configuration matched all 73 state observations, commands and applied actions exactly. Both configurations use identical weights. This is one matched trajectory using the upstream wrapper and observation utility, with a shared policy loader. It does not establish parity for every task or every release. Repeating the nine matched episodes with contiguous inputs preserved every terminal outcome. Clean successes took 73, 115 and 93 controls. Darkened successes took 72, 105 and 95. All combined cases timed out at 220. The earlier failure bundles and all figures above retain the original input layout. [Control](evidence/upstream) · [Layout test](evidence/layout) · [Paired repeat](evidence/matched).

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

## Limitations

One model, three tasks and very few independent draws. No LIBERO-Plus adapter, arbitrary mid-episode recovery, physical hardware validation, semantic target changes, distributed scheduling, learned failure classifier or causal identification. The CPU push family is purpose-built. Its timings include concurrent GPU work on the same laptop. Checksums detect accidental changes and do not authenticate a maliciously rewritten bundle. See [limitations](docs/LIMITATIONS.md) and [checkpoint coverage](docs/CHECKPOINTS.md).

## Related Work

The closest methodological overlap is [Valle et al. on flaky cyber-physical executions](https://arxiv.org/abs/2607.25695). See also [classical delta debugging](https://www.st.cs.uni-saarland.de/papers/tse2002/), [LIBERO-MOR](https://arxiv.org/abs/2611.28867), [LIBERO-Plus](https://arxiv.org/abs/2510.13626), [Gauntlet](https://github.com/mhussainahmad/gauntlet), [RoboGate's correction](https://www.robogate.io/paper) and [AllenAI's harness](https://github.com/allenai/vla-evaluation-harness). Prior work already covers important parts of this workflow. No first-of-kind claim is made. [Research register](research/README.md).

## Roadmap

Expand fresh initializations before expanding models. Match the upstream horizon, qualify an additional checkpoint, measure uncertainty across tasks, and add a separate adapter for validated LIBERO-Plus tasks. See the [integration proposal](research/contribution_opportunities.md).

## Contributing

Include the tested versions, a small reproducible case, the original logs and a negative test. Keep threshold changes separate from benchmark results. Follow [AGENTS.md](AGENTS.md). The CPU workflow intentionally avoids model downloads.

## Citation

Cite Pratham Singh, RolloutDelta, experimental software, version 0.1.0. Include the Git commit and scenario digest used in your results. No peer-reviewed publication is implied.

## License

[MIT](LICENSE) for the original project code. Third-party software, pretrained models and assets have their own terms. See [release notes](docs/RELEASE.md).
