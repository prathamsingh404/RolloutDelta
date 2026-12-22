# Follow-up checkpoint on 22 December 2026

The original ledger below describes the first release. This table supersedes its status where new evidence exists. The [verification log](../VERIFICATION_REPORT.md) and [current limitations](LIMITATIONS.md) define the boundary.

| Gate | Follow-up decision | Executed evidence |
| --- | --- | --- |
| 00 | Local pass | CPU wheel, CUDA, real MuJoCo and offscreen rendering |
| 01 | Targeted review | [Twenty paper inspections and twelve descriptions](../research/extension_review.md), fifteen code interfaces, prior screens. Private products and founder histories remain partially observable |
| 02 | Pass | Legacy scenario identities, layout constraints, explicit processor hashes and zero controls |
| 03 | Pass for sampled starts | Recomputed 10,550 post-control predicates plus initial conditions, including three object layouts |
| 04 | Local pass | Two pinned SmolVLA checkpoints with their normalizers. Plus ran at matched replan 10 |
| 05 | Local pass | 96 CPU timing rows, 22 CUDA probes, three Plus layouts and 14 intervention tests |
| 06 | Conditional | 12/12 full and 12/12 selected timeouts clear pointwise bounds only. Three-arm decision inconclusive |
| 07 | Mixed | Full-state continuation exact, delay-only camera mismatch on a separate playback preserved |
| 08 | Scoped pass | Matched task starts, original and Plus models, native object data via a compatibility adapter |
| 09 | Local pass | CPU reproduction and locked transfer protocol, exploratory delay comparison separately identified |
| 10 | Functional pass | Controller regression and trained pair. Neither trained comparison resolves equivalence |
| 11 | Measured | Allocator, process memory, power sample and pipeline timing, with overlapping workloads |
| 12 | Experimental | Wheel verified. Dependency advisories, single-host qualification and lack of external review remain release risks |

## Engineering checklist evidence

The install, schema, simulator, pretrained model, nominal and disturbance criteria map to gates 00–05. The five reduction requirements map to 06 and the CPU repeat. The three replay requirements map to 07. Corpus and comparison map to 10. Trial, plot, resource and prior-work evidence map to 01, 09 and 11. Tests, installation, README, the five audit passes and learning guide map to 12. The audit passes are self-reviews. This ledger does not confer production approval.


## Historical pilot ledger

| Gate | Status | Evidence and scope |
| --- | --- | --- |
| [00](checkpoints/CP-00-environment.md) | local pass | Windows and Python, native CUDA, confirmed empty remote |
| [01](checkpoints/CP-01-research.md) | partial | Source register, title screen and hypotheses. Incomplete deep reading and commercial landscape |
| [02](checkpoints/CP-02-contracts.md) | pass | Validated configuration, ordered factors, structured episodes, synthetic truths |
| [03](checkpoints/CP-03-simulator.md) | pass | Goal crossing, contacts, renderer and integration vector |
| [04](checkpoints/CP-04-pretrained.md) | local pass | Official model, actual success in LIBERO |
| [05](checkpoints/CP-05-disturbance.md) | partial | Push and three-factor VLA episodes. No exhaustive per-intervention profiling |
| [06](checkpoints/CP-06-reduction-engine.md) | pass for reference | Exhaustive truth tables, 10 strategies and confirmation. Learned case inconclusive |
| [07](checkpoints/CP-07-replay-integrity.md) | local pass | Exact push and VLA replay and negative tests. No cross-host guarantee |
| [08](checkpoints/CP-08-policy-interoperability.md) | partial | One model release and one task family. No LIBERO-Plus qualification |
| [09](checkpoints/CP-09-experimental-validity.md) | pilot | Matched comparisons and raw records. No method ranking |
| [10](checkpoints/CP-10-regression.md) | local pass | Controller pair, CLI, JUnit. No distinct trained revisions |
| [11](checkpoints/CP-11-hardware.md) | partial | Allocator peaks, RSS snapshots and latency. No energy or allocator-independent peak |
| [12](checkpoints/CP-12-release.md) | prototype | Wheel built and installed, local audit only |

## Brief crosswalk
The input jumps from early prior-art research to §6.8. The later phase list governs the missing intervening design detail. The suggested tree was consolidated into modules in src/rollout_delta. Public interfaces are in API.md. §§1–5 and 7–8 map to research and the integrity rules in AGENTS.md. §§6.1–7 on prior art map to source_registry.csv and upstream_compatibility.md. §§6.8–11 map to search, reduce, oracle, bundle, replay, diagnose and regression. §§6.12–13 map to scheduler, doctor, robot and push. §§6.14–16 map to bench, report, evidence and tests. §§9–12 map to the package, CLI, TASKS and this ledger. §§13–19 map to audits, release checklist, README, REPORT, learning_guide and PROJECT_STATE.

## 24 release criteria
Local evidence supports installability, schemas, real simulation, pretrained execution, nominal measurements, controlled changes, exhaustive and greedy references, ddmin, abstaining oracle, budget caps, held-out trials, validated bundles, local replay, documented replay classes, controller regression, comparative trials, raw evidence and figures, hardware measurements, tests, clean installation, README, five review passes and learning guide. The broad literature and competitor requirement is partial. Scope qualifications above apply to every item. No aggregate compliance score.
