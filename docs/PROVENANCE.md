# Evidence map

* evidence/pilot is the first successful Windows qualification. The first implementation used a LeRobot wrapper for construction and read its underlying environment. The later batch directly constructs OffScreenRenderEnv to avoid a wrapper that retries reset internally.
* evidence/vla records 15 ordered scenarios in scripts/vla.py. Files 0 through 8 cover task by condition. 9 is delay plus mask, 10 delay, 11 mask, 12 darkening plus delay, 13 darkening plus mask and 14 a repeat of all three.
* evidence/confirm/original packages episode 2. selected packages episode 10. Both directories can be inspected using a CPU environment. The two replay reports use the original. Files 5-* and 6-* denote fresh policy seeds. Torch policy generation is stochastic. No claims about new object positions follow.
* evidence/upstream captures the installed LeRobot wrapper and upstream observation utility on clean task 0. Its published reset loader was bypassed to enforce weights-only loading. evidence/layout repeats that task with contiguous camera tensors. These comparisons are within one checkpoint. They do not isolate CUDA kernel-level causes.
* evidence/profile.json records short, intentionally truncated push episodes for elapsed-time measurement only. Each factor has four control and four treatment rows, alternating execution order. Both arms of visual pairs render. The lower latency sometimes seen for treatment reflects noise at this sample size.
* evidence/bench includes immutable original, reduced, nominal and slow bundles alongside the corpus and statistical traces. Do not normalize line endings in bundle members. Validate each directory after copying.

## Extension

The blocks directory holds reference clean, full and delay-only runs. Candidate holds the preplanned clean comparison. Stress_pair holds the exploratory delayed candidate. Layouts contains the six fixed-scene trials. Logs identify the Git HEAD at write time, which could advance during a batch. An interruption after 11 reference and five candidate records triggered digest-checked restart. No completion rate for the interrupted process calls is inferred. The device sample stopped at 110 readings. The supplied energy integral uses the observed window.

The continuation directory contains both numerical trajectories and the restoration checkpoint. The movie attempt files record a visual mismatch followed by a matched render. The 22 probes and 96 push timing rows have intentionally short horizons. Their outcomes do not enter primary estimates. Rebuild the twelve-entry transfer corpus using scripts/materialize.py. Repackaged metadata retains the original identity and recorded revision. Environment lock and bundle timestamp reflect the packaging process.
