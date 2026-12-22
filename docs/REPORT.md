# RolloutDelta | What survives a replay?

## A reproducible failure can still be a poor regression case

We evaluated an official SmolVLA policy on three simulated spatial manipulation tasks. All reached their goal under clean conditions. All timed out with combined image darkening, left-side masking and observation delay. The recorded task-0 timeout replayed exactly in both action playback and fresh policy execution. On two new policy seeds a smaller delay-only case retained the timeout once. That pilot is inconclusive. A separate 12-block transfer test retained all timeouts, clearing a pointwise threshold but missing a simultaneous one. In a separate scripted contact task ten strategies found two-factor failures under the same ceiling. Confidence-aware search did not improve the number of confirmed cases.

### Question and prior work

An aggregate rate can hide distinct trajectories. RolloutDelta asks whether a single failure can be packaged, reduced and tested on new draws with a fixed budget. Statistical debugging for stochastic cyber-physical systems already exists. Valle et al. compare failure clusters and characteristics. Our narrower oracle counts terminal categories. LIBERO-MOR motivates matched perturbations and RoboGate's correction motivates a transition check. Gauntlet overlaps with replay and regression. Source identifiers S001, S015, S016, S023, S026 and S028 in research/source_registry.csv give access depth. No novelty or safety claim follows.

### Execution boundary

We require an initially false goal and record a terminal predicate. Push uses a world-X slider and a 0.22 m threshold. LIBERO uses the native predicate after ten settling steps. The robot sees two 256-square images, eight state values and an instruction. Seven normalized controller inputs are clipped to [-1,1]. One model serves a batch. The queue is reset per episode. The 50-action chunk supplies ten executed controls before replanning. Images are hashed, so visual evidence can be compared but not reconstructed from the digest.

## Three matched spatial tasks

All spatial episodes use initialization index 0 and a 220-control cap. The horizon is shorter than LeRobot 0.4.4's 280-step spatial default. At seed 4 clean runs finished in 74, 114 and 92 steps. Multiplying pixel values by 0.55 yielded 72, 106 and 94. Adding an eight-step observation delay and a left mask over 35% of each image led to three timeouts. These six successes and three timeouts form the matched comparison. They are not nine independent draws from a task population.

### Subset search and confirmation

At task 0, all eight subsets were observed. Delay alone and masking alone each produced a timeout. Masking plus darkening succeeded at 104 steps. Removing changes can therefore have nonmonotone effects. The declared ordering selected delay among tied singletons. Repeating the original setup, open-loop replay and closed-loop replay all reproduced the original timeout. Both replay reports show zero discrepancy on their recorded comparison channels.

On fresh seeds 5 and 6 the clean task succeeded at steps 77 and 74. Full stress timed out twice. The selected delay succeeded at step 214 and timed out at step 220. The pointwise 95% exact interval for the selected timeout probability spans 0.013 to 0.987. Even the full case has a lower bound of only 0.158. Neither clears a 0.70 retention claim. This is an important distinction between reproducibility on a known seed and generalization.

### Compute and upstream control

On an RTX 5050 Laptop, PyTorch reported episode peaks of 1,271,506,432 allocated and 1,323,302,912 reserved bytes. The maximum sampled process RSS across the 15 main episodes was 3,695,226,880 bytes. Across their steps, median policy pipeline time was 15.5 ms and p95 was 892.5 ms. Median simulator timing was 41.9 ms. The pipeline includes queue hits, preprocessing and hashing. These are not isolated network latencies.

The LeRobot wrapper control succeeded at step 73. The original adapter took 74. The maximum command difference over 73 common steps was 0.12539. Changing the adapter to contiguous camera tensors matched all 73 upstream states, commands and applied actions exactly. Repeating the nine matched episodes with contiguous inputs preserved all terminal outcomes. Both paths share the checkpoint loader. Their absolute timing difference is not a controlled overhead measurement.

## Ten selectors on a scripted contact task

Push stress added 2 cm initial displacement, 25% more sliding friction, 20% more mass, 18 control steps of action delay and a 25% drop in velocity gain. Each method received at most 200 starts. Statistical search used 95% exact binomial bounds with the error allowance divided over 16 possible looks from 5 through 20 trials. Fixed testing used 20 draws. Shared search seeds reduce noise but invalidate a naive interpretation of selected intervals. The last 60 starts were reserved for three arms of 20 fresh paired seeds.

### Results

All methods retained two factors. The statistical selector used 147 starts and retained delay and gain. Greedy used 66, repeated ddmin 100 and hierarchical removal 64. Fixed testing consumed all 200 starts. The clean arm timed out 0/20 times, the original and selected arms 20/20 times. The exact intervals are [0,0.168] and [0.832,1]. Across 40 matched seeds the delay-gain contrast was +1.00, with a pointwise Hoeffding interval of [0.14,1.86]. No simultaneous claim is made across ten pairs.

![Measured robustness and reduction cost](../evidence/bench/reduction.png)

## Interpretation and reproduction

H1 has a positive example on push only. H2 did not gain an additional confirmed case under the common cap. H3 has a descriptive positive example in the scripted workload. These data cannot rank selectors across tasks. The CPU trial sets use overlapping seeds and compare different decision rules. The slow-controller fixture triggered one confirmed regression and one inconclusive comparison. It is a test of the gate, not evidence of a newly learned policy.

### Pilot limits and design of the follow-up

Fix the preprocessing contract before comparing models. Vary initial states independently of policy seeds. Preselect a larger task set and trial count, report confidence widths and preserve failures of the simulator separately. A broad timeout category can hide different mechanisms. Neither deletion nor temporal association proves causation. One GPU, one checkpoint, limited task selection, simulated contacts and a custom horizon limit generalization. Human and physical safety are outside this evaluation.

### Reproduction index

Use the README installation and benchmark commands. Run scripts/audit.py to check the published records. The raw GPU evidence is under evidence/vla and evidence/confirm. The CPU trace for each method is under evidence/bench. Regenerate figures with rollout-delta report generate --experiment evidence/bench. Consult the verification record for test scope and docs/LIMITATIONS.md for outstanding work.

![Recorded signals and observed decisions](../evidence/bench/execution.png)

## A fresh test of the eight-step delay

The original two-seed result remains inconclusive. For a separate transfer study we fixed contiguous camera tensors and drew twelve blocks with replacement. Each block samples one of three spatial tasks, one of its first twenty starts and a 31-bit policy seed. Starting simulator states matched across arms. We kept the 220-control horizon and timeout threshold of 0.70. The 400 ms delay applies to observations, including the proprioceptive state. Full stress also darkens and masks both cameras.

### Results and uncertainty

All twelve clean reference runs succeeded. All twelve full and all twelve delay-only runs timed out. The pointwise exact 95% lower bound for timeout under either stress was 0.735. The clean upper bound was 0.265. With the error budget split among three two-sided intervals, the lower bound drops to 0.671 and the clean upper bound rises to 0.329. The individual intervals clear the original gate. The simultaneous intervals leave it unresolved.

### Two checkpoints

We matched the executed action count at ten. The Plus release normally consumes fifty. Its twelve clean tasks all succeeded. Its exploratory delay runs all timed out. Both paired comparisons gave zero discordances, with a conservative 95% interval of -0.306 to 0.306 on the difference in success probability. A separate set of three LIBERO-Plus layouts succeeded with both models. Six trials cannot characterize a benchmark suite.

![Timeout intervals](../evidence/extension/trajectories.png)

## What changed before timeout?

We reconstructed the bowl-on-plate condition from the body positions and contact pairs. It agreed with the simulator predicate in all 10,550 recorded controls across the 66 follow-up episodes. The two reference stress conditions had identical terminal labels but agreed in only nine of twelve contact and lift descriptions. Finger contact with a bowl does not establish a secure grasp. The chart on the right follows one removal order on the original task and seed. Each step ending at 220 timed out. A shorter trajectory ended in success.

![Contact patterns and removal waterfall](../evidence/extension/signals.png)

### Replay and recovery

Open-loop playback of block 00 with delay reproduced physics and timeout. An image digest differed at zero-based step 30. Closed-loop replay was exact. Removing delay restored success in 99 controls. Re-rendering the movie matched all camera hashes on a second attempt. Thus even the same machine can exhibit visual variation. Separately, the three-factor case resumed exactly with three pending actions after a 37-command prefix. A forced exit in policy sampling cost one infrastructure attempt and the next process completed the clean task.

### Reproduction and scope

Use the README follow-up commands and the two tables of outcomes in evidence/extension. Single-device allocator peaks were 1,278,196,224 bytes allocated and 2,474,639,360 reserved across the 66 runs. The device trace includes other work. Match the full horizon, reset sequence, tensor layout and normalization before any comparisons. No real-robot validation, policy ranking or general failure-mechanism claim follows from these results.

