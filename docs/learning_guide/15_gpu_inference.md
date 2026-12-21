# gpu inference

Follow [robot.py](../../src/rollout_delta/robot.py).

## What determines wall time?
Rendering, transfers, inference bursts, kernel execution and simulator work all contribute.

## How did it fit?
A single cached compact policy served episodes sequentially. Allocated peak during the pilot was about 1.18 GiB.

## Is reserved memory total GPU memory?
No. CUDA context, rendering and other processes may sit outside the allocator.

## Exercise
Compare median pipeline latency with the 95th percentile in scripts/check_pilot.py.

## Reading
Start with S024 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
