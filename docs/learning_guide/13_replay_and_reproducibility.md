# replay and reproducibility

Follow [replay.py](../../src/rollout_delta/replay.py).

## Why is a seed insufficient?
It cannot replace assets, model weights, solver state or matching preprocessing.

## What does open loop test?
The recorded controls bypass policy inference and exercise the simulator.

## How is closed loop stricter?
Fresh policy outputs feed back into the next observation, so tiny differences can grow.

## Exercise
Inspect the first divergent step of the counterfactual in replays.json.

## Reading
Start with S029 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
