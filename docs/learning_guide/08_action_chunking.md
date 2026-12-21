# action chunking

Follow [robot.py](../../src/rollout_delta/robot.py).

## How does a chunk differ from one-step control?
The model predicts 50 actions and queues ten before replanning.

## How often is new information used?
At 20 Hz, ten controls span half a simulated second.

## Will a brief occlusion affect a queued command?
It may be gone by the next inference and leave that command unchanged.

## Exercise
Mark the replanning indices for the 74-step pilot. There are eight.

## Reading
Start with S024 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
