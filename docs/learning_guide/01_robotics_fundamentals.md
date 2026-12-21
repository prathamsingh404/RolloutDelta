# robotics fundamentals

Follow [push.py](../../src/rollout_delta/push.py).

## What does the robot observe?
The servo reads block X before each control step. A camera can also render the scene.

## What counts as completion?
Crossing x = 0.22 m after starting below it.

## Why log contacts?
They help distinguish motion during contact from free sliding. Count alone cannot identify a collision.

## Exercise
Inspect the last two positions in evidence/bench/nominal/trajectory.npz.

## Reading
Start with S029 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
