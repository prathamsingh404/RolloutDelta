# vision language action

Follow [robot.py](../../src/rollout_delta/robot.py).

## How does a VLA act?
The policy conditions on two camera views, state and words, then emits action sequences.

## Why eight state values?
Three for position, three for axis-angle and two for the gripper.

## Why forbid a target swap?
A different target needs a different success predicate.

## Exercise
Check a processed image against its 180 degree rotated raw input.

## Reading
Start with S018 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
