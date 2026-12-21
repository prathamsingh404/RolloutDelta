# robot kinematics

Follow [replay.py](../../src/rollout_delta/replay.py).

## What is a coordinate frame?
A choice of axes and origin. World X need not point along camera X.

## How is orientation compared?
For unit quaternions use 2 acos(abs(dot(q,r))).

## Why the absolute value?
q and its negative encode the same rotation.

## Exercise
Compare the angle of a quaternion with its negative, then reverse only its vector part.

## Reading
Start with S029 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
