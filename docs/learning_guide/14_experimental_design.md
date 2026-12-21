# experimental design

Follow [diagnose.py](../../src/rollout_delta/diagnose.py).

## Why pair seeds?
Positive covariance can reduce the variance of a difference by twice that covariance.

## What is interaction?
Joint failure minus both single rates plus the clean rate. The push estimate is one for delay and gain.

## Why can severity be nonmonotone?
A change can shift feedback timing or visual inputs in a compensating direction.

## Exercise
Calculate the four matched probabilities from diagnostics.json.

## Reading
Start with S016 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
