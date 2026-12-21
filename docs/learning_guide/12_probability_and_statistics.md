# probability and statistics

Follow [oracle.py](../../src/rollout_delta/oracle.py).

## How is failure estimated?
Count matching outcomes and divide by valid trials.

## Why abstain?
An interval spanning 0.7 leaves both decisions plausible.

## Why adjust repeated looks?
With 16 opportunities to stop, split the error allowance across those looks.

## Exercise
Compare the lower bounds for 2 of 2 and 20 of 20 at 95% confidence.

## Reading
Start with S025 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
