# software architecture

Follow [scheduler.py](../../src/rollout_delta/scheduler.py).

## Why separate errors from timeouts?
A failed renderer gives no policy outcome.

## What survives interruption?
SQLite stores remaining starts, status and attempts. Unfinished work can execute again.

## How would you add a policy?
Check action units, dimensions, preprocessing and predicate transitions before a matched comparison.

## Exercise
Trace the SystemExit test and predict the next attempt ID.

## Reading
Start with S002 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
