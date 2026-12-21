# delta debugging

Follow [search.py](../../src/rollout_delta/search.py).

## What is delta debugging?
Test smaller parts of a known failure and keep reductions that still fail.

## What is 1-minimal?
No single feasible deletion preserves failure. A different smaller subset can exist.

## Why can deterministic ddmin mislead?
A single unlucky draw can accept a weak case.

## Exercise
Recreate the disjoint solutions in tests/test_search.py and reverse the order.

## Reading
Start with S026 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
