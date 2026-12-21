# codebase walkthrough

Follow [regression.py](../../src/rollout_delta/regression.py).

## Why is a non-significant change insufficient?
Equivalence requires the entire interval inside the agreed margins.

## What trade-off mattered?
Repetition provides stronger evidence but consumed 147 starts against greedy's 66 here.

## Which hypothesis lacked support?
H2. The compared methods each confirmed one case under the same cap.

## Exercise
Trace a case from Scenario through execute, write, read, reduce_case and regression. Explain the denominator at each stage.

## Reading
Start with S015 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
