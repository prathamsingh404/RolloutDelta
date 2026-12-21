# robot learning

Follow [robot.py](../../src/rollout_delta/robot.py).

## What is a policy?
A mapping from observation history to actions, possibly stochastic.

## How does reward differ from our verdict?
Reward can shape learning. Here the environment predicate determines completion.

## Why avoid model training?
Holding weights fixed isolates evaluation conditions and limits resource use.

## Exercise
Identify inputs and outputs in prepare and trace one call to select_action.

## Reading
Start with S024 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
