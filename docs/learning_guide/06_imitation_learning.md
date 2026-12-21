# imitation learning

Follow [robot.py](../../src/rollout_delta/robot.py).

## What is behavior cloning?
Fit actions to demonstrations, for example by minimizing average squared prediction error.

## Why can small errors accumulate?
The policy reaches states absent from demonstrations and then acts again.

## Why preserve normalization?
Changing the training scale changes the meaning of the predicted action.

## Exercise
Inspect both processor JSON files and find the seven output scales in safetensors.

## Reading
Start with S024 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
