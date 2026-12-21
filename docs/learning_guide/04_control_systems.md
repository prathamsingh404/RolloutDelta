# control systems

Follow [push.py](../../src/rollout_delta/push.py).

## What is feedback?
Each command responds to the sensed state. This servo uses four times the position error with saturation.

## How many physics steps per control?
500 divided by 50 gives ten.

## What changes with delay?
Earlier measurements drive today's command or an earlier command reaches the plant.

## Exercise
Use action_delay 18 and inspect the first nonzero applied input.

## Reading
Start with S006 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
