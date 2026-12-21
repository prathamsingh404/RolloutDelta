# physics simulation

Follow [push.py](../../src/rollout_delta/push.py).

## What advances simulation?
MuJoCo integrates equations of motion at 0.002 s here.

## Why store integration state?
Positions alone omit velocities and solver history.

## Does exact replay prove real safety?
Physical sensing, wear and contact properties may differ from the simulator.

## Exercise
Read snapshot and check the integration vector length against qpos length.

## Reading
Start with S029 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
