# robot dynamics

Follow [push.py](../../src/rollout_delta/push.py).

## Why can identical commands move different loads differently?
Force changes momentum, and acceleration depends on mass.

## Where does friction enter?
The block geom changes its sliding coefficient while the ground stays fixed.

## Does more friction always cause failure?
No. Contact and closed-loop feedback can compensate.

## Exercise
Increase mass by a fraction of 0.5 and measure the final displacement at a fixed step.

## Reading
Start with S029 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
