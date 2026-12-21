# robustness testing

Follow [disturb.py](../../src/rollout_delta/disturb.py).

## Why can nominal success coexist with failure under stress?
An input shift can move the policy outside familiar states.

## How strong is darkening?
A fractional change of -0.45 multiplies pixel values by 0.55 before rounding.

## Is illumination simulated?
This transformation occurs after rendering. It cannot reproduce a change in cast shadows.

## Exercise
Compare runs 11 and 13 in evidence/vla. Adding darkening coincided with success.

## Reading
Start with S017 in the [evidence register](../../research/source_registry.csv). For a research extension compare its assumptions with the stochastic CPS reduction paper S015 and the matched evaluation in S016.
