# 51 technical questions with short answers

**1. What does the robot observe?** The servo reads block X before each control step. A camera can also render the scene.

**2. What counts as completion?** Crossing x = 0.22 m after starting below it.

**3. Why log contacts?** They help distinguish motion during contact from free sliding. Count alone cannot identify a collision.

**4. What is a coordinate frame?** A choice of axes and origin. World X need not point along camera X.

**5. How is orientation compared?** For unit quaternions use 2 acos(abs(dot(q,r))).

**6. Why the absolute value?** q and its negative encode the same rotation.

**7. Why can identical commands move different loads differently?** Force changes momentum, and acceleration depends on mass.

**8. Where does friction enter?** The block geom changes its sliding coefficient while the ground stays fixed.

**9. Does more friction always cause failure?** No. Contact and closed-loop feedback can compensate.

**10. What is feedback?** Each command responds to the sensed state. This servo uses four times the position error with saturation.

**11. How many physics steps per control?** 500 divided by 50 gives ten.

**12. What changes with delay?** Earlier measurements drive today's command or an earlier command reaches the plant.

**13. What is a policy?** A mapping from observation history to actions, possibly stochastic.

**14. How does reward differ from our verdict?** Reward can shape learning. Here the environment predicate determines completion.

**15. Why avoid model training?** Holding weights fixed isolates evaluation conditions and limits resource use.

**16. What is behavior cloning?** Fit actions to demonstrations, for example by minimizing average squared prediction error.

**17. Why can small errors accumulate?** The policy reaches states absent from demonstrations and then acts again.

**18. Why preserve normalization?** Changing the training scale changes the meaning of the predicted action.

**19. How does a VLA act?** The policy conditions on two camera views, state and words, then emits action sequences.

**20. Why eight state values?** Three for position, three for axis-angle and two for the gripper.

**21. Why forbid a target swap?** A different target needs a different success predicate.

**22. How does a chunk differ from one-step control?** The model predicts 50 actions and queues ten before replanning.

**23. How often is new information used?** At 20 Hz, ten controls span half a simulated second.

**24. Will a brief occlusion affect a queued command?** It may be gone by the next inference and leave that command unchanged.

**25. What advances simulation?** MuJoCo integrates equations of motion at 0.002 s here.

**26. Why store integration state?** Positions alone omit velocities and solver history.

**27. Does exact replay prove real safety?** Physical sensing, wear and contact properties may differ from the simulator.

**28. Why can nominal success coexist with failure under stress?** An input shift can move the policy outside familiar states.

**29. How strong is darkening?** A fractional change of -0.45 multiplies pixel values by 0.55 before rounding.

**30. Is illumination simulated?** This transformation occurs after rendering. It cannot reproduce a change in cast shadows.

**31. What is delta debugging?** Test smaller parts of a known failure and keep reductions that still fail.

**32. What is 1-minimal?** No single feasible deletion preserves failure. A different smaller subset can exist.

**33. Why can deterministic ddmin mislead?** A single unlucky draw can accept a weak case.

**34. How is failure estimated?** Count matching outcomes and divide by valid trials.

**35. Why abstain?** An interval spanning 0.7 leaves both decisions plausible.

**36. Why adjust repeated looks?** With 16 opportunities to stop, split the error allowance across those looks.

**37. Why is a seed insufficient?** It cannot replace assets, model weights, solver state or matching preprocessing.

**38. What does open loop test?** The recorded controls bypass policy inference and exercise the simulator.

**39. How is closed loop stricter?** Fresh policy outputs feed back into the next observation, so tiny differences can grow.

**40. Why pair seeds?** Positive covariance can reduce the variance of a difference by twice that covariance.

**41. What is interaction?** Joint failure minus both single rates plus the clean rate. The push estimate is one for delay and gain.

**42. Why can severity be nonmonotone?** A change can shift feedback timing or visual inputs in a compensating direction.

**43. What determines wall time?** Rendering, transfers, inference bursts, kernel execution and simulator work all contribute.

**44. How did it fit?** A single cached compact policy served episodes sequentially. Allocated peak during the pilot was about 1.18 GiB.

**45. Is reserved memory total GPU memory?** No. CUDA context, rendering and other processes may sit outside the allocator.

**46. Why separate errors from timeouts?** A failed renderer gives no policy outcome.

**47. What survives interruption?** SQLite stores remaining starts, status and attempts. Unfinished work can execute again.

**48. How would you add a policy?** Check action units, dimensions, preprocessing and predicate transitions before a matched comparison.

**49. Why is a non-significant change insufficient?** Equivalence requires the entire interval inside the agreed margins.

**50. What trade-off mattered?** Repetition provides stronger evidence but consumed 147 starts against greedy's 66 here.

**51. Which hypothesis lacked support?** H2. The compared methods each confirmed one case under the same cap.
