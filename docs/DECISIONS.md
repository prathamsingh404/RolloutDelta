# Decisions
The episode executor owns the environment until its terminal state has been recorded. A context-free call returning arrays avoids serializing live render contexts. Reference feedback uses numeric position. RGB is an optional independent observation, so pixel changes cannot test this controller's vision. The VLA consumes pixels. Cache only the loaded VLA, reset its queue each episode and call unload after the batch. Avoid two concurrent CUDA models. Use static capabilities to reject unsupported combinations. Reduce the factors within a scenario, keeping task semantics, policy and horizon fixed. Separate inference evidence from deterministic action replay.

## Follow-up

Use spawn isolation when timeout or retry control is needed. Keep the default in-process path for a warm model. The coordinator rejects multiworker CUDA queues. During the research pass separately launched experiments sometimes overlapped. Results are valid for those recorded conditions but unsuitable for isolated throughput rankings.

Keep the forked Plus task data separate from executable dependencies. Both upstream projects import as libero. Register the six scene-specific objects against the installed environment, verify task and initialization bytes and record only numerical outputs. Preserve the canonical instruction for layout tests. This trades complete fork fidelity for an identifiable object-layout comparison.

Use a deterministic completed-trial prefix instead of serializing live reducer frames. Count interrupted starts. For the policy, reconstruct nonserializable controller state from recorded commands, reject any prefix differences and restore model-dependent numerical state only after checking scene and weight identity.
