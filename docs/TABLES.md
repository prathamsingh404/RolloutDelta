# Querying recorded experiments

Run `python scripts/warehouse.py runs/results.sqlite` from the checkout. It creates a fresh local database, validates the extension inputs, checks foreign keys and prints the row counts. The underlying JSON and NPZ records remain authoritative. The index covers the extension block and layout data, three transfer replays, two checkpoint comparisons and the original ten CPU searches. It excludes cost probes, the fault injection and the earlier pilot. SQL scheduling databases are separate.

| Relation | Key and interpretation |
| --- | --- |
| experiments | Experiment ID and protocol file SHA256 |
| policies | Model revision, safetensors SHA256 and executed chunk length in steps |
| scenarios | Canonical configuration hash, policy revision and complete scenario JSON |
| perturbations | Scenario hash and zero-based order, kind, magnitude and unit |
| episodes | Relative record stem, experiment ID, scenario hash, terminal category, Hz and control count |
| episode_metrics | Episode stem, wall seconds, byte counters, mean replan pipeline milliseconds |
| failure_events | Episode stem and zero-based terminal step with outcome category and contact or lift description |
| artifact_manifests | Episode stem, relative NPZ path, NPZ digest and metadata digest |
| replay_attempts | Episode stem and mode, classification, zero-based first difference and duration in controls |
| reduction_candidates | Experiment ID, method and zero-based query index, stage, factor list and values in schema units |
| reduction_decisions | Same three keys, oracle verdict, hit count, valid sample count and cumulative starts |
| regression_comparisons | Experiment ID and arm, two policy revisions, pair count and paired report JSON |

```sql
SELECT episodes.outcome, diagnosis, count(*) AS n
FROM episodes LEFT JOIN failure_events ON episodes.id = failure_events.episode
GROUP BY episodes.outcome, diagnosis;

SELECT method, count(*) AS queries, max(used) AS charged
FROM reduction_decisions GROUP BY method ORDER BY charged;
```

`systems.json` reports JSON plus NPZ storage, simulator and policy pipeline p95 in ms, steps per episode wall second, and elapsed time outside step timers. That residual includes loading, resets, rendering setup, state capture and teardown. It cannot isolate logging cost. Two study processes sometimes shared the host. Adding their throughputs would misrepresent scheduling and concurrency.
