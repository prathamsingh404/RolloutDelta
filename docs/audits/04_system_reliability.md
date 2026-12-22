# 04 | Systems and recovery
**High impact.** An interrupted worker could leave artifacts on disk without a committed result. tests/test_faults.py uses a separate process, exits after real push execution, checks the RUNNING row, rolls back an attempted status update and injects a partial first directory. Verification rejects the incomplete run, recovery writes attempt two and validates it. Old evidence stays available. tests/test_queue.py also exercises cancellation, SystemExit and a simulated allocation failure. Only one scheduler process may own the database. We did not cut power during a disk flush.

**Medium impact.** Headless and missing-policy tests inject exceptions. Real driver setup failures are recorded separately. GPU unloading is explicit at batch end and OOM cleanup is best effort. No invalid episode counts as a task failure. Environments close on normal completion. Native crash recovery is at the job boundary.

**Integrity review.** Checked missing files, changed checksums, unsupported schema and simulator versions and missing reset metadata. A re-signed malicious archive remains outside this checksum model. No pickle is used in failure bundles. A pattern search over tracked history found no matching model/API tokens or private-key headers. This is not a complete security audit.

## Follow-up review, 22 December 2026

Separate-process continuation was exact from a nonempty action queue. A GPU child failed inside sampling and its replacement succeeded. Timeouts, incomplete trial charging and coordinator exclusion were tested. The initial movie check and another open-loop replay showed camera variation, preserved in the evidence. Dependency advisories remain open. See [verification](../../VERIFICATION_REPORT.md).
