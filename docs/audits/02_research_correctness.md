# 02 | Statistical and research review
**High impact.** Calling the seed-4 singleton a robust failure would be selection bias. scripts/audit.py recomputes 1 timeout in 2 fresh attempts, with an exact interval spanning 0.70. Reported as inconclusive. No change of horizon or threshold after the result.

**High impact.** Monitoring a fixed-time interval repeatedly can invalidate coverage. oracle.py uses a predeclared finite-look allocation. tests/test_oracle.py sums binomial mass outside every look at seven probabilities, including near-boundary and rare cases. This verifies examples of the union bound, not general validity under dependent samples. Per-candidate intervals are exploratory after adaptive selection. No family-wise inference across all arms or pairs.

**Medium impact.** Independent bit masks and multiple minimal subsets in test_search.py demonstrate where greedy can miss a smaller case. Exhaustive uses one seed. The 200-start ceiling does not equate search oracle strength. Statistics, hierarchy and interaction screening solve different subproblems. Report comparisons descriptively. See the source registry and literature review for existing stochastic work.

## Follow-up review, 22 December 2026

The pointwise and simultaneous calculations deliberately differ. No pooling with the old pilot or additional delay comparison. H1 has a scripted example and conditional transfer evidence. H2 lacks an efficiency win. H3 remains exploratory with unadjusted pair selection. See [verification](../../VERIFICATION_REPORT.md).
