# Consultation

Verdict: REVISE. Taken:

1. Added E9 (freshness without upstream reads): the one-call data path needs the release to know which stored versions are stale.
2. E2 moved to wave 2 and re-aimed: the writer is not the risk; the path from recorded upstream bytes to the frame is. Runs on E6's seams.
3. E1's criteria given numbers; "ids do not move between releases" replaced by an alias-table check on two fixture releases; fixtures stated as necessary, not sufficient.
4. E4 and E6 denominators fixed (consumer-read fields; three runs with varied hash seed and request digests).
5. E3 re-aimed at the GIL stall and the `pyarrow.csv` parse saving; consequence written down before running.
6. Trial deletion cut. E5 trimmed. Cold start moved to wave 1.

Asks for the owner recorded in plan.md: a registry definition export, and the release flip log with two consecutive manifests.
