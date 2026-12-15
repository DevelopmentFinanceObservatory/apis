# Does one transaction preserve warm reuse?

[APIs #880](https://github.com/DevelopmentFinanceObservatory/apis/pull/880) publishes an answer and its readings together. A failed write leaves the next read free to check the purge generation. A failed read still isolates previously cached results. The engine, CPU allowance, collection policy and deadlines are unchanged.

All 1,944 measured responses, including 648 streams, matched their offline references. Each cell pools three rounds of 36 questions and shows **recorded model calls / mean body time in ms**. Reset clears local caches and retains durable entries.

| Clients | Phase | Off | Before | After |
| --- | --- | ---: | ---: | ---: |
| 1 | First | 690 / 2,092 | 691 / 2,169 | 690 / 2,089 |
| 1 | Warm | 0 / 35 | 5 / 59 | 0 / 70 |
| 1 | Reset | 690 / 2,920 | 188 / 986 | 185 / 827 |
| 6 | First | 690 / 14,280 | 695 / 13,883 | 691 / 13,303 |
| 6 | Warm | 0 / 303 | 271 / 3,464 | 113 / 1,269 |
| 6 | Reset | 690 / 12,175 | 535 / 9,080 | 498 / 8,229 |

Six-client warm reads saw 13 faults after the change versus 25 before. Warm p95 fell from 15,634 to 8,441 ms, still above 1,189 ms off. First-pass write faults rose from 50 to 66 while reset write faults fell from 25 to 12. Backoff skipped 21 first-pass reads before and none after. The number of opportunities to write changed. Batching did not eliminate contention. The strongest benefit was serial reuse after reset, saving 505 of 690 calls.

These are repeated cases under local CPU contention with recorded provider replies. The bank replay overlapped part of the trial. Use comparisons within this trial. Elapsed times vary substantially across rounds and cannot predict deployed latency.

## Reproduce

Run `python score.py` here to check the workload, CPU assignment, memory and counts in the saved results. For a fresh run, use the [one-CPU setup](../README.md#reproduce) including the profile patch. Set W to a scratch directory with that patched harness under footprint, the API tree at `5820a8ea0` under oldapp and `8f55d0088` under proposed. Export W, B, IMAGE and an empty LOGS directory. Run `bash rounds.sh` from this directory. Copy each thread.out as in the parent instructions using the labels off, old and new. The off arm uses proposed. Both enabled arms use the ordinary engine. Each arm rotates through the three CPU assignments.
