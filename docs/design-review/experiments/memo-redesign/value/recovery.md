# Recovering after a failed answer lookup

15 December 2026 · [Recovery change 25d0c51df](https://github.com/DevelopmentFinanceObservatory/apis/commit/25d0c51df032027c876bfd4a38b002482961c56c) · [APIs #860](https://github.com/DevelopmentFinanceObservatory/apis/pull/860) · [Earlier experiment](README.md)

When PostgreSQL recovers, the six-question comparison drops from 37 model requests to 19. All three complete answers survive locally. The three questions with only reusable readings still need the model. Keep the memo disabled while assessing the wider latency and fault results.

## What the change permits

A failed answer lookup already isolates its callers under a temporary key. Keep that isolation. Before resolving the question, record the last purge counter previously confirmed by this process, if any. Retain a complete, agreed answer under its ordinary local key with that counter. While the database is unavailable no lookup can select that key. A later successful lookup checks the counter and prefers a durable answer if one exists. A purge, graph change, different settings or new model pin changes the key. An older database snapshot arriving after a newer counter loses eligibility.

The answer never goes to PostgreSQL from the failed request. The local copy uses the existing byte and expiry limits. It cannot replace a live answer or a healthy flight. It takes only spare capacity and is first in line for eviction until a validated hit promotes it. A failure during a subsequent extraction read still abandons the original lease. No extra reads, retries or background writers were added.

## Controlled comparison

Run the [probe](probe.py) against the original pinned-model branch at e97a22522 and the recovery change. Use [the same setup](README.md#reproduce) and a new output file. Use only a disposable cluster. The purge arm advances its purge counter.

```sh
PYTHONHASHSEED=0 PYTHONPATH="$PWD/src" .venv/bin/python "$EXP/probe.py" \
  "$BANK" "$work/.s.PGSQL.56493" "$work/recovery.jsonl" 36 .05 recovery
```

The sample was fixed before the comparison. Indices 3, 0, 1, 10, 2 and 5 alternate complete answer and extraction-only cases, two per token third. Two are streams. Each scenario starts with empty local caches and a distinct graph token. A separate question primes the purge counter except in the unknown-counter control. Force the answer read to fail for all six questions, restore the store, wait for the one-second backoff to expire and send the same six questions again. Require a real database miss on each repeat and compare responses and trailing data. The cases check mechanism only.

| Recovery condition | Model calls before | Model calls after | Recorded token units before → after |
| --- | ---: | ---: | ---: |
| Same graph and purge counter | 37 | 19 | 77,036 → 38,490 |
| Local PostgreSQL purge between passes | 37 | 37 | 77,036 → 77,036 |
| Changed graph token | 37 | 37 | 77,036 → 77,036 |
| No prior confirmed counter | 37 | 37 | 77,036 → 77,036 |

All four failure passes on both trees required 37 calls each. Including the three priming requests per tree, the comparison covered 102 requests. The local database used migration 1000 and a two-worker adapter. No external graph or model calls ran.

## Stress and timing

An exploratory 576-request run on the initial recovery prototype matched all answers, including 192 streams. This run preceded the additional stale-snapshot, expiry, capacity and eviction checks. With six clients, lookup p95 was 18.23 ms over 128 timed attempts. One timed lookup faulted and 16 requests backed off. Six writes faulted. The apparent pass against 20 and 30 ms omits those untimed skips. Six-client completion p95 rose from 4,523 to 4,733 ms despite an improvement in mean completion from 1,433 to 1,109 ms. The two warm misses incurred 17 model calls. One followed a reading failure and one an answer backoff. Both belonged to extraction-only cases.

Timing varies substantially between passes. In a separate instrumented burst, one 219 ms read overlapped about 168 ms of full Python garbage collection. Other slow reads showed no such overlap. Some workers finished their database work in under two milliseconds and then waited over 130 ms for the application loop. Moving a role-population scan to an existing worker did not eliminate stalls, so the change was discarded. Collection policy, admission criteria and deadlines are unchanged.

### Six simultaneous requests

Select indices 11, 12, 13, 14, 0 and 3. This covers the earlier warm misses and includes controls. For each of three blocks, run the same six questions concurrently in a cold batch, a warm batch and a batch after resetting the local caches. Reverse the order of the enabled and disabled arms in the middle block. Repeat in fresh processes with each recorded model reply delayed by 50 or 450 ms. Use a fresh output name for every run. The two optional probe modes use their own JSONL formats.

```sh
for delay in .05 .45; do
  PYTHONHASHSEED=0 PYTHONPATH="$PWD/src" .venv/bin/python "$EXP/probe.py" \
    "$BANK" "$work/.s.PGSQL.56493" "$work/burst-$delay.jsonl" 36 "$delay" burst
done
```

Each row covers 54 requests per arm. Compute lookup p95 by nearest rank across all enabled timed reads, including failures. Compute completion p95 from the full request times in each arm. These selected, synchronised bursts cannot establish a typical production hit rate or p95.

| Delay per model reply | Calls off → on | Completion p95 off → on | Lookup p95 | Answer read faults |
| --- | ---: | ---: | ---: | ---: |
| 50 ms | 258 → 180 | 2,051 → 1,869 ms | 7.65 ms | 0 |
| 450 ms | 258 → 200 | 3,618 → 3,365 ms | 165.73 ms | 4 |
| 50 ms repeat | 258 → 180 | 2,167 → 1,829 ms | 9.20 ms | 0 |

In the final reset batch at 450 ms, four answer lookups and one extraction lookup took 165–166 ms. All five overlapped the same 161 ms generation-2 collection. The probe records collection intervals in the adjacent `.frames` file and monotonic read timestamps in each row. This is evidence of a shared process pause. Changing the model delay changes the alignment of work. It does not show that slower providers cause more collections. Measure the allocations responsible before changing the serving process. Keep the collector and timeout safeguards in place.


The observed failure path can be tested locally. A paid restart would be useful to measure the actual split between worker and application delay after the remaining local regressions are addressed. No cloud comparison, setting change, promotion or gate pass follows from this work.
