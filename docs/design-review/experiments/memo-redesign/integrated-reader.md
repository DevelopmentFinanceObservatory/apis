# Step 1 · Integrated offline reader

**Updated decision, 15 December 2026.** The [owner chose pinned models](../../07-migration.md#14-decisions-for-the-owner). The synthetic provider transition below falls outside that contract. It does not establish a production failure. The 123 ms figure measures the extra wait for worker confirmation. The evidence below remains useful for comparing costs and identifying the untested live scope and stream behaviour.

**Original assessment under the previous requirement.** The worker can learn that a provider changed before PostgreSQL records the change. A second process can still accept the old answer in that interval. Keep the decision to serve an answer in the engine that owns the request, its release, and its pending observations. The [live gate](../../gates/step-1.md#third-comparison-and-shutdown) remains failed. Leave the memo off.

## What ran

The [earlier probe](process-isolation.md) used synthetic payloads. This experiment used stored Search answers, including an observations-enabled stream. The source tree at `bf34d25cd` matches the [#825 merge](https://github.com/DevelopmentFinanceObservatory/apis/tree/00a155db3c0b20c4fd458c08d8312581637846f8). We used the same recorded bank, a fixed graph token, Linux x86 emulation on an ARM Mac, PostgreSQL 18 with migration 1000, and no network. The worker and reader communicated over a local socket pair. Each had a separate CPU affinity and two warm database connections. The reader imported Search response code without building another index. Its peak resident memory during the main runs was about 425 MiB.

We captured the engine's actual memo scope once per option and transport combination on the frozen release. The reader built keys for each query, read both date variants and model revisions, and checked headers with `MemoRequest.load`. It grouped up to six compatible lookups already waiting on the same event-loop turn. The grouped statement ran under the store's existing shared purge lock. Hits used the real cache decoder, refreshed diagnostics, and serialised JSON or SSE. On a miss the worker compared its scope, keys, and model names before accepting the reader's empty result and generation. Worker backoff could skip the handoff. The ordinary engine still handled extraction, model calls, and publication.

The first version omitted `diagnostics.timed_out` on buffered hits. Three smoke-test responses and 25 responses in the first two repeat blocks differed. The corrected reader takes that field from the terminal event, as `resolve_async` does. We reran the comparison without changing the fixtures or comparator.

## What the timings mean

We used raw-text bank indices 12–47 for bursts and 48–83 for staggered arrivals, with every third request using SSE. Each block comprised six waves of six. The next wave started 25 ms after the previous wave drained. Within each wave arrivals were simultaneous or 25 ms apart. Each recorded model sample had 50 ms of added delay. Each arm started with empty answer, part, model, and extraction caches and a cleared memo table, then repeated the same cases. Local caches remained on in the durable-off control. Each split block started a fresh reader memo. The engine retained its state on repeat.

Each row covers 36 requests. Lookup p95 runs from the start of the timed memo read to the candidate decision. Arrival p95 starts at scheduled dispatch and includes scheduling. For #825 it includes the trip to the app and preparation before the lookup. The independent reader skips that work on hits. Lookup excludes backoff skips. Arrival includes them when the worker reports a decision. Hit completion includes restoration and serialisation. Elapsed seconds include checks and wave gaps. The two cohorts differ, so compare arms within a cohort. Nearest-rank p95 on 36 requests is the second slowest.

| Arrivals and arm | Pass | Hits / misses / skips | Lookup p95 ms | Arrival p95 ms | Hit completion p95 ms | Write faults | Model samples | Seconds |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst #825 | Cold | 0 / 30 / 6 | 6.84 | 20.91 | — | 3 | 203 | 16.84 |
| Burst #825 | Repeat | 19 / 17 / 0 | 15.91 | 29.44 | 51.38 | 1 | 38 | 5.03 |
| Burst grouped | Cold | 0 / 36 / 0 | 3.21 | 9.86 | — | 4 | 204 | 15.54 |
| Burst grouped | Repeat | 21 / 15 / 0 | 19.81 | 26.61 | 24.34 | 0 | 34 | 2.92 |
| Burst separate reads | Cold | 0 / 36 / 0 | 5.68 | 12.79 | — | 4 | 203 | 16.95 |
| Burst separate reads | Repeat | 24 / 12 / 0 | 21.47 | 28.03 | 29.59 | 0 | 0 | 0.40 |
| Staggered #825 | Cold | 0 / 24 / 12 | 37.45 | 63.19 | — | 6 | 210 | 15.35 |
| Staggered #825 | Repeat | 12 / 18 / 6 | 7.67 | 39.63 | 14.35 | 3 | 103 | 7.95 |
| Staggered reader | Cold | 0 / 36 / 0 | 1.75 | 7.09 | — | 7 | 208 | 16.81 |
| Staggered reader | Repeat | 20 / 16 / 0 | 3.13 | 8.48 | 12.92 | 0 | 27 | 2.32 |

The grouped burst arm made six groups of six per pass. All staggered reads ran alone. No timed foreground read faulted in these blocks. The worker accepted 30 of 36 cold miss snapshots in the grouped burst and 31 of 36 staggered. Reader coverage alone overstates worker participation. Write faults and backoff changed the available hits between passes. The durable-off control took 20.35 and 0.55 seconds for the burst passes and 16.65 and 0.95 seconds for staggered passes. Both repeats used zero model samples. This single-worker comparison cannot establish the value of sharing across instances.

All 216 corrected split responses matched, including 41 direct buffered and 24 direct streamed hits. A separate six-case stream block restored five actual hits on repeat, including the observations bundle. Buffered comparisons used bank status, degradation, and answer. Streams used the local-only response-through-done events, including trailing events. We ignored trace IDs, timings, model usage, and the extraction-skip indicator. Both paths collected the whole body. These checks exclude progressive delivery, early frames, optional place replay, and client disconnects. They do not replace strict bank parity.

## Does checking hits in the worker solve it?

For each arm we seeded 12 requests and then ran six staggered waves. Each wave mixed two repeats with four new requests. The 36 responses in each arm matched. Seed runs differed in write failures, so only four request and transport pairs produced hits in all three durable arms.

| Arm | Model samples | Seconds | Full completion p95 ms |
| --- | ---: | ---: | ---: |
| Local only | 139 | 11.67 | 2,934 |
| #825 | 159 | 14.82 | 3,965 |
| Direct reader | 139 | 11.49 | 3,455 |
| Reader with fresh worker lookup on candidate hits | 152 | 13.74 | 3,621 |

The direct reader saw eight hits and 28 misses. Its lookup p95 was 2.35 ms and arrival p95 was 7.67 ms. The worker reported three write faults. The confirmation arm found seven candidates. The worker reported five hits, and backoff prevented two checks. For the five hits, dispatch through the worker's second lookup added 4.46 to 122.59 ms. For the four common hits, full completion ranged from 14 to 39 ms on #825, 5 to 11 ms on the direct reader, and 17 to 188 ms with confirmation. The small sample shows how waiting can return. It cannot estimate production latency or savings. Confirmation still passed miss snapshots to the worker.

## The correctness test that ruled out the design

We took an actual answer from the worker and used two independent instances of the production memo state machine against the same grouped PostgreSQL read. Recorded replies carry no live provider version. We injected revisions through `note_model`, with the payload unchanged so only metadata determined eligibility.

1. Publish under v1. Both readers accept the answer.
2. On another question, let the worker's memo observe v2 and stop before publishing the observation. SQL still holds v1. The reader sharing the observer's state rejects the old entry. The independent reader accepts it from the very same snapshot.
3. Commit v2. SQL still has one answer row. Both readers miss. Publish under v2 and both hit.

The test isolates a difference in process-local knowledge. Faster SQL cannot close the interval before the observation is written. In a separate check, changing the supplied graph token produced a miss while the old profile still hit. A frozen profile cannot detect a live graph change, day boundary, or query-dependent binder selection. This experiment did not exercise a live release switch.

Both grouped reads failed closed to the memo while an exclusive purge held an uncommitted delete and sequence increment. An actual question purge removed three rows. Retrying publication with the previous generation left zero answer rows. Expiry produced two misses. Cancelling one waiter before SQL dispatch left its sibling able to hit. These are targeted checks. They do not prove safety of a delayed miss handoff, bounded batch bytes, or cancellation during database I/O.

The initial invalidation harness had an assertion error, and a later setup write fault prevented seeding. We required a successful seed, checked SQL at each transition, and kept the original deadlines. Two completed runs reproduced the unsafe read with identical results.

## Reading the evidence

[Per-request results](reader-results.csv) cover the final comparison blocks. The index is the position among raw-text cases in bank order. The file contains no query text or answer bodies. For the main runs, the first digit selects burst (0) or staggered (1), and the last digit selects cold (0) or repeat (1). The `fixed` blocks use the corrected reader with grouping enabled (`True`) or disabled (`False`). The `run` blocks are the local-only and #825 controls. The `obs` blocks cover the six extra stream cases. The `seed` blocks populate the mixed runs (`mix`).

Times are milliseconds. `arrival` ends at the memo decision, and `wall` ends at full body collection. `bytes` counts directly restored payload bytes. `verified` means the worker consumed the forwarded miss snapshot. In the confirmation arm, `candidate` marks a reader hit sent to the worker, `engine` is the worker lookup outcome, and `decision` ends at the worker's report. A blank write field means no fault was reported. It cannot establish that the worker wrote an answer.

## Original decision under the previous requirement

Keep the scope, provider state, cache admission, and final response together. Do not deploy the independent reader, add a second database read to every hit, or tune a deadline to make the experiment pass. If performance work resumes, test isolating CPU-heavy computation behind the existing engine boundary. The primary check is whether that lets the original event loop resume promptly under mixed load while preserving the original decisions on every hit and miss. Include write faults and the local-only control. The original 20 ms and revised 30 ms thresholds remain unproven on a safe candidate.
