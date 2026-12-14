# Step 1 · Local contention experiments

**14 December 2026. Keep the memo off.** Grouping three writes helped typical reads when writes went first. It did not reliably bring the slowest reads below 30 ms. Even with payload writes removed, the full engine could miss the deadline. The [live result](../../gates/step-1.md#third-comparison-and-shutdown) stands.

## What we ran

The source was [the #825 tree](https://github.com/DevelopmentFinanceObservatory/apis/tree/00a155db3c0b20c4fd458c08d8312581637846f8), verified identical to the checkout at `bf34d25cd`. The timing probes ran outside the application tree on macOS, with Python 3.12, uvloop, pg8000 and local PostgreSQL 16.15 over a private Unix socket. Each database had the memo migration. The adapter used its two workers and a two-connection warm pool. No cloud or live provider calls.

A separate adapter-only control read 240 guaranteed misses and 240 seeded 32 KiB hits per concurrency level, first at 1, 2 and 6 clients and then in reverse. An initial run aborted on a server statement timeout. After counting those failures explicitly, 2,880 reads completed without faults. At six clients the four block p95s ranged from 10.958 to 22.235 ms. These homogeneous blocks had no concurrent publications or model checks. They cannot represent the application workload.

**The host was busy.** During the first engine replay the one-minute system load average reached 95. Separate synthetic tests overlapped part of that replay. These are stress diagnostics. Absolute times and differences between sequential runs cannot predict v2 performance.

## Does grouping writes free the next read?

The first stress test always put writers first. It ran 720 reads per arm after warmup. Three separate writes gave 25.882 ms median and 105.177 ms p95. One transaction with one version check gave 16.336 and 104.147 ms. Read-only gave 8.404 and 83.485 ms. This justified testing submission order, commit outcomes and model checks separately.

The second test used a fresh database. Each burst submitted six reads to the real adapter, one seeded 32 KiB hit and five guaranteed misses. Each publication used fresh keys for one 32 KiB answer and two 2 KiB readings. Two synthetic provider revisions stayed fixed. All writes in a burst shared a 100 ms deadline. The split arm used sibling cancellation on failure. The grouped arms ran the same three insert operations in one transaction. One repeated the version checks for every row, the other kept the first row's locks through commit. The probes called the adapter directly, bypassing engine serialization, memo validation and answer restoration.

After one warmup round, each of 12 rounds shuffled eight blocks with seed 825. Each block contained five bursts. Each row below therefore includes 360 reads and, where applicable, 60 attempted publications. Percentiles use nearest rank including read faults. A complete publication means all three rows were present after draining workers. Even a late commit counts as present.

| Submitted first | Publication | Read median ms | Read p95 ms | Reads ≥30 ms | Read faults | Complete publications |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Control A | None | 7.742 | 44.059 | 46 | 0 | — |
| Writes | Separate | 23.573 | 103.068 | 148 | 28 | 59 |
| Writes | Grouped, three checks | 18.454 | 75.206 | 124 | 5 | 59 |
| Writes | Grouped, one check | 14.184 | 90.953 | 102 | 13 | 60 |
| Control B | None | 10.660 | 64.585 | 68 | 9 | — |
| Reads | Separate | 9.818 | 47.849 | 44 | 2 | 55 |
| Reads | Grouped, three checks | 7.840 | 42.181 | 35 | 0 | 59 |
| Reads | Grouped, one check | 6.973 | 54.586 | 37 | 0 | 56 |

The two identical read-only controls differed by 20.526 ms at p95. Treat small differences cautiously. With separate writes, submitting reads first cut the number at or above 30 ms from 148 to 44. With writers first, grouping with one check brought it to 102. Four separate publications were partial across both orderings. Grouped publications left zero or three rows under these unique keys and fixed revisions. This says nothing about concurrent purges or conflicting writers. The observations share bursts and blocks. In 28 cases a worker finished after the next burst started, four across block types. The experiment cannot tell us how often these orderings occur on v2.

## Where the engine waited

The replay sent the first raw-text cases in bank order as buffered requests through the in-process ASGI client. It used recorded replies without artificial model delays, an empty table per arm, the bank's disabled local caches and disabled outage backoff, and the adapter's 100 ms budget. The no-write arm bypassed payload storage only. Publication preparation still ran. Recorded models supply no revision changes. This timing probe checked HTTP status and bank read errors. It did not compare answer bodies or measure streaming, savings or production hit rate.

| Clients | Payload writes | Requests | Read faults | Median ms | Read p95 ms | ≥20 ms | ≥30 ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | Yes | 240 | 106 | 89.768 | 352.441 | 222 | 208 |
| 6 | No | 240 | 86 | 65.656 | 331.002 | 201 | 174 |
| 1 | Yes | 120 | 0 | 3.881 | 17.229 | 5 | 0 |
| 2 | Yes | 120 | 0 | 9.026 | 55.102 | 36 | 22 |

All requests returned HTTP 200. Every timed read was a miss or fault. Both six-client arms consumed 1,620 recorded samples. Publication fault events fell from 50 to six. Even without payload storage the deadline applies to preparation. Looking at the first 120 lookup starts alone, the six-client p95s were 231.263 ms with writes and 259.593 ms without. The ordering changes with sample length.

The lookup clock includes the wait to resume on the API loop and header validation. It ends before answer restoration. We recorded monotonic timestamps at submission, worker start, lock call, candidate query, transaction completion and caller resumption. Worker elapsed time includes scheduling and driver time. It cannot be interpreted as server SQL time.

In the six-client runs, 9 of 134 successful misses with writes and 13 of 154 without writes crossed 30 ms even though the transaction wrapper had finished within 30 ms of lookup start. On 10 and 7 successful misses respectively, the gap from worker exit to coroutine resumption alone reached 30 ms. These counts can overlap. They exclude faults because a timeout can resume the caller before a worker finishes.

There is also time inside the worker. On 75 and 68 successful misses respectively, at least 30 ms elapsed from worker start to transaction wrapper exit. At two clients, 16 of 22 slow reads spent at least 30 ms inside the worker. None spent that long waiting to start or resume. The one- and two-client arms each used 741 recorded samples and saw two and eleven publication faults respectively. The local results show multiple sources of delay. The live comparison had no equivalent phase measurements.

## Decision

Do not ship grouped publication, add a cache or lower the service-wide concurrency limit from this evidence. The next useful comparison would keep host capacity fixed, alternate the arms and measure the same offered arrivals across one and several warm processes. Include caller queueing, useful stream output, throughput and cost. The [proposed value comparison](README.md#the-cheapest-discriminating-experiment) against existing local reuse is still open. No new deployment or gate pass follows from this work.
