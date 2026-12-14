# Step 1 · Process isolation and the value of shared answers

**14 December 2026 · Offline experiment on the [#825 source](https://github.com/DevelopmentFinanceObservatory/apis/tree/00a155db3c0b20c4fd458c08d8312581637846f8).** The [live gate](../../gates/step-1.md#third-comparison-and-shutdown) remains failed. The memo stays off.

**Recommendation.** Keep Postgres authoritative. The next design to test puts the memo lookup at the API entry point in a lightweight process that stays responsive while separate workers compute answers. Give the reader CPU headroom. It can share a snapshot among requests that are already waiting. This is a prototype result, with a specific unresolved problem. Six simultaneous reads measured 24.68 ms p95 inside the lookup but 37.17 ms from scheduled arrival. No tested configuration established a safe end-to-end pass.

## What sharing bought us

We ran two blocks of 24 distinct recorded text cases. For each block we cleared the answer, part, model and extraction caches, plus the shared table for the enabled arm. We split the cases evenly between two warm processes sharing one virtual CPU. We ran each case once, repeated it on its original process, then repeated it on the other process. The two blocks reversed which cache policy went first.

| Pass, 48 requests each | Local-only model samples | Memo-on model samples | Shared answer hits | Local-only elapsed | Memo-on elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold answer caches | 281 | 283 | 0 | 106.10 s | 110.84 s |
| Same process | 0 | 16 | 29 | 1.87 s | 10.49 s |
| Other process | 271 | 60 | 32 | 95.71 s | 38.18 s |

Local-only served all 48 same-process repeats from its response cache. The enabled arm checks Postgres before the local cache to obtain the current purge generation and model revisions. The crossover had two opportunities to populate the shared table. A separate set of 24 cases repeated immediately on the other worker after just one pass. Recorded model samples fell from 156 to 37 with 15 complete hits. There was no intervening same-worker repeat.

This establishes that shared reuse saves model work on these repeated questions. A sample is one call to the recorded model bank, including decision samples. It has no price attached. Neither test establishes how often production repeats cross processes or how much the service would save. Count incremental model usage, failed publications and instance time against the local-only baseline before enabling.

## Which change moved latency?

Two clients ran the same four blocks of 12 new cases. Each model sample waited 50 ms. One process handled both clients, or each of two processes handled one. The database ran on a third virtual CPU throughout. The shared-CPU pair alternated order across blocks. The two-CPU configurations ran later in reverse block order. Hardware load and warm state could change.

| App processes | Virtual CPUs available to Search | Timed p95 | Successful reads below 30 ms / 48 | Faults / skips | Requests with publication faults | Total elapsed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 84.47 ms | 29 | 0 / 10 | 8 | 101.28 s |
| 2 | 1 shared | 33.19 ms | 45 | 1 / 0 | 0 | 102.55 s |
| 1 | 2 | 32.38 ms | 37 | 0 / 8 | 5 | 72.28 s |
| 2 | 1 each | 13.45 ms | 48 | 0 / 0 | 0 | 43.17 s |

With one process per CPU, 47 of 48 reads also finished below 20 ms. The two-process arrangement duplicates the interpreter, indexes, caches, DB workers and pool. The result cannot distinguish these effects. Peak reported resident memory reached about 3.7 GiB per replay process including the evaluation bank. Do not assume both fit inside one 4 GiB instance.

## Why the first success needs a second check

In four bursts of six new questions on a single CPU, serial execution gave 13.20 ms p95 with zero publication faults. Starting all six together gave 26.56 ms and 12 publication-fault requests out of 24. Both passed the lookup target even though one lost many writes. The six lookups can start before any expensive engine work is running.

For the next four bursts we used 24 fresh questions, two processes on separate virtual CPUs and a longer 500 ms pause per recorded sample. Each process received three cases. We tested one or three active searches per process, then added two as a follow-up. Every arm began with empty answer caches. The calls were buffered.

| Active searches per process | Lookup p95 | Successful reads below 30 ms / 24 | Write faults | Estimated completion p95 with queue | Local-only completion p95 with queue |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.51 ms | 22 | 0 | 14.51–14.52 s | 15.24–15.27 s |
| 2 | 40.68 ms | 14 | 3 | 13.06–15.76 s | 10.72–13.74 s |
| 3 | 22.98 ms | 24 | 3 | 14.08–14.66 s | 12.84–13.63 s |

We modelled all six arrivals at the first worker's measured batch start. For one slot, the sum of request durations through each response gives a lower bound. Subtracting later work from the process finish gives an upper bound. With two slots the third request waits for the first completion. For fully concurrent requests the individual duration and process finish bound completion. Include the measured start offset between processes. These bounds cover simulated queueing inside the test, excluding external routing and dispatch.

Finally we kept the workers busy with two blocks of 18 further cases at the same 500 ms pacing. We reversed the order between blocks.

| Active per process | Lookup p95 | Successful reads below 30 ms / 36 | Faults / skips | Write faults | Elapsed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.39 ms | 34 | 0 / 2 | 3 | 74.39 s |
| 3 | 75.54 ms | 18 | 1 / 8 | 5 | 44.11 s |

One slot improved timed p95. It took 69% longer to finish and two skips left coverage at 94.4%. Three slots reversed the burst result once incoming requests overlapped ongoing work. Neither is a reliable setting for this workload.

## Can the reader stay responsive while Search is busy?

We ran an extra process alongside each active Search worker. It used the real memo key builder, two clock candidates, shared purge lock, provider check, header validation and its own pair of warm connections. The synthetic scope was ready before lookup. Each reader repeatedly used one 32 KiB hit payload and absent keys. Requests were due at five per second per reader on average. No engine request was redirected through the probe.

- One lightweight reader on a worker's CPU completed 360 scheduled reads during its workload. The mix was 90% misses. Lookup p95 was 22.47 ms and p95 from scheduled arrival was 28.26 ms. The 36 hits alone had lookup p95 of 32.32 ms.
- Two readers then alternated spaced arrivals with simultaneous groups of six on their respective workers' CPUs. Of 196 spaced reads during load, 194 finished the lookup below 30 ms, with p95 22.30 ms. Of 198 burst reads, 171 did, with p95 37.64 ms. Including scheduling raised those p95s to 29.30 and 45.65 ms. A host-wide scheduling delay outside the load window also produced deliveries over a second late.
- In a separate comparison, one lane used normal reads while the other combined candidates ready on the same event-loop turn into a single snapshot. The lanes exchanged roles. One in six requests was a hit. With readers sharing CPU with Search, 114 burst requests per arm measured 50.32 ms p95 with ordinary reads and 42.05 ms grouped. Scheduled delivery was 70.61 and 60.60 ms. Neither passed. Grouping adds cancellation and deadline coupling.

We repeated the comparison with both readers sharing one additional virtual CPU. For the 240 burst requests per arm, separate reads measured 37.87 ms and grouped reads 29.71 ms. Exactly 228 grouped reads (95%) beat 30 ms, but only 172 did so from scheduled arrival. P95 from scheduled arrival was 42.16 ms. This setup had a second reader submitting requests at the same time.

For the last test we replaced the two readers with one on that extra CPU at the same combined nominal rate of ten reads per second. It alternated separate and grouped queries, with one hit in six. Both Search workers stayed active for the first 95 seconds. During that common interval every scheduled probe produced the expected hit or miss.

| Arrivals | Query | Reads | Lookup p95 | Scheduled delivery p95 | Delivered under 30 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Spaced | Separate | 158 | 16.66 ms | 26.90 ms | 154 |
| Spaced | Grouped | 157 | 19.84 ms | 30.23 ms | 149 |
| Six together | Separate | 318 | 44.73 ms | 60.84 ms | 119 |
| Six together | Grouped | 318 | 24.68 ms | 37.17 ms | 282 |

Each burst arm had 53 groups and 53 hits. The grouped arm returned 307 of 318 within 30 ms of lookup start, but only 282 within 30 ms of scheduled arrival. Repeated reads within a burst share scheduling and database time. The background workload changed across experiments, so compare paired arms within the same experiment.

These are warmed synthetic lookup probes. The initial observation attempt timed out during setup. Subsequent runs warmed the adapter before seeding, with some warmup timeouts. Results above cover attempts dispatched during each corresponding worker's measured Search workload. The probes add executor and connection capacity, use stable revisions, and omit scope acquisition, answer restoration, client transport and handoff to the engine. A separate service called from a busy event loop can still suffer the original delay when the caller resumes.

## What the comparison can establish

The local Docker runtime used Linux x86 emulation on an ARM Mac, the archived source from `bf34d25cd` matching the #825 tree, and PostgreSQL 18 over a private Unix socket. The containers had no network. CPU affinity constrained where the processes could run without reserving host capacity. The app indexed the recorded release before timing. The graph stamp was fixed for that release. Recorded samples carry no live provider changes. The measured configurations used the existing two-worker adapter, two warm pool connections per process, 100 ms deadlines and normal outage backoff. The local-only arm detached the durable memo while retaining the same local cache types. Warm app state outside the answer layers persisted.

Timed p95 uses nearest rank including faults. Backoff skips count against coverage. Elapsed time sums the last process finish minus the first start in each block, including response checking. The experiments used different questions in successive stages. They exclude cold container startup, the Cloud SQL connector, live graph switches, actual provider timings, streams and unrelated routes.

The first warmup used the image's embedded build identifier and differed from the local reference. We repeated it with the original bank environment's build setting, leaving the fixtures unchanged. 1,136 buffered responses from 424 distinct recorded cases returned HTTP 200 and matched status, degradation flag and normalized answer. The comparison excluded trace ID and timing as in the bank, plus reported model usage and the extraction-skip indicator that vary with reuse. This does not replace the strict 645-case parity check.

## Proposed operating decision

Do not change the service-wide concurrency limit, add write batching or buy capacity on this evidence. Cross-process reuse is valuable in the replay. Restricting every search to one slot protects reads at a high throughput cost. A separate reader is worth pursuing only if it owns the initial response path. Moving SQL to another process while leaving the caller waiting on the same busy API loop retains the resumption problem.

1. Keep admission, authorization, deadlines and streaming ownership at the existing API boundary. Route only eligible text resolves through the reader. Preserve the existing disabled path. No new public service or external cache.
2. Build the scope from the same authoritative release, UTC clock, settings and revision inputs used by the engine. Pin it through handoff. If constructing that scope requires loading the full engine in the reader, or the compute worker cannot verify it, reject this design. Never fall back to stale local entries.
3. Start the lookup clock at arrival, including queueing. Use the existing single read when alone. For requests already waiting with a compatible provider set, evaluate up to six together under one shared purge lock followed by one fresh candidate snapshot. Preserve both clock variants and map rows by input position. Validate each header separately. Bound the group by bytes as well as count. No timer to fill a batch. No reuse across snapshots.
4. Serve a validated complete hit at the entry point. On a miss, hand the pinned scope to the engine under the same deadline. Keep extraction reads, revision observation and conditional publication in the engine. Recheck the generation and provider state before publication. Keep the existing agreement, expiry, cancellation and rollback requirements. Isolate cancelled waiters, and bound outstanding database work even when a caller leaves.
5. The remaining proof is an integrated offline path with real scope construction, handoff, answer restoration, streamed and buffered responses, and competing purges and revision changes. Test naturally staggered traffic as well as aligned bursts. Include delivery latency and throughput against local-only, all skips and costs. Reject the design if preserving correctness duplicates the engine, adds unacceptable infrastructure cost, or shifts the wait into admission.

The reader and grouped query here ran only in disposable probes. They handled synthetic keys alongside real engine requests. No application, deployment, rule or gate changed.
