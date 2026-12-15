# Isolating PostgreSQL work inside one CPU

This is a diagnostic for [the fourth comparison](../../../../gates/step-1.md#fourth-comparison). No API or infrastructure change. The engine builds keys, validates headers and generations, selects local fallback, and renders answers. Only the PostgreSQL adapter crosses a socket pair. The child uses the existing two-worker AnswerMemo, a fresh two-connection pool and the same database migration. It has no graph, model or answer cache.

The parent assigns increasing IDs and permits two outstanding messages. A cancelled caller retains its slot until the child replies or exits. Deadlines use the same host monotonic clock. Writes carry the original publication deadline and generation. No retry occurs after an ambiguous commit. Cancellation during commit remains ambiguous. The 16 MiB frame bound is experimental. The child sees questions on writes and must remain inside the same trust boundary. Startup failure aborts this harness. There is no production supervisor or connector integration.

## Decision on 15 December 2026

**Do not ship this split.** Moving the PostgreSQL adapter into a separate process preserved the compared answers. It reduced the number of failed reads under pressure, but both stress orders still exceeded 30 ms and 20 ms. With little overlap the existing adapter was already below both limits and used the same number of model calls as the split. The added process does not earn its complexity here.

The candidate API source was `5d4a8ebdd`, the same tree as the restored `5820a8ea0`. The app ran as translated Linux amd64 on an ARM Mac using the installed dependency image `acc1ce3f4769`, with the candidate API and data-tools sources mounted. PostgreSQL 18 ran natively in a separate container. Two stress pairs reversed adapter order on logical CPUs 2 and 3. A low-overlap pair ran process first on CPU 1. Separate pairs and a discarded pilot shared the host, so compare against the disabled control within each arm and treat precise timing differences as provisional. We did not restart v2.

Each of the six arms produced 144 disabled and 144 enabled responses. All 1,728 comparisons passed, including 576 streams. The inputs were 36 public cases repeated in each phase. We confirmed the same signatures across adapters. The comparison excludes progress and incidental fields described above. No recorded case or assertion was changed. The [aggregate rows](results.csv) include both controls and timings by transport.

| Workload | Adapter | Timed / 144 | Lookup p95 ms | ≥20 / ≥30 ms | Hits | Faults / skips | Failed writes | Model calls | Calls on warm repeats |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low overlap | Threads | 144 | 5.181 | 0 / 0 | 46 | 0 / 0 | 0 | 521 | 0 |
| Low overlap | Process | 144 | 8.207 | 1 / 1 | 46 | 0 / 0 | 0 | 521 | 0 |
| Threads first | Threads | 105 | 163.490 | 59 / 40 | 8 | 17 / 39 | 30 | 766 | 109 |
| Threads first | Process | 122 | 102.670 | 75 / 46 | 21 | 5 / 22 | 22 | 642 | 36 |
| Process first | Process | 116 | 95.805 | 77 / 60 | 18 | 3 / 28 | 26 | 660 | 37 |
| Process first | Threads | 111 | 194.099 | 58 / 45 | 17 | 15 / 33 | 31 | 727 | 89 |

All disabled arms made 693 recorded model calls, zero on warm repeats. The split still made 36 or 37 calls on warm repeats under stress. Every stress phase had differences in work or coverage. The paired comparison cannot isolate a speedup for equal work. Under stress, the split also took 106 and 136 app CPU seconds versus 101 and 129 disabled respectively. Its full-request p95 was 12.12 and 14.12 seconds versus 10.07 and 13.58 disabled. The absolute figures depend on emulation, the workload and host contention.

The initial disabled blocks took 54–81 seconds. Initial socket ping eligibility could differ. Excluding the entire first enabled cold block as a sensitivity check still gave 123.021 and 89.256 ms p95 in the process arms, versus 139.458 and 141.951 in their threaded counterparts. The main table includes that block. The low-overlap control does not validate production traffic or replace the weekly gate.

PostgreSQL controls passed for all three pairs. They verified rejection of a delayed generation after an observed purge, suppression of a stale write, queue expiry, an explicit cancellation acknowledgement during a blocked write, absence of the cancelled row, recovery and fail-open behavior on child exit. They cannot distinguish every cause of rollback. No post-commit cancellation guarantee follows.

### Where time went

A separate instrumented process run on CPU 4 repeated the six-client schedule. All 288 response comparisons passed. Its [handoff trace](handoff.csv) has one row per enabled request. The 109 timed attempts included two faults. There were 35 untimed backoffs. Lookup p95 was 70.641 ms and 31 attempts took at least 30 ms.

For each first answer read, record monotonic time at entry to Remote.call. Record elapsed time at each boundary below using the same clock on both sides. The child returns its two timestamps as additional fields in its reply. The main table above used no extra timestamps. The normal memo timer includes key creation before Remote.call and validation or failure handling afterward.

| Boundary measured from adapter entry | Observations | Cumulative p95 ms |
| --- | ---: | ---: |
| Parent about to submit after waiting for a slot and encoding | 109 | 24.939 |
| Child decoded request and scheduled work | 109 | 31.002 |
| Child about to encode the result | 109 | 35.837 |
| Parent decoded reply | 109 | 47.229 |
| Awaiting caller resumed normally | 107 | 51.729 |

The child interval from dispatch to preparation of the response had p95 11.608 ms and maximum 19.021 ms. Of the 31 slow attempts, 13 already took at least 30 ms to reach response preparation. Another 11 crossed the limit by the time the parent decoded the reply. In seven the parent had decoded it within 30 ms of adapter entry. The final group also includes work outside the adapter. Do not subtract marginal percentiles or attribute the full gap to socket overhead. The two timed-out callers had no normal resume stamp.

**Next design constraint.** Moving just SQL still makes a hit wait for the busy engine. A separate ingress reader would have to own the complete decision and serve a hit without consulting that engine. Before building it, show that it can verify the live release, mixer, clock, pins, options and purge state with one authoritative source, within the same resource envelope. The [earlier integrated reader](../../integrated-reader.md) used captured scope on a fixed release. Reusing that shortcut in production could return stale data. Keep the setting off.

### Reproduction notes

The initial disabled replay exposed the dependency image's build label in diagnostics. We matched the recorded label in the environment. The final comparisons retained every assertion. An edit to the launcher during execution broke its final reporting command after the three pairs had produced complete outputs. We ran the final report directly against those saved outputs, requiring sixteen completed batches per arm and cross-arm signature equality. Each pair's independent database controls had passed.

A fresh end-to-end run of the final launcher with one client and six cases completed all 96 comparisons and failure controls. Lookup p95 was 3.660 ms with threads and 4.245 ms with the process. Neither adapter had faults or backoffs in that run.

## Run locally

From the APIs source tree at `5820a8ea0`, set `B` to the absolute path of a verified full offline bank with warmed ResolveKit data, and `IMAGE` to a local linux/amd64 image with the matching engine and eval dependencies. Preload PostgreSQL 18. Point `EXPERIMENT` to this directory in the design checkout.

```sh
export B IMAGE
bash "$EXPERIMENT/run.sh"
ORDER="process thread" bash "$EXPERIMENT/run.sh"
ORDER="process thread" CLIENTS=2 bash "$EXPERIMENT/run.sh"
```

Each arm starts its own empty disposable PostgreSQL container without TCP and mounts its Unix socket into each app. It disables container networking. The app runs as container root for the installed SQLite resolver packs. Source, corpus and bank are read-only. A scratch copy holds the resolver cache. The image's build label is set to the bank's original `unknown` in both arms. Within each pair one app container runs at a time. Both processes share one logical CPU (selected by CPU, default 0) and a 4 GiB limit in the split arm. PostgreSQL runs outside that limit. The replay rejects either arm if the pool requires more than the two warm connections. This check covers steady use only. The child must exit cleanly after the run. CPU seconds use the app cgroup and include the child. The benchmark excludes process startup and uses a local Unix socket. It does not reproduce Cloud SQL, Cloud Run scheduling or real arrival times.

The [paired replay](../README.md) supplies the case selection, transport checks, pinned inputs and simulated 50 ms model delay. Each half reverses the order of disabled and enabled requests. Each arm runs cold, immediate repeats, a reset of local caches, then a different graph token. A fresh synthetic graph generation separates the arms. The disabled control in the process run retains an idle child. We compare every canonical response with its own disabled cold result and the corresponding result in the other arm. Buffered answers must also match the bank. Streams include the response and trailing events, excluding progress and ephemeral diagnostics as in the paired replay.

Count all timed lookup faults toward p95. Report untimed backoffs, hits, extra warm model calls and end-to-end timings separately. Treat a faster result obtained by skipping work as inconclusive. The replay rejects an unexpected child exit or a replacement connection. Connection creation precedes bank startup for the thread and follows startup in the child. Both pools use the ordinary 60-second idle validation check. Inspect the duration of the first disabled block before interpreting cold reads.

The two-client schedule starts the first two requests of each half 25 ms apart, then drains before each remaining request. Only low and middle token cases enter the overlapping pairs. It approximates the week’s low overlap with two potential overlaps per 36 requests. It does not sample the original intervals, routing or traffic mix.

The control checks exercise purge ordering, a delayed generation, queue expiry, cancellation and child loss. They do not prove cancellation after commit or quantify the value of real repeat traffic.
