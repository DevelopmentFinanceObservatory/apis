# Direct answer experiment

**15 December 2026 · [One-CPU value comparison](gain/README.md).** The ordinary memo saved 74% of recorded model calls on serial repeats after local cache reset. It added 89 calls on warm bursts. The separate reader added 26 there. Keep the current CPU limit and leave the memo off pending reliability work. The gate remains failed.

**15 December 2026 · [Offline comparison at equal CPU capacity](capacity/README.md).** The existing engine measured 123.111 ms pooled lookup p95 on two CPUs. The separate reader measured 18.005 ms, or 29.814 ms including worker checks. One split run exceeded 30 ms including those checks. Write faults persisted. The live gate remains failed.

**15 December 2026 · [Offline CPU crossover](affinity/README.md).** Giving the reader another logical CPU brought busy lookup p95 to 13.773 and 15.800 ms. Including worker checks gave 21.700 and 20.432 ms. Write faults persisted. The memo remains off and the live gate is unchanged.

Offline diagnostic only. This asks how quickly a reader can serve an already eligible repeat while the engine is busy. The fixed bank cannot establish live freshness, real reuse rates or deployment readiness.

The [previous adapter experiment](../isolated/README.md) returned bytes to the engine. Here the reader owns request dispatch, header checks, response reconstruction and serialization. Only a fallback crosses into the engine. The control forwards every request over the same local socket. Both processes run in one container with one logical CPU and 4 GiB. Each has two warm PostgreSQL connections, including an idle reader pool in the control. The original deployed engine has only two total. PostgreSQL runs outside the app budget.

The engine runs 36 cases with the memo off to establish reference signatures, then seeds the first 18 using normal admission. The reader learns scope and day from those seeds. The first variant indexes by a digest of the complete input and transport. The second reuses a scope across questions with the same options and transport. A synthetic mixer generation changes through atomic file replacement and the reader checks that file before and after the database read. Within a generation the bank fixes release content, day, skills, options, provider pins and settings. There is no live publisher for this combined state. The registered scopes are a timing assumption. They do not prove a separate reader can safely track a deployment.

A completed real purge must lead to a miss. This does not test concurrent purge ordering. A generation swap is forced after a successful read and before the second stamp check. Both that request and a subsequent request must fall back to the engine. Routed requests and streams requiring dynamic place options bypass direct serving. This experiment compares normalized answers from the response through done, with the same exclusions as the [paired replay](../README.md). Progress before response, HTTP middleware, auth and socket delivery to a client are outside this experiment. The worker uses ASGI and the reader renders bytes in memory. A worker reply includes local IPC. Both paths compare the complete body in the reader after timing. Live stale-catalogue warnings, routing, cache bypass and place-option enrichment are outside the bank. Treat the two end-to-end times as diagnostic.

## Results on 15 December 2026

**Keep the memo off.** Direct serving protected repeats from model work. Neither pair cleared 30 ms across the busy block. All four arms matched their 90 normalized reference responses and passed the committed purge and synthetic rotation controls.

| Pair and arm | Quiet lookup p95, ms | Repeat lookup p95, ms | Busy lookup p95, ms (timed / 66) | Repeat hits / 48 | Recorded model calls on repeats | Busy write faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact control | 8.348 | 136.606 | 160.599 (57) | 45 | 17 | 4 |
| Exact reader | 7.300 | 25.434 | 64.207 (60) | 48 | 0 | 6 |
| Shape control | 9.988 | 133.165 | 186.526 (57) | 42 | 39 | 5 |
| Shape reader | 7.773 | 34.960 | 45.506 (66) | 48 | 0 | 4 |

The exact reader left new questions on the worker. Two of those answer lookups faulted and six backed off. The shape reader got 18 clean misses and offered all 18 to the worker. It accepted 12 and backed off on six. None performed a second answer read. The shape reader had 28 of 66 lookups at or above 20 ms and 13 at or above 30 ms. Its control had ten answer read faults and nine backoffs. Other memo operations still failed in the reader arm. The harness does not retain per-request extraction read outcomes.

The table measures answer lookups that attempt a database read. Worker validation still costs time even when it skips SQL. Adding each request's two timed sections (lookup plus worker_ms, treating missing worker time as zero) gives **57.721 ms** busy p95 for the shape reader. The longest worker timer on an accepted miss was 71.527 ms. This sum excludes the queue between processes. The shape reader took 114 recorded calls on new questions versus 112 for its control. No weekly savings estimate follows from these selected repeats.

Repeat body p95 was 61.360 ms for the exact reader and 96.583 ms for the shape reader. In the shape reader it was 70.814 ms for 36 JSON repeats and 295.154 ms for 12 streams from two cases (nearest rank gives the maximum). Scheduled repeat p95 was 153.139 and 139.518 ms respectively. All reader repeats dispatched with five new-question consumers outstanding. Only four exact control and six shape control repeats did so. Seven shape control repeats dispatched after all consumers finished. The comparison includes differences in backlog, including parity work before the next dispatch. It cannot establish a speedup at equal overlap. The pairs change registration, forwarding and CPU assignment together.

Before considering another deployment, measure scheduling delay separately from database time with fixed arrivals and a controlled CPU budget. A viable design also needs an authoritative scope at the reader and safe invalidation across processes.

## Reproduce

The design branch formats imports differently from the API tree. For byte-identical scripts, copy this directory and its sibling isolated directory into scratch space, then run `patch -p0 < imports.patch` once inside the copied direct directory. Use that copy below.

From API tree `5820a8ea0`, set B to the absolute path of the staged full offline bank, IMAGE to the local Linux amd64 engine and eval image, and EXP to this directory. Preload postgres:18. Use only a disposable local Docker environment. The runner mounts inputs read-only, uses container root for the resolver packs and disables container networking.

```sh
export B IMAGE
MODE=control bash "$EXP/run.sh"
MODE=direct bash "$EXP/run.sh"
python "$EXP/report.py" "$control_folder/thread.out" "$direct_folder/thread.out"
```

Use the result folders printed by the first two commands. Each run verifies eight pilot-selected repeat cases (indices 1, 3, 4, 7, 12, 14, 15, 17) are genuine durable hits, resets local caches before both measured blocks and cycles that set. A seed fault can be retried once before measurement with local state reset. The report checks both arm labels and the digest of the ordered requests and reference signatures. Five concurrent consumers resolve the other 18 cases. A sixth schedules 48 repeat requests 125 ms apart and issues them serially. Scheduled latency includes backlog. Check how many worker requests are still pending at dispatch. The report rejects unequal case sets. Neither the repeat mix nor the schedule represents weekly traffic.

## Two paired runs

The first pair uses the exact input registration above. The second pair (the default scripts here) registers by request shape and transport, blanking only the query for scope selection. It checks that all seeds with the same shape share a scope. The database keys still include the actual question. On a clean miss in the new-question block, the reader sends the ordered candidate keys and purge generation to the worker. The worker accepts this result at most once if its independently derived keys match. It rejects an older counter than it has already observed. It does not get a fresh counter from PostgreSQL on acceptance. Writes still check the live counter. The test deliberately disables this shortcut for the purge and rotation controls. It does not exercise a concurrent purge between processes, stale scope registration on hits or mismatched offers.

To reproduce the first pair, after the second pair finishes, run `patch -p0 < exact.patch` inside the copied direct folder. Point EXP at that copy and repeat the two commands. Each pair ran concurrently with CPU=5 for the first control and CPU=4 for the first reader, reversed for the second pair. The app ran as Linux amd64 on an ARM Mac, the local PostgreSQL container as native ARM. Each recorded model sample sleeps for 50 ms. Input selection interleaves three token-count strata. The two pairs use the same cases. A pair is a single observation per arm.

To rescore from this directory, run the following with Python assertions enabled.

```sh
python report.py results/exact-control.txt results/exact-direct.txt
python report.py results/shape-control.txt results/shape-direct.txt
```

Files contain the matched workload digest, completion markers and per-request timing and outcome fields. Lookup p95 is nearest rank over timed answer attempts including faults. Backoff has no time. The first timed attempt per request and all timed attempts are reported separately. An accepted handoff has a worker timer but no second answer read, so it is excluded from both worker and combined lookup samples. Extraction reads and writes are outside this metric. Body time includes processing from dispatch until the reader has bytes, before parity comparison. Pending consumers can also be waiting on I/O. Serial dispatch and slow fallbacks change the offered load and can delay subsequent repeats.
