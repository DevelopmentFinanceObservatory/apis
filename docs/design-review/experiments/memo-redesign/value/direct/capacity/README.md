# Does the existing engine benefit from two CPUs?

This offline comparison repeats the [direct reader workload](../README.md) with three configurations. The one and two CPU controls forward all measured requests to the ordinary engine. In the split arm the reader checks the durable memo, serves hits and offers clean misses to the worker. The two CPU and split arms have the same app CPU allowance. Both include the load driver in that allowance.

| Arm | Engine | Front process | Measured answer path |
| --- | --- | --- | --- |
| one | First CPU | Same CPU | Engine |
| two | Both CPUs allowed | Both CPUs allowed | Engine |
| split | First CPU | Second CPU | Direct reader with engine fallback |

Each arm uses the same offline app, 4 GiB app memory, warmed pools, local socket and separate PostgreSQL 18 instance. The control's front pool is idle during measurement. Both controls keep a single engine process and event loop. Allowing two logical CPUs lets the OS schedule its threads and the driver across them. It does not create another application worker. The two-CPU allowance is a capacity comparison. CPU utilization and billing were not measured.

Each round starts all three arms concurrently. Each warms up independently, so their measured windows can see different host load. Each configuration runs once in each slot across three rounds. The database launcher checks the PostgreSQL process mask. The app checks visible thread masks at startup and after measurement. These are Linux VM logical CPUs on an ARM Mac running an amd64 application image. The host can schedule other work on the underlying cores.

| PostgreSQL CPU | App CPUs | Round 1 | Round 2 | Round 3 |
| --- | --- | --- | --- | --- |
| 2 | 4, 5 | one | split | two |
| 3 | 6, 7 | two | one | split |
| 8 | 9, 10 | split | two | one |

## Results on 15 December 2026

**A second CPU alone did not get the ordinary engine below 30 ms in any slot.** The split reader did in all three slots on the first timer, and two of three including worker checks. The memo remains off. The split path still needs reliable writes and authoritative invalidation across processes.

Busy p95 in milliseconds, grouped by the same app and database CPUs. Each cell covers 66 requests before excluding untimed backoffs.

| DB | One CPU | Two CPUs | Split lookup | Split including worker |
| --- | ---: | ---: | ---: | ---: |
| 2 | 204.568 | 137.424 | 21.243 | 27.322 |
| 3 | 135.160 | 109.072 | 17.885 | 29.665 |
| 8 | 188.158 | 105.576 | 13.014 | 32.373 |

Pooled results use the individual requests across all three slots. The 810 measured answers matched the normalized references. All nine completed the purge and generation checks.

| Arm | Busy timed / 198 | First p95 ms | Combined p95 ms | Repeat hits / 144 | Recorded calls on repeats | Busy write faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| one | 167 | 176.338 | 176.338 | 128 | 108 | 19 |
| two | 187 | 123.111 | 123.111 | 133 | 75 | 20 |
| split | 198 | 18.005 | 29.814 | 144 | 0 | 17 |

The one and two CPU controls had 16 and 15 answer read faults and 31 and 11 untimed backoffs respectively. The split reader had 144 hits and 54 misses. The worker accepted 40 misses and backed off on 14. The new questions required 339, 340 and 342 recorded calls in arm order. Median new-question body latency was 6.70, 7.30 and 5.00 seconds respectively.

Pooled repeat body p95 was 6.94 seconds, 5.08 seconds and 40 ms respectively. The controls fell back to the full engine often enough to push the 95th percentile into that slow path. In the split runs all 144 repeats dispatched with five new-question consumers pending. Only 20 and 21 did so in the controls. The results describe the entire replay including backlog. They cannot establish a matched-concurrency speedup or a cost forecast. The selected repeats cover eight cases and one run per cell.

### Excluded pilot

An earlier launch stopped after round one. The one-CPU arm matched all 90 timed answers, then failed the final post-rotation assertion. It did not retain the failing outcome or timing rows. Neither stale serving nor a transient failure can be inferred from that assertion alone. We excluded that entire round and added diagnostic output before the three post-change assertions. All original assertions remained in place. The fresh nine runs used the same instrumented scripts. Smoke checks reuse the live in-memory backoff state. A recent fault can prevent a required lookup. A failed smoke check still invalidates the run and prevents timing export. The scorer rejects incomplete comparisons.

## Scoring

Each arm generates the same memo-off references and checks 24 quiet repeats, 48 busy repeats of eight admitted cases, and 18 new questions. Five consumers handle new questions while another schedules repeats every 125 ms and issues them serially. Fallback work delays later dispatches. Pending consumer counts measure overlap at dispatch. The workload compares behavior under backlog, with no guarantee of equal overlap or steady state.

Busy p95 uses nearest rank on the first timed answer lookup per request, including faults. Backoffs with no timed lookup are excluded. The combined measure sums the two answer timers within a request before taking p95. This includes worker validation when a forwarded miss saves the second database read. These timers include waits for the executor and connection pool inside a lookup. They exclude request and IPC waits outside the timers, extraction reads and writes. Repeat body time starts at dispatch and ends with serialized bytes at the front process. It includes local IPC for engine answers. Scheduled time also includes backlog. All model calls are recorded samples with a 50 ms delay. New-question body p95 is the maximum of 18 samples. The parent experiment describes the normalized answer comparison, fixed scopes and synthetic generation check. These measurements do not establish deployment behavior or weekly reuse.

## Reproduce

Run `python compare.py` here to check and score saved results. For a fresh run, follow the [parent setup](../README.md) in a scratch copy next to the isolated helper. Apply imports.patch once, leave exact.patch unapplied and run the following from the copied direct folder.

```bash
cp affinity/pin.py capacity/rounds.sh .
patch -p0 < affinity/affinity.patch
patch -p0 < capacity/capacity.patch
export EXP="$PWD"
```

From the API checkout with B and IMAGE exported, use a local Docker VM with at least 11 logical CPUs, enough memory for three app and database pairs and the preloaded images. Use Bash with assertions enabled in Python.

```bash
set -eu
export LOGS=$(mktemp -d)
bash "$EXP/rounds.sh"
results=$(mktemp -d)
for name in {one,two,split}{1,2,3}; do
  cp "$(awk 'NR==1{print $3}' "$LOGS/$name.log")/thread.out" "$results/$name.txt"
done
python "$EXP/capacity/compare.py" "$results"
```
