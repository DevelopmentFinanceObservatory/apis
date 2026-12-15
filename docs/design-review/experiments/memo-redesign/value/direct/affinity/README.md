# Does a separate CPU help the answer reader?

**15 December 2026 · [Offline comparison at equal CPU capacity](../capacity/README.md).** The existing engine measured 123.111 ms pooled lookup p95 on two CPUs. The separate reader measured 18.005 ms, or 29.814 ms including worker checks. One split run exceeded 30 ms including those checks. Write faults persisted. The live gate remains failed.

This offline experiment changes CPU placement for the [shared-scope reader](../README.md). Every arm uses the same direct-serving code, including forwarding a clean miss to the engine. Each engine has one logical CPU. In a shared arm the reader uses the engine's CPU. In a split arm the reader uses a second logical CPU. Both processes share a 4 GiB memory limit. Each PostgreSQL instance has its own CPU assignment outside the app. CPU affinity restricts placement in the Docker Linux VM. It cannot reserve physical cores on the host.

## Results on 15 December 2026

Adding a logical CPU for the reader reduced busy lookup p95 by about half on both engine assignments. Both split arms cleared 20 ms on the reader timer. Including worker time, both cleared 30 ms and exceeded 20 ms. The combined measure is a diagnostic. The live gate remains failed.

All times are p95 in milliseconds. Busy includes every one of the 66 timed requests in each arm. The body and scheduled columns cover only the 48 busy repeats.

| Engine and DB | Arm | Busy lookup | Busy combined | Repeat body | Scheduled repeat | Worker backoffs | Write faults |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 and 2 | shared1 | 27.580 | 40.242 | 83.499 | 135.576 | 7 | 5 |
| 4 and 2 | split2 | 13.773 | 21.700 | 28.613 | 38.257 | 4 | 6 |
| 6 and 3 | shared2 | 30.269 | 43.372 | 64.194 | 311.089 | 8 | 5 |
| 6 and 3 | split1 | 15.800 | 20.432 | 34.772 | 39.780 | 5 | 6 |

All 360 normalized answers matched. Every arm passed both invalidation controls. Every busy repeat dispatched with five new-question consumers pending and hit directly without model calls. Each arm saw 18 reader misses on new questions and made 114 recorded model calls. The worker accepted each forwarded miss unless it was in backoff. Writes still failed in every arm. For new questions alone, combined p95 reached 79.685 ms in split2 and 39.528 ms in split1.

There is one run per cell and eight repeated cases. Quiet lookup p95 varied from 4.825 to 17.202 ms. The crossover supports a CPU contention explanation under this load. It changes available capacity and placement together. Before adopting a separate process, compare the ordinary engine with the same two logical CPUs. Authoritative scope invalidation and reliable publication remain open.

## Method

One process pair runs alongside another. After both finish, the reader placements switch. This keeps the same engine and database CPU combination on each side of the crossover.

| Arm | Engine | Reader | PostgreSQL |
| --- | ---: | ---: | ---: |
| shared1 | 4 | 4 | 2 |
| split1 | 6 | 7 | 3 |
| split2 | 4 | 5 | 2 |
| shared2 | 6 | 6 | 3 |

PostgreSQL CPUs in the table are launcher settings. During the second pair, the database process masks also matched CPUs 2 and 3 in /proc/1/status. The first pair had already terminated before that check. The scorer verifies only application masks.

The app checks all visible thread affinity masks at startup and again after the workload. Every arm builds its own memo-off reference. The reader checks 24 quiet repeats, then 48 scheduled repeats alongside 18 new questions. After timing, each arm checks a committed purge and a synthetic generation change. The parent experiment describes the fixed inputs, comparison exclusions, admission checks and limitations of precomputed scopes.

The lookup column measures the reader's answer lookup. The combined column adds the worker's answer lookup timer per request before taking p95, including validation on accepted misses. A worker in backoff contributes no timed section. Neither measure includes the IPC queue, extraction reads or writes. Repeat body time starts at dispatch and ends with serialized bytes. Scheduled time also includes backlog. P95 uses nearest rank. The 18-question p95 is the maximum. These selected repeat-heavy runs do not estimate the weekly hit rate, provider savings or deployment latency.

## Reproduce

Run `python compare.py` here to check and score the saved outputs. For a fresh replay follow the [parent setup](../README.md), including the imports patch in a scratch copy. Leave the exact patch unapplied. Use a Docker VM with at least eight logical CPUs and memory for two simultaneous runs. From inside the scratch direct folder run the following.

```sh
cp affinity/pin.py .
patch -p0 < affinity/affinity.patch
export EXP="$PWD"
```

From the API checkout with B and IMAGE exported, run these Bash commands. Save each run's printed output folder separately.

```bash
arm() {
  ENGINE=$1 READER=$2 DB=$3 CPU=$1,$4 MODE=direct bash "$EXP/run.sh"
}
arm 4 4 2 5 > shared1.log & a=$!
arm 6 7 3 7 > split1.log & b=$!
wait "$a" && wait "$b" || exit 1
arm 4 5 2 5 > split2.log & a=$!
arm 6 6 3 7 > shared2.log & b=$!
wait "$a" && wait "$b" || exit 1
results=$(mktemp -d)
for name in shared1 split1 split2 shared2; do
  cp "$(awk 'NR==1{print $3}' "$name.log")/thread.out" "$results/$name.txt"
done
python "$EXP/affinity/compare.py" "$results"
```
