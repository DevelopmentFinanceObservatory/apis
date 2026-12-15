# Does sharing answers pay for itself on one CPU?

The [capacity comparison](../capacity/README.md) targeted eight preselected hits. This trial includes every case in the same 36-question stratified sample and adds a memo-off baseline with the normal local caches. It uses the CPU and memory limits of the [fourth v2 comparison](../../../../../gates/step-1.md#fourth-comparison). It runs locally on recorded replies. The historical comparison below uses published aggregates, with no transfer of traffic records.

## Decision on 15 December 2026

Keep the durable memo as an option on one CPU. Leave it disabled. The ordinary engine captured nearly all the serial benefit without a separate serving path. The reader helped in bursts, but added no consistent benefit in the common serial case and still repeated work on warm questions. Prioritize preserving warm reuse safely through transient failures and reducing write faults before adding a process. Do not remove purge protections to recover a local hit.

All 1,944 measured responses matched the reference, including 648 streams. Each cell below pools 108 requests from three passes over 36 cases. These are repeated measurements of the same cases. Each pair shows mean body milliseconds and recorded model calls.

| Load | Phase | Memo off | Ordinary memo | Separate reader |
| --- | --- | ---: | ---: | ---: |
| Serial | First | 1,148 / 690 | 1,143 / 690 | 1,150 / 690 |
| Serial | Warm | 14 / 0 | 21 / 0 | 31 / 6 |
| Serial | Reset | 1,205 / 690 | 392 / 177 | 395 / 183 |
| Six at once | First | 5,206 / 690 | 4,746 / 691 | 4,742 / 691 |
| Six at once | Warm | 110 / 0 | 502 / 89 | 208 / 26 |
| Six at once | Reset | 3,831 / 690 | 2,034 / 319 | 1,080 / 232 |

For serial resets, the ordinary memo served 69 answers and recorded 39 extraction hits. It saved 74% of model calls and 73% of recorded token units. App CPU fell from 112.3 to 35.7 seconds, close to the reader's 36.0 seconds. First-pass serial CPU was 106 to 107 seconds in all arms. Peak app memory was 3,151 to 3,301 MiB across runs. Database CPU is excluded.

On burst resets the reader's first lookup p95 was **144 ms** despite its lower body p95 of 4.37 seconds, compared with 9.32 seconds for the ordinary memo and 8.38 seconds off. The ordinary memo's first lookup p95 was 58 ms. On warm bursts body p95 was 423 ms off, 3,885 ms with the ordinary memo and 218 ms with the reader. A few expensive reader fallbacks raise the mean even when p95 improves. First-pass bursts logged 47 write faults on the ordinary path and 40 on the reader path. Warm burst calls by round were 36, 49 and 4 for the ordinary memo and 0, 0 and 26 for the reader.

Each warm case that called a model had a memo fault or backoff on the first or warm pass, including extraction reads. The [local cache generation](https://github.com/DevelopmentFinanceObservatory/apis/blob/5d4a8ebdd3743b834802bf8334506f96730ae2a3/src/dfo_apis/search/runtime/durable_memo.py#L136-L159) changes during an outage and is part of the [model cache key](https://github.com/DevelopmentFinanceObservatory/apis/blob/5d4a8ebdd3743b834802bf8334506f96730ae2a3/src/dfo_apis/search/runtime/clients/llm.py#L318-L333). That can separate the two requests. The trace does not prove which key missed in each case.

## What this could buy in a week

The [December 7–13 aggregates](../../README.md) show 55 of 1,152 timed text requests overlapping any earlier text request and none overlapping five. Timing is estimated from completion logs across instances. Serial results are more relevant to that sample. The stress case is useful for detecting regressions. Neither the trial's repeat fraction nor its equally weighted phases describe the week.

Of 1,153 text requests, 185 repeats already hit locally and 128 more repeats recorded zero tokens. Just 84 repeats with recorded model work had a prior healthy matching request with recorded agreement and matching logged settings. They account for 10.5% of reported token units. The 32 same-day candidates account for 4.0%. The actual reusable fraction depends on identity, freshness, admission, instance routing and successful publication. Neither percentage measures savings.

For a sensitivity check, those 84 requests accounted for 330,886 ms of logged engine time. If each reused request replaces the candidate average with 10 ms of work, charging 1,140 timed requests (excluding the 12 known repeat bypasses) a fixed 30 ms costs 34,200 ms and breaks even at nine reuses. At a fixed 115 ms it takes 34. These are hypothetical constant costs, never estimates from a measured p95. This ignores queueing, retries and warm regressions. The [previous live comparison](../../../../../gates/step-1.md#fourth-comparison) saw 129 hits, 89 read faults, 114 backoffs, 76 write faults and one timeout. It used substitute questions and could not establish net savings.

For the next decision, compare successful answer latency, total reported provider work, warm regressions, errors and publication reliability at the same CPU limit. Report lookup percentiles separately. The live gate remains failed.

## Design

Three arms run together, each restricted to a single logical CPU with a 4 GiB app limit. An isolated PostgreSQL 18 instance runs outside each app allowance. The front process shares the engine CPU in every arm. In off and control it dispatches requests to the ordinary engine. Off disables the durable memo during measurement. Control enables it. Direct enables the same memo and lets the [prototype reader](../README.md) serve eligible hits or offer a verified miss to the engine. All arms include the same driver, local socket and warm connection pools. Extra production memory or connections for a dedicated reader cannot be inferred by subtracting these arms.

Six setup requests teach the reader the two frozen request shapes. The harness clears and verifies the disposable memo table and resets the local caches before each concurrency level. Each level has three phases.

1. First processes all 36 distinct questions with an empty durable table and freshly constructed answer, part, model and extraction caches. The engine, bank and lower-level dependencies stay warm. Any durable answer or extraction hit fails the check.
2. Warm immediately repeats the questions on the same instance, retaining both cache layers.
3. Reset clears local answer, model, extraction and part caches while preserving durable entries from both preceding passes. This approximates a different instance with the same data and clock.

Each phase uses either serial dispatch or six requests starting together in each of six batches. Round one runs serial first. Round two moves each arm to a different CPU and database slot and runs bursts first. Round three uses the remaining CPU and database slot per arm and runs serial first. The three arms warm independently. The 36 cases include 12 streams. The same cases recur in all three rounds. Each response must match its memo-off normalized answer through the final event, with the [parent exclusions](../README.md). The frozen scope and data do not test live invalidation. The parent purge and rotation controls are separate experiments. This one checks empty storage before both levels and after measurement.

Nearest-rank p95 includes timed faults. The first lookup time is the first timed answer attempt. Combined time adds any worker timer including validation. Both exclude untimed backoff. Body time includes worker IPC and ends when serialized bytes reach the driver, before comparison. The app cgroup CPU and wall intervals include the driver and comparison. Peak cgroup memory includes startup and warmup. Model calls draw recorded responses with an added 50 ms delay. Token units include structured input and output and Decisions input where recorded. They are a work proxy, not a price. There is no live network delay or autoscaling.

## Reproduce

Run `python score.py` here to check and score the saved outputs. For a fresh run, follow the [capacity setup](../capacity/README.md) through the imports, affinity and capacity patches in a scratch copy of the direct directory. Then run these commands inside that copy.

```bash
patch -p0 < gain/profile.patch
cp gain/rounds.sh .
export EXP="$PWD"
```

From the matching API checkout with B and IMAGE exported, use Bash with Docker and at least ten logical CPUs available.

```bash
set -eu
export LOGS=$(mktemp -d)
bash "$EXP/rounds.sh"
results=$(mktemp -d)
cp "$EXP/gain/score.py" "$results/"
mkdir "$results/results"
for name in {off,control,direct}{1,2,3}; do
  cp "$(awk 'NR==1{print $3}' "$LOGS/$name.log")/thread.out" "$results/results/$name.txt"
done
python "$results/score.py"
```
