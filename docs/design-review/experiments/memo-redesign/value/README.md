# What does the shared memo buy beyond the local caches?

15 December 2026 · [Candidate e97a22522](https://github.com/DevelopmentFinanceObservatory/apis/commit/e97a2252291cfb9cd1b9980a5ce56042ea37aad6) · [Gate status](../../gates/step-1.md)

The strongest use case is a repeated API question that reaches an instance whose local caches are empty. The deployment decision also depends on the price every other request pays. Measure the two separately before renting v2.

[Garbage collection and statement timeouts](pauses.md) · [Recovery follow-up](recovery.md) · The controlled outage trial reduced model calls on recovery from 37 to 19. One process pause still disrupted five reads in a six-question burst.

## Start with the week we actually have

[The EU query](week.sql) joins the existing Search analytics and original resolve log lines on insert ID. It returns aggregates only. All 1,153 text requests on 7–13 December UTC joined. One first occurrence lacked timing and usage. The 727 parsed requests and 253 dataset resubmissions remain outside this analysis. No question text, caller IDs or per-request digests leave BigQuery.

| Text requests | Count | Reported input + output tokens |
| --- | ---: | ---: |
| First observed in the week | 589 | 4,407,862 |
| Repeat explicitly bypassing caches | 12 | 94,134 |
| Repeat served by local answer cache | 185 | 0 |
| Other repeat recording zero tokens | 128 | 0 |
| Repeat with model work, earlier match unconfirmed | 155 | 1,043,509 |
| Repeat with model work, earlier match on same UTC date | 32 | 249,522 |
| Repeat with model work, earlier match on a different UTC date | 52 | 400,173 |

The 564 repeats include 97 within ten seconds of a previous occurrence. **239 repeats** with caching allowed reported model work. Of those, 217 followed a gap of at least one hour. The 128 zero-token misses consumed 244 seconds of aggregate engine time, so reducing model work and reducing latency are distinct objectives.

For 84 of the 239, we also saw an earlier healthy, non-bypassed request with extraction agreement, the same case-folded question digest, transport and three posted include flags. In all 84 the prior log predates the estimated start. Of these, 82 came via the API and two via the website. Among the other 155, 107 had a healthy earlier request matching the logged options and transport without confirmed agreement. These are candidates. Case, other settings, graph generation, clock dependencies, release changes and admission checks can prevent reuse. Earlier unobserved work, defaults equivalent to omitted options and reusable extraction readings can add opportunities. The window starts empty and has no lookback.

### What would change across the whole text workload?

Recompute each timed request and then take nearest-rank percentiles. Assume a successful reuse takes 10 ms of application work plus a fixed lookup overhead. Charge the overhead to every non-bypassed request, including local hits and cold misses. Hold all other logged engine times fixed. The 20 and 30 ms scenarios are constant costs for sensitivity analysis. A p95 limit alone cannot tell us the cost distribution.

| Scenario | Replacements | Mean ms | Median ms | p95 ms | Share of reported tokens in replaced requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded baseline | 0 | 2,748 | 2,406 | 7,460 | 0% |
| 30 ms overhead, no reuse | 0 | 2,778 | 2,432 | 7,490 | 0% |
| Same-day matches, 30 ms | 32 | 2,661 | 2,377 | 7,345 | 4.0% |
| All 84 matches, 30 ms | 84 | 2,491 | 2,254 | 7,016 | 10.5% |
| All 84 matches, 20 ms | 84 | 2,481 | 2,244 | 7,006 | 10.5% |
| Every non-bypassed positive-token repeat, 30 ms | 239 | 2,049 | 1,660 | 6,455 | 27.3% |

These are hypothetical replacements, including an optimistic last row. No price estimate follows from summed tokens. The denominator is 6,195,200 reported tokens. The logged envelope time excludes parts of stream delivery. The model omits queueing, retries, extra work during outages and savings on zero-token requests. It illustrates why reusable coverage and failure behaviour matter more here than shaving 10 ms off a healthy read.

Estimate overlap by subtracting envelope time from log time and counting prior intervals still open at that instant across all instances. Only 55 of 1,152 timed text requests overlap another and zero overlap five others. At five times the arrival rate, compressing start gaps while holding service times fixed, the counts become 878 and 52. This is a sensitivity check. Completion logging, trailing events, non-text traffic and instance routing limit the estimate. A six-client closed loop on one process is a stress case.

## Paired predeployment test

Run [probe.py](probe.py) at the candidate commit with the durable adapter absent and present. Keep the local response, part, model and in-memory extraction caches enabled in both. The ordinary bank disables them for independent correctness tests. The probe substitutes the dependencies after app startup so the same ASGI handler can exercise both configurations. It uses a real PostgreSQL 16 memo via the two-worker adapter, pre-opened Unix-socket connections, the usual 100 ms lookup timeout and a primed engine digest. It does not exercise production startup wiring.

Sort raw bank cases by reported token count, split into thirds and select 12 per third by SHA-256 of the week start and case ID. Use 24 JSON and 12 SSE cases, independent of memo eligibility. Assign one format per case and reverse treatment order for the second half. Each half runs four phases at one and six clients.

1. Cold starts with fresh Search caches and a unique graph token.
2. Warm repeats the identical requests after the first batch completes.
3. Reset replaces the Search caches while retaining the graph token and database. Other app state stays warm. This approximates a different instance.
4. Changed replaces those caches and the graph token. Any stale answer or extraction hit fails the probe. This tests key separation with frozen data, leaving the live release transition drill open.

The bank fixes the day, release, reads and replies. Each intercepted model sample sleeps 50 ms. Bank read and settlement deadlines remain extended. Count calls reaching the model recording after local memoization and sum reported structured input/output plus Decisions input. Verify starts equal completions. ASGI times run to body completion. For streams also time the response frame at send. Exclude network, cloud scheduling and live provider variation. No estimate here measures billed dollars.

Check buffered answers against the bank and both transports against their own cold, disabled result. Compare streams from the response through trailing data and terminal warnings. Require one successful terminal event and no internal degraded leg. Ignore progress before the response, trace IDs, timing, terminal telemetry, usage and extraction-skip markers. The first pilot incorrectly compared progressive SSE with a buffered fixture. The paired run corrects that comparator without changing a fixture.

### Results

All 576 requests passed the comparison, including 192 streams. No timed-out or degraded answers, missing usage records or stale hits after the graph key change were observed. See [the complete aggregates](results.csv) for time to streamed response, process CPU, wall time, coverage and faults. Each phase has 36 requests per configuration, so its nearest-rank p95 is the second slowest observation.

| Clients and phase | Model calls off → on | Mean completion ms off → on | Completion p95 ms off → on |
| --- | ---: | ---: | ---: |
| 1 cold | 231 → 231 | 541 → 550 | 1,614 → 1,662 |
| 1 warm | 0 → 0 | 3.9 → 5.8 | 6.4 → 9.0 |
| 1 reset | 231 → 59 | 494 → 169 | 1,695 → 771 |
| 1 changed | 231 → 231 | 516 → 507 | 1,612 → 1,629 |
| 6 cold | 231 → 231 | 1,986 → 1,955 | 4,893 → 5,392 |
| 6 warm | 0 → 20 | 23 → 123 | 33 → 1,546 |
| 6 reset | 231 → 59 | 2,092 → 485 | 5,965 → 1,931 |
| 6 changed | 231 → 232 | 2,081 → 2,077 | 5,296 → 5,545 |

At either concurrency the reset yielded 23 complete answer hits and 13 extraction hits. Recorded token units fell from 470,149 to 126,216 (73.2%). In the serial reset, full hits avoided 144 model calls and the remaining cases avoided 28. A full hit on a warm request can save zero calls.

Across the four equally sized phases at six clients, elapsed batch time fell from 42.1 to 34.6 seconds while request p95 rose from 4.91 to 5.22 seconds. This mix deliberately overrepresents resets and graph changes. Do not extrapolate its savings to the week.

Lookup p95 was 1.37 ms serially and 26.37 ms with six clients. The latter clears 30 ms locally but misses 20 ms. Ten of 138 timed attempts took at least 20 ms and six took at least 30 ms. Timed attempts include two faults. Six additional requests backed off without a timed read. One extraction read failed or backed off and one write faulted. Cold and changed lookup p95 reached 30.87 and 72.95 ms respectively. The live gate remains open.

### Where the extra model calls came from

The enabled arm reaches the database before consulting local response storage. During the first six-client cold batch, one lookup faulted and two requests skipped the lookup during backoff. On their immediate warm repeat those same three cases missed and called the model 4, 6 and 10 times respectively. All three used zero calls on the warm disabled path. The earlier pilot also saw warm calls under stress. Their number varied. This is worth fixing before any cloud comparison.

Keep freshness checks intact. Trace the time between a database worker completing and the event loop resuming, alongside pool wait, database time and time spent serializing answers. Replay the same reset and warm sequences with a controlled transient fault followed by recovery. A design that saves work after a reset should also preserve safe local reuse after recovery. Reject solutions that reuse an entry after an unverified purge or hide timeouts by excluding attempts.

### When a small v2 check becomes useful

Hold the environment off while the local stress case still shows the regression. Once corrected, use six distinct public bank questions from the same deterministic sample. Select one full hit and one extraction-only case in each token third from the serial reset, retaining both formats where available. Use zero-based indices 3 and 0, 1 and 10, 2 and 5 respectively. This enriched set tests the mechanism and cannot estimate prevalence.

Use matched revisions with equal capacity, pinned models and a stable data release. For each configuration, run a first pass, the same instance again, then a different instance sharing only the database. Verify instance identity and cache state from logs. If routing cannot establish the pair, mark it inconclusive. Repeat under a six-request burst with fresh state. This is 72 requests across the two configurations. Compare completions, streamed response times, provider usage, eligibility, fault and backoff counts, and the complete distribution of timed reads against both limits. Stop on incorrect answers, excess warm calls or a budget risk. This diagnostic cannot certify a weekly p95 or replace the gate.


## Reproduce

Use the candidate checkout and its locked environment, a verified full bank with staged catalogue, release and warmed ResolveKit files, and PostgreSQL 16 tools. Set EXP to this directory in the design checkout and BANK to the bank directory. Run from the APIs checkout in a fresh shell. Keep temporary output private. The SQL is optional and requires separate access to the approved window.

```sh
set -eu
work=$(mktemp -d /tmp/memo.XXXXXXXX)
initdb -D "$work/db" -U postgres -A trust > "$work/init.log"
pg_ctl -D "$work/db" -l "$work/db.log" -o "-h '' -k $work -p 56493" start
trap 'pg_ctl -D "$work/db" -m fast stop' EXIT
psql -h "$work" -p 56493 -U postgres -d postgres -v ON_ERROR_STOP=1 -1 \
  -c 'CREATE SCHEMA datasets' -f src/dfo_apis/stores/database/migrations/1000_memo.sql
PYTHONHASHSEED=0 PYTHONPATH="$PWD/src" .venv/bin/python "$EXP/probe.py" \
  "$BANK" "$work/.s.PGSQL.56493" "$work/paired.jsonl" 36 .05
.venv/bin/python "$EXP/summarize.py" "$work/paired.jsonl"
```

Dispose of the temporary cluster and rows after shutdown. For the historical aggregates use the following read-only query.

```sh
bq --location=EU query --use_legacy_sql=false --maximum_bytes_billed=2000000000 \
  --format=json < "$EXP/week.sql"
```
