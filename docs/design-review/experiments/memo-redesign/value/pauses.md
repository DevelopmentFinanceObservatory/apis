# Search replay and garbage collection

15 December 2026 · [Candidate](https://github.com/DevelopmentFinanceObservatory/apis/pull/860) · [Local comparison](README.md) · [Recovery](recovery.md)

One slow six-client burst had four timed answer faults during a full collection. The replay loaded the complete manifest again after the application froze its startup heap. The second copy kept roughly 200,000 dictionaries and 109,000 lists alive. The probe now releases that copy after selecting and encoding the expected answers. Selection, assertions, the recorded bank and the application's collector and timeout settings stay the same.

Two local experiments changed the engine temporarily. Reusing immutable row wrappers reduced full collections from 25 to 16 over 108 requests in the allocation profile. Sharing repeated frozen graph properties raised the collection count from 37 to 73 in a separate slow burst and could change property order. Timing runs overlapped other work. Neither prototype ships.

## Measurements before final review fixes

The [576-request matrix](matrix.csv) on 25d0c51df matched every answer, including the stream comparisons. At one client the timed lookup p95 was 1.78 ms with no faults. At six clients it was 23.14 ms across 132 timed lookups. Eight took at least 20 ms, six took at least 30 ms, and twelve requests backed off without a timed lookup. The cold and changed-release p95s were 63.50 and 38.33 ms. Four extraction reads failed or backed off and five writes failed. Warm repeats incurred 20 model calls with the memo enabled and none with it disabled.

At six clients, recorded calls across all phases fell from 693 to 565. Mean request time fell from 1,724 to 1,459 ms and p95 rose from 5,429 to 6,069 ms. The phases have equal weight. Actual traffic has a different mix. The replay uses a synthetic graph stamp, local warm database connections, a precomputed engine digest and simulated model delays. It omits network and process startup.

The corrected slow burst on the same revision measured 8.43 ms p95 with no failed reads. Full collections still took up to 73 ms. A subsequent fast burst measured 29.61 ms and a slow burst 10.99 ms. Other checks ran on the same machine during those repeats. A burst can miss the cost of collections when the lookups all begin together. The weekly v2 check remains separate.

## Real statement timeouts

Use the [disposable cluster setup](README.md#reproduce) and a fresh output path. The probe checks the server data directory and requires the scratch cluster under the output directory. It holds an exclusive table lock through a separate connection while issuing six requests concurrently, then releases the lock before checking recovery. This deliberately fails healthy lookup latency.

```sh
PYTHONHASHSEED=0 PYTHONPATH="$PWD/src" .venv/bin/python "$EXP/probe.py" \
  "$BANK" "$work/.s.PGSQL.56493" "$work/locked.jsonl" 36 .05 locked
```

All 24 blocked initial reads recorded faults. Their nearest-rank p95 was 101.745 ms. After recovery the p95 was 2.039 ms. With the same purge counter and graph, three eligible local hits cut calls from 37 to 19. A purge, graph change or unknown initial counter required 37 calls in each control. These observations preceded the final binder and overlapping-flight fixes.

The [reviewed tree](https://github.com/DevelopmentFinanceObservatory/apis/commit/5d4a8ebdd3743b834802bf8334506f96730ae2a3) repeated the lock run with all 24 faults timed, p95 101.481 ms. Recovery p95 was 2.358 ms. Model counts and answer parity held in all four cases. Separate focused tests park a follower while a healthy probe observes the original or an advanced counter. Only the original counter permits the waiting caller to share the result.
