"""Compare complete replay outputs before reporting any timing."""

import json
import math
import sys
from pathlib import Path


def p(x):
    return sorted(x)[math.ceil(0.95 * len(x)) - 1] if x else None


def read(path, mode):
    lines = Path(path).read_text().splitlines()
    assert "COMPLETE" in lines and "answer mismatches 0 []" in lines
    records = [json.loads(line) for line in lines if line.startswith("{")]
    assert len(records) == 16
    for batch in records:
        assert batch["adapter"] == mode and batch["n"] == records[0]["n"]
    return records


a, b = read(sys.argv[1], "thread"), read(sys.argv[2], "process")
assert a[0]["n"] == b[0]["n"]


def signatures(records):
    pairs = [
        ((r["i"], r["stream"], batch["on"], batch["phase"]), r["signature"])
        for batch in records
        for r in batch["rows"]
    ]
    assert len(pairs) == len(dict(pairs))
    return dict(pairs)


assert signatures(a) == signatures(b)
print(
    "adapter clients on phase requests timed p95ms ge20 ge30 hits faults backoffs write_faults reading_errors calls request_p95ms elapsed_s stream_p95ms cpu_s json_done_p95ms sse_done_p95ms"
)
for records in (a, b):
    for enabled in (False, True):
        for phase in ("cold", "warm", "reset", "changed", "all"):
            batches = [
                batch
                for batch in records
                if batch["on"] == enabled and phase in (batch["phase"], "all")
            ]
            rows = [r for batch in batches for r in batch["rows"]]
            times = [r["memo_lookup_ms"] for r in rows if "memo_lookup_ms" in r]
            results = [r.get("memo_result") for r in rows]
            assert len(times) == sum(v in ("hit", "miss", "fault") for v in results)
            if enabled:
                assert len(rows) == len(times) + results.count("backoff")
            print(
                records[0]["adapter"],
                records[0]["n"],
                enabled,
                phase,
                len(rows),
                len(times),
                p(times),
                sum(t >= 20 for t in times),
                sum(t >= 30 for t in times),
                results.count("hit"),
                results.count("fault"),
                results.count("backoff"),
                sum(r.get("memo_write") == "fault" for r in rows),
                sum(r["reading_errors"] for r in rows),
                sum(r["calls"] for r in rows),
                p([r["ms"] for r in rows]),
                round(sum(batch["elapsed"] for batch in batches), 2),
                p([r["response_ms"] for r in rows if r["stream"]]),
                round(sum(batch["cpu"] for batch in batches), 2),
                p([r["ms"] for r in rows if not r["stream"]]),
                p([r["ms"] for r in rows if r["stream"]]),
            )


def enabled_rows(records):
    return {(batch["phase"], r["i"]): r for batch in records if batch["on"] for r in batch["rows"]}


before, after = map(enabled_rows, (a, b))
for phase in ("cold", "warm", "reset", "changed"):
    keys = [key for key in before if key[0] == phase]
    selected = [
        key for key in keys if "memo_lookup_ms" in before[key] and "memo_lookup_ms" in after[key]
    ]
    lost = sum("memo_lookup_ms" in before[k] and "memo_lookup_ms" not in after[k] for k in keys)
    warm = sum(max(after[k]["calls"] - before[k]["calls"], 0) for k in keys if phase == "warm")
    fewer_hits = sum(
        before[k]["memo_result"] == "hit" and after[k]["memo_result"] != "hit" for k in keys
    )
    print(
        phase,
        "common timed",
        len(selected),
        "paired p95",
        *[p([data[k]["memo_lookup_ms"] for k in selected]) for data in (before, after)],
        "new skips",
        lost,
        "lost hits",
        fewer_hits,
        "extra warm calls",
        warm,
    )
    fields = ("memo_result", "memo_write", "reading_errors", "reading_hits", "calls")
    changed = {
        field: sum(before[k].get(field) != after[k].get(field) for k in keys) for field in fields
    }
    new_faults = sum(
        before[k]["memo_result"] != "fault" and after[k]["memo_result"] == "fault" for k in keys
    )
    print("new timed faults", new_faults, "changed work", changed)
    if any(changed.values()) or not selected or len(selected) != len(keys):
        print("INCONCLUSIVE", phase, "coverage or work differs")
