"""Check CPU assignments and workloads before comparing per-run latency."""

import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

SLOTS = {
    2: ((4, 5), ("one1", "split2", "two3")),
    3: ((6, 7), ("two1", "one2", "split3")),
    8: ((9, 10), ("split1", "two2", "one3")),
}
CYCLE = [1, 3, 4, 7, 12, 14, 15, 17]


def p95(values):
    data = sorted(t for t in values if t is not None)
    if not data:
        return None
    return round(data[math.ceil(0.95 * len(data)) - 1], 3)


def read(path, db, cpus, name):
    lines = path.read_text().splitlines()
    direct = name.startswith("split")
    mode = "direct" if direct else "control"
    assert "COMPLETE" in lines and "purge and generation checks passed" in lines
    assert [s for s in lines if s.startswith("database ")] == [f"database {db}"]
    engine = cpus if name.startswith("two") else cpus[:1]
    reader = cpus[1:] if direct else engine
    expected = [
        f"affinity {role} {stage} {[mask]}"
        for role, mask in [("ENGINE", engine), ("READER", reader)]
        for stage in ("start", "finish")
    ]
    assert sorted(s for s in lines if s.startswith("affinity ")) == sorted(expected)
    (label,) = [s for s in lines if s.startswith("mode ")]
    assert label.startswith(f"mode {mode} fixture ")
    rows = [json.loads(s) for s in lines if s.startswith("{")]
    assert len(rows) == 90
    quiet = [r for r in rows if r["phase"] == "quiet"]
    repeats = [r for r in rows if r["phase"] == "repeat"]
    new = [r for r in rows if r["phase"] == "new"]
    assert [r["i"] for r in quiet] == CYCLE * 3
    assert [r["i"] for r in repeats] == CYCLE * 6
    assert sorted(r["i"] for r in new) == list(range(18, 36))
    for r in rows:
        i = r["i"]
        assert r["stream"] == ((i // 3 + i % 3) % 3 == 0)
        assert not r["used"] or r["sent"]
        if not direct:
            assert r["front"] is None and r["lookup"] is None
            assert not r["sent"] and not r["hit"]
        for key, timer in [("front", "lookup"), ("worker", "worker_ms")]:
            assert (r[key] in ("hit", "miss", "fault")) == (r[timer] is not None)
    return label.split()[-1], quiet, repeats, new


def report(db, name, quiet, repeats, new):
    busy = repeats + new

    def first(r):
        return r["lookup"] if r["lookup"] is not None else r["worker_ms"]

    timed = [r for r in busy if first(r) is not None]
    combined = [(r["lookup"] or 0) + (r["worker_ms"] or 0) for r in timed]
    print(
        db,
        name,
        "quiet",
        p95(first(r) for r in quiet),
        "busy",
        p95(first(r) for r in timed),
        "combined",
        p95(combined),
        "timed",
        len(timed),
        "front",
        dict(Counter(r["front"] for r in busy)),
        "worker",
        dict(Counter(r["worker"] for r in busy)),
        "writes failed",
        sum(r["write"] == "fault" for r in busy),
    )
    print(
        "repeats",
        p95(first(r) for r in repeats),
        "hits",
        sum(r["hit"] or r["worker"] == "hit" for r in repeats),
        "calls",
        sum(r["calls"] for r in repeats),
        "body",
        p95(r["ms"] for r in repeats),
        "scheduled",
        p95(r["scheduled_ms"] for r in repeats),
        "pending",
        dict(Counter(r["active"] for r in repeats)),
        "busy body",
        p95(r["ms"] for r in busy),
        "new median",
        round(median(r["ms"] for r in new), 3),
        "new p95",
        p95(r["ms"] for r in new),
        "new calls",
        sum(r["calls"] for r in new),
        "accepted",
        sum(r["used"] for r in new),
    )


def compare(directory):
    runs = {
        (db, name): read(directory / f"{name}.txt", db, cpus, name)
        for db, (cpus, names) in SLOTS.items()
        for name in names
    }
    assert len({digest for digest, *_ in runs.values()}) == 1
    for (db, name), (_, quiet, repeats, new) in sorted(runs.items()):
        report(db, name, quiet, repeats, new)
    for arm in ("one", "two", "split"):
        samples = [run for (_, name), run in runs.items() if name.startswith(arm)]
        groups = [[row for run in samples for row in run[i]] for i in (1, 2, 3)]
        report("pooled", arm, *groups)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the comparison")
    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results")
