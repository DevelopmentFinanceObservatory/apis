"""Rescore completed offline CPU comparisons with assertions enabled."""

import json
import math
import sys
from collections import Counter
from pathlib import Path


def p95(values):
    sample = sorted(x for x in values if x is not None)
    if not sample:
        return "n/a"
    return f"{sample[math.ceil(0.95 * len(sample)) - 1]:.3f}"


def score(label, rows):
    timed = [r for r in rows if r["lookup"] is not None or r["worker_ms"] is not None]
    combined = [(r["lookup"] or 0) + (r["worker_ms"] or 0) for r in timed]
    print(
        label,
        len(rows),
        "front",
        Counter(r["front"] for r in rows),
        "reader p95",
        p95(r["lookup"] for r in rows),
        "both timed",
        len(combined),
        "both p95",
        p95(combined),
        "both >=20",
        sum(t >= 20 for t in combined),
        "both >=30",
        sum(t >= 30 for t in combined),
        "body p95",
        p95(r["ms"] for r in rows),
        "calls",
        sum(r["calls"] for r in rows),
    )


def compare(directory):
    fixtures = set()
    for name, engine, reader in [
        ("shared1", 4, 4),
        ("split1", 6, 7),
        ("split2", 4, 5),
        ("shared2", 6, 6),
    ]:
        lines = (directory / f"{name}.txt").read_text().splitlines()
        assert "COMPLETE" in lines and "purge and generation checks passed" in lines
        for role, cpu in [("ENGINE", engine), ("READER", reader)]:
            for stage in ("start", "finish"):
                assert f"affinity {role} {stage} [({cpu},)]" in lines
        (digest,) = [line for line in lines if line.startswith("mode direct fixture ")]
        fixtures.add(digest)
        rows = [json.loads(line) for line in lines if line.startswith("{")]
        assert len(rows) == 90
        quiet = [r for r in rows if r["phase"] == "quiet"]
        repeats = [r for r in rows if r["phase"] == "repeat"]
        new = [r for r in rows if r["phase"] == "new"]
        for phase, cycles in [(quiet, 3), (repeats, 6)]:
            assert [r["i"] for r in phase] == [1, 3, 4, 7, 12, 14, 15, 17] * cycles
        assert sorted(r["i"] for r in new) == list(range(18, 36))
        for r in rows:
            i = r["i"]
            assert r["stream"] == ((i // 3 + i % 3) % 3 == 0)
            assert not r["used"] or r["sent"]
        busy = repeats + new
        print(name)
        for label, group in [("quiet", quiet), ("repeat", repeats), ("new", new), ("busy", busy)]:
            score(label, group)
        print(
            "active",
            Counter(r["active"] for r in repeats),
            "repeat hits",
            sum(r["hit"] for r in repeats),
            "scheduled p95",
            p95(r["scheduled_ms"] for r in repeats),
        )
        print(
            "offered",
            sum(r["sent"] for r in new),
            "accepted",
            sum(r["used"] for r in new),
            "worker",
            Counter(r["worker"] for r in busy),
            "write faults",
            sum(r["write"] == "fault" for r in busy),
        )
    assert len(fixtures) == 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the comparison")
    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results")
