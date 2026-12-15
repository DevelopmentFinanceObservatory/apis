"""One-CPU replay metrics. No individual traffic records are inputs."""

import json
import math
from pathlib import Path
from statistics import mean

ARMS = {"off": (4, 6, 9), "old": (6, 9, 4), "new": (9, 4, 6)}
PHASES = ("first", "warm", "reset")


def read(path, mode, n):
    lines = path.read_text().splitlines()
    cpu = ARMS[mode][n - 1]
    db = {4: 2, 6: 3, 9: 8}[cpu]
    for marker in (
        "empty verified",
        "workload complete 216",
        "COMPLETE",
        f"database {db}",
        "4294967296",
    ):
        assert lines.count(marker) == 1, marker
    assert [s.split()[-1] for s in lines if s.startswith("Cpus_allowed_list:")] == [str(cpu)]
    expected = [
        f"affinity {role} {stage} [{(cpu,)}]"
        for role in ("ENGINE", "READER")
        for stage in ("start", "finish")
    ]
    assert sorted(s for s in lines if s.startswith("affinity ")) == sorted(expected)
    (label,) = [s for s in lines if s.startswith("mode ")]
    expected_mode = "off" if mode == "off" else "control"
    assert label.startswith(f"mode {expected_mode} fixture ")
    stats = [s.split() for s in lines if s.startswith("batch ")]
    rows = [json.loads(s) for s in lines if s.startswith("{")]
    assert len(rows) == 216 and len(stats) == 6
    groups = {}
    for j, (width, phase) in enumerate(
        (w, p) for w in ([1, 6] if n != 2 else [6, 1]) for p in PHASES
    ):
        _, w, p, wall, seconds, memory = stats[j]
        assert int(w) == width and p == phase
        batch = rows[36 * j : 36 * j + 36]
        for i, r in enumerate(batch):
            assert (r["i"], r["width"], r["phase"]) == (i, width, phase)
            assert r["stream"] == ((i // 3 + i % 3) % 3 == 0)
            assert not r["unknown"]
            if mode != "direct":
                assert r["front"] is None and not r["hit"] and not r["sent"]
            if mode == "off":
                assert r["worker"] is None and r["worker_ms"] is None
            if phase == "first":
                assert not r["hit"] and r["worker"] != "hit" and not r["reading_hits"]
            assert not r["used"] or r["sent"]
        groups[width, phase] = (batch, float(wall), float(seconds), int(memory))
    (peak,) = [int(s) for s in lines if s.isdigit() and s != "4294967296"]
    return label.split()[-1], groups, peak


def p95(items):
    values = sorted(x for x in items if x is not None)
    return round(values[math.ceil(0.95 * len(values)) - 1], 3) if values else None


def summary(data, mode, width, phase, rounds=(1, 2, 3)):
    blocks = [data[mode, n][1][width, phase] for n in rounds]
    rows = [r for batch, *_ in blocks for r in batch]
    combined = [
        (r["lookup"] or 0) + (r["worker_ms"] or 0)
        for r in rows
        if r["lookup"] is not None or r["worker_ms"] is not None
    ]
    return {
        "mean_ms": round(mean(r["ms"] for r in rows), 2),
        "p95_ms": p95(r["ms"] for r in rows),
        "lookup": p95(r["lookup"] if r["lookup"] is not None else r["worker_ms"] for r in rows),
        "combined": p95(combined),
        "timed": len(combined),
        "hits": sum(r["hit"] or r["worker"] == "hit" for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "reads": sum(r["reading_hits"] for r in rows),
        "faults": sum((r["worker"] == "fault") + (r["front"] == "fault") for r in rows),
        "backoffs": sum((r["worker"] == "backoff") + (r["front"] == "backoff") for r in rows),
        "write_faults": sum(r["write"] == "fault" for r in rows),
        "reading_errors": sum(r["reading_errors"] for r in rows),
        "cpu_s": round(sum(b[2] for b in blocks), 3),
        "wall_s": round(sum(b[1] for b in blocks), 3),
    }


def main(folder):
    data = {(mode, n): read(folder / f"{mode}{n}.txt", mode, n) for mode in ARMS for n in (1, 2, 3)}
    assert len({v[0] for v in data.values()}) == 1
    for mode in ARMS:
        print(mode, "peak MiB", [round(data[mode, n][2] / 2**20) for n in (1, 2, 3)])
    for width in (1, 6):
        for phase in PHASES:
            for mode in ARMS:
                print(width, phase, mode, summary(data, mode, width, phase))
    for cpu in (4, 6, 9):
        for mode, slots in ARMS.items():
            n = slots.index(cpu) + 1
            for width in (1, 6):
                for phase in PHASES:
                    print(
                        "cpu",
                        cpu,
                        "round",
                        n,
                        width,
                        phase,
                        mode,
                        summary(data, mode, width, phase, (n,)),
                    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(Path(__file__).parent / "results")
