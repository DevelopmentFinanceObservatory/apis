"""Compare the two offline reader outputs. Compare first attempts and all timed answer reads separately."""

import json
import math
import sys
from collections import Counter
from pathlib import Path


def read(name):
    lines = Path(name).read_text().splitlines()
    assert "COMPLETE" in lines and "purge and generation checks passed" in lines
    rows = [json.loads(line) for line in lines if line.startswith("{")]
    phases = {key: [r for r in rows if r["phase"] == key] for key in ["quiet", "repeat", "new"]}
    assert len(phases["repeat"]) == 48 and len(phases["new"]) == 18
    assert {r["i"] for r in phases["new"]} == set(range(18, 36))
    assert len(rows) == 90 and len(phases["quiet"]) == 24
    (label,) = [line.split() for line in lines if line.startswith("mode ")]
    return label[1], label[3], phases


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


(control, fingerprint, a), (direct, other, b) = map(read, sys.argv[1:])
assert (control, direct) == ("control", "direct") and fingerprint == other

for group in (a, b):
    group["busy"] = group["repeat"] + group["new"]
    for row in group["busy"]:
        assert not row.get("used") or row["sent"]
assert ("sent" in a["new"][0]) == ("sent" in b["new"][0])

for phase in a:

    def ids(group, phase=phase):
        return [(r["i"], r["stream"]) for r in group[phase]]

    assert sorted(ids(a)) == sorted(ids(b))
    if phase in ("repeat", "quiet"):
        assert ids(a) == ids(b)
    for name, group in [("worker", a), ("direct", b)]:
        rows = group[phase]

        print(
            phase,
            name,
            len(rows),
            "direct hits",
            sum(r["hit"] for r in rows),
            "front",
            Counter(r["front"] for r in rows),
            "worker",
            Counter(r["worker"] for r in rows),
            "calls",
            sum(r["calls"] for r in rows),
            "writes failed",
            sum(r["write"] == "fault" for r in rows),
        )
        print(
            "body",
            p95([r["ms"] for r in rows]),
            "scheduled",
            p95([r["scheduled_ms"] for r in rows if "scheduled_ms" in r]),
            "busy",
            Counter(r.get("active") for r in rows),
        )

        print(
            "offered",
            sum(bool(r.get("sent")) for r in rows),
            "accepted",
            sum(bool(r.get("used")) for r in rows),
        )
        attempts = [
            [
                r[k]
                for k in ("lookup", "worker_ms")
                if r[k] is not None and not (k == "worker_ms" and r.get("used"))
            ]
            for r in rows
        ]
        for key, times in [
            ("front", [r["lookup"] for r in rows if r["lookup"] is not None]),
            (
                "worker",
                [r["worker_ms"] for r in rows if r["worker_ms"] is not None and not r.get("used")],
            ),
            ("first", [ts[0] for ts in attempts if ts]),
            ("all", [t for ts in attempts for t in ts]),
        ]:
            print(
                key,
                "timed",
                len(times),
                "p95",
                p95(times),
                "ge20",
                sum(t >= 20 for t in times),
                "ge30",
                sum(t >= 30 for t in times),
            )
        if phase == "repeat":
            for active in (True, False):
                for path in ("front", "worker", "fallback"):
                    subset = [
                        r
                        for r in rows
                        if bool(r["active"]) == active
                        and (
                            "front"
                            if r["hit"]
                            else "worker"
                            if r["worker"] == "hit"
                            else "fallback"
                        )
                        == path
                    ]
                    if subset:
                        print(
                            "active",
                            active,
                            path,
                            len(subset),
                            "body",
                            p95([r["ms"] for r in subset]),
                            "scheduled",
                            p95([r["scheduled_ms"] for r in subset]),
                        )
