"""Compare captured offline-corpus runs (capture_plugin.py output) case by case.

Usage: python compare_runs.py OUT.json RUN1.jsonl RUN2.jsonl [RUN3.jsonl ...]

For each case it compares, against the first run:
- response: the ResponseEvent body (what the gate reads), raw and with volatile keys removed
- events: every streamed event, with volatile keys removed
- llm_seq / llm_set: FakeLLM fixture keys in call order, and as a multiset
- graph_seq / graph_set, sdmx_seq / sdmx_set: upstream call digests, ordered and as a multiset
It also lists every key path whose value differed in the raw response (the volatile fields).
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys

VOLATILE = {"trace_id", "elapsed_ms", "timing_ms", "ms"}


def strip(value, path="", seen=None):
    if isinstance(value, dict):
        return {k: strip(v, f"{path}.{k}") for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [strip(v, f"{path}[]") for v in value]
    return value


def digest(value) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def diff_paths(a, b, path="") -> list[str]:
    if type(a) is not type(b):
        return [path or "<root>"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}")
            else:
                out.extend(diff_paths(a[k], b[k], f"{path}.{k}"))
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}[len]"]
        out = []
        for x, y in zip(a, b):
            out.extend(diff_paths(x, y, f"{path}[]"))
        return out
    return [] if a == b else [path or "<root>"]


def by_part(events: list) -> dict:
    """Events grouped by `variable_index`, order kept within each part: the stream with
    the interleaving of concurrent parts removed. Step events (progress) are left out."""
    groups: dict[str, list] = {}
    for event in events:
        if event.get("type") == "StepEvent":
            continue
        groups.setdefault(str(event.get("variable_index")), []).append(event)
    return groups


def load(path: str) -> dict[str, dict]:
    runs = {}
    for line in open(path, encoding="utf-8"):
        record = json.loads(line)
        runs[record["nodeid"]] = record
    return runs


def views(record: dict) -> dict:
    events = record.get("events") or []
    responses = [e for e in events if e.get("type") == "ResponseEvent"]
    raw = responses[0] if responses else None
    llm = [c["key"] for c in record.get("llm", [])]
    graph = [c["digest"] for c in record.get("graph", [])]
    sdmx = [c["digest"] for c in record.get("sdmx", [])]
    return {
        "response_raw": digest(raw),
        "response": digest(strip(raw)),
        "events": digest(strip(events)),
        "events_by_part": digest(by_part(strip(events))),
        "llm_seq": digest(llm),
        "llm_set": digest(sorted(llm)),
        "graph_seq": digest(graph),
        "graph_set": digest(sorted(graph)),
        "graph_set_sorted_args": digest(
            sorted(c.get("digest_sorted", c["digest"]) for c in record.get("graph", []))
        ),
        "sdmx_seq": digest(sdmx),
        "sdmx_set": digest(sorted(sdmx)),
        "materialise_set": digest(sorted(record.get("materialise", []))),
        "_raw": raw,
    }


def main() -> None:
    out_path, *paths = sys.argv[1:]
    runs = [load(p) for p in paths]
    base = runs[0]
    cases = sorted(set().union(*runs))
    differing: dict[str, dict[str, list[str]]] = {}
    volatile_paths: collections.Counter[str] = collections.Counter()
    missing = []
    for case in cases:
        if any(case not in run for run in runs):
            missing.append(case)
            continue
        v0 = views(base[case])
        for i, run in enumerate(runs[1:], start=1):
            vi = views(run[case])
            for field in v0:
                if field.startswith("_"):
                    continue
                if v0[field] != vi[field]:
                    differing.setdefault(case, {}).setdefault(field, []).append(paths[i])
            if v0["_raw"] is not None and vi["_raw"] is not None:
                for p in diff_paths(v0["_raw"], vi["_raw"]):
                    volatile_paths[p] += 1
    by_field = collections.Counter(f for d in differing.values() for f in d)
    summary = {
        "runs": paths,
        "cases_compared": len(cases) - len(missing),
        "cases_missing_in_some_run": missing,
        "cases_differing": len(differing),
        "differing_by_field": dict(by_field),
        "raw_response_paths_that_differed": dict(volatile_paths.most_common(50)),
        "differing": differing,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "differing"}, indent=1))
    for case, fields in list(differing.items())[:40]:
        print(case.split("[")[-1].rstrip("]"), sorted(fields))


if __name__ == "__main__":
    main()
