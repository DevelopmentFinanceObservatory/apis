"""Compare E2 runs: for each variation, how many fixture definitions keep their content
version, canonical Parquet bytes, CSV bytes, statistics Parquet bytes and facts.

Usage: .venv/bin/python docs/design-review/experiments/rebuild-determinism/compare.py RUNS_DIR
Writes results.json beside this script and prints a table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = Path(sys.argv[1])
HERE = Path(__file__).parent

# Variation -> the run it is compared with.
PAIRS = {
    "base_b": "base_a",
    "seed_1": "base_a",
    "seed_random": "base_a",
    "rows_reversed": "base_a",
    "facets_reversed": "base_a",
    "labels_edited": "base_a",
    "release_alt": "base_a",
    "clock_2031": "base_a",
    "window_open_clock_2020": "window_open",
    "window_open_clock_2031": "window_open",
}

# Facts keys left out of the facts comparison because they name the run, not the data.
_RUN_KEYS = {"artifacts", "trace", "series_coverage_stamp", "retention", "url"}


def _case(record: dict) -> str:
    return record["case"].split("[", 1)[1].rstrip("]")


def _files(record: dict) -> dict[str, str]:
    out = {}
    for obj in record.get("objects", []):
        if obj["kind"] == "parquet" and obj["parquet"]["kv_keys"] == ["ARROW:schema"]:
            out["canonical_parquet"] = obj["digest"]
            out["canonical_parquet_body"] = obj["parquet"]["body_sha256"]
            out["created_by"] = obj["parquet"]["created_by"]
        elif obj["kind"] == "parquet":
            out["statistics_parquet"] = obj["digest"]
        elif obj["kind"] == "text":
            out["csv"] = obj["digest"]
    return out


def _facts(record: dict) -> str:
    mint = {k: v for k, v in record.get("mint", {}).items() if k not in _RUN_KEYS}
    return json.dumps(mint, sort_keys=True)


def load(name: str) -> dict[tuple[str, int], dict]:
    path = RUNS / f"{name}.jsonl"
    rows = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        rows[(_case(record), record["build"])] = record
    return rows


def compare(a: dict, b: dict) -> dict[str, bool]:
    fa, fb = _files(a), _files(b)
    return {
        "content_version": a.get("content_version") == b.get("content_version"),
        "canonical_parquet": fa.get("canonical_parquet") == fb.get("canonical_parquet"),
        "csv": fa.get("csv") == fb.get("csv"),
        "statistics_parquet": fa.get("statistics_parquet") == fb.get("statistics_parquet"),
        "facts": _facts(a) == _facts(b),
        "trace_graph_revision": a.get("mint", {}).get("trace", {}).get("graph_revision")
        == b.get("mint", {}).get("trace", {}).get("graph_revision"),
    }


def tally(pairs: list[tuple[dict, dict]]) -> dict:
    keys = [
        "content_version",
        "canonical_parquet",
        "csv",
        "statistics_parquet",
        "facts",
        "trace_graph_revision",
    ]
    counts = dict.fromkeys(keys, 0)
    changed: dict[str, list[str]] = {k: [] for k in keys}
    for a, b in pairs:
        result = compare(a, b)
        for k in keys:
            if result[k]:
                counts[k] += 1
            else:
                changed[k].append(_case(a))
    return {"cases": len(pairs), "kept": counts, "changed": changed}


def main() -> None:
    results = {}
    names = {p.stem for p in RUNS.glob("*.jsonl")}
    for name in sorted(names):
        rows = load(name)
        cases = sorted({case for case, _ in rows})
        within = [(rows[(c, 0)], rows[(c, 1)]) for c in cases if (c, 1) in rows]
        results[f"{name}: build 0 vs build 1 in one process"] = tally(within)
    for variation, reference in PAIRS.items():
        if variation not in names or reference not in names:
            continue
        a, b = load(reference), load(variation)
        cases = sorted({case for case, _ in a} & {case for case, _ in b})
        results[f"{variation} vs {reference} (build 0)"] = tally(
            [(a[(c, 0)], b[(c, 0)]) for c in cases]
        )
    (HERE / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    header = f"{'comparison':58} cases  cv  parquet  csv  stats  facts  graph_rev"
    print(header)
    for label, r in results.items():
        k = r["kept"]
        print(
            f"{label:58} {r['cases']:5} {k['content_version']:3} {k['canonical_parquet']:8}"
            f" {k['csv']:4} {k['statistics_parquet']:6} {k['facts']:6} {k['trace_graph_revision']:10}"
        )


if __name__ == "__main__":
    main()
