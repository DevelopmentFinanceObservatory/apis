"""Count which source class each fixture and corpus definition reads.

Three counts, each printed and written to sources.json beside this script:

1. corpus: every case in corpus/*.yaml. A case's measure families are every `family` and
   `include_families` value under its `expect`, and each family's `origin` and `dataset`
   come from corpus/families/*.yaml. An inline `provenance`/`origin` override counts too.
   A case is classed by the set of origins its families name: dfo, base, un_system, a mix,
   or none (a refusal or a case that asserts no measure).
2. download_mints: tests/fixtures/download_mints/manifests.json, one recorded mint per case,
   classed by the provenance prefix of its candidate facets and of the facet it served.
3. mentions: every distinct provenance ref in tests/ (all text files), classed by prefix.

Run: /home/user/apis/.venv/bin/python docs/design-review/experiments/freshness/count_sources.py
from /home/user/apis.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).with_name("sources.json")


def origin_of_ref(ref: str) -> str:
    if ref.startswith("undata/"):
        return "un_system"
    if ref.startswith("dc/base/") or ref.startswith("dc/s/"):
        return "base"
    if ref.startswith(("provenance/", "dataset/")):
        return "dfo"
    return "other"


def load_families() -> dict[str, dict]:
    families: dict[str, dict] = {}
    for path in sorted((ROOT / "corpus" / "families").glob("*.yaml")):
        families.update(yaml.safe_load(path.read_text()) or {})
    return families


def walk_measures(node, families, found_families, found_origins):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "family" or key == "include_families":
                ids = [value] if isinstance(value, str) else (value or [])
                for fid in ids:
                    if isinstance(fid, str):
                        found_families.add(fid)
            elif (
                key == "origin" and isinstance(value, str) and value in {"dfo", "base", "un_system"}
            ):
                found_origins.add(value)
            elif key == "dataset" and isinstance(value, str):
                found_origins.add(origin_of_ref(value))
            walk_measures(value, families, found_families, found_origins)
    elif isinstance(node, list):
        for item in node:
            walk_measures(item, families, found_families, found_origins)


def corpus_counts() -> dict:
    families = load_families()
    by_class: Counter[str] = Counter()
    by_dataset: Counter[str] = Counter()
    family_origin = Counter(f["origin"] for f in families.values())
    family_dataset = Counter(str(f["dataset"]) for f in families.values())
    cases = 0
    for path in sorted((ROOT / "corpus").glob("*.yaml")):
        for case in yaml.safe_load(path.read_text()) or []:
            cases += 1
            fams: set[str] = set()
            origins: set[str] = set()
            walk_measures(case.get("expect", {}), families, fams, origins)
            for fid in fams:
                fam = families.get(fid)
                if fam is not None:
                    origins.add(fam["origin"])
                    by_dataset[str(fam["dataset"])] += 1
            origins.discard("other")
            label = "+".join(sorted(origins)) if origins else "none"
            by_class[label] += 1
    with_measure = cases - by_class["none"]
    share = {}
    for origin in ("dfo", "base", "un_system"):
        n = sum(v for k, v in by_class.items() if origin in k.split("+"))
        share[origin] = {
            "cases_touching": n,
            "share_of_cases_with_measure": round(n / with_measure, 3),
        }
    return {
        "cases": cases,
        "cases_with_measure": with_measure,
        "by_origin_set": dict(by_class.most_common()),
        "share_touching_origin": share,
        "families_by_origin": dict(family_origin),
        "families_by_dataset": dict(family_dataset.most_common()),
        "case_family_refs_by_dataset": dict(by_dataset.most_common()),
    }


def download_mint_counts() -> dict:
    data = json.loads((ROOT / "tests/fixtures/download_mints/manifests.json").read_text())
    rows = []
    for case in data["cases"]:
        if "series" not in case:
            # A bulk ODA mint (DAC/CRS tables, a DFO import). A converting one also reads
            # the DFO rate tables (`materialise.recipe_bodies`).
            rows.append(
                {
                    "name": case["name"],
                    "stat_var": "bulk ODA",
                    "candidate_origins": ["dfo"],
                    "first_candidate": "provenance/OECD (bulk)",
                    "converts": case["converts"],
                }
            )
            continue
        provs = [f["provenance_id"] for f in case["series"]["facets"]]
        rows.append(
            {
                "name": case["name"],
                "stat_var": case["series"]["stat_var"],
                "candidate_origins": sorted({origin_of_ref(p) for p in provs}),
                "first_candidate": provs[0] if provs else None,
                "converts": case["converts"],
            }
        )
    first = Counter(origin_of_ref(r["first_candidate"]) for r in rows if r["first_candidate"])
    return {"cases": len(rows), "first_candidate_origin": dict(first), "rows": rows}


REF = re.compile(r"(?<![A-Za-z0-9_/])((?:provenance|dataset|dc/base|undata/p)/[A-Za-z0-9_.\-]+)")


def mention_counts() -> dict:
    refs: set[str] = set()
    for path in (ROOT / "tests").rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.suffix not in {".py", ".json", ".yaml", ".yml", ".jsonl", ".txt", ".csv"}:
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        refs.update(REF.findall(text))
    by_origin = Counter(origin_of_ref(r) for r in refs)
    return {"distinct_refs": len(refs), "by_origin": dict(by_origin)}


def main() -> None:
    result = {
        "corpus": corpus_counts(),
        "download_mints": download_mint_counts(),
        "test_mentions": mention_counts(),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in result.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
