"""Which admitted provenances state a `lastDataRefreshDate`, by origin.

Reads the recorded origin catalogue build under
tests/fixtures/origin_catalogue_eval/versions/20261012T084113Z-21663d22: `provenances.json`
(every admitted provenance with its `data_commons` origin) and `source_documentation.json`
(each source-index entry with `last_update`, the newest child `lastDataRefreshDate`, see
`origin_catalogue.card_facts.source_documentation_of`). A provenance counts as dated when
an entry that lists it has a `last_update`. Also reports the dates of the provenances the
corpus families and production cards use most, and the recorded dev Spanner import table
(tests/fixtures/graph_release/raw_inputs/raw_inputs.json).

Run from /home/user/apis:
  /home/user/apis/.venv/bin/python docs/design-review/experiments/freshness/refresh_dates.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BUILD = ROOT / "tests/fixtures/origin_catalogue_eval/versions/20261012T084113Z-21663d22"
RAW = ROOT / "tests/fixtures/graph_release/raw_inputs/raw_inputs.json"
OUT = Path(__file__).with_name("refresh_dates.json")

WATCH = [
    "dc/base/WorldDevelopmentIndicators",
    "dc/base/WorldBankDatasets",
    "dc/base/UN_WHO",
    "dc/base/UN_SDG",
    "provenance/OECDCreditorReportingSystem",
    "provenance/OECDDAC1",
    "provenance/OECDDAC2A",
    "provenance/WorldBankInternationalDebtStatistics",
    "provenance/IMFWorldEconomicOutlook",
    "undata/p/SDG",
    "undata/p/WHO",
    "undata/p/UNICEF",
]


def main() -> None:
    provenances = json.loads((BUILD / "provenances.json").read_text())
    docs = json.loads((BUILD / "source_documentation.json").read_text())
    dated: dict[str, str | None] = {}
    for entry in docs:
        for prov in entry["provenances"]:
            prior = dated.get(prov)
            dated[prov] = entry["last_update"] or prior
    by_origin: dict[str, Counter[str]] = {}
    for row in provenances:
        origin = row["data_commons"]
        counter = by_origin.setdefault(origin, Counter())
        counter["admitted"] += 1
        if row["id"] not in dated:
            counter["no_documentation_entry"] += 1
        elif dated[row["id"]]:
            counter["dated"] += 1
        else:
            counter["undated"] += 1
    watch = {ref: dated.get(ref, "absent from documentation") for ref in WATCH}

    raw = json.loads(RAW.read_text())["tables"]
    imports = raw["imports"]["rows"]
    facets = raw["facets"]["rows"]
    spanner = {
        "imports": len(imports),
        "imports_with_version": sum(1 for row in imports if row[1]),
        "imports_with_version_names": [row[0] for row in imports if row[1]],
        "facets": len(facets),
        "facets_naming_import": sum(1 for row in facets if "importName" in json.loads(row[1])),
    }
    result = {
        "catalogue_build": BUILD.name,
        "by_origin": {k: dict(v) for k, v in by_origin.items()},
        "watched": watch,
        "dev_spanner_snapshot": spanner,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
