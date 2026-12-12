"""Derive the fixed slot taxonomy for the identity version 2 prototype from the code.

Sources, all checked in to /home/user/apis:
- the code index export fixture `tests/fixtures/code_index/index.json.gz` (dev graph,
  exported 2026-10-13), parsed with the repository's own loader: each five-tuple's
  families (`CodeIndex.families_by_five_tuple`), their constraint properties and their
  datasets in serving order;
- the dataset declarations' invariants (`code_index.declarations`, read through the same
  parsed index);
- `search.engine.axis.AXIS_OVERRIDES`, the fixed property-to-axis table.

Output: taxonomy.json beside this script. The prototype reads only that file.

Run (from /home/user/apis):
  .venv/bin/python docs/design-review/experiments/identity-v2/build_taxonomy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APIS = Path("/home/user/apis")
sys.path.insert(0, str(APIS / "tests" / "code_index"))

from support import INDEX_FIXTURE, load_index  # noqa: E402

import importlib.util  # noqa: E402

_axis_spec = importlib.util.spec_from_file_location(
    "axis_standalone", APIS / "src" / "search" / "engine" / "axis.py"
)
_axis = importlib.util.module_from_spec(_axis_spec)
_axis_spec.loader.exec_module(_axis)
AXIS_OVERRIDES = _axis.AXIS_OVERRIDES

FIVE = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)


def five_key(ft) -> str:
    return "|".join(getattr(ft, f) or "" for f in FIVE)


def main() -> None:
    index = load_index(INDEX_FIXTURE)
    families = []
    for ft, fams in index.families_by_five_tuple.items():
        for rank, fam in enumerate(fams):
            datasets = list(fam.datasets)
            invariants = {}
            for ds in datasets:
                decl = index.datasets.get(ds)
                if decl is not None and decl.invariants:
                    invariants.update(dict(decl.invariants))
            families.append(
                {
                    "five_tuple": five_key(ft),
                    "rank": rank,
                    "id": f"{(datasets[0] if datasets else 'undeclared').split('/')[-1]}"
                    f"@{five_key(ft)}",
                    "properties": sorted(fam.properties),
                    "key_sets": sorted(sorted(k) for k in fam.key_sets),
                    "datasets": datasets,
                    "invariants": invariants,
                }
            )
    families.sort(key=lambda f: (f["five_tuple"], f["rank"]))
    taxonomy = {
        "taxonomy_version": 1,
        "append_only": True,
        "source": {
            "code_index_fixture": str(INDEX_FIXTURE.relative_to(APIS)),
            "exported_at": index_stamp(INDEX_FIXTURE),
            "axis_overrides": "src/search/engine/axis.py AXIS_OVERRIDES",
        },
        "five_tuple_fields": list(FIVE),
        "families": families,
        "axis_overrides": dict(sorted(AXIS_OVERRIDES.items())),
        "excluded_axes": ["when", "where", "source"],
    }
    out = HERE / "taxonomy.json"
    out.write_text(json.dumps(taxonomy, indent=1, sort_keys=False) + "\n")
    print(
        f"{len(families)} families over "
        f"{len({f['five_tuple'] for f in families})} five-tuples -> {out}"
    )


def index_stamp(path: Path) -> str:
    import gzip

    return json.loads(gzip.decompress(path.read_bytes()))["stamp"]["exported_at"]


if __name__ == "__main__":
    main()
