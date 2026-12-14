"""Export the indexed families from a release's code index for review before cutover."""

import argparse
import gzip
import json
from pathlib import Path

from dfo_apis.datasets.identities.v2 import FIVE_TUPLE_FIELDS, Taxonomy
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index


def export_taxonomy(payload: dict, release: str) -> dict:
    """Derive deterministic property and placement rules on one fixed graph release."""
    if not release.strip():
        raise ValueError("A named release is required")
    index = parse_index(payload)
    families: list[dict] = []
    for shape, group in index.families_by_five_tuple.items():
        key = "|".join(getattr(shape, field) or "" for field in FIVE_TUPLE_FIELDS)
        for family in group:
            datasets = sorted(family.datasets)
            if not datasets:
                raise ValueError(f"No dataset for {key}")
            rules = [dict(index.datasets[name].invariants or {}) for name in datasets]
            if any(rule != rules[0] for rule in rules):
                raise ValueError(f"Dataset invariants disagree for {key}")
            families.append(
                {
                    "id": f"{datasets[0]}@{key}",
                    "five_tuple": key,
                    "properties": sorted(family.properties),
                    "datasets": datasets,
                    "invariants": rules[0],
                    "key_sets": sorted(sorted(keys) for keys in family.key_sets),
                }
            )
    result = {
        "release": release,
        "content_hash": payload["stamp"]["content_hash"],
        "families": sorted(families, key=lambda item: item["id"]),
    }
    Taxonomy.model_validate(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    with gzip.open(args.index, "rt", encoding="utf-8") as stream:
        print(
            json.dumps(export_taxonomy(json.load(stream), args.release), indent=2, sort_keys=True)
        )
