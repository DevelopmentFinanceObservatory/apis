"""Export the indexed families from a release's code index for review before cutover."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS, Taxonomy
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.release.format import Manifest


def export_taxonomy(payload: dict, release: str) -> dict:
    """Derive deterministic property and placement rules on one fixed graph release."""
    if not release.strip():
        raise ValueError("A named release is required")
    index = parse_index(payload)
    # Match the source replaced by Search scope edits. A recipe with several
    # tables can only be placed by a unique bilateral component.
    anchors = {}
    for ref in DECLARED_COMPOSITES:
        recipe = index.composite(ref)
        if recipe is None:
            continue
        tables = {r.dataset for r in recipe.components}
        if len(tables) > 1 and recipe.kind == "stacked":
            tables = {r.dataset for r in recipe.components if r.role == "bilateral"}
        if len(tables) == 1:
            anchors[ref] = next(iter(tables))
    families: list[dict] = []
    for shape, group in index.families_by_five_tuple.items():
        key = "|".join(getattr(shape, field) or "" for field in FIVE_TUPLE_FIELDS)
        for family in group:
            datasets = sorted(family.datasets)
            # A family has at most one unpublished group per five-tuple.
            # An undeclared provenance cannot prove a fixed value.
            rules = {
                name: dict(decl.invariants or {}) if (decl := index.datasets.get(name)) else {}
                for name in datasets
            }
            common = next(iter(rules.values()), {})
            distinct = any(rule != common for rule in rules.values())
            families.append(
                {
                    "id": f"{datasets[0] if datasets else ''}@{key}",
                    "five_tuple": key,
                    "properties": sorted(family.properties),
                    "datasets": datasets,
                    "composite_sources": sorted(
                        ref for ref, table in anchors.items() if table in datasets
                    ),
                    "members": {
                        member: name
                        for name in datasets
                        for member in index.provenances_of(name)
                        if member != name
                    },
                    "invariants": {} if distinct else common,
                    "dataset_invariants": rules if distinct else {},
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


def export_release(index: Path, manifest: Path) -> dict:
    """Verify the compressed code index against the named release before export."""
    release = Manifest.from_json(manifest.read_bytes())
    parts = [part for part in release.parts if part.name == "code_index_blocks"]
    raw = index.read_bytes()
    if len(parts) != 1 or hashlib.sha256(raw).hexdigest() != parts[0].sha256:
        raise ValueError("Code index does not match the release manifest")
    return export_taxonomy(json.loads(gzip.decompress(raw)), release.release_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_release(args.index, args.manifest), indent=2, sort_keys=True))
