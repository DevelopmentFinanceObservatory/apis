"""Regenerate graph-derived region and place-type exports.

`regions` maps resolvekit subregions and continents to graph dcids via `/v2/resolve`.
`place-types` lists `Place` and every class below it by `subClassOf`, sorted, which
`dfo_data_tools.indexes.entity_resolution.types.entity_kind` classes as places.

Every command requires `SEARCH_GRAPH_BASE` and reads the live graph. Output JSON is stable.
The organisations and DAC aggregates the resolver names come from the served graph release's
`entities` part (`dfo_data_tools.indexes.entity_resolution.pack.entities`). Maintainers author `curated_aliases.json` by hand.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    DUPLICATE_LONE_NODE_READS_ENV,
    duplicate_lone_node_reads_from_env,
)
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_PLACE_TYPES_OUT = (
    _REPO_ROOT
    / "packages"
    / "dfo-data-tools"
    / "src"
    / "dfo_data_tools"
    / "indexes"
    / "entity_resolution"
    / "data"
    / "place_types.json"
)
_DEFAULT_REGIONS_OUT = (
    _REPO_ROOT
    / "packages"
    / "dfo-data-tools"
    / "src"
    / "dfo_data_tools"
    / "indexes"
    / "entity_resolution"
    / "data"
    / "region_ids.json"
)

_SUBREGION_TYPE_OF = "UNGeoRegion"
_CONTINENT_TYPE_OF = "Continent"
_TYPE_OF_BY_ENTITY_TYPE = {
    "geo.subregion": _SUBREGION_TYPE_OF,
    "geo.continent": _CONTINENT_TYPE_OF,
}

# The arcs a region's name is matched on, in order. Resolvekit's subregions are UN M49's, so the
# UN's own label (`unDataLabel`) comes first: the graph's `description` and `name` for "Central
# America" reach the US Census node `CentralAmericaExceptMexico`, while the M49 subregion, Mexico
# included, is `CentralAmerica`. Continents are Wikidata's and carry no UN label of their own.
_ARCS_BY_ENTITY_TYPE = {
    "geo.subregion": ("unDataLabel", "description", "name"),
    "geo.continent": ("description", "name"),
}


def _graph_base_url() -> str:
    base = os.environ.get("SEARCH_GRAPH_BASE", "").strip()
    if not base:
        raise SystemExit(
            "SEARCH_GRAPH_BASE must be set -- this script always talks to the "
            "live graph, for both the regions and place-types subcommands."
        )
    return base


def _resolve_via_arc(client: httpx.Client, *, name: str, arc: str, type_of: str) -> str | None:
    body = client.post(
        "/v2/resolve", json={"nodes": [name], "property": f"<-{arc}{{typeOf:{type_of}}}->dcid"}
    )
    body.raise_for_status()
    payload = body.json()
    entities = payload.get("entities", [])
    if not entities:
        return None
    candidates = entities[0].get("candidates", [])
    if not candidates:
        return None
    return candidates[0].get("dcid")


def _iter_resolvekit_region_entities() -> list[tuple[str, str, str]]:
    """Return region rows from resolvekit's bundled modules, sorted by id.

    Each row is `(resolvekit_id, entity_type, canonical_name)`.
    """
    import sqlite3

    os.environ.setdefault("RESOLVEKIT_OFFLINE", "1")
    from resolvekit.core.module_registry import get_module_path

    rows: list[tuple[str, str, str]] = []
    for module_id in ("geo.regions", "geo.continents"):
        module_dir = get_module_path(module_id)
        db_files = sorted(module_dir.glob("*.sqlite"))
        if len(db_files) != 1:
            raise SystemExit(f"expected exactly one *.sqlite under {module_dir}, found {db_files}")
        conn = sqlite3.connect(db_files[0])
        try:
            cursor = conn.execute(
                "SELECT entity_id, entity_type, canonical_name FROM entities "
                "WHERE entity_type IN ('geo.subregion', 'geo.continent')"
            )
            rows.extend(cursor.fetchall())
        finally:
            conn.close()
    rows.sort(key=lambda row: row[0])
    return rows


def export_regions(*, graph_base_url: str, token: str | None) -> list[dict]:
    """Map each resolvekit region's canonical name to a graph dcid.

    Try the typed arcs in `_ARCS_BY_ENTITY_TYPE` order, keeping the first match.

    Unresolved rows carry `dcid: null` for reporting.
    """
    headers = {"Content-Type": "application/json"}
    if token:
        headers["x-graph-token"] = token
    client = httpx.Client(
        base_url=f"{graph_base_url}/core/api",
        headers=headers,
        timeout=30.0,
        auth=cloud_run_auth(),
    )
    rows = []
    try:
        for resolvekit_id, entity_type, name in _iter_resolvekit_region_entities():
            type_of = _TYPE_OF_BY_ENTITY_TYPE[entity_type]
            dcid = None
            for arc in _ARCS_BY_ENTITY_TYPE[entity_type]:
                dcid = _resolve_via_arc(client, name=name, arc=arc, type_of=type_of)
                if dcid is not None:
                    break
            rows.append({"resolvekit_id": resolvekit_id, "name": name, "dcid": dcid})
    finally:
        client.close()
    return rows


_PLACE_ROOT = "Place"


def export_place_types(reader: GraphClient, *, max_results: int = 1000) -> list[str]:
    """`Place` and every class below it, read one `<-subClassOf` level at a time, sorted.

    Raise `SystemExit` if any level's subclass list comes back incomplete."""
    found = {_PLACE_ROOT}
    frontier = [_PLACE_ROOT]
    while frontier:
        subclasses = reader.node_subjects_many(
            frontier, property="subClassOf", max_results=max_results
        )
        incomplete = sorted(
            dcid for dcid, (_, coverage) in subclasses.items() if coverage != "complete"
        )
        if incomplete:
            raise SystemExit(f"subclass lists of {incomplete} are incomplete -- raise max_results")
        frontier = sorted({d for dcids, _ in subclasses.values() for d in dcids} - found)
        found.update(frontier)
    return sorted(found)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cmd_place_types(args: argparse.Namespace) -> None:
    base = _graph_base_url()
    reader = GraphClient(
        base_url=f"{base}/core/api",
        token=os.environ.get("SEARCH_GRAPH_TOKEN"),
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(DUPLICATE_LONE_NODE_READS_ENV),
    )
    try:
        types = export_place_types(reader)
    finally:
        reader.close()
    _write_json(Path(args.out), types)
    print(f"wrote {len(types)} place types to {args.out}", file=sys.stderr)


def _cmd_regions(args: argparse.Namespace) -> None:
    base = _graph_base_url()
    rows = export_regions(graph_base_url=base, token=os.environ.get("SEARCH_GRAPH_TOKEN"))
    _write_json(Path(args.out), rows)
    null_rows = [row["name"] for row in rows if row["dcid"] is None]
    print(f"wrote {len(rows)} region rows to {args.out}", file=sys.stderr)
    if null_rows:
        print(f"unmapped region names ({len(null_rows)}): {null_rows}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    regions_parser = subparsers.add_parser("regions", help="export region_ids.json")
    regions_parser.add_argument("--out", default=str(_DEFAULT_REGIONS_OUT))
    regions_parser.set_defaults(func=_cmd_regions)

    place_types_parser = subparsers.add_parser("place-types", help="export place_types.json")
    place_types_parser.add_argument("--out", default=str(_DEFAULT_PLACE_TYPES_OUT))
    place_types_parser.set_defaults(func=_cmd_place_types)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
