"""Record the graph `description` of every World Bank WDI and IDS StatVar for the
`world_bank_definition` test.

It pages every `StatisticalVariable`, about 10 minutes. Needs `SEARCH_GRAPH_BASE`, and takes
`SEARCH_GRAPH_TOKEN`.

Usage:
    uv run --env-file .env python scripts/record_world_bank_descriptions.py
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.transport import NODE_PATH
from dfo_data_tools.description.words.world_bank import WORLD_BANK_NAMESPACE
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    DUPLICATE_LONE_NODE_READS_ENV,
    duplicate_lone_node_reads_from_env,
)

_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "data_tools"
    / "description"
    / "fixtures"
    / "world_bank_descriptions.json.gz"
)
_IDS = "provenance/WorldBankInternationalDebtStatistics"
_MAX_PAGES = 5_000


def _stat_vars(client: GraphClient) -> tuple[list[str], list[str]]:
    wdi: set[str] = set()
    ids: set[str] = set()
    token: str | None = None
    for _ in range(_MAX_PAGES):
        payload: dict = {"nodes": ["StatisticalVariable"], "property": "<-typeOf"}
        if token is not None:
            payload["nextToken"] = token
        body = client.post(NODE_PATH, payload)
        arcs = body.get("data", {}).get("StatisticalVariable", {}).get("arcs", {})
        for node in arcs.get("typeOf", {}).get("nodes", []):
            dcid = node.get("dcid", "")
            if dcid.startswith(WORLD_BANK_NAMESPACE):
                wdi.add(dcid)
            elif node.get("provenanceId") == _IDS:
                ids.add(dcid)
        token = body.get("nextToken")
        if token is None:
            return sorted(wdi), sorted(ids)
    raise SystemExit(f"StatisticalVariable still paging after {_MAX_PAGES} pages")


def main() -> None:
    base = os.environ.get("SEARCH_GRAPH_BASE", "").strip()
    if not base:
        print("SEARCH_GRAPH_BASE must be set; this script has no offline mode.", file=sys.stderr)
        raise SystemExit(1)
    client = GraphClient(
        base_url=f"{base}/core/api",
        token=os.environ.get("SEARCH_GRAPH_TOKEN"),
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(DUPLICATE_LONE_NODE_READS_ENV),
    )
    wdi, ids = _stat_vars(client)
    if not wdi or not ids:
        raise SystemExit(f"read {len(wdi)} WDI and {len(ids)} IDS StatVars; expected both")
    recorded = {}
    for group, dcids in (("wdi", wdi), ("ids", ids)):
        arcs = client.node_arcs_many(dcids, properties=["description"])
        recorded[group] = {
            dcid: list((arcs.get(dcid) or {}).get("description", ())) for dcid in dcids
        }
    _FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(recorded, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    _FIXTURE.write_bytes(gzip.compress(body.encode("utf-8"), mtime=0))
    print(f"recorded {len(wdi)} WDI and {len(ids)} IDS StatVars to {_FIXTURE}")


if __name__ == "__main__":
    main()
