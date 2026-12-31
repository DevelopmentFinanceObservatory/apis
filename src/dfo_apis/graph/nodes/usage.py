"""Build the `usage` object of a source's documentation. Both entries are null for every dcid.

A runnable sample needs a `StatVar`. `GET /v2/graph/node/members?id=&relation=variable` lists
the variables the code index associates with a Dataset or Provenance, which the documentation
read does not consult. Both entries are listed in `UNCONDITIONAL_GAPS`.
"""

from __future__ import annotations

from dfo_apis.graph.nodes.source_models import Usage


def usage_document() -> Usage:
    """Return `Usage()` with both entries null."""
    return Usage()
