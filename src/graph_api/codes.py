"""Graph-owned `node_not_held` code and the shared platform codes used by Graph doors.

The platform owns `not_found`, `method_not_allowed`, `timeout` and `internal_error` on every
route. A Graph endpoint maps those its routes classify themselves: `graph.schema_node` maps
`not_found`, `timeout` and `internal_error`, which `GET /api/graph/schema/node/{dcid}` raises
with a reason in `cause.code`; `graph.schema_check` maps `timeout` and `internal_error`; and
`graph.node`, `graph.nodes`, `graph.members`, `graph.documentation` and `graph.resolve` map
`timeout`, for a graph read past the route's deadline.
"""

from __future__ import annotations

from dfo_platform.codes import PLATFORM_CODE_CATALOGUE

GRAPH_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "node_not_held": (
        "Node Not Held",
        "This deployment's graph does not hold the requested node.",
    ),
}

# Node maps oversized dcids to `request_invalid` and DCP failures to
# `upstream_error` or `service_unavailable`. Resolve maps DCP failures the
# same way. Request validation yields `request_invalid` or, for a forbidden
# `schema_version`, `unsupported_schema_version`. The schema node view
# answers a node no deployment holds `not_found`, a view past its byte cap or
# a paged read that does not advance `internal_error`, and a read past its
# deadline `timeout`. The schema check answers a build or read past its deadline
# `timeout` and a build refused as incomplete `internal_error`.
SHARED_PLATFORM_CODES: frozenset[str] = frozenset(
    {
        "request_invalid",
        "upstream_error",
        "service_unavailable",
        "unsupported_schema_version",
        "not_found",
        "internal_error",
        "timeout",
    }
)
if not frozenset(PLATFORM_CODE_CATALOGUE) >= SHARED_PLATFORM_CODES:
    raise AssertionError(
        f"SHARED_PLATFORM_CODES names code(s) "
        f"{sorted(SHARED_PLATFORM_CODES - frozenset(PLATFORM_CODE_CATALOGUE))} absent from "
        "PLATFORM_CODE_CATALOGUE"
    )
