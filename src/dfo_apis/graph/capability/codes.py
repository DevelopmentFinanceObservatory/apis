"""Graph-owned `node_not_held` code and the shared platform codes used by Graph doors."""

from __future__ import annotations

from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE

GRAPH_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "node_not_held": (
        "Node Not Held",
        "This deployment's graph does not hold the requested node.",
    ),
}

# Node maps oversized dcids to `request_invalid` and DCP failures to
# `upstream_error` or `service_unavailable`. Resolve maps DCP failures the
# same way. Request validation yields `request_invalid` or, for a forbidden
# `schema_version`, `unsupported_schema_version`. The node, members, sources,
# resolve and schema doors answer `timeout` for a graph read or a schema build
# past its deadline. The schema door answers `internal_error` for a truncated
# term listing or a node view past its byte cap, and `not_found` for an origin
# it does not serve or a node absent from every deployment.
SHARED_PLATFORM_CODES: frozenset[str] = frozenset(
    {
        "request_invalid",
        "upstream_error",
        "service_unavailable",
        "unsupported_schema_version",
        "timeout",
        "internal_error",
        "not_found",
    }
)
if not frozenset(PLATFORM_CODE_CATALOGUE) >= SHARED_PLATFORM_CODES:
    raise AssertionError(
        f"SHARED_PLATFORM_CODES names code(s) "
        f"{sorted(SHARED_PLATFORM_CODES - frozenset(PLATFORM_CODE_CATALOGUE))} absent from "
        "PLATFORM_CODE_CATALOGUE"
    )
