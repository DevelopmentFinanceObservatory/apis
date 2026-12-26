"""Compare the public and v2 adapters while both route groups are installed."""

import pytest

from dfo_apis.graph.operations.schema import SchemaReadFailed
from dfo_apis.graph.reads.deps import GraphDepsNotSet
from dfo_apis.v2 import graph as graph_routes
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError


@pytest.mark.parametrize(
    ("error", "detail", "retry"),
    [
        ("not_ready", "the Graph surface has not finished starting; retry", None),
        ("busy", "the Graph surface is busy; retry", "1"),
        ("shutdown", "the Graph surface is shutting down; retry", None),
    ],
)
def test_runtime_failures_keep_v1_and_v2_error_details(error, detail, retry):
    from dfo_apis.graph.app import _classify_runtime_exception
    from dfo_apis.graph.reads.deps import DcpExecutorSaturated, DcpExecutorShutDown
    from dfo_apis.v2.problems import ProblemError

    exc = {
        "not_ready": GraphDepsNotSet,
        "busy": DcpExecutorSaturated,
        "shutdown": DcpExecutorShutDown,
    }[error]()
    v1 = _classify_runtime_exception(exc)
    assert v1 is not None
    assert (v1.status, v1.code, v1.detail) == (503, "service_unavailable", detail)
    assert (v1.headers or {}).get("Retry-After") == retry

    class Cell:
        def get(self):
            raise exc

    with pytest.raises(ProblemError) as raised, graph_routes._read(Cell()):
        pass
    assert (raised.value.code, raised.value.detail) == ("service_unavailable", detail)
    assert (raised.value.headers or {}).get("Retry-After") == retry


@pytest.mark.parametrize(
    ("error", "v1_status", "v1_code", "v2_code", "detail"),
    [
        (
            GraphDeadlineExceededError("deadline"),
            504,
            "timeout",
            "deadline_exceeded",
            "the request's deadline expired during a graph read; retry",
        ),
        (
            GraphReadError("denied", upstream_status=403),
            502,
            "upstream_error",
            "upstream_error",
            None,
        ),
        (
            GraphReadError("down", upstream_status=500),
            503,
            "service_unavailable",
            "service_unavailable",
            None,
        ),
        (GraphReadError("down"), 503, "service_unavailable", "service_unavailable", None),
    ],
)
def test_resolve_refusals_map_at_both_http_edges(error, v1_status, v1_code, v2_code, detail):
    from dfo_apis.graph.doors.resolve import classify_resolve_exception

    v1 = classify_resolve_exception(error)
    v2 = graph_routes._classify_resolve(error)
    assert v1 is not None and v2 is not None
    assert (v1.status, v1.code, v1.detail) == (v1_status, v1_code, detail)
    assert (v2.code, v2.detail) == (v2_code, detail)


@pytest.mark.parametrize("delay", [None, 2.2])
def test_schema_search_rate_limit_preserves_both_edges(delay):
    import math

    from dfo_apis.graph.doors.schema_search import classify_schema_search_exception
    from dfo_apis.graph.operations.schema import GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
    from dfo_apis.graph.operations.schema_search import SchemaSearchRateLimited

    exc = SchemaSearchRateLimited(delay)
    expected = math.ceil(delay if delay is not None else GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS)
    v1 = classify_schema_search_exception(exc)
    v2 = graph_routes._classify_schema_search(exc)
    assert v1 is not None and v2 is not None
    assert (v1.status, v1.code, v1.cause.code, v1.headers["Retry-After"]) == (
        503,
        "service_unavailable",
        "upstream_rate_limited",
        str(expected),
    )
    assert (v2.code, v2.cause, v2.retry_after, v2.headers["Retry-After"]) == (
        "service_unavailable",
        "upstream_rate_limited",
        expected,
        str(expected),
    )


def test_schema_search_unavailable_preserves_both_edges():
    from dfo_apis.graph.doors.schema_search import classify_schema_search_exception
    from dfo_apis.graph.operations.schema_search import SchemaSearchUnavailable

    exc = SchemaSearchUnavailable(["labels"])
    v1 = classify_schema_search_exception(exc)
    v2 = graph_routes._classify_schema_search(exc)
    assert v1 is not None and v2 is not None
    assert (v1.status, v1.code, v1.detail) == (503, "service_unavailable", str(exc))
    assert (v2.code, v2.detail) == ("service_unavailable", str(exc))


def test_variable_refusals_preserve_both_edges():
    from dfo_apis.graph.doors.variables import classify_variables_exception
    from dfo_apis.graph.operations.members import ListRequestInvalid
    from dfo_apis.graph.operations.variables import FilterNotHeld, VariablesNotServed

    for exc, status, old_code, new_code, parameter, cause in [
        (
            ListRequestInvalid("/cursor", "bad cursor"),
            400,
            "request_invalid",
            "request_invalid",
            "page_token",
            None,
        ),
        (FilterNotHeld("/source", "missing"), 404, "node_not_held", "not_found", "source", None),
        (VariablesNotServed(), 404, "not_found", "not_found", None, "origin_not_served"),
    ]:
        v1 = classify_variables_exception(exc)
        v2 = graph_routes._classify_variables(exc)
        assert v1 is not None and v2 is not None
        assert (v1.status, v1.code, v1.detail) == (status, old_code, str(exc))
        assert (v2.code, v2.detail, v2.parameter, v2.cause) == (
            new_code,
            str(exc),
            parameter,
            cause,
        )
        assert (v1.cause.code if v1.cause else None) == cause


def test_source_refusals_preserve_both_edges():
    from dfo_apis.graph.doors.sources import classify_sources_exception
    from dfo_data_tools.materialise.reads.provenance_doc import (
        NotASourceNode,
        SourceDocumentNotFound,
        TooManyChildProvenances,
    )

    for exc, status, old_code, new_code, parameter in [
        (SourceDocumentNotFound("x"), 404, "node_not_held", "not_found", "id"),
        (NotASourceNode("x", ("Country",)), 400, "request_invalid", "request_invalid", "id"),
        (TooManyChildProvenances("x"), 503, "service_unavailable", "service_unavailable", None),
        (GraphDeadlineExceededError("deadline"), 504, "timeout", "deadline_exceeded", None),
        (
            GraphReadError("denied", upstream_status=403),
            502,
            "upstream_error",
            "upstream_error",
            None,
        ),
        (
            GraphReadError("down", upstream_status=500),
            503,
            "service_unavailable",
            "service_unavailable",
            None,
        ),
    ]:
        v1 = classify_sources_exception(exc)
        v2 = graph_routes._classify_sources(exc)
        assert v1 is not None and v2 is not None
        assert (v1.status, v1.code, v1.detail) == (status, old_code, v2.detail)
        assert (v2.code, v2.parameter) == (new_code, parameter)


def _assert_edge_parity(v1, v2):
    assert v1 is not None and v2 is not None
    assert v2.code == {"node_not_held": "not_found", "timeout": "deadline_exceeded"}.get(
        v1.code, v1.code
    )
    assert v2.detail == v1.detail
    assert v2.parameter == graph_routes._parameter(v1.pointer)
    assert v2.cause == (v1.cause.code if v1.cause else None)
    assert (v2.headers or {}) == (v1.headers or {})
    retry = next(
        (
            int(value)
            for name, value in (v1.headers or {}).items()
            if name.lower() == "retry-after" and value.isascii() and value.isdigit()
        ),
        None,
    )
    assert v2.retry_after == retry


def test_node_and_member_refusals_preserve_each_case():
    from dfo_apis.graph.doors.members import classify_members_exception
    from dfo_apis.graph.doors.node import classify_node_exception
    from dfo_apis.graph.operations.members import (
        ListRequestInvalid,
        MembershipUnavailable,
        NodeTypesUnread,
    )
    from dfo_apis.graph.operations.node import DcidTooLong, NodeNotHeld
    from dfo_data_tools.indexes.entity_resolution.pack.membership import AsOfNotRecorded

    graph_reads = [
        GraphDeadlineExceededError("deadline"),
        GraphReadError("denied", upstream_status=403),
        GraphReadError("down", upstream_status=500),
    ]
    for exc in [DcidTooLong(600), AsOfNotRecorded("x"), NodeNotHeld("x"), *graph_reads]:
        _assert_edge_parity(classify_node_exception(exc), graph_routes._classify_node(exc))
    for exc in [
        ListRequestInvalid("/cursor", "bad cursor"),
        MembershipUnavailable(),
        NodeTypesUnread("x"),
        DcidTooLong(600),
        NodeNotHeld("x"),
        *graph_reads,
    ]:
        _assert_edge_parity(classify_members_exception(exc), graph_routes._classify_members(exc))
    assert classify_node_exception(ValueError("unrelated")) is None
    assert graph_routes._classify_node(ValueError("unrelated")) is None
    assert classify_members_exception(ValueError("unrelated")) is None
    assert graph_routes._classify_members(ValueError("unrelated")) is None


def test_schema_refusals_preserve_each_case():
    from dfo_apis.graph.doors.schema import classify_schema_exception
    from dfo_apis.graph.operations.schema import (
        NodeViewNotAdvancing,
        NodeViewTimedOut,
        NodeViewTooLarge,
        OriginUsageNotServed,
        SchemaBuildExpired,
        SchemaBuildPending,
        SchemaCheckBusy,
        UnOriginNotServed,
    )
    from dfo_apis.graph.schema.node_view import NodeNotHeldError
    from dfo_apis.graph.schema.schema_document import (
        SchemaListingTruncatedError,
        SchemaNoDfoDeclarationError,
    )
    from dfo_apis.graph.schema.un_terms import UnTermsListingEmptyError

    limited = GraphReadError("rate limited", upstream_status=429)
    limited.retry_after = 2.2
    for exc in [
        SchemaBuildPending(),
        SchemaCheckBusy(),
        UnOriginNotServed(),
        OriginUsageNotServed("base"),
        NodeNotHeldError("x"),
        NodeViewTooLarge("x"),
        NodeViewNotAdvancing("x"),
        NodeViewTimedOut(),
        SchemaBuildExpired(),
        SchemaReadFailed(limited),
        SchemaReadFailed(GraphReadError("rate limited", upstream_status=429)),
        SchemaReadFailed(UnTermsListingEmptyError("Class")),
        SchemaReadFailed(SchemaListingTruncatedError("truncated")),
        SchemaReadFailed(SchemaNoDfoDeclarationError(0)),
        SchemaReadFailed(GraphDeadlineExceededError("deadline")),
        SchemaReadFailed(GraphReadError("denied", upstream_status=403)),
        SchemaReadFailed(GraphReadError("down", upstream_status=500)),
    ]:
        _assert_edge_parity(classify_schema_exception(exc), graph_routes._classify_schema(exc))
    assert classify_schema_exception(ValueError("unrelated")) is None
    assert graph_routes._classify_schema(ValueError("unrelated")) is None
