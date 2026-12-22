"""Every graph read of a role-class walk, and of its members' arcs after it, ends by the
walk's bound.

The reads go through the client the served app builds (`LiveGraphClient`) over a mocked
transport that records when each request was sent and the timeout it carried.
"""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass

import httpx
import pytest

import dfo_apis.search.retrieval.clients.graph_client as graph_client_module
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
    elected_role_class_shape,
)
from dfo_apis.search.families.values.measure_election import (
    shape_query,
)
from dfo_apis.search.families.values.walked_members import (
    MembershipAuthority,
)
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.test_role_class_shapes import (
    DEBT_NODES,
    TOTAL,
    TOTAL_GUARANTEED,
    debt_shape,
    walk_arcs,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_HTTP_TIMEOUT_S = 30.0
_PAGE_LATENCY_S = 0.4


@dataclass(frozen=True)
class _Sent:
    at: float
    timeout: float
    property: str


class _Transport:
    """Answers `/v2/node`: a reverse query in four pages, each `_PAGE_LATENCY_S` late, and
    `->*` reads from the debt fixture."""

    def __init__(self) -> None:
        self.sent: list[_Sent] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.sent.append(
            _Sent(
                at=time.monotonic(),
                timeout=request.extensions["timeout"]["read"],
                property=payload["property"],
            )
        )
        if payload["property"].startswith("<-"):
            time.sleep(_PAGE_LATENCY_S)
            page = int(payload.get("nextToken", "0"))
            (lead,) = payload["nodes"]
            body: dict = {
                "data": {
                    lead: {"arcs": {"measuredProperty": {"nodes": [{"dcid": f"Page{page}_SV"}]}}}
                }
            }
            if page < 3:
                body["nextToken"] = str(page + 1)
            return httpx.Response(200, json=body)
        if payload["property"] == "->*":
            return httpx.Response(
                200,
                json={
                    "data": {
                        dcid: {"arcs": DEBT_NODES[dcid]["arcs"]}
                        for dcid in payload["nodes"]
                        if dcid in DEBT_NODES
                    }
                },
            )
        raise AssertionError(f"unexpected read {payload!r}")


@pytest.fixture
def transport() -> _Transport:
    return _Transport()


@pytest.fixture
def live_graph(transport: _Transport, monkeypatch: pytest.MonkeyPatch) -> Iterator[LiveGraphClient]:
    monkeypatch.setattr(
        graph_client_module,
        "build_graph_client",
        functools.partial(build_graph_client, transport=httpx.MockTransport(transport.handler)),
    )
    client = LiveGraphClient(base="https://graph.test", timeout=_HTTP_TIMEOUT_S, token="")
    yield client
    client.close()


def _assert_bounded(sent: list[_Sent], *, started: float, bound: float) -> None:
    """Every request was sent before `bound`, with a timeout no longer than the time that
    remained when the read began at `started`."""
    for request in sent:
        assert request.at < bound
        assert request.timeout <= bound - started


def test_a_paginated_reverse_query_sends_no_page_past_the_walks_bound(live_graph, transport):
    """A 200 ms bound against pages that each take 400 ms: the first page carries a timeout
    within the bound and no later page is sent, so the walk settles nothing. A walk over the
    double comes first, since the first walk of a process loads the group wordings, which can
    outlast the bound."""
    query = shape_query(debt_shape(TOTAL_GUARANTEED), [], ["destination"])
    RoleClassWalks(_walk_reader()).family(query, (), deadline=time.monotonic() + 30.0)
    started = time.monotonic()
    bound = started + 0.2

    resolved = RoleClassWalks(live_graph).family(query, (), deadline=bound)

    assert resolved.authority is MembershipAuthority.FAILED
    assert len(transport.sent) == 1
    _assert_bounded(transport.sent, started=started, bound=bound)


def _walk_reader() -> FakeMintGraphReader:
    return FakeMintGraphReader(arcs={dcid: walk_arcs(node) for dcid, node in DEBT_NODES.items()})


def test_the_read_of_the_walked_familys_arcs_carries_the_walks_bound(live_graph, transport):
    shape = debt_shape(TOTAL_GUARANTEED)
    started = time.monotonic()
    bound = started + 2.0

    resolution = elected_role_class_shape(
        shape,
        shape_query(shape, [], ["destination"]),
        walks=RoleClassWalks(_walk_reader()),
        arcs_graph=live_graph,
        deadline=bound,
    )

    assert resolution.authority is MembershipAuthority.AUTHORITATIVE
    assert set(resolution.value.sv_arc_facts or {}) == {TOTAL, TOTAL_GUARANTEED}
    assert [request.property for request in transport.sent] == ["->*"]
    _assert_bounded(transport.sent, started=started, bound=bound)


def test_a_walk_whose_bound_has_passed_reads_no_arcs_after_it(live_graph, transport):
    """The walk settles inside its bound and is kept for the request. Asked again once the
    bound has passed, the family's arcs are not read and the sample answers."""
    shape = debt_shape(TOTAL_GUARANTEED)
    query = shape_query(shape, [], ["destination"])
    walks = RoleClassWalks(_walk_reader())
    bound = time.monotonic() + 0.05
    walked = walks.family(query, (TOTAL_GUARANTEED,), deadline=bound)
    assert walked.authority is MembershipAuthority.AUTHORITATIVE
    time.sleep(max(0.0, bound - time.monotonic()) + 0.01)

    resolution = elected_role_class_shape(
        shape, query, walks=walks, arcs_graph=live_graph, deadline=bound
    )

    assert resolution.authority is MembershipAuthority.FAILED
    assert resolution.value is shape
    assert transport.sent == []
