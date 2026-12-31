"""Which members of a new calculation the graph has no node for (`derive._not_in_graph`), over the
graph client and a mixer that answers as the case says."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import httpx
import pytest

from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.v2.derive import _not_in_graph as not_in_graph
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.datacommons.graph.client import GraphClient

_KEPT, _LOST, _FIRST = "country/KEPT", "country/LOST", "country/FIRST"
_STEPS = "/derive/steps"
_FRONT_DOOR = "<html><head><title>403</title>403 Forbidden</head></html>"


class _Mixer:
    """Answers `/v2/node` with a node for each id but the `absent`, the `omitted`, which it leaves
    out, and the `hidden`, empty in a read of several. `asked` has the ids of each request."""

    def __init__(self, *, absent=(), omitted=(), hidden=(), fault=None):
        self.absent, self.omitted, self.hidden, self.fault = absent, omitted, hidden, fault
        self.asked: list[list[str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        self.asked.append(nodes)
        if self.fault is not None:
            return self.fault(nodes)
        several = len(nodes) > 1
        held = {"arcs": {"typeOf": {"nodes": [{"dcid": "Country"}]}}}
        data = {
            node: {} if node in self.absent or (several and node in self.hidden) else held
            for node in nodes
            if node not in self.omitted
        }
        return httpx.Response(200, json={"data": data})

    def absent_of(self, *ids: str) -> set[str]:
        client = GraphClient(
            base_url="http://graph/core/api", transport=httpx.MockTransport(self), max_attempts=1
        )
        stated = [(f"{_STEPS}/0/leave_out", "leave_out", "provider", list(ids))]
        try:
            return not_in_graph(client, stated, deadline=time.monotonic() + 30, pointer=_STEPS)
        finally:
            client.close()


@pytest.mark.parametrize(
    ("mixer", "absent", "requests"),
    [
        (_Mixer(), set(), 1),
        (_Mixer(hidden={_KEPT, _LOST}), set(), 4),
        (_Mixer(absent={_LOST}, hidden={_KEPT}), {_LOST}, 4),
        (_Mixer(omitted={_LOST}, hidden={_KEPT}), {_LOST}, None),
    ],
    ids=["every-node", "two-empty-together", "one-absent", "one-left-out"],
)
def test_an_id_is_unknown_only_where_the_graph_says_so_of_it_alone(mixer, absent, requests):
    assert mixer.absent_of(_KEPT, _LOST, "country/NODE") == absent
    assert len(mixer.asked[0]) == 3
    assert requests is None or len(mixer.asked) == requests


def test_ids_that_are_all_unknown_cost_few_reads_and_ids_after_them_are_still_found():
    ids = [f"country/N{number:03}" for number in range(250)]

    mixer = _Mixer(absent=set(ids))
    assert mixer.absent_of(*ids) == set(ids[:16])
    assert [len(asked) for asked in mixer.asked[:2]] == [250, 16]
    assert len(mixer.asked) == 2 + 16

    last = _Mixer(hidden=set(ids[:-1]), absent={ids[-1]})
    assert last.absent_of(*ids) == {ids[-1]}


def test_a_name_that_the_graph_leaves_out_condemns_no_id_with_another_name(monkeypatch):
    renamed = replace(identity_runtime.enabled_rules(), aliases={_KEPT: _FIRST})
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: renamed)

    assert _Mixer(omitted={_FIRST}).absent_of(_FIRST, "country/NODE") == set()
    assert _Mixer(omitted={_FIRST, _KEPT}).absent_of(_FIRST, "country/NODE") == {_FIRST}


def test_an_id_that_no_node_can_have_is_unknown_with_no_read():
    mixer = _Mixer()

    assert mixer.absent_of("said by a caller", _KEPT) == {"said by a caller"}
    assert mixer.asked == []


def _status(code: int, **options):
    return lambda _nodes: httpx.Response(code, **options)


@pytest.mark.parametrize(
    ("fault", "code", "pointer"),
    [
        (_status(400), "request_invalid", _STEPS),
        (_status(413), "request_invalid", _STEPS),
        (_status(403, html=_FRONT_DOOR), "request_invalid", _STEPS),
        (_status(429), "service_unavailable", None),
        (_status(500), "service_unavailable", None),
        (_status(200, json={"data": {}, "nextToken": "again"}), "service_unavailable", None),
    ],
    ids=["refused", "too-large", "front-door", "rate-limited", "failed", "not-advancing"],
)
def test_a_read_that_says_nothing_of_one_id_names_none(fault, code, pointer):
    with pytest.raises(ProblemError) as refused:
        _Mixer(fault=fault).absent_of(_KEPT, _LOST)

    assert (refused.value.code, refused.value.pointer) == (code, pointer)
    assert _KEPT not in str(refused.value.detail) and _LOST not in str(refused.value.detail)
