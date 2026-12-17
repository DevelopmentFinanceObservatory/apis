"""A resolve's graph read tally (`dfo_data_tools.datacommons.graph.read_tally`) sees every request a member walk sends,
though the walk runs on `_WALK_POOL` and its read fans out on the graph client's chunk pool and
the process-wide probe pool, none of which a context variable crosses by itself."""

from __future__ import annotations

import contextvars
import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from dfo_apis.search.resolve.answer.candidates import alternate_plans, place_bindings
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.read_tally import set_read_phase, tallying_reads

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_CHUNK = 5
# Three chunks of five, two of whose StatVars the graph answers empty, so the client reads
# each again alone on the probe pool.
_DCIDS = [f"sv/{i}" for i in range(3 * _CHUNK)]
_EMPTY = frozenset({"sv/2", "sv/7"})


def test_a_walk_on_the_walk_pool_tallies_every_request_its_transport_sees(monkeypatch) -> None:
    sent: list[httpx.Request] = []
    lock = threading.Lock()

    def answer(request: httpx.Request) -> httpx.Response:
        with lock:
            sent.append(request)
        nodes = json.loads(request.content)["nodes"]
        data = {
            dcid: {} if dcid in _EMPTY else {"arcs": {"p": {"nodes": [{"dcid": f"v/{dcid}"}]}}}
            for dcid in nodes
        }
        return httpx.Response(200, json={"data": data})

    graph = GraphClient(
        base_url="http://graph.test",
        transport=httpx.MockTransport(answer),
        node_arc_chunk_size=_CHUNK,
        node_arc_call_concurrency=3,
        max_attempts=1,
    )

    def walk(*, graph: GraphClient, **_: object) -> object:
        return graph.node_arcs_many(_DCIDS, properties=["p"])

    monkeypatch.setattr(alternate_plans, "walk_alternate", walk)
    monkeypatch.setattr(place_bindings, "walk_alternate", walk)
    state = SimpleNamespace(graph=graph, deadline=None, role_class_walks=None, scope=None)
    plan = SimpleNamespace(
        shape=None,
        roles=SimpleNamespace(role_keys=()),
        bindings=(),
        text_recognized=False,
        grouped=False,
        measure_elected=False,
        defaulted=False,
    )

    def resolve() -> dict[str, int]:
        with tallying_reads() as tally:
            set_read_phase("place_bindings")
            walked = alternate_plans._submit_walk(state, plan).result()  # ty: ignore[invalid-argument-type]  # stand-in state and plan
        assert {dcid for dcid, arcs in walked.items() if arcs is None} == _EMPTY
        return {phase: reads.requests for phase, reads in tally.by_phase().items()}

    counted = contextvars.copy_context().run(resolve)

    # Three chunk reads and two probes.
    assert len(sent) == 5
    assert counted == {"place_bindings": len(sent)}


def test_an_inner_tally_counts_a_lone_group_retry_as_a_probe_and_adds_to_the_outer() -> None:
    """A batch read with a probe budget whose answer leaves one dcid empty reads that dcid
    again alone as its group retry, which counts as a probe; a tally bound inside another adds
    its requests and probes to the outer one too."""

    def answer(request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        data = {
            dcid: {} if dcid in _EMPTY else {"arcs": {"p": {"nodes": [{"dcid": f"v/{dcid}"}]}}}
            for dcid in nodes
        }
        return httpx.Response(200, json={"data": data})

    graph = GraphClient(
        base_url="http://graph.test", transport=httpx.MockTransport(answer), max_attempts=1
    )

    def read() -> list[tuple[int, int]]:
        with tallying_reads() as outer, tallying_reads() as inner:
            graph.node_arcs_many(["sv/1", "sv/2"], properties=["p"], individual_probe_budget=5)
        return [
            (sum(reads.requests for reads in tally.by_phase().values()), tally.probes)
            for tally in (inner, outer)
        ]

    inner, outer = contextvars.copy_context().run(read)

    # The batch and the group retry of the one empty dcid.
    assert inner == (2, 1)
    assert outer == inner


@pytest.mark.parametrize(
    ("dcids", "budget", "unread"),
    [
        # The batch's empty and omitted dcids are left unconfirmed.
        (["sv/1", "sv/2", "sv/gone"], 0, {"sv/2", "sv/gone"}),
        # A single dcid's empty answer is confirmed; an omitted one is not.
        (["sv/2"], 0, set()),
        (["sv/gone"], 0, {"sv/gone"}),
        # The group retry leaves three dcids empty, the first is probed and the others are left
        # unprobed.
        (["sv/1", "sv/2", "sv/7", "sv/12"], 1, {"sv/7", "sv/12"}),
        (["sv/1", "sv/2", "sv/7", "sv/12"], 3, set()),
        (["sv/1", "sv/2", "sv/7", "sv/12"], None, set()),
    ],
)
def test_a_read_holds_the_dcids_it_answers_none_unconfirmed_as_unread(
    dcids: list[str], budget: int | None, unread: set[str]
) -> None:
    """A read holds on the bound tally each dcid it maps to `None` without reading it alone:
    with a budget of 0 every empty or omitted dcid of a batch, and past a positive budget each
    dcid left unprobed. A dcid read alone, whose empty answer stands, is not held."""
    empty = {"sv/2", "sv/7", "sv/12"}

    def answer(request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        data = {
            dcid: {} if dcid in empty else {"arcs": {"p": {"nodes": [{"dcid": f"v/{dcid}"}]}}}
            for dcid in nodes
            if dcid != "sv/gone"
        }
        return httpx.Response(200, json={"data": data})

    graph = GraphClient(
        base_url="http://graph.test", transport=httpx.MockTransport(answer), max_attempts=1
    )

    def read() -> frozenset[str]:
        with tallying_reads() as tally:
            graph.node_arcs_many(dcids, properties=["p"], individual_probe_budget=budget)
        return tally.unread

    assert contextvars.copy_context().run(read) == unread


def test_only_the_innermost_tally_holds_the_dcids_a_read_left_unread() -> None:
    """The unread dcids a read leaves are held by the tally bound around it, which asks for
    them, and not added to an outer tally, which counts its requests all the same."""

    def answer(request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        data = {
            dcid: {} if dcid in _EMPTY else {"arcs": {"p": {"nodes": [{"dcid": f"v/{dcid}"}]}}}
            for dcid in nodes
        }
        return httpx.Response(200, json={"data": data})

    graph = GraphClient(
        base_url="http://graph.test", transport=httpx.MockTransport(answer), max_attempts=1
    )

    def read() -> list[tuple[int, frozenset[str]]]:
        with tallying_reads() as outer, tallying_reads() as inner:
            graph.node_arcs_many(["sv/1", "sv/2"], properties=["p"], individual_probe_budget=0)
        return [
            (sum(reads.requests for reads in tally.by_phase().values()), tally.unread)
            for tally in (inner, outer)
        ]

    inner, outer = contextvars.copy_context().run(read)

    assert inner == (1, frozenset({"sv/2"}))
    assert outer == (1, frozenset())
