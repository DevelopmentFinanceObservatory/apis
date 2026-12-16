"""A transport cut that drops a posted group must reach the caller and the part memo."""

from typing import cast

import pytest

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.parts.asked import AskedQuestion, AskedSet, PartAsked
from dfo_apis.search.resolve.grounding import resubmit_request
from dfo_apis.search.resolve.grounding.resubmit_request import (
    confirmed_named_sets,
    resubmit_named_groups,
)
from dfo_apis.search.resolve.records.events import DoneEvent
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.degraded_reads import fail_open_reads, recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphDeadlineFailure
from dfo_apis.search.service.cache_flow.memo import PartMemo
from tests.apis.search.resolve.grounding.test_graph_client_node_subjects import (
    _group_payload,
    _GroupGraph,
)
from tests.apis.search.resolve.grounding.test_resubmit_entity_groups import (
    CONFIRMED,
    NODE,
    OBS,
    TRIANGLE,
    group_identity,
    nodes,
)
from tests.apis.search.support._harness import offline_events
from tests.fixtures import FakeGraph


def _failure(*, transport: bool) -> GraphDeadlineFailure:
    failure = GraphDeadlineFailure("graph budget expired")
    failure.read_budget_exhausted = transport
    return failure


def _recorded() -> AskedSet:
    return AskedSet(
        role="observationAbout",
        group=_group_payload().entity_groups["observationAbout"],
        members=["a"],
    )


@pytest.mark.parametrize("read", ["labels", "types", "members"])
@pytest.mark.parametrize("transport", [True, False])
def test_confirmation_distinguishes_transport_and_optional_cuts(read, transport) -> None:
    graph = cast(
        EngineGraphClient,
        _GroupGraph(("a",), fail=read, error=_failure(transport=transport)),
    )
    recorded = _recorded()
    dropped: set[str] = set()
    with recording_degraded_reads() as lost, fail_open_reads("outer", budget_s=0):
        assert resubmit_named_groups(_group_payload(), graph=graph, deadline=None) == ()
        assert confirmed_named_sets(
            [recorded], graph=graph, deadline=None, cut_members=dropped
        ) == [None]
    names = [f"named group {read}", f"named set {read}"]
    assert lost.reads == (names if transport else [])
    assert lost.cut == names
    assert dropped == ({recorded.group.ref} if transport else set())
    assert lost.degraded is transport
    assert not lost.storable


@pytest.mark.parametrize("read", ["labels", "types", "members"])
@pytest.mark.parametrize("posted", ["group", "set"])
@pytest.mark.parametrize(("parts", "stream"), [(1, False), (1, True), (2, True)])
def test_confirmation_cut_reaches_done(monkeypatch, read, posted, parts, stream) -> None:
    # Let the 2.5 s transport cap expire before the optional metadata budget.
    settings = resubmit_request.settings().model_copy(update={"fail_open_read_budget_s": 5.0})
    monkeypatch.setattr(resubmit_request, "settings", lambda: settings)
    _, identity = group_identity(TRIANGLE)
    recorded = AskedSet(
        role="observationAbout", group=CONFIRMED["observationAbout"], members=list(TRIANGLE)
    )
    entry = ResubmitIdentityEntry(
        variable_text="population",
        identity=identity,
        entity_groups={"observationAbout": recorded.group} if posted == "group" else None,
        asked=PartAsked(window="all", question=AskedQuestion(named_sets=[recorded]))
        if posted == "set"
        else None,
    )
    entries = [entry]
    if parts == 2:
        entries.append(
            ResubmitIdentityEntry(
                variable_text="population", identity=group_identity(TRIANGLE[:2])[1]
            )
        )
    graph = FakeGraph(nodes=nodes(TRIANGLE), obs=OBS)
    method = "node_subjects_many" if read == "members" else f"node_{read}_batch"
    original = getattr(graph, method)

    def cut(dcids, **kwargs):
        if NODE in dcids:
            raise _failure(transport=True)
        return original(dcids, **kwargs)

    monkeypatch.setattr(graph, method, cut)
    memo = PartMemo()
    events = offline_events(
        ResolveRequest(input=DatasetResubmitInput(entries=entries)),
        graph=graph,
        part_memo=memo,
        stream_slot_options=stream,
    )
    assert [event.degraded_leg for event in events if isinstance(event, DoneEvent)] == [True]
    assert memo.stats()["misses"] == parts
    # Another group can finish and enter the memo before its sibling is cut.
    assert memo.stats()["entries"] <= (parts - 1 if posted == "group" else 0)
