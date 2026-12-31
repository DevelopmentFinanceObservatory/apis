"""A graph read past its deadline drops the posted group it was to confirm, and is noted."""

import logging
from typing import cast

import pytest

from dfo_apis.search.models.parts.asked import AskedSet
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.degraded_reads import fail_open_reads, recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphDeadlineFailure
from search.engine.region.resubmit_request import confirmed_named_sets, resubmit_named_groups
from tests.apis.search.test_graph_client_node_subjects import _group_payload, _GroupGraph


def _failure() -> GraphDeadlineFailure:
    return GraphDeadlineFailure(f"graph budget expired reading {_recorded().group.ref!r}")


def _recorded() -> AskedSet:
    return AskedSet(
        role="observationAbout",
        group=_group_payload().entity_groups["observationAbout"],
        members=["a"],
    )


@pytest.mark.parametrize("read", ["labels", "types", "members"])
def test_a_confirmation_its_budget_cuts_is_noted_and_names_no_posted_id(read, caplog) -> None:
    caplog.set_level(logging.INFO)
    graph = cast(
        EngineGraphClient,
        _GroupGraph(("a",), fail=read, error=_failure()),
    )
    recorded = _recorded()
    with recording_degraded_reads() as lost, fail_open_reads("outer", budget_s=0):
        assert resubmit_named_groups(_group_payload(), graph=graph, deadline=None) == ()
        assert confirmed_named_sets([recorded], graph=graph, deadline=None) == [None]
    assert lost.cut == [f"named group {read}", f"named set {read}"]
    assert not lost.reads
    assert not lost.storable
    # The lost read confirmed no id, so no line names the posted one.
    assert caplog.records
    assert repr(recorded.group.ref) not in caplog.text


def test_a_members_read_past_its_deadline_degrades_both_resubmit_doors() -> None:
    graph = cast(EngineGraphClient, _GroupGraph(("a",), fail="members", error=_failure()))
    with recording_degraded_reads() as lost:
        assert resubmit_named_groups(_group_payload(), graph=graph, deadline=None) == ()
        assert confirmed_named_sets([_recorded()], graph=graph, deadline=None) == [None]
    assert lost.reads == ["named group members", "named set members"]
    assert lost.degraded and not lost.storable
