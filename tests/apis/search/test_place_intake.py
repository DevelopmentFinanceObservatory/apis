"""`phase_intake._phase_resolve_places` reads a resolved name as a region by the membership
policy (`MembershipPolicy.holds_region`), never by the node's graph types."""

from __future__ import annotations

import asyncio
from typing import cast

import pytest

from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.types import Entity, Group, Resolved
from search.engine.region.phase_intake import _phase_resolve_places
from search.engine.region.state import ResolveState
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_AMERICAS = "undata-geo/G00134000"
# A region-typed node the policy neither holds nor omits.
_UNLISTED = "undata-geo/G00099999"

# The types dev's graph gives each node: the Americas is a `GeoRegion`, a type no graph-type
# rule reads as a region.
_NODES = {
    _AMERICAS: {"label": "Americas", "type": "GeoRegion"},
    "antarctica": {"label": "Antarctica", "type": "Continent"},
    _UNLISTED: {"label": "Unlisted region", "type": "UNGeoRegion"},
}


def _state(graph: FakeGraph, names: list[str]) -> ResolveState:
    return ResolveState(
        identity_version="spec1",
        variable="population",
        entities=names,
        date_request=None,
        detect_query="population",
        role_query="population",
        pac=True,
        graph=cast(EngineGraphClient, graph),
        resolver=make_resolver(graph),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        emit=None,
        include_option_coverage=False,
        stream_slot_options=False,
        include_observations=False,
        stream_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        coverage=empty_coverage_snapshot(),
    )


def test_a_region_is_what_the_policy_holds_or_omits_whatever_its_graph_type():
    """The Americas, a `GeoRegion` node, resolves and expands to the policy's countries.
    Antarctica, which the policy omits, reads as its node alone with no degraded note. A
    region-typed node the policy neither holds nor omits is an ordinary place."""
    graph = FakeGraph(nodes=_NODES)
    state = _state(graph, ["Americas", "Antarctica", "Unlisted"])
    resolver = state.resolver
    (americas, antarctica) = asyncio.run(resolver.resolve(["Americas", "Antarctica"]))
    unlisted = Resolved(entity=Entity(_UNLISTED, "Unlisted region", "subregion", "UNGeoRegion"))
    state.rcl = Recall(
        candidates=[],
        resolutions={"Americas": americas, "Antarctica": antarctica, "Unlisted": unlisted},
    )

    with recording_degraded_reads() as lost:
        asyncio.run(_phase_resolve_places(state))

    sets = state.place_sets
    countries = resolver.membership.places(_AMERICAS)
    assert isinstance(americas, Resolved) and americas.entity.dcid == _AMERICAS
    assert (sets["Americas"].kind, sets["Americas"].members) == ("region", countries)
    assert len(countries) == 57
    assert (sets["Antarctica"].kind, sets["Antarctica"].members) == ("region", None)
    assert (sets["Unlisted"].kind, sets["Unlisted"].members) == ("place", None)
    assert lost.reads == []


def test_a_member_the_registry_does_not_name_is_left_to_the_graph():
    """A member the registry names only by its dcid is labelled by its node."""
    graph = FakeGraph(nodes={"country/ALA": {"label": "Åland Islands", "type": "Country"}})
    state = _state(graph, ["Group"])
    members = tuple(
        Entity(dcid, name, "country", "Country")
        for dcid, name in (("country/FRA", "France"), ("country/ALA", "country/ALA"))
    )
    group = Group(members=members, entity=None, dcid="group/x", label="Group")
    state.rcl = Recall(candidates=[], resolutions={"Group": group})

    asyncio.run(_phase_resolve_places(state))

    assert state.label_dcids(["country/FRA", "country/ALA"]) == ["France", "Åland Islands"]


@pytest.mark.parametrize(
    ("resolution", "read"),
    [
        (Resolved(entity=Entity("country/USA", "United States", "country", "Country")), ["US"]),
        # A group with no usable members holds no place set, so it binds no party.
        (Group(members=(), entity=None, dcid="country/USA", label="United States"), []),
    ],
)
def test_the_variable_reads_only_a_party_a_place_set_binds(resolution, read):
    """ "US" in "total US ODA" reads as the United States only where the name resolves to a
    party the part binds as a place set."""
    state = _state(FakeGraph(nodes=_NODES), ["United States"])
    state.variable = "total US ODA"
    state.rcl = Recall(candidates=[], resolutions={"United States": resolution})

    asyncio.run(_phase_resolve_places(state))

    assert [state.variable[start:end] for start, end in state.party_alias_spans] == read
