from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import replace

import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import ProvenanceRefresh
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import (
    MAX_COLLECTION_PROBE_PAIRS,
    CollectionFacetProbe,
)
from dfo_data_tools.materialise.facets.facets import (
    probe_collection_facets,
    probe_facets,
)
from dfo_data_tools.materialise.reads import (
    place_scope,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    CollectionProbeCeilingExceededError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.materialise._scope_availability import NO_SCOPE_READ
from tests.data_tools.materialise.conftest import FakeGraphReader

_COUNTRIES = ("country/KEN", "country/TGO", "country/ETH")
_OTHER_COUNTRIES = ("country/USA", "country/CAN")


def _facet(facet_id: str, *, obs_count: int = 1) -> Facet:
    return Facet(
        facet_id=facet_id,
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit="USD",
        obs_count=obs_count,
        earliest_date="2015",
        latest_date="2015",
    )


def _member_stat_vars(n: int) -> list[str]:
    return [f"dcid:CollectionProbeVar{i:03d}" for i in range(n)]


def _shared_scope_request(stat_var: str) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={"observationAbout": list(_COUNTRIES)},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
    )


_ROLE = "financingRecipient"
_ROLE_DONOR_NAME = "financingProvider"
_ROLE_RECIPIENT = "country/KEN"
_ROLE_DONOR = "country/FRA"


def _role_bearing_request(
    stat_var: str, *, recipient: str = _ROLE_RECIPIENT
) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={_ROLE: [recipient]},
        declared_roles=(_ROLE,),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
    )


def _role_coverage_for_variables(bare_stat_vars: Sequence[str]) -> CoverageIndex:
    return build_coverage_index(
        [(bare, f"facet-{bare}", _ROLE_DONOR, _ROLE_RECIPIENT, [2020]) for bare in bare_stat_vars],
        role_names={
            bare: RoleNames(donor=_ROLE_DONOR_NAME, recipient=_ROLE) for bare in bare_stat_vars
        },
        facet_metadata={
            f"facet-{bare}": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
            for bare in bare_stat_vars
        },
    )


def test_probe_collection_facets_one_call_covers_every_member():
    stat_vars = _member_stat_vars(5)
    graph = FakeGraphReader(
        facets={
            (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
            for sv in stat_vars
            for country in _COUNTRIES
        }
    )
    requests = [_shared_scope_request(sv) for sv in stat_vars]

    probe = probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert isinstance(probe, CollectionFacetProbe)
    assert graph.calls["observation_facets_batch_many"] == 1
    assert graph.calls["variable_facets_batch"] == 0
    assert len(probe.candidates) == len(requests)


def test_probe_collection_facets_candidate_set_matches_probe_facets_per_member():
    stat_vars = _member_stat_vars(4)
    facets = {
        (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}", obs_count=idx + 1)]
        for idx, sv in enumerate(stat_vars)
        for country in _COUNTRIES
    }
    graph = FakeGraphReader(facets=facets)
    requests = [_shared_scope_request(sv) for sv in stat_vars]

    probe = probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    for index, request in enumerate(requests):
        standalone = probe_facets(
            availability=NO_SCOPE_READ,
            stat_var=request.stat_var.removeprefix("dcid:"),
            bound_entities=list(_COUNTRIES),
            settle=True,
            graph=graph,
        )
        assert probe.members[index] == standalone


def test_probe_collection_facets_reverse_order_still_matches_per_member():
    """Each member's facets stay scoped to its `bound_entities`, though one POST names every
    member's entities.
    """
    stat_vars = _member_stat_vars(3)
    facets = {
        (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
        for sv in stat_vars
        for country in _COUNTRIES
    }
    graph = FakeGraphReader(facets=facets)
    requests = [_shared_scope_request(sv) for sv in stat_vars]

    forward = probe_collection_facets(
        requests, availability=NO_SCOPE_READ, settle=True, graph=graph
    )
    reversed_probe = probe_collection_facets(
        list(reversed(requests)), availability=NO_SCOPE_READ, settle=True, graph=graph
    )

    assert forward.candidates[0] == reversed_probe.candidates[-1]
    assert forward.candidates[-1] == reversed_probe.candidates[0]


def _other_scope_request(stat_var: str) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={"observationAbout": list(_OTHER_COUNTRIES)},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
    )


def test_probe_collection_facets_partitions_by_entity_scope_one_call_per_group():
    shared_scope_vars = _member_stat_vars(3)
    other_scope_vars = [f"dcid:CollectionProbeOtherVar{i:03d}" for i in range(2)]
    facets = {
        (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
        for sv in shared_scope_vars
        for country in _COUNTRIES
    }
    facets.update(
        {
            (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
            for sv in other_scope_vars
            for country in _OTHER_COUNTRIES
        }
    )
    graph = FakeGraphReader(facets=facets)
    requests = [_shared_scope_request(sv) for sv in shared_scope_vars] + [
        _other_scope_request(sv) for sv in other_scope_vars
    ]

    probe = probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert graph.calls["observation_facets_batch_many"] == 2
    assert graph.calls["variable_facets_batch"] == 0
    for index, request in enumerate(requests):
        bound_entities = (
            list(_COUNTRIES) if index < len(shared_scope_vars) else list(_OTHER_COUNTRIES)
        )
        standalone = probe_facets(
            availability=NO_SCOPE_READ,
            stat_var=request.stat_var.removeprefix("dcid:"),
            bound_entities=bound_entities,
            settle=True,
            graph=graph,
        )
        assert probe.members[index] == standalone


def test_probe_collection_facets_provenance_refresh_batched_once_across_groups():
    shared_scope_vars = _member_stat_vars(3)
    other_scope_vars = [f"dcid:CollectionProbeOtherVar{i:03d}" for i in range(2)]
    facets = {
        (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
        for sv in shared_scope_vars
        for country in _COUNTRIES
    }
    facets.update(
        {
            (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
            for sv in other_scope_vars
            for country in _OTHER_COUNTRIES
        }
    )
    graph = FakeGraphReader(
        facets=facets,
        arcs={"OECD_DAC2A": {"lastDataRefreshDate": ("2026-03-01",)}},
    )
    requests = [_shared_scope_request(sv) for sv in shared_scope_vars] + [
        _other_scope_request(sv) for sv in other_scope_vars
    ]

    probe = probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert graph.calls["observation_facets_batch_many"] == 2
    assert graph.calls["node_arcs_many"] == 1
    assert probe.provenance_refresh == {
        "OECD_DAC2A": ProvenanceRefresh(last_data_refresh_date="2026-03-01")
    }


def test_probe_collection_facets_provenance_refresh_absent_provenance_is_none_none():
    stat_vars = _member_stat_vars(2)
    facets = {
        (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
        for sv in stat_vars
        for country in _COUNTRIES
    }
    graph = FakeGraphReader(facets=facets)  # No `arcs` at all.
    requests = [_shared_scope_request(sv) for sv in stat_vars]

    probe = probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert graph.calls["node_arcs_many"] == 1
    assert probe.provenance_refresh == {
        "OECD_DAC2A": ProvenanceRefresh(last_data_refresh_date=None)
    }


def test_probe_collection_facets_no_provenance_ids_skips_the_node_arcs_many_call():
    facets = {
        (sv.removeprefix("dcid:"), country): [
            Facet(
                facet_id=f"facet-{sv}-{country}",
                provenance_id=None,
                measurement_method="GrantEquivalent",
                unit="USD",
                obs_count=1,
                earliest_date="2015",
                latest_date="2015",
            )
        ]
        for sv in _member_stat_vars(2)
        for country in _COUNTRIES
    }
    graph = FakeGraphReader(facets=facets)
    requests = [_shared_scope_request(sv) for sv in _member_stat_vars(2)]

    probe = probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert graph.calls["node_arcs_many"] == 0
    assert probe.provenance_refresh == {}


def test_probe_collection_facets_forwards_deadline_to_every_group_call():
    shared_scope_vars = _member_stat_vars(2)
    other_scope_vars = [f"dcid:CollectionProbeOtherVar{i:03d}" for i in range(2)]
    facets = {
        (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
        for sv in shared_scope_vars
        for country in _COUNTRIES
    }
    facets.update(
        {
            (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
            for sv in other_scope_vars
            for country in _OTHER_COUNTRIES
        }
    )
    graph = FakeGraphReader(facets=facets)
    deadlines: list[float | None] = []
    original = graph.observation_facets_batch_many

    def recording_observation_facets_batch_many(**kwargs):
        deadlines.append(kwargs.get("deadline"))
        return original(**kwargs)

    graph.observation_facets_batch_many = recording_observation_facets_batch_many  # type: ignore[method-assign]
    deadline = time.monotonic() + 30
    requests = [_shared_scope_request(sv) for sv in shared_scope_vars] + [
        _other_scope_request(sv) for sv in other_scope_vars
    ]

    probe_collection_facets(
        requests, availability=NO_SCOPE_READ, settle=True, graph=graph, deadline=deadline
    )

    assert deadlines == [deadline, deadline]


def test_probe_collection_facets_over_pair_cap_raises_before_any_call():
    oversized_entities = [f"country/C{i}" for i in range(MAX_COLLECTION_PROBE_PAIRS + 1)]
    request = MaterialisationRequest(
        stat_var="dcid:CollectionProbeOverCap",
        role_bindings={"observationAbout": oversized_entities},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
    )
    graph = FakeGraphReader()

    with pytest.raises(CollectionProbeCeilingExceededError) as excinfo:
        probe_collection_facets([request], availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert str(MAX_COLLECTION_PROBE_PAIRS + 1) in str(excinfo.value)
    assert str(MAX_COLLECTION_PROBE_PAIRS) in str(excinfo.value)
    assert graph.calls["observation_facets_batch_many"] == 0


def _unbound_request(bare_stat_var: str) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=f"dcid:{bare_stat_var}",
        role_bindings={},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
    )


def test_members_binding_no_place_count_their_own_places_against_the_pair_cap(monkeypatch):
    # The union is 250,000 pairs, past the cap, but members counted at the places each has make
    # 50,000.
    monkeypatch.setattr(place_scope, "AVAILABILITY_WORKERS", 50)
    pool = [f"geoId/{n:04d}" for n in range(5_000)]
    members = {
        f"CollectionProbeWide{i:02d}": [pool[(i * 100 + n) % 5_000] for n in range(1_000)]
        for i in range(50)
    }
    graph = FakeGraphReader(
        facets={
            (stat_var, place): [_facet("facet1")]
            for stat_var, places in members.items()
            for place in places
        }
    )

    probe = probe_collection_facets(
        [_unbound_request(stat_var) for stat_var in members],
        settle=True,
        graph=graph,
        availability=graph.scope_availability(),
    )

    assert [len(member.places) for member in probe.members] == [1_000] * 50
    assert all(member.every_place for member in probe.members)


def test_members_binding_no_place_past_the_pair_cap_refuse_with_a_remedy_and_keep_their_scopes(
    monkeypatch,
):
    # 41 members at 5,000 places are 205,000 pairs. No scope shrinks to fit, which would make a
    # member's scope depend on its companions.
    monkeypatch.setattr(place_scope, "AVAILABILITY_WORKERS", 41)
    places = [f"geoId/{n:04d}" for n in range(5_000)]
    stat_vars = [f"CollectionProbeFull{i:02d}" for i in range(41)]
    graph = FakeGraphReader(
        facets={(stat_var, place): [_facet("facet1")] for stat_var in stat_vars for place in places}
    )

    with pytest.raises(CollectionProbeCeilingExceededError) as excinfo:
        probe_collection_facets(
            [_unbound_request(stat_var) for stat_var in stat_vars],
            settle=True,
            graph=graph,
            availability=graph.scope_availability(),
        )

    assert "205000" in str(excinfo.value)
    assert "name the places to cover or request fewer members" in str(excinfo.value)
    assert graph.presence_reads == []
    assert graph.calls["observation_facets_batch_many"] == 0


@pytest.mark.parametrize(
    ("window", "dated"),
    [
        (RequestedWindow(kind="all"), False),
        (RequestedWindow(kind="latest"), False),
        (RequestedWindow(kind="range", start_year=2010, end_year=2020), True),
    ],
)
def test_probe_collection_facets_member_with_no_bound_entities_probes_the_default_places(
    window: RequestedWindow, dated: bool
):
    bound_request = replace(_shared_scope_request(_member_stat_vars(1)[0]), window=window)
    unbound_request = MaterialisationRequest(
        stat_var="dcid:CollectionProbeUnbound",
        role_bindings={},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=window,
    )
    with_data, without_data = "country/AAA", "country/BBB"
    graph = FakeGraphReader(
        facets={
            **{
                (bound_request.stat_var.removeprefix("dcid:"), country): [_facet("facet1")]
                for country in _COUNTRIES
            },
            ("CollectionProbeUnbound", with_data): [_facet("facet2")],
        },
        child_places={("Earth", "Country"): [with_data, without_data]},
    )

    availability = graph.scope_availability()

    probe = probe_collection_facets(
        [bound_request, unbound_request], settle=True, graph=graph, availability=availability
    )

    assert probe.candidates[0] != ()
    assert probe.candidates[1] == (_facet("facet2"),)
    assert [member.places for member in probe.members] == [(), (with_data,)]
    assert availability.reads == [("CollectionProbeUnbound",)]
    assert graph.calls["child_places_batch"] == 0
    assert graph.facet_reads == [("observation_facets_batch_many", dated)] * 2


def test_probe_collection_facets_empty_requests_returns_empty_probe_no_call():
    graph = FakeGraphReader()

    probe = probe_collection_facets([], availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert probe.candidates == ()
    assert graph.calls["observation_facets_batch_many"] == 0


def test_probe_collection_facets_role_bearing_group_reads_candidates_from_coverage():
    stat_vars = _member_stat_vars(3)
    bare_stat_vars = [sv.removeprefix("dcid:") for sv in stat_vars]
    coverage = _role_coverage_for_variables(bare_stat_vars)
    requests = [_role_bearing_request(sv) for sv in stat_vars]

    probe = probe_collection_facets(
        requests,
        availability=NO_SCOPE_READ,
        settle=True,
        graph=FakeGraphReader(),
        coverage=coverage,
    )

    assert len(probe.candidates) == 3
    for index, bare in enumerate(bare_stat_vars):
        (candidate,) = probe.candidates[index]
        assert candidate.facet_id == f"facet-{bare}"
        assert candidate.provenance_id == "OECD_DAC2A"
        assert candidate.obs_count == 1


def test_probe_collection_facets_role_bearing_candidate_set_matches_probe_facets_per_member():
    stat_vars = _member_stat_vars(2)
    bare_stat_vars = [sv.removeprefix("dcid:") for sv in stat_vars]
    coverage = _role_coverage_for_variables(bare_stat_vars)
    requests = [_role_bearing_request(sv) for sv in stat_vars]

    probe = probe_collection_facets(
        requests,
        availability=NO_SCOPE_READ,
        settle=True,
        graph=FakeGraphReader(),
        coverage=coverage,
    )

    for index, bare in enumerate(bare_stat_vars):
        standalone = probe_facets(
            availability=NO_SCOPE_READ,
            stat_var=bare,
            bound_entities=[_ROLE_RECIPIENT],
            settle=True,
            graph=FakeGraphReader(),
            declared_roles=(_ROLE,),
            role_bindings={_ROLE: [_ROLE_RECIPIENT]},
            coverage=coverage,
        )
        assert probe.members[index] == standalone


def test_probe_collection_facets_role_bearing_group_uncovered_stat_var_returns_no_candidates():
    covered, uncovered = _member_stat_vars(2)
    coverage = _role_coverage_for_variables([covered.removeprefix("dcid:")])
    requests = [_role_bearing_request(covered), _role_bearing_request(uncovered)]

    probe = probe_collection_facets(
        requests,
        availability=NO_SCOPE_READ,
        settle=True,
        graph=FakeGraphReader(),
        coverage=coverage,
    )

    assert probe.candidates[0] != ()
    assert probe.candidates[1] == ()


def test_probe_collection_facets_role_bearing_group_of_many_members_maps_each_to_its_own():
    bare_stat_vars = [f"CollectionProbeManyVar{i:03d}" for i in range(300)]
    uncovered = "CollectionProbeManyUncovered"
    coverage = _role_coverage_for_variables(bare_stat_vars)
    members = (
        [(f"dcid:{bare}", _ROLE_RECIPIENT) for bare in bare_stat_vars]
        + [(bare, _ROLE_RECIPIENT) for bare in bare_stat_vars]
        + [(f"dcid:{uncovered}", _ROLE_RECIPIENT)] * 3
        + [(f"dcid:{bare}", "country/ETH") for bare in bare_stat_vars[::7]]
    )
    random.Random(4).shuffle(members)
    requests = [_role_bearing_request(sv, recipient=recipient) for sv, recipient in members]

    probe = probe_collection_facets(
        requests,
        availability=NO_SCOPE_READ,
        settle=True,
        graph=FakeGraphReader(),
        coverage=coverage,
    )

    assert len(probe.candidates) == len(members)
    by_member: dict[tuple[str, str], tuple[Facet, ...]] = {}
    for (stat_var, recipient), candidates in zip(members, probe.candidates, strict=True):
        bare = stat_var.removeprefix("dcid:")
        if bare == uncovered or recipient != _ROLE_RECIPIENT:
            assert candidates == ()
        else:
            (candidate,) = candidates
            assert (candidate.facet_id, candidate.obs_count) == (f"facet-{bare}", 1)
        assert by_member.setdefault((bare, recipient), candidates) == candidates


def test_probe_collection_facets_mixed_groups_route_each_group_independently():
    observation_about_vars = _member_stat_vars(2)
    role_bearing_vars = [f"dcid:CollectionProbeRoleVar{i:03d}" for i in range(2)]
    bare_role_vars = [sv.removeprefix("dcid:") for sv in role_bearing_vars]
    graph = FakeGraphReader(
        facets={
            (sv.removeprefix("dcid:"), country): [_facet(f"facet-{sv}-{country}")]
            for sv in observation_about_vars
            for country in _COUNTRIES
        }
    )
    coverage = _role_coverage_for_variables(bare_role_vars)
    requests = [_shared_scope_request(sv) for sv in observation_about_vars] + [
        _role_bearing_request(sv) for sv in role_bearing_vars
    ]

    probe = probe_collection_facets(
        requests, availability=NO_SCOPE_READ, settle=True, graph=graph, coverage=coverage
    )

    assert graph.calls["observation_facets_batch_many"] == 1
    for index in range(len(observation_about_vars)):
        assert probe.candidates[index] != ()
    for index, bare in enumerate(bare_role_vars, start=len(observation_about_vars)):
        (candidate,) = probe.candidates[index]
        assert candidate.facet_id == f"facet-{bare}"
        assert candidate.obs_count == 1


def test_probe_collection_facets_role_bearing_without_coverage_raises_before_any_call():
    graph = FakeGraphReader()
    requests = [_role_bearing_request(sv) for sv in _member_stat_vars(1)]

    with pytest.raises(MaterialisationUsageError, match="coverage"):
        probe_collection_facets(requests, availability=NO_SCOPE_READ, settle=True, graph=graph)

    assert graph.calls["observation_facets_batch_many"] == 0
