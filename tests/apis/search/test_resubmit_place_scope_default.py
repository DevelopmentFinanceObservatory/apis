"""Resubmits with no where-slot use the same Earth/Country default scope as fresh queries."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.search.families.values.measure_families import synthetic_shape_for_identity
from dfo_apis.search.models.parts.warning_codes import (
    MEMBERSHIP_UNVERIFIED,
    NO_MEMBER_HAS_DATA_AT_PLACE,
    PLACE_SCOPE_DEFAULTED,
)
from dfo_apis.search.models.spec.coverage import CoverageExact
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityShapeSchema
from dfo_apis.search.render.parts.assumptions import assumptions_for
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.reads import default_presence
from search.engine.region.definition_read import (
    resolve_definition,
)
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.state import EngineOptions, identity_served_stat_vars
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.search.support._base_identity import make_base, make_identity
from tests.apis.search.support._builders import unbound_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    member_walk_reader,
    walk_options,
    with_member_arcs,
)
from tests.data_tools.indexes.code_index.aid_identity import (
    EDUCATION_AID_SPEC_ID,
    IMPUTED_PROVENANCE,
    education_aid_identity,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
    "request_log",
)

_SV = "TEST/ResubmitPlaceScopeDefault_Population"
_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "TestResubmitPlaceScopePopulation",
    "measured_property": "testResubmitCount",
    "stat_type": "measuredValue",
}
_COUNTRIES = [f"country/RPS{i}" for i in range(1, 6)]  # 5-country default scope
EARTH_CHILDREN = {"Earth": {"Country": _COUNTRIES}}
NODES: dict = {
    _SV: {
        "label": "Test Resubmit Place Scope Population",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Test Resubmit Place Scope Population"}]},
            "populationType": {"nodes": [{"dcid": "TestResubmitPlaceScopePopulation"}]},
            "measuredProperty": {"nodes": [{"dcid": "testResubmitCount"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
}


@pytest.fixture
def _listed_catalogue(bind_catalogue) -> None:
    bind_catalogue(listing({"dc/base/Src": "Src"}))


def entity_less_input() -> DefinitionPayload:
    return DefinitionPayload(
        identity=make_identity(_SHAPE),
    )


def test_no_where_slot_resubmit_is_definite_with_bulk_series():
    """Two of five countries have data and share one `facet_id`. The preview comes from one
    `subject_observations` call across the scope.
    """
    obs = {
        f"{_SV}|{_COUNTRIES[0]}": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "facetId": "F1"}
        ],
        f"{_SV}|{_COUNTRIES[1]}": [
            {"earliestDate": "2021", "latestDate": "2021", "obsCount": 1, "facetId": "F1"}
        ],
    }
    graph = FakeGraph(nodes=NODES, obs=obs, children=EARTH_CHILDREN)
    sdmx = FakeSdmxClient(
        observations={},
        availability={},
        subject_observations={
            _SV: {
                _COUNTRIES[0]: [],
                _COUNTRIES[1]: [],
            }
        },
        scope_availability=graph.scope_availability,
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=entity_less_input(),
        graph=graph,
        sdmx=sdmx,
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph, EngineOptions(include_observations=True)),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert spec.resolved.coverage.kind == "exact"
    assert spec.resolved.coverage.has_data is True
    places_dim = next(d for d in spec.resolved.coverage.dimensions if d.label == "places")
    assert places_dim.count == 2  # only the two data-bearing countries

    defaulted = [w for w in region.warnings if w.code == PLACE_SCOPE_DEFAULTED]
    assert len(defaulted) == 1
    assert "every place with data" in defaulted[0].message

    assert len(sdmx.subject_observations_calls) == 1
    call = sdmx.subject_observations_calls[0]
    assert call["variables"] == [_SV]
    assert call["places"] == [_COUNTRIES[0], _COUNTRIES[1]]
    assert call["facet_ids"] == ["F1"]


def test_a_resubmit_over_an_unsettled_default_scope_is_degraded(monkeypatch):
    """A countries fallback applies to this request only, so the region is degraded and states no
    exact count.
    """
    obs = {
        f"{_SV}|{_COUNTRIES[0]}": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "facetId": "F1"}
        ],
    }
    graph = FakeGraph(nodes=NODES, obs=obs, children=EARTH_CHILDREN)
    sdmx = FakeSdmxClient(
        observations={},
        availability={},
        subject_observations={_SV: {_COUNTRIES[0]: []}},
        scope_availability=graph.scope_availability,
    )
    read = default_presence.read_default_presence

    def _unsettled_read(**kwargs):
        return dataclasses.replace(read(**kwargs), unsettled=frozenset({_SV}))

    monkeypatch.setattr(default_presence, "read_default_presence", _unsettled_read)

    region = resolve_definition(
        identity_version="spec1",
        inp=entity_less_input(),
        graph=graph,
        sdmx=sdmx,
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert region.degraded is True
    resolved = region.spec.resolved
    assert resolved.download is not None
    assert (resolved.download.rows, resolved.download.rows_exact) == (None, False)
    assert resolved.coverage.kind == "bare"
    assert resolved.stat_vars.member_count_exact is False
    assert "every country with data" in [a.text for a in assumptions_for(region.spec)]


def test_no_where_slot_resubmit_no_country_has_data_reports_no_observations():
    graph = FakeGraph(nodes=NODES, obs={}, children=EARTH_CHILDREN)
    region = resolve_definition(
        identity_version="spec1",
        inp=entity_less_input(),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert region.status == "no_data"
    assert region.no_data_reason == "no_observations"
    assert region.flagged_match is not None and len(region.flagged_match) == 1
    assert region.gate == NO_MEMBER_HAS_DATA_AT_PLACE
    assert any(w.code == PLACE_SCOPE_DEFAULTED for w in region.warnings)


def test_no_where_slot_resubmit_earth_only_data_resolves_worldwide():
    obs = {
        f"{_SV}|Earth": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": "dc/base/Src",
                "observations": [{"date": "2020", "value": 7.0}],
            }
        ],
    }
    graph = FakeGraph(nodes=NODES, obs=obs, children=EARTH_CHILDREN)
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    sdmx = FakeSdmxClient(
        observations={}, availability={}, scope_availability=graph.scope_availability
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=entity_less_input(),
        graph=graph,
        sdmx=sdmx,
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            graph,
            EngineOptions(
                include_observations=True,
                materialise_graph=with_member_arcs(materialise_graph, graph),
                materialise_sdmx=materialise_sdmx,
            ),
        ),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.has_data is True
    assert all(d.label not in {"countries", "places"} for d in spec.resolved.coverage.dimensions)

    assert sdmx.subject_observations_calls == []
    assert spec.resolved.observations is not None
    assert len(spec.resolved.observations.series) == 1
    assert spec.resolved.observations.series[0].points

    defaulted = [w for w in region.warnings if w.code == PLACE_SCOPE_DEFAULTED]
    assert len(defaulted) == 1
    assert defaulted[0].message == (
        "no place was named; the answer was resolved as a worldwide total."
    )


_SV_FEMALE = "TEST/ResubmitPlaceScopeDefault_PopulationFemale"
_TOTAL_AND_PART_NODES: dict = {
    **NODES,
    _SV_FEMALE: {
        "label": "Test Resubmit Place Scope Population, female",
        "type": "StatisticalVariable",
        "arcs": {
            **NODES[_SV]["arcs"],
            "name": {"nodes": [{"value": "Test Resubmit Place Scope Population, female"}]},
            "constraintProperties": {"nodes": [{"dcid": "gender"}]},
            "gender": {"nodes": [{"dcid": "Female"}]},
        },
    },
}
_TOTAL_AND_PART_OBS = {
    f"{_SV}|{_COUNTRIES[0]}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 1}],
    f"{_SV_FEMALE}|{_COUNTRIES[1]}": [
        {"earliestDate": "2021", "latestDate": "2021", "obsCount": 1}
    ],
}


def _scope_members(region) -> list[str]:
    (spec,) = region.specs
    assert spec.resolved.scope is not None
    return [entity.ref for entity in spec.resolved.scope.members]


@pytest.mark.unordered_runs("FakeGraph.node_arcs_many")
def test_a_resubmitted_total_and_its_part_are_scoped_over_the_total_their_mint_serves():
    """`gender` reads `aggregate`, so the mint serves the total alone and the female part's second
    country stays out of scope.
    """
    graph = FakeGraph(nodes=_TOTAL_AND_PART_NODES, obs=_TOTAL_AND_PART_OBS, children=EARTH_CHILDREN)
    base_identity = make_identity(_SHAPE, [unbound_slot("how", "gender", "gender")], entities=[])

    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=base_identity,
        ),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert region.status == "definite", region.no_data_reason
    assert [sv.ref.ref for sv in region.specs[0].resolved.members] == [_SV]
    assert _scope_members(region) == [_COUNTRIES[0]]
    (defaulted,) = [w for w in region.warnings if w.code == PLACE_SCOPE_DEFAULTED]
    assert "every place with data" in defaulted.message


@pytest.mark.unordered_runs("FakeGraph.node_arcs_many")
def test_a_resubmit_leaving_the_part_open_answers_the_total_its_mint_serves():
    graph = FakeGraph(nodes=_TOTAL_AND_PART_NODES, obs=_TOTAL_AND_PART_OBS, children=EARTH_CHILDREN)
    member_graph = member_walk_reader(graph)
    base_spec_id, base_identity = make_base(
        _SHAPE, [unbound_slot("how", "gender", "gender")], entities=[]
    )

    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=base_identity,
        ),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=EngineOptions(materialise_graph=member_graph),
    )

    assert region.status == "definite", region.no_data_reason
    (spec,) = region.specs
    assert spec.spec_id == base_spec_id
    minted = resolve_definition_members(
        MemberQuery(base_identity.model_dump(mode="json", exclude_none=True)),
        spec_id=base_spec_id,
        graph=member_graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    answered = [sv.ref.ref for sv in spec.resolved.members]
    assert answered == [shape.stat_var.removeprefix("dcid:") for shape in minted.shapes]
    assert answered == [_SV]
    assert MEMBERSHIP_UNVERIFIED not in [w.code for w in region.warnings]
    assert _scope_members(region) == [_COUNTRIES[0]]


def test_a_resubmit_the_index_decides_is_scoped_over_the_family_its_mint_serves():
    """The index decides the education aid identity, so the posted member, of another dataset, is
    ignored.
    """
    document = education_aid_identity()
    identity = BaseIdentity.model_validate(document)
    imputed = next(row.dcid for row in get_index().statvars if IMPUTED_PROVENANCE in row.datasets)
    posted = dataclasses.replace(
        synthetic_shape_for_identity(IdentityShapeSchema.model_validate(document["shape"])),
        sv_arc_facts={imputed: {}},
        sv_arc_facts_complete=True,
    )
    graph = FakeMintGraphReader(arcs={})
    minted = resolve_definition_members(
        MemberQuery(document),
        spec_id=EDUCATION_AID_SPEC_ID,
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )

    served = identity_served_stat_vars(identity, posted)

    assert imputed not in served
    assert sorted(served) == sorted(shape.stat_var.removeprefix("dcid:") for shape in minted.shapes)


_SV_OVER65 = "TEST/ResubmitPlaceScopeDefault_PopulationOver65"
_FEMALE_AND_OVER65_NODES: dict = {
    _SV_FEMALE: _TOTAL_AND_PART_NODES[_SV_FEMALE],
    _SV_OVER65: {
        "label": "Test Resubmit Place Scope Population, 65 and over",
        "type": "StatisticalVariable",
        "arcs": {
            **NODES[_SV]["arcs"],
            "name": {"nodes": [{"value": "Test Resubmit Place Scope Population, 65 and over"}]},
            "constraintProperties": {"nodes": [{"dcid": "age"}]},
            "age": {"nodes": [{"dcid": "Years65Onwards"}]},
        },
    },
}


class _ProbeLogGraph(FakeGraph):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probes: list[tuple[list[str], list[str]]] = []

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs):
        self.probes.append((list(stat_vars), list(entities)))
        return super().observation_facets_batch(stat_vars, entities, needs_dates=needs_dates)


def test_a_resubmitted_member_is_counted_and_grounded_at_its_own_scope():
    """Each member has data in a different country, and neither dominates the other."""
    obs = {
        f"{_SV_FEMALE}|{_COUNTRIES[0]}": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "facetId": "F1",
                "observations": [{"date": "2020", "value": 1.0}],
            }
        ],
        f"{_SV_OVER65}|{_COUNTRIES[1]}": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "facetId": "F1",
                "observations": [{"date": "2021", "value": 1.0}],
            }
        ],
    }
    graph = _ProbeLogGraph(nodes=_FEMALE_AND_OVER65_NODES, obs=obs, children=EARTH_CHILDREN)
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    base_identity = make_identity(
        _SHAPE,
        [unbound_slot("how", "gender", "gender"), unbound_slot("how", "age", "age")],
        entities=[],
    )

    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=base_identity,
        ),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            graph,
            EngineOptions(
                include_observations=True,
                materialise_graph=with_member_arcs(materialise_graph, graph),
                materialise_sdmx=materialise_sdmx,
            ),
        ),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    assert [sv.ref.ref for sv in spec.resolved.members] == [_SV_FEMALE, _SV_OVER65]
    assert spec.resolved.coverage.observation_count == 2
    assert _scope_members(region) == _COUNTRIES[:2]
    assert ([_SV_FEMALE, _SV_OVER65], _COUNTRIES[:2]) in graph.probes
