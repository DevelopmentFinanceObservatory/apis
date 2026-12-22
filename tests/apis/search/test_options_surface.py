"""Tests options-surface membership and response assembly with derived populations.

Covers place, facet, and directional options, coverage probes, refusals, and wire fields."""

from __future__ import annotations

import dataclasses
import time

import pydantic
import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.options_door import (
    OptionsFor,
    OptionsRequest,
)
from dfo_apis.search.models.parts.warning_codes import (
    OPTION_COVERAGE_PROBE_FAILED,
    OPTION_COVERAGE_TIMED_OUT,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageBreadth,
    CoverageExact,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingUnbound,
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentitySlot,
    IdentityUnitRequest,
    IdentityWindowAll,
    IdentityWindowRange,
)
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError, GraphCapExceededError, GraphInfraError
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.binding.catalogue import (
    UnReadFailure,
    note_un_blocked_places,
    un_unavailability_record,
)
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.materialise.facets.candidates import ElectedDataset, bound_variable_breadth
from search.engine.options import surface
from search.engine.options.resolve import resolve_options_target
from search.engine.options.surface import build_options_response
from tests.apis.search.support._fake_coverage import (
    CoverageRow,
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import sdmx_double
from tests.apis.search.support._search_app import search_app
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# These synthetic five-tuples are absent from the code index, so tests use graph enumeration.
# Life expectancy has one subject member; gender has two constrained members.
# ---------------------------------------------------------------------------

_LIFE_EXPECTANCY_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "lifeExpectancy",
    "stat_type": "measuredValue",
}
_LIFE_EXPECTANCY_SV = "LifeExpectancy_Person"
_LIFE_EXPECTANCY_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    _LIFE_EXPECTANCY_SV: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("lifeExpectancy",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": (),
        "observationProperties": (),
    },
}

_GENDER_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "count",
    "stat_type": "measuredValue",
}
_GENDER_SV_MALE = "Count_Person_Male"
_GENDER_SV_FEMALE = "Count_Person_Female"
_GENDER_SLOTS = [IdentitySlot(property="gender", binding=IdentityBindingUnbound())]
_GENDER_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    _GENDER_SV_MALE: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("gender",),
        "observationProperties": (),
        "gender": ("Male",),
    },
    _GENDER_SV_FEMALE: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("gender",),
        "observationProperties": (),
        "gender": ("Female",),
    },
}


def _subjects_from_arcs(
    arcs: dict[str, dict[str, tuple[str, ...]]],
) -> dict[tuple[str, str], SubjectPage]:
    """Builds reverse-query entries from `arcs` for `FakeGraphReader`.

    Forward-arc confirmation applies five-tuple and slot filters."""
    by_measured_property: dict[str, list[str]] = {}
    for dcid, node_arcs in arcs.items():
        for measured_property in node_arcs.get("measuredProperty", ()):
            by_measured_property.setdefault(measured_property, []).append(dcid)
    return {
        (measured_property, "measuredProperty"): SubjectPage(
            dcids=tuple(sorted(dcids)), truncated=False
        )
        for measured_property, dcids in by_measured_property.items()
    }


def _reader(arcs: dict, *, facets: dict | None = None) -> FakeGraphReader:
    """Builds a reader for population enumeration and optional facet probes."""
    return FakeGraphReader(arcs=arcs, subjects=_subjects_from_arcs(arcs), facets=facets or {})


def _place_identity(
    *,
    shape: dict = _LIFE_EXPECTANCY_SHAPE,
    slots: list[IdentitySlot] | None = None,
    entities: dict[str, list[str]] | None = None,
    requested_window=None,
    facets=None,
) -> BaseIdentity:
    return BaseIdentity(
        shape=shape,
        slots=slots or [],
        entities=entities or {},
        requested_window=requested_window or IdentityWindowAll(),
        facets=facets,
    )


def _place_request(
    *,
    shape: dict = _LIFE_EXPECTANCY_SHAPE,
    slots: list[IdentitySlot] | None = None,
    entities: dict[str, list[str]] | None = None,
    scope: str | None = None,
    include_coverage: bool = False,
    requested_window=None,
    facets=None,
    role: str = "observationAbout",
) -> OptionsRequest:
    identity = _place_identity(
        shape=shape,
        slots=slots,
        entities=entities,
        requested_window=requested_window,
        facets=facets,
    )
    return OptionsRequest(
        identity=identity,
        **{"for": OptionsFor(role=role, scope=scope)},
        include_coverage=include_coverage,
    )


def _materialise_graph_for(graph: FakeGraph, *, arcs: dict) -> FakeGraphReader:
    """Builds materialise facets from `graph._obs` so presence and facet reads share fixture
    data. A facet holds the fixture's dates, which a read returns only when it asks for them
    (`FakeGraphReader`), short of its count when the fixture lists fewer than `obsCount`."""
    facets: dict[tuple[str, str], list[MaterialiseFacet]] = {}
    for key, raw_list in graph._obs.items():
        if "|" not in key:
            continue
        sv, entity = key.split("|", 1)
        facets[(sv, entity)] = [
            MaterialiseFacet(
                # The mixer names every facet. A fixture without `facetId` takes the position
                # id `FakeGraph.observation_facets` gives the same facet.
                facet_id=raw.get("facetId") or f"f{i}",
                provenance_id=raw.get("provenanceId"),
                measurement_method=raw.get("measurementMethod"),
                unit=raw.get("unit"),
                obs_count=raw.get("obsCount", 0),
                earliest_date=raw.get("earliestDate"),
                latest_date=raw.get("latestDate"),
                dates=tuple(raw.get("dates", ())),
                values=tuple(raw.get("values", ())),
                dates_complete=len(raw.get("dates", ())) >= raw.get("obsCount", 0),
            )
            for i, raw in enumerate(raw_list)
        ]
    return FakeGraphReader(arcs=arcs, subjects=_subjects_from_arcs(arcs), facets=facets)


def _options_response(
    req: OptionsRequest,
    *,
    graph: FakeGraph,
    sdmx: FakeSdmxClient | None = None,
    materialise_graph: FakeGraphReader | None = None,
    population_arcs: dict = _LIFE_EXPECTANCY_ARCS,
):
    sdmx = sdmx if sdmx is not None else FakeSdmxClient(observations={})
    materialise_graph = (
        materialise_graph
        if materialise_graph is not None
        else _materialise_graph_for(graph, arcs=population_arcs)
    )
    target = resolve_options_target(req, graph=graph, materialise_graph=materialise_graph)
    return target, build_options_response(
        req,
        target,
        graph=graph,
        deadline=time.monotonic() + 30.0,
        materialise_graph=materialise_graph,
        coverage=empty_coverage_snapshot(),
    )


# ---------------------------------------------------------------------------
# observationAbout scopes enumerate places with data for the resolved population.
# ---------------------------------------------------------------------------

_PLACE_NODES = {
    "country/GTM": {"label": "Guatemala", "type": "Country"},
    "country/USA": {"label": "United States", "type": "Country"},
    "country/VAT": {"label": "Vatican City", "type": "Country"},
    "country/ABW": {"label": "Aruba", "type": "Country"},
    "africa": {"label": "Africa", "type": "Continent"},
    "asia": {"label": "Asia", "type": "Continent"},
    "antarctica": {"label": "Antarctica", "type": "Continent"},
    "undata-geo/G00134000": {"label": "Americas", "type": "GeoRegion"},
    "Earth": {"label": "World", "type": "Planet"},
    "wikidataId/Q178136": {"label": "Sololá Department", "type": "AdministrativeArea1"},
    "wikidataId/Q21296012": {"label": "Amatitlán Department", "type": "AdministrativeArea1"},
    "wikidataId/Q466061": {"label": "Petén Department", "type": "AdministrativeArea1"},
}

# Graph containment. The `children` scope reads it for a country's departments. A region's
# children come from the membership policy, so Aruba under `africa` and `antarctica` is never
# listed.
_PLACE_CHILDREN = {
    "africa": {"Country": ["country/ABW"]},
    "antarctica": {"Country": ["country/ABW"]},
    "Earth": {
        "Country": ["country/GTM", "country/USA", "country/VAT", "country/ABW"],
        "Continent": ["africa", "asia"],
    },
    "country/GTM": {
        "AdministrativeArea1": [
            "wikidataId/Q178136",
            "wikidataId/Q21296012",
            "wikidataId/Q466061",
        ],
    },
}

# The graph names a provenance on every facet it serves; `select_facet` refuses one without.
_OBS_PROVENANCE = "dc/base/WorldDevelopmentIndicators"

_PLACE_OBS = {
    f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
        {
            "earliestDate": "1960",
            "latestDate": "2024",
            "obsCount": 65,
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_LIFE_EXPECTANCY_SV}|country/USA": [
        {
            "earliestDate": "1960",
            "latestDate": "2024",
            "obsCount": 65,
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_LIFE_EXPECTANCY_SV}|country/ABW": [
        {
            "earliestDate": "2000",
            "latestDate": "2024",
            "obsCount": 25,
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
}


def _place_graph(obs: dict | None = None) -> FakeGraph:
    return FakeGraph(
        nodes=_PLACE_NODES,
        obs=obs if obs is not None else _PLACE_OBS,
        detect={},
        resolve={},
        children=_PLACE_CHILDREN,
        enum_members={},
    )


class TestObservationAboutPeersScope:
    def test_country_anchor_happy_path(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        _target, resp = _options_response(req, graph=_place_graph())
        assert resp.options.truncated is False
        dcids = {i.value.ref.ref for i in resp.options.items}
        # GTM, USA, ABW have data; VAT does not.
        assert dcids == {"country/GTM", "country/USA", "country/ABW"}
        labels = {i.value.ref.ref: i.value.ref.label for i in resp.options.items}
        assert labels["country/GTM"] == "Guatemala"

    def test_continent_anchor_empty_result_is_valid(self):
        """Neither continent in the fixture (africa, asia) has data -- the
        peers enumeration correctly reports a valid, empty result rather
        than a refusal."""
        req = _place_request(entities={"observationAbout": ["africa"]})
        _target, resp = _options_response(req, graph=_place_graph())
        assert resp.options.items == []
        assert resp.options.truncated is False

    def test_unsupported_anchor_type_refuses(self):
        req = _place_request(
            entities={"observationAbout": ["wikidataId/Q178136"]}  # AdministrativeArea1
        )
        with pytest.raises(EngineInputError) as exc_info:
            _options_response(req, graph=_place_graph())
        assert exc_info.value.code == "unsupported_peers_anchor_type"
        assert exc_info.value.status == 400

    def test_no_bound_entity_defaults_to_country(self):
        """With no anchor, peer options default to countries with data."""
        req = _place_request(entities={})
        _target, resp = _options_response(req, graph=_place_graph())
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/GTM", "country/USA", "country/ABW"}

    def test_several_same_typed_anchors_agree_regardless_of_posted_order(self):
        req_gtm_first = _place_request(
            entities={"observationAbout": ["country/GTM", "country/USA"]}
        )
        req_usa_first = _place_request(
            entities={"observationAbout": ["country/USA", "country/GTM"]}
        )
        _t1, resp1 = _options_response(req_gtm_first, graph=_place_graph())
        _t2, resp2 = _options_response(req_usa_first, graph=_place_graph())
        dcids1 = {i.value.ref.ref for i in resp1.options.items}
        dcids2 = {i.value.ref.ref for i in resp2.options.items}
        assert dcids1 == dcids2 == {"country/GTM", "country/USA", "country/ABW"}

    def test_differing_anchor_types_refuse_mixed_peers_anchor_types(self):
        req = _place_request(entities={"observationAbout": ["country/GTM", "africa"]})
        with pytest.raises(EngineInputError) as exc_info:
            _options_response(req, graph=_place_graph())
        assert exc_info.value.code == "mixed_peers_anchor_types"
        assert exc_info.value.pointer == "/identity/entities/observationAbout"

    def test_duplicate_anchor_dcids_do_not_trigger_mixed_peers_anchor_types(self):
        req = _place_request(entities={"observationAbout": ["country/GTM", "country/GTM"]})
        _target, resp = _options_response(req, graph=_place_graph())
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/GTM", "country/USA", "country/ABW"}

    def test_deterministic_ordering(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        _t1, resp1 = _options_response(req, graph=graph)
        _t2, resp2 = _options_response(req, graph=graph)
        dcids1 = [i.value.ref.ref for i in resp1.options.items]
        dcids2 = [i.value.ref.ref for i in resp2.options.items]
        assert dcids1 == dcids2
        assert dcids1 == ["country/GTM", "country/USA", "country/ABW"]

    def test_truncation_sets_truncated_true(self, search_settings):
        search_settings(max_options=2)
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        _target, resp = _options_response(req, graph=_place_graph())
        assert resp.options.truncated is True
        assert len(resp.options.items) <= 2

    def test_coverage_populated_only_under_the_flag(self):
        req_no_coverage = _place_request(entities={"observationAbout": ["country/GTM"]})
        _target, resp = _options_response(req_no_coverage, graph=_place_graph())
        assert all(item.coverage is None for item in resp.options.items)

        req_coverage = _place_request(
            entities={"observationAbout": ["country/GTM"]}, include_coverage=True
        )
        _target2, resp2 = _options_response(req_coverage, graph=_place_graph())
        by_dcid = {i.value.ref.ref: i for i in resp2.options.items}
        assert by_dcid["country/GTM"].coverage.has_data is True
        assert by_dcid["country/GTM"].coverage.observation_count == 65


# ---------------------------------------------------------------------------
# Union membership admits a candidate with data for either gender member.
# ---------------------------------------------------------------------------

_DEPT_UNION_OBS = {
    f"{_GENDER_SV_MALE}|wikidataId/Q178136": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_GENDER_SV_FEMALE}|wikidataId/Q178136": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    # Amatitlán has data for one member and qualifies under union membership.
    f"{_GENDER_SV_MALE}|wikidataId/Q21296012": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    # Petén has no matching member and is excluded.
}


class TestObservationAboutChildrenScope:
    def test_country_anchor_department_union(self):
        """Union across the two resolved StatVars: Sololá (both members) and
        Amatitlán (one member only) both qualify; Petén (neither) does not."""
        req = _place_request(
            shape=_GENDER_SHAPE,
            slots=_GENDER_SLOTS,
            entities={"observationAbout": ["country/GTM"]},
            scope="children",
        )
        graph = _place_graph(obs=_DEPT_UNION_OBS)
        _target, resp = _options_response(req, graph=graph, population_arcs=_GENDER_ARCS)
        assert resp.options.truncated is False
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"wikidataId/Q178136", "wikidataId/Q21296012"}

    @pytest.mark.parametrize("region", ["africa", "undata-geo/G00134000"])
    def test_region_anchor_lists_the_policys_countries_with_data(self, declare_regions, region):
        """A region's children are the countries the membership policy holds for it that
        hold data, the members an answer binds for it: Guatemala and the United States, not
        Vatican City (no data), and not Aruba, which only the graph's containment holds. The
        policy decides what is a region, whatever its graph type: dev types the Americas a
        `GeoRegion`, a type the children scope otherwise refuses."""
        declare_regions({region: ["country/GTM", "country/USA", "country/VAT"]})
        req = _place_request(entities={"observationAbout": [region]}, scope="children")
        _target, resp = _options_response(req, graph=_place_graph())
        assert [i.value.ref.ref for i in resp.options.items] == ["country/GTM", "country/USA"]
        assert resp.options.truncated is False

    def test_region_the_policy_does_not_hold_lists_no_children(self):
        """Antarctica holds no country under the membership policy, so its children scope
        lists none, whatever its graph containment holds."""
        req = _place_request(entities={"observationAbout": ["antarctica"]}, scope="children")
        _target, resp = _options_response(req, graph=_place_graph())
        assert resp.options.items == []
        assert resp.options.truncated is False

    def test_empty_children_is_valid_empty_result(self):
        req = _place_request(
            entities={"observationAbout": ["country/USA"]},  # no AdministrativeArea1 entry
            scope="children",
        )
        _target, resp = _options_response(req, graph=_place_graph())
        assert resp.options.items == []
        assert resp.options.truncated is False

    def test_unsupported_anchor_type_refuses(self):
        req = _place_request(
            entities={"observationAbout": ["wikidataId/Q178136"]},  # AdministrativeArea1
            scope="children",
        )
        with pytest.raises(EngineInputError) as exc_info:
            _options_response(req, graph=_place_graph())
        assert exc_info.value.code == "unsupported_children_anchor_type"
        assert exc_info.value.status == 400

    def test_no_bound_entity_refuses(self):
        req = _place_request(entities={}, scope="children")
        with pytest.raises(EngineInputError) as exc_info:
            _options_response(req, graph=_place_graph())
        assert exc_info.value.code == "children_anchor_required"
        assert exc_info.value.status == 400

    def test_multiple_distinct_anchors_refuse_children_anchor_ambiguous(self):
        req = _place_request(
            entities={"observationAbout": ["country/GTM", "country/USA"]}, scope="children"
        )
        with pytest.raises(EngineInputError) as exc_info:
            _options_response(req, graph=_place_graph())
        assert exc_info.value.code == "children_anchor_ambiguous"
        assert exc_info.value.pointer == "/identity/entities/observationAbout"
        assert exc_info.value.code != "children_anchor_required"

    def test_duplicate_anchor_dcids_do_not_trigger_children_anchor_ambiguous(self):
        req = _place_request(
            entities={"observationAbout": ["country/GTM", "country/GTM"]}, scope="children"
        )
        _target, resp = _options_response(req, graph=_place_graph())
        assert resp.options.items == []
        assert resp.options.truncated is False


# ---------------------------------------------------------------------------
# A range probe reads dates: complete dates give an exact count, short ones breadth.
# ---------------------------------------------------------------------------


class TestObservationAboutWindowedCoverage:
    def test_windowed_request_demotes_to_breadth_not_an_exact_count(self):
        """The fixture lists none of its facets' 65 dates, as a dated read short of a
        facet's count returns, so the window's count is a breadth estimate."""
        req = _place_request(
            entities={"observationAbout": ["country/GTM"]},
            requested_window=IdentityWindowRange(start_year=2015, end_year=2019),
            include_coverage=True,
        )
        _target, resp = _options_response(req, graph=_place_graph())
        item = next(i for i in resp.options.items if i.value.ref.ref == "country/GTM")
        assert isinstance(item.coverage, CoverageBreadth), (
            "a windowed coverage request over facets short of their dates must "
            f"demote to CoverageBreadth; got {type(item.coverage).__name__}"
        )
        assert item.coverage.has_data is True

    def test_windowed_request_counts_the_points_a_dated_probe_reads_in_the_window(self):
        """A range request's coverage probe reads dates, so a facet listing every date
        counts its points inside 2015 to 2019 exactly."""
        years = [str(year) for year in range(2010, 2021)]
        obs = {
            **_PLACE_OBS,
            f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
                {
                    "earliestDate": years[0],
                    "latestDate": years[-1],
                    "obsCount": len(years),
                    "provenanceId": _OBS_PROVENANCE,
                    "dates": years,
                    "values": [1.0] * len(years),
                },
            ],
        }
        req = _place_request(
            entities={"observationAbout": ["country/GTM"]},
            requested_window=IdentityWindowRange(start_year=2015, end_year=2019),
            include_coverage=True,
        )
        _target, resp = _options_response(req, graph=_place_graph(obs))
        item = next(i for i in resp.options.items if i.value.ref.ref == "country/GTM")
        assert isinstance(item.coverage, CoverageExact)
        assert item.coverage.observation_count == 5


# ---------------------------------------------------------------------------
# A bound facet narrows membership; a candidate needs a matching facet on one member.
# ---------------------------------------------------------------------------

_UNIT_BOUND_OBS = {
    f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 100,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_LIFE_EXPECTANCY_SV}|country/USA": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 50,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
}


def _unit_bound_request(
    *,
    include_coverage: bool = False,
    shape: dict = _LIFE_EXPECTANCY_SHAPE,
    slots: list[IdentitySlot] | None = None,
    requested_window=None,
) -> OptionsRequest:
    return _place_request(
        shape=shape,
        slots=slots,
        entities={},
        facets={"unit": IdentityBindingValue(ref="USD")},
        include_coverage=include_coverage,
        requested_window=requested_window,
    )


_TWO_SV_UNIT_BOUND_OBS = {
    f"{_GENDER_SV_MALE}|country/GTM": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    # GTM's second StatVar only carries a EUR facet.
    f"{_GENDER_SV_FEMALE}|country/GTM": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_GENDER_SV_MALE}|country/USA": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_GENDER_SV_FEMALE}|country/USA": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
}


class TestObservationAboutFacetBoundMembership:
    def test_unit_bound_identity_excludes_non_matching_candidates(self):
        req = _unit_bound_request()
        _target, resp = _options_response(req, graph=_place_graph(obs=_UNIT_BOUND_OBS))
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/GTM"}

    @pytest.mark.parametrize(
        ("include_coverage", "requested_window", "dated"),
        [
            pytest.param(
                False,
                IdentityWindowRange(start_year=2015, end_year=2019),
                False,
                id="membership-under-a-range",
            ),
            pytest.param(
                True,
                IdentityWindowRange(start_year=2015, end_year=2019),
                True,
                id="coverage-under-a-range",
            ),
            pytest.param(True, None, False, id="coverage-under-every-date"),
        ],
    )
    def test_a_facet_bound_read_carries_dates_only_for_coverage_under_a_range(
        self, include_coverage, requested_window, dated
    ):
        """Membership judges a facet by its axes, so a read for membership alone reads no
        dates; a read that also states coverage under a range reads them."""
        graph = _place_graph(obs=_UNIT_BOUND_OBS)
        materialise_graph = _materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS)
        req = _unit_bound_request(
            include_coverage=include_coverage, requested_window=requested_window
        )
        _options_response(req, graph=graph, materialise_graph=materialise_graph)
        assert materialise_graph.facet_reads == [("observation_facets_batch_many", dated)]

    def test_a_unit_request_on_a_cold_cache_answers_with_the_converted_options(self):
        """The route hands `compute_options` the materialise SDMX client, so a request-form
        unit binding decides its conversion instead of refusing 503 for a missing client.
        Every candidate carries the requested currency, so both places answer."""
        req = _place_request(
            facets={
                "unit": IdentityFacetValueRequest(
                    request=IdentityUnitRequest(currency="USD", prices="current")
                )
            }
        )
        obs = {
            key: [{**facet, "unit": "CurrencyUSD"} for facet in facets]
            for key, facets in _UNIT_BOUND_OBS.items()
        }
        graph = _place_graph(obs=obs)
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=_materialise_graph_for(
                    graph,
                    arcs={**_LIFE_EXPECTANCY_ARCS, "CurrencyUSD": {"typeOf": ("CurrencyUnit",)}},
                ),
                materialise_sdmx=sdmx_double(),
            ),
            raise_server_exceptions=False,
        )

        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))

        assert resp.status_code == 200, resp.text
        dcids = {i["value"]["ref"]["ref"] for i in resp.json()["options"]["items"]}
        assert dcids == {"country/GTM", "country/USA"}

    def test_membership_admitted_when_any_one_population_member_satisfies(self):
        """GTM qualifies from its first StatVar's USD facet.
        Its second StatVar has only EUR, and union membership still admits it.
        USA has USD facets on both StatVars."""
        req = _unit_bound_request(shape=_GENDER_SHAPE, slots=_GENDER_SLOTS)
        graph = _place_graph(obs=_TWO_SV_UNIT_BOUND_OBS)
        _target, resp = _options_response(req, graph=graph, population_arcs=_GENDER_ARCS)
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/GTM", "country/USA"}

    def test_coverage_reflects_only_matching_facets(self):
        req = _unit_bound_request(include_coverage=True)
        _target, resp = _options_response(req, graph=_place_graph(obs=_UNIT_BOUND_OBS))
        by_dcid = {i.value.ref.ref: i for i in resp.options.items}
        assert set(by_dcid) == {"country/GTM"}
        # The USD facet contributes 5 observations.
        # The EUR facet's 100 observations fall outside the binding.
        assert by_dcid["country/GTM"].coverage.observation_count == 5

    def test_a_null_method_pin_counts_only_the_facets_with_no_method(self):
        """Guatemala carries a recorded series with no method and an Estimated projection.
        Under a pin on the facets that declare no method, its coverage counts the recorded
        series' 5 observations and none of the projection's 3."""
        obs = {
            f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
                {
                    "earliestDate": "2010",
                    "latestDate": "2014",
                    "obsCount": 5,
                    "provenanceId": "dc/base/WHO",
                },
                {
                    "earliestDate": "2025",
                    "latestDate": "2027",
                    "obsCount": 3,
                    "measurementMethod": "Estimated",
                    "provenanceId": "dc/base/WHO",
                },
            ],
        }
        req = _place_request(
            entities={},
            facets={"measurementMethod": IdentityFacetValueAbsent(ref=None)},
            include_coverage=True,
        )
        _target, resp = _options_response(req, graph=_place_graph(obs=obs))
        by_dcid = {i.value.ref.ref: i for i in resp.options.items}
        assert set(by_dcid) == {"country/GTM"}
        assert by_dcid["country/GTM"].coverage.observation_count == 5

    def test_a_national_currency_pin_offers_only_places_with_a_facet_in_their_own(self):
        """Guatemala carries a quetzal series and the United States a dollar series, each
        its own currency. Aruba carries only a dollar series while the graph names the
        Aruban florin its currency, as WEO holds Panama's GDP in dollars beside the balboa.
        Vatican City, given the dollar as its currency here, carries only constant 2015
        dollars, which the answer never serves as its own currency. Pinning each place's own currency offers
        Guatemala and the United States."""
        from types import MappingProxyType

        from dfo_apis.search.retrieval.units.conversion_catalogue import (
            ConversionCatalogue,
            bound_conversion_catalogue,
        )

        def series(unit: str) -> list[dict]:
            return [{"earliestDate": "2010", "latestDate": "2014", "obsCount": 5, "unit": unit}]

        obs = {
            f"{_LIFE_EXPECTANCY_SV}|country/GTM": series("CurrencyGTQ"),
            f"{_LIFE_EXPECTANCY_SV}|country/USA": series("CurrencyUSD"),
            f"{_LIFE_EXPECTANCY_SV}|country/ABW": series("CurrencyUSD"),
            f"{_LIFE_EXPECTANCY_SV}|country/VAT": series("ConstantPriceUSDollar2015"),
        }
        catalogue = ConversionCatalogue(
            recipes=MappingProxyType({}),
            tables=MappingProxyType({}),
            national_currencies=MappingProxyType(
                {
                    "country/GTM": "GTQ",
                    "country/USA": "USD",
                    "country/ABW": "AWG",
                    "country/VAT": "USD",
                }
            ),
            default_base_year=2024,
        )
        national = IdentityFacetValueNationalCurrency(
            national_currency=IdentityCurrencyRole(role="observationAbout")
        )
        req = _place_request(entities={}, facets={"unit": national})
        with bound_conversion_catalogue(catalogue):
            _target, resp = _options_response(req, graph=_place_graph(obs=obs))
        assert sorted(i.value.ref.ref for i in resp.options.items) == [
            "country/GTM",
            "country/USA",
        ]

    def test_a_null_method_pin_offers_only_places_with_a_facet_declaring_no_method(self):
        """Guatemala carries a recorded series with no method; the United States only an
        Estimated projection. Pinning the facets that declare no method offers Guatemala."""
        obs = {
            f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
                {"earliestDate": "2010", "latestDate": "2014", "obsCount": 5},
            ],
            f"{_LIFE_EXPECTANCY_SV}|country/USA": [
                {
                    "earliestDate": "2025",
                    "latestDate": "2027",
                    "obsCount": 3,
                    "measurementMethod": "Estimated",
                },
            ],
        }
        req = _place_request(
            entities={}, facets={"measurementMethod": IdentityFacetValueAbsent(ref=None)}
        )
        _target, resp = _options_response(req, graph=_place_graph(obs=obs))
        assert [i.value.ref.ref for i in resp.options.items] == ["country/GTM"]

    @pytest.mark.parametrize(
        ("elected", "offered"),
        [("dc/base/WHO", ["country/GTM"]), (None, ["country/GTM", "country/USA"])],
        ids=["elected_dataset", "no_election"],
    )
    def test_a_pin_offers_only_places_the_members_elected_dataset_serves(self, elected, offered):
        """Guatemala's facet is the WHO dataset's and the United States' another dataset's.
        A member whose family elected WHO is read from WHO alone, as a mint reads it, so a
        pin that both facets satisfy offers Guatemala only, and its coverage counts the WHO
        facet. With no election both places are offered and ranking picks the larger facet."""
        obs = {
            f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
                {
                    "earliestDate": "2010",
                    "latestDate": "2014",
                    "obsCount": 5,
                    "provenanceId": "dc/base/WHO",
                },
                {
                    "earliestDate": "2000",
                    "latestDate": "2014",
                    "obsCount": 15,
                    "provenanceId": "dc/base/Other",
                },
            ],
            f"{_LIFE_EXPECTANCY_SV}|country/USA": [
                {
                    "earliestDate": "2010",
                    "latestDate": "2014",
                    "obsCount": 5,
                    "provenanceId": "dc/base/Other",
                },
            ],
        }
        req = _place_request(
            entities={},
            facets={"measurementMethod": IdentityFacetValueAbsent(ref=None)},
            include_coverage=True,
        )
        graph = _place_graph(obs=obs)
        materialise_graph = _materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS)
        target = resolve_options_target(req, graph=graph, materialise_graph=materialise_graph)
        if elected is not None:
            target = dataclasses.replace(
                target,
                population=dataclasses.replace(
                    target.population,
                    datasets={
                        _LIFE_EXPECTANCY_SV: ElectedDataset(
                            provenance=elected,
                            provenances=(elected,),
                            recorded_provenances=("dc/base/Other", "dc/base/WHO"),
                        )
                    },
                ),
            )

        resp = build_options_response(
            req,
            target,
            graph=graph,
            deadline=time.monotonic() + 30.0,
            materialise_graph=materialise_graph,
            coverage=empty_coverage_snapshot(),
        )

        by_dcid = {i.value.ref.ref: i for i in resp.options.items}
        assert sorted(by_dcid) == offered
        # Coverage counts the one source the plan elects: WHO's, or the larger by ranking.
        expected_count = 5 if elected is not None else 15
        assert by_dcid["country/GTM"].coverage.observation_count == expected_count

    def test_no_facet_bindings_leaves_options_unchanged(self):
        graph = _place_graph(obs=_UNIT_BOUND_OBS)
        req = _place_request(entities={})
        _target, resp = _options_response(req, graph=graph)
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/GTM", "country/USA"}


# ---------------------------------------------------------------------------
# A set binding requires every member on one StatVar's facet list.
# ---------------------------------------------------------------------------

_SET_BOUND_SINGLE_SV_OBS = {
    f"{_LIFE_EXPECTANCY_SV}|country/GTM": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_LIFE_EXPECTANCY_SV}|country/USA": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 7,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
}

_SET_BOUND_TWO_SV_OBS = {
    f"{_GENDER_SV_MALE}|country/GTM": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    # GTM's second StatVar carries only EUR -- neither of GTM's two StatVars
    # carries both members on its own, even though pooling across both would.
    f"{_GENDER_SV_FEMALE}|country/GTM": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_GENDER_SV_MALE}|country/USA": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
    f"{_GENDER_SV_FEMALE}|country/USA": [
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "USD",
            "provenanceId": _OBS_PROVENANCE,
        },
        {
            "earliestDate": "2010",
            "latestDate": "2020",
            "obsCount": 5,
            "unit": "EUR",
            "provenanceId": _OBS_PROVENANCE,
        },
    ],
}


def _set_bound_request(
    refs: list[str],
    *,
    shape: dict = _LIFE_EXPECTANCY_SHAPE,
    slots: list[IdentitySlot] | None = None,
) -> OptionsRequest:
    return _place_request(
        shape=shape, slots=slots, entities={}, facets={"unit": IdentityBindingSet(refs=refs)}
    )


class TestObservationAboutSetBindingMembership:
    def test_partial_member_on_a_stat_var_excludes_the_candidate(self):
        """GTM's only StatVar carries USD but not EUR -- a `{USD, EUR}`
        binding excludes it even though its one USD facet would satisfy an
        any-member reading. USA, whose StatVar carries both members, stays."""
        req = _set_bound_request(["USD", "EUR"])
        _target, resp = _options_response(req, graph=_place_graph(obs=_SET_BOUND_SINGLE_SV_OBS))
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/USA"}

    def test_multi_stat_var_split_members_excludes_the_candidate(self):
        """A `{USD, EUR}` binding where GTM's first StatVar carries only USD
        and its second carries only EUR must exclude GTM: neither StatVar's
        own facet list covers both members, even though pooling facets
        ACROSS the two StatVars would -- unaffected by the any-one-StatVar
        union fix, since NEITHER StatVar individually satisfies the set.
        USA, whose every StatVar carries both members, stays."""
        req = _set_bound_request(["USD", "EUR"], shape=_GENDER_SHAPE, slots=_GENDER_SLOTS)
        graph = _place_graph(obs=_SET_BOUND_TWO_SV_OBS)
        _target, resp = _options_response(req, graph=graph, population_arcs=_GENDER_ARCS)
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/USA"}


# ---------------------------------------------------------------------------
# Presence reads use the SDMX byte cap and return typed refusals on cap trips.
# ---------------------------------------------------------------------------


class _SpyPresenceGraph(FakeGraph):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.entities_with_data_max_bytes: list[int | None] = []

    def entities_with_data(self, variable_dcids, entity_dcids, *, max_bytes=None):
        self.entities_with_data_max_bytes.append(max_bytes)
        return super().entities_with_data(variable_dcids, entity_dcids, max_bytes=max_bytes)


class _CapExceededPresenceGraph(FakeGraph):
    def entities_with_data(self, variable_dcids, entity_dcids, *, max_bytes=None):
        raise GraphCapExceededError(
            "simulated cap trip",
            cap_kind="bytes",
            cap=max_bytes or 0,
            observed=(max_bytes or 0) + 1,
        )


class TestObservationAboutPresenceReadIsBounded:
    def test_entities_with_data_is_called_with_the_sdmx_byte_cap(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _SpyPresenceGraph(
            nodes=_PLACE_NODES,
            obs=_PLACE_OBS,
            detect={},
            resolve={},
            children=_PLACE_CHILDREN,
            enum_members={},
        )
        _target, _resp = _options_response(req, graph=graph)
        assert graph.entities_with_data_max_bytes == [settings().sdmx_max_bytes]

    def test_cap_trip_yields_a_typed_refusal_not_a_500(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _CapExceededPresenceGraph(
            nodes=_PLACE_NODES,
            obs=_PLACE_OBS,
            detect={},
            resolve={},
            children=_PLACE_CHILDREN,
            enum_members={},
        )
        with pytest.raises(EngineInputError) as exc_info:
            _options_response(req, graph=graph)
        assert exc_info.value.code == "scope_too_broad"
        assert exc_info.value.status == 422
        assert exc_info.value.pointer == "/for/role"


# ---------------------------------------------------------------------------
# Directional options use the declared role and filter by the opposite anchor.
# ---------------------------------------------------------------------------

_DIRECTIONAL_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "EconomicActivity",
    "measured_property": "amount",
    "stat_type": "measuredValue",
}
_DIRECTIONAL_SV_DCID = "TESTFIXTURE/OptionsSurfaceRoleAxes/BothAxes"
_DIRECTIONAL_DEST_DCID = "country/KEN"
_DIRECTIONAL_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    _DIRECTIONAL_SV_DCID: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("EconomicActivity",),
        "measuredProperty": ("amount",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": (),
        "observationProperties": ("financingProvider", "financingRecipient"),
    },
}


def _directional_graph() -> FakeGraph:
    nodes = {
        "country/KEN": {"label": "Kenya", "type": "Country"},
        "country/UGA": {"label": "Uganda", "type": "Country"},
        "country/FRA": {"label": "France", "type": "Country"},
        "country/DEU": {"label": "Germany", "type": "Country"},
        "DACAfrica": {"label": "Africa, Total", "type": "DACGroup"},
        _DIRECTIONAL_GROUP: {"label": "Developing countries, Total", "type": "DACGroup"},
    }
    return FakeGraph(nodes=nodes, obs={}, detect={}, resolve={})


_DIRECTIONAL_GROUP = "TESTFIXTURE/OptionsSurfaceRoleAxes/DevelopingCountries"
"""A recipient group the fixture code index does not list, so it carries no kind whatever
its graph type."""


def _directional_request(
    *,
    role: str,
    entities: dict[str, list[str]] | None = None,
    scope: str | None = None,
    requested_window=None,
) -> OptionsRequest:
    identity = _place_identity(
        shape=_DIRECTIONAL_SHAPE,
        entities=entities if entities is not None else {"destination": [_DIRECTIONAL_DEST_DCID]},
        requested_window=requested_window,
    )
    return OptionsRequest(identity=identity, **{"for": OptionsFor(role=role, scope=scope)})


_DIRECTIONAL_ROLE_NAMES = RoleNames(donor="financingProvider", recipient="financingRecipient")
_DIRECTIONAL_UNBOUND_DONOR = "TESTFIXTURE/OptionsSurfaceRoleAxes/UnboundDonor"


def _directional_coverage_rows(
    *,
    role: str,
    members: list[str],
    opposite_dcids: list[str] | None = None,
    noise: list[tuple[str, str]] = (),
    facet_id: str = "f1",
) -> list[CoverageRow]:
    """Builds role-axis coverage rows crossed with opposite anchors.

    `noise` adds a separate-facet pair to test opposite-anchor filtering."""
    coverage_role = "recipient" if role == "destination" else "donor"
    opposite = opposite_dcids or [_DIRECTIONAL_UNBOUND_DONOR]
    rows: list[CoverageRow] = [
        (
            _DIRECTIONAL_SV_DCID,
            facet_id,
            *((opp, member) if coverage_role == "recipient" else (member, opp)),
            [2020],
        )
        for member in members
        for opp in opposite
    ]
    rows += [
        (_DIRECTIONAL_SV_DCID, "noise", donor, recipient, [2020]) for donor, recipient in noise
    ]
    return rows


def _directional_response(
    *, role: str, monkeypatch: pytest.MonkeyPatch, rows: list[CoverageRow], requested_window=None
):
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch, rows, role_names={_DIRECTIONAL_SV_DCID: _DIRECTIONAL_ROLE_NAMES}
    )
    graph = _directional_graph()
    sdmx = FakeSdmxClient(observations={}, availability={})
    req = _directional_request(role=role, requested_window=requested_window)
    target = resolve_options_target(req, graph=graph, materialise_graph=_reader(_DIRECTIONAL_ARCS))
    resp = build_options_response(
        req,
        target,
        graph=graph,
        deadline=time.monotonic() + 30.0,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    return target, resp, sdmx


class TestDirectionalOptions:
    def test_places_the_un_refused_during_the_read_are_reported(self, monkeypatch):
        build_set = surface._directional_options_set

        def refusing(*args, **kwargs):
            note_un_blocked_places(["country/XYZ"])
            return build_set(*args, **kwargs)

        monkeypatch.setattr(surface, "_directional_options_set", refusing)
        rows = _directional_coverage_rows(role="destination", members=["country/KEN"])
        _target, resp, _sdmx = _directional_response(
            role="destination", monkeypatch=monkeypatch, rows=rows
        )

        (warning,) = [w for w in resp.diagnostics.warnings if w.code == UN_SYSTEM_UNAVAILABLE]
        assert "country/XYZ" in warning.message

    def test_a_failed_un_read_is_named_without_a_label_read(self, monkeypatch):
        """The door holds no member names, so the warning names the failed variable `""`
        with no read of the deployment that just failed."""
        build_set = surface._directional_options_set

        def failing(*args, **kwargs):
            record = un_unavailability_record()
            assert record is not None
            record.add_failure(
                UnReadFailure(variables=("undata/who/MORT",), places=("country/KEN",), detail="")
            )
            return build_set(*args, **kwargs)

        monkeypatch.setattr(surface, "_directional_options_set", failing)
        rows = _directional_coverage_rows(role="destination", members=["country/KEN"])
        _target, resp, _sdmx = _directional_response(
            role="destination", monkeypatch=monkeypatch, rows=rows
        )

        (warning,) = [w for w in resp.diagnostics.warnings if w.code == UN_SYSTEM_UNAVAILABLE]
        assert warning.params is not None
        assert warning.params["variable_labels"] == [""]

    def test_destination_request_returns_coverage_members_with_labels(self, monkeypatch):
        """Each member carries the party kind the fixture code index lists for it, and a group
        the index does not list carries none."""
        rows = _directional_coverage_rows(
            role="destination",
            members=["country/KEN", "country/UGA", "DACAfrica", _DIRECTIONAL_GROUP],
        )
        _target, resp, _sdmx = _directional_response(
            role="destination", monkeypatch=monkeypatch, rows=rows
        )
        dcids = [i.value.ref.ref for i in resp.options.items]
        assert dcids == ["DACAfrica", _DIRECTIONAL_GROUP, "country/KEN", "country/UGA"]
        labels = {i.value.ref.ref: i.value.ref.label for i in resp.options.items}
        assert labels["country/UGA"] == "Uganda"
        assert [i.party_kind for i in resp.options.items] == ["total", None, "party", "party"]
        assert resp.options.truncated is False

    def test_destination_request_is_windowed_by_the_requested_window(self, monkeypatch):
        """A 2015-2025 window includes Uganda's 2020 row and excludes Kenya's 2010 row."""
        rows = [
            (_DIRECTIONAL_SV_DCID, "f1", _DIRECTIONAL_UNBOUND_DONOR, "country/KEN", [2010]),
            (_DIRECTIONAL_SV_DCID, "f1", _DIRECTIONAL_UNBOUND_DONOR, "country/UGA", [2020]),
        ]
        window = IdentityWindowRange(start_year=2015, end_year=2025)
        _target, resp, _sdmx = _directional_response(
            role="destination", monkeypatch=monkeypatch, rows=rows, requested_window=window
        )
        dcids = [i.value.ref.ref for i in resp.options.items]
        assert dcids == ["country/UGA"]

    def test_origin_request_is_filtered_by_the_bound_destination(self, monkeypatch):
        rows = _directional_coverage_rows(
            role="origin",
            members=["country/DEU", "country/FRA"],
            opposite_dcids=[_DIRECTIONAL_DEST_DCID],
            # A donor with data only at a DIFFERENT recipient: proves the
            # bound-destination filter actually narrows the coverage
            # lookup, not merely that the seeded members come back.
            noise=[("country/JPN", "country/UGA")],
        )
        _target, resp, _sdmx = _directional_response(
            role="origin", monkeypatch=monkeypatch, rows=rows
        )
        dcids = [i.value.ref.ref for i in resp.options.items]
        assert dcids == ["country/DEU", "country/FRA"]

    def test_empty_coverage_read_is_a_valid_empty_result(self, monkeypatch):
        _target, resp, _sdmx = _directional_response(
            role="destination", monkeypatch=monkeypatch, rows=[]
        )
        assert resp.options.items == []
        assert resp.options.truncated is False


# ---------------------------------------------------------------------------
# A role-bearing population served end to end through the mounted route,
# proving the whole app wiring (materialise_graph population derivation,
# typed anchors, the directional coverage read) composes correctly -- not
# just the unit-level pieces above.
# ---------------------------------------------------------------------------


class TestDirectionalOptionsRouteWiring:
    def test_bound_destination_route_returns_filtered_origin_options(self, monkeypatch):
        """The mounted route derives a directional population and returns filtered origin options."""
        rows = _directional_coverage_rows(
            role="origin",
            members=["country/DEU", "country/FRA"],
            opposite_dcids=[_DIRECTIONAL_DEST_DCID],
        )
        _auto_coverage_index_1 = patch_coverage(
            monkeypatch, rows, role_names={_DIRECTIONAL_SV_DCID: _DIRECTIONAL_ROLE_NAMES}
        )
        graph = _directional_graph()
        sdmx = FakeSdmxClient(observations={}, availability={})
        req = _directional_request(role="origin")
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=sdmx,
                materialise_graph=_reader(_DIRECTIONAL_ARCS),
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 200, resp.text
        items = resp.json()["options"]["items"]
        assert [i["value"]["ref"]["ref"] for i in items] == ["country/DEU", "country/FRA"]
        assert [i["value"]["ref"]["label"] for i in items] == ["Germany", "France"]


# ---------------------------------------------------------------------------
# A bound-facet read is required for membership and propagates on failure.
# ---------------------------------------------------------------------------


class _FailingFacetsGraphReader(FakeGraphReader):
    lost: GraphReadError = GraphReadError("simulated transport error during the coverage probe")

    def observation_facets_batch(self, *, stat_var, entities, deadline: float | None = None):
        raise self.lost

    def observation_facets_batch_many(
        self, *, stat_vars, entities, needs_dates: bool = False, deadline: float | None = None
    ):
        raise self.lost


class TestFacetBoundMembershipFetchFailsClosed:
    @pytest.mark.parametrize(
        "lost",
        [GraphReadError("transport"), GraphDeadlineExceededError("late")],
        ids=["failed", "late"],
    )
    def test_binding_present_infra_error_surfaces_as_503_not_presence_only_options(self, lost):
        req = _unit_bound_request()
        graph = _place_graph(obs=_UNIT_BOUND_OBS)
        reader = _FailingFacetsGraphReader(
            arcs=_LIFE_EXPECTANCY_ARCS, subjects=_subjects_from_arcs(_LIFE_EXPECTANCY_ARCS)
        )
        reader.lost = lost
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=reader,
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True

    def test_materialise_graph_uninitialised_surfaces_as_503_via_the_none_guard(self):
        """The route's materialise-graph guard returns 503 before target resolution."""
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True

    def test_binding_present_non_infra_exception_also_propagates(self):
        class _BuggyGraphReader(FakeGraphReader):
            def observation_facets_batch(
                self, *, stat_var, entities, deadline: float | None = None
            ):
                raise ValueError("simulated bug, not a graph transport failure")

            def observation_facets_batch_many(
                self,
                *,
                stat_vars,
                entities,
                needs_dates: bool = False,
                deadline: float | None = None,
            ):
                raise ValueError("simulated bug, not a graph transport failure")

        req = _unit_bound_request()
        graph = _place_graph(obs=_UNIT_BOUND_OBS)
        with pytest.raises(ValueError):
            _options_response(
                req,
                graph=graph,
                materialise_graph=_BuggyGraphReader(
                    arcs=_LIFE_EXPECTANCY_ARCS, subjects=_subjects_from_arcs(_LIFE_EXPECTANCY_ARCS)
                ),
            )


# ---------------------------------------------------------------------------
# Optional coverage failures return candidates with a warning.
# ---------------------------------------------------------------------------


class TestCoverageProbeFailsOpen:
    @pytest.mark.parametrize("failing", ["facets", "facets-late", "declarations"])
    def test_observation_about_probe_failure_fails_open_with_a_warning(self, monkeypatch, failing):
        """The facet read or the read of the members' declared defaults fails, and the
        options come back without coverage, which would otherwise count each place's rows
        under a method its mint does not serve. A read past its deadline is stated as one."""
        req = _place_request(entities={"observationAbout": ["country/GTM"]}, include_coverage=True)
        graph = _place_graph()
        if failing.startswith("facets"):
            materialise_graph = _FailingFacetsGraphReader(
                arcs=_LIFE_EXPECTANCY_ARCS, subjects=_subjects_from_arcs(_LIFE_EXPECTANCY_ARCS)
            )
            if failing == "facets-late":
                materialise_graph.lost = GraphDeadlineExceededError("late")
        else:
            materialise_graph = _materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS)

            def failing_declaration_read(stat_vars, *, deadline=None):
                raise GraphInfraError("simulated transport error")

            monkeypatch.setattr(graph, "default_facet_policies", failing_declaration_read)
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=materialise_graph,
            )
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["options"]["items"], "the candidate place list must still be returned"
        assert all("coverage" not in item for item in payload["options"]["items"])
        codes = [w["code"] for w in payload["diagnostics"]["warnings"]]
        late = failing == "facets-late"
        assert (OPTION_COVERAGE_TIMED_OUT if late else OPTION_COVERAGE_PROBE_FAILED) in codes


# ---------------------------------------------------------------------------
# The wire must accept the published alias `for` only. `for_` is the internal
# Python attribute name; a client that discovers and posts it directly must
# be rejected exactly like any other undeclared field.
# ---------------------------------------------------------------------------


class TestForAliasWireRejection:
    def test_for_underscore_body_is_rejected(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        client = TestClient(
            search_app(
                graph=FakeGraph(nodes=_PLACE_NODES, obs={}, detect={}, resolve={}),
                resolver=make_resolver(
                    FakeGraph(nodes=_PLACE_NODES, obs={}, detect={}, resolve={})
                ),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
            ),
            raise_server_exceptions=False,
        )
        body = req.model_dump(by_alias=True, mode="json")
        body["for_"] = body.pop("for")
        resp = client.post("/api/search/options", json=body)
        assert resp.status_code == 400
        assert resp.json()["code"] == "request_invalid"

    def test_for_alias_body_is_accepted(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=_materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS),
            )
        )
        body = req.model_dump(by_alias=True, mode="json")
        assert "for" in body
        resp = client.post("/api/search/options", json=body)
        assert resp.status_code == 200, resp.text

    def test_model_validate_rejects_the_python_attribute_name(self):
        with pytest.raises(pydantic.ValidationError):
            OptionsRequest.model_validate(
                {
                    "identity": _place_identity().model_dump(mode="json"),
                    "for_": {"role": "observationAbout"},
                }
            )


# ---------------------------------------------------------------------------
# Route timing starts before target resolution.
# ---------------------------------------------------------------------------


class TestDiagnosticsReflectTheWholeRequest:
    def test_route_measures_total_time_from_before_resolution_not_after(self):
        real_resolve = resolve_options_target

        def _slow_resolve(*args, **kwargs):
            time.sleep(0.05)
            return real_resolve(*args, **kwargs)

        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("search.engine.app.resolve_options_target", _slow_resolve)
            client = TestClient(
                search_app(
                    graph=graph,
                    resolver=make_resolver(graph),
                    llm=FakeLLM(),
                    sdmx=FakeSdmxClient(observations={}),
                    materialise_graph=_materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS),
                )
            )
            resp = client.post(
                "/api/search/options", json=req.model_dump(by_alias=True, mode="json")
            )
        assert resp.status_code == 200
        assert resp.json()["diagnostics"]["timing_ms"]["total"] >= 50


# ---------------------------------------------------------------------------
# Facet reads are chunked and concurrency-limited, with no StatVar-count cap.
# ---------------------------------------------------------------------------


class TestFacetReadNoLongerBoundedByScopeMaxMembers:
    def test_load_bearing_probe_runs_regardless_of_population_size(self):
        req = _unit_bound_request(shape=_GENDER_SHAPE, slots=_GENDER_SLOTS)
        graph = _place_graph(obs=_TWO_SV_UNIT_BOUND_OBS)
        materialise_graph = _materialise_graph_for(graph, arcs=_GENDER_ARCS)

        _target, resp = _options_response(
            req, graph=graph, materialise_graph=materialise_graph, population_arcs=_GENDER_ARCS
        )

        # test_membership_admitted_when_any_one_population_member_satisfies'
        # own known-good result: no precheck exists to change it.
        dcids = {i.value.ref.ref for i in resp.options.items}
        assert dcids == {"country/GTM", "country/USA"}

    def test_coverage_only_probe_also_runs_regardless_of_population_size(self):
        req = _place_request(
            shape=_GENDER_SHAPE,
            slots=_GENDER_SLOTS,
            entities={"observationAbout": ["country/GTM"]},
            include_coverage=True,
        )
        graph = _place_graph(obs=_TWO_SV_UNIT_BOUND_OBS)
        materialise_graph = _materialise_graph_for(graph, arcs=_GENDER_ARCS)

        _target, resp = _options_response(
            req, graph=graph, materialise_graph=materialise_graph, population_arcs=_GENDER_ARCS
        )

        assert resp.options.items, "the candidate list must still be returned"
        # The probe ran, and real coverage attached.
        assert any(item.coverage is not None for item in resp.options.items)
        assert OPTION_COVERAGE_PROBE_FAILED not in [w.code for w in resp.diagnostics.warnings]

    def test_deadline_is_threaded_into_the_facet_read(self):
        """The deadline passed to build_options_response reaches
        observation_facets_via_materialise's chunked read."""

        class _DeadlineCapturingGraphReader(FakeGraphReader):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.deadlines: list[float | None] = []

            def observation_facets_batch(self, *, stat_var, entities, deadline=None):
                self.deadlines.append(deadline)
                return super().observation_facets_batch(
                    stat_var=stat_var, entities=entities, deadline=deadline
                )

            def observation_facets_batch_many(
                self, *, stat_vars, entities, needs_dates: bool = False, deadline=None
            ):
                self.deadlines.append(deadline)
                return super().observation_facets_batch_many(
                    stat_vars=stat_vars,
                    entities=entities,
                    needs_dates=needs_dates,
                    deadline=deadline,
                )

        req = _unit_bound_request()
        graph = _place_graph(obs=_UNIT_BOUND_OBS)
        materialise_graph = _DeadlineCapturingGraphReader(
            arcs=_LIFE_EXPECTANCY_ARCS,
            subjects=_subjects_from_arcs(_LIFE_EXPECTANCY_ARCS),
        )
        target = resolve_options_target(req, graph=graph, materialise_graph=materialise_graph)

        deadline = time.monotonic() + 30.0
        build_options_response(
            req,
            target,
            graph=graph,
            deadline=deadline,
            materialise_graph=materialise_graph,
            coverage=empty_coverage_snapshot(),
        )

        assert materialise_graph.deadlines, "the facet read must have been issued at all"
        assert all(d == deadline for d in materialise_graph.deadlines)


def test_place_options_read_the_variables_whole_breadth_once_by_the_request_deadline():
    """Each place option is a one-place plan over the same variables, and each ties at its
    place. A failed breadth read is never stored, so a read per option would start a profile
    flight per place; the request's binding reads the variable once, by the request's
    deadline, and every later tie reuses the failure."""
    places = ["country/FRA", "country/DEU", "country/KEN"]
    eur = MaterialiseFacet(
        facet_id="fEUR",
        provenance_id="P",
        unit="CurrencyEUR",
        obs_count=1,
        earliest_date="2020",
        latest_date="2020",
    )
    usd = dataclasses.replace(eur, facet_id="fUSD", unit="CurrencyUSD")
    reads: list[tuple[tuple[str, ...], float | None]] = []

    def failing_reader(stat_vars, *, deadline):
        reads.append((tuple(stat_vars), deadline))
        return {}

    class _Labels:
        def node_labels_batch(self, dcids):
            return {dcid: dcid for dcid in dcids}

    with bound_variable_breadth(failing_reader, refuse_unread=False):
        options = surface._build_observation_about_options(
            _Labels(),
            places,
            include_coverage=True,
            facets_batch={"sv": {place: [eur, usd] for place in places}},
            sv_dcids=["sv"],
            facet_bindings={},
            elected_units=None,
            date_request=None,
            declared=NO_DECLARED_POLICIES,
            deadline=123.0,
        )

    assert [option.value.ref.ref for option in options] == places
    assert reads == [(("sv",), 123.0)]
