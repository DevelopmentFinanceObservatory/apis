from __future__ import annotations

import asyncio
from typing import ClassVar

import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.models.spec.coverage import CoverageExact
from dfo_apis.search.models.terms.grammar import BindingSet, BindingValue
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._replies import NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_regions",
)


_SV = "Count_Person"
_DETECT_QUERY = "population"

_NODES: dict = {
    _SV: {
        "label": "Count Person",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Count Person"}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
    # "Guatemala City area" is a listed alternate name, so the fallback ladder admits a second
    # surface name for this dcid.
    "country/GTM": {
        "label": "Guatemala",
        "type": "Country",
        "arcs": {"alternateName": {"nodes": [{"value": "Guatemala City area"}]}},
    },
    "country/SLV": {"label": "El Salvador", "type": "Country"},
    "country/HND": {"label": "Honduras", "type": "Country"},
    "boreal": {"label": "Boreal", "type": "Continent", "arcs": {}},
    "austral": {"label": "Austral", "type": "Continent", "arcs": {}},
}
_DETECT: dict = {_DETECT_QUERY: {"svs": [_SV], "entities": []}}
_RESOLVE: dict = {
    "Guatemala": "country/GTM",
    "El Salvador": "country/SLV",
    "Honduras": "country/HND",
}
_PLACES: dict = {
    "Boreal": {"dcid": "boreal", "type_of": "Continent"},
    "Austral": {"dcid": "austral", "type_of": "Continent"},
}
# Three members each, so the two regions' probe union has six places.
_BOREAL = ["country/B1", "country/B2", "country/B3"]
_AUSTRAL = ["country/A1", "country/A2", "country/A3"]
_CHILDREN: dict = {"boreal": {"Country": _BOREAL}, "austral": {"Country": _AUSTRAL}}


@pytest.fixture
def _regions(declare_regions):
    declare_regions({"boreal": _BOREAL, "austral": _AUSTRAL})


# The graph names a provenance on every facet it serves; `select_facet` refuses one without.
_SOURCE = "dc/base/PlaceFixture"


class _FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=None), None


def _run(
    entities: list[str],
    *,
    role_query: str,
    obs: dict,
    resolve: dict | None = None,
    nodes: dict | None = None,
    variable_index: int = 0,
) -> RegionResult:
    graph = FakeGraph(
        nodes=nodes if nodes is not None else _NODES,
        detect=_DETECT,
        resolve=resolve if resolve is not None else _RESOLVE,
        obs=obs,
        places=_PLACES,
        children=_CHILDREN,
    )
    return asyncio.run(
        resolve_variable(
            _DETECT_QUERY,
            identity_version="spec1",
            entities=entities,
            date_request=None,
            detect_query=_DETECT_QUERY,
            role_query=role_query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            base_timing={},
            variable_index=variable_index,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def _where_slot(result: RegionResult):
    return next(s for s in result.specs[0].resolved.slots if s.key.axis == "where")


def test_two_named_countries_bind_as_set_with_distinct_country_count():
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
            {"earliestDate": "2019", "latestDate": "2019", "obsCount": 1, "provenanceId": _SOURCE},
        ],
        f"{_SV}|country/SLV": [
            {"earliestDate": "2021", "latestDate": "2021", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Guatemala", "El Salvador"],
        role_query="population Guatemala El Salvador",
        obs=obs,
    )
    assert result.status == "definite", f"expected definite, got {result.status!r}"
    spec = result.specs[0]
    where = _where_slot(result)
    assert isinstance(where.binding, BindingSet)
    assert [v.ref.ref for v in where.binding.values] == ["country/GTM", "country/SLV"]
    assert {e.ref for e in spec.resolved.entities} == {"country/GTM", "country/SLV"}
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.dimensions is not None
    countries_dim = next(d for d in spec.resolved.coverage.dimensions if d.label == "countries")
    assert countries_dim.count == 2  # Three facets represent 2 distinct countries.


def test_probe_union_covers_region_mix():
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Guatemala", "Boreal"],
        role_query="population Guatemala Boreal",
        obs=obs,
    )
    assert result.status == "definite", f"expected definite, got {result.status!r}"
    spec = result.specs[0]
    where = _where_slot(result)
    assert isinstance(where.binding, BindingSet)
    assert [v.ref.ref for v in where.binding.values] == [*_BOREAL, "country/GTM"]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.dimensions is not None
    countries_dim = next(d for d in spec.resolved.coverage.dimensions if d.label == "countries")
    assert countries_dim.count == 1  # Guatemala contributes the one country in coverage.


def test_probe_union_covers_two_regions():
    obs = {
        f"{_SV}|country/B1": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
        f"{_SV}|country/A1": [
            {"earliestDate": "2021", "latestDate": "2021", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Boreal", "Austral"],
        role_query="population Boreal Austral",
        obs=obs,
    )
    assert result.status == "definite", f"expected definite, got {result.status!r}"
    spec = result.specs[0]
    where = _where_slot(result)
    assert isinstance(where.binding, BindingSet)
    assert [v.ref.ref for v in where.binding.values] == [*_AUSTRAL, *_BOREAL]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.dimensions is not None
    countries_dim = next(d for d in spec.resolved.coverage.dimensions if d.label == "countries")
    assert countries_dim.count == 2  # one positive member from EACH region


def test_eleven_named_countries_all_bind_and_no_warning_is_served():
    dcids = [f"country/N{i:02d}" for i in range(11)]
    names = [f"Northland {i:02d}" for i in range(11)]
    obs = {
        f"{_SV}|{dcids[10]}": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        names,
        role_query=f"population {' '.join(names)}",
        obs=obs,
        resolve=dict(zip(names, dcids, strict=True)),
        nodes={
            _SV: _NODES[_SV],
            **{
                dcid: {"label": name, "type": "Country"}
                for name, dcid in zip(names, dcids, strict=True)
            },
        },
    )
    assert result.status == "definite"
    assert [w.code for w in result.warnings] == ["membership_unverified"]
    where = _where_slot(result)
    assert isinstance(where.binding, BindingSet)
    assert [v.ref.ref for v in where.binding.values] == dcids
    assert [e.ref for e in result.specs[0].resolved.entities] == dcids


def test_named_places_over_the_place_bound_answer_entity_set_too_large(search_settings):
    search_settings(max_child_places=2)
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Guatemala", "El Salvador", "Honduras"],
        role_query="population Guatemala El Salvador Honduras",
        obs=obs,
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "entity_set_too_large"
    assert result.specs == ()


def test_named_places_at_the_place_bound_bind(search_settings):
    search_settings(max_child_places=3)
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Guatemala", "El Salvador", "Honduras"],
        role_query="population Guatemala El Salvador Honduras",
        obs=obs,
    )
    assert result.status == "definite"
    assert {e.ref for e in result.specs[0].resolved.entities} == {
        "country/GTM",
        "country/SLV",
        "country/HND",
    }


def test_probe_union_over_the_place_bound_answers_entity_set_too_large(search_settings):
    search_settings(max_child_places=3)
    obs = {
        f"{_SV}|country/B1": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Boreal", "Austral"],
        role_query="population Boreal Austral",
        obs=obs,
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "entity_set_too_large"
    assert result.specs == ()


def test_two_surface_names_one_dcid_stays_scalar():
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Guatemala", "Guatemala City area"],
        role_query="population Guatemala Guatemala City area",
        obs=obs,
        resolve={
            "Guatemala": "country/GTM",
            "Guatemala City area": "country/GTM",
        },
    )
    assert result.status == "definite"
    where = _where_slot(result)
    assert isinstance(where.binding, BindingValue)
    assert where.binding.value.ref.ref == "country/GTM"


def test_single_named_place_stays_scalar_value_binding():
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(["Guatemala"], role_query="population Guatemala", obs=obs)
    assert result.status == "definite"
    where = _where_slot(result)
    assert isinstance(where.binding, BindingValue)
    assert where.binding.value.ref.ref == "country/GTM"


def test_the_answer_keeps_both_places_in_its_where_slot():
    obs = {
        f"{_SV}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE},
        ],
    }
    result = _run(
        ["Guatemala", "El Salvador"],
        role_query="population Guatemala El Salvador",
        obs=obs,
    )
    assert result.status == "definite"
    where = next(s for s in result.specs[0].resolved.slots if s.key.axis == "where")
    assert isinstance(where.binding, BindingSet)
    assert {v.ref.ref for v in where.binding.values} == {"country/GTM", "country/SLV"}


class TestCandidatesEveryShapeCarriesFullPlaceSet:
    _SV_A = "Count_Person"
    _SV_B = "Count_Household"
    _NODES: ClassVar[dict] = {
        _SV_A: {
            "label": "Count Person",
            "type": "StatisticalVariable",
            "arcs": {
                "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                "name": {"nodes": [{"value": "Count Person"}]},
                "populationType": {"nodes": [{"dcid": "Person"}]},
                "measuredProperty": {"nodes": [{"dcid": "count"}]},
                "statType": {"nodes": [{"dcid": "measuredValue"}]},
            },
        },
        _SV_B: {
            "label": "Count Household",
            "type": "StatisticalVariable",
            "arcs": {
                "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                "name": {"nodes": [{"value": "Count Household"}]},
                "populationType": {"nodes": [{"dcid": "Household"}]},
                "measuredProperty": {"nodes": [{"dcid": "count"}]},
                "statType": {"nodes": [{"dcid": "measuredValue"}]},
            },
        },
        "country/GTM": {"label": "Guatemala", "type": "Country"},
        "country/SLV": {"label": "El Salvador", "type": "Country"},
    }
    _DETECT_QUERY = "population"
    _DETECT: ClassVar[dict] = {
        _DETECT_QUERY: {"svs": [_SV_A, _SV_B], "cosine_scores": [0.9, 0.85]},
    }
    _RESOLVE: ClassVar[dict] = {"Guatemala": "country/GTM", "El Salvador": "country/SLV"}
    _OBS: ClassVar[dict] = {
        f"{_SV_A}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE}
        ],
        f"{_SV_A}|country/SLV": [
            {"earliestDate": "2021", "latestDate": "2021", "obsCount": 1, "provenanceId": _SOURCE}
        ],
        f"{_SV_B}|country/GTM": [
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1, "provenanceId": _SOURCE}
        ],
        f"{_SV_B}|country/SLV": [
            {"earliestDate": "2021", "latestDate": "2021", "obsCount": 1, "provenanceId": _SOURCE}
        ],
    }

    class _CandidatesBindLLM:
        async def generate_structured(self, *, prompt, system, schema):
            if schema is StatedWordsOutput:
                return NO_RATING
            assert schema.__name__ == "_UniversalBindOutput"
            return elected_reply(0, also_plausible=[1]), None

    def test_every_candidate_where_binding_carries_both_places(self):
        graph = FakeGraph(
            nodes=self._NODES,
            detect=self._DETECT,
            resolve=self._RESOLVE,
            obs=self._OBS,
        )
        result = asyncio.run(
            resolve_variable(
                self._DETECT_QUERY,
                identity_version="spec1",
                entities=["Guatemala", "El Salvador"],
                date_request=None,
                detect_query=self._DETECT_QUERY,
                role_query="population Guatemala El Salvador",
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=self._CandidatesBindLLM(),
                base_timing={},
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
            )
        )
        assert result.status == "candidates", f"expected candidates, got {result.status!r}"
        assert len(result.specs) == 2
        for spec in result.specs:
            _assert_where_is_full_place_set(spec)


def _assert_where_is_full_place_set(spec) -> None:
    where = next(s for s in spec.resolved.slots if s.key.axis == "where")
    assert isinstance(where.binding, BindingSet), (
        f"expected BindingSet for spec {spec.resolved.members[0].ref.ref!r}, "
        f"got {type(where.binding).__name__}"
    )
    assert {v.ref.ref for v in where.binding.values} == {"country/GTM", "country/SLV"}
