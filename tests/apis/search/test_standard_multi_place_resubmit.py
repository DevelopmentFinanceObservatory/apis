"""A posted place set is kept and read at each posted dcid, and one over the place bound is refused
whole.
"""

from __future__ import annotations

import re

import pytest

from dfo_apis.search.models.spec.coverage import (
    CoverageExact,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingValue,
    Slot,
    SlotKey,
    SlotValue,
)
from dfo_apis.search.runtime.errors import EngineInputError
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from tests.apis.search.support._base_identity import (
    PERSON_COUNT_SHAPE,
    make_identity,
    subject_entity,
)
from tests.apis.search.support._builders import gref as _gref
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeGraph, fixture_provenance_names

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
    "request_log",
)

_SV = "Count_Person"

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
    "country/GTM": {"label": "Guatemala", "type": "Country"},
    "country/SLV": {"label": "El Salvador", "type": "Country"},
    "country/HND": {"label": "Honduras", "type": "Country"},
    "boreal": {"label": "Boreal", "type": "Continent"},
    "country/B1": {"label": "B1", "type": "Country"},
    "country/B2": {"label": "B2", "type": "Country"},
}
_CHILDREN: dict = {
    "boreal": {"Country": ["country/B1", "country/B2"]},
}


# `select_facet` refuses a facet with no provenance.
_OBS_PROVENANCE = "dc/base/WorldDevelopmentIndicators"


@pytest.fixture
def _listed_catalogue(bind_catalogue) -> None:
    bind_catalogue(listing(fixture_provenance_names()))


def _where_value_slot(dcid: str, label: str) -> Slot:
    return Slot(
        key=SlotKey(axis="where", property=None, label="place"),
        binding=BindingValue(value=SlotValue(ref=_gref(dcid, label), value_kind="entity")),
    )


def _where_set_slot(pairs: list[tuple[str, str]]) -> Slot:
    return Slot(
        key=SlotKey(axis="where", property=None, label="place"),
        binding=BindingSet(
            values=[SlotValue(ref=_gref(dcid, label), value_kind="entity") for dcid, label in pairs]
        ),
    )


def _graph(obs: dict) -> FakeGraph:
    return FakeGraph(nodes=_NODES, obs=obs, children=_CHILDREN)


def _where_slot(region):
    return next(s for s in region.specs[0].resolved.slots if s.key.axis == "where")


def _resubmit(where_slot: Slot, obs: dict):
    binding = where_slot.binding
    values = [binding.value] if isinstance(binding, BindingValue) else binding.values
    inp = DefinitionPayload(
        identity=make_identity(
            PERSON_COUNT_SHAPE,
            entities=[subject_entity(value.ref.ref, value.ref.label) for value in values],
        ),
    )
    return resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=_graph(obs),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph(obs)),
    )


def test_posted_two_place_set_survives_as_binding_set_with_both_roles():
    obs = {
        f"{_SV}|country/GTM": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
        f"{_SV}|country/SLV": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
    }
    where_slot = _where_set_slot([("country/GTM", "Guatemala"), ("country/SLV", "El Salvador")])
    region = _resubmit(where_slot, obs)
    assert region.status == "definite", f"expected definite, got {region.status!r}"
    spec = region.specs[0]
    where = _where_slot(region)
    assert isinstance(where.binding, BindingSet)
    assert [v.ref.ref for v in where.binding.values] == ["country/GTM", "country/SLV"]
    assert {e.ref for e in spec.resolved.entities} == {"country/GTM", "country/SLV"}


def test_posted_set_whose_data_sits_at_its_second_place_answers():
    """Guatemala has no data, so the probe must read both places."""
    obs = {
        f"{_SV}|country/SLV": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
    }
    where_slot = _where_set_slot([("country/GTM", "Guatemala"), ("country/SLV", "El Salvador")])
    region = _resubmit(where_slot, obs)
    assert region.status == "definite", f"expected definite, got {region.status!r}"
    coverage = region.specs[0].resolved.coverage
    assert isinstance(coverage, CoverageExact)
    assert coverage.has_data is True
    assert coverage.observation_count == 1


def _held_at(place: str) -> dict:
    return {
        f"{_SV}|{place}": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
    }


@pytest.mark.parametrize(
    "where_slot",
    [
        _where_value_slot("boreal", "Boreal"),
        _where_set_slot([("country/GTM", "Guatemala"), ("boreal", "Boreal")]),
    ],
    ids=["region-alone", "region-beside-a-country"],
)
def test_posted_region_whose_members_alone_hold_data_has_no_observations(where_slot):
    """The resubmit reads the posted dcids only, not Boreal's members."""
    region = _resubmit(where_slot, _held_at("country/B1"))

    assert (region.status, region.no_data_reason) == ("no_data", "no_observations")


@pytest.mark.parametrize(
    ("where_slot", "bound"),
    [
        (_where_value_slot("boreal", "Boreal"), ["boreal"]),
        (
            _where_set_slot([("country/GTM", "Guatemala"), ("boreal", "Boreal")]),
            # Canonical identity order puts boreal before `country/GTM`.
            ["boreal", "country/GTM"],
        ),
    ],
    ids=["region-alone", "region-beside-a-country"],
)
def test_posted_region_is_read_at_its_node(where_slot, bound):
    region = _resubmit(where_slot, _held_at("boreal"))

    assert region.status == "definite", f"expected definite, got {region.status!r}"
    spec = region.specs[0]
    binding = _where_slot(region).binding
    values = [binding.value] if isinstance(binding, BindingValue) else binding.values
    assert [value.ref.ref for value in values] == bound
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.observation_count == 1


def test_unresolvable_base_entity_alongside_valid_where_set_is_inert():
    obs = {
        f"{_SV}|country/GTM": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
        f"{_SV}|country/SLV": [
            {
                "earliestDate": "2021",
                "latestDate": "2021",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
    }
    where_slot = _where_set_slot([("country/GTM", "Guatemala"), ("country/SLV", "El Salvador")])
    inp = DefinitionPayload(
        identity=make_identity(
            PERSON_COUNT_SHAPE,
            entities=[
                subject_entity(value.ref.ref, value.ref.label)
                for value in where_slot.binding.values
            ],
        ),
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=_graph(obs),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph(obs)),
    )
    assert region.status == "definite"
    where = _where_slot(region)
    assert isinstance(where.binding, BindingSet)
    assert {v.ref.ref for v in where.binding.values} == {"country/GTM", "country/SLV"}


def _numbers_named(exc: EngineInputError) -> set[int]:
    return {int(number) for number in re.findall(r"\d+", str(exc))}


def test_posted_places_over_the_place_bound_refuse(search_settings):
    search_settings(max_child_places=2)
    obs = {
        f"{_SV}|country/GTM": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
    }
    where_slot = _where_set_slot(
        [
            ("country/GTM", "Guatemala"),
            ("country/SLV", "El Salvador"),
            ("country/HND", "Honduras"),
        ]
    )
    with pytest.raises(EngineInputError) as exc_info:
        _resubmit(where_slot, obs)
    assert exc_info.value.code == "request_invalid"
    assert exc_info.value.status == 400
    assert _numbers_named(exc_info.value) == {3, 2}
    assert exc_info.value.pointer == "/input/identity/entities/observationAbout"


def test_posted_region_counts_as_one_place_against_the_bound(search_settings):
    search_settings(max_child_places=1)

    region = _resubmit(_where_value_slot("boreal", "Boreal"), _held_at("boreal"))

    assert region.status == "definite"


def test_posted_single_value_where_unchanged():
    obs = {
        f"{_SV}|country/GTM": [
            {
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": _OBS_PROVENANCE,
            },
        ],
    }
    where_slot = _where_value_slot("country/GTM", "Guatemala")
    region = _resubmit(where_slot, obs)
    assert region.status == "definite"
    where = _where_slot(region)
    assert isinstance(where.binding, BindingValue)
    assert where.binding.value.ref.ref == "country/GTM"
