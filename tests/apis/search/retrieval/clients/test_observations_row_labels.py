"""Tests observation row labels, units and descending latest-value ordering across preview
paths."""

from __future__ import annotations

import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.terms.identity import IdentityBindingValue
from dfo_apis.search.resolve.grounding.resubmit_request import posted_facet_filter
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import ProvenanceRow, SourceRef
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import admit_facets
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.indexes.statvar_members import enumerate
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    HarnessScope,
    build_observations_planned,
    bulk_scope_series_planned,
    materialise_double_from_obs,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# Rows use member facts, rank by latest value, and keep points chronological.
# ---------------------------------------------------------------------------


def test_group_shaped_preview_labels_only_from_member_facts_never_enumerate_members(
    monkeypatch,
):
    """Group labels use `member_facts` without enumerating members.
    Uncovered labels fall back to the graph."""

    def _unreachable(*args: object, **kwargs: object) -> None:
        raise AssertionError("enumerate_members must not be called on the standard preview path")

    monkeypatch.setattr(enumerate, "enumerate_members", _unreachable)

    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Flow_Male|country/KEN": [
                {
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 60.0}],
                }
            ],
            "Flow_Female|country/KEN": [
                {
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 70.0}],
                }
            ],
        }
    )
    graph = FakeGraph(nodes={"gender-value/Male": {"label": "Male"}})

    observations, warn = build_observations_planned(
        ["Flow_Male", "Flow_Female"],
        {"observationAbout": ["country/KEN"]},
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        # member_facts covers ONLY Flow_Male -- Flow_Female sits outside it.
        member_facts={
            "Flow_Male": ArcsMemberFacts(
                arcs={
                    "constraintProperties": {"nodes": [{"dcid": "gender"}]},
                    "gender": {"nodes": [{"dcid": "gender-value/Male"}]},
                }
            )
        },
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    labels_by_sv = {s.stat_var.ref: s.stat_var.label for s in observations.series}
    assert labels_by_sv == {"Flow_Male": "Male", "Flow_Female": None}
    # Female's higher latest value ranks it first, independent of its label.
    assert [s.stat_var.ref for s in observations.series] == ["Flow_Female", "Flow_Male"]


def test_confirmed_non_group_shape_labels_every_row_from_member_facts():
    """A non-group (single confirmed StatVar) spec labels every row from
    `member_facts` directly."""
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Flow_Male|country/KEN": [
                {
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 60.0}],
                }
            ],
            "Flow_Female|country/KEN": [
                {
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 70.0}],
                }
            ],
        }
    )
    graph = FakeGraph(
        nodes={"gender-value/Male": {"label": "Male"}, "gender-value/Female": {"label": "Female"}}
    )

    def _facts(value_dcid: str) -> ArcsMemberFacts:
        return ArcsMemberFacts(
            arcs={
                "constraintProperties": {"nodes": [{"dcid": "gender"}]},
                "gender": {"nodes": [{"dcid": value_dcid}]},
            }
        )

    observations, warn = build_observations_planned(
        ["Flow_Male", "Flow_Female"],
        {"observationAbout": ["country/KEN"]},
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        member_facts={
            "Flow_Male": _facts("gender-value/Male"),
            "Flow_Female": _facts("gender-value/Female"),
        },
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    labels_by_sv = {s.stat_var.ref: s.stat_var.label for s in observations.series}
    assert labels_by_sv == {"Flow_Male": "Male", "Flow_Female": "Female"}


def test_per_pair_rows_order_by_latest_value_descending_no_data_pinned_last():
    """Rows rank by latest value, with no-data last and points chronological within each series."""
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            "Count_Person|country/AAA": [
                {
                    "obsCount": 2,
                    "provenanceId": "dc/base/Src",
                    "observations": [
                        {"date": "2020", "value": 5.0},
                        {"date": "2015", "value": 1.0},
                    ],
                }
            ],
            # The facet's metadata counts a point the read returns no row for.
            "Count_Person|country/BBB": [{"obsCount": 1, "provenanceId": "dc/base/Src"}],
            "Count_Person|country/CCC": [
                {
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 10.0}],
                }
            ],
        }
    )
    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/AAA", "country/BBB", "country/CCC"]},
        graph=FakeGraph(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        coverage=empty_coverage_snapshot(),
    )
    assert warn is None
    assert observations is not None
    ordered_entities = [s.entities[0].ref for s in observations.series]
    # CCC (10.0) > AAA (latest point 2020 -> 5.0) > BBB (no data, pinned last).
    assert ordered_entities == ["country/CCC", "country/AAA", "country/BBB"]
    aaa_series = next(s for s in observations.series if s.entities[0].ref == "country/AAA")
    assert [p.date for p in aaa_series.points] == ["2015", "2020"]


# ---------------------------------------------------------------------------
# _bulk_scope_series: the same label composition and rank key, direct.
# ---------------------------------------------------------------------------

_SCOPE_SV = "Count_Person"
_SCOPE_GRAPH = FakeGraph(
    nodes={
        "gender-value/Male": {"label": "Male"},
        "gender-value/Female": {"label": "Female"},
        "country/AAA": {"label": "Country AAA"},
        "country/BBB": {"label": "Country BBB"},
    }
)


def test_bulk_scope_rows_order_by_latest_value_descending_and_labels_from_constraints():
    def _obs(entity: str, value: str) -> SdmxObservation:
        return SdmxObservation(
            variable=_SCOPE_SV,
            role_values={"observationAbout": entity},
            unit=None,
            measurement_method=None,
            observation_period=None,
            provenance=None,
            time_period="2020",
            value=value,
            scaling_factor=None,
            facet_id="F1",
        )

    facets_by_entity = {
        e: [Facet(earliest_date="2020", latest_date="2020", obs_count=1, facet_id="F1")]
        for e in ("country/AAA", "country/BBB")
    }
    rows = {
        _SCOPE_SV: {
            "country/AAA": [_obs("country/AAA", "3.0")],
            "country/BBB": [_obs("country/BBB", "9.0")],
        }
    }
    sdmx = FakeSdmxClient(subject_observations=rows)
    scope = HarnessScope(
        places=("country/AAA", "country/BBB"),
        sdmx=sdmx,
        facets_by_sv_entity={_SCOPE_SV: facets_by_entity},
    )

    observations, warn = bulk_scope_series_planned(
        [_SCOPE_SV],
        ["country/AAA", "country/BBB"],  # Enumeration order differs from value order.
        scope=scope,
        graph=_SCOPE_GRAPH,
        facet_filter=None,
        member_constraints={_SCOPE_SV: {"gender": "gender-value/Male"}},
    )
    assert warn is None
    assert observations is not None
    # BBB (9.0) outranks AAA (3.0), even though AAA was enumerated first.
    assert [s.entities[0].ref for s in observations.series] == ["country/BBB", "country/AAA"]
    assert observations.series[0].stat_var.label == "Male"


# ---------------------------------------------------------------------------
# A member whose `statType` fixes a unit shows it where its source states none.
# ---------------------------------------------------------------------------

_GROWTH_SV = "TEST/GrowthRate_Output"
_GROWTH_SOURCE = "dc/base/Src"
_GROWTH_FACTS = {
    _GROWTH_SV: ArcsMemberFacts(arcs={"statType": {"nodes": [{"dcid": "growthRate"}]}})
}


def test_a_pair_preview_of_a_growth_rate_shows_per_cent():
    """A pair read of a `growthRate` member whose source states no unit shows `Percent`,
    the unit a mint of it writes, resolved from the member's facts."""
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            f"{_GROWTH_SV}|country/KEN": [
                {
                    "obsCount": 1,
                    "provenanceId": "dc/base/Src",
                    "observations": [{"date": "2020", "value": 5.6}],
                }
            ]
        }
    )

    observations, warn = build_observations_planned(
        [_GROWTH_SV],
        {"observationAbout": ["country/KEN"]},
        graph=FakeGraph(nodes={}),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        member_facts=_GROWTH_FACTS,
        coverage=empty_coverage_snapshot(),
    )

    assert warn is None
    (series,) = observations.series
    assert series.facet["unit"].ref == "Percent"


def test_a_scope_preview_of_a_growth_rate_shows_per_cent():
    """A defaulted-scope bulk read of a `growthRate` member whose rows state no unit shows
    `Percent` on every place."""
    places = ("country/AAA", "country/BBB")
    facet = Facet(earliest_date="2020", latest_date="2020", obs_count=1, facet_id="F1")
    sdmx = FakeSdmxClient(
        subject_observations={
            _GROWTH_SV: {
                place: [
                    SdmxObservation(
                        variable=_GROWTH_SV,
                        role_values={"observationAbout": place},
                        unit=None,
                        measurement_method=None,
                        observation_period=None,
                        provenance=None,
                        time_period="2020",
                        value=value,
                        scaling_factor=None,
                        facet_id="F1",
                    )
                ]
                for place, value in zip(places, ("3.0", "9.0"), strict=True)
            }
        }
    )
    scope = HarnessScope(
        places=places,
        sdmx=sdmx,
        facets_by_sv_entity={_GROWTH_SV: {place: [facet] for place in places}},
    )

    observations, warn = build_observations_planned(
        [_GROWTH_SV],
        {"observationAbout": list(places)},
        graph=_SCOPE_GRAPH,
        materialise_graph=None,
        materialise_sdmx=None,
        scope=scope,
        member_facts=_GROWTH_FACTS,
        coverage=empty_coverage_snapshot(),
    )

    assert warn is None
    assert [s.facet["unit"].ref for s in observations.series] == ["Percent", "Percent"]


def test_a_growth_rate_preview_filtered_by_the_unit_it_shows_serves_the_same_series():
    """A pair preview of a growth rate whose source states no unit shows `Percent`. Replayed
    with a filter on that unit ref, it serves the same series: the origin client admits the
    member's facet in the unit its `statType` fixes (`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.admit_facets`),
    so the filter, the plan and the read all see `Percent`."""
    catalogue = restrictive_catalogue(
        provenances=[
            ProvenanceRow(
                id=_GROWTH_SOURCE,
                data_commons=BASE,
                source=SourceRef(ref=_GROWTH_SOURCE, label=_GROWTH_SOURCE),
                name=_GROWTH_SOURCE,
                url="https://example.org/growth",
            )
        ],
        base_variables={_GROWTH_SV: ([_GROWTH_SOURCE], ["country/KEN"])},
        scan_places=["country/KEN"],
        arcs=build_arc_tables(
            dfo={},
            base={_GROWTH_SV: {"statType": {"nodes": [{"dcid": "growthRate"}]}}},
            schema={},
        ),
    )

    def preview(**kwargs):
        materialise_graph, materialise_sdmx = materialise_double_from_obs(
            {
                f"{_GROWTH_SV}|country/KEN": [
                    {
                        "obsCount": 1,
                        "provenanceId": _GROWTH_SOURCE,
                        "observations": [{"date": "2020", "value": 5.6}],
                    }
                ]
            }
        )
        materialise_graph._facets = {
            (sv, entity): admit_facets(catalogue, facets, stat_var=sv, entity=entity)
            for (sv, entity), facets in materialise_graph._facets.items()
        }
        return build_observations_planned(
            [_GROWTH_SV],
            {"observationAbout": ["country/KEN"]},
            graph=FakeGraph(nodes={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            member_facts=_GROWTH_FACTS,
            coverage=empty_coverage_snapshot(),
            **kwargs,
        )

    shown, _ = preview()
    (series,) = shown.series
    ref = series.facet["unit"].ref
    filtered, warn = preview(
        facet_filter=posted_facet_filter({"unit": IdentityBindingValue(ref=ref)})
    )

    assert ref == "Percent"
    assert warn is None
    assert [(s.facet["unit"].ref, s.points) for s in filtered.series] == [
        ("Percent", series.points)
    ]
