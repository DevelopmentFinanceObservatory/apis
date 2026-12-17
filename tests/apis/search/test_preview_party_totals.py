"""A preview whose definition leaves party totals out shows only cells a built version of the
definition keeps (`search.engine.region.observations.party_totals`): the cut runs on the groups
the read reads, before the bulk read ranks or samples them, and its counts describe what the
cut keeps."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.party_totals import cut_party_totals
from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_SERIES_TRUNCATED
from dfo_apis.search.render.observations import SeriesRead
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from search.engine import response_cache_keys
from search.engine.region.observations import party_totals
from search.engine.region.observations.bulk_role_series import (
    _assemble_role_bulk_series,
    _RoleBulkFetchPlan,
)
from search.engine.region.observations.party_totals import (
    LeftOutTotals,
    TotalsCut,
    leaves_party_totals_out,
    leaving_party_totals_out,
    without_party_totals,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures("_label_reads_inline")

_DAC2A = "provenance/OECDDAC2A"
_DAC_TOTAL = "DACTotal"
_G7 = "G7Countries"
_FRANCE = "country/FRA"
_KENYA = "country/KEN"
_GHANA = "country/GHA"
_SV = "dcid:ODA"
_PARTIES = {
    party.dcid: party
    for party in (
        PartyRow(dcid=_DAC_TOTAL, kind="total", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_G7, kind="total", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_FRANCE, kind="party", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_KENYA, kind="party", published=((_DAC2A, "destination"),)),
        PartyRow(dcid=_GHANA, kind="party", published=((_DAC2A, "destination"),)),
    )
}
_FACETS = {"provenance": _DAC2A, "unit": "USDollar", "measurementMethod": "OECD_Disbursement"}
# Aid to Kenya with the provider open, as a `party_totals: left_out` definition reads it.
_OPEN_PROVIDER = LeftOutTotals.of_identity({"entities": {"destination": [_KENYA]}})


@pytest.fixture(autouse=True)
def _parties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(party_totals, "get_index", lambda: SimpleNamespace(parties=_PARTIES))


def _pair(provider: str, recipient: str = _KENYA) -> tuple[str, tuple[tuple[str, str], ...]]:
    return _SV, (("provider", provider), ("recipient", recipient))


def _points(value: float) -> list[tuple[str, float | None]]:
    return [("2021", value - 1), ("2022", value)]


def _fetch_plan(pairs: list, *, order: str) -> _RoleBulkFetchPlan:
    return _RoleBulkFetchPlan(
        to_fetch=pairs,
        facet_svs=[_SV],
        entities_for_series={"recipient": [_KENYA]},
        total_population=len(pairs),
        population_n_obs=2 * len(pairs),
        preview_n_obs=2 * len(pairs),
        order=order,
    )


def _bulk(pair_points: dict, *, order: str, whole: bool, left_out=_OPEN_PROVIDER):
    return _assemble_role_bulk_series(
        dict.fromkeys(pair_points, _FACETS),
        _fetch_plan(list(pair_points), order=order),
        pair_points,
        member_constraints={},
        stated_units={},
        graph=FakeGraph(),
        left_out=left_out,
        whole=whole,
    )


def _providers(observations) -> list[str]:
    return [
        next(e.ref for e in series.entities if e.role == "origin") for series in observations.series
    ]


def _built_cells(pair_points: dict) -> set[tuple[str, str]]:
    """The (provider, period) cells a build of the same rows keeps
    (`build.leave_party_totals_out`, which reads `cut_party_totals`)."""
    rows = [
        {
            "stat_var": sv,
            **dict(role_tuple),
            "time_period": date,
            "value": value,
            **_FACETS,
        }
        for (sv, role_tuple), points in pair_points.items()
        for date, value in points
    ]
    frame = Frame.build(role_keys=("provider", "recipient"), rows=rows)

    def chunks():
        return iter((frame,))

    cut = cut_party_totals(chunks, roles=("provider",), parties=_PARTIES)
    at = {name: frame.columns.index(name) for name in ("provider", "time_period")}
    return {
        (row[at["provider"]], row[at["time_period"]])
        for chunk in cut.chunks(chunks)()
        for row in chunk.rows
    }


def test_a_ranked_preview_shows_the_member_a_build_keeps_where_the_total_ranks_first(
    search_settings,
):
    """The ranked bulk read shows its largest group, the DAC total, when it can show one.
    The build of the same rows keeps France alone, so the preview cuts before it ranks: it
    shows France, and counts one group of one, so no truncation is reported."""
    search_settings(role_bulk_series_max=1)
    pair_points = {_pair(_DAC_TOTAL): _points(100.0), _pair(_FRANCE): _points(7.0)}

    uncut, uncut_warning = _bulk(pair_points, order="ranked", whole=True, left_out=None)
    assert _providers(uncut) == [_DAC_TOTAL]
    assert uncut_warning is not None and uncut_warning.code == OBSERVATIONS_SERIES_TRUNCATED

    observations, warning = _bulk(pair_points, order="ranked", whole=True)

    assert _providers(observations) == [_FRANCE]
    assert {(_FRANCE, p.date) for p in observations.series[0].points} <= _built_cells(pair_points)
    assert warning is None
    assert (observations.total_obs, observations.order) == (2, None)


def test_a_sampled_preview_drops_a_total_its_sample_cannot_decide(search_settings):
    """A `fixed` read holds the DAC total alone, which a whole-frame cut would keep as the only
    party of its group; the build reads France beside it and cuts it, so the sample drops every
    declared total."""
    search_settings(role_bulk_series_max=20)
    observations, _warning = _bulk({_pair(_DAC_TOTAL): _points(100.0)}, order="fixed", whole=False)
    assert observations.series == []


def test_a_whole_read_keeps_the_totals_of_a_group_with_no_member():
    """The G7's flows to Kenya beside Ghana's member: Kenya's group has only totals, which a
    build keeps, so the whole-frame cut keeps them too."""
    reads = {
        _pair(_G7): SeriesRead(points=_points(50.0), total_rows=2, facets=_FACETS),
        _pair(_FRANCE, _GHANA): SeriesRead(points=_points(5.0), total_rows=2, facets=_FACETS),
    }
    cut = TotalsCut(roles=("provider",), parties=_PARTIES)
    assert without_party_totals(reads, cut, whole=True) == reads
    assert list(without_party_totals(reads, cut, whole=False)) == [_pair(_FRANCE, _GHANA)]


def test_a_bound_provider_keeps_its_total():
    bound = LeftOutTotals.of_identity({"entities": {"destination": [_KENYA], "origin": [_G7]}})
    assert bound.cut([_pair(_G7)[1]]) is None
    assert _OPEN_PROVIDER.cut([_pair(_G7)[1]]) == TotalsCut(roles=("provider",), parties=_PARTIES)


def test_a_cut_group_counts_only_the_rows_it_keeps():
    reads = {
        _pair(_DAC_TOTAL): SeriesRead(points=_points(100.0), total_rows=2, facets=_FACETS),
        _pair(_FRANCE): SeriesRead(points=[("2022", 7.0)], total_rows=2, facets=_FACETS),
    }
    cut = TotalsCut(roles=("provider",), parties=_PARTIES)
    assert without_party_totals(reads, cut, whole=False) == {_pair(_FRANCE): reads[_pair(_FRANCE)]}


def test_route_4_fresh_answers_key_apart_from_version_1_answers():
    """A route 4 run previews without totals (`leaving_party_totals_out`), so its cached
    answers and part-memo entries never serve a version 1 request, whose keys are unchanged."""

    def scope() -> dict:
        return response_cache_keys.scope_document(
            schema_version=1,
            options=None,
            max_candidates=5,
            seam_default=False,
            qualifier_coverage="log",
            stated_word_bar=0.5,
            build_commit="c",
            binder="b",
            model="m",
            engine_model="e",
            move_decision_model="d",
            seed=None,
            today="2026-12-16",
            graph_generation="g",
            coverage_stamp="s",
            conversion_catalogue=None,
            origin_catalogue="o",
            un_system_enabled=False,
            definition_rows=False,
            party_totals_left_out=leaves_party_totals_out(),
        )

    v1 = scope()
    assert "party_totals_left_out" not in v1
    with leaving_party_totals_out():
        v2 = scope()
    assert v2 == {**v1, "party_totals_left_out": True}
    assert not leaves_party_totals_out()
