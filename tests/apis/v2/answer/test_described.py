"""The described part of a definition that leaves party totals out previews only the cells a
built version of it holds (`described.series_without_party_totals`)."""

from __future__ import annotations

from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.party_totals import cut_party_totals, open_party_roles
from dfo_apis.search.models.doors.response import DefinitePart, Resolution
from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    SeriesEntityRef,
    SeriesFacetRef,
    SeriesStatVarRef,
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import ResolvedSpec, Spec
from dfo_apis.stores.specs.definition_plan import DefinitionPlan
from dfo_apis.v2.answer.described import (
    series_without_party_totals,
    without_party_totals_preview,
)
from dfo_apis.v2.answer.projection import _preview
from dfo_data_tools.indexes.code_index.model.types import PartyRow

_DAC2A = "provenance/OECDDAC2A"
_DAC_TOTAL = "DACTotal"
_FRANCE = "country/FRA"
_KENYA = "country/KEN"
_SV = "dcid:ODA"
_PARTIES = {
    party.dcid: party
    for party in (
        PartyRow(dcid=_DAC_TOTAL, kind="total", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_FRANCE, kind="party", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_KENYA, kind="party", published=((_DAC2A, "destination"),)),
    )
}
# Aid to Kenya with the provider open, as a `party_totals: left_out` definition's query reads it.
_QUERY = {"entities": {"destination": [_KENYA]}, "open_roles": ["origin"]}


def _series(provider: str, value: float, *, unit: str = "USDollar") -> ObservationSeries:
    return ObservationSeries(
        stat_var=SeriesStatVarRef(ref=_SV),
        entities=[
            SeriesEntityRef(role="origin", ref=provider),
            SeriesEntityRef(role="destination", ref=_KENYA),
        ],
        points=[
            ObservationPoint(date="2021", value=value - 1),
            ObservationPoint(date="2022", value=value),
        ],
        total_obs=2,
        facet={
            "provenance": SeriesFacetRef(ref=_DAC2A),
            "unit": SeriesFacetRef(ref=unit),
            "measurementMethod": SeriesFacetRef(ref="OECD_Disbursement"),
        },
    )


def _scalar(series: list[ObservationSeries]) -> float | None:
    preview = _preview({"observations": {"series": [s.model_dump(mode="json") for s in series]}})
    return None if preview is None else preview["value"]


def _built_cells() -> set[tuple[str, str, float]]:
    """The (provider, period, value) cells a build of the same rows keeps
    (`build.leave_party_totals_out`, which reads `cut_party_totals`)."""
    rows = [
        {
            "stat_var": _SV,
            "origin": provider,
            "destination": _KENYA,
            "time_period": period,
            "value": value,
            "provenance": _DAC2A,
            "unit": "USDollar",
            "measurementMethod": "OECD_Disbursement",
        }
        for provider, value in ((_DAC_TOTAL, 100.0), (_FRANCE, 7.0))
        for period, value in (("2021", value - 1), ("2022", value))
    ]
    frame = Frame.build(role_keys=("destination", "origin"), rows=rows)
    cut = cut_party_totals(
        lambda: iter((frame,)),
        roles=open_party_roles(_QUERY, ("destination", "origin")),
        parties=_PARTIES,
    )
    at = {name: frame.columns.index(name) for name in ("origin", "time_period", "value")}
    return {
        (row[at["origin"]], row[at["time_period"]], row[at["value"]])
        for chunk in cut.chunks(lambda: iter((frame,)))()
        for row in chunk.rows
    }


def test_a_left_out_preview_scalar_is_a_cell_of_the_built_version():
    series = [_series(_DAC_TOTAL, 100.0), _series(_FRANCE, 7.0)]
    # Uncut, the preview reads the DAC total, which the built version leaves out.
    assert _scalar(series) == 100.0

    kept = series_without_party_totals(series, query=_QUERY, parties=_PARTIES)

    assert [s.entities[0].ref for s in kept] == [_FRANCE]
    assert (_FRANCE, "2022", _scalar(kept)) in _built_cells()
    assert not any(cell[0] == _DAC_TOTAL for cell in _built_cells())


def test_a_bound_provider_keeps_its_total():
    series = [_series(_DAC_TOTAL, 100.0)]
    bound = {"entities": {"destination": [_KENYA], "origin": [_DAC_TOTAL]}}
    assert series_without_party_totals(series, query=bound, parties=_PARTIES) == series


def test_a_total_in_another_unit_than_every_member_is_its_own_observation_group():
    """The cut keys cells on unit as a build's frame does, so a total no member shares a
    unit with is a totals-only group, which keeps its totals."""
    series = [_series(_DAC_TOTAL, 100.0, unit="EUR"), _series(_FRANCE, 7.0)]
    assert series_without_party_totals(series, query=_QUERY, parties=_PARTIES) == series


def _resolution(series: list[ObservationSeries]) -> Resolution:
    observations = SpecObservations.model_construct(
        series=series, total_obs=4, truncated=False, omitted=None
    )
    resolved = ResolvedSpec.model_construct(observations=observations)
    part = DefinitePart.model_construct(
        spec=Spec.model_construct(spec_id="spec_x", resolved=resolved)
    )
    return Resolution.model_construct(parts=[part])


def _left_out() -> DefinitionPlan:
    return DefinitionPlan(
        query=_QUERY, family=None, composite_datasets=frozenset(), party_totals_left_out=True
    )


def test_a_preview_that_cannot_be_cut_shows_no_scalar_and_no_total(caplog):
    # Two series of one observation group: the points do not form a frame.
    series = [_series(_DAC_TOTAL, 100.0), _series(_DAC_TOTAL, 100.0)]
    with caplog.at_level("WARNING"):
        (part,) = without_party_totals_preview(
            _resolution(series), _left_out(), parties=_PARTIES
        ).parts
    observations = part.spec.resolved.observations
    assert observations is None
    assert _preview({"observations": observations}) is None
    assert "spec_x" in caplog.text


def test_a_left_out_preview_is_cut_in_the_described_part():
    series = [_series(_DAC_TOTAL, 100.0), _series(_FRANCE, 7.0)]
    (part,) = without_party_totals_preview(_resolution(series), _left_out(), parties=_PARTIES).parts
    assert _scalar(part.spec.resolved.observations.series) == 7.0
