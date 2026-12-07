"""Pin a card's selection facts to the series it draws, built through the write path."""

from __future__ import annotations

import dataclasses
import datetime

import pytest

from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.mint.card_description import _lead_periods
from dfo_data_tools.assembler.mint.selection import selection_facts
from dfo_data_tools.assembler.pipeline.candidate import _build_candidate
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.assembler.testing.frames import (
    build_resolved_frame,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_resolved_frame,
)
from dfo_data_tools.description.records.facts import Coordinate, ReportedValue, SelectionFacts, Span
from dfo_data_tools.description.records.steps import ComposedUnit, SimpleUnit, VariableSide
from tests.data_tools.assembler._pipeline_support import (
    _multi_recipient_frame,
    _stored_resolved_frame,
)

_FRAME_REF = FrameRef(spec_id="spec_" + "c" * 32, content_version="cv_" + "d" * 32)


def _clock() -> datetime.datetime:
    return datetime.datetime(2026, 10, 11, tzinfo=datetime.UTC)


def _facts(*, release, frame, intent) -> SelectionFacts:
    """Builds the card as a create does, then computes its facts from what the candidate
    holds."""
    candidate = _build_candidate(
        patch={
            **intent,
            "frame_ref": {
                "spec_id": frame.frame_ref.spec_id,
                "content_version": frame.frame_ref.content_version,
            },
        },
        current=None,
        is_create=True,
        release=release,
        frame_store=FakeFrameStore(frames={frame.frame_ref: frame}),
        clock=_clock,
    )
    assert candidate.resolved_frame is not None
    return selection_facts(
        merged_intent=candidate.stored_intent,
        resolved_frame=candidate.resolved_frame,
        series=candidate.series,
        bound_series=candidate.bound_series,
        drawn_periods=candidate.minted.drawn_periods,
    )


def _row(*, stat_var, period, value=1.0, unit=None):
    return {
        "stat_var": stat_var,
        "recipient": "country/ETH",
        "time_period": period,
        "value": value,
        "unit": unit,
        "measurementMethod": None,
        "provenance": "src_oecd_crs",
    }


def _paired_frame(*, health, education):
    """Two variables over the same two sectors and two flow types, paired as named."""
    return _stored_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=[
            _row(stat_var=stat_var, period=period)
            for stat_var in (health, education)
            for period in ("2020", "2021")
        ],
    )


def test_same_dimension_totals_paired_apart_give_different_facts_for_a_health_card(release):
    health_grant = _paired_frame(health="dcid:Health_Grant", education="dcid:Education_Loan")
    health_loan = _paired_frame(health="dcid:Health_Loan", education="dcid:Education_Grant")

    facts = [
        _facts(
            release=release,
            frame=frame,
            intent={
                "type": "line_chart",
                "select": {"stat_var": health, "recipient": "country/ETH"},
            },
        )
        for frame, health in (
            (health_grant, "dcid:Health_Grant"),
            (health_loan, "dcid:Health_Loan"),
        )
    ]

    assert facts[0] != facts[1]
    assert [[c.value for c in one.series[0].coordinates] for one in facts] == [
        ["Health_Grant", "country/ETH", None],
        ["Health_Loan", "country/ETH", None],
    ]
    assert [c.column for c in facts[0].series[0].coordinates] == [
        "stat_var",
        "recipient",
        "measurementMethod",
    ]
    assert facts[0].series[0].source == "src_oecd_crs"
    assert facts[0].entity_columns == ["recipient"]


def _reported_frame(reporters: dict[str, str | None] | None, *, frame_ref: FrameRef = _FRAME_REF):
    """Health grants to Ethiopia and Kenya, each recipient's rows filed by the reporting
    organisation `reporters` names, or rows naming no reporter when it is `None`, in the frame
    `frame_ref` names."""
    rows = [
        {
            **_row(stat_var="dcid:Health_Grant", period=period),
            "recipient": recipient,
            **({} if reporters is None else {"reporting_organisation": reporters[recipient]}),
        }
        for recipient in ("country/ETH", "country/KEN")
        for period in ("2020", "2021")
    ]
    frame = _stored_resolved_frame(frame_ref=frame_ref, role_keys=("recipient",), rows=rows)
    return dataclasses.replace(frame, overlapping_reporters=_MEMBERS)


# The overlap policy's members; `provenance/Elsewhere` reports outside it.
_MEMBERS = frozenset({"provenance/North", "provenance/South"})


@pytest.mark.parametrize(
    ("reporters", "select", "counted"),
    [
        pytest.param(
            {"country/ETH": "provenance/North", "country/KEN": "provenance/South"},
            {"stat_var": "dcid:Health_Grant", "recipient": "country/ETH"},
            1,
            id="one-recipient-one-publisher",
        ),
        pytest.param(
            {"country/ETH": "provenance/North", "country/KEN": "provenance/South"},
            {"stat_var": "dcid:Health_Grant"},
            2,
            id="both-recipients-two-publishers",
        ),
        pytest.param(
            {"country/ETH": "provenance/North", "country/KEN": "provenance/North"},
            {"stat_var": "dcid:Health_Grant"},
            1,
            id="both-recipients-one-publisher",
        ),
        pytest.param(
            {"country/ETH": "provenance/North", "country/KEN": "provenance/Elsewhere"},
            {"stat_var": "dcid:Health_Grant"},
            1,
            id="a-reporter-outside-the-policy-is-not-counted",
        ),
        pytest.param(
            {
                "country/ETH": "provenance/North\x1eprovenance/South",
                "country/KEN": "provenance/North\x1eprovenance/South",
            },
            {"stat_var": "dcid:Health_Grant"},
            2,
            id="a-cell-reading-another-member-counts-it",
        ),
        pytest.param(None, {"stat_var": "dcid:Health_Grant"}, None, id="no-reporter-column"),
    ],
)
def test_a_card_counts_the_reporting_organisations_of_the_rows_it_draws(
    release, reporters, select, counted
):
    facts = _facts(
        release=release,
        frame=_reported_frame(reporters),
        intent={"type": "line_chart", "select": select},
    )

    assert facts.reporting_organisations == counted


# A computed frame: an Analysis output's pair.
_COMPUTED_REF = FrameRef(spec_id="ops_" + "e" * 32, content_version="ocv_" + "f" * 32)


@pytest.mark.parametrize(
    ("frame_ref", "rendering", "kept"),
    [
        pytest.param(_COMPUTED_REF, None, True, id="computed"),
        pytest.param(_FRAME_REF, {"groupby": {"by": ["stat_var"]}}, True, id="dataset-collapse"),
        pytest.param(_FRAME_REF, None, False, id="raw-dataset"),
    ],
)
@pytest.mark.parametrize("recipient", ["country/ETH", "country/KEN"])
def test_a_card_drawing_a_row_that_shows_no_reporter(
    release, frame_ref, rendering, kept, recipient
):
    """Ethiopia's rows show no reporter. On a computed frame such a row sets North's figures
    beside South's, as a compare's rows do, and on a dataset collapse it is a total whose rows
    differ in reporter (`dfo_data_tools.materialise.output.groupby_codes`), so a card drawing them keeps the
    version's count. On a raw dataset frame it is a row that reads no reporter, which counts
    0. Kenya's rows show North, read alone, on every frame."""
    frame = dataclasses.replace(
        _reported_frame(
            {"country/ETH": None, "country/KEN": "provenance/North"}, frame_ref=frame_ref
        ),
        rendering=rendering,
    )
    facts = _facts(
        release=release,
        frame=frame,
        intent={
            "type": "line_chart",
            "select": {"stat_var": "dcid:Health_Grant", "recipient": recipient},
        },
    )

    if recipient == "country/KEN":
        assert facts.reporting_organisations == 1
    else:
        assert facts.reporting_organisations == (None if kept else 0)


def test_a_stat_card_counts_the_reporters_of_its_headline_period_alone(release):
    """A stat card's headline 2021 comes from North. South files only 2020, a period the card
    binds but does not draw, so the card counts one reporter and states no caveat."""
    rows = [
        {**_row(stat_var="dcid:Health_Grant", period=period), "reporting_organisation": reporter}
        for period, reporter in (("2020", "provenance/South"), ("2021", "provenance/North"))
    ]
    frame = dataclasses.replace(
        _stored_resolved_frame(frame_ref=_FRAME_REF, role_keys=("recipient",), rows=rows),
        overlapping_reporters=_MEMBERS,
    )
    candidate = _build_candidate(
        patch={
            "type": "stat_card",
            "select": {"stat_var": "dcid:Health_Grant", "recipient": "country/ETH"},
            "frame_ref": {
                "spec_id": _FRAME_REF.spec_id,
                "content_version": _FRAME_REF.content_version,
            },
        },
        current=None,
        is_create=True,
        release=release,
        frame_store=FakeFrameStore(frames={frame.frame_ref: frame}),
        clock=_clock,
    )
    assert candidate.resolved_frame is not None
    drawn = _lead_periods(candidate.minted, member="stat_card")
    (bound,) = candidate.bound_series
    assert {point["period"] for point in bound.points if point.get("value") is not None} == {
        "2020",
        "2021",
    }

    facts = selection_facts(
        merged_intent=candidate.stored_intent,
        resolved_frame=candidate.resolved_frame,
        series=candidate.series,
        bound_series=candidate.bound_series,
        drawn_periods=drawn,
    )

    assert facts.reporting_organisations == 1


@pytest.mark.parametrize(
    ("window", "first", "last", "values", "missing"),
    [
        pytest.param({"start": "2015", "end": "2020"}, "2015", "2020", 5, 1, id="ends-before-2024"),
        pytest.param(
            {"start": "2016", "end": "2018"}, "2016", "2017", 2, 1, id="end-holds-no-value"
        ),
    ],
)
def test_periods_and_counts_stay_inside_the_card_window(
    release, window, first, last, values, missing
):
    # The malaria series runs 2015 to 2024 and holds no 2018 value.
    facts = _facts(
        release=release,
        frame=malaria_ethiopia_resolved_frame(),
        intent={
            "type": "table",
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            "window": window,
        },
    )

    assert facts.window == Span(**window)
    (drawn,) = facts.series
    assert (drawn.first_period, drawn.last_period, drawn.values, drawn.missing) == (
        first,
        last,
        values,
        missing,
    )


def test_status_counts_are_unknown_not_zero(release):
    facts = _facts(
        release=release,
        frame=malaria_ethiopia_resolved_frame(),
        intent={
            "type": "stat_card",
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
        },
    )

    (drawn,) = facts.series
    assert drawn.status.model_dump() == {"estimated": None, "provisional": None}
    # A stat card names no window, so its window is the frame's coverage.
    assert facts.window == Span(start="2015", end="2024")


_GDP = "dcid:Amount_EconomicActivity_GrossDomesticProduction_Nominal"


def _weo_rows(*, estimated_from: int) -> list[dict[str, object]]:
    return [
        _row(stat_var=_GDP, period=str(year), value=float(year))
        | {
            "measurementMethod": None if year < estimated_from else "Estimated",
            "provenance": "provenance/IMFWorldEconomicOutlook",
        }
        for year in range(2016, 2031)
    ]


def _weo_frame(*, estimated_from: int):
    """IMF WEO GDP for Ethiopia from 2016 to 2030: reported with no method before
    `estimated_from`, estimated from it on."""
    return _stored_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=_weo_rows(estimated_from=estimated_from),
    )


def _continued_weo_frame(*, estimated_from: int):
    """`_weo_frame`, its estimates continuing the reported series (`trace.continuations`), so
    one series holds both."""
    return build_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=_weo_rows(estimated_from=estimated_from),
        manifest={
            "schema_version": 1,
            "trace": {
                "continuations": [
                    {
                        "axis": "measurementMethod",
                        "method": "Estimated",
                        "periods": [str(year) for year in range(estimated_from, 2031)],
                    }
                ]
            },
        },
    )


@pytest.mark.parametrize(
    ("estimated_from", "latest"),
    [
        pytest.param(
            2025,
            ReportedValue(period="2024", value=2024.0, partial=False),
            id="projected-years-after-the-reported-ones-never-lead",
        ),
        pytest.param(
            2031,
            ReportedValue(period="2030", value=2030.0, partial=False),
            id="control-reported-to-the-end",
        ),
    ],
)
def test_a_series_ending_in_projected_years_reports_its_last_reported_one(
    release, estimated_from, latest
):
    facts = _facts(
        release=release,
        frame=_continued_weo_frame(estimated_from=estimated_from),
        intent={
            "type": "line_chart",
            "select": {"stat_var": _GDP, "recipient": "country/ETH"},
            "window": {"start": "2016", "end": "2030"},
        },
    )

    (drawn,) = facts.series
    assert (drawn.last_period, drawn.latest) == ("2030", latest)


@pytest.mark.parametrize(
    ("estimated_from", "method", "window", "estimated"),
    [
        pytest.param(2025, "Estimated", ("2016", "2030"), 6, id="estimates-over-the-span"),
        pytest.param(2025, "Estimated", ("2020", "2026"), 2, id="estimates-inside-the-window"),
        pytest.param(2031, None, ("2016", "2030"), 0, id="reported-under-weo"),
    ],
)
def test_status_counts_are_the_drawn_points_counts(
    release, estimated_from, method, window, estimated
):
    select = {"stat_var": _GDP, "recipient": "country/ETH"}
    facts = _facts(
        release=release,
        frame=_weo_frame(estimated_from=estimated_from),
        intent={
            "type": "line_chart",
            "select": select | ({"measurementMethod": method} if method else {}),
            "window": {"start": window[0], "end": window[1]},
        },
    )

    (drawn,) = facts.series
    assert drawn.status.model_dump() == {"estimated": estimated, "provisional": 0}


_WEO = "provenance/IMFWorldEconomicOutlook"


@pytest.mark.parametrize(
    ("estimated_from", "method", "partial_from", "latest"),
    [
        pytest.param(2016, "Estimated", None, None, id="a-projected-series-reports-nothing"),
        pytest.param(
            2031,
            None,
            None,
            ReportedValue(period="2030", value=2030.0, partial=False),
            id="control-reported-to-the-end",
        ),
        pytest.param(
            2031,
            None,
            "2030",
            ReportedValue(period="2030", value=2030.0, partial=True),
            id="a-partial-latest-year",
        ),
        pytest.param(
            2031,
            None,
            "2031",
            ReportedValue(period="2030", value=2030.0, partial=False),
            id="a-partial-mark-after-it",
        ),
    ],
)
def test_latest_reported_value_skips_projections_and_reads_partial_marks(
    release, estimated_from, method, partial_from, latest
):
    """WEO marks its projected years `Estimated`, so a series of them reports no value. A
    reported series' latest value is partial when a mark the version recorded for its row
    reaches it."""
    frame = _weo_frame(estimated_from=estimated_from)
    if partial_from is not None:
        frame = dataclasses.replace(
            frame,
            manifest={
                "schema_version": 1,
                "incomplete_after": [
                    {
                        "provenance": _WEO,
                        "stat_vars": [_GDP],
                        "source": _WEO,
                        "status": "partial",
                        "partial_period": partial_from,
                    }
                ],
            },
        )
    select = {"stat_var": _GDP, "recipient": "country/ETH"}

    facts = _facts(
        release=release,
        frame=frame,
        intent={
            "type": "line_chart",
            "select": select | ({"measurementMethod": method} if method else {}),
            "window": {"start": "2016", "end": "2030"},
        },
    )

    (drawn,) = facts.series
    assert drawn.latest == latest


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        pytest.param(
            {"currency": "USD", "prices": "constant", "base_year": 2023},
            SimpleUnit(currency="USD", prices="constant", base_year=2023),
            id="constant-prices-keep-base-year",
        ),
        pytest.param(
            {
                "currency": "NGN",
                "prices": "constant",
                "base_year": 2024,
                "deflation_basis": "donor",
            },
            SimpleUnit(currency="NGN", prices="constant", base_year=2024, deflation_basis="donor"),
            id="constant-prices-keep-deflation-basis",
        ),
        pytest.param(
            {"currency": "EUR", "prices": "current"},
            SimpleUnit(currency="EUR", prices="current"),
            id="current-prices",
        ),
        pytest.param(
            {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
            ComposedUnit(
                numerator=SimpleUnit(ref="USDollar", label="US dollars"),
                denominator=VariableSide(stat_var="Count_Person", label="Population"),
            ),
            id="composed-variable-side-by-bare-dcid",
        ),
        pytest.param(
            {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Household"}},
            ComposedUnit(
                numerator=SimpleUnit(ref="USDollar", label="US dollars"),
                denominator=VariableSide(stat_var="Count_Household"),
            ),
            id="composed-unlabelled-variable-side",
        ),
        pytest.param(
            {
                "numerator": {"currency": "USD", "prices": "constant", "base_year": 2020},
                "denominator": "Percent",
            },
            ComposedUnit(
                numerator=SimpleUnit(currency="USD", prices="constant", base_year=2020),
                denominator=SimpleUnit(ref="Percent"),
            ),
            id="composed-converted-side",
        ),
        pytest.param("USDollar", SimpleUnit(ref="USDollar", label="US dollars"), id="ref"),
        pytest.param(None, None, id="no-unit"),
    ],
)
def test_unit_maps_to_the_kit_shape(release, cell, expected):
    frame = _stored_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=[_row(stat_var="dcid:X", period="2020", unit=cell)],
        labels={"USDollar": "US dollars", "dcid:Count_Person": "Population"},
    )

    facts = _facts(
        release=release,
        frame=frame,
        intent={"type": "stat_card", "select": {"stat_var": "dcid:X", "recipient": "country/ETH"}},
    )

    assert facts.series[0].unit == expected


def test_series_follow_the_select_in_one_order_whatever_order_it_lists(release):
    def draw(recipients):
        return _facts(
            release=release,
            frame=_multi_recipient_frame(),
            intent={
                "type": "line_chart",
                "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": recipients},
                "window": {"start": "2020", "end": "2022"},
            },
        )

    forward = draw(["country/ETH", "country/GHA", "country/KEN"])
    backward = draw(["country/KEN", "country/GHA", "country/ETH"])

    assert forward == draw(["country/ETH", "country/GHA", "country/KEN"])
    assert [
        Coordinate(column="recipient", value=f"country/{iso}") in one.coordinates
        for one, iso in zip(forward.series, ("ETH", "GHA", "KEN"), strict=True)
    ] == [True, True, True]
    assert backward.series == forward.series


def test_a_source_card_draws_no_series_and_has_no_facts(release):
    frame = malaria_ethiopia_resolved_frame()
    candidate = _build_candidate(
        patch={
            "type": "source_card",
            "frame_ref": {
                "spec_id": frame.frame_ref.spec_id,
                "content_version": frame.frame_ref.content_version,
            },
        },
        current=None,
        is_create=True,
        release=release,
        frame_store=FakeFrameStore(frames={malaria_ethiopia_frame_ref(): frame}),
        clock=_clock,
    )
    assert candidate.resolved_frame is not None

    with pytest.raises(ValueError, match="draws no series"):
        selection_facts(
            merged_intent=candidate.stored_intent,
            resolved_frame=candidate.resolved_frame,
            series=candidate.series,
            bound_series=candidate.bound_series,
            drawn_periods=candidate.minted.drawn_periods,
        )
