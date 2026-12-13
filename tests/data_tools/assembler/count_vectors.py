"""The chart count vectors: small frames and chart requests, each with the counts and the
verdict dfo-apis' own write gives it.

A client that counts a chart's series, periods and table rows before writing it holds its
count to dfo-apis' with `tests/fixtures/chart_count_vectors.json`. `build_vectors` runs each
request through `write_component`, the code a create runs, and records the series
`resolve_selectors` resolves, the periods `candidate.window_periods` spans and a table's
rows beside the refusal or acceptance the write returns. A change to a resolve rule changes
the vectors, and `test_the_chart_count_vectors_are_current` fails until the file is
regenerated with `just count-vectors`
(`python -m tests.data_tools.assembler.count_vectors`, with `DFO_SPEC_KIT_DIR` set)."""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from dfo_apis.presentation.doors.components import classify_components_exception
from dfo_data_tools.assembler.catalogue import CatalogueRelease, load_release
from dfo_data_tools.assembler.catalogue.limits import Limit, chart_limits
from dfo_data_tools.assembler.core.errors import AssemblerRefusal
from dfo_data_tools.assembler.core.frame_view import compute_structural_view, series_keys
from dfo_data_tools.assembler.core.ports import FrameRef, ResolvedFrame
from dfo_data_tools.assembler.core.select import normalize_select
from dfo_data_tools.assembler.intents.resolve import resolve_selectors
from dfo_data_tools.assembler.intents.rolling import RollingPeriodInvalid, resolve_rolling
from dfo_data_tools.assembler.mint.builders import complete_window
from dfo_data_tools.assembler.pipeline.candidate import table_rows, window_periods
from dfo_data_tools.assembler.pipeline.describe_frame import get_frame_view
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from dfo_data_tools.assembler.testing.frames import build_resolved_frame, with_null_cells
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continuation_leads,
)
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from tests.data_tools.assembler._catalogue import resolved_catalogue_dir
from tests.data_tools.assembler._pipeline_support import computed_record

VECTORS_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "chart_count_vectors.json"
REGENERATE_COMMAND = "just count-vectors"

FORMAT_VERSION = 2
_FIELDS = {
    "format_version": "the version of this file's layout",
    "limits": "each chart limit's name and cap under the release the vectors were built on",
    "frames": "the frames the requests run over, each named by `name`",
    "frames[].role_keys": "the frame's role columns, the entity columns of its series",
    "frames[].columns": (
        "the frame's columns in order; `status` is a column of every frame and `unit`, "
        "`measurementMethod` and `provenance` are cells of every row, null where a row states "
        "none"
    ),
    "frames[].rows": "the frame's rows in column order; a null cell is null; a `unit` cell is null, a unit ref "
    "string or a converted unit object {currency, prices, base_year?, deflation_basis?}",
    "frames[].anchor": (
        "the rolling anchor a derived frame's recipe records as {period, rule}, or null; a "
        "relative period counts from `anchor.period` when it is set"
    ),
    "frames[].continuations": (
        "the series the frame's estimates continue, each as {axis, method, continues, "
        "provenance}: rows whose `axis` column (`measurementMethod`) holds `method`, from "
        "`provenance` (any when null), continue the series held under `continues`; empty when "
        "nothing continues"
    ),
    "frames[].continuation_leads": (
        "per row, the index of the row whose series it continues, or null; present when "
        "`continuations` is not empty"
    ),
    "frames[].view": "the structural view the frames door serves for the frame, whole",
    "requests": "the chart requests, each over one frame",
    "requests[].case": "a name for what the request exercises",
    "requests[].frame": "the `name` of the frame the request runs over",
    "requests[].type": "the chart type: line_chart, bar_chart or table",
    "requests[].select": "the select a client sends",
    "requests[].window": (
        "the window a client sends, null for none; a relative bound is an object"
    ),
    "requests[].resolved_window": (
        "for a relative window, the absolute window `resolve_rolling` resolves it to on the "
        "frame; null for any other window, or when the relative window refuses"
    ),
    "requests[].series": (
        "the series the select resolves, the count the series limits judge: every series the "
        "select names, whatever the window holds, counted without a series limit. A relative "
        "window counts them as `resolve_rolling` does, before the window applies, over the "
        "select without the values the frame holds no row for. A series the window leaves "
        "without a row, or `resolve_rolling` leaves out at its anchor, still counts. Null "
        "when the select refuses"
    ),
    "requests[].series_in_window": (
        "the series `resolve_selectors` returns once the window (`resolved_window` for a "
        "relative one) is checked; null where that check or the select refuses"
    ),
    "requests[].periods": (
        "the periods the window (`resolved_window` for a relative one) spans at the frame's "
        "grain, the frame's coverage when the window is null; null when they cannot be counted"
    ),
    "requests[].rows": (
        "a table's rows as `candidate.table_rows` counts them over `series_in_window` and "
        "`periods`: the series times the periods, or on a frame whose view states "
        "`selects_per_period` the points the selection kept; null for another type, or when "
        "`series_in_window` or `periods` is null"
    ),
    "requests[].outcome": (
        "{accepted: true}, or the refusal the write returned: {accepted: false, error, "
        "reason, limit, cap, pointer, detail}. `error` is the wire code; `reason` the "
        "subcode of a relative or inverted window refusal, else null; `limit` the limit name "
        "of a `resource_exhausted` refusal and `cap` its cap, else null. The number a limit "
        "refusal counted is `series` for the two series limits, `periods` for "
        "MAX_POINTS_PER_SERIES and `rows` for MAX_TABLE_ROWS. `detail` is prose for a reader "
        "and carries nothing a client should parse"
    ),
}


@dataclass(frozen=True)
class _Frame:
    name: str
    resolved: ResolvedFrame
    role_keys: tuple[str, ...]


@dataclass
class _Cases:
    frames: list[_Frame] = field(default_factory=list)
    requests: list[dict[str, object]] = field(default_factory=list)

    def frame(
        self,
        name: str,
        *,
        role_keys: Sequence[str] = ("recipient",),
        rows: Sequence[Mapping[str, object]],
        manifest: Mapping[str, object] | None = None,
        null_cells: Sequence[tuple[str, str]] = (),
        unit_cells: Mapping[str, Mapping[str, object]] | None = None,
        top_one_per_period: bool = False,
    ) -> str:
        """Adds a frame named `name`, its `null_cells` each a (column, placeholder) pair
        whose cells are set to null (`with_null_cells`). Each `unit_cells` key is a unit ref
        the rows state, replaced in the frame by the converted unit JSON it maps to
        (`_with_unit_cells`), as a stored frame carries it. With `top_one_per_period` the frame
        is a computed one whose record ranks the top entity of each period, so it keeps a
        selection in each period."""
        index = len(self.frames) + 1
        prefix = ("ops", "ocv") if top_one_per_period else ("spec", "cv")
        frame_ref = FrameRef(
            spec_id=f"{prefix[0]}_{index:032x}", content_version=f"{prefix[1]}_{index:032x}"
        )
        resolved = build_resolved_frame(
            frame_ref=frame_ref, role_keys=role_keys, rows=rows, manifest=manifest
        )
        if top_one_per_period:
            resolved = dataclasses.replace(
                resolved,
                description_record=computed_record(
                    frame_ref=frame_ref,
                    steps=[
                        {
                            "id": "s2",
                            "op": "rank",
                            "input": "s1",
                            "params": {"limit": 1, "order": "descending", "per_period": True},
                        }
                    ],
                ),
            )
        for column, placeholder in null_cells:
            resolved = with_null_cells(resolved, column=column, value=placeholder)
        if unit_cells:
            resolved = _with_unit_cells(resolved, unit_cells=unit_cells)
        self.frames.append(_Frame(name=name, resolved=resolved, role_keys=tuple(role_keys)))
        return name

    def ask(
        self,
        case: str,
        frame: str,
        chart: str,
        select: Mapping[str, object],
        window: Mapping[str, object] | None = None,
    ) -> None:
        self.requests.append(
            {"case": case, "frame": frame, "type": chart, "select": select, "window": window}
        )


def _with_unit_cells(
    resolved: ResolvedFrame, *, unit_cells: Mapping[str, Mapping[str, object]]
) -> ResolvedFrame:
    """`resolved` with each `unit` cell holding a key of `unit_cells` replaced by the unit
    JSON it maps to, its structural view computed again. `Frame.build` stores a converted
    unit as an object with no order, where a stored frame carries its JSON."""
    frame = resolved.frame
    index = list(cast("Sequence[str]", frame["columns"])).index("unit")
    rows = [
        [
            dict(unit_cells[cell]) if position == index and cell in unit_cells else cell
            for position, cell in enumerate(row)
        ]
        for row in cast("Sequence[Sequence[object]]", frame["rows"])
    ]
    doc = {**frame, "rows": rows}
    return dataclasses.replace(
        resolved,
        frame=doc,
        structural_view=compute_structural_view(frame=doc, continuation=resolved.continuation),
    )


def _row(
    *,
    recipient: str = "country/ETH",
    period: str,
    method: str | None = None,
    provenance: str = "src_a",
    **extra: object,
) -> dict[str, object]:
    return {
        "stat_var": "dcid:X",
        "recipient": recipient,
        "time_period": period,
        "value": 1.0,
        "unit": None,
        "measurementMethod": method,
        "provenance": provenance,
        **extra,
    }


def _recipients(count: int, periods: Sequence[str]) -> list[dict[str, object]]:
    return [
        _row(recipient=f"country/C{index:02d}", period=period)
        for index in range(count)
        for period in periods
    ]


def _constant(currency: str, basis: str | None = None) -> dict[str, object]:
    unit: dict[str, object] = {"currency": currency, "prices": "constant", "base_year": 2024}
    return unit if basis is None else {**unit, "deflation_basis": basis}


def _unit_recipients(count: int, *, unit_ref: str) -> list[dict[str, object]]:
    return [
        _row(recipient=f"country/C{index:02d}", period=period, unit=unit_ref)
        for index in range(count)
        for period in ("2020", "2021")
    ]


def _cases() -> _Cases:
    cases = _Cases()
    stat_var = {"stat_var": "dcid:X"}
    eth = {"stat_var": "dcid:X", "recipient": "country/ETH"}

    # A series the estimates continue: one series whole, the estimates alone when the method
    # is bound, and two series when both methods are listed.
    continued = cases.frame(
        "continued",
        rows=[
            _row(period="2020", method="Reported"),
            _row(period="2021", method="Reported"),
            _row(period="2022", method="Estimated"),
            _row(period="2023", method="Estimated"),
        ],
        manifest={
            "schema_version": 1,
            "continuations": [
                ContinuedSeries(
                    method="Estimated", continues="Reported", provenance=None
                ).as_entry()
            ],
        },
    )
    cases.ask("continued/method-unbound", continued, "line_chart", eth)
    cases.ask(
        "continued/method-bound-to-the-estimates",
        continued,
        "line_chart",
        {**eth, "measurementMethod": "Estimated"},
    )
    cases.ask(
        "continued/method-bound-to-the-reported",
        continued,
        "line_chart",
        {**eth, "measurementMethod": "Reported"},
    )
    cases.ask(
        "continued/method-listed-as-both",
        continued,
        "line_chart",
        {**eth, "measurementMethod": ["Reported", "Estimated"]},
    )
    cases.ask(
        "continued/method-listed-as-both-in-a-table",
        continued,
        "table",
        {**eth, "measurementMethod": ["Reported", "Estimated"]},
    )

    # A facet splits series only where a select binds it; left unbound it refuses where it
    # splits one series and adds nothing where it does not.
    facets = cases.frame(
        "facets",
        rows=[
            _row(period="2020", provenance="src_a"),
            _row(period="2021", provenance="src_b"),
            _row(recipient="country/KEN", period="2020"),
            _row(recipient="country/KEN", period="2021"),
        ],
    )
    cases.ask(
        "facet/bound-to-a-list",
        facets,
        "line_chart",
        {**eth, "provenance": ["src_a", "src_b"]},
    )
    cases.ask(
        "facet/bound-to-a-list-over-both-recipients",
        facets,
        "line_chart",
        {**stat_var, "provenance": ["src_a", "src_b"]},
    )
    cases.ask(
        "facet/unbound-and-not-splitting",
        facets,
        "line_chart",
        {"stat_var": "dcid:X", "recipient": "country/KEN"},
    )
    cases.ask("facet/unbound-and-splitting-a-series", facets, "line_chart", eth)

    # A null on an unbound dimension that is no facet is a series of its own; a null on an
    # unbound facet adds none.
    null_dimension = cases.frame(
        "null-dimension",
        rows=[
            _row(recipient=recipient, period=period)
            for recipient in ("country/ETH", "country/KEN", "country/NUL")
            for period in ("2020", "2021")
        ],
        null_cells=[("recipient", "country/NUL")],
    )
    cases.ask("null/on-an-unbound-dimension", null_dimension, "line_chart", stat_var)
    cases.ask("null/on-an-unbound-dimension-bound-away", null_dimension, "line_chart", eth)
    null_facet = cases.frame(
        "null-facet",
        rows=[
            _row(period="2020"),
            _row(period="2021"),
            _row(recipient="country/KEN", period="2020", provenance="src_null"),
            _row(recipient="country/KEN", period="2021", provenance="src_null"),
        ],
        null_cells=[("provenance", "src_null")],
    )
    cases.ask("null/on-an-unbound-facet", null_facet, "line_chart", stat_var)

    # `reporting_organisation` is an attribute of each observation and splits no series.
    reporters = cases.frame(
        "reporting-organisation",
        rows=[
            _row(period="2020", reporting_organisation="org/North"),
            _row(period="2021", reporting_organisation="org/South"),
        ],
    )
    cases.ask("reporting-organisation/present", reporters, "line_chart", eth)
    cases.ask("reporting-organisation/present-in-a-table", reporters, "table", eth)

    # An enrichment column sits in the series key, so a recipient holding two of its cells
    # is two series.
    enriched = cases.frame(
        "enrichment",
        role_keys=("recipient", "recipient_type"),
        rows=[
            _row(period="2020", recipient_type="Country"),
            _row(period="2021", recipient_type="Region"),
            _row(recipient="country/KEN", period="2020", recipient_type="Country"),
            _row(recipient="country/KEN", period="2021", recipient_type="Country"),
        ],
    )
    cases.ask("enrichment/column-in-the-series-key", enriched, "line_chart", stat_var)
    cases.ask("enrichment/column-in-the-series-key-one-recipient", enriched, "line_chart", eth)

    # Table windows against the frame's coverage, and the order of the table limits.
    twelve = cases.frame("year-twelve", rows=_recipients(12, ("2020", "2021")))
    cases.ask(
        "table/window-narrower-than-coverage",
        twelve,
        "table",
        stat_var,
        {"start": "2021", "end": "2021"},
    )
    cases.ask("table/window-the-frame-coverage", twelve, "table", stat_var)
    cases.ask(
        "table/window-wider-than-coverage",
        twelve,
        "table",
        stat_var,
        {"start": "2000", "end": "2030"},
    )
    cases.ask(
        "table/window-wider-than-coverage-over-the-rows-limit",
        twelve,
        "table",
        stat_var,
        {"start": "1800", "end": "2030"},
    )
    cases.ask(
        "table/window-over-the-points-limit",
        twelve,
        "table",
        {"stat_var": "dcid:X", "recipient": "country/C00"},
        {"start": "1000", "end": "2030"},
    )
    months = cases.frame(
        "month",
        rows=_recipients(4, ("2020-01", "2020-02", "2020-03")),
    )
    cases.ask("month/table-the-frame-coverage", months, "table", stat_var)
    cases.ask(
        "month/table-over-the-points-and-rows-limits",
        months,
        "table",
        stat_var,
        {"start": "2000-01", "end": "2050-12"},
    )
    days = cases.frame(
        "day",
        rows=_recipients(2, ("2020-01-01", "2020-01-02", "2020-01-05")),
    )
    cases.ask("day/table-the-frame-coverage", days, "table", stat_var)
    cases.ask(
        "day/table-window-wider-than-coverage",
        days,
        "table",
        stat_var,
        {"start": "2019-12-25", "end": "2020-01-31"},
    )
    cases.ask("day/line-chart", days, "line_chart", stat_var)

    # A frame that keeps each period's top entity holds one row for one series in a period,
    # so a table lists only those rows and the years no row holds, and a bar chart draws the
    # one entity of its period.
    top_one = cases.frame(
        "top-one-per-period",
        rows=[
            _row(recipient=f"country/C{index:02d}", period=period)
            for index, period in enumerate(("2020", "2021", "2022", "2023", "2024"))
        ],
        top_one_per_period=True,
    )
    cases.ask("per-period/table-the-frame-coverage", top_one, "table", stat_var)
    cases.ask(
        "per-period/table-narrower", top_one, "table", stat_var, {"start": "2021", "end": "2022"}
    )
    cases.ask(
        "per-period/table-wider", top_one, "table", stat_var, {"start": "2019", "end": "2026"}
    )
    cases.ask(
        "per-period/bar-chart-one-period",
        top_one,
        "bar_chart",
        stat_var,
        {"start": "2022", "end": "2022"},
    )
    cases.ask(
        "per-period/bar-chart-one-series-over-the-periods",
        top_one,
        "bar_chart",
        {"stat_var": "dcid:X", "recipient": "country/C00"},
    )
    cases.ask("per-period/line-chart", top_one, "line_chart", stat_var)
    top_one_gap = cases.frame(
        "top-one-per-period-with-a-gap",
        rows=[
            _row(recipient=f"country/C{index:02d}", period=period)
            for index, period in enumerate(("2020", "2021", "2022", "2025"))
        ],
        top_one_per_period=True,
    )
    cases.ask("per-period/table-over-years-no-row-holds", top_one_gap, "table", stat_var)

    # Series limits: the line chart's cap, the component's, and a select inside both.
    thirty = cases.frame("year-thirty", rows=_recipients(30, ("2020", "2021")))
    cases.ask("series/line-chart-between-the-caps", twelve, "line_chart", stat_var)
    cases.ask("series/line-chart-over-the-component-limit", thirty, "line_chart", stat_var)
    one_period = {"start": "2021", "end": "2021"}
    cases.ask("series/bar-chart-between-the-caps", twelve, "bar_chart", stat_var, one_period)
    cases.ask(
        "series/bar-chart-over-the-component-limit", thirty, "bar_chart", stat_var, one_period
    )
    cases.ask("series/table-over-the-component-limit", thirty, "table", stat_var)
    cases.ask(
        "series/line-chart-within-every-limit",
        twelve,
        "line_chart",
        {**stat_var, "recipient": ["country/C00", "country/C01", "country/C02"]},
    )
    cases.ask(
        "series/select-lists-an-absent-value",
        thirty,
        "line_chart",
        {**stat_var, "recipient": ["country/C00", "country/C99"]},
    )
    cases.ask(
        "series/bar-chart-within-every-limit",
        twelve,
        "bar_chart",
        {**stat_var, "recipient": ["country/C00", "country/C01", "country/C02"]},
        one_period,
    )

    # A select binds `unit` by a key naming no deflation basis, `USD/constant/2024`, to the one
    # cell the frame holds under it (`bind_unit_key`): `.../donor` on a frame minted with a
    # basis, the key itself on one without. The series limits judge the bound unit's series.
    donor = {"UNIT_DONOR": _constant("USD", "donor")}
    based_thirty = cases.frame(
        "unit-with-a-basis-thirty",
        rows=_unit_recipients(30, unit_ref="UNIT_DONOR"),
        unit_cells=donor,
    )
    based_three = cases.frame(
        "unit-with-a-basis-three",
        rows=_unit_recipients(3, unit_ref="UNIT_DONOR"),
        unit_cells=donor,
    )
    unit_key = {**stat_var, "unit": "USD/constant/2024"}
    cases.ask("unit-key/line-chart-over-its-cap", based_thirty, "line_chart", unit_key)
    cases.ask("unit-key/table-over-the-component-limit", based_thirty, "table", unit_key)
    cases.ask(
        "unit-key/bar-chart-over-the-component-limit",
        based_thirty,
        "bar_chart",
        unit_key,
        {"start": "2021", "end": "2021"},
    )
    cases.ask("unit-key/within-every-limit", based_three, "line_chart", unit_key)
    cases.ask(
        "unit-key/the-basis-named-over-the-line-chart-cap",
        based_thirty,
        "line_chart",
        {**stat_var, "unit": "USD/constant/2024/donor"},
    )
    basisless_thirty = cases.frame(
        "unit-without-a-basis-thirty",
        rows=_unit_recipients(30, unit_ref="UNIT_PLAIN"),
        unit_cells={"UNIT_PLAIN": _constant("USD")},
    )
    cases.ask(
        "unit-key/frame-without-a-basis-over-the-line-chart-cap",
        basisless_thirty,
        "line_chart",
        unit_key,
    )
    two_bases = cases.frame(
        "unit-under-two-bases",
        rows=[
            row
            for basis in ("donor", "recipient")
            for row in _unit_recipients(3, unit_ref=f"UNIT_{basis.upper()}")
        ],
        unit_cells={
            f"UNIT_{basis.upper()}": _constant("USD", basis) for basis in ("donor", "recipient")
        },
    )
    cases.ask("unit-key/frame-holding-two-bases", two_bases, "line_chart", unit_key)
    cases.ask(
        "unit-key/two-bases-one-named",
        two_bases,
        "line_chart",
        {**stat_var, "unit": "USD/constant/2024/donor"},
    )
    cases.ask(
        "unit-key/matching-no-cell",
        based_three,
        "line_chart",
        {**stat_var, "unit": "EUR/constant/2024"},
    )

    # A window states both sides or one. Both sides stated and inverted refuse as inverted;
    # one side stated past the frame's coverage holds no observation.
    plain = cases.frame("year-three", rows=_recipients(3, ("2020", "2021", "2022")))
    cases.ask(
        "window/inverted-with-both-sides-stated",
        plain,
        "table",
        stat_var,
        {"start": "2022", "end": "2020"},
    )
    cases.ask(
        "window/one-side-stated-past-the-coverage",
        plain,
        "table",
        stat_var,
        {"start": "2040"},
    )
    cases.ask(
        "window/one-side-stated-inside-the-coverage",
        plain,
        "table",
        stat_var,
        {"start": "2021"},
    )

    # A line chart over its cap with a relative window offers another type only where that
    # type's window holds an observation for the series.
    relative = {
        "start": {"anchor": "latest", "offset": -1},
        "end": {"anchor": "latest", "offset": 0},
    }
    in_a_gap = {
        "start": {"anchor": "latest", "offset": -3},
        "end": {"anchor": "latest", "offset": -2},
    }
    back_four = {
        "start": {"anchor": "latest", "offset": -4},
        "end": {"anchor": "latest", "offset": 0},
    }
    nine = cases.frame("rolling-nine", rows=_recipients(9, ("2020", "2021")))
    cases.ask(
        "rolling/line-chart-over-its-cap-offers-a-table", nine, "line_chart", stat_var, relative
    )
    gap = cases.frame("rolling-nine-with-a-gap", rows=_recipients(9, ("2015", "2021")))
    cases.ask(
        "rolling/line-chart-over-its-cap-window-in-a-gap", gap, "line_chart", stat_var, in_a_gap
    )
    cases.ask("rolling/table-the-window-in-a-gap", gap, "table", stat_var, in_a_gap)
    cases.ask("rolling/table-over-the-latest-two-years", twelve, "table", stat_var, relative)
    cases.ask("rolling/table-over-the-latest-two-months", months, "table", stat_var, relative)
    cases.ask(
        "rolling/table-per-period-over-the-latest-two-years", top_one, "table", stat_var, relative
    )
    cases.ask(
        "rolling/table-per-period-window-with-a-gap-year", top_one_gap, "table", stat_var, back_four
    )

    # A table over a frame that keeps a selection in each period counts the points the
    # selection kept, so 24 series over 100 months (2,400 series times periods, over the rows
    # limit) list 100 rows. The same rows on a frame with no selection per period refuse.
    monthly = [
        _row(
            recipient=f"country/C{index % 24:02d}",
            period=f"{2020 + index // 12}-{index % 12 + 1:02d}",
        )
        for index in range(100)
    ]
    per_period_months = cases.frame("per-period-months", rows=monthly, top_one_per_period=True)
    every_month = cases.frame("every-month", rows=monthly)
    cases.ask(
        "per-period/table-under-the-rows-limit-by-the-selection",
        per_period_months,
        "table",
        stat_var,
    )
    cases.ask(
        "per-period/table-over-the-rows-limit-without-the-selection", every_month, "table", stat_var
    )
    latest_hundred = {
        "start": {"anchor": "latest", "offset": -99},
        "end": {"anchor": "latest", "offset": 0},
    }
    cases.ask(
        "rolling/table-per-period-latest-hundred-months",
        per_period_months,
        "table",
        stat_var,
        latest_hundred,
    )

    # Every recipient keeps every month on a per-period frame, so the kept points are the rows:
    # 10 recipients over 240 months keep 2,400, over the rows limit, and 8 keep 1,920.
    for recipients, name in ((10, "over"), (8, "under")):
        kept = cases.frame(
            f"per-period-kept-{recipients}-recipients",
            rows=[
                _row(
                    recipient=f"country/C{index:02d}",
                    period=f"{2000 + month // 12}-{month % 12 + 1:02d}",
                )
                for index in range(recipients)
                for month in range(240)
            ],
            top_one_per_period=True,
        )
        cases.ask(f"per-period/table-kept-points-{name}-the-rows-limit", kept, "table", stat_var)

    # A relative window on a frame with no rolling anchor counts from the newest period the
    # selected series hold, not from the frame's coverage end: KEN reaches 2024 and ETH 2022.
    selection_end = cases.frame(
        "rolling-selection-ends-before-coverage",
        rows=[
            _row(period="2020"),
            _row(period="2021"),
            _row(period="2022"),
            _row(recipient="country/KEN", period="2020"),
            _row(recipient="country/KEN", period="2024"),
        ],
    )
    cases.ask("rolling/table-anchored-at-the-selection-end", selection_end, "table", eth, relative)
    cases.ask(
        "rolling/table-anchored-at-the-newest-period-of-both-series",
        selection_end,
        "table",
        stat_var,
        relative,
    )
    selection_gap = cases.frame(
        "rolling-selection-gap-before-coverage",
        rows=[
            _row(period="2015"),
            _row(period="2021"),
            _row(recipient="country/KEN", period="2015"),
            _row(recipient="country/KEN", period="2024"),
        ],
    )
    cases.ask(
        "rolling/table-window-in-the-selection-gap-anchored-at-the-selection-end",
        selection_gap,
        "table",
        eth,
        in_a_gap,
    )
    cases.ask(
        "rolling/table-window-found-at-the-selection-end", selection_gap, "table", eth, relative
    )

    # A relative window on a frame that keeps a selection in each period counts from the newest
    # period the selected series hold (`rolling._anchor_of_selection`), here 2022 where the
    # frame reaches 2024; the frame's end would put the window where ETH holds no row.
    per_period_selection_end = cases.frame(
        "per-period-selection-ends-before-coverage",
        rows=[
            _row(period="2020"),
            _row(period="2021"),
            _row(period="2022"),
            _row(recipient="country/KEN", period="2023"),
            _row(recipient="country/KEN", period="2024"),
        ],
        top_one_per_period=True,
    )
    cases.ask(
        "rolling/table-per-period-anchored-at-the-selection-end",
        per_period_selection_end,
        "table",
        eth,
        relative,
    )

    # Ten recipients keep every month of 2000 to 2019 (2,400 points) and an eleventh keeps 2020
    # to 2024. A window of 240 months counted from the selection's end, 2019-12, holds the 2,400
    # points and refuses the rows limit of 2,000; counted from the frame's end, 2024-12, it
    # holds 1,800 and passes.
    per_period_wide = cases.frame(
        "per-period-wide-selection-ends-before-coverage",
        rows=[
            _row(
                recipient=f"country/C{index:02d}",
                period=f"{2000 + month // 12}-{month % 12 + 1:02d}",
            )
            for index in range(10)
            for month in range(240)
        ]
        + [
            _row(recipient="country/C10", period=f"{2020 + month // 12}-{month % 12 + 1:02d}")
            for month in range(60)
        ],
        top_one_per_period=True,
    )
    ten_recipients = {
        "stat_var": "dcid:X",
        "recipient": [f"country/C{index:02d}" for index in range(10)],
    }
    cases.ask(
        "rolling/table-per-period-anchored-at-the-selection-end-over-the-rows-limit",
        per_period_wide,
        "table",
        ten_recipients,
        {
            "start": {"anchor": "latest", "offset": -239},
            "end": {"anchor": "latest", "offset": 0},
        },
    )

    # The selection's end is 2015; the window of 2012 to 2013 holds no row of ETH.
    per_period_selection_gap = cases.frame(
        "per-period-selection-gap-before-coverage",
        rows=[
            _row(period="2010"),
            _row(period="2015"),
            _row(recipient="country/KEN", period="2023"),
            _row(recipient="country/KEN", period="2024"),
        ],
        top_one_per_period=True,
    )
    cases.ask(
        "rolling/table-per-period-window-in-the-selection-gap",
        per_period_selection_gap,
        "table",
        eth,
        in_a_gap,
    )

    # A window with one end a label and the other counted from the latest, in either order.
    # Ten recipients keep every month of 2015 to 2024; the window 2000-01 to 2024-12 holds 300
    # months, so ten series are 3,000 rows against the limit of 2,000 and six are 1,800.
    ten_years_of_months = cases.frame(
        "month-ten-recipients-ten-years",
        rows=[
            _row(
                recipient=f"country/C{index:02d}",
                period=f"{2015 + month // 12}-{month % 12 + 1:02d}",
            )
            for index in range(10)
            for month in range(120)
        ],
    )
    label_then_latest = {"start": "2000-01", "end": {"anchor": "latest", "offset": 0}}
    latest_then_label = {"start": {"anchor": "latest", "offset": -299}, "end": "2024-12"}
    six_recipients = {
        "stat_var": "dcid:X",
        "recipient": [f"country/C{index:02d}" for index in range(6)],
    }
    cases.ask(
        "rolling/table-label-start-latest-end-over-the-rows-limit",
        ten_years_of_months,
        "table",
        stat_var,
        label_then_latest,
    )
    cases.ask(
        "rolling/table-latest-start-label-end-over-the-rows-limit",
        ten_years_of_months,
        "table",
        stat_var,
        latest_then_label,
    )
    cases.ask(
        "rolling/table-label-start-latest-end-fewer-series",
        ten_years_of_months,
        "table",
        six_recipients,
        label_then_latest,
    )
    cases.ask(
        "rolling/table-latest-start-label-end-fewer-series",
        ten_years_of_months,
        "table",
        six_recipients,
        latest_then_label,
    )
    cases.ask(
        "rolling/line-chart-label-start-latest-end",
        ten_years_of_months,
        "line_chart",
        {"stat_var": "dcid:X", "recipient": "country/C00"},
        {"start": "2020-01", "end": {"anchor": "latest", "offset": 0}},
    )
    cases.ask(
        "rolling/line-chart-latest-start-label-end",
        ten_years_of_months,
        "line_chart",
        {"stat_var": "dcid:X", "recipient": "country/C00"},
        {"start": {"anchor": "latest", "offset": -59}, "end": "2024-12"},
    )

    # A day frame's latest is its newest day. `shift_period` moves a day by offset 0 only, so a
    # window counted from the latest with offset 0 on both ends is one day, and a label on the
    # other end counts the calendar days between the two.
    latest_day = {"anchor": "latest", "offset": 0}
    two_days = cases.frame(
        "day-latest-two-days",
        rows=_recipients(2, ("2020-01-01", "2020-01-02")),
    )
    cases.ask(
        "rolling/table-day-one-day-from-the-latest",
        two_days,
        "table",
        stat_var,
        {"start": latest_day, "end": latest_day},
    )
    cases.ask(
        "rolling/table-day-two-days-label-start-latest-end",
        two_days,
        "table",
        stat_var,
        {"start": "2020-01-01", "end": latest_day},
    )
    six_hundred_days = cases.frame(
        "day-latest-six-hundred-days",
        rows=_recipients(2, ("2019-01-01", "2020-08-22")),
    )
    cases.ask(
        "rolling/table-day-600-days-label-start-latest-end",
        six_hundred_days,
        "table",
        stat_var,
        {"start": "2019-01-01", "end": latest_day},
    )

    # A day frame can hold a day the calendar lacks (2023-02-30); a window that spans it counts
    # it as one more period, so the points cap of 500 falls between windows of 498 and 500
    # calendar days.
    calendar_invalid = cases.frame(
        "day-calendar-invalid",
        rows=[
            _row(period="2023-02-28"),
            _row(period="2023-02-30"),
            _row(period="2023-03-01"),
        ],
    )
    cases.ask("day-invalid/table-the-frame-coverage", calendar_invalid, "table", eth)
    cases.ask(
        "day-invalid/table-499-periods-counted",
        calendar_invalid,
        "table",
        eth,
        {"start": "2023-01-01", "end": "2024-05-12"},
    )
    cases.ask(
        "day-invalid/table-501-periods-counted",
        calendar_invalid,
        "table",
        eth,
        {"start": "2023-01-01", "end": "2024-05-14"},
    )
    cases.ask(
        "day-invalid/table-500-periods-after-the-invalid-day",
        calendar_invalid,
        "table",
        eth,
        {"start": "2023-03-01", "end": "2024-07-12"},
    )

    # An enrichment column's cell that differs between a member's rows makes the member two
    # series. Eight members at the line chart's cap of 8 series are nine series when one of
    # them holds two types.
    typed = cases.frame(
        "enrichment-one-member-two-types",
        role_keys=("recipient", "recipient_type"),
        rows=[
            _row(
                recipient=f"country/C{index:02d}",
                period=period,
                recipient_type="Region" if index == 0 and period == "2021" else "Country",
            )
            for index in range(8)
            for period in ("2020", "2021")
        ],
    )
    cases.ask("enrichment/eight-members-nine-series-line-chart", typed, "line_chart", stat_var)
    cases.ask("enrichment/eight-members-nine-series-table", typed, "table", stat_var)
    cases.ask(
        "enrichment/type-bound-to-one-cell",
        typed,
        "line_chart",
        {**stat_var, "recipient_type": "Country"},
    )
    cases.ask(
        "enrichment/the-two-type-member-alone",
        typed,
        "line_chart",
        {**stat_var, "recipient": "country/C00"},
    )
    return cases


def _limit_none() -> Limit:
    """A series limit no vector reaches, so a count is taken whole."""
    return Limit(name="MAX_SERIES_PER_COMPONENT", cap=10**9)


def _is_relative(window: Mapping[str, object] | None) -> bool:
    return window is not None and any(not isinstance(bound, str) for bound in window.values())


def _counts(
    *,
    frame: ResolvedFrame,
    chart: str,
    select: Mapping[str, object],
    window: Mapping[str, object] | None,
) -> dict[str, object]:
    """The counts a write sizes the request by, as the header states them. A relative window
    is first resolved on the frame by `resolve_rolling`, and `resolved_window` is the
    absolute window it gives."""
    counts: dict[str, object] = {
        "resolved_window": None,
        "series": None,
        "series_in_window": None,
        "periods": None,
        "rows": None,
    }
    selectors = normalize_select(select=select)
    if _is_relative(window):
        try:
            rolling = resolve_rolling(
                intent={"type": chart, "select": select, "window": window},
                resolved_frame=frame,
                selectors=selectors,
                limit=_limit_none(),
            )
        except AssemblerRefusal:
            return counts
        assert rolling is not None
        selectors = list(rolling.selectors)
        window = cast("Mapping[str, object]", rolling.intent["window"])
        counts["resolved_window"] = dict(window)
    completed = None if window is None else complete_window(window=window, resolved_frame=frame)
    try:
        counts["series"] = len(
            resolve_selectors(
                resolved_frame=frame, selectors=selectors, window=None, limit=_limit_none()
            )
        )
        in_window = resolve_selectors(
            resolved_frame=frame, selectors=selectors, window=completed, limit=_limit_none()
        )
    except AssemblerRefusal:
        in_window = None
    try:
        effective, periods = window_periods(resolved_frame=frame, window=completed)
    except AssemblerRefusal:
        effective, periods = None, None
    counts["series_in_window"] = None if in_window is None else len(in_window)
    counts["periods"] = periods
    if chart == "table" and in_window is not None and effective is not None and periods:
        counts["rows"] = table_rows(
            resolved_frame=frame, series=in_window, window=effective, period_count=periods
        )
    return counts


def _outcome(
    *,
    request: Mapping[str, object],
    frame: ResolvedFrame,
    release: CatalogueRelease,
) -> dict[str, object]:
    """What `write_component` returns for `request` on `frame`: accepted, or its refusal."""
    store = FakeFrameStore()
    store.put(resolved_frame=frame)
    intent: dict[str, object] = {
        "type": request["type"],
        "frame_ref": {
            "spec_id": frame.frame_ref.spec_id,
            "content_version": frame.frame_ref.content_version,
        },
        "select": request["select"],
    }
    if request["window"] is not None:
        intent["window"] = request["window"]
    try:
        write_component(
            intent=intent,
            frame_store=store,
            revision_store=FakeRevisionStore(),
            release_registry=FakeReleaseRegistry(release=release),
        )
    except AssemblerRefusal as refusal:
        with bound_registry_endpoint("presentation.write"):
            spec = classify_components_exception(refusal)
        assert spec is not None
        return {
            "accepted": False,
            "error": spec.code,
            "reason": refusal.code if isinstance(refusal, RollingPeriodInvalid) else None,
            "limit": spec.limit_name,
            "cap": None if spec.limit_name is None else chart_limits(release)[spec.limit_name],
            "pointer": refusal.pointer,
            "detail": refusal.detail,
        }
    return {"accepted": True}


def _frame_vector(one: _Frame) -> dict[str, object]:
    resolved = one.resolved
    columns = cast("list[str]", resolved.frame["columns"])
    rows = cast("list[list[object]]", resolved.frame["rows"])
    continuation = resolved.continuation
    vector: dict[str, object] = {
        "name": one.name,
        "role_keys": list(one.role_keys),
        "columns": columns,
        "rows": rows,
        "anchor": (
            None
            if resolved.anchor is None
            else {"period": resolved.anchor.period, "rule": resolved.anchor.rule}
        ),
        "continuations": (
            [entry.as_entry() for entry in continuation.series] if continuation else []
        ),
    }
    if continuation is not None:
        vector["continuation_leads"] = _leads(
            columns=columns, rows=rows, continuation=continuation.series
        )
    frame_store = FakeFrameStore()
    frame_store.put(resolved_frame=resolved)
    vector["view"] = get_frame_view(frame_ref=resolved.frame_ref, frame_store=frame_store)
    return vector


def _leads(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    continuation: Sequence[ContinuedSeries],
) -> list[int | None]:
    """Per row, the row whose series it continues, as `series_keys` asks
    `continuation_leads`."""
    keys = series_keys(columns=columns, rows=rows, continuation=None)
    axis = columns.index("measurementMethod")
    source = columns.index("provenance")
    return continuation_leads(
        continuation,
        identities=[tuple(item for item in key if item[0] != "measurementMethod") for key in keys],
        methods=[row[axis] for row in rows],
        provenances=[row[source] for row in rows],
    )


def build_vectors(*, release: CatalogueRelease) -> dict[str, object]:
    """The vectors for `release`: its limits, every frame and every request with its counts
    and outcome."""
    cases = _cases()
    by_name = {one.name: one for one in cases.frames}
    requests = []
    for request in cases.requests:
        frame = by_name[cast("str", request["frame"])].resolved
        select = cast("Mapping[str, object]", request["select"])
        window = cast("Mapping[str, object] | None", request["window"])
        requests.append(
            {
                **request,
                **_counts(
                    frame=frame, chart=cast("str", request["type"]), select=select, window=window
                ),
                "outcome": _outcome(request=request, frame=frame, release=release),
            }
        )
    return {
        "format_version": FORMAT_VERSION,
        "fields": _FIELDS,
        "limits": chart_limits(release),
        "frames": [_frame_vector(one) for one in cases.frames],
        "requests": requests,
    }


def render_vectors(vectors: Mapping[str, object]) -> str:
    """`vectors` as the committed file's text: a container short enough stays on one line."""
    return _format(vectors, depth=0) + "\n"


def _format(value: object, *, depth: int) -> str:
    compact = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, dict | list) or len(compact) <= 100 or not value:
        return compact
    pad = "  " * (depth + 1)
    if isinstance(value, dict):
        items = [
            f"{pad}{json.dumps(key, ensure_ascii=False)}: {_format(item, depth=depth + 1)}"
            for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + "  " * depth + "}"
    items = [f"{pad}{_format(item, depth=depth + 1)}" for item in value]
    return "[\n" + ",\n".join(items) + "\n" + "  " * depth + "]"


def main() -> None:
    catalogue_dir = resolved_catalogue_dir()
    if not (catalogue_dir / "manifest.json").is_file():
        sys.exit(f"no presentation catalogue bundle under {catalogue_dir}; set DFO_SPEC_KIT_DIR")
    release = load_release(catalogue_dir=catalogue_dir)
    VECTORS_PATH.write_text(render_vectors(build_vectors(release=release)), encoding="utf-8")
    print(f"wrote {VECTORS_PATH}")


if __name__ == "__main__":
    main()
