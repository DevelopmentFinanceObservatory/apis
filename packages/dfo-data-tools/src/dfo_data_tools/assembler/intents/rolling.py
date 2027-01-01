"""Resolve an intent's relative periods to period labels on the frame it is drawn on.

The stored intent keeps the relative form and each write or render resolves it again, so completion,
binding and the builders read labels alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict, cast

from dfo_frame_grammar import (
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    FrameError,
    RollingError,
    TimeGrain,
    latest_anchor,
    parse_time_period,
    shift_period,
)

from dfo_data_tools.assembler.catalogue.limits import COMPONENT_SERIES_LIMIT, Limit
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.frame_view import (
    dimension_columns,
    facet_dimension_names,
    hashable_cell,
)
from dfo_data_tools.assembler.core.ports import (
    LeftOutSeries,
    NamedSeries,
    ResolvedFrame,
    RollingAnchor,
)
from dfo_data_tools.assembler.intents.bind import label, selects_per_period
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries, resolve_selectors

__all__ = [
    "ROLLING_ANCHOR_UNHELD",
    "ROLLING_SPAN_FRAME",
    "ROLLING_WINDOW_INVERTED",
    "ROLLING_WINDOW_SIDE_OMITTED",
    "PeriodFields",
    "PeriodMode",
    "ResolvedRolling",
    "RollingPeriodInvalid",
    "StoredSelect",
    "admitted_left_out",
    "check_change_basis",
    "check_window_order",
    "period_fields",
    "period_mode",
    "resolve_rolling",
]

type PeriodMode = Literal["fixed", "rolling"]


class PeriodFields(TypedDict):
    """The period members a component write reply and a component read state."""

    period_mode: PeriodMode
    period_start: str | None
    period_end: str | None
    latest_periods: int | None
    period_grain: TimeGrain | None


_PERIODLESS_MEMBERS = frozenset({"note_narration", "source_card"})

ROLLING_WINDOW_SIDE_OMITTED = "rolling_window_side_omitted"
ROLLING_WINDOW_INVERTED = "rolling_window_inverted"
ROLLING_SPAN_FRAME = "rolling_span_frame"
ROLLING_ANCHOR_UNHELD = "rolling_anchor_unheld"

_WINDOW_POINTER = "/window"
_BASIS_POINTER = "/change/basis"


class RollingPeriodInvalid(BindingInvalid):
    """A relative period this frame cannot resolve, refused as `binding_invalid`."""

    def __init__(self, *, code: str, pointer: str, detail: str) -> None:
        super().__init__(
            pointer=pointer, dimension="", legal_values=(), truncated=False, detail=detail
        )
        self.code = code


def check_window_order(*, start: str, end: str) -> None:
    """Refuse an absolute window stating both sides that starts after it ends.

    Bounds at two grains, or that are not periods, pass: the window's period count refuses them.
    """
    try:
        lower, upper = parse_time_period(start), parse_time_period(end)
    except FrameError:
        return
    if lower.grain == upper.grain and lower.start > upper.end:
        raise RollingPeriodInvalid(
            code=ROLLING_WINDOW_INVERTED,
            pointer=_WINDOW_POINTER,
            detail=f"the window ends before it starts: it starts at {start} and ends at {end}",
        )


def check_change_basis(*, basis: Sequence[str], resolved_frame: ResolvedFrame) -> None:
    """Refuse a stat card's change basis that the frame's shape cannot have.

    A period inside the frame's coverage at its grain passes whether or not it has a value.
    """
    view = resolved_frame.structural_view
    coverage = view.coverage
    if coverage is None:
        return
    first, last = parse_time_period(coverage[0]), parse_time_period(coverage[1])
    for period in basis:
        try:
            parsed = parse_time_period(period)
        except FrameError:
            fault = "is not a period label (YYYY, YYYY-MM or YYYY-MM-DD)"
        else:
            if parsed.grain != view.period_grain:
                fault = f"is a {parsed.grain}, and this frame's periods are {view.period_grain}s"
            elif parsed.start != parsed.end and period != view.span:
                fault = "is a span this frame does not hold"
            elif parsed.start < first.start or parsed.end > last.end:
                fault = f"lies outside this frame's periods, {coverage[0]} to {coverage[1]}"
            else:
                continue
        raise BindingInvalid(
            pointer=_BASIS_POINTER,
            dimension="",
            legal_values=(),
            truncated=False,
            detail=f"change basis period {period!r} {fault}",
        )


@dataclass(frozen=True)
class ResolvedRolling:
    intent: Mapping[str, object]
    selectors: Sequence[Mapping[str, object]]
    anchor: str
    left_out: tuple[NamedSeries, ...]
    absent: tuple[NamedSeries, ...]
    window_end_relative: bool


@dataclass(frozen=True)
class StoredSelect:
    """How a stored revision's `select` binds a frame other than the one it was written on.

    A value that is the label of exactly one code dcid first reads as that dcid. Each binding of a
    dimension then takes the first rule that applies:

    1. The frame has every value: kept.
    2. A non-facet list that included every value of the stored frame binds every value.
    3. Any other non-facet list drops the values the frame has no row for.
    4. A scalar or facet binding with none of its values binds the frame's only value.
    """

    load_frame: Callable[[], ResolvedFrame | None]


def resolve_rolling(
    *,
    intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    selectors: Sequence[Mapping[str, object]],
    stored_select: StoredSelect | None = None,
    limit: Limit = COMPONENT_SERIES_LIMIT,
    offer: Callable[[tuple[ResolvedSeries, ...]], str] | None = None,
) -> ResolvedRolling | None:
    """Resolve the relative periods in `intent`, or return `None` when it has none.

    `stored_select` is set for a render of a stored revision.

    Raises:
        RollingPeriodInvalid: a relative period or the window it makes cannot be resolved.
    """
    window = cast("Mapping[str, object] | None", intent.get("window"))
    change = cast("Mapping[str, object] | None", intent.get("change"))
    basis = cast("Sequence[object]", change["basis"]) if change is not None else ()
    window_relative = window is not None and any(_is_relative(side) for side in window.values())
    if not window_relative and not any(_is_relative(period) for period in basis):
        return None

    pointer = _WINDOW_POINTER if window_relative else _BASIS_POINTER
    if window is not None and window_relative and not {"start", "end"} <= window.keys():
        raise RollingPeriodInvalid(
            code=ROLLING_WINDOW_SIDE_OMITTED,
            pointer=_WINDOW_POINTER,
            detail=(
                "a window with a relative side states both start and end; state the omitted "
                "side as a period or a relative period"
            ),
        )
    span = resolved_frame.structural_view.span
    if span is not None:
        raise RollingPeriodInvalid(
            code=ROLLING_SPAN_FRAME,
            pointer=pointer,
            detail=(
                f"every row of this frame covers the one period {span!r}, which has no latest "
                "period to count from; leave the relative period out"
            ),
        )

    select = cast("Mapping[str, object]", intent["select"])
    selectors, absent = without_absent_values(
        resolved_frame=resolved_frame,
        selectors=selectors,
        select=select,
        stored_select=stored_select,
    )
    recorded_anchor = resolved_frame.anchor
    if recorded_anchor is not None and recorded_anchor.left_out is not None:
        anchor = recorded_anchor.period
        left_out = admitted_left_out(anchor=recorded_anchor, select=select)
    else:
        anchor, left_out = _anchor_of_selection(
            resolved_frame=resolved_frame,
            selectors=selectors,
            pointer=pointer,
            limit=limit,
            offer=offer,
            recorded_period=recorded_anchor.period if recorded_anchor is not None else None,
        )

    resolved = dict(intent)
    if window is not None and window_relative:
        start, end = (
            _resolved_period(window[side], anchor=anchor, pointer=_WINDOW_POINTER)
            for side in ("start", "end")
        )
        if start > end:
            raise RollingPeriodInvalid(
                code=ROLLING_WINDOW_INVERTED,
                pointer=_WINDOW_POINTER,
                detail=f"the window resolves to {start}..{end}, which starts after it ends",
            )
        resolved["window"] = {"start": start, "end": end}
    if change is not None:
        resolved["change"] = {
            **change,
            "basis": [
                _resolved_period(period, anchor=anchor, pointer=_BASIS_POINTER) for period in basis
            ],
        }
    return ResolvedRolling(
        intent=resolved,
        selectors=selectors,
        anchor=anchor,
        left_out=left_out,
        absent=absent,
        window_end_relative=window is not None and _is_relative(window.get("end")),
    )


def period_mode(*, intent: Mapping[str, object], component: Mapping[str, object]) -> PeriodMode:
    """Whether the span of periods a revision draws stays put on newer data.

    It is `"rolling"` when a relative period, an omitted side or data still to arrive can move the
    span. A card that picks one period (a stat card without a change, an entity-mode bar chart) is
    `"fixed"` only when that period is the window's end, which caps it. Values and observation
    groups can still change under `"fixed"`.
    """
    member = intent.get("type")
    if member in _PERIODLESS_MEMBERS:
        return "fixed"
    window = intent.get("window")
    change = intent.get("change")
    sides = cast("Mapping[str, object]", window) if isinstance(window, Mapping) else {}
    basis = cast("Sequence[object]", change.get("basis", ())) if isinstance(change, Mapping) else ()
    if member == "stat_card" and basis:
        if any(_is_relative(period) for period in basis):
            return "rolling"
        return "fixed" if "change" in component else "rolling"
    if any(_is_relative(period) for period in sides.values()):
        return "rolling"
    end = sides.get("end")
    if sides.get("start") is None or end is None:
        return "rolling"
    chooses, chosen = _chosen_period(member=member, component=component)
    if chooses:
        return "fixed" if chosen == end else "rolling"
    drawn_end = _drawn_end(component=component)
    if drawn_end is None or drawn_end < cast(str, end):
        return "rolling"
    return "fixed"


def period_fields(*, intent: Mapping[str, object], component: Mapping[str, object]) -> PeriodFields:
    """`period_mode` with the window the card draws, its grain and `latest_periods`.

    `latest_periods` is the count N for a card that draws every one of the latest N periods, else
    `None`.
    """
    member = intent.get("type")
    window = None if member in _PERIODLESS_MEMBERS else _card_window(component=component)
    grain = _shared_grain(window) if window is not None else None
    latest = (
        _latest_count(intent=intent, member=member, component=component)
        if grain is not None
        else None
    )
    if latest is not None and member == "table" and not _spans(window, count=latest):
        latest = None
    return {
        "period_mode": period_mode(intent=intent, component=component),
        "period_start": window[0] if window is not None else None,
        "period_end": window[1] if window is not None else None,
        "latest_periods": latest,
        "period_grain": grain,
    }


def _card_window(*, component: Mapping[str, object]) -> tuple[str, str] | None:
    member = component.get("type")
    if member in ("line_chart", "bar_chart"):
        axis = component.get("x_axis" if member == "line_chart" else "category_axis")
        if not isinstance(axis, Mapping):
            return None
        axis = cast("Mapping[str, object]", axis)
        if axis.get("mode") == "entity":
            period = axis.get("period")
            return (period, period) if isinstance(period, str) else None
        return _sides(axis.get("window"))
    if member == "stat_card":
        change = component.get("change")
        if isinstance(change, Mapping):
            basis = cast("Sequence[object]", cast("Mapping[str, object]", change).get("basis", ()))
            periods = [one for one in basis if isinstance(one, str)]
            # A basis can run backwards, from the later period to the earlier.
            if len(periods) == 2 == len(basis):
                return min(periods), max(periods)
        period = component.get("period")
        return (period, period) if isinstance(period, str) else None
    if member == "table":
        rows = cast("Sequence[Mapping[str, object]]", component.get("rows") or ())
        periods = [period for row in rows if isinstance(period := row.get("period"), str)]
        return (min(periods), max(periods)) if periods else None
    return None


def _spans(window: tuple[str, str] | None, *, count: int) -> bool:
    """Whether `window` spans exactly `count` periods. A day grain cannot move, so spans none."""
    if window is None:
        return False
    try:
        return shift_period(window[1], 1 - count) == window[0]
    except (RollingError, FrameError):
        return False


def _sides(window: object) -> tuple[str, str] | None:
    if not isinstance(window, Mapping):
        return None
    start = cast("Mapping[str, object]", window).get("start")
    end = cast("Mapping[str, object]", window).get("end")
    return (start, end) if isinstance(start, str) and isinstance(end, str) else None


def _shared_grain(window: tuple[str, str]) -> TimeGrain | None:
    try:
        grains = {parse_time_period(side).grain for side in window}
    except FrameError:
        return None
    return grains.pop() if len(grains) == 1 else None


def _latest_count(
    *, intent: Mapping[str, object], member: object, component: Mapping[str, object]
) -> int | None:
    window = intent.get("window")
    sides = cast("Mapping[str, object]", window) if isinstance(window, Mapping) else {}
    start, end = sides.get("start"), sides.get("end")
    if not (_is_relative(start) and _is_relative(end)):
        return None
    # The schema's `integer` admits an integral float.
    start_offset = int(cast("Mapping[str, int | float]", start)["offset"])
    end_offset = int(cast("Mapping[str, int | float]", end)["offset"])
    if end_offset != 0:
        return None
    if _chosen_period(member=member, component=component)[0]:
        return 1 if start_offset == 0 else None
    if _drawn_end(component=component) is None:
        return None
    return 1 - start_offset


def _chosen_period(
    *, member: object, component: Mapping[str, object]
) -> tuple[bool, object | None]:
    if member == "stat_card":
        return True, component.get("period")
    if member == "bar_chart":
        axis = component.get("category_axis")
        if isinstance(axis, Mapping) and axis.get("mode") == "entity":
            return True, axis.get("period")
    return False, None


def _drawn_end(*, component: Mapping[str, object]) -> str | None:
    """The last period with a value that `component` draws. Labels of one grain order as strings."""
    points: list[Mapping[str, object]] = [
        cast("Mapping[str, object]", point)
        for one in cast("Sequence[Mapping[str, object]]", component.get("series") or ())
        for point in cast("Sequence[object]", one.get("points") or ())
        if isinstance(point, Mapping)
    ]
    points += [
        cast("Mapping[str, object]", row)
        for row in cast("Sequence[object]", component.get("rows") or ())
        if isinstance(row, Mapping)
    ]
    periods = [cast(str, point["period"]) for point in points if "value" in point]
    return max(periods, default=None)


def _is_relative(period: object) -> bool:
    return isinstance(period, Mapping)


def _resolved_period(period: object, *, anchor: str, pointer: str) -> str:
    if not _is_relative(period):
        return cast(str, period)
    offset = cast("Mapping[str, int | float]", period)["offset"]
    try:
        # The schema's `integer` admits an integral float, and `shift_period` takes an `int`.
        return shift_period(anchor, int(offset))
    except (RollingError, FrameError) as exc:
        raise _refusal(exc, pointer=pointer) from exc


def _refusal(exc: RollingError | FrameError, *, pointer: str) -> RollingPeriodInvalid:
    code = exc.code if isinstance(exc, RollingError) else exc.category
    return RollingPeriodInvalid(
        code=code, pointer=pointer, detail=f"a relative period cannot be resolved: {exc}"
    )


def _anchor_of_selection(
    *,
    resolved_frame: ResolvedFrame,
    selectors: Sequence[Mapping[str, object]],
    pointer: str,
    limit: Limit,
    offer: Callable[[tuple[ResolvedSeries, ...]], str] | None,
    recorded_period: str | None,
) -> tuple[str, tuple[NamedSeries, ...]]:
    series = resolve_selectors(
        resolved_frame=resolved_frame,
        selectors=selectors,
        window=None,
        limit=limit,
        offer=offer,
    )
    population = {
        one.id: [
            cast(str, row[TIME_PERIOD_COLUMN]) for row in one.rows if row.get(STATUS_COLUMN) is None
        ]
        for one in series
    }
    per_period = selects_per_period(resolved_frame=resolved_frame)
    if per_period and recorded_period is not None:
        return recorded_period, ()
    if per_period:
        # A group without a row in a period was not chosen there, so "latest" is the newest period
        # of any selected group and none is left out at it.
        population = {"selected": [period for periods in population.values() for period in periods]}
    if recorded_period is None:
        try:
            found = latest_anchor([population])
        except (RollingError, FrameError) as exc:
            raise _refusal(exc, pointer=pointer) from exc
        anchor = found.period
        left_out = [series_id for _, series_id in found.left_out]
    else:
        anchor = recorded_period
        left_out = [series_id for series_id, periods in population.items() if anchor not in periods]
    named_by_id = {
        one.id: NamedSeries(
            label=label(resolved_frame=resolved_frame, coordinates=dict(one.coordinates)),
            coordinates={name: value for name, value in one.coordinates if isinstance(value, str)},
        )
        for one in series
    }
    return anchor, tuple(named_by_id[series_id] for series_id in left_out)


def admitted_left_out(
    *, anchor: RollingAnchor, select: Mapping[str, object]
) -> tuple[NamedSeries, ...]:
    return tuple(
        NamedSeries(label=one.label, coordinates=one.coordinates)
        for one in _admitted(anchor=anchor, select=select)
    )


def _admitted(*, anchor: RollingAnchor, select: Mapping[str, object]) -> tuple[LeftOutSeries, ...]:
    named = {
        name: cast("list[object]", value) if isinstance(value, list) else [value]
        for name, value in select.items()
    }
    return tuple(
        one
        for one in anchor.left_out or ()
        if all(
            one.coordinates[name] in values
            for name, values in named.items()
            if name in one.coordinates
        )
    )


def without_absent_values(
    *,
    resolved_frame: ResolvedFrame,
    selectors: Sequence[Mapping[str, object]],
    select: Mapping[str, object],
    stored_select: StoredSelect | None = None,
) -> tuple[list[Mapping[str, object]], tuple[NamedSeries, ...]]:
    """`selectors` without the bound values the frame has no row for, and the values dropped.

    A binding with none of its values, or whose dimension the frame lacks, is kept so that
    `resolve_selectors` refuses it.
    """
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    dimensions = dimension_columns(columns=columns)
    anchor = resolved_frame.anchor
    named = _admitted(anchor=anchor, select=select) if anchor is not None else ()
    absent: dict[str, str] = {}
    kept_selectors: list[Mapping[str, object]] = []
    for selector in selectors:
        bindings: list[Mapping[str, object]] = []
        for binding in cast("Sequence[Mapping[str, object]]", selector.get("bindings", ())):
            name = str(binding["dimension"])
            values = cast("Sequence[str]", binding["values"])
            if name in dimensions:
                bound, dropped = _bound_values(
                    name=name,
                    values=values,
                    held=_held_values(resolved_frame=resolved_frame, name=name),
                    scalar=not isinstance(select.get(name), list),
                    stored_select=stored_select,
                    by_label=resolved_frame.codes_by_label.get(name, {}),
                )
                for value in dropped:
                    if not any(one.coordinates.get(name) == value for one in named):
                        absent.setdefault(value, name)
                if bound != values:
                    binding = {**binding, "values": bound}
            bindings.append(binding)
        kept_selectors.append({**selector, "bindings": bindings} if bindings else selector)
    labels = resolved_frame.labels
    if absent and stored_select is not None and (stored_frame := stored_select.load_frame()):
        # A value rule 2 names may be one only the stored frame labels.
        labels = {**stored_frame.labels, **labels}
    return kept_selectors, tuple(
        NamedSeries(label=labels.get(value, value), coordinates={name: value})
        for value, name in absent.items()
    )


def _coded(
    values: Sequence[str], *, held: Mapping[object, None], by_label: Mapping[str, str]
) -> list[str]:
    coded: list[str] = []
    for value in values:
        code = by_label.get(value) if value not in held else None
        coded.append(code if code is not None and code in held else value)
    return coded


def _bound_values(
    *,
    name: str,
    values: Sequence[str],
    held: Mapping[object, None],
    scalar: bool,
    stored_select: StoredSelect | None,
    by_label: Mapping[str, str],
) -> tuple[Sequence[str], list[str]]:
    if stored_select is not None:
        coded = _coded(values, held=held, by_label=by_label)
        values = values if coded == list(values) else coded
    present = [value for value in values if value in held]
    if len(present) == len(values):
        return values, []
    if stored_select is not None:
        if scalar or name in facet_dimension_names():
            follows = not present and len(held) == 1
            return (cast("list[str]", list(held)), []) if follows else (values, [])
        stored_frame = stored_select.load_frame()
        stored_held = _coded(
            cast(
                "list[str]",
                list(_held_values(resolved_frame=stored_frame, name=name))
                if stored_frame is not None
                else [],
            ),
            held=held,
            by_label=by_label,
        )
        if stored_held and set(stored_held) <= set(values):
            widened = [*present, *(cast(str, value) for value in held if value not in present)]
            return widened, [value for value in stored_held if value not in held]
    if not present:
        return values, []
    return present, [value for value in values if value not in held]


def _held_values(*, resolved_frame: ResolvedFrame, name: str) -> dict[object, None]:
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    if name not in columns:
        return {}
    index = columns.index(name)
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    return dict.fromkeys(hashable_cell(row[index]) for row in rows if row[index] is not None)
