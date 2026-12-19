"""Resolves an intent's relative periods to period labels on the frame it is drawn on.

A relative period is `{anchor: "latest", offset: n}` in `window.start`, `window.end`, or an
item of a stat card's `change.basis`. `resolve_rolling` finds the period "latest" names and
returns the intent with every relative period replaced by its label, so window completion,
binding, and the builders read labels alone. The stored intent keeps the relative form, and
each write or render resolves it again on the frame it draws.

"latest" is `ResolvedFrame.anchor.period` when the frame includes an anchor. Otherwise it is
`dfo_frame_grammar.latest_anchor` over one population, the component's selected observation group, each
with the periods of its rows without a status: the newest period present for at least half
of the population. On a frame that keeps a selection in each period (`dfo_data_tools.assembler.intents.bind.selects_per_period`),
where an observation group has no row in the periods it was not chosen in, "latest" is the newest
period present for any selected observation group, and no observation group is named as left out at it. A select value
the frame has no row for is dropped from a rolling selection and named, where a selection
of fixed periods refuses it.

A frame anchor's left-out observation groups are named only when the select admits them
(`admitted_left_out`). A stored revision rendered on another frame binds its select by
`StoredSelect`'s rules, whether or not its intent states a relative period.

Every refusal is a `RollingPeriodInvalid`, a `BindingInvalid` whose `code` names the cause.

`period_mode` says whether the periods a stored revision draws stay put when its card is
drawn on newer data (`"fixed"`) or can move with it (`"rolling"`). `period_fields` adds the
window the card draws, its grain, and for a card whose window is the latest N periods, N.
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
    """A relative period this frame cannot resolve, refused as `binding_invalid` at
    `/window` or `/change/basis`.

    `code` is `rolling_anchor_unresolved` or `rolling_grain_unsupported`
    (`dfo_frame_grammar.RollingError.code`), `invalid_time_period`
    (`dfo_frame_grammar.FrameError.category`), or one of `ROLLING_WINDOW_SIDE_OMITTED`,
    `ROLLING_WINDOW_INVERTED`, `ROLLING_SPAN_FRAME`, and `ROLLING_ANCHOR_UNHELD`, which
    `dfo_data_tools.assembler.pipeline.candidate` raises for a bar chart none of whose observation group has a value
    at its relative `window.end`. `ROLLING_WINDOW_INVERTED` also refuses an absolute window
    stating both sides that starts after it ends (`check_window_order`)."""

    def __init__(self, *, code: str, pointer: str, detail: str) -> None:
        super().__init__(
            pointer=pointer, dimension="", legal_values=(), truncated=False, detail=detail
        )
        self.code = code


def check_window_order(*, start: str, end: str) -> None:
    """Refuses an absolute window stating both sides whose `start` begins after its `end` ends, as
    `RollingPeriodInvalid` `ROLLING_WINDOW_INVERTED` at `/window`, the code a relative window
    resolving so takes. Bounds at two grains, or that are not periods, pass: the window's
    period count refuses them.

    Raises:
        RollingPeriodInvalid: the window starts after it ends.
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
    """Refuses a stat card's change basis, its periods resolved to labels, that the frame's
    shape cannot have, as `BindingInvalid` at `/change/basis`: a period that is no period
    label, one at another grain than the frame's, a span other than the frame's span,
    or one beginning before the frame's first period or ending after its last. A period
    inside the frame's coverage at its grain passes whether or not it has a value, which
    the card leaves its change out over (`dfo_data_tools.assembler.mint.builders`), and `period_mode`
    reports a card that leaves its change out `"rolling"`.

    Raises:
        BindingInvalid: a basis period the frame's shape cannot have.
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
    """An intent's relative periods resolved on one frame.

    `intent` is the merged intent with each relative period replaced by its label.
    `selectors` are the intent's selectors without the values in `absent`. `anchor` is the
    period "latest" names. `left_out` names the observation group with no row at `anchor` that the
    select admits, in the component's observation group order, and `absent` the select values the frame
    has no row for, each by its dimension and value. `window_end_relative` says the intent's
    `window.end` was relative."""

    intent: Mapping[str, object]
    selectors: Sequence[Mapping[str, object]]
    anchor: str
    left_out: tuple[NamedSeries, ...]
    absent: tuple[NamedSeries, ...]
    window_end_relative: bool


@dataclass(frozen=True)
class StoredSelect:
    """How a stored revision's `select` binds a frame other than the one it was written on.

    A bound value the frame does not have that is the label of one code dcid the frame has
    for `D` (`ResolvedFrame.codes_by_label`) first reads as that dcid, so a revision written
    on a frame whose `stat_var_<code_system>` cells contained labels binds a frame whose cells have
    dcids. A label two codes of the code system include reads as itself. Each binding of a
    dimension `D` then binds the frame by the first rule that applies:

    1. The frame has every value: the binding is kept.
    2. A list binding on a dimension other than a facet whose values included every value the
       stored frame has for `D` binds every value the frame has for `D`. The stored
       frame's values the frame lacks are named.
    3. Any other list binding on a dimension other than a facet drops the values the frame
       has no row for, which are named.
    4. A scalar binding, or a binding on a facet, binds the frame's one value for `D` when it
       has none of the binding's values and exactly one value for `D`.

    A binding no rule rebinds is kept, so `resolve_selectors` refuses it as it refuses any
    selection. `load_frame` returns the frame the revision was written on, or `None` when it
    cannot be loaded: a `FrameUnavailable` whose reason is not transient
    (`dfo_data_tools.assembler.core.ports.TRANSIENT_FRAME_REASONS`), `expired`, `ops_unsupported` and
    `recipe_pending` included. Then rule 2 never applies. A transient reason, `io` or `busy`,
    is raised, keeping its wait. It is called only when a binding misses a value."""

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
    """Resolve the relative periods in `intent` against `resolved_frame`.

    Returns `None` when `intent` has no relative period. `stored_select` is set for a
    render of a stored revision, and the select binds by its rules. Where the periods count
    from the selected observation group, those observation groups are limited to `limit`, the limit the write
    enforces, with `offer` ending the refusal (`resolve_selectors`).

    Raises:
        RollingPeriodInvalid: a window states one side as relative and omits the other, the
            frame's rows share one span, no period is the anchor, the periods have no single
            supported grain, a day-grain period is asked to move, a period is malformed or
            moves outside the years `0000` to `9999`, or the resolved window starts after
            it ends.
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
    """Whether the span of periods a revision draws stays put on newer data, read from its
    stored `intent` and the `component` it minted (`resolved_payload.component`).

    A stat card with a `change` draws the change's two periods, so it is `"rolling"` when its
    `change.basis` has a relative period and `"fixed"` otherwise, whatever its window. One
    that leaves its change out draws its headline period alone and is `"rolling"`, since data
    filling or revising either basis period can draw the change and widen the span. Any
    other card is `"rolling"` when its `window` has a relative period, since each render
    resolves it again on the frame it draws, and when it has no window or its window omits a
    side, since the omitted side runs to the edge of the frame's coverage
    (`dfo_data_tools.assembler.mint.builders.complete_window`). A card that draws one period it chooses
    inside a stated window, a stat card without a change at its latest observed point and an
    entity-mode bar chart at the latest period available for every observation group, is `"fixed"` when that
    period is the window's end, which caps it, and `"rolling"` otherwise. Any other card draws
    every point the frame has in its window, so it is `"rolling"` when the last period any
    observation group draws with a value is earlier than its stated `window.end`, since newer data fills
    the periods in between, and `"fixed"` otherwise. A `note_narration` or `source_card` draws
    no period and is `"fixed"`.

    The mode describes the span alone. Newer data can change values or which observation group appear
    without moving the span: a lagging observation group filling in years inside it, or an `order` with
    no `period` ranking observation group at the latest period under an observation group cap. `period_mode` reports
    neither.

    A derived (`ops_`) frame's rolling anchor sets "latest" for the intent's relative periods
    alone, so a card on one is classified by the same rules."""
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
    """`period_mode` of the stored `intent` and the minted `component`, with the window the
    card draws, its grain, and the count of a window of the latest periods.

    `period_start` and `period_end` are the card's resolved window, period labels in the
    frame's grain (`_card_window`). `period_grain` is the grain both share
    (`dfo_frame_grammar.TimeGrain`). All three are `None` for a card that draws no period, a
    note or a source card, and `period_grain` is also `None` when the sides differ in grain.

    `latest_periods` is set when the stored `window` states both sides as relative periods
    with the end at offset 0 and the card draws every period of it: `1 - start.offset`, since
    offsets count periods of the frame's grain. A line chart, a period-mode bar chart and
    a table draw every period once they have a value. A card that picks one period from the
    data, a stat card or an entity-mode bar chart, draws every period only of a window from
    offset 0 to 0, which is then `1`. A table's window is its first and last row period,
    which a per-period selection or a day grain can leave short of the resolved window, so a
    table states the count only when its rows span exactly that many periods (`_spans`). It
    is `None` for any other card, including a window with a literal or omitted side, no
    window, a table whose rows span fewer periods, and a card that picks one period of a
    wider window."""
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
    """The first and last period of the window `component` draws, else `None`.

    A line chart states it as `x_axis.window` and a period-mode bar chart as
    `category_axis.window`, each the intent's window resolved and completed from the frame's
    coverage (`dfo_data_tools.assembler.mint.builders.complete_window`). An entity-mode bar chart draws its
    `category_axis.period`, and a stat card its `period`, or the earlier and later of its
    `change.basis` periods when it draws a change. A stat card that leaves out the change its
    intent asks for draws its headline `period` alone. A table's rows cover every period of
    its window for each observation group, a missing one
    under a status (`dfo_data_tools.assembler.intents.bind.bind_series`), so its first and last row periods are the
    window's sides."""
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
    """Whether `window` runs over exactly `count` periods of its grain. A grain whose periods
    cannot move, the day, spans none."""
    if window is None:
        return False
    try:
        return shift_period(window[1], 1 - count) == window[0]
    except (RollingError, FrameError):
        return False


def _sides(window: object) -> tuple[str, str] | None:
    """A `{start, end}` window's two labels, else `None`."""
    if not isinstance(window, Mapping):
        return None
    start = cast("Mapping[str, object]", window).get("start")
    end = cast("Mapping[str, object]", window).get("end")
    return (start, end) if isinstance(start, str) and isinstance(end, str) else None


def _shared_grain(window: tuple[str, str]) -> TimeGrain | None:
    """The grain both sides of `window` share, else `None`, as for a label the frame grammar
    cannot read."""
    try:
        grains = {parse_time_period(side).grain for side in window}
    except FrameError:
        return None
    return grains.pop() if len(grains) == 1 else None


def _latest_count(
    *, intent: Mapping[str, object], member: object, component: Mapping[str, object]
) -> int | None:
    """How many of the latest periods a card draws every period of, else `None`."""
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
    """Whether the card draws one period it picks from the data inside its window, and that
    period: a stat card's `period`, an entity-mode bar chart's `category_axis.period`."""
    if member == "stat_card":
        return True, component.get("period")
    if member == "bar_chart":
        axis = component.get("category_axis")
        if isinstance(axis, Mapping) and axis.get("mode") == "entity":
            return True, axis.get("period")
    return False, None


def _drawn_end(*, component: Mapping[str, object]) -> str | None:
    """The last period with a value that `component` draws, in a line chart's or bar
    chart's `series[].points` or a table's `rows`, or `None` when it draws none. A frame's
    period labels share one grain, so they order as strings."""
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
    """Whether `period` is a relative period. The intent schema admits a period as a label
    string or a `relative_period` object."""
    return isinstance(period, Mapping)


def _resolved_period(period: object, *, anchor: str, pointer: str) -> str:
    """`period` as a label: `anchor` moved by a relative period's offset, or the label an
    intent states."""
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
    """Use the recorded anchor or choose one from the selection, and name groups without data at it."""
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
        # an observation group without a row in a period was not chosen there, so "latest" is the newest
        # period present for any selected observation group, and no observation group is left out at it.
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
    """The observation group of `anchor.left_out` that `select` admits, in their order.

    An entry is left unnamed when its coordinates have a value for a dimension `select`
    binds and the binding does not name that value."""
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
    """`selectors`, normalised from `select`, without the bound values the frame has no
    row for, and those values the frame anchor's left-out observation group that `select` admits do not
    already name, each by its label, dimension and value.

    A binding keeps its values when the frame has none of them or lacks its dimension, so
    `resolve_selectors` refuses it as it refuses any selection. With `stored_select` each
    binding binds by its rules instead."""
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
    """`values` with each one `held` lacks read as the code dcid `by_label` maps it to, when
    `held` has that dcid (`StoredSelect`)."""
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
    """The values a binding of `name` binds on a frame with `held` for it, and the values
    it drops. `scalar` says `select` binds `name` to one value. `by_label` is the frame's
    `ResolvedFrame.codes_by_label` for `name`.
    `StoredSelect` states the rules a render binds by."""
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
    """The distinct values other than null the frame has for dimension `name`, as keys in
    row order, or none when the frame lacks the dimension."""
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    if name not in columns:
        return {}
    index = columns.index(name)
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    return dict.fromkeys(hashable_cell(row[index]) for row in rows if row[index] is not None)
