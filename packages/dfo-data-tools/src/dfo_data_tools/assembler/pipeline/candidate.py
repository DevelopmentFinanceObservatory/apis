"""Validates intent, resolves frames and observation group, then builds candidates for writes.

`note_narration` skips frame resolution. `source_card` reads frame metadata
without selecting observation group. A frame whose rows share one span has one period, so
a line chart over it refuses `binding_invalid` at `/type` before its window is
read, and a bar chart whose select resolves to one observation group refuses the same way
after resolution. Both read the selected observation group and name the kinds that show a
span: a table, a stat card, and an entity-mode bar chart with a select that
resolves several observation groups, which a frame with nothing to compare leaves out.

A write that creates a line chart, or revises one's select, refuses `MAX_LINE_CHART_SERIES` when
its select lists more distinct values than `CatalogueRelease.line_chart_max_series`, the
`maxItems` of its schema's select array, or resolves to more observation group than that. A revision's
select changes when it differs from the stored one in canonical form
(`canonical_select`), so a scalar restated as a one-value list is a change. A revision that keeps
the stored select, and a render, draw a line chart stored over that cap as written.

A candidate built with a `DescribedRevision` includes the card revision's description when its
frame's version has a description record (`dfo_data_tools.assembler.mint.card_description.with_card_description`).

An intent's relative periods are resolved on the frame by `dfo_data_tools.assembler.intents.rolling` before the
window is completed, and the component is built from the resolved periods. The candidate's
`stored_intent` keeps the relative form. A bar chart that compares entities up to a relative
`window.end` draws the observation group with a value at that period and leaves the others out. The
observation group a rolling component leaves out are named in one `coverage_gap` warning, first in
`provenance.warnings`, or on a card with a description in its first caveat.

A render of a stored revision binds its select on the target frame by
`dfo_data_tools.assembler.intents.rolling.StoredSelect`'s rules, whatever its intent states. On a frame with an
anchor the warning names the anchor's left-out observation group the select admits, then the select
values the frame has no row for. Without an anchor or a relative period it names those
values at the window's end. Any component names only the anchor's left-out observation group its
select admits (`dfo_data_tools.assembler.intents.rolling.admitted_left_out`)."""

from __future__ import annotations

import dataclasses
import datetime
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import jsonschema
from dfo_frame_grammar import UNIT_COLUMN, count_periods

from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.catalogue.limits import (
    COMPONENT_SERIES_LIMIT,
    MAX_ENVELOPE_BYTES,
    Limit,
    line_chart_limit,
    points_per_series_limit,
    table_rows_limit,
)
from dfo_data_tools.assembler.core.errors import (
    AssemblerRefusal,
    BindingInvalid,
    ConstraintViolation,
    ReleaseMismatch,
    ResourceExhausted,
    SchemaInvalid,
    escape_pointer_segment,
    pointer_from_path,
)
from dfo_data_tools.assembler.core.frame_view import (
    dimension_columns,
    facet_dimension_names,
    hashable_cell,
)
from dfo_data_tools.assembler.core.merge import merge_intent
from dfo_data_tools.assembler.core.ports import (
    FrameRef,
    FrameStore,
    NamedSeries,
    ResolvedFrame,
    RevisionRecord,
)
from dfo_data_tools.assembler.core.select import (
    canonical_select,
    check_select_nonempty,
    check_single_arrayed_dimension,
    has_arrayed_dimension,
    normalize_select,
)
from dfo_data_tools.assembler.intents.bind import (
    BoundSeries,
    bind_all,
    count_selected_points,
    frame_periods,
    selects_per_period,
    without_unselected_points,
)
from dfo_data_tools.assembler.intents.order import order_series
from dfo_data_tools.assembler.intents.resolve import (
    ResolvedSeries,
    check_window,
    resolve_selectors,
    series_limit_exhausted,
)
from dfo_data_tools.assembler.intents.rolling import (
    ROLLING_ANCHOR_UNHELD,
    ResolvedRolling,
    RollingPeriodInvalid,
    StoredSelect,
    admitted_left_out,
    check_change_basis,
    check_window_order,
    resolve_rolling,
    without_absent_values,
)
from dfo_data_tools.assembler.mint.builders import (
    complete_window,
    default_window,
)
from dfo_data_tools.assembler.mint.card_description import (
    DescribedRevision,
    with_card_description,
)
from dfo_data_tools.assembler.mint.dispatch import (
    MintedComponent,
    mint_component,
)
from dfo_data_tools.assembler.mint.provenance import (
    LeftOut,
    with_change_left_out_warning,
    with_left_out_warning,
)

# The component types that show a span frame's one period, with the label each offers.
_SPAN_COMPONENT_LABELS: Mapping[str, str] = {
    "bar_chart": "bar_chart listing the entities to compare in select",
    "table": "table",
    "stat_card": "stat_card",
}


@dataclass(frozen=True)
class _Candidate:
    """Validated write candidate, built before the transaction and rebuilt against its current
    revision if it moved. `drawn_intent` is `stored_intent` with its relative periods resolved
    on the frame, the intent the component is minted from."""

    stored_intent: Mapping[str, object]
    drawn_intent: Mapping[str, object]
    member: str
    resolved_frame: ResolvedFrame | None
    series: tuple[ResolvedSeries, ...]
    bound_series: tuple[BoundSeries, ...]
    minted: MintedComponent


def build_candidate(
    *,
    patch: Mapping[str, object],
    current: RevisionRecord | None,
    is_create: bool,
    release: CatalogueRelease,
    frame_store: FrameStore,
    clock: Callable[[], datetime.datetime],
    resolved_frame: ResolvedFrame | None = None,
    load_stored_frame: Callable[[], ResolvedFrame | None] | None = None,
    described: DescribedRevision | None = None,
    stored_selection: bool = False,
) -> _Candidate:
    """`load_stored_frame` is set for a render of `current` on `resolved_frame`: it returns
    the frame `current` was written on, `None` for a `FrameUnavailable` whose reason is not
    transient (`dfo_data_tools.assembler.core.ports.TRANSIENT_FRAME_REASONS`), and raises a transient one, and the
    select binds by `StoredSelect`'s rules. `described` names the revision the candidate's
    description describes. Without it the candidate includes none."""
    if is_create:
        member = _resolve_type(intent=patch, release=release)
        _validate_intent(
            schema=release.write_schemas_tolerant[member],
            intent=patch,
            release=release,
            member=member,
        )
        merged = dict(patch)
    else:
        assert current is not None  # guaranteed by write_component before this is called
        member = cast(str, current.stored_intent["type"])
        _validate_intent(
            schema=release.write_schemas_tolerant[member],
            intent=patch,
            release=release,
            member=member,
        )
        merged = merge_intent(current=current.stored_intent, patch=patch)
    _validate_intent(
        schema=release.write_schemas[member], intent=merged, release=release, member=member
    )
    if "select" in merged:
        # The stored intent and the component it draws do not depend on the order a caller
        # listed a dimension's values in.
        merged["select"] = canonical_select(select=cast("Mapping[str, object]", merged["select"]))
    held_to_line_chart_cap = (
        not stored_selection
        and member == "line_chart"
        and (current is None or merged["select"] != _stored_select(current=current))
    )
    if held_to_line_chart_cap:
        _refuse_line_chart_list_past_cap(
            select=cast("Mapping[str, object]", merged["select"]), limit=line_chart_limit(release)
        )

    if member == "note_narration":
        # The write-side grammar names only {type, text} for this member --
        # no frame_ref -- so no frame resolution, select/window gate, or
        # observation group binding ever runs for it.
        return _finish_candidate(
            member=member,
            merged_intent=merged,
            resolved_frame=None,
            series=(),
            bound_series=(),
            release=release,
            clock=clock,
            described=described,
        )

    if resolved_frame is None:
        frame_ref = FrameRef(**cast("Mapping[str, str]", merged["frame_ref"]))
        # An `ops_`/`ocv_` pair with no version row is minted but unpublished.
        # `LiveFrameStore` raises `FrameUnavailable(reason="ops_unsupported")`.
        resolved_frame = frame_store.load(frame_ref=frame_ref)

    if member == "source_card":
        # The write-side grammar names only {type, frame_ref}. Read the frame's
        # provenance metadata and skip select, window and observation group resolution.
        return _finish_candidate(
            member=member,
            merged_intent=merged,
            resolved_frame=resolved_frame,
            series=(),
            bound_series=(),
            release=release,
            clock=clock,
            described=described,
        )

    select = cast("Mapping[str, object]", merged["select"])
    check_select_nonempty(select=select, view=resolved_frame.structural_view)
    if member in ("line_chart", "bar_chart"):
        # Tables use the cross-product of every arrayed dimension.
        check_single_arrayed_dimension(select=select)
    selectors = normalize_select(select=select)
    series_limit = line_chart_limit(release) if held_to_line_chart_cap else COMPONENT_SERIES_LIMIT
    if member == "line_chart" and resolved_frame.structural_view.span is not None:
        # The refusal reads the selected observation group, before the window, which a span frame's
        # line chart never reaches.
        _refuse_span_frame(
            resolved_frame=resolved_frame,
            drawn="line_chart",
            select=select,
            # A span frame's line chart never draws, so no line-chart cap is named, and a
            # select resolving past 24 observation group names the bar chart's limit the span refusal
            # points to.
            series=resolve_selectors(
                resolved_frame=resolved_frame, selectors=selectors, window=None
            ),
        )
    # The component is drawn from `drawn`, the merged intent with its relative periods
    # resolved on this frame. `merged` is stored as written.
    stored_select = (
        StoredSelect(load_frame=load_stored_frame) if load_stored_frame is not None else None
    )
    stated_selectors = selectors

    def rolling_offer(resolved: tuple[ResolvedSeries, ...]) -> str:
        """The line chart's offer for the observation group its relative periods resolve over, drawn
        for each other type as that type's write resolves those periods. A write limited to
        the line chart's cap creates the chart or changes its select, so it is no render."""
        if len(resolved) > COMPONENT_SERIES_LIMIT.cap:
            return ""
        try:
            other = resolve_rolling(
                intent=merged, resolved_frame=resolved_frame, selectors=stated_selectors
            )
        except AssemblerRefusal:
            return ""
        other_drawn = other.intent if other is not None else merged
        other_window = cast("Mapping[str, object] | None", other_drawn.get("window"))
        if other_window is not None:
            other_window = complete_window(window=other_window, resolved_frame=resolved_frame)
        try:
            # The other type's write refuses a window with no observation for any of
            # the observation group, so it is offered only where its window has one.
            check_window(resolved_frame=resolved_frame, series=resolved, window=other_window)
        except BindingInvalid:
            return ""

        def other_draw(
            *,
            as_member: str,
            intent: Mapping[str, object],
            stored_intent: Mapping[str, object],
            described: DescribedRevision | None,
            series: tuple[ResolvedSeries, ...],
        ) -> _Candidate:
            return _draw(
                member=as_member,
                drawn=intent,
                stored_intent=stored_intent,
                resolved_frame=resolved_frame,
                series=series,
                window=other_window,
                rolling=other,
                rendered_names=(),
                is_render=False,
                release=release,
                clock=clock,
                described=described,
            )

        return _line_chart_offer(drawn=other_drawn, series=resolved, draw=other_draw)

    # A line chart's write limited to its cap refuses at that cap wherever its observation groups are
    # first resolved, here when its relative periods count from them, offering the types
    # that draw the same select (`_line_chart_offer`). Any other write is limited to
    # `MAX_SERIES_PER_COMPONENT`.
    rolling = resolve_rolling(
        intent=merged,
        resolved_frame=resolved_frame,
        selectors=selectors,
        stored_select=stored_select,
        limit=series_limit,
        offer=rolling_offer if held_to_line_chart_cap else None,
    )
    drawn: Mapping[str, object] = merged
    # The observation group a render names when its intent states no relative period.
    rendered_names: tuple[NamedSeries, ...] = ()
    if rolling is not None:
        drawn, selectors = rolling.intent, list(rolling.selectors)
    elif stored_select is not None:
        selectors, absent = without_absent_values(
            resolved_frame=resolved_frame,
            selectors=selectors,
            select=select,
            stored_select=stored_select,
        )
        anchor = resolved_frame.anchor
        left_out_names = (
            admitted_left_out(anchor=anchor, select=select) if anchor is not None else ()
        )
        rendered_names = _one_per_label((*left_out_names, *absent))
    window = cast("Mapping[str, object] | None", drawn.get("window"))
    if window is not None:
        if {"start", "end"} <= window.keys():
            # A window stating one side runs to the frame's coverage on the other, so one
            # stated past the coverage has no observation (`resolve_selectors`), and is no
            # window the caller stated inverted.
            check_window_order(start=str(window["start"]), end=str(window["end"]))
        window = complete_window(window=window, resolved_frame=resolved_frame)

    def draw(
        *,
        as_member: str,
        intent: Mapping[str, object],
        stored_intent: Mapping[str, object],
        described: DescribedRevision | None,
        series: tuple[ResolvedSeries, ...],
    ) -> _Candidate:
        return _draw(
            member=as_member,
            drawn=intent,
            stored_intent=stored_intent,
            resolved_frame=resolved_frame,
            series=series,
            window=window,
            rolling=rolling,
            rendered_names=rendered_names,
            is_render=stored_select is not None,
            release=release,
            clock=clock,
            described=described,
        )

    series = resolve_selectors(
        resolved_frame=resolved_frame,
        selectors=selectors,
        window=window,
        limit=series_limit,
        offer=(
            (lambda resolved: _line_chart_offer(drawn=drawn, series=resolved, draw=draw))
            if held_to_line_chart_cap
            else None
        ),
    )
    return draw(
        as_member=member, intent=drawn, stored_intent=merged, described=described, series=series
    )


def _draw(
    *,
    member: str,
    drawn: Mapping[str, object],
    stored_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: tuple[ResolvedSeries, ...],
    window: Mapping[str, object] | None,
    rolling: ResolvedRolling | None,
    rendered_names: tuple[NamedSeries, ...],
    is_render: bool,
    release: CatalogueRelease,
    clock: Callable[[], datetime.datetime],
    described: DescribedRevision | None,
) -> _Candidate:
    """Draws `member` from `series`, resolved on `resolved_frame` over `window` (completed,
    or `None` for the frame's default), and checks it: a bar chart's period mode, a stat
    card's one observation group and its change basis (`check_change_basis`), the window's points, a
    table's rows, the observation group a rolling intent or a render leaves out, the observation group's order
    (`dfo_data_tools.assembler.intents.order`; a render never refuses on it, `is_render`), then minting, the
    release's constraints and the envelope size (`_finish_candidate`). `drawn` is the intent
    with its relative periods resolved and `stored_intent` the one the candidate stores. A
    write draws its member, and a line chart's refusal draws others to find which would
    draw its select (`_other_types_drawing`)."""
    select = cast("Mapping[str, object]", drawn["select"])
    if member == "bar_chart":
        _check_period_bar_chart(select=select, resolved_frame=resolved_frame, series=series)

    if member == "stat_card" and len(series) != 1:
        raise BindingInvalid(
            pointer="/select",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=f"a stat_card names exactly one series; this selection resolves to {len(series)}",
        )
    change = cast("Mapping[str, object] | None", drawn.get("change"))
    if member == "stat_card" and change is not None:
        check_change_basis(
            basis=cast("Sequence[str]", change["basis"]), resolved_frame=resolved_frame
        )

    effective_window, period_count = window_periods(resolved_frame=resolved_frame, window=window)
    _check_points(period_count=period_count, limit=points_per_series_limit(release))
    # A table over a frame keeping a selection in each period lists only the points the
    # selection kept (`without_unselected_points`), counted before a single row is built.
    # Any other table lists one row per (resolved coordinate, period in the window).
    selected = member == "table" and selects_per_period(resolved_frame=resolved_frame)
    if member == "table":
        _check_table_rows(
            resolved_frame=resolved_frame,
            series=series,
            window=effective_window,
            period_count=period_count,
            limit=table_rows_limit(release),
        )
    bound = bind_all(resolved_frame=resolved_frame, series=series, window=effective_window)
    if selected:
        # `resolve_selectors` refuses a window no selected observation group has a row in, and a
        # observation group keeps every point it has a row at, so at least one observation group remains.
        series, bound = without_unselected_points(
            resolved_frame=resolved_frame, series=series, bound_series=bound
        )

    left_out: LeftOut | None = None
    if rolling is not None:
        series, bound, left_out = _leave_out(
            rolling=rolling,
            series=series,
            bound_series=bound,
            entity_period=(
                str(effective_window["end"])
                if member == "bar_chart"
                and rolling.window_end_relative
                and (has_arrayed_dimension(select=select) or len(series) > 1)
                else None
            ),
        )
    elif rendered_names:
        anchor = resolved_frame.anchor
        left_out = LeftOut(
            period=anchor.period if anchor is not None else str(effective_window["end"]),
            series=rendered_names,
        )

    series, bound = order_series(
        member=member,
        intent=drawn,
        series=series,
        bound_series=bound,
        refuses=not is_render,
        relative_period=rolling is not None,
    )
    return _finish_candidate(
        member=member,
        merged_intent=drawn,
        stored_intent=stored_intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound,
        release=release,
        clock=clock,
        left_out=left_out,
        described=described,
    )


def _leave_out(
    *,
    rolling: ResolvedRolling,
    series: tuple[ResolvedSeries, ...],
    bound_series: tuple[BoundSeries, ...],
    entity_period: str | None,
) -> tuple[tuple[ResolvedSeries, ...], tuple[BoundSeries, ...], LeftOut | None]:
    """The observation group a rolling component draws, and the ones it leaves out.

    `entity_period` is the period an entity-mode bar chart with a relative `window.end`
    draws its bars at, and `None` for any other component. Such a chart keeps the observation group
    with a value at that period, so the latest period they share is that period, and the
    rest are named. Any other component keeps every observation group and names those with no row at
    the anchor. Select values the frame has no row for are named in both cases."""
    period = entity_period or rolling.anchor
    names = list(rolling.left_out) if period == rolling.anchor else []
    if entity_period is not None:
        holds = [
            any(point["period"] == entity_period and "value" in point for point in one.points)
            for one in bound_series
        ]
        names.extend(
            NamedSeries(
                label=bound.label,
                coordinates={
                    name: value for name, value in resolved.coordinates if isinstance(value, str)
                },
            )
            for resolved, bound, held in zip(series, bound_series, holds, strict=True)
            if not held
        )
        series = tuple(one for one, held in zip(series, holds, strict=True) if held)
        bound_series = tuple(one for one, held in zip(bound_series, holds, strict=True) if held)
        if not bound_series:
            raise RollingPeriodInvalid(
                code=ROLLING_ANCHOR_UNHELD,
                pointer="/window",
                detail=f"no selected series holds a value at {entity_period}, the window's end",
            )
    names.extend(rolling.absent)
    unique = _one_per_label(names)
    return series, bound_series, LeftOut(period=period, series=unique) if unique else None


def _one_per_label(named: Sequence[NamedSeries]) -> tuple[NamedSeries, ...]:
    """`named` with the first observation group of each display label, in order."""
    first: dict[str, NamedSeries] = {}
    for one in named:
        first.setdefault(one.label, one)
    return tuple(first.values())


def _refuse_span_frame(
    *,
    resolved_frame: ResolvedFrame,
    drawn: str,
    select: Mapping[str, object],
    series: Sequence[ResolvedSeries],
) -> None:
    """Refuses `binding_invalid` when `drawn`, a kind that plots periods along an axis,
    binds a frame whose rows share one span.

    The text names a bar chart only as a call that draws bars. When the selected `series`
    vary on exactly one unselected dimension other than a facet, a bar chart with the same
    select draws one bar per value of it. When select resolves to one observation group, the text
    names the select that lists the values of one dimension the frame has with the other
    bindings (`_comparable_values`). With nothing to compare, it offers a table and a stat
    card alone."""
    span = resolved_frame.structural_view.span
    if span is None:
        return
    if len(series) > 1:
        varying = _varying_dimensions(series=series, select=select)
        bar_chart = (
            f"a bar_chart, which with this select draws one bar per {varying[0]!r} value"
            if len(varying) == 1
            else "a bar_chart that lists the entities to compare in select"
        )
    elif (
        comparable := _comparable_values(
            resolved_frame=resolved_frame, select=select, one=series[0]
        )
    ) is not None:
        dimension, values = comparable
        listed = json.dumps({**select, dimension: list(values)}, ensure_ascii=False)
        bar_chart = f"a bar_chart that lists the {dimension!r} values to compare, select {listed}"
    else:
        bar_chart = None
    labels = (
        _SPAN_COMPONENT_LABELS
        if bar_chart is not None
        else {name: label for name, label in _SPAN_COMPONENT_LABELS.items() if name != "bar_chart"}
    )
    shown = f"{bar_chart}, a table, or a stat_card" if bar_chart else "a table or a stat_card"
    raise BindingInvalid(
        pointer="/type",
        dimension="type",
        legal_values=tuple(labels),
        truncated=False,
        detail=(
            f"every row of this frame covers the one period {span!r}, and a {drawn} needs "
            f"a run of periods to draw; show it as {shown}"
        ),
        labels=labels,
    )


def _varying_dimensions(
    *, series: Sequence[ResolvedSeries], select: Mapping[str, object]
) -> tuple[str, ...]:
    """Unselected dimensions other than a facet whose value differs across `series`, in
    coordinate order."""
    facets = facet_dimension_names()
    values_by_name: dict[str, set[object]] = {}
    for one in series:
        for name, value in one.coordinates:
            values_by_name.setdefault(name, set()).add(value)
    return tuple(
        name
        for name, values in values_by_name.items()
        if name not in select and name not in facets and len(values) > 1
    )


def _stored_select(*, current: RevisionRecord) -> dict[str, object] | None:
    """`current`'s stored select in canonical form (`canonical_select`), or `None` when it
    has none."""
    stored = current.stored_intent.get("select")
    if stored is None:
        return None
    return canonical_select(select=cast("Mapping[str, object]", stored))


def _check_period_bar_chart(
    *, select: Mapping[str, object], resolved_frame: ResolvedFrame, series: Sequence[ResolvedSeries]
) -> None:
    """Refuses a bar chart of one observation group on a span frame, which would draw its periods.
    Several observation groups draw one bar each by default (`dfo_data_tools.assembler.mint.builders`)."""
    if not has_arrayed_dimension(select=select) and len(series) == 1:
        _refuse_span_frame(
            resolved_frame=resolved_frame,
            drawn="period-mode bar_chart",
            select=select,
            series=series,
        )


def window_periods(
    *, resolved_frame: ResolvedFrame, window: Mapping[str, object] | None
) -> tuple[Mapping[str, object], int]:
    """The window a component draws (the frame's default when `window` is `None`) and the
    periods it spans at the frame's grain. A schema-valid window at the wrong grain, or one
    that leaves out a span frame's span, can pass lexical resolution and then fail
    `count_periods`, which refuses `binding_invalid`. A window stating both sides that starts
    after it ends is refused before this (`check_window_order`). Matching day-grain windows
    clamp invalid dates."""
    effective_window = window or default_window(resolved_frame=resolved_frame)
    grain = resolved_frame.structural_view.period_grain
    observed_periods = (
        frame_periods(resolved_frame=resolved_frame) if grain == "day" else frozenset()
    )
    try:
        period_count = count_periods(
            start=str(effective_window["start"]),
            end=str(effective_window["end"]),
            grain=grain,
            observed=observed_periods,
            span=resolved_frame.structural_view.span,
        )
    except ValueError as exc:
        raise BindingInvalid(
            pointer="/window",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=f"window start/end cannot bind this frame's {grain!r} periods: {exc}",
        ) from exc
    return effective_window, period_count


def _check_points(*, period_count: int, limit: Limit) -> None:
    """Refuses a window spanning more than `limit.cap` periods (`points_per_series_limit`)."""
    if period_count > limit.cap:
        raise ResourceExhausted(
            pointer="/window",
            limit_name=limit.name,
            detail=(
                f"window spans {period_count} periods at this frame's grain, over the "
                f"maximum of {limit.cap} points per series"
            ),
        )


def table_rows(
    *,
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    window: Mapping[str, object],
    period_count: int,
) -> int:
    """The rows a table of `series` over `window` lists, which `period_count` periods span. A
    table over a frame keeping a selection in each period counts the points the selection
    kept. Any other counts observation group times periods."""
    if selects_per_period(resolved_frame=resolved_frame):
        return count_selected_points(resolved_frame=resolved_frame, series=series, window=window)
    return len(series) * period_count


def _check_table_rows(
    *,
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    window: Mapping[str, object],
    period_count: int,
    limit: Limit,
) -> None:
    """Refuses a table of `series` over `period_count` periods past `limit.cap`
    (`table_rows_limit`), counting its rows as `table_rows` does. Its detail says how many
    observation group or periods fit."""
    cap = limit.cap
    row_count = table_rows(
        resolved_frame=resolved_frame, series=series, window=window, period_count=period_count
    )
    if row_count <= cap:
        return
    if selects_per_period(resolved_frame=resolved_frame):
        detail = (
            f"selection keeps {row_count} rows over {len(series)} series and {period_count} "
            f"periods, over the maximum of {cap}; bind fewer series or narrow the window"
        )
    else:
        detail = (
            f"selection resolves to {len(series)} series x {period_count} periods = "
            f"{row_count} rows, over the maximum of {cap}; bind the select to at "
            f"most {max(1, cap // period_count)} series over these periods, or "
            f"narrow the window to at most {max(1, cap // len(series))} periods"
        )
    raise ResourceExhausted(pointer="/select", limit_name=limit.name, detail=detail)


def _line_chart_offer(
    *, drawn: Mapping[str, object], series: tuple[ResolvedSeries, ...], draw: _Draw
) -> str:
    """The end of a line chart's observation group refusal (`resolve_selectors` at
    `line_chart_limit`): the chart types `_other_types_drawing` can write with the same
    select and resolved `series`. Return an empty string if none work.

    A listed array past the cap refuses before this (`_refuse_line_chart_list_past_cap`). The
    resolved observation groups also count towards the cap when select leaves a dimension unbound. A write is
    limited to the cap when it creates a line chart or changes its select. A revision that keeps
    the stored select, a title edit say, and a render of a stored revision are limited to
    `MAX_SERIES_PER_COMPONENT` alone, so a line chart stored over its cap renders and takes
    edits that leave its observation group alone."""
    drawing = _other_types_drawing(drawn=drawn, series=series, draw=draw)
    if not drawing:
        return ""
    drawn_by = "which draws" if len(drawing) == 1 else "either of which draws"
    return (
        f", or draw the same select as {' or as '.join(drawing)}, {drawn_by} all "
        f"{len(series)} series"
    )


class _Draw(Protocol):
    def __call__(
        self,
        *,
        as_member: str,
        intent: Mapping[str, object],
        stored_intent: Mapping[str, object],
        described: DescribedRevision | None,
        series: tuple[ResolvedSeries, ...],
    ) -> _Candidate: ...


# The types a line chart's refusal offers for its select, in the order it names them.
_OTHER_TYPES = ("bar_chart", "table")


def _other_types_drawing(
    *,
    drawn: Mapping[str, object],
    series: tuple[ResolvedSeries, ...],
    draw: _Draw,
) -> list[str]:
    """`a bar_chart` and `a table`, each where that type's write passes on the same resolved
    `series` and window and keeps every one: `draw`, the write's draw (`_draw`), for an
    intent of that type with `drawn`'s `frame_ref`, `select` and `window`. Their writes are
    limited to `MAX_SERIES_PER_COMPONENT` (`resolve_selectors`), so past it neither draws."""
    if len(series) > COMPONENT_SERIES_LIMIT.cap:
        return []
    drawing = []
    for member in _OTHER_TYPES:
        intent = {
            "type": member,
            **{key: drawn[key] for key in ("frame_ref", "select", "window") if key in drawn},
        }
        try:
            candidate = draw(
                as_member=member,
                intent=intent,
                stored_intent=intent,
                described=None,
                series=series,
            )
        except AssemblerRefusal:
            continue
        if len(candidate.series) == len(series):
            drawing.append(f"a {member}")
    return drawing


def _comparable_values(
    *, resolved_frame: ResolvedFrame, select: Mapping[str, object], one: ResolvedSeries
) -> tuple[str, tuple[str, ...]] | None:
    """The first dimension, in frame order and other than a facet, with two or more values
    that each identify exactly one observation group when combined with `one`'s values on
    the other dimensions select binds. Return those values up to `COMPONENT_SERIES_LIMIT`'s cap. Select
    with that dimension listing them resolves one observation group per value, so a bar chart draws one
    bar each. A dimension is a candidate only when select binds no other dimension to a
    list. `None` when no dimension qualifies."""
    coordinates = dict(one.coordinates)
    arrayed = [name for name, value in select.items() if isinstance(value, list)]
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    positions = [columns.index(name) for name in dimension_columns(columns=columns)]
    facets = facet_dimension_names()
    for dimension in dimension_columns(columns=columns):
        if dimension in facets or (arrayed and arrayed != [dimension]):
            continue
        held = {
            columns.index(name): coordinates[name]
            for name in select
            if name != dimension and name in coordinates
        }
        position = columns.index(dimension)
        series_by_value: dict[str, set[tuple[object, ...]]] = {}
        for row in rows:
            if row[position] is not None and all(
                hashable_cell(row[index]) == value for index, value in held.items()
            ):
                series_by_value.setdefault(cast(str, row[position]), set()).add(
                    tuple(hashable_cell(row[index]) for index in positions)
                )
        values = tuple(value for value, keys in series_by_value.items() if len(keys) == 1)
        if len(values) > 1:
            return dimension, values[: COMPONENT_SERIES_LIMIT.cap]
    return None


def _finish_candidate(
    *,
    member: str,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame | None,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    release: CatalogueRelease,
    clock: Callable[[], datetime.datetime],
    stored_intent: Mapping[str, object] | None = None,
    left_out: LeftOut | None = None,
    described: DescribedRevision | None = None,
) -> _Candidate:
    """Mints, checks constraints, and enforces `MAX_ENVELOPE_BYTES` before returning a
    candidate. The size check runs before the write and repeats
    if the transaction rebuilds the candidate.

    The component is minted from `merged_intent`. The candidate stores `stored_intent`,
    which differs from it only where `merged_intent` has a resolved relative period, and
    defaults to it. `left_out` adds the left-out observation group warning to the provenance, and a stat
    card that leaves out its change (`MintedComponent.change_left_out`) adds the
    `change_left_out` warning. `described` composes the description of the revision it names,
    and the left-out observation group and change become its caveats."""
    minted = mint_component(
        member=member,
        merged_intent=merged_intent,
        resolved_frame=resolved_frame,
        series=series,
        bound_series=bound_series,
        release=release,
        clock=clock,
    )
    if minted.change_left_out is not None:
        minted = dataclasses.replace(
            minted,
            provenance=with_change_left_out_warning(
                provenance=minted.provenance, change=minted.change_left_out
            ),
        )
    if left_out is not None:
        minted = dataclasses.replace(
            minted,
            provenance=with_left_out_warning(
                provenance=minted.provenance, period=left_out.period, names=left_out.names
            ),
        )
    if described is not None:
        minted = with_card_description(
            minted=minted,
            member=member,
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            described=described,
            left_out=left_out,
        )
    _run_constraints(
        component=minted.component,
        member=member,
        release=release,
        series=series,
    )
    check_envelope_size(minted=minted)

    return _Candidate(
        stored_intent=merged_intent if stored_intent is None else stored_intent,
        drawn_intent=merged_intent,
        member=member,
        resolved_frame=resolved_frame,
        series=tuple(series),
        bound_series=tuple(bound_series),
        minted=minted,
    )


def check_envelope_size(*, minted: MintedComponent) -> None:
    """Measures `component`, `provenance` and any `description` in the encoding Starlette's
    `JSONResponse` sends them in (UTF-8, compact separators, `ensure_ascii`
    off)."""
    measured: dict[str, object] = {"component": minted.component, "provenance": minted.provenance}
    if minted.description is not None:
        measured["description"] = minted.description
    size = len(
        json.dumps(
            measured,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if size > MAX_ENVELOPE_BYTES:
        raise ResourceExhausted(
            pointer="/",
            limit_name="MAX_ENVELOPE_BYTES",
            detail=(
                f"the minted component encodes to {size} bytes, over the maximum of "
                f"{MAX_ENVELOPE_BYTES}; narrow the select or window, or shorten its text"
            ),
        )


def _resolve_type(*, intent: Mapping[str, object], release: CatalogueRelease) -> str:
    type_ = intent.get("type")
    if (
        isinstance(type_, str)
        and type_ in release.grammar_members
        and type_ not in release.intent_schemas_tolerant
    ):
        # A grammar-valid type absent from this release signals a catalogue mismatch.
        # A client can retry the same intent against a release that serves it.
        raise ReleaseMismatch(
            catalog_version=release.catalog_version,
            detail=(
                f"{type_!r} is a component type the presentation grammar defines, but this "
                "release's catalogue does not serve it"
            ),
        )
    if not isinstance(type_, str) or type_ not in release.intent_schemas_tolerant:
        # Missing or unknown types are correctable. With no member known, report
        # the catalogue's full type union as the minimal intent.
        raise SchemaInvalid(
            pointer="/type",
            detail=(
                f"{type_!r} is not a known component type"
                if type_ is not None
                else "a create must name a type from the catalogue's closed union"
            ),
            minimal_intent={"type": tuple(sorted(release.intent_schemas_tolerant))},
        )
    return type_


def _validate_intent(
    *,
    schema: Mapping[str, object],
    intent: Mapping[str, object],
    release: CatalogueRelease,
    member: str,
) -> None:
    """Validates an intent and raises `SchemaInvalid` for the first violation.

    `schema` is the member's write schema (`CatalogueRelease.write_schemas`), so a line
    chart's intent is validated without its select array's `maxItems`, the observation group cap a
    write checks only where it applies (`_refuse_line_chart_list_past_cap`). Missing required
    fields include the member's minimal intent. Other errors include its legal field names."""
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(intent), key=jsonschema.exceptions.relevance)
    if not errors:
        return
    error = errors[0]
    legal_top_level = tuple(sorted(cast("Mapping[str, object]", schema.get("properties", {}))))
    if error.validator == "required":
        missing = sorted(set(cast("Sequence[str]", error.validator_value)) - set(intent.keys()))
        pointer = f"/{missing[0]}" if missing else pointer_from_path(error.absolute_path)
        raise SchemaInvalid(
            pointer=pointer, detail=error.message, minimal_intent=release.minimal_intents[member]
        )
    if error.validator == "additionalProperties" and not error.absolute_path:
        # jsonschema reports an `additionalProperties` violation against the
        # *parent* object's path (empty at the top level). Diff keys to identify the extra field.
        extra = sorted(set(intent.keys()) - set(legal_top_level))
        pointer = f"/{extra[0]}" if extra else pointer_from_path(error.absolute_path)
        raise SchemaInvalid(pointer=pointer, detail=error.message, legal_fields=legal_top_level)
    raise SchemaInvalid(
        pointer=pointer_from_path(error.absolute_path),
        detail=error.message,
        legal_fields=legal_top_level,
    )


def _refuse_line_chart_list_past_cap(*, select: Mapping[str, object], limit: Limit) -> None:
    """Refuses the first of a line chart's select lists naming more distinct values than
    `limit.cap` at that list's pointer, with the advice a select resolving past the cap gets
    (`series_limit_exhausted`, as `check_resolved_series` raises it): the list's dimension,
    one observation group per value, stays the observation group and is to be bound to at most the cap. `select`
    has passed schema validation and is in canonical form (`canonical_select`), so each list
    contains distinct strings. A write checks it where it creates a line chart or
    changes its select, as it limits the resolved observation groups to the cap
    (`resolve_selectors` at `line_chart_limit`)."""
    for dimension, values in select.items():
        if not isinstance(values, list) or len(values) <= limit.cap:
            continue
        raise series_limit_exhausted(
            limit=limit,
            found=f"select lists {len(values)} values on {dimension!r}, one series each",
            counts={dimension: len(values)},
            kept=dimension,
            pointer=f"/select/{escape_pointer_segment(dimension)}",
        )


def translate_pointer(*, component_pointer: str) -> str:
    """Maps component-relative constraint pointers to intent fields.

    Axis fields become `/scale` or `/range`, and observation group-wide unit failures map to `/select`."""
    for prefix in ("/component/y_axis/", "/component/value_axis/", "/component/category_axis/"):
        if component_pointer.startswith(prefix):
            return "/" + component_pointer.removeprefix(prefix)
    if component_pointer == "/component/series":
        return "/select"
    return component_pointer.removeprefix("/component") or "/"


def _run_constraints(
    *,
    component: Mapping[str, object],
    member: str,
    release: CatalogueRelease,
    series: Sequence[ResolvedSeries],
) -> None:
    encoding_class = release.encoding_classes.get(member, "none")
    context = {
        "component": component,
        "unit_keys": {one.id: dict(one.coordinates).get(UNIT_COLUMN) for one in series},
    }
    for spec in release.constraints:
        if encoding_class not in spec.encoding_classes and member not in spec.component_types:
            continue
        failure = spec.check(context)
        if failure is None:
            continue
        raise ConstraintViolation(
            constraint_id=spec.constraint_id,
            pointer=translate_pointer(component_pointer=failure.pointer),
            detail=failure.detail,
            fix=failure.fix,
        )
