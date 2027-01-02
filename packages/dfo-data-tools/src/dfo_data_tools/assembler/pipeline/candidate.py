"""Validate intent, resolve frames and observation groups, then build write candidates.

The line-chart series cap applies only to a write that creates a line chart or changes its `select`,
so one stored over the cap still renders and takes edits. A candidate's `stored_intent` keeps
relative periods relative.
"""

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

_SPAN_COMPONENT_LABELS: Mapping[str, str] = {
    "bar_chart": "bar_chart listing the entities to compare in select",
    "table": "table",
    "stat_card": "stat_card",
}


@dataclass(frozen=True)
class _Candidate:
    """Validated write candidate, rebuilt if its current revision moves before the transaction.

    `drawn_intent` is `stored_intent` with relative periods resolved on the frame.
    """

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
    """`load_stored_frame` is set for a render of `current` on another frame, and makes the select
    bind by `StoredSelect`'s rules. It returns `None` for a non-transient `FrameUnavailable` and
    raises a transient one. Only a candidate with `described` includes a description.
    """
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
        assert current is not None  # guaranteed by write_revision before this is called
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
        # The stored intent and component do not depend on the order a caller listed values in.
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
        # An `ops_` frame that is minted but unpublished raises
        # `FrameUnavailable(reason="ops_unsupported")`.
        resolved_frame = frame_store.load(frame_ref=frame_ref)

    if member == "source_card":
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
        # This refusal comes before the window check, which a span frame's line chart never reaches.
        _refuse_span_frame(
            resolved_frame=resolved_frame,
            drawn="line_chart",
            select=select,
            # A span frame's line chart never draws, so no line-chart cap applies.
            series=resolve_selectors(
                resolved_frame=resolved_frame, selectors=selectors, window=None
            ),
        )
    stored_select = (
        StoredSelect(load_frame=load_stored_frame) if load_stored_frame is not None else None
    )
    stated_selectors = selectors

    def rolling_offer(resolved: tuple[ResolvedSeries, ...]) -> str:
        """The line chart's offer for the groups its relative periods resolve over."""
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
            # The other type's write refuses a window with no observation, so offer it only if one
            # exists.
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

    # A line chart write limited to its cap can refuse here, when its relative periods count from
    # its groups, so it takes the same offer.
    rolling = resolve_rolling(
        intent=merged,
        resolved_frame=resolved_frame,
        selectors=selectors,
        stored_select=stored_select,
        limit=series_limit,
        offer=rolling_offer if held_to_line_chart_cap else None,
    )
    drawn: Mapping[str, object] = merged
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
            # A window stating one side runs to the frame's coverage on the other, so one stated
            # past the coverage has no observation and is not reported as inverted.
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
    """Draw `member` from resolved `series`, check it and mint a candidate.

    `drawn` is the intent with relative periods resolved and `stored_intent` the one stored. A
    render never refuses on the observation groups' order.
    """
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
    # A per-selection table lists only the points the selection kept, counted before any row is
    # built.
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
        # `resolve_selectors` refuses a window no selected group has a row in, so a group remains.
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
    """The observation groups a rolling component draws, and those it leaves out.

    An entity-mode bar chart with a relative `window.end` (`entity_period`) keeps only the groups
    with a value there, so that stays the latest period they share.
    """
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
    """Refuse a kind that plots periods along an axis on a frame whose rows share one span.

    Raises:
        BindingInvalid: when it does, naming the kinds that can show the span.
    """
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
    stored = current.stored_intent.get("select")
    if stored is None:
        return None
    return canonical_select(select=cast("Mapping[str, object]", stored))


def _check_period_bar_chart(
    *, select: Mapping[str, object], resolved_frame: ResolvedFrame, series: Sequence[ResolvedSeries]
) -> None:
    """Refuse a bar chart of one observation group on a span frame, which would draw its periods."""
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
    """The window a component draws, the frame's default when `None`, and its period count.

    A schema-valid window can pass lexical resolution and still refuse `binding_invalid` here, for a
    wrong grain or for leaving out a span frame's span.
    """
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
    """The rows a table lists: the points kept on a per-selection frame, else groups times periods."""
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
    """The end of a line chart's series-cap refusal: the chart types that can draw the same select,
    or `""`.
    """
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


_OTHER_TYPES = ("bar_chart", "table")


def _other_types_drawing(
    *,
    drawn: Mapping[str, object],
    series: tuple[ResolvedSeries, ...],
    draw: _Draw,
) -> list[str]:
    """Each of `bar_chart` and `table` whose write passes and keeps every resolved series."""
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
    """The first non-facet dimension whose values each identify one observation group, so that a bar
    chart listing them draws one bar each.
    """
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
    """Mint, check constraints and enforce `MAX_ENVELOPE_BYTES`.

    The component is minted from `merged_intent`; the candidate stores `stored_intent`, by default
    the same.
    """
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
    """Measure in the encoding Starlette's `JSONResponse` sends."""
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
        # A grammar-valid type absent from this release is a catalogue mismatch, and a client can
        # retry.
        raise ReleaseMismatch(
            catalog_version=release.catalog_version,
            detail=(
                f"{type_!r} is a component type the presentation grammar defines, but this "
                "release's catalogue does not serve it"
            ),
        )
    if not isinstance(type_, str) or type_ not in release.intent_schemas_tolerant:
        # A missing or unknown type is correctable, so report the full type union.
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
    """Validate `intent` against the member's write schema, which leaves out a line chart's select
    `maxItems` because that cap applies only to some writes.

    Raises:
        SchemaInvalid: at the first violation.
    """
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
        # jsonschema reports an `additionalProperties` violation at the parent, so diff the keys.
        extra = sorted(set(intent.keys()) - set(legal_top_level))
        pointer = f"/{extra[0]}" if extra else pointer_from_path(error.absolute_path)
        raise SchemaInvalid(pointer=pointer, detail=error.message, legal_fields=legal_top_level)
    raise SchemaInvalid(
        pointer=pointer_from_path(error.absolute_path),
        detail=error.message,
        legal_fields=legal_top_level,
    )


def _refuse_line_chart_list_past_cap(*, select: Mapping[str, object], limit: Limit) -> None:
    """Refuse a line chart's select list naming more distinct values than `limit.cap`.

    `select` must be schema-valid and canonical, so each list has distinct strings.
    """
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
