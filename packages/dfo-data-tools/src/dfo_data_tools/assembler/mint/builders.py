"""Builds catalogue components from bound observation group and frame labels.

Authored axis scale and range pass through. Defaults are linear and
unbounded. A stat card's change defaults to the `difference` derivation. A stat
card with a change shows its headline at the latest observed period at or before
the change's end period, and one without at its latest observed period. A change
that cannot be computed on the points drawn is left out (`ChangeLeftOut`), and the
card draws its headline alone.

The builders read period labels. `dfo_data_tools.assembler.intents.rolling` resolves an intent's
relative periods before the builders see it.

`note_narration` is frameless and includes text. `source_card` resolves a
frame and lists every distinct provenance ref."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple, cast

from dfo_frame_grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, UNIT_COLUMN, VALUE_COLUMN

from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX, joined_label
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.frame_view import dimension_columns, facet_dimension_names
from dfo_data_tools.assembler.core.ports import ResolvedFrame
from dfo_data_tools.assembler.core.select import has_arrayed_dimension
from dfo_data_tools.assembler.intents.bind import BoundSeries, role_columns, series_label_parts
from dfo_data_tools.assembler.intents.order import value_order
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.assembler.mint.provenance import ChangeLeftOut, source_names
from dfo_data_tools.description.text.citation import join_sources
from dfo_data_tools.materialise.output.unit_cells import composed_unit_words
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN, column_title

_TITLE_MAX = 200
_TEXT_MAX = 2000
# The label a table row includes for a dimension its observation group leaves null.
_ABSENT_COORDINATE_LABEL = "Not specified"


def default_window(*, resolved_frame: ResolvedFrame) -> Mapping[str, str]:
    """Returns the frame's full period coverage, matching `resolve_selectors`'s window check.

    This supplies a line chart's `x_axis.window` and the stat card's binding window."""
    coverage = resolved_frame.structural_view.coverage
    if coverage is None:
        # Resolution refuses empty frames. Keep a fallback for totality.
        return {"start": "1900", "end": "1900"}
    return {"start": coverage[0], "end": coverage[1]}


def complete_window(
    *, window: Mapping[str, object] | None, resolved_frame: ResolvedFrame
) -> Mapping[str, object]:
    """The intent's `window` with any omitted side filled from
    `default_window`: the intent grammar lets a window leave out `start` or
    `end`, and an omitted side runs to the edge of the frame's coverage."""
    return {**default_window(resolved_frame=resolved_frame), **(window or {})}


def build_line_chart(
    *,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    source_id_by_raw_ref: Mapping[str | None, str],
) -> tuple[dict[str, object], frozenset[str]]:
    stat_var_labels = _stat_var_labels(resolved_frame=resolved_frame, series=series)
    y_label = _axis_label(stat_var_labels=stat_var_labels)
    window = complete_window(
        window=cast(Mapping[str, object] | None, merged_intent.get("window")),
        resolved_frame=resolved_frame,
    )
    title_text = cast(str | None, merged_intent.get("title")) or _default_title(
        bound_series=bound_series, y_label=y_label, stat_var_labels=stat_var_labels
    )

    payload_series = [
        _series_payload(bound=one, source_id_by_raw_ref=source_id_by_raw_ref)
        for one in bound_series
    ]
    if len(stat_var_labels) > 1:
        # `BoundSeries.label` names entity roles alone, so lines that differ only on stat_var
        # would share a label. Each line leads with its stat-var label, fitted with the
        # role labels in one pass so each role stays in the label.
        for payload, resolved, bound in zip(payload_series, series, bound_series, strict=True):
            coordinates = dict(resolved.coordinates)
            stat_var_label = _coordinate_label(
                labels=resolved_frame.labels, value=coordinates.get(STAT_VAR_COLUMN)
            )
            if bound.label != stat_var_label:
                role_labels = series_label_parts(
                    coordinates=coordinates,
                    columns=cast("Sequence[str]", resolved_frame.frame["columns"]),
                    labels=resolved_frame.labels,
                )
                payload["label"] = joined_label(stat_var_label, *role_labels, joiner=" / ")
    observed_periods = frozenset(
        cast(str, point["period"])
        for one in bound_series
        for point in one.points
        if "value" in point
    )
    scale, range_ = _value_axis_scale_and_range(merged_intent=merged_intent)
    component: dict[str, object] = {
        "type": "line_chart",
        "title": {"text": title_text[:_TITLE_MAX], "authorship": "model"},
        "series": payload_series,
        "x_axis": {"window": {"start": str(window["start"]), "end": str(window["end"])}},
        "y_axis": {
            "label": y_label[:LABEL_MAX],
            "scale": scale,
            "range": range_,
        },
    }
    return component, observed_periods


def build_bar_chart(
    *,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    source_id_by_raw_ref: Mapping[str | None, str],
) -> tuple[dict[str, object], frozenset[str]]:
    """Builds a bar chart in entity or period mode.

    A select that lists values on one dimension draws one bar per value, in observation group order
    (member-id order, or the intent's `order`). A select that resolves to one observation group
    draws it across the window. Otherwise, when the observation groups vary on exactly one dimension and
    each has a value in the one period with data, the chart draws one bar per value of
    that dimension, largest first unless the intent has an `order`. `dfo_data_tools.assembler.intents.reply` states
    this default in the fact summary. Any other selection refuses `binding_invalid`."""
    stat_var_labels = _stat_var_labels(resolved_frame=resolved_frame, series=series)
    y_label = _axis_label(stat_var_labels=stat_var_labels)
    title_text = cast(str | None, merged_intent.get("title")) or _default_title(
        bound_series=bound_series, y_label=y_label, stat_var_labels=stat_var_labels
    )
    select = cast(Mapping[str, object], merged_intent["select"])
    category = _bar_chart_category(
        select=select, resolved_frame=resolved_frame, series=series, bound_series=bound_series
    )
    if category is None:
        series_and_axis = _bar_chart_period_mode(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            primary=bound_series[0],
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    else:
        series_and_axis = _bar_chart_entity_mode(
            category=category,
            labels=resolved_frame.labels,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
            largest_first=not has_arrayed_dimension(select=select) and "order" not in merged_intent,
        )
    payload_series, category_axis, observed_periods = series_and_axis
    scale, range_ = _value_axis_scale_and_range(merged_intent=merged_intent)
    component: dict[str, object] = {
        "type": "bar_chart",
        "title": {"text": title_text[:_TITLE_MAX], "authorship": "model"},
        "series": payload_series,
        "category_axis": category_axis,
        "value_axis": {
            "label": y_label[:LABEL_MAX],
            "scale": scale,
            "range": range_,
        },
    }
    return component, observed_periods


class _BarCategory(NamedTuple):
    """The dimension an entity-mode bar chart draws one bar per value of, and the period its
    bars stand at."""

    dimension: str
    period: str


def _bar_chart_category(
    *,
    select: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
) -> _BarCategory | None:
    """What a bar chart of `select` compares, or `None` when it draws its one observation group across
    periods. A select that lists values compares them, and no other dimension may vary;
    otherwise several observation groups compare the one dimension they vary on
    (`_default_category_dimension`). Bars of several observation groups stand at the latest period every
    observation group has a value in (`_shared_observed_period`). A select a bar chart cannot draw
    refuses `binding_invalid`."""
    if has_arrayed_dimension(select=select):
        category_dimension = next(name for name, value in select.items() if isinstance(value, list))
        _require_no_other_varying_dimension(
            category_dimension=category_dimension,
            select=select,
            resolved_frame=resolved_frame,
            series=series,
        )
    elif len(bound_series) == 1:
        return None
    else:
        category_dimension = _default_category_dimension(
            select=select, resolved_frame=resolved_frame, series=series, bound_series=bound_series
        )
    return _BarCategory(
        dimension=category_dimension, period=_shared_observed_period(bound_series=bound_series)
    )


def _bar_chart_entity_mode(
    *,
    category: _BarCategory,
    labels: Mapping[str, str],
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    source_id_by_raw_ref: Mapping[str | None, str],
    largest_first: bool,
) -> tuple[list[dict[str, object]], dict[str, object], frozenset[str]]:
    """Builds one bar per value of `category.dimension` at `category.period`, in observation group
    order (member-id order, or the intent's `order`) or, with `largest_first`, by value from
    largest to smallest. Each bar includes its value's label on that dimension, which is what
    tells the bars apart."""
    category_dimension, shared_period = category
    payload_series: list[dict[str, object]] = [
        {
            "id": bound.id,
            "label": _coordinate_label(
                labels=labels, value=dict(resolved.coordinates).get(category_dimension)
            ),
            "unit": bound.unit,
            "source_ref": source_id_by_raw_ref[bound.source_ref],
            "points": [dict(_point_at(points=bound.points, period=shared_period))],
        }
        for resolved, bound in zip(series, bound_series, strict=True)
    ]
    if largest_first:
        # Every observation group is observed at the shared period, so each bar has a value.
        bar_values = [
            cast(float, cast("list[dict[str, object]]", bar["points"])[0]["value"])
            for bar in payload_series
        ]
        payload_series = [
            payload_series[index] for index in value_order(values=bar_values, descending=True)
        ]
    category_axis: dict[str, object] = {
        "mode": "entity",
        "category_dimension": category_dimension,
        "period": shared_period,
    }
    return payload_series, category_axis, frozenset({shared_period})


def _bar_chart_period_mode(
    *,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    primary: BoundSeries,
    source_id_by_raw_ref: Mapping[str | None, str],
) -> tuple[list[dict[str, object]], dict[str, object], frozenset[str]]:
    """Builds one observation group of bars across the selected window."""
    window = complete_window(
        window=cast(Mapping[str, object] | None, merged_intent.get("window")),
        resolved_frame=resolved_frame,
    )
    observed_periods = frozenset(
        cast(str, point["period"]) for point in primary.points if "value" in point
    )
    payload_series = [_series_payload(bound=primary, source_id_by_raw_ref=source_id_by_raw_ref)]
    category_axis: dict[str, object] = {
        "mode": "period",
        "window": {"start": str(window["start"]), "end": str(window["end"])},
    }
    return payload_series, category_axis, observed_periods


def _default_category_dimension(
    *,
    select: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
) -> str:
    """The one dimension a bar chart can compare when select does not list any values.

    The observation group must vary on exactly one dimension other than a facet and have data in one
    period, and every observation group must have a value in it. A facet that varies here pairs with
    another dimension, since resolution refuses a facet that splits an observation group. Any other
    selection is a choice the caller makes, so it refuses `binding_invalid` naming the values
    and the next call."""
    varying = tuple(
        name
        for name in _varying_unselected_dimensions(
            resolved_frame=resolved_frame, series=series, selected_names=frozenset(select)
        )
        if name not in facet_dimension_names()
    )
    observed = sorted(
        {
            cast(str, point["period"])
            for one in bound_series
            for point in one.points
            if "value" in point
        }
    )
    # With no observed period the entity-mode build refuses for want of a shared period.
    if len(varying) == 1 and len(observed) <= 1:
        if observed:
            _require_every_value_at(
                dimension=varying[0],
                period=observed[0],
                series=series,
                bound_series=bound_series,
                labels=resolved_frame.labels,
            )
        return varying[0]

    # Resolution refuses a facet that splits an observation group, so several observation groups vary on at least
    # one dimension other than a facet.
    assert varying
    listed, *others = varying
    values_by_name = {
        name: tuple(
            dict.fromkeys(value for one in series for key, value in one.coordinates if key == name)
        )
        for name in varying
    }
    labels = resolved_frame.labels
    unbound = ", ".join(f"{name!r} ({len(values_by_name[name])} values)" for name in varying)
    if others:
        bindable = "; ".join(
            f"{name!r} holds "
            + ", ".join(
                _value_with_label(labels=labels, value=value) for value in values_by_name[name]
            )
            for name in others
        )
        detail = (
            f"a bar_chart compares one dimension; select leaves {unbound} unbound. List the "
            f"values to compare on {listed!r} in select and bind each of "
            f"{', '.join(repr(name) for name in others)} to one value. {bindable}"
        )
    else:
        detail = (
            f"a bar_chart draws one series across periods or one bar per value at one period; "
            f"select leaves {unbound} unbound and the window holds data in {len(observed)} "
            f"periods ({observed[0]}..{observed[-1]}). Bind {listed!r} to one value to draw its "
            f"periods, or list the {listed!r} values to compare in select to draw them at the "
            "latest period they share, or at the one period a window names"
        )
    raise BindingInvalid(
        pointer="/select",
        dimension=listed,
        legal_values=tuple(value for value in values_by_name[listed] if value is not None),
        truncated=False,
        detail=detail,
        labels=labels,
    )


def _require_no_other_varying_dimension(
    *,
    category_dimension: str,
    select: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
) -> None:
    """Refuses `binding_invalid` when two observation groups share a value of `category_dimension`. A bar
    names only that value, so those bars would include one label; they differ on a dimension
    select leaves unbound, which the refusal names."""
    category_values = [dict(one.coordinates).get(category_dimension) for one in series]
    if len(set(category_values)) == len(category_values):
        return
    others = tuple(
        name
        for name in _varying_unselected_dimensions(
            resolved_frame=resolved_frame, series=series, selected_names=frozenset(select)
        )
        if name not in facet_dimension_names()
    )
    # Resolution refuses a facet that splits an observation group, so observation group sharing a category value
    # differ on another unbound dimension.
    assert others
    first = others[0]
    values = tuple(
        dict.fromkeys(value for one in series for key, value in one.coordinates if key == first)
    )
    labels = resolved_frame.labels
    raise BindingInvalid(
        pointer="/select",
        dimension=first,
        legal_values=tuple(value for value in values if value is not None),
        truncated=False,
        detail=(
            f"a bar_chart compares one dimension; select lists {category_dimension!r} values "
            f"and leaves {', '.join(repr(name) for name in others)} unbound. Bind each to one "
            f"value. {first!r} holds "
            + ", ".join(_value_with_label(labels=labels, value=value) for value in values)
        ),
        labels=labels,
    )


def _require_every_value_at(
    *,
    dimension: str,
    period: str,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    labels: Mapping[str, str],
) -> None:
    """Refuses `binding_invalid` when a value of the compared dimension has no observed
    value at the one period the default draws, so the default never drops a value the
    caller did not leave out. `legal_values` has the values observed there."""
    observed: list[str | None] = []
    unobserved: list[str | None] = []
    for resolved, bound in zip(series, bound_series, strict=True):
        value = dict(resolved.coordinates)[dimension]
        point = _point_at(points=bound.points, period=period)
        (observed if "value" in point else unobserved).append(value)
    if not unobserved:
        return
    lacking = ", ".join(_value_with_label(labels=labels, value=value) for value in unobserved)
    raise BindingInvalid(
        pointer="/select",
        dimension=dimension,
        legal_values=tuple(value for value in observed if value is not None),
        truncated=False,
        detail=(
            f"select leaves {dimension!r} unbound, and {period} holds no observed value for "
            f"{len(unobserved)} of its {len(series)} values: {lacking}. List the "
            f"{dimension!r} values to draw in select; alternatives holds the "
            f"{len(observed)} observed in {period}"
        ),
        labels=labels,
    )


def _value_with_label(*, labels: Mapping[str, str], value: str | None) -> str:
    """A coordinate value as `label (ref)`, or the ref alone when it has no label."""
    if value is None:
        return _ABSENT_COORDINATE_LABEL
    label = labels.get(value)
    return f"{label} ({value})" if label and label != value else value


def _point_at(*, points: Sequence[Mapping[str, object]], period: str) -> Mapping[str, object]:
    return next(point for point in points if point["period"] == period)


def _shared_observed_period(*, bound_series: Sequence[BoundSeries]) -> str:
    """Latest period with an observed value in every selected observation group."""
    observed_by_series = [
        {cast(str, point["period"]) for point in one.points if "value" in point}
        for one in bound_series
    ]
    common = set.intersection(*observed_by_series) if observed_by_series else set()
    if not common:
        raise BindingInvalid(
            pointer="/select",
            dimension="",
            legal_values=(),
            truncated=False,
            detail="the entities share no observed period in the window",
        )
    return max(common)


def _varying_unselected_dimensions(
    *,
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    selected_names: frozenset[str],
) -> tuple[str, ...]:
    """Unselected dimensions that vary across table observation group, ordered by frame columns.

    They distinguish rows when unbound entity or stat-var values expand into
    separate observation group. A null value counts as a distinct value, so an observation group
    that lacks the dimension stays distinguishable from one that sets it.
    Omitted frame columns sort alphabetically."""
    values_by_name: dict[str, set[object]] = {}
    for one in series:
        for name, value in one.coordinates:
            values_by_name.setdefault(name, set()).add(value)
    varying = {
        name
        for name, values in values_by_name.items()
        if name not in selected_names and len(values) > 1
    }
    if not varying:
        return ()
    frame_columns = dimension_columns(
        columns=cast("Sequence[str]", resolved_frame.frame["columns"])
    )
    ordered = [name for name in frame_columns if name in varying]
    leftover = sorted(varying - set(ordered))
    return tuple(ordered) + tuple(leftover)


def _coordinate_label(*, labels: Mapping[str, str], value: str | None) -> str:
    """A table row's label for one coordinate value."""
    if value is None:
        return _ABSENT_COORDINATE_LABEL
    return labels.get(value, value)[:LABEL_MAX]


def _source_label(
    *, resolved_frame: ResolvedFrame, provenance: str | None, bound: BoundSeries
) -> str:
    """A table row's label for its `provenance` coordinate: the frame's label of it, else the
    names of the sources its version cites the row by, as a composite's component tables."""
    label = resolved_frame.labels.get(provenance) if provenance is not None else None
    if provenance is None or (label and label != provenance):
        return _coordinate_label(labels=resolved_frame.labels, value=provenance)
    return join_sources(source_names(bound.source_refs, resolved_frame=resolved_frame))[:LABEL_MAX]


def _unit_dimension_label(
    *, labels: Mapping[str, str], value: str | None, bound_unit: object
) -> str:
    """A table row's label for its `unit` coordinate. A composed unit, whose coordinate is its
    JCS key text, reads `<numerator> per <denominator>` from the bound unit's labelled sides,
    as `joined_label` fits them."""
    words = composed_unit_words(bound_unit)
    if words is None:
        return _coordinate_label(labels=labels, value=value)
    return joined_label(*words, joiner=" per ")


def build_table(
    *,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    source_id_by_raw_ref: Mapping[str | None, str],
) -> tuple[dict[str, object], frozenset[str]]:
    select = cast(Mapping[str, object], merged_intent["select"])
    selected_names = tuple(select)
    dimension_names = selected_names + _varying_unselected_dimensions(
        resolved_frame=resolved_frame, series=series, selected_names=frozenset(selected_names)
    )
    stat_var_labels = _stat_var_labels(resolved_frame=resolved_frame, series=series)
    title_text = cast(str | None, merged_intent.get("title")) or _default_title(
        bound_series=bound_series,
        y_label=_axis_label(stat_var_labels=stat_var_labels),
        stat_var_labels=stat_var_labels,
        dimension_names=dimension_names,
    )

    # A header identifies its column by noun (`dfo_data_tools.platform.vocabulary.columns`), as the card's download does;
    # `resolved_frame.labels` names cell values only.
    columns = [{"key": name, "label": column_title(name)} for name in dimension_names] + [
        {"key": "period", "label": column_title(TIME_PERIOD_COLUMN)},
        {"key": "value", "label": column_title(VALUE_COLUMN)},
    ]

    # Every entity-role dimension contributes to a row's label, including
    # constant unselected roles. Their values appear in `dimensions`.
    # Selected and varying roles also receive columns.
    frame_role_names = role_columns(
        columns=tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    )
    extra_role_names = tuple(name for name in frame_role_names if name not in dimension_names)

    rows: list[dict[str, object]] = []
    for resolved, bound in zip(series, bound_series, strict=True):
        coordinates = dict(resolved.coordinates)
        dimensions = {
            name: _coordinate_label(labels=resolved_frame.labels, value=coordinates.get(name))
            for name in dimension_names
        }
        if UNIT_COLUMN in dimensions:
            dimensions[UNIT_COLUMN] = _unit_dimension_label(
                labels=resolved_frame.labels,
                value=coordinates.get(UNIT_COLUMN),
                bound_unit=bound.unit,
            )
        if PROVENANCE_COLUMN in dimensions:
            dimensions[PROVENANCE_COLUMN] = _source_label(
                resolved_frame=resolved_frame,
                provenance=coordinates.get(PROVENANCE_COLUMN),
                bound=bound,
            )
        for name in extra_role_names:
            value = coordinates.get(name)
            if value is not None:
                dimensions[name] = _coordinate_label(labels=resolved_frame.labels, value=value)
        source_ref = source_id_by_raw_ref[bound.source_ref]
        cells_by_period = {cells[TIME_PERIOD_COLUMN]: cells for cells in resolved.rows}
        for point in bound.points:
            # an observation group continued by its source's estimates has rows under two methods, so a
            # row labels a dimension by its cell where that differs from the observation group's.
            cells = cells_by_period.get(point["period"], {})
            own = {
                name: _coordinate_label(
                    labels=resolved_frame.labels, value=cast("str | None", cells[name])
                )
                for name in dimension_names
                if name != UNIT_COLUMN and name in cells and cells[name] != coordinates.get(name)
            }
            row: dict[str, object] = {
                "series_id": bound.id,
                "dimensions": {**dimensions, **own} if own else dimensions,
                "period": point["period"],
                "source_ref": source_ref,
                # Tables can mix stat_vars with different units, so each row includes its
                # unit, like a chart observation group.
                "unit": bound.unit,
            }
            if "value" in point:
                row["value"] = point["value"]
            else:
                row["status"] = point["status"]
            rows.append(row)

    observed_periods = frozenset(cast(str, row["period"]) for row in rows if "value" in row)
    component: dict[str, object] = {
        "type": "table",
        "title": {"text": title_text[:_TITLE_MAX], "authorship": "model"},
        "columns": columns,
        "rows": rows,
    }
    return component, observed_periods


def build_stat_card(
    *,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
) -> tuple[dict[str, object], frozenset[str], ChangeLeftOut | None]:
    """The stat card, the periods its primary observation group observes, and the change it leaves out,
    `None` when it draws the change its intent asks for or asks for none."""
    primary = bound_series[0]
    observed_values = _series_observed_values(points=primary.points)
    change_intent = cast("Mapping[str, object] | None", merged_intent.get("change"))
    change: dict[str, object] | None = None
    left_out: ChangeLeftOut | None = None
    if change_intent is None:
        headline = _headline_point(points=primary.points)
    else:
        from_period, to_period = cast("Sequence[str]", change_intent["basis"])
        # The headline stays at or before the change's end period, so a card whose end period
        # has no value shows the nearest earlier one, which new data after it leaves alone.
        headline = _headline_point(points=primary.points, through=to_period)
        change, left_out = _stat_card_change(
            from_period=from_period,
            to_period=to_period,
            derivation=cast(str, change_intent.get("derivation") or "difference"),
            observed_values=observed_values,
        )
    stat_var_labels = _stat_var_labels(resolved_frame=resolved_frame, series=series)
    y_label = _axis_label(stat_var_labels=stat_var_labels)
    title_text = cast(str | None, merged_intent.get("title")) or _default_title(
        bound_series=bound_series, y_label=y_label, stat_var_labels=stat_var_labels
    )
    component: dict[str, object] = {
        "type": "stat_card",
        "title": {"text": title_text[:_TITLE_MAX], "authorship": "model"},
        "value": cast(float, headline["value"]),
        "label": primary.label[:LABEL_MAX],
        "period": cast(str, headline["period"]),
        "unit": primary.unit,
    }
    if change is not None:
        component["change"] = change
    return component, frozenset(observed_values), left_out


def _series_observed_values(*, points: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Observed primary-observation group values keyed by period for stat-card change calculations."""
    return {
        cast(str, point["period"]): cast(float, point["value"])
        for point in points
        if "value" in point
    }


def _stat_card_change(
    *,
    from_period: str,
    to_period: str,
    derivation: str,
    observed_values: Mapping[str, float],
) -> tuple[dict[str, object] | None, ChangeLeftOut | None]:
    """The `change` from `from_period` to `to_period` over the primary observation group's observed values
    in its window, or the reason it is left out.

    The change is left out as `basis_unobserved` when either period has no observed value,
    naming those periods, and as `change_undefined`, naming both, when its value is not finite
    or a `percent_change` starts from a value at or below zero."""
    basis = (from_period, to_period)
    unobserved = tuple(dict.fromkeys(p for p in basis if p not in observed_values))
    if unobserved:
        return None, ChangeLeftOut(reason="basis_unobserved", basis=basis, periods=unobserved)
    from_value = observed_values[from_period]
    to_value = observed_values[to_period]
    if derivation == "percent_change":
        value = (to_value - from_value) / from_value * 100 if from_value > 0 else math.nan
    else:
        value = to_value - from_value
    if not math.isfinite(value):
        return None, ChangeLeftOut(
            reason="change_undefined", basis=basis, periods=tuple(dict.fromkeys(basis))
        )
    return {"derivation": derivation, "basis": [from_period, to_period], "value": value}, None


def build_note_narration(
    *, merged_intent: Mapping[str, object]
) -> tuple[dict[str, object], frozenset[str]]:
    text = cast(str, merged_intent["text"])
    component: dict[str, object] = {
        "type": "note_narration",
        "text": text[:_TEXT_MAX],
        "authorship": "model",
    }
    return component, frozenset()


def build_source_card(
    *, sources: Sequence[Mapping[str, object]]
) -> tuple[dict[str, object], frozenset[str]]:
    component: dict[str, object] = {
        "type": "source_card",
        "source_refs": [cast(str, one["id"]) for one in sources],
    }
    return component, frozenset()


def _series_payload(
    *, bound: BoundSeries, source_id_by_raw_ref: Mapping[str | None, str]
) -> dict[str, object]:
    return {
        "id": bound.id,
        "label": bound.label[:LABEL_MAX],
        "unit": bound.unit,
        "source_ref": source_id_by_raw_ref[bound.source_ref],
        "points": list(bound.points),
    }


def _value_axis_scale_and_range(
    *, merged_intent: Mapping[str, object]
) -> tuple[str, dict[str, object]]:
    """Returns authored scale and range, defaulting to linear and unbounded.

    A range with `min > max` raises `BindingInvalid` at `/range`."""
    scale = cast(str | None, merged_intent.get("scale")) or "linear"
    range_ = cast(Mapping[str, object] | None, merged_intent.get("range"))
    if range_ is None:
        return scale, {"min": None, "max": None}
    range_min = cast("float | None", range_.get("min"))
    range_max = cast("float | None", range_.get("max"))
    if range_min is not None and range_max is not None and range_min > range_max:
        raise BindingInvalid(
            pointer="/range",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=f"range.min {range_min} exceeds range.max {range_max}",
        )
    return scale, {"min": range_min, "max": range_max}


def _stat_var_labels(
    *, resolved_frame: ResolvedFrame, series: Sequence[ResolvedSeries]
) -> tuple[str, ...]:
    """The distinct stat-var labels across `series`, in observation group order, raw refs when
    unlabelled."""
    refs = dict.fromkeys(
        value
        for one in series
        for name, value in one.coordinates
        if name == STAT_VAR_COLUMN and value is not None
    )
    return tuple(resolved_frame.labels.get(ref, ref) for ref in refs)


def _axis_label(*, stat_var_labels: Sequence[str]) -> str:
    """The value axis names the one stat-var the observation group share, distinct from the observation group
    labels. Observation group over several stat-vars share only their unit, which the observation groups include, so
    the axis reads `Value`."""
    return stat_var_labels[0] if len(stat_var_labels) == 1 else "Value"


def _default_title(
    *,
    bound_series: Sequence[BoundSeries],
    y_label: str,
    stat_var_labels: Sequence[str],
    dimension_names: Sequence[str] = (),
) -> str:
    """Fallback title: the measure plus the sole observation group label, stated once where
    the label is the measure, or every stat-var the observation groups show. Observation
    groups with no stat-var label are titled by `dimension_names` where given, else by
    `y_label`."""
    if len(bound_series) == 1:
        label = bound_series[0].label
        # A series label is the measure's, cut to `LABEL_MAX`, where no entity names it.
        return y_label if label == y_label[:LABEL_MAX] else f"{y_label} — {label}"
    dimensions = ", ".join(column_title(name) for name in dimension_names)
    return ", ".join(stat_var_labels) or dimensions or y_label


def _headline_point(
    *, points: Sequence[Mapping[str, object]], through: str | None = None
) -> Mapping[str, object]:
    """Returns the latest observed point in the bound window, or the latest at or before the
    period `through` when one is given. The window's periods share one grain, so their labels
    order as their periods do.

    `period` names that point."""
    for point in reversed(points):
        if "value" in point and (through is None or cast(str, point["period"]) <= through):
            return point
    raise BindingInvalid(
        pointer="/select",
        dimension="",
        legal_values=(),
        truncated=False,
        detail="no observed point is available for the stat card's headline value",
    )
