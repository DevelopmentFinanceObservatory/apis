"""Resolves selectors to frame series, enforcing their bindings and limits.

A series is the rows sharing a `series_keys` key. A selector that binds `measurementMethod` resolves
by individual cells, so binding the continuing method draws the estimates alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_frame_grammar import TIME_PERIOD_COLUMN, UNIT_COLUMN

from dfo_analysis_engine.vocabulary.place_type import is_type_column, levels_of
from dfo_data_tools.assembler.catalogue.limits import (
    COMPONENT_SERIES_LIMIT,
    MAX_SELECTORS,
    PER_DIMENSION_LISTING_CAP,
    Limit,
)
from dfo_data_tools.assembler.core.errors import (
    BindingInvalid,
    ResourceExhausted,
    escape_pointer_segment,
)
from dfo_data_tools.assembler.core.frame_view import (
    dimension_columns,
    facet_dimension_names,
    series_keys,
)
from dfo_data_tools.assembler.core.ports import (
    Continuation,
    DimensionView,
    ResolvedFrame,
    StructuralView,
)
from dfo_data_tools.assembler.core.series_id import Coordinates, mint_series_ids
from dfo_data_tools.materialise.download.bundle_columns import MEASUREMENT_METHOD_COLUMN
from dfo_data_tools.materialise.output.unit_cells import UnitKeyAmbiguous, bind_unit_key

__all__ = [
    "ResolvedSeries",
    "check_resolved_series",
    "resolve_selectors",
    "series_limit_exhausted",
]

Row = Mapping[str, object]


def _bindings(selector: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    return cast("Sequence[Mapping[str, object]]", selector["bindings"])


def _binding_values(binding: Mapping[str, object]) -> Sequence[str]:
    return cast("Sequence[str]", binding["values"])


@dataclass(frozen=True)
class ResolvedSeries:
    id: str
    coordinates: Coordinates
    rows: tuple[Row, ...]


def series_limit_exhausted(
    *,
    limit: Limit,
    found: str,
    counts: Mapping[str, int],
    kept: str | None,
    offer: str = "",
    pointer: str = "/select",
) -> ResourceExhausted:
    return ResourceExhausted(
        pointer=pointer,
        limit_name=limit.name,
        detail=(
            f"{found}, over the maximum of {limit.cap}; "
            + multiplying_advice(counts, listed=limit.cap, kept=kept)
            + offer
        ),
    )


def resolve_selectors(
    *,
    resolved_frame: ResolvedFrame,
    selectors: Sequence[Mapping[str, object]],
    window: Mapping[str, object] | None,
    limit: Limit = COMPONENT_SERIES_LIMIT,
    offer: Callable[[tuple[ResolvedSeries, ...]], str] | None = None,
) -> tuple[ResolvedSeries, ...]:
    """Resolves `selectors` to series, each once, in selector order.

    The limit is checked after every binding resolves, so a bad binding refuses `binding_invalid`
    first. `offer` is called only on the limit refusal.
    """
    if len(selectors) > MAX_SELECTORS:
        raise ResourceExhausted(
            pointer="/select",
            limit_name="MAX_SELECTORS",
            detail=f"{len(selectors)} selectors exceeds the maximum of {MAX_SELECTORS}",
        )

    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    raw_rows = tuple(cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"]))
    coordinate_columns = dimension_columns(columns=columns)
    facet_names = facet_dimension_names()
    dimension_by_name = {
        dimension.name: dimension for dimension in resolved_frame.structural_view.dimensions
    }

    continuation = resolved_frame.continuation
    groups = group_by_coordinate(columns=columns, rows=raw_rows, continuation=continuation)
    cell_groups = (
        groups
        if continuation is None
        else group_by_coordinate(columns=columns, rows=raw_rows, continuation=None)
    )
    # Membership checks use the full sets, and listings only the capped subset.
    legal_values = {
        column: frozenset(
            value
            for coordinates in cell_groups
            for name, value in coordinates
            if name == column and value is not None
        )
        for column in coordinate_columns
    }

    resolved: list[tuple[Coordinates, tuple[Row, ...]]] = []
    for selector_index, selector in enumerate(selectors):
        if "id" in selector:
            resolved.append(
                _resolve_by_id(
                    selector_index=selector_index,
                    target_id=str(selector["id"]),
                    groups={**cell_groups, **groups},
                )
            )
            continue

        resolved.extend(
            _resolve_by_bindings(
                selector_index=selector_index,
                bindings=_bindings(selector),
                coordinate_columns=coordinate_columns,
                facet_names=facet_names,
                dimension_by_name=dimension_by_name,
                legal_values=legal_values,
                groups=cell_groups
                if _binds_axis(selector=selector, continuation=continuation)
                else groups,
                structural_view=resolved_frame.structural_view,
                labels=resolved_frame.labels,
            )
        )

    unique: dict[Coordinates, tuple[Row, ...]] = {}
    order: list[Coordinates] = []
    for coordinates, rows in resolved:
        if coordinates not in unique:
            unique[coordinates] = rows
            order.append(coordinates)

    def offered() -> str:
        if offer is None:
            return ""
        series = _minted(order=order, rows=unique)
        try:
            check_window(resolved_frame=resolved_frame, series=series, window=window)
        except BindingInvalid:
            return ""
        return offer(series)

    check_resolved_series(coordinates=order, selectors=selectors, limit=limit, offer=offered)
    series = _minted(order=order, rows=unique)
    check_window(resolved_frame=resolved_frame, series=series, window=window)
    return series


def _minted(
    *, order: Sequence[Coordinates], rows: Mapping[Coordinates, tuple[Row, ...]]
) -> tuple[ResolvedSeries, ...]:
    ids = mint_series_ids(coordinates_list=order)
    return tuple(
        ResolvedSeries(id=series_id, coordinates=coordinates, rows=rows[coordinates])
        for series_id, coordinates in zip(ids, order, strict=True)
    )


def _no_offer() -> str:
    return ""


def check_resolved_series(
    *,
    coordinates: Sequence[Coordinates],
    selectors: Sequence[Mapping[str, object]],
    limit: Limit,
    offer: Callable[[], str] = _no_offer,
) -> None:
    """Refuses more series than `limit.cap`. A facet counts only when a selector binds it."""
    if len(coordinates) <= limit.cap:
        return
    bindings = [
        binding for selector in selectors if "id" not in selector for binding in _bindings(selector)
    ]
    bound = {str(binding["dimension"]) for binding in bindings}
    listed = sorted(
        {str(binding["dimension"]) for binding in bindings if len(_binding_values(binding)) > 1}
    )
    facets = facet_dimension_names()
    counts: dict[str, set[object]] = {}
    for one in coordinates:
        for name, value in one:
            # An unbound facet varies only beside another dimension, so it never counts.
            if name not in facets or name in bound:
                counts.setdefault(name, set()).add(value)
    raise series_limit_exhausted(
        limit=limit,
        found=f"the selection resolves to {len(coordinates)} series",
        counts={name: len(values) for name, values in counts.items()},
        kept=listed[0] if len(listed) == 1 else None,
        offer=offer(),
    )


def group_by_coordinate(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    continuation: Continuation | None,
) -> dict[Coordinates, tuple[Row, ...]]:
    """Returned rows keep raw cells, so binding preserves the original unit."""
    groups: dict[Coordinates, list[Row]] = {}
    for coordinates, row in zip(
        series_keys(columns=columns, rows=rows, continuation=continuation), rows, strict=True
    ):
        groups.setdefault(coordinates, []).append(dict(zip(columns, row, strict=True)))
    return {coordinates: tuple(group_rows) for coordinates, group_rows in groups.items()}


def _binds_axis(*, selector: Mapping[str, object], continuation: Continuation | None) -> bool:
    return continuation is not None and any(
        str(binding["dimension"]) == MEASUREMENT_METHOD_COLUMN for binding in _bindings(selector)
    )


def multiplying_advice(counts: Mapping[str, int], *, listed: int, kept: str | None) -> str:
    """What brings a select within `listed` series, naming the dimensions with their counts."""
    multiplying = sorted(
        ((name, count) for name, count in counts.items() if count > 1),
        key=lambda factor: (factor[1], factor[0]),
    )
    named = {name: f"{name} ({count} values)" for name, count in multiplying}
    if not named:
        return f"name at most {listed} series"
    if kept in named:
        others = [text for name, text in named.items() if name != kept]
        if not others:
            return f"{named[kept]} is the series dimension; bind it to at most {listed} values"
        trim = f", and list at most {listed} of its values" if counts[kept] > listed else ""
        return f"bind {_and(others)} to one value, keeping {named[kept]} as the series{trim}"
    if len(named) == 1:
        (only,) = named.values()
        return f"{only} is the series dimension; bind it to at most {listed} values"
    return (
        f"{_and(list(named.values()))} multiply; bind all but one of them to one value, and "
        f"the other to at most {listed} values"
    )


def _and(items: Sequence[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _resolve_by_id(
    *, selector_index: int, target_id: str, groups: Mapping[Coordinates, tuple[Row, ...]]
) -> tuple[Coordinates, tuple[Row, ...]]:
    """Matches ids minted for the full candidate set, so collision-extended ids resolve."""
    order = list(groups)
    ids = mint_series_ids(coordinates_list=order)
    match = next(
        (
            coordinates
            for coordinates, series_id in zip(order, ids, strict=True)
            if series_id == target_id
        ),
        None,
    )
    if match is None:
        raise BindingInvalid(
            pointer="/select",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=f"no series in this frame mints id {target_id!r}",
        )
    return match, groups[match]


def _bound_unit_values(values: Sequence[str], *, held: frozenset[str]) -> tuple[str, ...]:
    """A `unit` binding's values as the frame cells they bind.

    Raises:
        BindingInvalid: A value with no deflation basis matches several bases.
    """
    try:
        return tuple(bind_unit_key(value, held=held) for value in values)
    except UnitKeyAmbiguous as exc:
        raise BindingInvalid(
            pointer=f"/select/{UNIT_COLUMN}",
            dimension=UNIT_COLUMN,
            legal_values=exc.cells,
            truncated=False,
            detail=str(exc),
        ) from exc


def _cell_levels(dimension: str, cell: str) -> frozenset[str]:
    if not is_type_column(dimension):
        return frozenset({cell})
    return levels_of(cell) or frozenset({cell})


def _cell_values(dimension: str, cell: str) -> frozenset[str]:
    """A cell answers to its levels and to itself, since stored intents may bind joined cells such
    as `Country,Place`.
    """
    return _cell_levels(dimension, cell) | {cell}


def _bound_position(dimension: str, cell: str | None, values: tuple[str, ...]) -> int | None:
    if cell is None:
        return None
    answers = _cell_values(dimension, cell)
    return next((index for index, value in enumerate(values) if value in answers), None)


def _resolve_by_bindings(
    *,
    selector_index: int,
    bindings: Sequence[Mapping[str, object]],
    coordinate_columns: Sequence[str],
    facet_names: frozenset[str],
    dimension_by_name: Mapping[str, DimensionView],
    legal_values: Mapping[str, frozenset[str]],
    groups: Mapping[Coordinates, tuple[Row, ...]],
    structural_view: StructuralView,
    labels: Mapping[str, str],
) -> list[tuple[Coordinates, tuple[Row, ...]]]:
    bound_values: dict[str, tuple[str, ...]] = {}
    for _binding_index, binding in enumerate(bindings):
        dimension_name = str(binding["dimension"])
        if dimension_name not in coordinate_columns:
            raise BindingInvalid(
                pointer=f"/select/{escape_pointer_segment(dimension_name)}",
                dimension=dimension_name,
                legal_values=tuple(sorted(coordinate_columns)),
                truncated=False,
                detail=f"{dimension_name!r} is not a dimension this frame declares",
            )
        values = tuple(_binding_values(binding))
        if dimension_name == UNIT_COLUMN:
            values = _bound_unit_values(values, held=legal_values[dimension_name])
        held = frozenset(
            answer
            for cell in legal_values[dimension_name]
            for answer in _cell_values(dimension_name, cell)
        )
        unknown = [value for value in values if value not in held]
        if unknown:
            view = dimension_by_name[dimension_name]
            raise BindingInvalid(
                pointer=f"/select/{escape_pointer_segment(dimension_name)}",
                dimension=dimension_name,
                legal_values=(
                    tuple(
                        sorted(
                            {
                                level
                                for cell in legal_values[dimension_name]
                                for level in _cell_levels(dimension_name, cell)
                            }
                        )
                    )
                    if is_type_column(dimension_name)
                    else view.values
                ),
                truncated=view.truncated,
                detail=f"{dimension_name!r} does not hold value(s) {unknown!r}",
                labels=labels,
            )
        bound_values[dimension_name] = values

    matches = [
        (coordinates, rows)
        for coordinates, rows in groups.items()
        if all(
            _bound_position(dim, dict(coordinates).get(dim), values) is not None
            for dim, values in bound_values.items()
        )
    ]
    matches.sort(
        key=lambda match: tuple(
            cast("int", _bound_position(dim, dict(match[0])[dim], values))
            for dim, values in bound_values.items()
        )
    )
    if not matches:
        raise BindingInvalid(
            pointer="/select",
            dimension="",
            legal_values=(),
            truncated=False,
            detail="this selector's bindings match no series in the frame",
        )
    _check_facet_splits(
        matches=matches,
        unbound_facets=tuple(
            column
            for column in coordinate_columns
            if column in facet_names and column not in bound_values
        ),
        structural_view=structural_view,
        labels=labels,
    )
    return matches


def _check_facet_splits(
    *,
    matches: Sequence[tuple[Coordinates, tuple[Row, ...]]],
    unbound_facets: Sequence[str],
    structural_view: StructuralView,
    labels: Mapping[str, str],
) -> None:
    """Refuses an unbound facet that splits one series."""
    keyed = [
        (tuple(item for item in coordinates if item[0] not in unbound_facets), dict(coordinates))
        for coordinates, _rows in matches
    ]
    for column in unbound_facets:
        held: dict[Coordinates, set[object]] = {}
        for key, values in keyed:
            held.setdefault(key, set()).add(values[column])
        split = next((values for values in held.values() if len(values) > 1), None)
        if split is None:
            continue
        legal = sorted(cast("str", value) for value in split if value is not None)
        capped = tuple(legal[:PER_DIMENSION_LISTING_CAP])
        raise BindingInvalid(
            pointer=f"/select/{escape_pointer_segment(column)}",
            dimension=column,
            legal_values=capped,
            truncated=len(legal) > len(capped),
            detail=(
                f"one series exists under {len(split)} {column!r} values, so select must bind "
                f"{column!r}: bind one value to draw that series once, or list the values to "
                "draw one series for each"
            ),
            structural_view=structural_view,
            labels=labels,
        )


def check_window(
    *,
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    window: Mapping[str, object] | None,
) -> None:
    coverage = resolved_frame.structural_view.coverage
    if window is not None:
        effective: Mapping[str, object] = window
    elif coverage is not None:
        effective = {"start": coverage[0], "end": coverage[1]}
    else:
        return
    start, end = str(effective["start"]), str(effective["end"])
    if any(any(start <= str(row[TIME_PERIOD_COLUMN]) <= end for row in one.rows) for one in series):
        return
    raise BindingInvalid(
        pointer="/window",
        dimension="",
        legal_values=(),
        truncated=False,
        detail=f"window {start}..{end} holds no observation for any selected series",
    )
