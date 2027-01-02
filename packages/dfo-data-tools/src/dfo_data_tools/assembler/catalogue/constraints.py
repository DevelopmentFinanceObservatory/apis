"""Versioned checks on a resolved payload beyond JSON Schema. Their pointers address the component
subtree.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_data_tools.materialise.output.unit_cells import unit_identity


@dataclass(frozen=True)
class ConstraintFailure:
    """Keeps this module from knowing `ConstraintViolation`."""

    pointer: str
    detail: str
    fix: str


@dataclass(frozen=True)
class ConstraintSpec:
    constraint_id: str
    encoding_classes: tuple[str, ...]
    component_types: tuple[str, ...]
    check: Callable[[Mapping[str, object]], ConstraintFailure | None]


def _mapping(obj: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Treats an explicit `null` like an absent key."""
    return cast("Mapping[str, object]", obj.get(key) or {})


def _sequence(obj: Mapping[str, object], key: str) -> Sequence[Mapping[str, object]]:
    return cast("Sequence[Mapping[str, object]]", obj.get(key) or ())


def _value_axis_key(component: Mapping[str, object]) -> str:
    return "value_axis" if component.get("type") == "bar_chart" else "y_axis"


def _log_scale_requires_positive_values(context: Mapping[str, object]) -> ConstraintFailure | None:
    component = _mapping(context, "component")
    axis_key = _value_axis_key(component)
    value_axis = _mapping(component, axis_key)
    if value_axis.get("scale") != "log":
        return None
    range_ = _mapping(value_axis, "range")
    range_min = cast("float | None", range_.get("min"))
    if range_min is not None and range_min <= 0:
        return ConstraintFailure(
            pointer=f"/component/{axis_key}/range/min",
            detail=f"log scale invalid: authored range.min {range_min} is at or below zero",
            fix="raise range.min above zero or drop the authored bound",
        )
    for series in _sequence(component, "series"):
        for point in _sequence(series, "points"):
            value = cast("float | None", point.get("value"))
            if value is not None and value <= 0:
                return ConstraintFailure(
                    pointer=f"/component/{axis_key}/scale",
                    detail=f"log scale invalid, series {series.get('id')} contains value {value}",
                    fix="filter the series or keep the scale linear",
                )
    return None


def _range_contains_visible_data(context: Mapping[str, object]) -> ConstraintFailure | None:
    """Data is excluded with `select` or `window`, which discloses it."""
    component = _mapping(context, "component")
    axis_key = _value_axis_key(component)
    value_axis = _mapping(component, axis_key)
    range_ = _mapping(value_axis, "range")
    range_min = cast("float | None", range_.get("min"))
    range_max = cast("float | None", range_.get("max"))
    if range_min is None and range_max is None:
        return None
    for series in _sequence(component, "series"):
        for point in _sequence(series, "points"):
            value = cast("float | None", point.get("value"))
            if value is None:
                continue
            if range_min is not None and value < range_min:
                return ConstraintFailure(
                    pointer=f"/component/{axis_key}/range/min",
                    detail=(
                        f"authored range.min {range_min} excludes visible value {value} "
                        f"in series {series.get('id')}"
                    ),
                    fix="lower range.min to contain the value, or clear the bound",
                )
            if range_max is not None and value > range_max:
                return ConstraintFailure(
                    pointer=f"/component/{axis_key}/range/max",
                    detail=(
                        f"authored range.max {range_max} excludes visible value {value} "
                        f"in series {series.get('id')}"
                    ),
                    fix="raise range.max to contain the value, or clear the bound",
                )
    return None


def _comparable_units_required(context: Mapping[str, object]) -> ConstraintFailure | None:
    """Series on one value axis need identical units, price basis and base year included, as
    presentation converts none.

    Units compare by `unit_keys`, since two units can have the same label.
    """
    component = _mapping(context, "component")
    series_list = _sequence(component, "series")
    if len(series_list) < 2:
        return None
    unit_keys = cast("Mapping[str, object] | None", context.get("unit_keys"))

    def identity(series: Mapping[str, object]) -> tuple[str, object]:
        return unit_identity(
            series_id=series.get("id"), payload_unit=series.get("unit"), frame_unit_keys=unit_keys
        )

    first = series_list[0]
    first_key = identity(first)
    for series in series_list[1:]:
        if identity(series) != first_key:
            return ConstraintFailure(
                pointer="/component/series",
                detail=(
                    f"series {first.get('id')} and {series.get('id')} do not share a "
                    "commensurable unit"
                ),
                fix="convert upstream to a common unit, or split into separate charts",
            )
    return None


def _bar_zero_in_domain(context: Mapping[str, object]) -> ConstraintFailure | None:
    """A bounded linear range without zero misstates bar ratios, and a log scale has no zero."""
    component = _mapping(context, "component")
    value_axis = _mapping(component, "value_axis")
    if value_axis.get("scale") == "log":
        return ConstraintFailure(
            pointer="/component/value_axis/scale",
            detail="a bar renders its length from a zero baseline, and a log scale has no zero",
            fix="use a linear scale",
        )
    range_ = _mapping(value_axis, "range")
    range_min = cast("float | None", range_.get("min"))
    range_max = cast("float | None", range_.get("max"))
    if range_min is None or range_max is None:
        return None
    if range_min <= 0 <= range_max:
        return None
    return ConstraintFailure(
        pointer="/component/value_axis/range",
        detail=(
            f"bar_chart authored range [{range_min}, {range_max}] excludes zero; a bar drawn "
            "from a non-zero baseline misrepresents the magnitude it encodes"
        ),
        fix="widen the authored range to include zero, or clear the bound to render from zero",
    )


CONSTRAINT_REGISTRY: tuple[ConstraintSpec, ...] = (
    ConstraintSpec(
        constraint_id="log_scale_requires_positive_values",
        encoding_classes=("position",),
        component_types=(),
        check=_log_scale_requires_positive_values,
    ),
    ConstraintSpec(
        constraint_id="range_contains_visible_data",
        encoding_classes=("position",),
        component_types=(),
        check=_range_contains_visible_data,
    ),
    ConstraintSpec(
        constraint_id="comparable_units_required",
        encoding_classes=("position",),
        component_types=(),
        check=_comparable_units_required,
    ),
    ConstraintSpec(
        constraint_id="bar_zero_in_domain",
        encoding_classes=(),
        component_types=("bar_chart",),
        check=_bar_zero_in_domain,
    ),
)
"""`bar_zero_in_domain` is keyed by component type because only bars encode magnitude from zero."""
