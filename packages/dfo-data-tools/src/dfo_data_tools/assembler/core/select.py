"""Normalizes flat `select` maps into selector bindings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dfo_data_tools.assembler.core.errors import BindingInvalid, escape_pointer_segment
from dfo_data_tools.assembler.core.ports import StructuralView

__all__ = [
    "canonical_select",
    "check_select_nonempty",
    "check_single_arrayed_dimension",
    "has_arrayed_dimension",
    "normalize_select",
]


def canonical_select(*, select: Mapping[str, object]) -> dict[str, object]:
    """Sorts and dedupes each list. A scalar stays a scalar, since it draws differently from a
    one-value list.
    """
    return {
        dimension: sorted(set(cast("list[str]", value))) if isinstance(value, list) else value
        for dimension, value in select.items()
    }


def normalize_select(*, select: Mapping[str, object]) -> list[dict[str, object]]:
    bindings = [
        {"dimension": dimension, "values": value if isinstance(value, list) else [value]}
        for dimension, value in select.items()
    ]
    return [{"bindings": bindings}]


def check_select_nonempty(*, select: Mapping[str, object], view: StructuralView) -> None:
    """An empty map is schema-valid but would resolve to every series."""
    if not select:
        held = ", ".join(
            f"{dimension.name} ({dimension.total_count} "
            f"{'value' if dimension.total_count == 1 else 'values'})"
            for dimension in view.dimensions
        )
        raise BindingInvalid(
            pointer="/select",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=(f"select must name at least one dimension; this frame's dimensions are {held}"),
        )


def has_arrayed_dimension(*, select: Mapping[str, object]) -> bool:
    return any(isinstance(value, list) for value in select.values())


def check_single_arrayed_dimension(*, select: Mapping[str, object]) -> None:
    """Raises `BindingInvalid` at the lexicographically second arrayed dimension."""
    arrayed = sorted(name for name, value in select.items() if isinstance(value, list))
    if len(arrayed) <= 1:
        return
    offending = arrayed[1]
    raise BindingInvalid(
        pointer=f"/select/{escape_pointer_segment(offending)}",
        dimension=offending,
        legal_values=tuple(arrayed),
        truncated=False,
        detail=(
            f"at most one dimension in select may bind an array of values; "
            f"{arrayed!r} are all arrays"
        ),
    )
