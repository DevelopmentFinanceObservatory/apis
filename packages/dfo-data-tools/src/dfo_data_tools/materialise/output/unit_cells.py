"""Reads a frame1 `unit` cell in its JSON form: null, a ref, a converted unit or a composed unit."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import cast, get_args

from dfo_frame_grammar import DeflationBasis
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest
from dfo_spec_kit.identity import canonicalize

__all__ = [
    "UnitKeyAmbiguous",
    "bind_unit_key",
    "composed_unit_sides",
    "composed_unit_words",
    "shared_unit_key",
    "unit_cell_text",
    "unit_identity",
    "unit_key_text",
    "units_by_identity",
]


def composed_unit_sides(unit: object) -> tuple[object, object] | None:
    if isinstance(unit, Mapping) and "numerator" in unit:
        composed = cast("Mapping[str, object]", unit)
        return composed["numerator"], composed["denominator"]
    return None


def composed_unit_words(unit: object) -> tuple[str, str] | None:
    """For display only: a unit is matched and selected by its key text."""
    sides = composed_unit_sides(unit)
    if sides is None:
        return None
    numerator, denominator = sides
    return _side_words(numerator), _side_words(denominator)


def _side_words(side: object) -> str:
    if isinstance(side, str):
        return side
    part = cast("Mapping[str, object]", side)
    return cast("str", part["label"]) if "label" in part else unit_key_text(part)


def unit_cell_text(cell: UnitRequest | ComposedUnit) -> str:
    return canonicalize(cell.as_json()).decode("utf-8")


def unit_key_text(unit: Mapping[str, object]) -> str:
    """The text a converted or composed cell is grouped and displayed by.

    Distinct deflation bases keep distinct keys.
    """
    if composed_unit_sides(unit) is not None:
        return canonicalize(dict(unit)).decode("utf-8")
    parts = (unit["currency"], unit["prices"], unit.get("base_year"), unit.get("deflation_basis"))
    return "/".join(str(part) for part in parts if part is not None)


def shared_unit_key(*, cells: Sequence[object]) -> str | None:
    """The key a string cell shares with a converted or composed one, such as `USD/current`.

    Grouping by key text would merge them, so such a frame is refused.
    """
    refs = {cell for cell in cells if isinstance(cell, str)}
    if not refs:
        return None
    for cell in cells:
        if isinstance(cell, Mapping):
            key = unit_key_text(cast("Mapping[str, object]", cell))
            if key in refs:
                return key
    return None


_DEFLATION_BASES: frozenset[str] = frozenset(get_args(DeflationBasis))


class UnitKeyAmbiguous(ValueError):
    """`cells` are the candidate key texts, sorted."""

    def __init__(self, key: str, *, cells: Sequence[str]) -> None:
        super().__init__(
            f"unit {key!r} names no deflation basis, and the frame holds it under "
            f"{len(cells)}: {', '.join(cells)}"
        )
        self.key = key
        self.cells = tuple(cells)


def bind_unit_key(key: str, *, held: Collection[str]) -> str:
    """The frame cell key that a unit key binds among `held`.

    A held key binds itself. A constant-price key without its basis binds the one held cell that
    differs only by basis, and is returned unchanged when none does. Select matching and export
    coordinate matching must both use this.

    Raises:
        UnitKeyAmbiguous: the frame has the unit under more than one basis.
    """
    if key in held:
        return key
    cells = sorted(cell for cell in held if _without_basis(cell) == key)
    if len(cells) > 1:
        raise UnitKeyAmbiguous(key, cells=cells)
    return cells[0] if cells else key


def _without_basis(cell: str) -> str | None:
    if cell.startswith("{"):
        unit = json.loads(cell)
        sides = composed_unit_sides(unit)
        if sides is None:
            return None
        numerator, denominator = (_side_without_basis(side) for side in sides)
        if (numerator, denominator) == sides:
            return None
        return canonicalize({**unit, "numerator": numerator, "denominator": denominator}).decode(
            "utf-8"
        )
    parts = cell.split("/")
    if len(parts) > 2 and parts[1] == "constant" and parts[-1] in _DEFLATION_BASES:
        return "/".join(parts[:-1])
    return None


def _side_without_basis(side: object) -> object:
    if isinstance(side, Mapping) and "deflation_basis" in side:
        return {name: value for name, value in side.items() if name != "deflation_basis"}
    return side


def unit_identity(
    *, series_id: object, payload_unit: object, frame_unit_keys: Mapping[str, object] | None
) -> tuple[str, object]:
    """The value two observation groups' units are compared by on a card.

    Payload units are labels, and two units can share one, so the frame's unit key wins where
    stored.
    """
    if frame_unit_keys is not None and series_id in frame_unit_keys:
        return "frame", frame_unit_keys[cast("str", series_id)]
    return "payload", json.dumps(payload_unit, sort_keys=True)


def units_by_identity(
    *,
    entries: Iterable[tuple[object, object]],
    frame_unit_keys: Mapping[str, object] | None,
) -> dict[tuple[tuple[str, object], str], object]:
    """More than one key means the units differ, by cell or by payload unit."""
    return {
        (
            unit_identity(
                series_id=series_id, payload_unit=payload_unit, frame_unit_keys=frame_unit_keys
            ),
            json.dumps(payload_unit, sort_keys=True),
        ): payload_unit
        for series_id, payload_unit in entries
    }
