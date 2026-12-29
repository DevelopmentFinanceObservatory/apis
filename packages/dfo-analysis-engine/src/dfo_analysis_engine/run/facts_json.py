"""`facts_json`: an engine result, or a part of one, as JSON."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest

from dfo_analysis_engine.kernel.common import FACT_WHEN_KNOWN, FACT_WHEN_SET, NOT_A_FACT
from dfo_analysis_engine.verbs.join import MatchedKeys
from dfo_analysis_engine.verbs.rank import Ranking


def facts_json(value: object, *, top: bool = False) -> object:
    """`value`, an engine result or a part of one, as JSON. A frame is left out
    of the top-level result. A unit is its pin form. Join's matched keys are
    their rows, and a rank's `Ranking` its `EntityRank`s."""
    if isinstance(value, MatchedKeys):
        value = value.rows()
    if isinstance(value, Ranking):
        value = tuple(value)
    if isinstance(value, UnitRequest | ComposedUnit):
        return value.as_json()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {name: facts_json(item) for name, item in _fact_fields(value, top=top)}
    if isinstance(value, Mapping):
        return {str(key): facts_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [facts_json(item) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"no JSON form for {type(value)!r}")


def _fact_fields(value: object, *, top: bool) -> list[tuple[str, object]]:
    """The fields of the dataclass `value` its full JSON states, in field order: all but
    those marked `NOT_A_FACT`, those marked `FACT_WHEN_SET` while empty, those marked
    `FACT_WHEN_KNOWN` while None, and, in the top-level result, its frame."""
    assert dataclasses.is_dataclass(value)
    fields: list[tuple[str, object]] = []
    for item in dataclasses.fields(value):
        held = getattr(value, item.name)
        if top and isinstance(held, Frame):
            continue
        if (
            item.metadata.get(NOT_A_FACT)
            or (item.metadata.get(FACT_WHEN_SET) and not held)
            or (item.metadata.get(FACT_WHEN_KNOWN) and held is None)
        ):
            continue
        fields.append((item.name, held))
    return fields
