"""Measure nouns for IDS and WEO indicators, authored because graph names include the unit."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.model.types import label_for_pairs

_POPULATION: Final = "populationType"
_PROPERTY: Final = "measuredProperty"
_STAT_TYPE: Final = "statType"


@dataclass(frozen=True, slots=True)
class MeasureNoun:
    """`axes` are the measure axes the noun states, so no how clause repeats them."""

    noun: str
    axes: tuple[str, ...]
    named_values: tuple[tuple[str, str], ...] = ()


def measure_noun(
    *,
    population_type: str | None,
    measured_property: str | None,
    stat_type: str | None,
    constraints: Mapping[str, str],
) -> MeasureNoun | None:
    """The most specific declared noun whose every pair the measure includes, or None.

    `constraints` are the values every served member shares.
    """
    pairs = [
        (_POPULATION, population_type),
        (_PROPERTY, measured_property),
        (_STAT_TYPE, stat_type),
        *constraints.items(),
    ]
    match = label_for_pairs(pairs, get_measure_index().nouns)
    if match is None:
        return None
    uncovered = frozenset(match.uncovered)
    axes = tuple(
        axis for axis, value in pairs if value is not None and (axis, value) not in uncovered
    )
    return MeasureNoun(noun=match.label, axes=axes, named_values=match.named_values)
