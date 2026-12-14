"""Measure nouns for IDS and WEO indicators. The nouns for the denominators their ratios use
are `dfo_data_tools.indexes.unit_words.unit_class.denominator_noun`.

OECD CRS and ONE imputed partitions take their partition label
(`measure_label_for_partition`). Other indicators take the code index's measure nouns
(`MeasureIndex.nouns`), authored beside the partition labels in
`code_index/declarations.py`. Without one a heading would read the graph name, which
includes the unit inside it: "Debt service on external debt (current US$)", "Gross
domestic product (GDP), Per capita, purchasing power parity (PPP) international dollar,
ICP benchmarks 2017-2021". `measure_noun` gives "external debt service" and "GDP"
instead. The unit (`dfo_data_tools.indexes.unit_words.unit_class`) includes "per capita", "PPP
international dollars" and the share base.
"""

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
    """An authored noun, the measure axes it states, and the code pairs its text names.

    `axes` uses `ResolvedSpec.measure_label_axes`' vocabulary (`populationType`,
    `measuredProperty`, `statType`, or a constraint-property dcid). A renderer adds them
    to `measure_label_axes`, so no how clause repeats what the noun says ("for servicing
    payment" after "external debt service"). `named_values` are the entry's
    `MeasurePartitionLabel.named_values`.
    """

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
    """The code index's noun for a measure (`MeasureIndex.nouns`), or `None` when no entry
    covers it.

    Args:
        population_type: the shape's `populationType` dcid.
        measured_property: the shape's `measuredProperty` dcid.
        stat_type: the shape's `statType` dcid.
        constraints: constraint values every served member shares, property dcid to
            value dcid. A property the members disagree on is left out.

    Returns:
        The most specific entry whose every pair the measure includes. GDP at purchasing
        power parity matches the entry that also states `currencyConversionBasis`, so
        that axis is consumed.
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
