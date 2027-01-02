"""The two amounts each row of a share was divided from, stated beside its rows. The canonical frame
has the share alone, so a calculation over the version, its cards and its id read no amount.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from dfo_frame_grammar import unit_cell_to_json

from dfo_analysis_engine.paired_verbs.share_of import DividedAmounts
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.serving.builds.facts import EntityFields, unit_of_cells
from dfo_apis.datasets.serving.builds.price_basis import with_written
from dfo_apis.datasets.serving.builds.version_units import VersionUnits
from dfo_apis.stores.database.stored_facts import AMOUNT_COLUMNS


@dataclass(frozen=True, slots=True)
class ShareAmounts:
    """`unit` is `None` where a side names none or the two sides word theirs differently."""

    values: pa.Table
    unit: Mapping[str, Any] | None


def share_amounts(
    divided: DividedAmounts, *, known: FrameFacts, fields: EntityFields
) -> ShareAmounts:
    prices = known.stored_prices
    units = VersionUnits(
        basis_of=with_written(prices, known.written).named_basis(), quotient_prices=prices.one
    )
    part, whole = (
        unit_of_cells(
            [(stat_var, None if unit is None else unit_cell_to_json(unit))],
            fields=fields,
            units=units,
        )
        for stat_var, unit in (
            (divided.part_stat_var, divided.part_unit),
            (divided.whole_stat_var, divided.whole_unit),
        )
    )
    # One unit has two forms where one side is converted to what the other is published in.
    alike = part == whole or (part and whole and part.get("label", part) == whole.get("label"))
    return ShareAmounts(
        values=divided.rows.select(["part", "whole"]).rename_columns(list(AMOUNT_COLUMNS)),
        unit=part if alike else None,
    )


__all__ = ["ShareAmounts", "share_amounts"]
