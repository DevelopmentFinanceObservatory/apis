"""The two amounts that each row of a share was divided from, which a version states beside its rows
where they are rows of a share: its last step is one, or filters or ranks the rows of one and keeps
their values (`Evaluation.divided`).

The canonical frame has the share alone, so a calculation over the version, a card on it and its id
read no amount. The files that a reader gets have the two as columns (`files.CsvEnrichment.amounts`),
the preview has them as members, and the facts state their unit once.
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
    """The `values` of `AMOUNT_COLUMNS`, one row for each row of the version, and their one `unit`,
    `None` where a side names none or the two sides have other words for theirs."""

    values: pa.Table
    unit: Mapping[str, Any] | None


def share_amounts(
    divided: DividedAmounts, *, known: FrameFacts, fields: EntityFields
) -> ShareAmounts:
    """What a version states of `divided`. `known` is what is known of the frame of the share, and
    `fields` has the names of the units."""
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
