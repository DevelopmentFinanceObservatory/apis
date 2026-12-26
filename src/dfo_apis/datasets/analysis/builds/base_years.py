"""What a derived build says where the base year of the series it combines cannot be checked.

At some places nothing served tells whether two series in constant local currency are at the prices
of one year (`series_prices.base_year_not_checked`). A step that combines them there is computed, and
its version has one caution, which names every such place of its own steps and of the calculations it
reads (`findings.BaseYearNotChecked`).
"""

from __future__ import annotations

from collections.abc import Iterable

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.stores.database.stored_facts import cautions_of
from dfo_apis.stores.database.v2_versions import Version


def places_unchecked(
    evaluation: Evaluation, *, inputs: Iterable[Version], each_place_alone: bool
) -> list[str]:
    """The places at which `evaluation`, or a calculation among its `inputs`, combines series whose
    base year cannot be checked. Where a row rests on the figures of its own place alone
    (`each_place_alone`) and names it, those are the places that have rows."""
    found = frozenset[str]().union(
        *(step.unsure_at for step in evaluation.steps),
        *(each.finding.places for version in inputs for each in cautions_of(version.facts)),
    )
    if found and each_place_alone and PLACE_ROLE in evaluation.frame.columns:
        rows = evaluation.frame.table.column(PLACE_ROLE).unique().to_pylist()
        found &= {bare_dcid(place) for place in rows if place is not None}
    return sorted(found)


__all__ = ["places_unchecked"]
