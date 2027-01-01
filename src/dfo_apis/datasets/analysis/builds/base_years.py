"""The caution for a build that combines series whose base year cannot be checked at some places
(`series_prices.base_year_not_checked`). It is still computed.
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
    """With `each_place_alone`, the places are those that have rows."""
    found = frozenset[str]().union(
        *(step.unsure_at for step in evaluation.steps),
        *(each.finding.places for version in inputs for each in cautions_of(version.facts)),
    )
    if found and each_place_alone and PLACE_ROLE in evaluation.frame.columns:
        rows = evaluation.frame.table.column(PLACE_ROLE).unique().to_pylist()
        found &= {bare_dcid(place) for place in rows if place is not None}
    return sorted(found)


__all__ = ["places_unchecked"]
