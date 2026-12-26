"""What a derived build says where the base year of the series it combines cannot be checked.

At some places nothing served tells whether two series in constant local currency are at the prices
of one year (`series_prices.base_year_not_checked`). A step that combines them there is computed, and
its version has one caution, which names every such place of its own steps and of the calculations it
reads (`BASE_YEAR_UNCHECKED`). No route serves that member.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE
from dfo_apis.datasets.analysis.builds.reader_words import listed
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.wire.shared_amounts import (
    AMOUNTS_OVERLAP,
    AMOUNTS_OVERLAP_SEVERITY,
    base_year_unchecked_message,
)
from dfo_apis.stores.database.v2_versions import Version

BASE_YEAR_UNCHECKED = "base_year_unchecked"
"""The member of a version's facts with the `places` its caution is about, and the caution's
`detail`."""


def places_unchecked(
    evaluation: Evaluation, *, inputs: Iterable[Version], each_place_alone: bool
) -> list[str]:
    """The places at which `evaluation`, or a calculation among its `inputs`, combines series whose
    base year cannot be checked. Where a row rests on the figures of its own place alone
    (`each_place_alone`) and names it, those are the places that have rows."""
    found = frozenset[str]().union(
        *(step.unsure_at for step in evaluation.steps),
        *(_stated(version).get("places", ()) for version in inputs),
    )
    if found and each_place_alone and PLACE_ROLE in evaluation.frame.columns:
        rows = evaluation.frame.table.column(PLACE_ROLE).unique().to_pylist()
        found &= {bare_dcid(place) for place in rows if place is not None}
    return sorted(found)


def base_year_caution(
    places: Sequence[str], *, fields: Mapping[str, Mapping[str, str]], two_series: bool
) -> dict[str, object]:
    """The `AMOUNTS_OVERLAP` warning of a version that combines series at `places`."""
    names = sorted(fields.get(place, {}).get("label") or place for place in places)
    return {
        "code": AMOUNTS_OVERLAP,
        "severity": AMOUNTS_OVERLAP_SEVERITY,
        "detail": base_year_unchecked_message(listed(names), two_series=two_series),
    }


def is_base_year_caution(warning: Mapping[str, Any], version: Version) -> bool:
    """Whether `warning`, of `version`, is its caution of a base year."""
    stated = _stated(version)
    return bool(stated) and warning["detail"] == stated["detail"]


def _stated(version: Version) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", version.facts.get(BASE_YEAR_UNCHECKED) or {})


__all__ = [
    "BASE_YEAR_UNCHECKED",
    "base_year_caution",
    "is_base_year_caution",
    "places_unchecked",
]
