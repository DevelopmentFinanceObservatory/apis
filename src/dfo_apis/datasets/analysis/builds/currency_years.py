"""The caution for a build that takes together euro amounts from before a place used the euro. The
IMF serves those years as the older currency at one fixed rate, so they do not compare places.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.years_read import years_read
from dfo_apis.datasets.wire.warnings import CURRENCY_NOT_YET_SHARED
from dfo_apis.stores.database.v2_versions import Version


def last_years_before(
    evaluation: Evaluation,
    *,
    inputs: Iterable[tuple[Version, frozenset[int]]],
    held: Mapping[int, frozenset[int]],
) -> dict[str, int]:
    """Places are named without years, so one is stated too where the years read include one before
    its euro in which it has no amount.
    """
    stated = {
        each["id"]: each["until"]
        for version, years in inputs
        for warning in cast("list[dict[str, Any]]", version.facts.get("warnings") or ())
        if warning["code"] == CURRENCY_NOT_YET_SHARED
        for each in warning["params"]["places"]
        if each["until"] >= min(years, default=each["until"] + 1)
    }
    taken, _ = years_read(evaluation.tree, held=held)
    for step in evaluation.steps:
        for place, early in step.early_years.items():
            if early.years & taken[step.node]:
                stated[place] = early.until
    return dict(sorted(stated.items()))


__all__ = ["last_years_before"]
