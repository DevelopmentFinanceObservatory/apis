"""What a derived build says where it takes together euro amounts from before a place used the euro.

The International Monetary Fund serves the euro amounts of every year. Those of the years before a
place took the euro are its older currency at one fixed rate, so they do not compare places. A step
that takes them together is computed, and its version has one caution, which names every such place of
its own steps and of the calculations it reads.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.reader_words import listed
from dfo_apis.datasets.wire.warnings import (
    CURRENCY_NOT_YET_SHARED,
    CURRENCY_NOT_YET_SHARED_SEVERITY,
    currency_not_yet_shared_message,
)
from dfo_apis.stores.database.v2_versions import Version


def last_years_before(evaluation: Evaluation, *, inputs: Iterable[Version]) -> dict[str, int]:
    """The last year before the euro of each place whose earlier amounts `evaluation` takes together
    with another's, or a calculation among its `inputs` does in years that it has."""
    periods = evaluation.frame.table.column("time_period").unique().to_pylist()
    first = min((int(str(period)[:4]) for period in periods), default=0)
    stated = {
        each["id"]: each["until"]
        for version in inputs
        for warning in cast("list[dict[str, Any]]", version.facts.get("warnings") or ())
        if warning["code"] == CURRENCY_NOT_YET_SHARED
        for each in warning["params"]["places"]
        if each["until"] >= first
    }
    for step in evaluation.steps:
        stated |= step.until
    return dict(sorted(stated.items()))


def currency_caution(
    until: Mapping[str, int], *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    """The `CURRENCY_NOT_YET_SHARED` warning of a version for the places of `until`."""
    places = [
        {"id": place, "label": fields.get(place, {}).get("label") or place, "until": year}
        for place, year in until.items()
    ]
    named = sorted(f"{each['label']} (until {each['until']})" for each in places)
    return {
        "code": CURRENCY_NOT_YET_SHARED,
        "severity": CURRENCY_NOT_YET_SHARED_SEVERITY,
        "detail": currency_not_yet_shared_message(listed(named)),
        "params": {"places": places},
    }


__all__ = ["currency_caution", "last_years_before"]
