"""Which cautions of its inputs a calculation repeats beside its own. Publication alone drops the
repeated ones.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from dfo_apis.datasets.serving.builds.facts import CODES_WITHOUT_DATA
from dfo_apis.datasets.shared_amounts import AMOUNTS_OVERLAP
from dfo_apis.datasets.wire.warnings import (
    PLACES_OR_DONORS_OVERLAP,
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
)
from dfo_apis.stores.database.stored_facts import Caution, FindingKind, Statement


def without_repeats(facts: Mapping[str, object]) -> Mapping[str, object]:
    statement = Statement.of(facts)
    own = [each for each in statement.cautions if not each.finding.passed_on]
    passed_on = [each for each in statement.cautions if each.finding.passed_on]
    kept = beside_own(passed_on, own)
    if len(kept) == len(passed_on):
        return facts
    return replace(statement, cautions=[*own, *kept]).over(facts)


def beside_own(passed_on: Sequence[Caution], own: Sequence[Caution]) -> list[Caution]:
    codes = {each.warning["code"] for each in (*own, *passed_on)}
    repeated = {what for each in own if (what := _what(each.warning)) is not None}
    return [
        each
        for each in passed_on
        if _what(each.warning) not in repeated
        # A value that adds reporters already says the rows have several.
        and not (each.warning["code"] == REPORTERS_COMBINED and REPORTERS_SUMMED in codes)
    ]


def lacks_codes(caution: Mapping[str, Any]) -> bool:
    return caution.get("params", {}).get("reasons") == [CODES_WITHOUT_DATA]


def _what(warning: Mapping[str, Any]) -> tuple[str, str] | None:
    """What `warning` is about, where a calculation and its input can state the same. Any other
    names steps of one definition.
    """
    match warning["code"]:
        case code if code == REPORTERS_SUMMED:
            return code, ""
        case code if code in (AMOUNTS_OVERLAP, PLACES_OR_DONORS_OVERLAP):
            # The two that overlap are the same in another year under another name. A check that
            # could not be made names none. One series pair can have several kinds of fault.
            params = warning.get("params", {})
            members = sorted({each["id"] for each in params.get("members", ())})
            return (code, json.dumps([params.get("check"), members])) if members else None
        case code if code == FindingKind.MEASURES_MIXED or lacks_codes(warning):
            return code, json.dumps(warning.get("params"), sort_keys=True)
    return None


__all__ = ["beside_own", "lacks_codes", "without_repeats"]
