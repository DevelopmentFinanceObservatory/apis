"""Classify constraint properties as where, when or how. An exact override wins."""

from __future__ import annotations

from typing import Literal

Axis = Literal["what", "how", "where", "when"]

AXIS_OVERRIDES: dict[str, Axis] = {
    "comparisonRegion": "where",
    "placeOfBirth": "how",
    "placeOfResidenceClassification": "how",
    "placeOfWork": "how",
    "placeCategory": "how",
    "locationType": "how",
    "jurisdiction": "how",
    "computerUsageLocation": "how",
    "internetUsageLocation": "how",
    "dateBuilt": "how",
    "periodOfMilitaryService": "how",
    "instrumentTerm": "how",
    "maturity": "how",
    "commuteTime": "how",
    "accumulationPeriod": "how",
    "extremesOverTime": "how",
}

_PLACE_NAMESPACES: frozenset[str] = frozenset(
    {
        "country",
        "geoId",
        "nuts",
        "wikidataId",
        "Earth",
        "continent",
        "undata-geo",
    }
)

import re as _re  # noqa: E402 — stdlib, after module-level constants

_DATE_RE = _re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


def _dcid_namespace(dcid: str) -> str:
    slash = dcid.find("/")
    return dcid[:slash] if slash != -1 else dcid


def classify_axis(property_dcid: str, observed_values: list[str]) -> Axis:
    if property_dcid in AXIS_OVERRIDES:
        return AXIS_OVERRIDES[property_dcid]

    if not observed_values:
        return "how"

    if any(_DATE_RE.match(v) for v in observed_values):
        return "when"

    place_count = sum(1 for v in observed_values if _dcid_namespace(v) in _PLACE_NAMESPACES)
    place_frac = place_count / len(observed_values)
    if place_frac >= 0.9:
        return "where"

    return "how"
