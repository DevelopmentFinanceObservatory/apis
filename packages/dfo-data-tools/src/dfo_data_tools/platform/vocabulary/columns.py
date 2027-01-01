"""The noun each frame column reads under for a reader, in card headers and download column docs.

Graph role names and column keys never reach a header.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

ROLE_NOUNS: Mapping[str, str] = MappingProxyType(
    {
        "observationAbout": "place",
        "provider": "provider",
        "financingProvider": "provider",
        "financingExtender": "agency",
        "source": "provider",
        "recipient": "recipient",
        "financingRecipient": "recipient",
        "target": "recipient",
        "creditor": "creditor",
        "debtor": "debtor",
    }
)
"""Keyed by role, so a creditor reads "creditor" although `ROLE_AXES` puts it with providers."""

UNKNOWN_ROLE_NOUN = "entity"
_IRREGULAR_PLURALS: Mapping[str, str] = MappingProxyType(
    {"agency": "agencies", UNKNOWN_ROLE_NOUN: "entities"}
)
PROVENANCE_COLUMN = "provenance"
REPORTING_ORGANISATION_COLUMN = "reporting_organisation"
"""Null where a row names no reporter. Outside the frame's grain."""

RESERVED_COLUMN_NOUNS: Mapping[str, str] = MappingProxyType(
    {
        "stat_var": "variable",
        "time_period": "period",
        "value": "value",
        "unit": "unit",
        "status": "status",
        "measurementMethod": "measurement method",
        PROVENANCE_COLUMN: "source dataset",
        REPORTING_ORGANISATION_COLUMN: "reporting organisation",
    }
)


def role_noun(role: str) -> str:
    return ROLE_NOUNS.get(role, UNKNOWN_ROLE_NOUN)


def plural_noun(noun: str) -> str:
    return _IRREGULAR_PLURALS.get(noun, f"{noun}s")


def column_noun(column: str) -> str:
    return RESERVED_COLUMN_NOUNS.get(column) or role_noun(column)


def column_title(column: str) -> str:
    return column_noun(column).capitalize()
