"""The noun each column of a frame reads under, wherever a column is named for a reader: a
card table's headers and a download's column docs.

A role column takes the noun of its graph role name, so `financingRecipient` reads
"recipient" and `creditor` reads "creditor". A role this module does not name reads "entity".
A reserved frame column (`stat_var`, `time_period`, `value`, `unit`, `status`,
`measurementMethod`, `provenance`, `reporting_organisation`) takes its noun. Graph role names and column keys never
reach a header. This standard-library module keeps `dfo_data_tools.assembler` and `dfo_data_tools.materialise` reading one
table.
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
"""The noun per graph role name, keyed by the role so a creditor reads "creditor" while
`dfo_data_tools.platform.vocabulary.roles.ROLE_AXES` places it on the same axis as a provider."""

UNKNOWN_ROLE_NOUN = "entity"
"""The noun of a role column whose role `ROLE_NOUNS` does not name."""

_IRREGULAR_PLURALS: Mapping[str, str] = MappingProxyType(
    {"agency": "agencies", "beneficiary": "beneficiaries", UNKNOWN_ROLE_NOUN: "entities"}
)
"""The plural of each role noun that does not take a plain "s"."""

PROVENANCE_COLUMN = "provenance"
"""The frame column naming each row's source dataset, one of the frame grammar's facet identity
columns (`dfo_frame_grammar.FACET_IDENTITY_COLUMNS`)."""

REPORTING_ORGANISATION_COLUMN = "reporting_organisation"
"""The frame column naming the member provenance that reported a row of a declared dataset,
null where a row names none (`dfo_frame_grammar.REPORTING_ORGANISATION_COLUMN`). It is an
attribute of the observation, outside the frame's grain."""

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
"""The noun per reserved frame column, the frame grammar's own columns and facet identity
columns."""


def role_noun(role: str) -> str:
    """The noun for a role column, `UNKNOWN_ROLE_NOUN` when `ROLE_NOUNS` does not name `role`."""
    return ROLE_NOUNS.get(role, UNKNOWN_ROLE_NOUN)


def plural_noun(noun: str) -> str:
    """The plural of a column noun: "agencies" for "agency", else the noun with an "s"."""
    return _IRREGULAR_PLURALS.get(noun, f"{noun}s")


def column_noun(column: str) -> str:
    """The noun for a frame column: a reserved column's noun, else its role's noun."""
    return RESERVED_COLUMN_NOUNS.get(column) or role_noun(column)


def column_title(column: str) -> str:
    """The header for a frame column, its noun with a capital first letter, such as
    "Recipient" for `financingRecipient` and "Source dataset" for `provenance`."""
    return column_noun(column).capitalize()
