from __future__ import annotations

from typing import Final

from dfo_apis.search.models.terms.vocab import DepartureCode

__all__ = [
    "REFUSING_DEPARTURES",
]


REFUSING_DEPARTURES: Final[frozenset[DepartureCode]] = frozenset(
    {
        "closest_match",
        "measure_not_applied",
        "answer_unconfirmed",
        "operation_not_applied",
        "breakdown_not_applied",
        "entity_unavailable",
        "member_unavailable",
        "year_unavailable",
        "direction_discarded",
        "organisation_read_as_source",
    }
)
"""Departures that say the answer is for a different question than the
sentence asked: another measure, a difference the check of the answer found, no operation, no breakdown, a place, variable or
year without values, a dropped direction, an organisation named as a party read as the
source. An answer carrying one fails the example
(`departed`). Together with `DATA_DESCRIBING_DEPARTURES` this is every
`DepartureCode`, so a code added to the vocabulary fails a test until it is
put on a side."""
