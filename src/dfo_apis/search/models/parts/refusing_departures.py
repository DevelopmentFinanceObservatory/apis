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
"""Departures meaning the answer is to a different question than asked; such an answer fails an
example. With `DATA_DESCRIBING_DEPARTURES` it must cover every `DepartureCode` (a test checks).
"""
