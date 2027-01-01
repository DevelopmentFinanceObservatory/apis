"""The member walk's reverse read. The catalogue job hashes this module into the walk table's build
identity (`walk_code`), so changing the request rebuilds the table.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NamedTuple

from dfo_data_tools.indexes.statvar_members.types import FiveTuple

type SlotBinding = (
    tuple[Literal["value"], str]
    | tuple[Literal["set"], tuple[str, ...]]
    | tuple[Literal["unbound"]]
)


class MemberQueryUnanchored(Exception):
    """`measured_property` must anchor the reverse query."""

    def __init__(self, five_tuple: FiveTuple) -> None:
        self.five_tuple = five_tuple
        super().__init__(f"{five_tuple!r} names no measured_property to anchor the reverse query")


def five_tuple_reverse_filters(
    *,
    population_type: str | None,
    stat_type: str | None,
    measurement_qualifier: str | None,
    measurement_denominator: str | None,
) -> dict[str, str]:
    """Absent or unresolved arcs need client-side checks."""
    filters: dict[str, str] = {}
    if population_type:
        filters["populationType"] = population_type
    if stat_type:
        filters["statType"] = stat_type
    if measurement_qualifier:
        filters["measurementQualifier"] = measurement_qualifier
    if measurement_denominator:
        filters["measurementDenominator"] = measurement_denominator
    return filters


def safe_slot_filters(slots: Mapping[str, SlotBinding]) -> dict[str, str]:
    """`set` and `unbound` allow several values or absence, so they are confirmed client-side."""
    filters: dict[str, str] = {}
    for name, binding in slots.items():
        match binding:
            case ("value", ref):
                filters[name] = ref
    return filters


class ReverseRequest(NamedTuple):
    dcid: str
    property: str
    filters: dict[str, str]


def reverse_request(five_tuple: FiveTuple, slots: Mapping[str, SlotBinding]) -> ReverseRequest:
    """Subjects by `measuredProperty`, a much narrower arc than population. Raises
    `MemberQueryUnanchored`.
    """
    if five_tuple.measured_property is None:
        raise MemberQueryUnanchored(five_tuple)
    filters = five_tuple_reverse_filters(
        population_type=five_tuple.population_type,
        stat_type=five_tuple.stat_type,
        measurement_qualifier=five_tuple.measurement_qualifier,
        measurement_denominator=five_tuple.measurement_denominator,
    )
    filters.update(safe_slot_filters(slots))
    return ReverseRequest(
        dcid=five_tuple.measured_property, property="measuredProperty", filters=filters
    )


__all__ = [
    "MemberQueryUnanchored",
    "ReverseRequest",
    "SlotBinding",
    "five_tuple_reverse_filters",
    "reverse_request",
    "safe_slot_filters",
]
