"""The member walk's reverse read for a five-tuple and slot bindings (`reverse_request`).

`dfo_data_tools.indexes.statvar_members.enumerate` sends it, and the origin catalogue job stores its answer for the
largest base families (`dfo_data_tools.indexes.origin_catalogue.build.walk_table`). The job hashes this module into the
walk table's build identity (`dfo_data_tools.indexes.origin_catalogue.build.job_identity.walk_code`), so a change to the request
rebuilds the table, and an edit elsewhere in the walk does not.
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
"""A slot binding keyed by constraint property, with refs as bare dcids."""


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
    """Return filters for present population type, stat type, qualifier, and concrete
    denominator values. Absent or unresolved arcs require client-side checks.
    Scalar arguments let other five-tuple types reuse this mapping."""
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
    """Return only `value` bindings as reverse-query filters. `set` and `unbound`
    bindings allow multiple values or absence, so confirmation stays client-side."""
    filters: dict[str, str] = {}
    for name, binding in slots.items():
        match binding:
            case ("value", ref):
                filters[name] = ref
    return filters


class ReverseRequest(NamedTuple):
    """The reverse read the member walk sends for a five-tuple: the subjects whose
    `property` arc names `dcid`, narrowed by `filters`."""

    dcid: str
    property: str
    filters: dict[str, str]


def reverse_request(five_tuple: FiveTuple, slots: Mapping[str, SlotBinding]) -> ReverseRequest:
    """The reverse read `dfo_data_tools.indexes.statvar_members.member_groups._reverse_query` sends, subjects by
    `measuredProperty` with safe five-tuple and slot filters. The narrower measured-property arc avoids the much broader
    population axis. The origin catalogue job stores the answer to this request for the
    largest base families (`dfo_data_tools.indexes.origin_catalogue.build.walk_table`), so its key is the walk's by
    construction. Raises `MemberQueryUnanchored` when `measured_property` is absent."""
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
