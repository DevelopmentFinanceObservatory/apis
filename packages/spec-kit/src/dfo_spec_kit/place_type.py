"""Place levels and flow parties used to avoid counting the same data twice.

When `options.columns` includes `{role}_type`, apis sorts the place's Data
Commons `typeOf` values and joins them with commas. Earth has `Place`, a
World Bank aggregate has `ProvisionalNode` and `nuts/FI2` has
`AdministrativeArea1,Country,EurostatNUTS1,Region`. If the graph lacks a
type, apis returns an empty cell. Frame role columns forbid empty strings,
so data-mcp writes `UNTYPED`.

`levels_of` returns the place's types except that it excludes `Country`
for places with a Eurostat NUTS type. NUTS divides an EU or EFTA state's
territory. For example, Åland (`nuts/FI2`) has both `Country` and
`EurostatNUTS1`, but Finland's data includes Åland. Hong Kong, Guam and
Greenland have `Country` and `AdministrativeArea1` without a NUTS type.
They count as countries because their sovereign states' data excludes them.

`at_one_level` accepts a single place regardless of type. Multiple places
must share a type in `PLACE_LEVELS` so that ranks and sums count each value
once. This covers countries selected by a level filter or by the fallback
from all places to countries. Other types allow overlap. For example,
`UNGeoRegion` includes both Sub-Saharan Africa and Eastern Africa. Earth
and some countries share `Place`. World Bank groups such as "Low & middle
income" and "Low income" share `ProvisionalNode`.

For flow roles (`financingProvider`, `financingExtender`, `financingRecipient`),
apis fills `{role}_party_kind` (`kind_column`) from its code index. DAC
tables include groups such as "Africa, Total", income groups and the G7.
When summing across parties, exclude `total` rows because they repeat
party data. Add `residual` rows such as "Africa, regional" to `party` rows
because the amounts are separate. If the code index lacks a kind, apis
returns an empty cell and data-mcp writes `UNTYPED`.

`{role}_party_class` (`class_column`) gives the `PartyClass` of each party,
either `official` or `private` (such as a foundation or national lottery).
Residuals have class `residual`. A total takes the class shared by all its
parties or an empty cell (`UNTYPED`) for mixed classes.

`{role}_party_whole` (`whole_column`) is `WHOLE_CELL` for totals covering
a full population in the dataset and year, and `false` otherwise. Whole
totals on one axis cover disjoint classes, so a role consisting solely of
whole totals can be summed.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from types import MappingProxyType
from typing import Literal, get_args

# The subject role a place-less request leaves open.
PLACE_ROLE = "observationAbout"

# The frame column each flow axis of a spec's identity is served in. DAC1, DAC2A, DAC2B, the CRS
# and IDS all spell their giving and receiving sides so.
FLOW_ROLE_COLUMNS: Mapping[str, str] = MappingProxyType(
    {"origin": "financingProvider", "destination": "financingRecipient"}
)
# The roles whose parties have a kind: the flow columns, and IATI's `financingExtender`, the
# agency that extends the funds, on the origin axis beside `financingProvider`. A frame names
# a role column by the role its indicators declare, so an IATI frame contains `financingExtender`.
PARTY_ROLES: frozenset[str] = frozenset(
    {*FLOW_ROLE_COLUMNS.values(), "financingExtender"}
)

# The population a search names for the total across each flow party role's whole side.
WHOLE_SIDE_POPULATIONS: Mapping[str, str] = MappingProxyType(
    {
        "financingExtender": "all donors",
        "financingProvider": "all donors",
        "financingRecipient": "all recipients",
    }
)

# Every role a `{role}_type` column can describe, in sorted order.
TYPED_ROLES: tuple[str, ...] = tuple(sorted({PLACE_ROLE, *PARTY_ROLES}))

# What a place with no type, or a party with no kind, is written as in its enrichment column.
UNTYPED = "untyped"

# The levels a place-level filter keeps, by Data Commons type: types whose places do not contain
# one another.
PlaceLevel = Literal[
    "Country",
    "Continent",
    "AdministrativeArea1",
    "AdministrativeArea2",
    "City",
    "EurostatNUTS1",
    "EurostatNUTS2",
    "EurostatNUTS3",
]
PLACE_LEVELS: frozenset[str] = frozenset(get_args(PlaceLevel))

_COUNTRY = "Country"
_NUTS = frozenset({"EurostatNUTS1", "EurostatNUTS2", "EurostatNUTS3"})
_SEPARATOR = ","

# The kinds apis serves in `{role}_party_kind`. A total includes other parties' data.
PartyKind = Literal["party", "residual", "total"]
PARTY_KINDS: frozenset[str] = frozenset(get_args(PartyKind))
TOTAL_KIND: PartyKind = "total"

# The classes apis serves in a `{role}_party_class` cell: a party's `official` or `private`, a
# residual's `residual`. A whole total lists the classes it contains in full.
PartyClass = Literal["official", "private", "residual"]
PRIVATE_CLASS: PartyClass = "private"

# The `{role}_party_whole` cell of a total containing a whole population. Every other row's is
# `false`.
WHOLE_CELL = "true"

_ENRICHMENT_SUFFIXES = ("_type", "_party_kind", "_party_class", "_party_whole")


def type_column(role: str) -> str:
    """The enrichment column naming each `role` place's types: `observationAbout_type`."""
    return f"{role}_type"


def kind_column(role: str) -> str:
    """The enrichment column naming each `role` party's kind: `financingRecipient_party_kind`."""
    return f"{role}_party_kind"


def class_column(role: str) -> str:
    """The enrichment column naming each `role` party's class: `financingProvider_party_class`."""
    return f"{role}_party_class"


def whole_column(role: str) -> str:
    """The enrichment column marking each `role` total that contains a whole population:
    `financingProvider_party_whole`."""
    return f"{role}_party_whole"


def enrichment_columns(role: str) -> tuple[str, str, str, str]:
    """The columns that can describe `role`'s places: its type, kind, class and whole column."""
    return type_column(role), kind_column(role), class_column(role), whole_column(role)


def enrichment_role(column: str, *, roles: Collection[str]) -> str | None:
    """The role among `roles` one of whose enrichment columns (`enrichment_columns`)
    `column` is, or None when it is none of them."""
    for suffix in _ENRICHMENT_SUFFIXES:
        role = column.removesuffix(suffix)
        if role != column and role in roles:
            return role
    return None


def levels_of(cell: str) -> frozenset[str]:
    """The levels the place one `{role}_type` cell describes sits at: its types, less `Country`
    when a Eurostat NUTS type is among them. None for `UNTYPED`."""
    if cell == UNTYPED:
        return frozenset()
    types = frozenset(part for part in cell.split(_SEPARATOR) if part)
    return types - {_COUNTRY} if types & _NUTS else types


def at_one_level(cells: Collection[str], *, place_count: Callable[[], int]) -> bool:
    """Whether the places a `{role}_type` column describes sit at one level.

    `cells` are the column's distinct cells and `place_count` counts the distinct places in
    its role column. Places whose cells share a level in `PLACE_LEVELS` sit at one level, and
    so does one place alone, whatever its cell. A place has one cell, so `place_count` is
    called only when a single cell with no shared level leaves the number of places open.
    """
    if not cells or frozenset.intersection(
        *(levels_of(cell) & PLACE_LEVELS for cell in cells)
    ):
        return True
    return len(cells) == 1 and place_count() == 1
