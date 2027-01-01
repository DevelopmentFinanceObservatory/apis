"""Place types and party kinds: the columns apis enriches a role column with, and the level a row is
at.

A place sits at each of its types, except that one with a Eurostat NUTS type is not a `Country`,
since its numbers are inside an EU or EFTA state's (Åland inside Finland's). Only types in
`PLACE_LEVELS` are levels, as places of other types can contain one another.

A party total includes other parties' numbers, so a sum across a flow role omits it. A residual
includes data absent from every other party, so a sum adds it. Whole totals on one axis cover
disjoint party classes.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from types import MappingProxyType
from typing import Literal, get_args

from dfo_spec_kit.registry import FLOW_ROLE_AXES

PLACE_ROLE = "observationAbout"

FLOW_ROLE_COLUMNS: Mapping[str, str] = MappingProxyType(
    {"origin": "financingProvider", "destination": "financingRecipient"}
)
# IATI's `financingExtender` is on the origin axis beside `financingProvider`.
PARTY_ROLES: frozenset[str] = frozenset({*FLOW_ROLE_COLUMNS.values(), "financingExtender"})

IdentityAxis = Literal["origin", "destination", "place"]

# A key outside this table forms a separate axis.
_IDENTITY_KEY_AXES: dict[str, IdentityAxis] = {
    PLACE_ROLE: "place",
    "origin": "origin",
    "destination": "destination",
    **FLOW_ROLE_AXES,
}
IDENTITY_KEY_AXES: Mapping[str, IdentityAxis] = MappingProxyType(_IDENTITY_KEY_AXES)

AXIS_WORDS: Mapping[IdentityAxis, str] = MappingProxyType(
    {"origin": "provider", "destination": "recipient", "place": "place"}
)
_CLASS_SUFFIX = "_party_class"
_FLOW_WORDS = frozenset({AXIS_WORDS["origin"], AXIS_WORDS["destination"]})
CLASS_WORDS: Mapping[str, str] = MappingProxyType(
    {f"{word}{_CLASS_SUFFIX}": word for word in sorted(_FLOW_WORDS)}
)
TYPE_WORDS: Mapping[str, str] = MappingProxyType(
    {f"{word}_type": word for word in sorted(AXIS_WORDS.values())}
)
ATTRIBUTE_WORDS: Mapping[str, str] = MappingProxyType({**CLASS_WORDS, **TYPE_WORDS})

WHOLE_SIDE_POPULATIONS: Mapping[str, str] = MappingProxyType(
    {
        "financingExtender": "all donors",
        "financingProvider": "all donors",
        "financingRecipient": "all recipients",
    }
)

TYPED_ROLES: tuple[str, ...] = tuple(sorted({PLACE_ROLE, *PARTY_ROLES}))

# data-mcp writes an empty type or kind as this, since a role column has no empty string.
UNTYPED = "untyped"

# Types whose places do not contain one another.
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

COUNTRY_LEVEL = "Country"
_NUTS = frozenset({"EurostatNUTS1", "EurostatNUTS2", "EurostatNUTS3"})
_SEPARATOR = ","
# Two places typed `Country` can overlap, as a former state and its successors do.
LEVELS_IN_COUNTRIES: frozenset[str] = PLACE_LEVELS - {COUNTRY_LEVEL, "Continent"}

PartyKind = Literal["party", "residual", "total"]
PARTY_KINDS: frozenset[str] = frozenset(get_args(PartyKind))
TOTAL_KIND: PartyKind = "total"

# A total's cell is the class all its parties share, empty when they differ.
PartyClass = Literal["official", "private", "residual"]
PRIVATE_CLASS: PartyClass = "private"

PARTY_CLASSES: tuple[str, ...] = get_args(PartyClass)

WHOLE_CELL = "true"

_TYPE_SUFFIX = "_type"
_ENRICHMENT_SUFFIXES = (_TYPE_SUFFIX, "_party_kind", _CLASS_SUFFIX, "_party_whole")


def party_roles_on(axis: str) -> tuple[str, ...]:
    return tuple(sorted(role for role in PARTY_ROLES if IDENTITY_KEY_AXES[role] == axis))


def type_column(role: str) -> str:
    return f"{role}{_TYPE_SUFFIX}"


def is_type_column(name: str) -> bool:
    return len(name) > len(_TYPE_SUFFIX) and name.endswith(_TYPE_SUFFIX)


def kind_column(role: str) -> str:
    return f"{role}_party_kind"


def class_column(role: str) -> str:
    return f"{role}{_CLASS_SUFFIX}"


def whole_column(role: str) -> str:
    return f"{role}_party_whole"


def enrichment_columns(role: str) -> tuple[str, str, str, str]:
    return type_column(role), kind_column(role), class_column(role), whole_column(role)


def enrichment_role(column: str, *, roles: Collection[str]) -> str | None:
    for suffix in _ENRICHMENT_SUFFIXES:
        role = column.removesuffix(suffix)
        if role != column and role in roles:
            return role
    return None


def attribute_columns(role: str) -> tuple[str, ...]:
    axis = IDENTITY_KEY_AXES.get(role)
    word = None if axis is None else AXIS_WORDS[axis]
    return tuple(name for name, described in ATTRIBUTE_WORDS.items() if described == word)


def told_apart_by(columns: Collection[str], *, roles: Collection[str]) -> tuple[str, ...]:
    return tuple(role for role in roles if not set(attribute_columns(role)).isdisjoint(columns))


def described_role(column: str, *, columns: Collection[str]) -> str | None:
    """A column of `ATTRIBUTE_WORDS` names the lines itself once a step has dropped its role."""
    if (role := enrichment_role(column, roles=TYPED_ROLES)) is not None:
        return role
    if column not in ATTRIBUTE_WORDS:
        return None
    return next((each for each in columns if column in attribute_columns(each)), None)


ATTRIBUTE_HEADERS: Mapping[str, str] = MappingProxyType(
    {
        header: f"{AXIS_WORDS[IDENTITY_KEY_AXES[role]]}{header.removeprefix(role)}"
        for role in TYPED_ROLES
        for header in (type_column(role), *([class_column(role)] if role in PARTY_ROLES else []))
    }
)


def names_a_country(cell: str) -> bool:
    """Unlike `levels_of`, counts those of a Eurostat NUTS type."""
    return COUNTRY_LEVEL in cell.split(_SEPARATOR)


def levels_of(cell: str) -> frozenset[str]:
    if cell == UNTYPED:
        return frozenset()
    types = frozenset(part for part in cell.split(_SEPARATOR) if part)
    return types - {COUNTRY_LEVEL} if types & _NUTS else types


def types_in(cell: str) -> frozenset[str]:
    return frozenset(part for part in cell.split(_SEPARATOR) if part)


def at_one_level(cells: Collection[str], *, place_count: Callable[[], int]) -> bool:
    """Whether the places of a type column sit at one level. One place alone does, whatever its
    types.
    """
    if not cells or frozenset.intersection(*(levels_of(cell) & PLACE_LEVELS for cell in cells)):
        return True
    return len(cells) == 1 and place_count() == 1
