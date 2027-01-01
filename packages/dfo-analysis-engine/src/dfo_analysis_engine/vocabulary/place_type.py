"""Place types: the column apis enriches a place column with, and the level a row is at.

A mint asked for `{role}_type` in its `options.columns` fills it from the place's Data
Commons `typeOf`, every value sorted and comma-joined: `Country`, `Place` for Earth,
`ProvisionalNode` for a World Bank aggregate, `AdministrativeArea1,Country,EurostatNUTS1,Region`
for `nuts/FI2`. A place the graph has no type for gets an empty cell, and data-mcp writes
that cell as `UNTYPED`, since a frame's role column has no empty string.

A place sits at each of its types (`levels_of`), with one exception: a place with a
Eurostat NUTS type is not at the `Country` level. NUTS divides the territory of an EU or EFTA
state, so such a place's numbers sit inside that state's. The graph types Åland (`nuts/FI2`)
both `Country` and `EurostatNUTS1`, and Finland's numbers include it. A territory the graph
types `Country` and `AdministrativeArea1` with no NUTS type, such as Hong Kong, Guam or
Greenland, stays a country: its sovereign state's numbers leave it out.

Several places sit at one level when some level in `PLACE_LEVELS` is one of every place's
levels (`at_one_level`): the countries a level filter kept, or the countries apis serves
when it falls back from every place. `PLACE_LEVELS` has the types whose places do not contain
one another, so a rank or a sum across places at one level counts each figure once. A type
outside `PLACE_LEVELS` names no level. `UNGeoRegion` is such a type: the graph types both
Sub-Saharan Africa and the Eastern Africa it contains `UNGeoRegion`. Earth (`Place`) and the
countries typed `Country,Place` share `Place` and no level, and World Bank aggregates sharing
`ProvisionalNode` overlap, as "Low & middle income" contains "Low income".
One place alone sits at one level whatever its types.

A flow's parties (`financingProvider`, `financingExtender`, `financingRecipient`) include a kind
instead, in a `{role}_party_kind` column (`kind_column`) apis fills from its code index: `party`,
`total` or `residual`. DAC tables publish group totals such as "Africa, Total", an
income group, or the G7 as separate parties. A total includes other parties' numbers, so a
sum across a flow role omits it. A residual ("Africa, regional") includes data absent from
every other party, so a sum adds it. apis leaves the cell empty for a party without a kind, and data-mcp
writes that cell as `UNTYPED` too, which no kind names.

Two attribute columns sit beside the kind. `{role}_party_class` (`class_column`) has a
row's `PartyClass`: `official` or `private` (a foundation, a national lottery) for a party,
`residual` for a residual, and for a total the class shared by all its parties. For a total
covering more than one class, the cell is empty and reads as `UNTYPED`. `{role}_party_whole`
(`whole_column`) is `WHOLE_CELL` on a total that has a whole population in the row's dataset
and year, such as `"Official Donors, Total"`, and `false` on every other row. Whole totals
on one axis cover disjoint party classes, so a sum over only whole totals adds them.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from types import MappingProxyType
from typing import Literal, get_args

from dfo_spec_kit.registry import FLOW_ROLE_AXES

# The subject role a place-less request leaves open.
PLACE_ROLE = "observationAbout"

# The frame column each flow axis of a spec's identity is served in. DAC1, DAC2A, DAC2B, the CRS
# and IDS all spell their giving and receiving sides so.
FLOW_ROLE_COLUMNS: Mapping[str, str] = MappingProxyType(
    {"origin": "financingProvider", "destination": "financingRecipient"}
)
# The roles whose parties include a kind: the flow columns, and IATI's `financingExtender`, the
# agency that extends the funds, on the origin axis beside `financingProvider`. A frame names
# a role column by the role its statistical variables declare, so an IATI frame has `financingExtender`.
PARTY_ROLES: frozenset[str] = frozenset({*FLOW_ROLE_COLUMNS.values(), "financingExtender"})

# The axis an identity's `entities` binds its refs on: a flow's giving side (`origin`), its
# receiving side (`destination`), or the place an observation group is about (`place`).
IdentityAxis = Literal["origin", "destination", "place"]

# The axis each key of a spec identity's `entities` names: the axis labels, `observationAbout`,
# and each graph role the spec kit's registry places on a flow axis (`FLOW_ROLE_AXES`), which a
# mint keeps as the caller spelled it. A key outside this table forms a separate axis.
_IDENTITY_KEY_AXES: dict[str, IdentityAxis] = {
    PLACE_ROLE: "place",
    "origin": "origin",
    "destination": "destination",
    **FLOW_ROLE_AXES,
}
IDENTITY_KEY_AXES: Mapping[str, IdentityAxis] = MappingProxyType(_IDENTITY_KEY_AXES)

# The word a definition names the column on each axis by.
AXIS_WORDS: Mapping[IdentityAxis, str] = MappingProxyType(
    {"origin": "provider", "destination": "recipient", "place": "place"}
)
_CLASS_SUFFIX = "_party_class"
_FLOW_WORDS = frozenset({AXIS_WORDS["origin"], AXIS_WORDS["destination"]})
# The words a definition names the class of a party and the type of a party or place by, each with
# the word of the party or place it describes.
CLASS_WORDS: Mapping[str, str] = MappingProxyType(
    {f"{word}{_CLASS_SUFFIX}": word for word in sorted(_FLOW_WORDS)}
)
TYPE_WORDS: Mapping[str, str] = MappingProxyType(
    {f"{word}_type": word for word in sorted(AXIS_WORDS.values())}
)
ATTRIBUTE_WORDS: Mapping[str, str] = MappingProxyType({**CLASS_WORDS, **TYPE_WORDS})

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

COUNTRY_LEVEL = "Country"
_NUTS = frozenset({"EurostatNUTS1", "EurostatNUTS2", "EurostatNUTS3"})
_SEPARATOR = ","
# The levels whose places are each inside one country. Two places typed `Country` can overlap, as a
# former state and its successors do.
LEVELS_IN_COUNTRIES: frozenset[str] = PLACE_LEVELS - {COUNTRY_LEVEL, "Continent"}

# The kinds apis serves in a `{role}_party_kind` cell. A total contains other parties' numbers.
PartyKind = Literal["party", "residual", "total"]
PARTY_KINDS: frozenset[str] = frozenset(get_args(PartyKind))
TOTAL_KIND: PartyKind = "total"

# The classes apis serves in a `{role}_party_class` cell: a party's `official` or `private`, a
# residual's `residual`. A whole total lists the classes it covers in full.
PartyClass = Literal["official", "private", "residual"]
PRIVATE_CLASS: PartyClass = "private"

PARTY_CLASSES: tuple[str, ...] = get_args(PartyClass)

# The `{role}_party_whole` cell of a total with a whole population. Every other row's is
# `false`.
WHOLE_CELL = "true"

_TYPE_SUFFIX = "_type"
_ENRICHMENT_SUFFIXES = (_TYPE_SUFFIX, "_party_kind", _CLASS_SUFFIX, "_party_whole")


def party_roles_on(axis: str) -> tuple[str, ...]:
    """The party roles (`PARTY_ROLES`) on flow `axis`, sorted: `financingExtender` and
    `financingProvider` on the origin, `financingRecipient` on the destination."""
    return tuple(sorted(role for role in PARTY_ROLES if IDENTITY_KEY_AXES[role] == axis))


def type_column(role: str) -> str:
    """The enrichment column naming each `role` place's types: `observationAbout_type`."""
    return f"{role}{_TYPE_SUFFIX}"


def is_type_column(name: str) -> bool:
    """Whether `name` is some role's `type_column`."""
    return len(name) > len(_TYPE_SUFFIX) and name.endswith(_TYPE_SUFFIX)


def kind_column(role: str) -> str:
    """The enrichment column naming each `role` party's kind: `financingRecipient_party_kind`."""
    return f"{role}_party_kind"


def class_column(role: str) -> str:
    """The enrichment column naming each `role` party's class: `financingProvider_party_class`."""
    return f"{role}{_CLASS_SUFFIX}"


def whole_column(role: str) -> str:
    """The enrichment column marking each `role` total that has a whole population:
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


def attribute_columns(role: str) -> tuple[str, ...]:
    """The columns of `ATTRIBUTE_WORDS` that describe the party or place in the column `role`."""
    axis = IDENTITY_KEY_AXES.get(role)
    word = None if axis is None else AXIS_WORDS[axis]
    return tuple(name for name, described in ATTRIBUTE_WORDS.items() if described == word)


def told_apart_by(columns: Collection[str], *, roles: Collection[str]) -> tuple[str, ...]:
    """Those of `roles` whose class or type (`ATTRIBUTE_WORDS`) is one of `columns`."""
    return tuple(role for role in roles if not set(attribute_columns(role)).isdisjoint(columns))


def described_role(column: str, *, columns: Collection[str]) -> str | None:
    """The role that `column` of a frame of `columns` describes, or None where it describes none of
    them. A column of `ATTRIBUTE_WORDS` names the lines itself once a step has dropped its role."""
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
"""The word of `ATTRIBUTE_WORDS` for each class and type column of a dataset's file."""


def names_a_country(cell: str) -> bool:
    """Whether the place one `{role}_type` cell describes is a country, those of a Eurostat NUTS
    type among them."""
    return COUNTRY_LEVEL in cell.split(_SEPARATOR)


def levels_of(cell: str) -> frozenset[str]:
    """The levels the place one `{role}_type` cell describes sits at: its types, less `Country`
    when a Eurostat NUTS type is among them. None for `UNTYPED`."""
    if cell == UNTYPED:
        return frozenset()
    types = frozenset(part for part in cell.split(_SEPARATOR) if part)
    return types - {COUNTRY_LEVEL} if types & _NUTS else types


def types_in(cell: str) -> frozenset[str]:
    """The types that one `{role}_type` cell lists, `UNTYPED` among them."""
    return frozenset(part for part in cell.split(_SEPARATOR) if part)


def at_one_level(cells: Collection[str], *, place_count: Callable[[], int]) -> bool:
    """Whether the places a `{role}_type` column describes sit at one level.

    `cells` are the column's distinct cells and `place_count` counts the distinct places in
    its role column. Places whose cells share a level in `PLACE_LEVELS` sit at one level, and
    so does one place alone, whatever its cell. A place has one cell, so `place_count` is
    called only when a single cell with no shared level leaves the number of places open.
    """
    if not cells or frozenset.intersection(*(levels_of(cell) & PLACE_LEVELS for cell in cells)):
        return True
    return len(cells) == 1 and place_count() == 1
