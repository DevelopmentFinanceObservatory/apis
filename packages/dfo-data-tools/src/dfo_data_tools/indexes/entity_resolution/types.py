"""What a name resolves to, and the graph protocol it reads through. Free of `resolvekit` and
`httpx` imports, so consumers type against it without them.
"""

from __future__ import annotations

import importlib.resources
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, get_args, runtime_checkable

Kind = Literal[
    "country",
    "continent",
    "subregion",
    "continental_union",
    "place_other",
    "aggregate",
    "organisation",
    "group",
    "stat_var",
    "code_system",
    "code",
    "unit",
    "source",
    "dataset",
    "provenance",
    "other",
]
"""The closed list of node kinds. A reader switches on these instead of the graph's open types."""

KINDS: tuple[Kind, ...] = get_args(Kind)
"""In the order `/capabilities` publishes them."""

PlaceKind = Literal["country", "continent", "subregion", "continental_union", "place_other"]
PLACE_KINDS: frozenset[PlaceKind] = frozenset(get_args(PlaceKind))

EntityKind = Literal[
    "country",
    "continent",
    "subregion",
    "continental_union",
    "organisation",
    "aggregate",
    "place_other",
    "group",
    "code",
    "other",
]

# `code` and `other` are left out.
DEFAULT_KINDS: frozenset[EntityKind] = frozenset(
    {
        "country",
        "continent",
        "subregion",
        "continental_union",
        "place_other",
        "aggregate",
        "organisation",
        "group",
    }
)

MatchedAs = Literal["name", "alias", "code"]

Reading = Literal["members", "entity"]


@dataclass(frozen=True, slots=True)
class Matched:
    """What the input matched, as `text` and whether it matched the entity's name, an alias, or
    a code.

    `text` is the input as written for resolvekit and fallback matches, and the listed label
    or synonym for code matches. A fallback match on a folded spelling still includes the input
    as written. It matches a listed name once dashes, whitespace, soft hyphens, and
    apostrophes are folded. A query alias ("EU countries") matches as `alias` with the text
    as asked."""

    text: str
    matched_as: MatchedAs


@dataclass(frozen=True, slots=True)
class Entity:
    """A graph-confirmed entity. Resolvekit hits use the canonical name.
    Fallback hits use the graph name or input text.

    Display metadata. Rendered sentences use the query's wording.

    `graph_types` are the node's `typeOf` values in the graph's order, empty for a node the
    graph has not confirmed. `kind` is classed over all of them. `only_alike` marks a near match
    whose names neither have a word of the text nor are another spelling of it, as Denmark's "Dania"
    is of "Narnia"."""

    dcid: str
    name: str
    kind: Kind
    graph_types: tuple[str, ...]
    only_alike: bool = field(default=False, compare=False)

    @property
    def graph_type(self) -> str:
        return self.graph_types[0] if self.graph_types else ""


@dataclass(frozen=True, slots=True)
class Resolved:
    """One graph-confirmed entity, or a confirmed code. `near_matches` has other nodes listing a
    resolvekit hit's text, only when asked. When a `kinds` filter removed every hit and such a
    node answers, it has the removed hits.
    """

    entity: Entity
    matched: Matched | None = None
    reading: Reading = "entity"
    near_matches: tuple[Entity, ...] = ()


@dataclass(frozen=True, slots=True)
class Group:
    """A group the membership registry has, which needs no graph node. `members` are its places
    today and `countries` the subset the default projection lists. `entity` is the group's graph
    node or organisation, or `None`, and Search chooses between it and `members` by role
    admission.
    """

    members: tuple[Entity, ...]
    entity: Entity | None
    dcid: str | None = None
    label: str | None = None
    countries: tuple[str, ...] = ()
    matched: Matched | None = None
    reading: Reading = "entity"


@dataclass(frozen=True, slots=True)
class Ambiguous:
    """Resolvekit candidates sort by confidence then dcid, others by dcid. `near_matches` has the
    removed hits when a `kinds` filter removed them all.
    """

    candidates: tuple[Entity, ...]
    near_matches: tuple[Entity, ...] = ()


@dataclass(frozen=True, slots=True)
class NotHeld:
    """A real entity whose dcid this deployment's graph has no node for."""

    dcid: str
    name: str


@dataclass(frozen=True, slots=True)
class NotFound:
    """`near_matches` are up to 3 gate-rejected hints the graph has not confirmed. `removed` are the
    candidates a `kinds` filter left out, which a caller shows as near matches.
    """

    near_matches: tuple[Entity, ...] = ()
    removed: tuple[Entity, ...] = ()


Resolution = Resolved | Group | Ambiguous | NotHeld | NotFound


@runtime_checkable
class GraphLookup(Protocol):
    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """`deadline` is an absolute `time.monotonic()` value. Live reads raise
        `GraphDeadlineExceededError` after it and discard partial results.
        """
        ...

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """`name` before `alternateName`. Every requested dcid maps to a tuple, empty when missing."""
        ...

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]: ...


@dataclass(frozen=True, slots=True)
class CodeHit:
    """`text` is the label or synonym as the code index writes it, so every casing of a query gives
    one hit.
    """

    entity: Entity
    text: str
    matched_as: MatchedAs


@runtime_checkable
class CodeLookup(Protocol):
    def codes_by_text(self, text: str, *, code_system: str | None) -> Sequence[CodeHit]:
        """`text` is the one the cache keys on, so the answer depends on nothing the key leaves out."""
        ...


class IndexStampLike(Protocol):
    @property
    def content_hash(self) -> str: ...


class KindIndex(Protocol):
    @property
    def stamp(self) -> IndexStampLike: ...

    def is_code_system(self, dcid: str) -> bool: ...

    def code_by_dcid(self, dcid: str) -> object | None: ...

    def system_of_code(self, dcid: str) -> str | None: ...

    def party_kind_of(self, dcid: str, types: Iterable[str]) -> str | None: ...


ADMITTED_TYPES: frozenset[str] = frozenset(
    {
        "geo.country",
        "geo.subregion",
        "geo.continent",
        "geo.continental_union",
        "org.organisation",
        "org.dac_aggregate",
    }
)

_KIND_BY_ENTITY_TYPE: dict[str, EntityKind] = {
    "geo.country": "country",
    "geo.subregion": "subregion",
    "geo.continent": "continent",
    "geo.continental_union": "continental_union",
    "org.organisation": "organisation",
    "org.dac_aggregate": "aggregate",
    # A group the registry has resolves as `group` before this table is read.
    "geo.organization": "organisation",
}


def candidate_kind(entity_type: str | None) -> EntityKind:
    return _KIND_BY_ENTITY_TYPE.get(entity_type or "", "other")


_KIND_BY_GRAPH_TYPE: dict[str, EntityKind] = {
    "Country": "country",
    "Continent": "continent",
    "UNGeoRegion": "subregion",
    "ContinentalUnion": "continental_union",
    "Organization": "organisation",
    "DACRecipientUnallocatedByCountry": "aggregate",
    "DACUnspecifiedParty": "aggregate",
}


def _load_place_types() -> frozenset[str]:
    path = (
        importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
        / "data"
        / "place_types.json"
    )
    return frozenset(json.loads(path.read_text(encoding="utf-8")))


PLACE_TYPES: frozenset[str] = _load_place_types()
"""`Place` alone types the World (`Earth`)."""

# India is `Country` and `Place`, so the most specific kind wins.
_KIND_PRECEDENCE: tuple[EntityKind, ...] = (
    "country",
    "continent",
    "subregion",
    "continental_union",
    "organisation",
    "aggregate",
    "place_other",
)


def _type_kind(graph_type: str) -> EntityKind:
    kind = _KIND_BY_GRAPH_TYPE.get(graph_type)
    if kind is not None:
        return kind
    return "place_other" if graph_type in PLACE_TYPES else "other"


def entity_kind(graph_types: Iterable[str]) -> EntityKind:
    found = {_type_kind(graph_type) for graph_type in graph_types}
    return next((kind for kind in _KIND_PRECEDENCE if kind in found), "other")
