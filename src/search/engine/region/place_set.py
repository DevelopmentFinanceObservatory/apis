"""The place set, the one value Search stores for each place a request names: a graph node, members,
or both. A country has a node and no members.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Self

from dfo_data_tools.platform.vocabulary.roles import RoleAxis

if TYPE_CHECKING:
    from dfo_data_tools.indexes.entity_resolution.types import Entity, Kind

# What the request's text named: one place, a continent or UN subregion, or a resolver group.
PlaceSetKind = Literal["place", "region", "group"]

# `"members"` is every member as its place; `"default"` is the node where there is one.
PlaceReading = Literal["default", "members"]


@dataclass(frozen=True, slots=True)
class PlaceNode:
    dcid: str
    # Role admission admits the node when it admits any of these types.
    graph_types: tuple[str, ...]
    # The kind a resubmit judges (`role_kinds.check_role_kinds`). None for a declared party's node,
    # which a flow role takes by its listing.
    kind: Kind | None = None

    @classmethod
    def of_entity(cls, entity: Entity) -> Self:
        return cls(dcid=entity.dcid, graph_types=entity.graph_types, kind=entity.kind)

    @property
    def graph_type(self) -> str:
        return self.graph_types[0] if self.graph_types else ""


@dataclass(frozen=True, slots=True)
class PlaceSet:
    """One place a request names. A place and a region always have a node; a group has one only when
    the resolver confirmed it.
    """

    name: str
    kind: PlaceSetKind
    node: PlaceNode | None
    # None for a place, and when the graph gives the node no label.
    label: str | None = None
    # In source order. None when the set does not expand.
    members: tuple[str, ...] | None = None
    member_type: str | None = None
    # A group's only.
    member_names: Mapping[str, str] = field(default_factory=dict)
    reading: PlaceReading = "default"
    # The party a flow dataset publishes as the set's total ("Africa (DAC)"), which a flow role can
    # bind instead of the members.
    total: str | None = None
    # A group's id in the membership registry.
    group_id: str | None = None
    # The OECD's reading of a graph region a DAC dataset counts with other members, bound in place
    # of this set where the part sums the region.
    oecd: PlaceSet | None = None
    # Such a set is named by its registry group, not by the graph node it shares.
    oecd_read: bool = False
    # Set where a place reads as members on one end and whole on the other.
    end: RoleAxis | None = None
    # A party read with its origin descendants, bound as one reading and never as its node alone.
    party_closure: bool = False

    @property
    def expands(self) -> bool:
        return self.members is not None

    def dcids(self, reading: PlaceReading | None = None) -> tuple[str, ...]:
        """The set's places under `reading` (default: the set's). A set with no members, or no node,
        falls back to the other.
        """
        node = () if self.node is None else (self.node.dcid,)
        members = self.members
        if (reading or self.reading) == "members":
            return node if members is None else members
        return node or members or ()
