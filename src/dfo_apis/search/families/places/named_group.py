"""A group a request named, and the entity dcids it stands for (`NamedGroup`)."""

from __future__ import annotations

from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.types import PartyClass


@dataclass(frozen=True)
class NamedGroup:
    """A group the request named ("EU member states") and the entity dcids it stands for.

    `label` is the group's name as the request gave it. `dcid` is its graph node, when
    the graph has one, and `entity_type` is that node's graph type. `named_alone` are the
    members, and the residuals `total` counts beside them, that the request also named
    independently, each as the role key it fills and its dcid. `total` is the party a flow
    dataset publishes as the group's total (`PlaceSet.total`), which a role can bind in place of the members. `group_id` is the
    membership registry's id for a group the graph has no node for (`EntityGroup.group_id`).
    `whole_of` is the classes of party a side read as its whole population covers
    (`retrieval.whole_reading.WholeReading`), empty for any other group.
    `reported_apart` marks a party whose agencies two or more reporting organisations file:
    the request named the party and none of its agencies, and no role names the group, so a
    planner does not sum them.
    """

    label: str
    dcid: str | None
    member_dcids: frozenset[str]
    entity_type: str | None = None
    named_alone: frozenset[tuple[str, str]] = frozenset()
    total: str | None = None
    group_id: str | None = None
    whole_of: tuple[PartyClass, ...] = ()
    reported_apart: bool = False
