from __future__ import annotations

from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.types import PartyClass


@dataclass(frozen=True)
class NamedGroup:
    """A group the request named ("EU member states") and the entity dcids it stands for.

    `named_alone` are the members the request also named by themselves, as role key and dcid.
    `total` is the party a flow dataset publishes as the group's total, and `whole_of` is set only
    for a whole population. `reported_apart` marks a party several organisations report apart, so a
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
