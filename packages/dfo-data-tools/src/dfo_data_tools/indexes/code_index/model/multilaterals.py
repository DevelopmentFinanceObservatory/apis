"""Which parties are multilateral organisations, so Search and the mint classify a party the same
way.

A multilateral is an official `Organization` with no `Country` up its `parentEntity` chain, so
Sweden's Sida is a bilateral agency. Private foundations are excluded. The EU institutions count,
since they spend member states' contributions.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Final, NamedTuple

from dfo_data_tools.indexes.code_index.model.types import (
    PartyClass,
    PartyKind,
    PartyRow,
    party_ancestors,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

COUNTRY_PREFIX: Final[str] = "country/"
ORGANIZATION_TYPE: Final[str] = "Organization"
COUNTRY_TYPE: Final[str] = "Country"


class PartyFacts(NamedTuple):
    """A party's facts where some datasets publish it on one axis, each `None` where they give it
    different kinds.
    """

    kind: PartyKind | None
    party_class: PartyClass | None
    multilateral: bool | None


def party_facts(
    row: PartyRow,
    *,
    axis: RoleAxis,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str] = (),
) -> PartyFacts:
    """A total, such as the World Bank Group beside its members in DAC2a, is no multilateral."""
    kind = row.kind_over(axis, datasets)
    if kind is None:
        return PartyFacts(None, None, None)
    party_class = row.class_of(kind)
    multilateral = (
        kind == "party"
        and party_class == "official"
        and ORGANIZATION_TYPE in row.types
        and not under_a_country(row, parties)
    )
    return PartyFacts(kind, party_class, multilateral)


def is_multilateral(
    row: PartyRow | None, *, parties: Mapping[str, PartyRow], datasets: Collection[str] = ()
) -> bool:
    return (
        row is not None
        and party_facts(row, axis="origin", parties=parties, datasets=datasets).multilateral is True
    )


def under_a_country(row: PartyRow, parties: Mapping[str, PartyRow]) -> bool:
    if row.parent is None:
        return False
    ancestors = (row.parent, *party_ancestors(row.parent, parties=parties))
    return any(
        COUNTRY_TYPE in parent.types
        for ancestor in ancestors
        if (parent := parties.get(ancestor)) is not None
    )
