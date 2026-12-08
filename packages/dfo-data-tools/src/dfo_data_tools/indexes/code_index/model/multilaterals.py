"""Which parties are multilateral organisations, read from the code index, so Search (providers)
and the mint (DAC2a destinations) classify a party the same way.

A multilateral is an official party the graph types `Organization` (`PartyRow.types`) whose
`parentEntity` chain (`PartyRow.parent`) reaches no `Country`. An organisation under a country,
such as Sweden's Sida, is that country's bilateral agency. The
foundations, which the graph types `Organization` too, are private providers
(`PartyRow.party_class`) and so are no multilateral. The EU institutions count, since they
spend their member states' contributions
(`dfo_data_tools.indexes.code_index.model.scope_conventions.REDISTRIBUTED_PROVIDERS`).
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
"""The dcid prefix of a country node."""

ORGANIZATION_TYPE: Final[str] = "Organization"
"""The graph type of an organisation, multilateral, bilateral agency or private
(`PartyRow.types`)."""

COUNTRY_TYPE: Final[str] = "Country"
"""The graph type of a country (`PartyRow.types`)."""


class PartyFacts(NamedTuple):
    """What one party is where some datasets publish it on one axis: its kind
    (`PartyRow.kind_over`), its class (`PartyRow.class_of`), and whether it is a multilateral,
    each `None` where those datasets give it different kinds."""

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
    """The facts of `row` where `datasets` publish it on `axis`. A multilateral is a party the
    graph types `Organization` that is an official party there and has no ancestor in
    `parties`, the index's party rows, typed `Country` (`party_ancestors`); a total, such as
    the World Bank Group beside its members in DAC2a, is none."""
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
    """Whether `row` is a multilateral where `datasets` publish it as a provider, on the origin
    axis (`party_facts`)."""
    return (
        row is not None
        and party_facts(row, axis="origin", parties=parties, datasets=datasets).multilateral is True
    )


def under_a_country(row: PartyRow, parties: Mapping[str, PartyRow]) -> bool:
    """Whether a party of `parties` above `row` through `PartyRow.parent` is typed `Country`."""
    if row.parent is None:
        return False
    ancestors = (row.parent, *party_ancestors(row.parent, parties=parties))
    return any(
        COUNTRY_TYPE in parent.types
        for ancestor in ancestors
        if (parent := parties.get(ancestor)) is not None
    )
