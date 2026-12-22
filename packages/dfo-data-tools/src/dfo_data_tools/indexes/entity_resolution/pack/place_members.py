"""The countries inside each region or group of countries a frame can list, for telling whether
two places share one.

`data/place_members.json` declares them where the graph has no containment arc or the membership
policy would misplace a territory: UN M49 regions and continents, World Bank groups, UN data
regions, and former states. Each list names its `sources`, and each source the day it was read. A
region several agencies publish under has the union of the lists read, so a country any of them
counts is inside it. A group whose members change keeps those a source says have left, since a
frame can hold years when they were in it. `income_levels` are the levels a World Bank income
group covers. A country has one level a year, so two such groups with no level in common share no
country in any year, whatever their lists have in common. `parts` names the place that includes a part of a
country, such as England, or the country a former state merged into. `countries` are the ones no
continent includes. Any other group takes the membership policy's members.

`past_members_not_known` are the groups whose list may lack countries that have left, since no
source read states them all. The countries it lacks are all inside `within`, where that is given.

The lists are for this comparison alone. They make no region known to the resolver, the graph's
members route or Search, which read the policy."""

from __future__ import annotations

import importlib.resources
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    COUNTRY_PROJECTIONS,
    MembershipPolicy,
)

_MEMBERS_FILE = "place_members.json"
_COUNTRY_PREFIX = "country/"
_CONTINENTS = ("africa", "asia", "europe", "northamerica", "oceania", "southamerica")


@dataclass(frozen=True, slots=True)
class PlaceMembers:
    """`regions` maps a region or a former state to its countries, `parts` a part to the place
    it is in, `countries` are those a continent lists and those in none, and `income_levels` maps
    an income group to the levels it covers. `may_lack` maps a group that may have had members its
    list lacks to the countries those can be among, `None` for any country."""

    regions: Mapping[str, frozenset[str]]
    parts: Mapping[str, str]
    countries: frozenset[str]
    income_levels: Mapping[str, frozenset[str]]
    may_lack: Mapping[str, frozenset[str] | None]

    def apart_by_income(self, one: str, other: str) -> bool:
        """Whether both are income groups and no country is in both in any one year."""
        levels = self.income_levels
        return one in levels and other in levels and levels[one].isdisjoint(levels[other])


@cache
def place_members() -> PlaceMembers:
    """The packaged `data/place_members.json`, read once."""
    path = (
        importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
        / "data"
        / _MEMBERS_FILE
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    regions = {ref: frozenset(row["members"]) for ref, row in raw["regions"].items()}
    return PlaceMembers(
        regions=regions,
        parts={ref: row["in"] for ref, row in raw["parts"].items()},
        countries=frozenset(raw["countries"]).union(*(regions[ref] for ref in _CONTINENTS)),
        income_levels={
            ref: frozenset(row["income_levels"])
            for ref, row in raw["regions"].items()
            if "income_levels" in row
        },
        may_lack={
            ref: None if row["within"] is None else regions[row["within"]]
            for ref, row in raw["past_members_not_known"].items()
        },
    )


def countries_of(policy: MembershipPolicy, ref: str) -> frozenset[str] | None:
    """Every country, territory and former state the policy has in the group or region `ref`
    (`COUNTRY_PROJECTIONS`), `None` where it has no such group or no member of it."""
    if ref not in policy:
        return None
    answers = (
        policy.members(ref, projection=projection).members for projection in COUNTRY_PROJECTIONS
    )
    return frozenset().union(*(held for held in answers if isinstance(held, tuple))) or None


def declared_countries(policy: MembershipPolicy, ref: str) -> frozenset[str] | None:
    """The countries inside the region or group `ref`, with those the policy says have left it,
    `None` where no list declares them."""
    declared = place_members().regions.get(ref)
    if declared is not None:
        return declared
    present = countries_of(policy, ref)
    if present is None:
        return None
    return present.union(
        row.member
        for row in policy.get(ref).rows
        if row.valid_until is not None and row.member.startswith(_COUNTRY_PREFIX)
    )
