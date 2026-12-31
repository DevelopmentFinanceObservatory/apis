"""The countries inside each region or group of countries a frame can list, for telling whether
two places share one.

`data/place_members.json` declares them where the graph has no containment arc or the membership
policy would misplace a territory: UN M49 regions and continents, World Bank groups, UN data
regions, and former states. Each list names its `sources`, and each source the day it was read. A
region several agencies publish under has the union of the lists read, so a country any of them
counts is inside it. A row with `members_of` is a group of the membership policy under another id:
it has that group's members, days and past, and the countries in `also` that the policy lacks.
`past_members` are the countries that have left a group, which a frame can
still count in it, for years when they were members. `income_levels` are the levels a World Bank
income group covers. A country has one level a year, so two such groups with no level in common
share no country in any year, whatever their lists have in common. Nor do two groups in different
cells of one of the `partitions`, such as two WHO regions. `join_days_of` names the group of the
membership policy whose days of joining are a region's too, such as OPEC under the id UN data gives
it, or the OECD for its European members. `join_years` has the year each member joined a group that
the policy has no days for, without the members no source read dates. `parts` names the place that
includes a part of a country, such as England, or the country a former state merged into, with the
day it did in `since` where that country had joined a group with days before.
`countries` are the ones no continent includes. Any other group takes the membership policy's
members.

A group that changes has a row in `past_members`, empty where no country has left it or its name
fixes its members, or is one of `past_members_not_known`, where no source read states every
country that has left. A group can be in both. A row there can state the groups the group lies
`within`: a country in none of them has never been in it. DAC Eastern Africa is within South of
Sahara, and a donor outside the DAC today can only have left for the DAC.

No group of the membership policy has a list here. The policy takes the members of its regions from
these lists (`policy_build.py`), and leaves out of an undated group those `past_members` says have
left it (`groups.py`). The other lists are for the comparison alone."""

from __future__ import annotations

import importlib.resources
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import cache

from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    COUNTRY_CLASS,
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
    an income group to the levels it covers. `past` maps a region or a group to the countries that
    have left it, which `regions` leaves out, and `may_lack` are the groups that may have had
    others, `within` the groups that hold every country one of those has had, where it is stated.
    `partitions` are sets of groups in cells, where a country is in one cell a year.
    `join_days_of` maps a region to the policy group whose days it has, `join_years` a group to
    the years its members joined it, and `part_since` a part that was once apart from its
    country to the day it joined it. `members_of` maps a place to the policy group it is under
    another id, whose rows the other fields give it too, and `also` to the countries it adds."""

    regions: Mapping[str, frozenset[str]]
    parts: Mapping[str, str]
    countries: frozenset[str]
    income_levels: Mapping[str, frozenset[str]]
    past: Mapping[str, frozenset[str]]
    may_lack: frozenset[str]
    within: Mapping[str, tuple[str, ...]]
    partitions: tuple[tuple[frozenset[str], ...], ...]
    join_days_of: Mapping[str, str]
    join_years: Mapping[str, Mapping[str, int]]
    part_since: Mapping[str, str]
    members_of: Mapping[str, str]
    also: Mapping[str, frozenset[str]]

    def apart(self, one: str, other: str) -> bool:
        """Whether no country is in both groups in any one year, by their income levels or by a
        partition that has them in two cells. Figures for one year that use the groups of two
        different years can still share a country that moved between them."""
        levels = self.income_levels
        if one in levels and other in levels and levels[one].isdisjoint(levels[other]):
            return True
        return any(
            any(one in cell for cell in cells)
            and any(other in cell for cell in cells)
            and not any({one, other} <= cell for cell in cells)
            for cells in self.partitions
        )


@cache
def place_members() -> PlaceMembers:
    """The packaged `data/place_members.json`, read once."""
    path = (
        importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
        / "data"
        / _MEMBERS_FILE
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    regions = {
        ref: frozenset(row["members"]) for ref, row in raw["regions"].items() if "members" in row
    }
    members_of = {
        ref: row["members_of"] for ref, row in raw["regions"].items() if "members_of" in row
    }

    def with_other_ids(rows: Mapping[str, dict]) -> dict[str, dict]:
        return {**rows, **{ref: rows[group] for ref, group in members_of.items() if group in rows}}

    past, may_lack = (
        with_other_ids(raw["past_members"]),
        with_other_ids(raw["past_members_not_known"]),
    )
    return PlaceMembers(
        regions=regions,
        parts={ref: row["in"] for ref, row in raw["parts"].items()},
        countries=frozenset(raw["countries"]).union(*(regions[ref] for ref in _CONTINENTS)),
        income_levels={
            ref: frozenset(row["income_levels"])
            for ref, row in (*past.items(), *raw["regions"].items())
            if "income_levels" in row
        },
        past={ref: frozenset(row["members"]) for ref, row in past.items()},
        may_lack=frozenset(may_lack),
        within={ref: tuple(row["within"]) for ref, row in may_lack.items() if "within" in row},
        partitions=tuple(
            tuple(frozenset(cell) for cell in cells) for cells in raw["partitions"].values()
        ),
        join_days_of={
            ref: row["join_days_of"] for ref, row in raw["regions"].items() if "join_days_of" in row
        }
        | members_of,
        join_years={ref: row["members"] for ref, row in raw["join_years"].items()},
        part_since={ref: row["since"] for ref, row in raw["parts"].items() if "since" in row},
        members_of=members_of,
        also={ref: frozenset(row["also"]) for ref, row in raw["regions"].items() if "also" in row},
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
    """The countries inside the region or group `ref`, without those that have left it
    (`past_countries`), `None` where no list declares them."""
    known = place_members()
    if ref in known.regions:
        return known.regions[ref]
    held = countries_of(policy, known.members_of.get(ref, ref))
    return None if held is None else held | known.also.get(ref, frozenset())


def past_countries(policy: MembershipPolicy, ref: str) -> frozenset[str]:
    """The countries that have left the region or group `ref`, by the declared list and the
    policy's end dates."""
    group = place_members().members_of.get(ref, ref)
    ended = (
        frozenset(
            row.member
            for row in policy.get(group).rows
            if row.valid_until is not None and row.member.startswith(_COUNTRY_PREFIX)
        )
        if group in policy
        else frozenset[str]()
    )
    left = ended | place_members().past.get(ref, frozenset())
    return left - (declared_countries(policy, ref) or frozenset())


def members_between(policy: MembershipPolicy, ref: str, first: date, last: date) -> frozenset[str]:
    """The countries `policy` has in the group or region `ref` on any day from `first` to `last`,
    empty when it has none. A country that joined or left inside those days counts. An undated
    membership has its members on every day."""
    if ref not in policy:
        return frozenset()
    return frozenset(
        row.member
        for row in policy.get(ref).rows
        if row.member_class == COUNTRY_CLASS
        and (row.valid_from is None or row.valid_from <= last)
        and (row.valid_until is None or first < row.valid_until)
    )


def all_stated(policy: MembershipPolicy, ref: str) -> bool:
    """Whether the policy states every country in the group or region `ref` today."""
    ref = place_members().members_of.get(ref, ref)
    if ref not in policy:
        return False
    membership = policy.get(ref)
    return not any(membership.gap(projection) for projection in COUNTRY_PROJECTIONS)


def all_that_left(policy: MembershipPolicy, ref: str) -> frozenset[str] | None:
    """`past_countries`, `None` where others may have left `ref` (`PlaceMembers.may_lack`)."""
    return None if ref in place_members().may_lack else past_countries(policy, ref)


def join_days(policy: MembershipPolicy, ref: str) -> Mapping[str, str] | None:
    """The day each present member of the group `ref` joined, an ISO date, without the members the
    policy has no day for. `None` where it dates no member of `ref`. A region has the days of the
    group its row names (`PlaceMembers.join_days_of`). A member whose year alone is known
    (`PlaceMembers.join_years`) has the last day of it."""
    known = place_members()
    ref = known.join_days_of.get(ref, ref)
    if years := known.join_years.get(ref):
        return {member: f"{year}-12-31" for member, year in years.items()}
    if ref not in policy:
        return None
    rows = policy.get(ref).rows
    if all(row.valid_from is None for row in rows):
        return None
    return {
        row.member: row.valid_from.isoformat()
        for row in rows
        if row.valid_from is not None and row.valid_until is None
    }
