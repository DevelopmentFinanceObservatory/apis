"""The countries inside each region or group a frame can list, for telling whether two places share
one.

`data/place_members.json` declares them where the graph has no containment arc or the membership
policy would misplace a territory, naming its sources. A region several agencies publish has the
union of their lists. The policy builds its regions from these lists and drops from undated groups
the members `past_members` says have left.
"""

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
    """`past` is not in `regions`. `may_lack` are groups that may have had other leavers.
    `partitions` are group sets where a country is in one cell a year.
    """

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
        """True only for one year: figures using groups of two different years can still share a
        country that moved.
        """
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
    if ref not in policy:
        return None
    answers = (
        policy.members(ref, projection=projection).members for projection in COUNTRY_PROJECTIONS
    )
    return frozenset().union(*(held for held in answers if isinstance(held, tuple))) or None


def declared_countries(policy: MembershipPolicy, ref: str) -> frozenset[str] | None:
    """`None` where no list declares them. Past members are left out."""
    known = place_members()
    if ref in known.regions:
        return known.regions[ref]
    held = countries_of(policy, known.members_of.get(ref, ref))
    return None if held is None else held | known.also.get(ref, frozenset())


def past_countries(policy: MembershipPolicy, ref: str) -> frozenset[str]:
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
    """An undated membership has its members on every day."""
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
    ref = place_members().members_of.get(ref, ref)
    if ref not in policy:
        return False
    membership = policy.get(ref)
    return not any(membership.gap(projection) for projection in COUNTRY_PROJECTIONS)


def all_that_left(policy: MembershipPolicy, ref: str) -> frozenset[str] | None:
    return None if ref in place_members().may_lack else past_countries(policy, ref)


def join_days(policy: MembershipPolicy, ref: str) -> Mapping[str, str] | None:
    """`None` where it dates no member. A member whose year alone is known has its last day."""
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
