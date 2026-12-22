"""The countries inside each region or group of countries a frame can list, for telling whether
two places share one.

`data/place_members.json` declares them where the graph has no containment arc or the membership
policy would misplace a territory: UN M49 regions and continents, World Bank groups, UN data
regions, and former states. Each list names its `sources`, and each source the day it was read. A
region several agencies publish under has the union of the lists read, so a country any of them
counts is inside it. `parts` names the place that includes a part of a country, such as England.
Any other group takes the membership policy's members.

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


@dataclass(frozen=True, slots=True)
class PlaceMembers:
    """`regions` maps a region to its countries, and `parts` a part to the place it is in."""

    regions: Mapping[str, frozenset[str]]
    parts: Mapping[str, str]


@cache
def place_members() -> PlaceMembers:
    """The packaged `data/place_members.json`, read once."""
    path = (
        importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
        / "data"
        / _MEMBERS_FILE
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return PlaceMembers(
        regions={ref: frozenset(row["members"]) for ref, row in raw["regions"].items()},
        parts={ref: row["in"] for ref, row in raw["parts"].items()},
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
    """The countries inside the region or group `ref`, `None` where no list declares them."""
    declared = place_members().regions.get(ref)
    return declared if declared is not None else countries_of(policy, ref)
