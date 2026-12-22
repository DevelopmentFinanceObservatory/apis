"""The declared member lists of regions (`pack.place_members`)."""

from __future__ import annotations

import importlib.resources
import json
from itertools import combinations

from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
    declared_countries,
    past_countries,
    place_members,
)
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy


def test_each_list_has_countries_and_a_dated_source():
    raw = json.loads(
        (
            importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
            / "data"
            / "place_members.json"
        ).read_text(encoding="utf-8")
    )
    for ref, row in (*raw["regions"].items(), *raw["past_members"].items()):
        assert row["members"] and all(m.startswith("country/") for m in row["members"]), ref
        assert row["sources"] and set(row["sources"]) <= set(raw["sources"]), ref
    for ref, row in raw["past_members"].items():
        present = raw["regions"].get(ref, {}).get("members", ())
        assert not set(row["members"]) & set(present), ref
    assert set(raw["past_members_not_known"]) <= set(raw["regions"])
    assert all(source["read"] for source in raw["sources"].values())


def test_each_part_leads_to_a_country():
    parts = place_members().parts
    for ref in parts:
        met = [ref]
        while met[-1] in parts:
            assert parts[met[-1]] not in met
            met.append(parts[met[-1]])
        assert met[-1].startswith("country/"), ref


def test_every_region_of_the_policy_is_declared_and_the_continents_share_no_country():
    policy = shared_membership_policy()
    kinds = {membership.ref: policy.kind_of(membership.ref) for membership in policy}
    regions = {ref for ref, kind in kinds.items() if kind != "group"}
    assert regions <= set(place_members().regions)
    continents = sorted(
        ref for ref, kind in kinds.items() if kind == "continent" and "/" not in ref
    )
    assert len(continents) == 6
    for one, other in combinations(continents, 2):
        shared = place_members().regions[one] & place_members().regions[other]
        assert not shared, (one, other)


def test_a_group_with_no_list_takes_the_policys_members():
    assert "groups/NATO" not in place_members().regions
    assert "country/FRA" in (
        declared_countries(shared_membership_policy(), "groups/NATO") or frozenset()
    )
    assert declared_countries(shared_membership_policy(), "undata-geo/G00152000") is None


def test_a_member_that_left_is_apart_from_those_a_group_has():
    policy = shared_membership_policy()
    for group, country in (
        ("EuropeanUnion", "country/GBR"),
        ("groups/OPEC", "country/AGO"),
        ("undata-geo/G00500470", "country/IDN"),
        ("groups/UN.LDC", "country/BWA"),
    ):
        assert country in past_countries(policy, group)
        assert country not in (declared_countries(policy, group) or frozenset())
