"""The declared member lists of regions (`pack.place_members`)."""

from __future__ import annotations

import importlib.resources
import json
from itertools import combinations

from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
    declared_countries,
    join_days,
    past_countries,
    place_members,
)
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

_FILE = (
    importlib.resources.files("dfo_data_tools.indexes.entity_resolution")
    / "data"
    / "place_members.json"
)


def test_each_list_has_countries_and_a_dated_source():
    raw = json.loads(_FILE.read_text(encoding="utf-8"))
    for ref, row in (*raw["regions"].items(), *raw["past_members"].items()):
        assert row["members"] or ref in raw["past_members"], ref
        assert all(member.startswith("country/") for member in row["members"]), ref
        assert row["sources"] and set(row["sources"]) <= set(raw["sources"]), ref
    for ref, row in raw["past_members"].items():
        present = raw["regions"].get(ref, {}).get("members", ())
        assert not set(row["members"]) & set(present), ref
    for ref, row in raw["join_years"].items():
        assert row["sources"] and set(row["sources"]) <= set(raw["sources"]), ref
        assert row["members"].keys() <= set(
            declared_countries(shared_membership_policy(), ref) or ()
        ), ref
    assert all(row["sources"] for row in raw["parts"].values() if "since" in row)
    assert all(source["read"] for source in raw["sources"].values())


def test_the_parts_of_a_division_share_no_country():
    policy = shared_membership_policy()
    for cells in place_members().partitions:
        members = [
            {m for ref in cell for m in declared_countries(policy, ref) or ()} for cell in cells
        ]
        assert all(members)
        for one, other in combinations(members, 2):
            assert not one & other


def test_each_part_leads_to_a_country():
    parts = place_members().parts
    for ref in parts:
        met = [ref]
        while met[-1] in parts:
            assert parts[met[-1]] not in met
            met.append(parts[met[-1]])
        assert met[-1].startswith("country/"), ref


def test_a_region_with_the_days_of_a_group_has_one_for_each_member():
    policy, known = shared_membership_policy(), place_members()
    assert known.join_days_of.keys() <= known.regions.keys()
    for ref, group in known.join_days_of.items():
        assert known.regions[ref] <= (join_days(policy, ref) or {}).keys(), ref
        assert join_days(policy, ref) == join_days(policy, group)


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


def test_every_group_that_changes_says_whether_its_past_members_are_known():
    """A group no row describes would add up beside a country that has left it."""
    raw = json.loads(_FILE.read_text(encoding="utf-8"))
    policy = shared_membership_policy()
    kinds = {membership.ref: policy.kind_of(membership.ref) for membership in policy}
    # The lists UN M49, the graph or a place's own name gives do not change, and nor do the
    # policy's regions and continents.
    fixed = {"m49", "graph", "own_name"}
    changing = {ref for ref, kind in kinds.items() if kind == "group"} | {
        ref
        for ref, row in raw["regions"].items()
        if not set(row["sources"]) <= fixed | {"iso_3166_3", "wikipedia_yugoslavia"}
        and kinds.get(ref, "group") == "group"
    }
    assert changing <= set(raw["past_members"]) | set(raw["past_members_not_known"])


def test_a_member_that_left_is_apart_from_those_a_group_has():
    policy = shared_membership_policy()
    for group, country in (
        ("EuropeanUnion", "country/GBR"),
        ("groups/OPEC", "country/AGO"),
        ("undata-geo/G00500470", "country/IDN"),
        ("groups/UN.LDC", "country/BWA"),
        ("groups/UN.LDC", "country/LAO"),
        ("undata-geo/G00404000", "country/LAO"),
        ("GroupOfSeven", "country/RUS"),
        ("WorldBankSouthAsia", "country/PAK"),
        ("groups/Commonwealth", "country/IRL"),
        ("groups/G77", "country/MEX"),
    ):
        assert country in past_countries(policy, group)
        assert country not in (declared_countries(policy, group) or frozenset())


def test_a_group_whose_past_is_known_does_not_ask_about_every_other_country():
    known = place_members()
    for group in (
        "WorldBankSouthAsia",
        "WorldBankSubSaharanAfricaExcludingHighIncome",
        "GroupOfSeven",
        "groups/G20",
        "groups/NATO",
        "groups/OECD.DAC.Region.SouthOfSahara",
    ):
        assert group in known.past and group not in known.may_lack
