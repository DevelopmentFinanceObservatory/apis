"""The declared member lists of regions (`pack.place_members`)."""

from __future__ import annotations

import importlib.resources
import json
from itertools import combinations

import pytest

from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
    countries_of,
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
    listed = [(ref, row) for ref, row in raw["regions"].items() if "members" in row]
    for ref, row in (*listed, *raw["past_members"].items()):
        assert row["members"] or ref in raw["past_members"], ref
        assert all(member.startswith("country/") for member in row["members"]), ref
        assert row["sources"] and set(row["sources"]) <= set(raw["sources"]), ref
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
    for ref, group in known.join_days_of.items():
        days = join_days(policy, ref)
        assert days == join_days(policy, group)
        if ref not in known.members_of or days is not None:
            assert (declared_countries(policy, ref) or frozenset()) <= (days or {}).keys(), ref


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


def test_no_two_lists_of_one_group_disagree():
    """A figure sums the policy's members and the double-counting check reads these lists, so a
    second list of one group would let a country be summed and called outside it."""
    policy, known = shared_membership_policy(), place_members()
    groups = {
        group.ref: countries_of(policy, group.ref) for group in policy if group.kind == "group"
    }
    assert not groups.keys() & known.regions.keys()
    assert set(known.members_of.values()) <= groups.keys()
    copies = {
        ref: sorted(group for group, held in groups.items() if held == members)
        for ref, members in known.regions.items()
        if ref not in policy
    }
    assert not {ref: held for ref, held in copies.items() if held}
    for ref in known.members_of:
        # A member in both is a list to give up, since `also` only adds what the policy lacks.
        assert not known.also.get(ref, frozenset()) & (groups[known.members_of[ref]] or frozenset())
    for ref, left in known.past.items():
        # Read from the lists themselves: `past_countries` leaves out a country still listed.
        assert not left & (declared_countries(policy, ref) or frozenset()), ref


@pytest.mark.parametrize(
    ("whole", "parts"),
    [
        ("WorldBankMiddleIncome", ("WorldBankLowerMiddleIncome", "WorldBankUpperMiddleIncome")),
        ("WorldBankLowAndMiddleIncome", ("WorldBankLowIncome", "WorldBankMiddleIncome")),
        ("undata-geo/G00100300", ("WorldBankMiddleIncome",)),
        ("undata-geo/G00100200", ("WorldBankLowAndMiddleIncome",)),
    ],
)
def test_a_group_made_of_others_has_their_countries(whole: str, parts: tuple[str, ...]):
    policy = shared_membership_policy()
    assert declared_countries(policy, whole) == frozenset().union(
        *(declared_countries(policy, part) or frozenset() for part in parts)
    )


def test_the_least_developed_countries_are_the_uns_43():
    policy = shared_membership_policy()
    members = declared_countries(policy, "groups/UN.LDC") or frozenset()
    assert len(members) == 43
    assert set(policy.get("groups/UN.LDC").places()) == members
    for part in ("undata-geo/G00404100", "undata-geo/G00404300"):
        assert (declared_countries(policy, part) or frozenset()) <= members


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
        if "members" in row
        and not set(row["sources"]) <= fixed | {"iso_3166_3", "wikipedia_yugoslavia"}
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
