"""Builds the membership policy over the groups and the regions.

A region's members are those `data/place_members.json` declares for it, after UN M49, and
resolvekit gives the region its name and class and each member its name. Resolvekit's
containment is not read for members: it reaches a territory through the state it belongs to, which
puts New Caledonia in Europe, and it places Kosovo in no region.

The builders read resolvekit's stores, which are thread-affine: run them on the thread that opened
the resolver they read. The objects they return are immutable snapshots that any thread can read."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.entity_resolution.pack.groups import GroupRegistry
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    COUNTRY_CLASS,
    GEO_DOMAIN,
    REGION_CLASSES,
    Membership,
    MembershipPolicy,
    Row,
    Sovereignty,
    authority,
    policy_data,
)
from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members
from dfo_data_tools.indexes.entity_resolution.pack.regions import identity_to_dcid
from dfo_data_tools.platform.vocabulary.place_names import place_name

if TYPE_CHECKING:
    from resolvekit import Resolver


def build_regions(
    resolver: Resolver, *, sovereignty: Sovereignty
) -> tuple[list[Membership], frozenset[str]]:
    """One membership per continent and UN M49 subregion that maps to a dcid and has a declared
    list (`place_members`), and the dcids of the regions left out.

    The World (the policy file's `root`) is no region and is skipped outright. A region with no
    list (Antarctica) is left out, so a lookup refuses it instead of answering an empty list, and
    its dcid is returned as omitted (`MembershipPolicy.omitted_regions`). A member resolvekit
    has no country record for, such as Guam, has no label in `Membership.member_labels`.

    Raises:
        ValueError: the policy file declares as root a region absent from resolvekit.
    """
    declared = policy_data()
    region_authority = authority(resolver, "UN M49 regions as declared")
    store = resolver.store_for(GEO_DOMAIN)
    regions = [
        (region, region_class)
        for region_class in REGION_CLASSES
        for region in store.list_entities_by_type(region_class)
    ]
    if declared.root not in {region.entity_id for region, _ in regions}:
        raise ValueError(f"membership policy names an unknown root: {declared.root!r}")
    names = {
        dcid: place_name(dcid, country.canonical_name)
        for country in store.list_entities_by_type(COUNTRY_CLASS)
        if (dcid := identity_to_dcid(country.entity_id)) is not None
    }
    memberships: list[Membership] = []
    omitted: set[str] = set()
    for region, region_class in regions:
        ref = identity_to_dcid(region.entity_id)
        if ref is None or region.entity_id == declared.root:
            continue
        members = place_members().regions.get(ref)
        if members is None:
            omitted.add(ref)
            continue
        memberships.append(
            Membership(
                ref=ref,
                entity_id=region.entity_id,
                label=place_name(ref, region.canonical_name),
                kind="region",
                authority=region_authority,
                dated=False,
                rows=tuple(Row(member=m, member_class=COUNTRY_CLASS) for m in sorted(members)),
                sovereignty=sovereignty,
                incomplete=declared.incomplete_region_projections,
                member_labels={m: names[m] for m in members if m in names},
                region_class=region_class,
            )
        )
    return memberships, frozenset(omitted)


def build_policy(resolver: Resolver, *, groups: GroupRegistry) -> MembershipPolicy:
    """The policy over `groups` and the regions, sharing the groups' sovereignty.

    A group whose id `group_ids.json` maps to a region the policy has ("Africa (DAC)" to
    `africa`) is answered by that region, so the policy has the region alone under the id.

    Raises:
        ValueError: such a group's members under the default projection differ from the
            region's, or the group has a place the region lacks. The region may have territories
            the group's authority leaves out, as the DAC does Réunion.
    """
    regions, omitted = build_regions(resolver, sovereignty=groups.sovereignty)
    regions_by_ref = {region.ref: region for region in regions}
    kept: list[Membership] = []
    for group in groups:
        region = regions_by_ref.get(group.ref)
        if region is None:
            kept.append(group)
        elif group.members() != region.members() or not set(group.places()) <= set(region.places()):
            raise ValueError(
                f"group {group.entity_id!r} maps to region {group.ref!r} but their members differ"
            )
    return MembershipPolicy([*kept, *regions], omitted_regions=omitted)


def with_region_places(groups: GroupRegistry, *, policy: MembershipPolicy) -> GroupRegistry:
    """`groups` with each group a region answers for (`build_policy`) given the region's members.
    It keeps its name, so "Africa (DAC)" and `africa`, one id, count the same places."""
    return GroupRegistry(
        [
            replace(
                group,
                authority=region.authority,
                dated=region.dated,
                rows=region.rows,
                incomplete=region.incomplete,
                member_labels={**region.member_labels, **group.member_labels},
            )
            if policy.holds_region(group.ref) and (region := policy.get(group.ref))
            else group
            for group in groups
        ],
        sovereignty=groups.sovereignty,
    )
