"""Builds the membership policy over the groups and regions.

Region members come from `place_members.json`, since resolvekit containment puts New Caledonia in
Europe and Kosovo nowhere. The builders read thread-affine stores, so run them on the resolver's
thread. The results are immutable.
"""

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
    """One membership per declared continent and subregion, and the dcids left out.

    A region with no list (Antarctica) is omitted, so a lookup refuses it instead of answering an
    empty list. Raises `ValueError` when the declared root is absent from resolvekit.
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
    """A group that `group_ids.json` maps to a region is answered by that region.

    Raises `ValueError` when its default members differ from the region's or it has a place the
    region lacks. The region may have territories the group leaves out.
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
