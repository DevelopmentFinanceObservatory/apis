"""The region axis: whether a summed recipient region counts its residual buckets ("Africa,
unallocated by country").

A summed region binds members and residuals so they equal the total. Rankings and member lists read
members alone. A region the OECD counts differently (`REGION_READINGS`) offers both readings.
"""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.spec.scope import (
    EntitiesBinding,
    Option,
    OptionAvailability,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.tables import AxisTable, ScopeFacts
from dfo_apis.search.scope.vocabulary import REGION_MEMBERS_AND_RESIDUALS, REGION_MEMBERS_ONLY
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    OPTION_LABELS,
    REGION_NAMES,
    REGION_READINGS,
    RegionReading,
)
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.entity_resolution.pack.membership import COUNTRY_CLASS, MembershipPolicy
from dfo_data_tools.indexes.entity_resolution.pack.place_members import members_between
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

REGION_RULE = "region_residuals"
REGION_ROLE: Final = "destination"
_AXIS: RoleAxis = "destination"
_REGION_NAMES = dict(REGION_NAMES)


def is_residual(dcid: str, index: CodeIndex, *, axis: RoleAxis | None) -> bool:
    """Whether `dcid` is a residual in every dataset publishing it on `axis`. No residual off a flow
    axis.
    """
    party = index.parties.get(dcid)
    return axis is not None and party is not None and party.kinds_over(axis) == {"residual"}


def without_residuals(
    dcids: Iterable[str], index: CodeIndex, *, axis: RoleAxis | None
) -> list[str]:
    return [dcid for dcid in dcids if not is_residual(dcid, index, axis=axis)]


def published_residuals(
    total: PartyRow, *, datasets: Collection[str], index: CodeIndex
) -> tuple[str, ...]:
    """Empty with no `datasets`, and for an independently published total."""
    served = set(datasets)
    return tuple(
        sorted(
            dcid
            for dcid in total.residuals
            if (party := index.parties.get(dcid)) is not None and party.publishes(_AXIS, served)
        )
    )


def sums_recipients(operations: Sequence[Operation]) -> bool:
    """Whether the recipient region is read as one sum: no operation but `aggregate` runs over the
    recipients or places.
    """
    return all(
        operation.verb == "aggregate"
        for operation in operations
        if operation.over in (_AXIS, "place")
    )


_READINGS_BY_REGION = {row.region: row for row in REGION_READINGS}
_READINGS_BY_TOTAL = {row.total: row for row in REGION_READINGS}


def oecd_region_reading(region: str) -> RegionReading | None:
    return _READINGS_BY_REGION.get(region)


def policy_members(ref: str) -> frozenset[str]:
    return _members_held(shared_membership_policy(), ref)


@functools.cache
def _members_held(policy: MembershipPolicy, ref: str) -> frozenset[str]:
    """Cached by policy and ref, so one policy's answer is not given under another."""
    return frozenset(policy.places(ref))


def policy_members_throughout(ref: str, first: date, last: date) -> frozenset[str]:
    """The members on every day from `first` to `last`. A member's rows are merged, so a next-day
    rejoin counts throughout.
    """
    policy = shared_membership_policy()
    if ref not in policy:
        return frozenset()
    spans: dict[str, list[tuple[date, date]]] = {}
    for row in policy.get(ref).rows:
        if row.member_class == COUNTRY_CLASS:
            spans.setdefault(row.member, []).append(
                (row.valid_from or date.min, row.valid_until or date.max)
            )
    return frozenset(member for member, held in spans.items() if _covers(held, first, last))


def region_residuals(
    group: EntityGroup, members: Collection[str], index: CodeIndex
) -> frozenset[str]:
    refs = [ref for ref in (group.ref, group.group_id) if ref]
    total = region_total(sorted(members), group_refs=refs, index=index)
    return frozenset() if total is None else frozenset(total.residuals)


def _covers(spans: list[tuple[date, date]], first: date, last: date) -> bool:
    """`spans` end exclusive."""
    reached = first
    for start, until in sorted(spans):
        if start > reached:
            return False
        if until > reached:
            reached = until
        if reached > last or reached == date.max:
            return True
    return False


def policy_members_between(ref: str, first: date, last: date) -> frozenset[str]:
    """The members on any day from `first` to `last`."""
    return members_between(shared_membership_policy(), ref, first, last)


def counts_oecd_region(total: PartyRow, *, datasets: Collection[str], index: CodeIndex) -> bool:
    """Whether a dataset publishes the total or one of its residuals."""
    return total.publishes(_AXIS, set(datasets)) or bool(
        published_residuals(total, datasets=datasets, index=index)
    )


def region_total(
    held: Sequence[str],
    *,
    group_refs: Sequence[str],
    index: CodeIndex,
    by_members: bool = False,
) -> PartyRow | None:
    """The total summing the region a role reads, or None.

    Matched by group, then by members, then by the most residuals (the fewest among equals, so a
    subregion beats its continent).
    """
    for ref in group_refs:
        row = oecd_region_reading(ref)
        total = index.parties.get(row.total) if row is not None else index.totals_by_group.get(ref)
        if total is not None and total.sums_members and total.residuals:
            return total
    members = frozenset(without_residuals(held, index, axis=_AXIS))
    if len(members) > 1:
        for row in REGION_READINGS:
            total = index.parties.get(row.total)
            if (
                total is not None
                and total.totals is not None
                and members in (policy_members(row.region), policy_members(total.totals))
            ):
                return total
    held_set = set(held)
    counted = [
        (len(held_set.intersection(total.residuals)), total)
        for total in index.totals_by_group.values()
        if total.sums_members
    ]
    best = min(
        ((count, total) for count, total in counted if count),
        key=lambda pair: (-pair[0], len(pair[1].residuals), pair[1].dcid),
        default=None,
    )
    if best is not None:
        return best[1]
    named = _group_of_members(members, index=index) if by_members else None
    return None if named is None else named[1]


def _group_of_members(members: frozenset[str], *, index: CodeIndex) -> tuple[str, PartyRow] | None:
    """None for fewer than two members, or unless exactly one group has them."""
    if len(members) < 2:
        return None
    named = [
        (group, total)
        for group, total in index.totals_by_group.items()
        if total.sums_members and total.residuals and policy_members(group) == members
    ]
    return named[0] if len(named) == 1 else None


def stored_region_groups(
    identity: BaseIdentity, *, index: CodeIndex
) -> dict[EntityRoleKey, EntityGroup]:
    """The group a stored definition's recipients name by their members alone."""
    members = frozenset(identity.entities.get(REGION_ROLE, ()))
    for row in REGION_READINGS:
        total = index.parties.get(row.total)
        if total is None or total.totals is None or len(members) < 2:
            continue
        if members == policy_members(row.region):
            return {REGION_ROLE: EntityGroup(ref=row.region, label=row.name)}
        if members == policy_members(total.totals):
            return {REGION_ROLE: EntityGroup(group_id=total.totals, label=row.name)}
    named = _group_of_members(members, index=index)
    if named is None:
        return {}
    group, total = named
    if group.startswith("groups/"):
        return {REGION_ROLE: EntityGroup(group_id=group, label=total.label or group)}
    label = _REGION_NAMES.get(total.dcid) or total.label or group
    return {REGION_ROLE: EntityGroup(ref=group, label=label.removeprefix("the "))}


def region_groups(
    groups: Mapping[EntityRoleKey, EntityGroup], identity: BaseIdentity, *, index: CodeIndex
) -> dict[EntityRoleKey, EntityGroup]:
    """`groups` with the recipient group restated for the reading `identity` binds, so switching
    readings keeps the region named.
    """
    group = groups.get(REGION_ROLE)
    reading = None if group is None else _group_reading(group, index)
    if group is None or reading is None:
        return dict(groups)
    total = index.parties.get(reading.total)
    if total is None or total.totals is None:
        return dict(groups)
    members = frozenset(
        without_residuals(identity.entities.get(REGION_ROLE, ()), index, axis=_AXIS)
    )
    if members == policy_members(total.totals) and group.group_id != total.totals:
        restated = EntityGroup(label=group.label, group_id=total.totals)
    elif members == policy_members(reading.region) and group.ref != reading.region:
        restated = EntityGroup(ref=reading.region, label=group.label)
    else:
        return dict(groups)
    return {**groups, REGION_ROLE: restated}


def _group_reading(group: EntityGroup, index: CodeIndex) -> RegionReading | None:
    if group.ref is not None and (row := _READINGS_BY_REGION.get(group.ref)) is not None:
        return row
    if group.group_id is None:
        return None
    return next(
        (
            row
            for row in REGION_READINGS
            if (total := index.parties.get(row.total)) is not None
            and total.totals == group.group_id
        ),
        None,
    )


def region_rule(
    base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts
) -> AxisTable | None:
    """The region axis of `base`, or None. A role listing only some of a region's members reads no
    region.

    The identity's option comes first in the preference, so only a switch moves it. A part that does
    not sum the region offers residuals as unavailable.
    """
    held = base.entities.get(REGION_ROLE)
    if not held:
        return None
    index = facts.index
    part = facts.part
    group = part.entity_groups.get(REGION_ROLE)
    group_refs = [] if group is None else [ref for ref in (group.ref, group.group_id) if ref]
    total = region_total(
        held, group_refs=group_refs, index=index, by_members=part.regions_by_members
    )
    if total is None or total.dcid in held:
        return None
    bound = [dcid for dcid in held if dcid in total.residuals]
    residuals = tuple(sorted(bound)) or published_residuals(
        total, datasets=part.datasets, index=index
    )
    members = without_residuals(held, index, axis=_AXIS)
    reading = _READINGS_BY_TOTAL.get(total.dcid)
    regions = [ref for ref in (total.totals, None if reading is None else reading.region) if ref]
    if not members or not any(
        (places := policy_members(ref)) and places <= set(members) for ref in regions
    ):
        return None
    if reading is not None:
        if not counts_oecd_region(total, datasets=part.datasets, index=index):
            return None
        readings = _oecd_readings(
            reading, total, residuals, held_members=frozenset(members), binds_residuals=bool(bound)
        )
    elif residuals:
        region = _REGION_NAMES.get(total.dcid) or total.label or total.dcid
        readings = _Readings(
            with_residuals=list(residuals),
            members_only=[],
            with_residuals_label=OPTION_LABELS.region_with_residuals.format(region=region),
            members_only_label=OPTION_LABELS.region_members_only.format(
                region_of=_possessive(region), places=_places_noun(total.totals)
            ),
            held=REGION_MEMBERS_AND_RESIDUALS if bound else REGION_MEMBERS_ONLY,
        )
    else:
        return None
    if readings is None:
        return None
    summed = sums_recipients(part.operations)
    with_residuals = Option(
        option_id=REGION_MEMBERS_AND_RESIDUALS,
        label=readings.with_residuals_label,
        binding=EntitiesBinding(role=REGION_ROLE, add=readings.with_residuals),
        availability=(
            OptionAvailability(status="available")
            if summed
            else OptionAvailability(status="unavailable", code="residuals_need_summed_region")
        ),
    )
    members_only = Option(
        option_id=REGION_MEMBERS_ONLY,
        label=readings.members_only_label,
        binding=EntitiesBinding(role=REGION_ROLE, add=readings.members_only),
        availability=OptionAvailability(status="available"),
    )
    held_id = readings.held
    return AxisTable(
        axis="region",
        options=(with_residuals, members_only),
        preference=(
            (
                held_id,
                *(o for o in (REGION_MEMBERS_AND_RESIDUALS, REGION_MEMBERS_ONLY) if o != held_id),
            )
            if summed
            else (REGION_MEMBERS_ONLY,)
        ),
        held=held_id,
        rules={held_id: REGION_RULE},
    )


@dataclass(frozen=True, kw_only=True)
class _Readings:
    with_residuals: list[str]
    members_only: list[str]
    with_residuals_label: str
    members_only_label: str
    held: str


def _oecd_readings(
    reading: RegionReading,
    total: PartyRow,
    residuals: Sequence[str],
    *,
    held_members: frozenset[str],
    binds_residuals: bool,
) -> _Readings | None:
    """The two readings of a region the OECD counts differently. Each option records what it adds,
    so a switch removes the other's. None when either is empty or they match.
    """
    oecd = policy_members(total.totals) if total.totals is not None else frozenset()
    place = policy_members(reading.region)
    if not oecd or not place:
        return None
    as_oecd = [*sorted(oecd - place), *residuals]
    as_place = sorted(place - oecd)
    if not as_oecd and not as_place:
        return None
    holds_oecd = held_members == oecd and oecd != place
    return _Readings(
        with_residuals=as_oecd,
        members_only=as_place,
        with_residuals_label=OPTION_LABELS.region_as_oecd_counts.format(
            region=reading.name, count=len(oecd), places=_places_noun(total.totals)
        ),
        members_only_label=OPTION_LABELS.region_place_members.format(
            region_of=_possessive(reading.name),
            count=len(place),
            places=_places_noun(reading.region),
        ),
        held=(
            REGION_MEMBERS_AND_RESIDUALS if binds_residuals or holds_oecd else REGION_MEMBERS_ONLY
        ),
    )


def _places_noun(ref: str | None) -> str:
    policy = shared_membership_policy()
    return policy.get(ref).places_noun if ref is not None and ref in policy else "countries"


def _possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"
