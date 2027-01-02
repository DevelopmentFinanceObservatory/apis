"""Whether a side of a flow reads as its whole population, from the code index alone."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass

from dfo_apis.search.families.places.named_group import NamedGroup
from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityWindow
from dfo_apis.search.reading.words.dates import TrailingSpan
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    POPULATION_CLASS,
    PartyClass,
    PartyRow,
    WholeMarker,
    WholeTotalSet,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def total_label(total: str) -> str:
    """Used on every door, so a group bound as one total party is always named alike."""
    row = get_index().parties.get(total)
    return row.label if row is not None and row.label else total


@dataclass(frozen=True, slots=True)
class WholeReading:
    """`total` is `None` for a set. A containing total covers no class and `group_id` names its
    registry group.
    """

    axis: RoleAxis
    members: tuple[str, ...]
    total: str | None
    label: str
    whole_of: tuple[PartyClass, ...]
    group_id: str | None = None

    def named_group(self) -> NamedGroup:
        """A single total has no members, so a role binding it is no named set."""
        return NamedGroup(
            label=self.label,
            dcid=None,
            member_dcids=frozenset() if self.total is not None else frozenset(self.members),
            total=self.total,
            group_id=self.group_id,
            whole_of=self.whole_of,
        )


@dataclass(frozen=True, slots=True)
class YearsAsked:
    """`trailing` is the window a "last N years" span's newest year may lie in. `first_read` is the
    first year its read lists.
    """

    first: int
    last: int
    trailing: TrailingSpan | None = None
    first_read: int | None = None


def identity_years(window: IdentityWindow) -> YearsAsked | None:
    if window.kind != "range" or window.start_year is None or window.end_year is None:
        return None
    return YearsAsked(first=window.start_year, last=window.end_year)


def _within(marker: WholeMarker, years: YearsAsked | None) -> bool:
    """Whether `marker` covers every year of `years`.

    A windowed marker needs both ends inside it, since an open or `latest` end can reach years never
    checked. A trailing span's check is provisional until its observations are read.
    """
    if marker.years is None:
        return True
    if years is None:
        return False
    first, last = marker.years
    if years.trailing is None:
        return first <= years.first and years.last <= last
    newest = min(years.last, last)
    settled = years.trailing.settled(newest, floor=years.first_read or first)
    assert settled.start_year is not None
    return first <= settled.start_year and years.first <= newest


def _markers(party: PartyRow, datasets: Sequence[str]) -> list[WholeMarker] | None:
    markers = [marker for dataset in datasets if (marker := party.marker(dataset)) is not None]
    return markers if len(markers) == len(datasets) else None


def whole_total_set_of(members: frozenset[str]) -> WholeTotalSet | None:
    return next((s for s in get_index().whole_total_sets if frozenset(s.members) == members), None)


def whole_reading(
    dcids: Collection[str], *, datasets: Sequence[str], years: YearsAsked | None
) -> WholeReading | None:
    """The whole population `dcids` stand for in every one of `datasets` over `years`, or `None`.

    One dcid needs agreeing markers, several must be exactly one whole total set, and what they
    cover must include the `official` class.
    """
    return _reading(dcids, datasets=datasets, within=lambda marker: _within(marker, years))


def whole_population(dcids: Collection[str], *, datasets: Sequence[str]) -> WholeReading | None:
    """`whole_reading` without the years check. The Spec rechecks over the identity's window."""
    return _reading(dcids, datasets=datasets, within=lambda _marker: True)


def _reading(
    dcids: Collection[str],
    *,
    datasets: Sequence[str],
    within: Callable[[WholeMarker], bool],
) -> WholeReading | None:
    index = get_index()
    members = frozenset(dcids)
    if not datasets or not members:
        return None
    if len(members) == 1:
        (dcid,) = members
        whole_set = None
        parties = [index.parties.get(dcid)]
    else:
        whole_set = whole_total_set_of(members)
        if whole_set is None:
            return None
        parties = [index.parties.get(dcid) for dcid in whole_set.members]
    covered: set[PartyClass] = set()
    for party in parties:
        if party is None or (markers := _markers(party, datasets)) is None:
            return None
        if len({marker.covers for marker in markers}) != 1:
            return None
        if not all(within(marker) for marker in markers):
            return None
        covered.update(markers[0].covers)
    if POPULATION_CLASS not in covered:
        return None
    first = parties[0]
    assert first is not None
    if whole_set is not None:
        return WholeReading(
            axis=whole_set.axis,
            members=whole_set.members,
            total=None,
            label=whole_set.phrase,
            whole_of=tuple(sorted(covered)),
        )
    return WholeReading(
        axis=first.sole_axis(),
        members=(first.dcid,),
        total=first.dcid,
        label=total_label(first.dcid),
        whole_of=tuple(sorted(covered)),
    )


def identity_whole_groups(identity: BaseIdentity) -> dict[str, NamedGroup]:
    """The roles whose entities read as their side's whole population over the identity's window.

    An identity naming every member of a whole total set reads as the set on a resubmit posting no
    group, since it does not include the request's words.
    """
    dataset = identity_dataset(identity)
    if dataset is None:
        return {}
    years = identity_years(identity.requested_window)
    groups: dict[str, NamedGroup] = {}
    for role, dcids in identity.entities.items():
        reading = whole_reading(dcids, datasets=(dataset,), years=years)
        if reading is not None and reading.axis == role_key_axis(role):
            groups[role] = reading.named_group()
    return groups


def unread_whole_group(group: NamedGroup, dcids: Collection[str]) -> NamedGroup | None:
    """A group whose identity no longer reads the role whole: `None` for one total, else the plain
    set.
    """
    return None if group.total is not None else plain_whole_set(dcids)


def plain_whole_set(dcids: Collection[str]) -> NamedGroup | None:
    """A named set for exactly a whole total set's members, with no whole reading and no graph node."""
    members = frozenset(dcids)
    whole_set = whole_total_set_of(members)
    if whole_set is None:
        return None
    return NamedGroup(label=whole_set.phrase, dcid=None, member_dcids=members)


def whole_groups_over_identity(
    identity: BaseIdentity, roles: Iterable[str]
) -> dict[str, NamedGroup]:
    """A role outside `roles` gains no whole population."""
    asked = set(roles)
    return {role: group for role, group in identity_whole_groups(identity).items() if role in asked}
