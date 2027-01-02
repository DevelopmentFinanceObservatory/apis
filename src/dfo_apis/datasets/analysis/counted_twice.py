"""What a run tells the engine of the places and parties it adds up, so an evaluation can state two
that include the same amounts, such as Kenya and the World. A `/v2` build stores what is found,
so a failed graph read ends it for a retry unless the finding is certain without it.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from time import monotonic

from dfo_frame_grammar.grammar import parse_time_period

from dfo_analysis_engine.kernel.memberships import (
    Memberships,
    Pays,
    PlaceOverlap,
    PlacesNotTold,
    SeriesFacts,
)
from dfo_analysis_engine.kernel.party_totals import PartyCells
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE
from dfo_apis.datasets.analysis.place_overlaps import (
    Group,
    JoinDays,
    PlaceOverlaps,
    first_day,
    in_all_from,
    is_country,
    overlap_from,
    with_the_inner,
)
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.indexes.code_index.model.declarations import (
    PARTIES_COUNTED_IN_TOTALS,
)
from dfo_data_tools.indexes.code_index.model.multilaterals import COUNTRY_PREFIX
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    FUNDER_TOTALS,
    OUTSIDE_FUNDERS,
    REDISTRIBUTED_PROVIDERS,
)
from dfo_data_tools.indexes.code_index.model.series_relations import (
    SeriesDefinition,
    SeriesRelations,
    at_one_date,
    counts_payment,
    donors_in,
    gives_bilaterally,
    party_inside,
    passes_on,
    receives_core,
)
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_KIND_FIELD,
    EnrichmentLookup,
    row_party_cell,
)
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

logger = logging.getLogger(__name__)

CHECK_BUDGET_S = 5.0
"""Graph reads do not count. Past this budget an overlap is not known."""


_DAY_NOT_KNOWN = "9999-12-31"
"""After every period."""


@dataclass(kw_only=True)
class BuildReads:
    """The time of one run's check, and its graph reads. A read does not count against
    `CHECK_BUDGET_S`, so a slow graph does not leave an overlap unknown. After the first read
    error no more are made.
    """

    enrichment: EnrichmentLookup
    deadline: float | None = None
    unread: GraphReadError | None = None
    _ends_at: float | None = None

    def spent(self) -> bool:
        return monotonic() >= self._end()

    def _end(self) -> float:
        if self._ends_at is None:
            self._ends_at = monotonic() + CHECK_BUDGET_S
        return self._ends_at

    def lookup(self, refs: Iterable[str]) -> Mapping[str, Mapping[str, str]]:
        return self._read(lambda: self.enrichment.lookup(refs, deadline=self.deadline))

    def containers(self, refs: Iterable[str]) -> Mapping[str, tuple[str, ...]]:
        return self._read(lambda: self.enrichment.containers(refs, deadline=self.deadline))

    def _read[T](self, read: Callable[[], T]) -> T:
        """Raises:
        GraphReadError: This read or an earlier one of the run failed.
        """
        if self.unread is not None:
            raise self.unread
        ends_at, started = self._end(), monotonic()
        try:
            return read()
        except (GraphReadError, GraphCapExceededError) as exc:
            self.unread = GraphReadError(f"what the sums count twice: {exc}")
            raise self.unread from exc
        finally:
            self._ends_at = ends_at + monotonic() - started


def run_memberships(
    *,
    codes: CodeIndex,
    reads: BuildReads,
) -> Memberships:
    """`Memberships.series` is `None`, so no series, years or shares are compared. A caller with
    words for each fault puts `series_facts` there.
    """
    overlaps = PlaceOverlaps(reads=reads)
    parties = _Parties(codes=codes)

    def known(role: str) -> PlaceOverlaps | _Parties:
        return overlaps if role == PLACE_ROLE else parties

    return Memberships(
        parties=functools.partial(total_members, codes),
        places=functools.partial(_places_overlapping, overlaps),
        shared_in=lambda role, *pair: known(role).shared_in(*pair),
        left_over=lambda role, *pair: known(role).left_over(*pair),
        ahead=lambda role, *pair: overlaps.read_ahead(*pair) if role == PLACE_ROLE else None,
        may_meet=lambda _role, one, other: parties.may_meet(one, other),
        party=functools.partial(_party, codes),
        variables=lambda stat_var: frozenset({stat_var}),
        single=lambda role, ref: is_country(ref) if role == PLACE_ROLE else parties.is_party(ref),
        inside=functools.partial(_inside, codes),
        series=None,
        spent=reads.spent,
    )


def series_facts(codes: CodeIndex, *, unlisted: Mapping[str, SeriesDefinition]) -> SeriesFacts:
    """A series in neither is not known to be a flow, a stock or a part of any other."""
    relations, parties = SeriesRelations(codes, unlisted), _Parties(codes=codes)
    return SeriesFacts(
        relate=relations,
        relate_sums=relations.of_sums,
        passes_on=functools.partial(passes_on, index=codes),
        receives_core=functools.partial(receives_core, index=codes),
        gives_bilaterally=functools.partial(gives_bilaterally, index=codes),
        funds=parties.funds,
        counts_payment=functools.partial(counts_payment, index=codes),
        at_one_date=functools.partial(at_one_date, unlisted=unlisted, index=codes),
        part_of=codes.party_ancestors,
    )


def funders_in(provider: str, period: str) -> frozenset[str] | None:
    """The countries paying for `provider` in `period`, or `None` where no funding group is declared
    or no period named.
    """
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import members_between
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    groups = [row.funders for row in REDISTRIBUTED_PROVIDERS if row.provider == provider]
    if not groups or not period:
        return None
    read = parse_time_period(period)
    start, end = int(read.start[:4]), int(read.end[:4])
    policy, days = shared_membership_policy(), (date(start, 1, 1), date(end, 12, 31))
    outside = (
        row.funder
        for row in OUTSIDE_FUNDERS
        if row.provider == provider
        and (
            any(start <= year <= end for year in row.years)
            or (row.since is not None and row.since <= end)
        )
    )
    return frozenset(outside).union(*(members_between(policy, ref, *days) for ref in groups))


def total_members(codes: CodeIndex, total: str) -> frozenset[str] | None:
    """`None` where none are declared. A regional total includes aid to non-members of the United
    Nations, territories and former states, so every country projection is used. The policy is
    imported here because building it loads resolvekit.
    """
    from dfo_data_tools.indexes.entity_resolution.pack.place_members import countries_of
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    row = codes.parties.get(total)
    if row is None:
        return None
    if row.totals is None:
        return donors_in(codes).get(total)
    members = countries_of(shared_membership_policy(), row.totals)
    if members is None:
        return None
    return members.union(row.residuals, PARTIES_COUNTED_IN_TOTALS.get(total, ()))


def _places_overlapping(
    overlaps: PlaceOverlaps, places: Collection[str]
) -> Iterator[PlaceOverlap | PlacesNotTold]:
    try:
        yield from overlaps(places)
    except Exception:
        logger.warning("Which places overlap could not be read", exc_info=True)


@dataclass(kw_only=True)
class _Parties:
    codes: CodeIndex
    _days: dict[str, JoinDays] = field(default_factory=dict, init=False)
    _groups: dict[str, Group] = field(default_factory=dict, init=False)
    _inside: dict[str, frozenset[str]] = field(default_factory=dict, init=False)
    _pays: dict[tuple[str, str, str], Pays] = field(default_factory=dict, init=False)
    _reached: dict[str, frozenset[str] | None] = field(default_factory=dict, init=False)
    _left: dict[tuple[str, str, frozenset[str]], frozenset[str]] = field(
        default_factory=dict, init=False
    )

    def shared_in(self, one: str, other: str, shared: str, period: str) -> PlaceOverlap | None:
        """A total whose every member is in the other is what the two share, else a country comes
        before an unallocated amount.
        """
        start = first_day(period)
        group, beside = self._group(one), self._group(other)
        both = {*group.members, one} & {*beside.members, other}
        if shared not in (one, other):
            shared = min(both, key=lambda ref: (not is_country(ref), ref), default=shared)
        if group.days is None and beside.days is None:
            overlap = PlaceOverlap(places=(one, other), shared=shared)
        else:
            overlap = overlap_from(
                (one, group.days), (other, beside.days), both, start=start, shared=shared
            )
        return with_the_inner(overlap, one=group, other=beside, start=start)

    def _group(self, ref: str) -> Group:
        from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
            all_stated,
            all_that_left,
        )
        from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

        if ref not in self._groups:
            row, members = self.codes.parties.get(ref), total_members(self.codes, ref)
            group, policy = None if row is None else row.totals, shared_membership_policy()
            self._groups[ref] = Group(
                ref=ref,
                members=members or frozenset(),
                days=self._join_days(ref),
                left=None if group is None else all_that_left(policy, group),
                complete=group is not None and members is not None and all_stated(policy, group),
            )
        return self._groups[ref]

    def left_over(
        self, one: str, other: str, taken: Collection[str], period: str | None
    ) -> str | None:
        """A party in both of two (or one of them) that none of `taken` includes or may include, or
        `None`.
        """
        key = one, other, frozenset(taken)
        if key not in self._left:
            self._left[key] = self._outside(*key)
        left: Collection[str] = self._left[key]
        if left and period is not None:
            days = self._join_days(one), self._join_days(other)
            # `shared_in` says a party and a total that may lack it may overlap.
            unsure = {
                ref
                for ref in (one, other)
                if any(held is not None and held.get(ref) == _DAY_NOT_KNOWN for held in days)
            }
            left = in_all_from(first_day(period), left, *days) | (unsure & {*left})
        return min(left, key=lambda ref: (ref not in (one, other), ref), default=None)

    def _outside(self, one: str, other: str, taken: frozenset[str]) -> frozenset[str]:
        reached = set[str]()
        for ref in taken:
            if (held := self._reach(ref)) is None:
                return frozenset()
            reached |= held
        return (self._members(one) & self._members(other)) - reached

    def _join_days(self, ref: str) -> JoinDays:
        """What a total counts beside its group's members, and those that began the group, are in
        every year. A donor total may lack a member with no known day in any year, so it gets
        `_DAY_NOT_KNOWN`.
        """
        from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
            countries_of,
            join_days,
        )
        from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

        if ref not in self._days:
            row, policy = self.codes.parties.get(ref), shared_membership_policy()
            group = None if row is None else row.totals
            of_donors = row is not None and any(axis == "origin" for _, axis in row.published)
            days = None if group is None else join_days(policy, group)
            if group is not None and (of_donors or days is not None):
                of_group = countries_of(policy, group) or frozenset()
                more = {*(total_members(self.codes, ref) or ()), ref} - of_group
                unknown = dict.fromkeys(of_group if of_donors else (), _DAY_NOT_KNOWN)
                began = min((days or {}).values(), default="")
                joined = {each: "" if day == began else day for each, day in (days or {}).items()}
                days = {**unknown, **joined, **dict.fromkeys(more, "")}
            self._days[ref] = days
        return self._days[ref]

    def may_meet(self, one: str, other: str) -> bool:
        held, beside = self._reach(one), self._reach(other)
        return one == other or held is None or beside is None or not held.isdisjoint(beside)

    def funds(self, donor: str, provider: str, period: str) -> Pays:
        """Unknown for an agency and for a total with no funder as member."""
        key = donor, provider, period
        if key not in self._pays:
            self._pays[key] = self._paying(*key)
        return self._pays[key]

    def _paying(self, donor: str, provider: str, period: str) -> Pays:
        if (funders := funders_in(provider, period)) is None:
            return Pays.NOT_KNOWN
        if donor.startswith(COUNTRY_PREFIX):
            return Pays.YES if donor in funders else Pays.NO
        paid_by = {row.funders for row in REDISTRIBUTED_PROVIDERS if row.provider == provider}
        if FUNDER_TOTALS.get(donor) in paid_by:
            return Pays.YES
        if self.is_party(donor):
            return Pays.NOT_KNOWN
        members = in_all_from(first_day(period), self._members(donor), self._join_days(donor))
        return Pays.NOT_KNOWN if funders.isdisjoint(members) else Pays.YES

    def _members(self, ref: str) -> frozenset[str]:
        if ref not in self._inside:
            held = {ref} if self.is_party(ref) else total_members(self.codes, ref)
            self._inside[ref] = frozenset(filter(self.is_party, held or ()))
        return self._inside[ref]

    def _reach(self, ref: str) -> frozenset[str] | None:
        """`None` where `ref` may include others. A party reaches its parts and what it is part of."""
        if ref not in self._reached:
            self._reached[ref] = self._parties_reached(ref)
        return self._reached[ref]

    def _parties_reached(self, ref: str) -> frozenset[str] | None:
        from dfo_data_tools.indexes.entity_resolution.pack.place_members import (
            past_countries,
            place_members,
        )
        from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

        if self.is_party(ref):
            return frozenset({*self.codes.party_ancestors(ref), *self.codes.party_descendants(ref)})
        row, members = self.codes.parties.get(ref), total_members(self.codes, ref)
        if row is None or row.totals is None or members is None:
            return None
        if row.totals in place_members().may_lack:
            return None
        return members | past_countries(shared_membership_policy(), row.totals) | {ref}

    def is_party(self, ref: str) -> bool:
        row = self.codes.parties.get(ref)
        return row is not None and {row.kind, *(kind for _, kind in row.dataset_kinds)} == {"party"}


def _inside(codes: CodeIndex, role: str, ref: str, total: str) -> bool:
    axis = role_key_axis(role)
    return axis is not None and party_inside(ref, total, axis=axis, index=codes)


def _party(
    codes: CodeIndex, role: str, ref: str, period: str, provenance: str | None
) -> PartyCells:
    cell = functools.partial(
        row_party_cell,
        ref=ref,
        role=role,
        parties=codes.parties,
        period=period,
        provenance=provenance,
    )
    return PartyCells(
        kind=cell(PARTY_KIND_FIELD),
        party_class=cell(PARTY_CLASS_FIELD) or _class_of_members(codes).get(ref),
    )


@per_index
def _class_of_members(codes: CodeIndex) -> Mapping[str, str]:
    found: dict[str, str] = {}
    for total in codes.parties:
        members = (codes.parties.get(ref) for ref in total_members(codes, total) or ())
        classes = {row.party_class for row in members if row is not None and row.kind == "party"}
        if len(classes) == 1 and (of_class := classes.pop()) is not None:
            found[total] = of_class
    return found
