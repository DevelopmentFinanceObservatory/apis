"""What a run tells the engine of the places and parties it adds up.

`run_memberships` gives `dfo_analysis_engine.run.evaluate.Policy.memberships`, by which an evaluation
states two places or parties that a value of its result adds up although both include the same
amounts, such as Kenya and the World (`Evaluation.counted_twice`). `runner.requests.analysis_warnings`
turns the finding into one `places_or_donors_overlap` warning.

Most runs read no graph for this, since the declared lists tell countries apart. The whole check,
its graph reads and every comparison, has `CHECK_BUDGET_S`, and asks the graph no more after a read
fails. What a failed read or the end of the time leaves unknown the warning says, and
`OverlapReads.failed` marks the stored answer, which a request 15 minutes later computes and checks
again (`runner.answers.UNCHECKED_FOR`). The names of what is found are read last, in the time left
(`named_overlaps`).

A derived build of `/v2` stores what it finds with the version, for as long as the version lasts, so
its reads are `BuildReads`: one that fails ends the build for a retry, unless the finding is certain
without it (`builds.build.build_derived`).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from time import monotonic
from typing import Literal, Protocol

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, parse_time_period

from dfo_analysis_engine.kernel.columnar import distinct
from dfo_analysis_engine.kernel.memberships import (
    Checked,
    CountedTwice,
    Memberships,
    Pays,
    PlaceOverlap,
    PlacesNotTold,
    SeriesFacts,
)
from dfo_analysis_engine.kernel.party_totals import PartyCells
from dfo_analysis_engine.run.evaluate import Evaluation, RootFrame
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
from dfo_apis.datasets.wire.warnings import places_or_donors_overlap_message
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
"""The most seconds one run spends on what its sums count twice: the graph reads, every comparison,
and the names of what is found. Past them an overlap is not known."""

_COMPARING_S = 1.5
"""The seconds of `CHECK_BUDGET_S` no graph read of the check takes, so that a slow graph leaves time
to find what the declared lists alone tell."""

_REF_PREFIX = "dcid:"

_DAY_NOT_KNOWN = "9999-12-31"
"""The day of joining of a member that no source dates, which is after every period."""

type OverlapCheck = Literal["made", "failed"]
"""Whether a run checked what its sums count twice, or could not for a cause another run may not
meet. An answer whose check failed stands for a short time only
(`dfo_apis.datasets.analysis.runner.answers.UNCHECKED_FOR`)."""


@dataclass(kw_only=True)
class OverlapReads:
    """The time of one run's check, `CHECK_BUDGET_S` from the first read or the first question
    whether it is `spent`, and the check's graph reads, `place_overlaps.PlaceReads` over
    `enrichment`: none after one that fails, and then `names` in the time left. `failed` says that
    the check could not be made for a cause another run may not meet. A name that could not be read
    is no such cause."""

    enrichment: EnrichmentLookup
    failed: bool = False
    _stopped: bool = False
    _ends_at: float | None = None

    @property
    def outcome(self) -> OverlapCheck:
        return "failed" if self.failed else "made"

    def fail(self) -> None:
        self.failed = True

    def spent(self) -> bool:
        """Whether the time of the check is over, which fails it: a run on a less busy machine may
        end in time."""
        if monotonic() < self._end():
            return False
        self.failed = True
        return True

    def _end(self) -> float:
        if self._ends_at is None:
            self._ends_at = monotonic() + CHECK_BUDGET_S
        return self._ends_at

    def lookup(self, refs: Iterable[str]) -> Mapping[str, Mapping[str, str]]:
        return self._read(lambda deadline: self.enrichment.lookup(refs, deadline=deadline))

    def containers(self, refs: Iterable[str]) -> Mapping[str, tuple[str, ...]]:
        return self._read(lambda deadline: self.enrichment.containers(refs, deadline=deadline))

    def names(self, refs: Collection[str]) -> dict[str, str]:
        """The name of each of `refs` that has one, none where they cannot be read. Reads though an
        earlier read failed, once, in the time the run has left."""
        if not refs or monotonic() >= self._end():
            return {}
        try:
            read = self.enrichment.lookup(refs, deadline=self._end())
            return {ref: name for ref in refs if (name := read[ref].get("label"))}
        except Exception:
            logger.warning("The names of some places could not be read", exc_info=True)
            return {}

    def _read[T](self, read: Callable[[float | None], T]) -> T:
        """What `read` gives by the deadline it is passed.

        Raises:
            GraphReadError: An earlier read of the run failed, or its time is spent.
        """
        deadline = self._end() - _COMPARING_S
        if self._stopped or monotonic() >= deadline:
            raise GraphReadError("the run reads the graph no more for what its sums count twice")
        try:
            return read(deadline)
        except Exception:
            self._stopped = True
            raise


@dataclass(kw_only=True)
class BuildReads(OverlapReads):
    """The check of a run that starts again where the graph fails. Each read has until `deadline`,
    the run's own, and takes none of `CHECK_BUDGET_S`, so that a slow graph is no reason to leave an
    overlap unknown. `unread` is the first error of a read, one past its byte cap included, after
    which the run reads no more. Whether another run may settle a check is for each of them to say
    (`dfo_analysis_engine.kernel.memberships.Checked.cut`), and `failed` is not read for it."""

    deadline: float | None = None
    unread: GraphReadError | None = None

    def _read[T](self, read: Callable[[float | None], T]) -> T:
        """What `read` gives by the run's deadline.

        Raises:
            GraphReadError: This read or an earlier one of the run failed.
        """
        if self.unread is not None:
            raise self.unread
        ends_at, started = self._end(), monotonic()
        try:
            return read(self.deadline)
        except (GraphReadError, GraphCapExceededError) as exc:
            self.unread = GraphReadError(f"what the sums count twice: {exc}")
            raise self.unread from exc
        finally:
            self._ends_at = ends_at + monotonic() - started


class ReadRoot(Protocol):
    """A root of a run, with the variables summed into it when it was read, as bare dcids."""

    @property
    def stat_vars_summed(self) -> Sequence[str]: ...


def run_memberships(
    *,
    codes: CodeIndex,
    reads: OverlapReads,
    roots: Sequence[ReadRoot],
    frames: Mapping[int, RootFrame],
) -> Memberships:
    """The members of each party total `codes` declares, the places that overlap by the declared
    lists and the graph `reads`, the kind and class of each party, and the variables each
    of `roots`, by its index in `frames`, summed when it was read.

    `Memberships.series` is `None`, so that no two series are compared, no years and no shares. A
    caller that has words for each fault puts `series_facts` there."""
    summed = _summed_variables(roots, frames)
    overlaps = PlaceOverlaps(reads=reads)
    parties = _Parties(codes=codes)

    def known(role: str) -> PlaceOverlaps | _Parties:
        return overlaps if role == PLACE_ROLE else parties

    return Memberships(
        parties=functools.partial(total_members, codes),
        places=functools.partial(_places_overlapping, reads, overlaps),
        shared_in=lambda role, *pair: known(role).shared_in(*pair),
        left_over=lambda role, *pair: known(role).left_over(*pair),
        ahead=lambda role, *pair: overlaps.read_ahead(*pair) if role == PLACE_ROLE else None,
        may_meet=lambda _role, one, other: parties.may_meet(one, other),
        party=functools.partial(_party, codes),
        variables=lambda stat_var: summed.get(stat_var) or frozenset({stat_var}),
        single=lambda role, ref: is_country(ref) if role == PLACE_ROLE else parties.is_party(ref),
        inside=functools.partial(_inside, codes),
        series=None,
        failed=reads.fail,
        spent=reads.spent,
    )


def series_facts(codes: CodeIndex, *, unlisted: Mapping[str, SeriesDefinition]) -> SeriesFacts:
    """What `codes` and the declared definitions tell of the series of a run, with those of the
    variables it does not list, by the bare dcid of each, from the graph. One in neither is not
    known to be a flow, a stock or a part of any other."""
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
    """The countries that pay for what `provider` gives in any part of `period`: the members of the
    group that funds it (`REDISTRIBUTED_PROVIDERS`) and the `OUTSIDE_FUNDERS`. `None` where no group
    is declared for it, or no period named."""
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


def named_overlaps(evaluation: Evaluation, *, codes: CodeIndex, reads: OverlapReads) -> Evaluation:
    """`evaluation` with the names of the places and parties its values count twice, from `codes`
    and then the graph. One whose name is not known or cannot be read is given as its ref."""
    checked = evaluation.counted_twice
    if (found := checked.found) is None:
        return evaluation
    refs = sorted({ref for ref in (*found.refs, found.member) if ref})
    names = {
        ref: party.label
        for ref in refs
        if (party := codes.parties.get(ref)) is not None and party.label
    }
    names |= reads.names([ref for ref in refs if ref not in names])
    if not names:
        return evaluation
    return replace(evaluation, counted_twice=Checked(replace(found, names=names), checked.cut))


def counted_twice_message(found: CountedTwice | None) -> str:
    """The words of the `places_or_donors_overlap` warning of `/api` for `found`, or for a check that
    could not be made where it is `None`, each place or donor by its name with its ref, and by its
    ref alone where `found` has no name for it. `/v2` has words of its own
    (`shared_amounts.places_overlap_message`)."""

    if found is None:
        return places_or_donors_overlap_message([], shared=None, in_some_years=None, period="")

    def shown(ref: str) -> str:
        name = found.names.get(ref, ref)
        return f"{name} ({ref})" if name != ref else name

    return places_or_donors_overlap_message(
        [shown(ref) for ref in found.refs],
        shared=None if found.member is None else shown(found.member),
        in_some_years=None if found.in_some_years is None else shown(found.in_some_years),
        period=found.period,
        taken_away=found.taken_away,
    )


def total_members(codes: CodeIndex, total: str) -> frozenset[str] | None:
    """The parties and unallocated residuals the code index and the membership policy declare
    inside the party total `total`, with those `PARTIES_COUNTED_IN_TOTALS` adds, or the donors
    of its class (`donors_in`), `None` where they declare none. A regional total includes aid to states outside the United Nations, to
    territories and to former states, so the members come from every country projection
    (`countries_of`). The policy is imported here, as `requests.policy_members` imports it, since
    building it loads resolvekit."""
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
    reads: OverlapReads, overlaps: PlaceOverlaps, places: Collection[str]
) -> Iterator[PlaceOverlap | PlacesNotTold]:
    """The overlaps of `places`, those the lists give and leave open where the graph cannot be
    read."""
    try:
        yield from overlaps(places)
    except Exception:
        logger.warning("Which places overlap could not be read", exc_info=True)
        reads.fail()


@dataclass(kw_only=True)
class _Parties:
    """What the parties of `codes` include, for telling whether two share one in a period, and still
    do beside others that are taken away."""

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
        """`dfo_analysis_engine.kernel.memberships.SharedIn` for two parties. A total whose every
        member is in the other is what the two share (`with_the_inner`), and else a country before
        an unallocated amount."""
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
        """What is known of the members of `ref`, none for a party that is no total."""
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
        """A party in both of two from before `period` on, or in both today with no period named, or
        that is one of them, and that none of `taken` includes, in any year, or may include: one of
        the two before another, and `None` where none is known."""
        key = one, other, frozenset(taken)
        if key not in self._left:
            self._left[key] = self._outside(*key)
        left: Collection[str] = self._left[key]
        if left and period is not None:
            days = self._join_days(one), self._join_days(other)
            # Of a party and a total that may lack it, `shared_in` says that they may overlap.
            unsure = {
                ref
                for ref in (one, other)
                if any(held is not None and held.get(ref) == _DAY_NOT_KNOWN for held in days)
            }
            left = in_all_from(first_day(period), left, *days) | (unsure & {*left})
        return min(left, key=lambda ref: (ref not in (one, other), ref), default=None)

    def _outside(self, one: str, other: str, taken: frozenset[str]) -> frozenset[str]:
        """The parties in both of two today that no year of `taken` reaches."""
        reached = set[str]()
        for ref in taken:
            if (held := self._reach(ref)) is None:
                return frozenset()
            reached |= held
        return (self._members(one) & self._members(other)) - reached

    def _join_days(self, ref: str) -> JoinDays:
        """The day each member of `ref` joined it. What a total counts beside its group's members
        is in it in every year, and so are those that began the group, since a total with a figure
        from before that has them or nobody. A member of a donor total whose day no source gives has
        `_DAY_NOT_KNOWN`, since a total such as non-DAC countries may lack it in any year."""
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
        """Whether two parties may include the same amounts in any year."""
        held, beside = self._reach(one), self._reach(other)
        return one == other or held is None or beside is None or not held.isdisjoint(beside)

    def funds(self, donor: str, provider: str, period: str) -> Pays:
        """`dfo_analysis_engine.kernel.memberships.Funds` by the declared funders of a provider
        (`funders_in`). A total pays where a funder is in it from before `period` on. Of an agency,
        and of a total with no such member, it is not known."""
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
        """The parties in `ref` today, none of them a total."""
        if ref not in self._inside:
            held = {ref} if self.is_party(ref) else total_members(self.codes, ref)
            self._inside[ref] = frozenset(filter(self.is_party, held or ()))
        return self._inside[ref]

    def _reach(self, ref: str) -> frozenset[str] | None:
        """The parties `ref` includes any amount of in any year, `None` where it may include others.
        A party reaches its own parts, such as an agency of a country, and what it is a part of."""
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
        """Whether `ref` is one party in every dataset."""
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
    """The class of each party total whose declared members are all of one, unallocated amounts
    apart."""
    found: dict[str, str] = {}
    for total in codes.parties:
        members = (codes.parties.get(ref) for ref in total_members(codes, total) or ())
        classes = {row.party_class for row in members if row is not None and row.kind == "party"}
        if len(classes) == 1 and (of_class := classes.pop()) is not None:
            found[total] = of_class
    return found


def _summed_variables(
    roots: Sequence[ReadRoot], frames: Mapping[int, RootFrame]
) -> dict[str, frozenset[str]]:
    """The variables each `stat_var` cell of a root read summed adds up, by the cell. A sum of
    several variables is written under its dataset's own ref, so two datasets of one measure, such
    as aid from Germany and aid from all DAC countries, name it differently."""
    held: dict[str, frozenset[str]] = {}
    for index, root in enumerate(roots):
        summed = frozenset(
            f"{_REF_PREFIX}{ref.removeprefix(_REF_PREFIX)}" for ref in root.stat_vars_summed
        )
        if not summed or index not in frames:
            continue
        for stat_var in distinct(frames[index].frame.table, STAT_VAR_COLUMN):
            if stat_var not in summed:
                held[stat_var] = held.get(stat_var, frozenset()) | summed
    return held
