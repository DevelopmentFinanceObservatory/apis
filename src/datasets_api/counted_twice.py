"""What a run tells the engine of the places and parties it adds up.

`run_memberships` gives `dfo_analysis_engine.evaluate.Policy.memberships`, by which an evaluation
states two places or parties that a value of its result adds up although both include the same
amounts, such as Kenya and the World (`Evaluation.counted_twice`). `analysis.analysis_warnings`
turns the finding into one `places_or_donors_overlap` warning.

Most runs read no graph for this, since the declared lists tell countries apart. The whole check,
its graph reads and every comparison, has `CHECK_BUDGET_S`, and asks the graph no more after a read
fails. What a failed read or the end of the time leaves unknown the warning says, and
`OverlapReads.failed` marks the stored answer, which a request 15 minutes later computes and checks
again (`analysis.UNCHECKED_FOR`). The names of what is found are read last, in the time left
(`named_overlaps`).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import TYPE_CHECKING, Literal

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN

from code_index.query import CodeIndex
from datasets_api.place_overlaps import (
    JoinDays,
    PlaceOverlaps,
    first_day,
    in_all_from,
    overlap_from,
)
from dc_graph.errors import GraphReadError
from dfo_analysis_engine.engine.columnar import distinct
from dfo_analysis_engine.engine.memberships import Memberships, PlaceOverlap, PlacesNotTold
from dfo_analysis_engine.engine.party_overlaps import PartyCells
from dfo_analysis_engine.evaluate import Evaluation, RootFrame
from dfo_analysis_engine.place_type import PLACE_ROLE
from materialise.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_KIND_FIELD,
    EnrichmentLookup,
    row_party_cell,
)

if TYPE_CHECKING:
    from datasets_api.analysis import ResolvedRoot

logger = logging.getLogger(__name__)

CHECK_BUDGET_S = 5.0
"""The most seconds one run spends on what its sums count twice: the graph reads, every comparison,
and the names of what is found. Past them an overlap is not known."""

_COMPARING_S = 1.5
"""The seconds of `CHECK_BUDGET_S` no graph read of the check takes, so that a slow graph leaves time
to find what the declared lists alone tell."""

_REF_PREFIX = "dcid:"

PARTIES_COUNTED_IN_TOTALS: Mapping[str, tuple[str, ...]] = {
    "DACAfrica": ("EastAfricanCommunity",),
    "DACAsia": ("IndusBasinDevelopmentFund",),
    "DACCountriesTotal": ("country/ROU",),
    "DACEasternAfrica": ("EastAfricanCommunity",),
    "DACSouthAndCentralAsia": ("IndusBasinDevelopmentFund",),
    "DACSouthOfSahara": ("EastAfricanCommunity",),
}
"""The parties a total counts that neither its group nor its residuals list, by total. The OECD
codelist of providers types Romania as a DAC member, and DAC countries, total exceeds the sum of
the group's members by Romania's figure in every year Romania reports: DAC1 net ODA, 2008 to 2024.
In DAC2A net ODA from DAC countries the East African Community (1966 to 1988) and the Indus Basin
Development Fund (1966 to 1993) are the whole of what the totals above exceed their members by."""


_DAY_NOT_KNOWN = "9999-12-31"
"""The day of joining of a member that no source dates, which is after every period."""

type OverlapCheck = Literal["made", "failed"]
"""Whether a run checked what its sums count twice, or could not for a cause another run may not
meet. An answer whose check failed stands for a short time only
(`datasets_api.analysis.UNCHECKED_FOR`)."""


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

    def _read[T](self, read: Callable[[float], T]) -> T:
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


def run_memberships(
    *,
    codes: CodeIndex,
    reads: OverlapReads,
    roots: Sequence[ResolvedRoot],
    frames: Mapping[int, RootFrame],
) -> Memberships:
    """The members of each party total `codes` declares, the places that overlap by the declared
    lists and the graph `reads`, the kind and class of each party, and the variables each
    of `roots`, by its index in `frames`, summed when it was read."""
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
        may_meet=lambda _role, one, other: parties.may_meet(one, other),
        party=functools.partial(_party, codes),
        variables=lambda stat_var: summed.get(stat_var) or frozenset({stat_var}),
        failed=reads.fail,
        spent=reads.spent,
    )


def named_overlaps(evaluation: Evaluation, *, codes: CodeIndex, reads: OverlapReads) -> Evaluation:
    """`evaluation` with the names of the places and parties its values count twice, from `codes`
    and then the graph. One whose name is not known or cannot be read is given as its ref."""
    found = evaluation.counted_twice
    if found is None:
        return evaluation
    refs = sorted({ref for ref in (*found.refs, found.member) if ref})
    names = {
        ref: party.label
        for ref in refs
        if (party := codes.parties.get(ref)) is not None and party.label
    }
    names |= reads.names([ref for ref in refs if ref not in names])
    return replace(evaluation, counted_twice=replace(found, names=names)) if names else evaluation


def total_members(codes: CodeIndex, total: str) -> frozenset[str] | None:
    """The parties and unallocated residuals the code index and the membership policy declare
    inside the party total `total`, with those `PARTIES_COUNTED_IN_TOTALS` adds, `None` where they
    declare none. A regional total includes aid to states outside the United Nations, to
    territories and to former states, so the members come from every country projection
    (`countries_of`). The policy is imported here, as `analysis._policy_members` imports it, since
    building it loads resolvekit."""
    from entity_resolution.place_members import countries_of
    from entity_resolution.shared import shared_membership_policy

    row = codes.parties.get(total)
    if row is None or row.totals is None:
        return None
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
    _inside: dict[str, frozenset[str]] = field(default_factory=dict, init=False)
    _reached: dict[str, frozenset[str] | None] = field(default_factory=dict, init=False)
    _left: dict[tuple[str, str, frozenset[str]], frozenset[str]] = field(
        default_factory=dict, init=False
    )

    def shared_in(self, one: str, other: str, shared: str, period: str) -> PlaceOverlap | None:
        """`dfo_analysis_engine.engine.memberships.SharedIn` for two parties."""
        days = self._join_days(one), self._join_days(other)
        if days == (None, None):
            return PlaceOverlap(places=(one, other), shared=shared)
        inside, beside = (total_members(self.codes, ref) or frozenset() for ref in (one, other))
        return overlap_from(
            (one, days[0]),
            (other, days[1]),
            {*inside, one} & {*beside, other},
            start=first_day(period),
            shared=shared,
        )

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
        is in it in every year. A member of a donor total whose day no source gives has
        `_DAY_NOT_KNOWN`, since a total such as non-DAC countries may lack it in any year."""
        from entity_resolution.place_members import countries_of, join_days
        from entity_resolution.shared import shared_membership_policy

        if ref not in self._days:
            row, policy = self.codes.parties.get(ref), shared_membership_policy()
            group = None if row is None else row.totals
            of_donors = row is not None and any(axis == "origin" for _, axis in row.published)
            days = None if group is None else join_days(policy, group)
            if group is not None and (of_donors or days is not None):
                of_group = countries_of(policy, group) or frozenset()
                more = {*(total_members(self.codes, ref) or ()), ref} - of_group
                unknown = dict.fromkeys(of_group if of_donors else (), _DAY_NOT_KNOWN)
                days = {**unknown, **(days or {}), **dict.fromkeys(more, "")}
            self._days[ref] = days
        return self._days[ref]

    def may_meet(self, one: str, other: str) -> bool:
        """Whether two parties may include the same amounts in any year."""
        held, beside = self._reach(one), self._reach(other)
        return one == other or held is None or beside is None or not held.isdisjoint(beside)

    def _members(self, ref: str) -> frozenset[str]:
        """The parties in `ref` today, none of them a total."""
        if ref not in self._inside:
            held = {ref} if self._is_party(ref) else total_members(self.codes, ref)
            self._inside[ref] = frozenset(filter(self._is_party, held or ()))
        return self._inside[ref]

    def _reach(self, ref: str) -> frozenset[str] | None:
        """The parties `ref` includes any amount of in any year, `None` where it may include others.
        A party reaches its own parts, such as an agency of a country, and what it is a part of."""
        if ref not in self._reached:
            self._reached[ref] = self._parties_reached(ref)
        return self._reached[ref]

    def _parties_reached(self, ref: str) -> frozenset[str] | None:
        from entity_resolution.place_members import past_countries, place_members
        from entity_resolution.shared import shared_membership_policy

        if self._is_party(ref):
            return frozenset({*self.codes.party_ancestors(ref), *self.codes.party_descendants(ref)})
        row, members = self.codes.parties.get(ref), total_members(self.codes, ref)
        if row is None or row.totals is None or members is None:
            return None
        if row.totals in place_members().may_lack:
            return None
        return members | past_countries(shared_membership_policy(), row.totals) | {ref}

    def _is_party(self, ref: str) -> bool:
        """Whether `ref` is one party in every dataset."""
        row = self.codes.parties.get(ref)
        return row is not None and {row.kind, *(kind for _, kind in row.dataset_kinds)} == {"party"}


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
    return PartyCells(kind=cell(PARTY_KIND_FIELD), party_class=cell(PARTY_CLASS_FIELD))


def _summed_variables(
    roots: Sequence[ResolvedRoot], frames: Mapping[int, RootFrame]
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
