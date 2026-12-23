"""What a run tells the engine of the places and parties it adds up.

`run_memberships` gives `dfo_analysis_engine.evaluate.Policy.memberships`, by which an evaluation
states two places or parties that a value of its result adds up although both include the same
amounts, such as Kenya and the World (`Evaluation.counted_twice`). `analysis.analysis_warnings`
turns the finding into one `places_or_donors_overlap` warning.

Most runs read no graph for this, since the declared lists tell countries apart. One that does
spends `GRAPH_BUDGET_S` on it at most, and checks no more after a read
fails. The overlap is then unknown, the warning says so, and `OverlapReads.failed` marks the stored
answer, which a request 15 minutes later computes and checks again (`analysis.UNCHECKED_FOR`). The
names of what is found are read last, in the time left (`named_overlaps`).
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
from datasets_api.place_overlaps import PlaceOverlaps, first_day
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

GRAPH_BUDGET_S = 5.0
"""The most seconds one run spends reading the graph for its places and their names. Past them an
overlap is not known."""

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


type OverlapCheck = Literal["made", "failed"]
"""Whether a run checked what its sums count twice, or could not for a cause another run may not
meet. An answer whose check failed stands for a short time only
(`datasets_api.analysis.UNCHECKED_FOR`)."""


@dataclass(kw_only=True)
class OverlapReads:
    """The graph reads of one run's check, `place_overlaps.PlaceReads` over `enrichment` within
    `GRAPH_BUDGET_S`, none after one that fails, and then `names` in the time left. `failed` says that the check could not be made for
    a cause another run may not meet. A name that could not be read is no such cause."""

    enrichment: EnrichmentLookup
    failed: bool = False
    _stopped: bool = False
    _spent_s: float = 0.0

    @property
    def outcome(self) -> OverlapCheck:
        return "failed" if self.failed else "made"

    def fail(self) -> None:
        self.failed = True

    def lookup(self, refs: Iterable[str]) -> Mapping[str, Mapping[str, str]]:
        return self._read(lambda deadline: self.enrichment.lookup(refs, deadline=deadline))

    def containers(self, refs: Iterable[str]) -> Mapping[str, tuple[str, ...]]:
        return self._read(lambda deadline: self.enrichment.containers(refs, deadline=deadline))

    def names(self, refs: Collection[str]) -> dict[str, str]:
        """The name of each of `refs` that has one, none where they cannot be read. Reads though an
        earlier read failed, once, in the time the run has left."""
        left = GRAPH_BUDGET_S - self._spent_s
        if not refs or left <= 0:
            return {}
        started = monotonic()
        try:
            read = self.enrichment.lookup(refs, deadline=started + left)
            return {ref: name for ref in refs if (name := read[ref].get("label"))}
        except Exception:
            logger.warning("The names of some places could not be read", exc_info=True)
            return {}
        finally:
            self._spent_s += monotonic() - started

    def _read[T](self, read: Callable[[float], T]) -> T:
        """What `read` gives by the deadline it is passed.

        Raises:
            GraphReadError: An earlier read of the run failed, or its time is spent.
        """
        left = GRAPH_BUDGET_S - self._spent_s
        if self._stopped or left <= 0:
            raise GraphReadError("the run reads the graph no more for what its sums count twice")
        started = monotonic()
        try:
            return read(started + left)
        except Exception:
            self._stopped = True
            raise
        finally:
            self._spent_s += monotonic() - started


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

    def left_over(
        role: str, one: str, other: str, taken: Collection[str], period: str
    ) -> str | None:
        known = overlaps if role == PLACE_ROLE else parties
        return known.left_over(one, other, taken, period)

    return Memberships(
        parties=functools.partial(total_members, codes),
        places=functools.partial(_places_overlapping, reads, overlaps),
        left_over=left_over,
        may_meet=lambda _role, one, other: parties.may_meet(one, other),
        party=functools.partial(_party, codes),
        variables=lambda stat_var: summed.get(stat_var) or frozenset({stat_var}),
        failed=reads.fail,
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
    """What the parties of `codes` include, for telling whether two still share one beside others
    that are taken away."""

    codes: CodeIndex
    _inside: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict, init=False)
    _reached: dict[str, frozenset[str] | None] = field(default_factory=dict, init=False)

    def left_over(self, one: str, other: str, taken: Collection[str], period: str) -> str | None:
        """A party in both of two from before `period` on, or that is one of them, and that none of
        `taken` includes, in any year, or may include: one of the two before another, and `None`
        where none is known."""
        start = first_day(period)
        inside = self._members(one, start) & self._members(other, start)
        for ref in sorted(taken):
            if not inside or (held := self._reach(ref)) is None:
                return None
            inside -= held
        return min(inside, key=lambda ref: (ref not in (one, other), ref), default=None)

    def may_meet(self, one: str, other: str) -> bool:
        """Whether two parties may include the same amounts in any year."""
        held, beside = self._reach(one), self._reach(other)
        return one == other or held is None or beside is None or not held.isdisjoint(beside)

    def _members(self, ref: str, start: str) -> frozenset[str]:
        """The parties surely in `ref` from the day `start` on, none of them a total."""
        if (ref, start) not in self._inside:
            self._inside[ref, start] = self._parties_in(ref, start)
        return self._inside[ref, start]

    def _parties_in(self, ref: str, start: str) -> frozenset[str]:
        from entity_resolution.place_members import joined_later
        from entity_resolution.shared import shared_membership_policy

        if self._is_party(ref):
            return frozenset({ref})
        row, members = self.codes.parties.get(ref), total_members(self.codes, ref)
        if row is None or row.totals is None or members is None:
            return frozenset()
        later = joined_later(shared_membership_policy(), row.totals, start)
        return frozenset(filter(self._is_party, members - later))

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
