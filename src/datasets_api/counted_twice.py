"""What a run tells the engine of the places and parties it adds up.

`run_memberships` gives `dfo_analysis_engine.evaluate.Policy.memberships`, by which each step
that sums or averages states two places or parties it adds although both include the same amounts,
such as Kenya and the World (`EvaluatedStep.counted_twice`). `analysis.analysis_warnings` turns the
steps' findings into one `places_or_donors_overlap` warning.

Most runs read no graph for this, since the declared lists tell countries apart. One that does
spends `GRAPH_BUDGET_S` on it at most, in all its steps together, and checks no more after a read
fails. The overlap is then unknown, the warning says so, and `OverlapReads.failed` marks the stored
answer, which a request 15 minutes later computes and checks again (`analysis.UNCHECKED_FOR`). The
names of what is found are read last, in the time left (`named_overlaps`).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Literal

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN

from code_index.query import CodeIndex
from datasets_api.place_overlaps import PlaceOverlaps
from dc_graph.errors import GraphReadError
from dfo_analysis_engine.engine.columnar import distinct
from dfo_analysis_engine.engine.memberships import Memberships, PlaceOverlap, PlacesNotTold
from dfo_analysis_engine.engine.party_overlaps import PartyCells
from dfo_analysis_engine.evaluate import Evaluation, RootFrame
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
    return Memberships(
        parties=functools.partial(total_members, codes),
        places=functools.partial(_places_overlapping, reads, overlaps),
        includes=overlaps.includes,
        party=functools.partial(_party, codes),
        variables=lambda stat_var: summed.get(stat_var) or frozenset({stat_var}),
        failed=reads.fail,
    )


def named_overlaps(evaluation: Evaluation, *, codes: CodeIndex, reads: OverlapReads) -> Evaluation:
    """`evaluation` with the names of the places and parties its steps count twice, from `codes`
    and then the graph. One whose name is not known or cannot be read is given as its ref."""
    found = [step.counted_twice for step in evaluation.steps if step.counted_twice is not None]
    refs = sorted({ref for one in found for ref in (*one.refs, one.member) if ref})
    names = {
        ref: party.label
        for ref in refs
        if (party := codes.parties.get(ref)) is not None and party.label
    }
    names |= reads.names([ref for ref in refs if ref not in names])
    if not names:
        return evaluation
    steps = tuple(
        step
        if step.counted_twice is None
        else replace(step, counted_twice=replace(step.counted_twice, names=names))
        for step in evaluation.steps
    )
    return replace(evaluation, steps=steps)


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
    """The overlaps of `places`, and, where they cannot be read, all of them once as not told
    apart, with no two named."""
    try:
        yield from overlaps(places)
    except Exception:
        logger.warning("Which places overlap could not be read", exc_info=True)
        reads.fail()
        every = frozenset(places)
        yield PlacesNotTold(every, every, named=False)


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
