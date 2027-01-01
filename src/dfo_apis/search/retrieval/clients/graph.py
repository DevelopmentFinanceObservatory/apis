"""Search graph contracts, value types and request-scoped facet controls.

Failures raise `GraphInfraError`, deadline reads may raise `TimeoutError`, and byte caps raise
`GraphCapExceededError`. `node_label` and `node_arcs` return None only for a confirmed absent or
empty node.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

import pydantic

from dfo_apis.search.families.series.code_reads import carried_values, reads_code
from dfo_apis.search.scope.axes.basis import CONVENTION_DATASETS, names_a_basis, sibling_measures
from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.graph.wire.records import ArcTarget
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import BasisMeasure
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index, per_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow, StatVarRow
from dfo_data_tools.indexes.code_index.views.members import is_opt_in
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.statvar_members.types import FiveTuple

if TYPE_CHECKING:
    from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import UnAvailabilityClient
    from dfo_data_tools.platform.generation.stamp import GenerationStamp

# Lets coverage probes and later observation reads share a cache key within one request. ContextVar
# isolates concurrent requests.
force_full_facets_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "search_force_full_facets", default=False
)


@contextlib.contextmanager
def force_full_facets(enabled: bool):
    """Upgrade every facet call in this context to `needs_dates`. `False` lets a nested probe opt
    out.
    """
    token = force_full_facets_var.set(enabled)
    try:
        yield
    finally:
        force_full_facets_var.reset(token)


@pydantic.dataclasses.dataclass
class DetectedSV:
    """One `/v2/resolve` candidate, kept whether weak or not a `StatVar`."""

    dcid: str
    score: float
    type_of: str | None  # candidate.typeOf, used to decide Topic expansion.
    sentence: str | None  # candidate.metadata.sentence, included for diagnostics and labels.
    # A rival row the resolve did not return.
    rival: bool = False
    # A rival row added for a query phrase no recalled family of its five-tuple reads.
    closure: bool = False
    # The recalled families (`family_ref`) whose convention basis this rival row's family differs
    # from. Its shape joins the house policies' pool only beside one of them.
    basis_of: frozenset[str] = frozenset()


class UnRefused(Enum):
    """The type of `UN_REFUSED`."""

    refused = "refused"


UN_REFUSED: Final = UnRefused.refused
"""The UN resolve failed and will fail each time the text is asked."""

type UnResolve = tuple[DetectedSV, ...] | UnRefused | None
"""Candidates, `UN_REFUSED`, or None for a failure that may answer when asked again."""


@dataclass(frozen=True, slots=True)
class DetectLegs:
    """The two resolves behind one recall. `un` is empty when the UN origin is off."""

    ours: tuple[DetectedSV, ...]
    un: UnResolve


@dataclass(frozen=True, slots=True)
class Detection:
    """Recall's candidates per resolve, admitted, in descending score and capped at
    `SEARCH_DETECT_K`, ours with rival rows past the cap.

    `un` may still be running when the detection returns. Only a part whose DFO pass returns
    `no_data` or a doubted pick waits for it, up to `SEARCH_UN_FIRST_PASS_WAIT_S`.
    """

    candidates: tuple[DetectedSV, ...]
    un: Future[UnResolve]
    # Our hits inside the cut, superseded ones included, and the rival rows past it. None reads as
    # `candidates`.
    hits: tuple[DetectedSV, ...] | None = None


def stand_in(dcid: str, *, catalogue: Catalogue) -> str | None:
    """The dcid an admitted or superseded variable stands as in Search, None for a superseded one
    with no successor.
    """
    if catalogue.is_superseded(dcid):
        return catalogue.successor(dcid)
    return dcid


def standing_dcid(dcid: str, *, catalogue: Catalogue) -> str | None:
    """Also None for a variable `catalogue` neither admits nor supersedes."""
    if catalogue.is_superseded(dcid) or catalogue.admit_candidate(dcid) is not None:
        return stand_in(dcid, catalogue=catalogue)
    return None


def cut_hits(
    pool: Iterable[DetectedSV], *, catalogue: Catalogue, detect_k: int
) -> tuple[DetectedSV, ...]:
    """`pool`'s hits that `catalogue` admits or supersedes, by descending score, cut at `detect_k`.

    A rejected hit leaves its slot to the next one, while a superseded hit keeps its slot.
    """
    kept = [
        c
        for c in pool
        if catalogue.is_superseded(c.dcid) or catalogue.admit_candidate(c.dcid) is not None
    ]
    kept.sort(key=lambda c: c.score, reverse=True)
    return tuple(kept[:detect_k])


@per_index
def _rows_broadest_first(
    index: CodeIndex,
) -> dict[tuple[FiveTuple, frozenset[str]], tuple[StatVarRow, ...]]:
    return {
        (family.five_tuple, family.properties): tuple(
            sorted(family.rows, key=lambda row: len(row.constraint_properties))
        )
        for families in index.families_by_five_tuple.values()
        for family in families
    }


@per_index
def _measure_values(index: CodeIndex) -> dict[tuple[FiveTuple, frozenset[str]], dict[str, str]]:
    """Each family's measure values. An axis its rows state differently, or some leave unstated, is
    left out.
    """
    axes = [axis.axis for axis in get_measure_index().axes if axis.kind == "constraint"]
    values: dict[tuple[FiveTuple, frozenset[str]], dict[str, str]] = {}
    for families in index.families_by_five_tuple.values():
        for family in families:
            first, *rest = family.rows
            values[family.five_tuple, family.properties] = {
                axis: value
                for axis in axes
                if (value := first.constraint_properties.get(axis)) is not None
                and all(row.constraint_properties.get(axis) == value for row in rest)
            }
    return values


def family_measure_values(family: IndexFamily, *, index: CodeIndex) -> Mapping[str, str]:
    return _measure_values(index)[family.five_tuple, family.properties]


def opt_in_family(family: IndexFamily, *, index: CodeIndex) -> bool:
    return bool(family.datasets) and all(is_opt_in(index, d) for d in family.datasets)


def default_families_of(family: IndexFamily, *, index: CodeIndex) -> tuple[IndexFamily, ...]:
    """The families of `family`'s five-tuple that a dataset which is not opt-in publishes with
    `family`'s measure values.
    """
    return index.default_families_on(family.five_tuple, family_measure_values(family, index=index))


def late_families_of(family: IndexFamily, *, index: CodeIndex) -> tuple[IndexFamily, ...]:
    """The other families of `family`'s five-tuple whose datasets all declare `default_after_others`
    and that count `family` among their defaults. They answer for the years after its datasets'
    last.
    """

    def late(dataset: str) -> bool:
        declared = index.datasets.get(dataset)
        return declared is not None and declared.default_after_others

    return tuple(
        other
        for other in index.families_by_five_tuple.get(family.five_tuple, ())
        if other is not family
        and other.datasets
        and all(late(dataset) for dataset in other.datasets)
        and family in default_families_of(other, index=index)
    )


def with_rival_families(
    hits: Sequence[DetectedSV], *, catalogue: Catalogue, index: CodeIndex
) -> tuple[DetectedSV, ...]:
    """`hits` plus rows for families of the same five-tuple the cut left out.

    A family on fewer roles publishes totals over the axes another breaks down, and a sentence score
    cannot tell which the query's roles want, so each strictly smaller role set gains a row. So do
    families of another convention measure basis, default families behind a recalled opt-in one,
    and, under a source scope, in-scope families of a five-tuple with none in scope.

    An added row is marked `rival`: it displaces no recalled hit, and its shape displaces only
    shapes of its five-tuple. Scope matches a family by dataset id.
    """
    scope = catalogue.scope
    scope_datasets = None if scope is None else frozenset(map(index.dataset_of, scope))
    best: dict[FiveTuple, float] = {}
    family_best: dict[int, float] = {}
    present: dict[FiveTuple, set[frozenset[str]]] = {}
    held: set[int] = set()
    recalled_in_scope: set[FiveTuple] = set()
    recalled: list[IndexFamily] = []
    for hit in hits:
        family = index.family_by_dcid.get(hit.dcid)
        if family is None:
            continue
        if id(family) not in held:
            recalled.append(family)
        held.add(id(family))
        present.setdefault(family.five_tuple, set()).add(family.roles)
        best[family.five_tuple] = max(best.get(family.five_tuple, hit.score), hit.score)
        family_best[id(family)] = max(family_best.get(id(family), hit.score), hit.score)
        if scope_datasets is not None and not scope_datasets.isdisjoint(family.datasets):
            recalled_in_scope.add(family.five_tuple)

    # Each default family of a recalled opt-in family takes the best score of those it stands in
    # for, and no higher.
    defaults: dict[int, float] = {}
    for family in recalled:
        if not opt_in_family(family, index=index):
            continue
        score = family_best[id(family)]
        for default in default_families_of(family, index=index):
            defaults[id(default)] = max(defaults.get(id(default), score), score)

    rivals: list[DetectedSV] = []
    for five_tuple, score in best.items():
        # Track covered role sets to add one row per set.
        recalled_roles = frozenset(present[five_tuple])
        covered = set(recalled_roles)
        for family in index.families_by_five_tuple[five_tuple]:
            if id(family) in held:
                continue
            roles = family.roles
            rival = roles not in covered and any(roles < whole for whole in recalled_roles)
            in_scope = (
                scope_datasets is not None
                and five_tuple not in recalled_in_scope
                and not scope_datasets.isdisjoint(family.datasets)
            )
            default = id(family) in defaults and (
                scope_datasets is None or not scope_datasets.isdisjoint(family.datasets)
            )
            if not (rival or in_scope or default):
                continue
            row = _broadest_admitted_row(family, catalogue=catalogue, index=index)
            if row is not None:
                covered.add(roles)
                held.add(id(family))
                rivals.append(
                    DetectedSV(
                        dcid=row.dcid,
                        score=score if rival or in_scope else defaults[id(family)],
                        type_of="StatisticalVariable",
                        sentence=None,
                        rival=True,
                    )
                )
    rivals.extend(
        _sibling_rows(
            _basis_siblings(recalled, index=index),
            best,
            held,
            catalogue=catalogue,
            index=index,
        )
    )
    if not rivals:
        return tuple(hits)
    return tuple(sorted((*hits, *rivals), key=lambda c: c.score, reverse=True))


def _broadest_admitted_row(
    family: IndexFamily, *, catalogue: Catalogue, index: CodeIndex
) -> StatVarRow | None:
    rows = _rows_broadest_first(index)[family.five_tuple, family.properties]
    return next((r for r in rows if catalogue.admit_candidate(r.dcid) is not None), None)


def house_family_rows(
    five_tuple: FiveTuple, dataset: str, *, catalogue: Catalogue, index: CodeIndex
) -> tuple[StatVarRow, ...]:
    """One broadest admitted row per family of `five_tuple` in `dataset`, none when the scope leaves
    the dataset out. No graph read.

    Recall ranks sentences and can miss the dataset the house policy elects for the question.
    """
    scope = catalogue.scope
    if scope is not None and dataset not in scope:
        return ()
    return tuple(
        row
        for family in index.families_by_five_tuple.get(five_tuple, ())
        if dataset in family.datasets
        and (row := _broadest_admitted_row(family, catalogue=catalogue, index=index)) is not None
    )


def with_reading_families(
    hits: Sequence[DetectedSV],
    *,
    phrases: Iterable[Sequence[CodeRow]],
    catalogue: Catalogue,
    index: CodeIndex,
) -> tuple[DetectedSV, ...]:
    """`hits` plus one row of each family of a recalled five-tuple that reads a query phrase no
    recalled family there reads.

    A resolve sentence states no code, so it can leave out the family holding the asked breakdown,
    which must join the pool to be compared. No new five-tuple is brought in. Rows are marked
    `rival` and `closure`.

    For a five-tuple with only basis rows, the recalled families they derive from read phrases too,
    so a phrase one of them reads brings in nothing.
    """
    readers = [tuple(codes) for codes in phrases]
    if not readers:
        return tuple(hits)
    best: dict[FiveTuple, float] = {}
    pooled: dict[FiveTuple, list[IndexFamily]] = {}
    held: set[int] = set()
    recalled: set[FiveTuple] = set()
    bases: dict[FiveTuple, set[FiveTuple]] = {}
    for hit in hits:
        family = index.family_by_dcid.get(hit.dcid)
        if family is None:
            continue
        if id(family) not in held:
            pooled.setdefault(family.five_tuple, []).append(family)
            held.add(id(family))
        best[family.five_tuple] = max(best.get(family.five_tuple, hit.score), hit.score)
        if not hit.rival:
            recalled.add(family.five_tuple)
        for ref in hit.basis_of:
            if (source := index.family_by_dcid.get(ref)) is not None:
                bases.setdefault(family.five_tuple, set()).add(source.five_tuple)

    rows: list[DetectedSV] = []
    for five_tuple, score in best.items():
        compared = [five_tuple]
        if five_tuple not in recalled:
            compared += bases.get(five_tuple, ())
        unread = [
            codes
            for codes in readers
            if not any(
                family_reads(family, codes, index=index)
                for held_tuple in compared
                for family in pooled.get(held_tuple, ())
            )
        ]
        if not unread:
            continue
        for family in index.families_by_five_tuple[five_tuple]:
            if id(family) in held or not any(
                family_reads(family, codes, index=index) for codes in unread
            ):
                continue
            row = _broadest_admitted_row(family, catalogue=catalogue, index=index)
            if row is not None:
                held.add(id(family))
                rows.append(
                    DetectedSV(
                        dcid=row.dcid,
                        score=score,
                        type_of="StatisticalVariable",
                        sentence=None,
                        rival=True,
                        closure=True,
                    )
                )
    if not rows:
        return tuple(hits)
    return tuple(sorted((*hits, *rows), key=lambda c: c.score, reverse=True))


@per_index
def _family_values(
    index: CodeIndex,
) -> dict[tuple[FiveTuple, frozenset[str]], dict[str, frozenset[str]]]:
    return {
        (family.five_tuple, family.properties): carried_values(
            (row.constraint_properties for row in family.rows),
            {
                "populationType": family.five_tuple.population_type,
                "measuredProperty": family.five_tuple.measured_property,
                "measurementQualifier": family.five_tuple.measurement_qualifier,
            },
        )
        for families in index.families_by_five_tuple.values()
        for family in families
    }


def family_reads(family: IndexFamily, codes: Iterable[CodeRow], *, index: CodeIndex) -> bool:
    carried = _family_values(index)[family.five_tuple, family.properties]
    return any(reads_code(carried, code.code_system, code.dcid, index=index) for code in codes)


def family_ref(family: IndexFamily) -> str:
    """The dcid that names `family`, its first row in index order, which no other family has."""
    return family.rows[0].dcid


def with_entry_basis_siblings(
    hits: Sequence[DetectedSV],
    *,
    measure: BasisMeasure,
    catalogue: Catalogue,
    index: CodeIndex,
) -> tuple[DetectedSV, ...]:
    """`hits` plus a row of each family measuring `measure`, the basis the part's scope entry names,
    that they leave out.
    """
    recalled: list[IndexFamily] = []
    best: dict[FiveTuple, float] = {}
    held: set[int] = set()
    for hit in hits:
        family = index.family_by_dcid.get(hit.dcid)
        if family is None:
            continue
        if id(family) not in held:
            recalled.append(family)
            held.add(id(family))
        best[family.five_tuple] = max(best.get(family.five_tuple, hit.score), hit.score)
    siblings = _basis_siblings(recalled, index=index, measure=measure)
    rows = _sibling_rows(siblings, best, held, catalogue=catalogue, index=index)
    if not rows:
        return tuple(hits)
    return tuple(sorted((*hits, *rows), key=lambda c: c.score, reverse=True))


def _sibling_rows(
    siblings: Sequence[tuple[IndexFamily, list[IndexFamily]]],
    best: Mapping[FiveTuple, float],
    held: set[int],
    *,
    catalogue: Catalogue,
    index: CodeIndex,
) -> list[DetectedSV]:
    rows: list[DetectedSV] = []
    for sibling, sources in siblings:
        if id(sibling) in held:
            continue
        row = _broadest_admitted_row(sibling, catalogue=catalogue, index=index)
        if row is not None:
            held.add(id(sibling))
            rows.append(
                DetectedSV(
                    dcid=row.dcid,
                    score=max(best[source.five_tuple] for source in sources),
                    type_of="StatisticalVariable",
                    sentence=None,
                    rival=True,
                    basis_of=frozenset(family_ref(source) for source in sources),
                )
            )
    return rows


def _basis_siblings(
    recalled: Sequence[IndexFamily], *, index: CodeIndex, measure: BasisMeasure | None = None
) -> list[tuple[IndexFamily, list[IndexFamily]]]:
    measured = {(dataset, family.five_tuple) for family in recalled for dataset in family.datasets}
    found: dict[int, tuple[IndexFamily, list[IndexFamily]]] = {}
    for family in recalled:
        for sibling, datasets in _sibling_targets(family, measured, measure):
            for candidate in index.families_by_five_tuple.get(sibling, ()):
                if not any(dataset in datasets for dataset in candidate.datasets):
                    continue
                sources = found.setdefault(id(candidate), (candidate, []))[1]
                if all(source is not family for source in sources):
                    sources.append(family)
    return list(found.values())


def _sibling_targets(
    family: IndexFamily,
    measured: AbstractSet[tuple[str, FiveTuple]],
    measure: BasisMeasure | None,
) -> Iterator[tuple[FiveTuple, AbstractSet[str]]]:
    """Each five-tuple on another basis of `family`'s, with the datasets that must publish the
    sibling.

    A named `measure` is looked for in every convention dataset, since a basis is often published by
    another table alone. A family no convention reads has none.
    """
    five_tuple = family.five_tuple
    if measure is None:
        for dataset in family.datasets:
            for population_type, measured_property in sibling_measures(
                five_tuple.population_type, five_tuple.measured_property, dataset
            ):
                sibling = dataclasses.replace(
                    five_tuple,
                    population_type=population_type,
                    measured_property=measured_property,
                )
                if (dataset, sibling) not in measured:
                    yield sibling, frozenset((dataset,))
        return
    if CONVENTION_DATASETS.isdisjoint(family.datasets) or not names_a_basis(
        five_tuple.population_type, five_tuple.measured_property
    ):
        return
    sibling = dataclasses.replace(
        five_tuple,
        population_type=measure.population_type,
        measured_property=measure.measured_property,
    )
    if sibling != five_tuple:
        yield sibling, frozenset(d for d in CONVENTION_DATASETS if (d, sibling) not in measured)


def recall_hits(
    pool: Iterable[DetectedSV],
    *,
    catalogue: Catalogue,
    detect_k: int,
    index: CodeIndex | None = None,
) -> tuple[DetectedSV, ...]:
    hits = cut_hits(pool, catalogue=catalogue, detect_k=detect_k)
    return with_rival_families(hits, catalogue=catalogue, index=index or get_index())


def stand_candidates(hits: Iterable[DetectedSV], *, catalogue: Catalogue) -> tuple[DetectedSV, ...]:
    """`hits` as they stand in Search: a superseded hit becomes its successor at the same score, and
    several standing as one dcid keep the best.
    """
    best: dict[str, DetectedSV] = {}
    for hit in sorted(hits, key=lambda c: c.score, reverse=True):
        dcid = stand_in(hit.dcid, catalogue=catalogue)
        if dcid is not None and dcid not in best:
            best[dcid] = hit if dcid == hit.dcid else dataclasses.replace(hit, dcid=dcid)
    return tuple(best.values())


def admit_candidates(
    pool: Iterable[DetectedSV], *, catalogue: Catalogue, detect_k: int
) -> tuple[DetectedSV, ...]:
    """Cut first, then stand, so supersession brings in nothing the cut would have left out."""
    hits = cut_hits(pool, catalogue=catalogue, detect_k=detect_k)
    return stand_candidates(hits, catalogue=catalogue)


def admit_un_candidates(un: UnResolve, *, catalogue: Catalogue, detect_k: int) -> UnResolve:
    """The UN resolve's admitted `undata/` candidates, or its failure."""
    if not isinstance(un, tuple):
        return un
    return admit_candidates(
        (c for c in un if c.dcid.startswith(UN_ID_PREFIX)), catalogue=catalogue, detect_k=detect_k
    )


def settled_un(un: UnResolve) -> Future[UnResolve]:
    future: Future[UnResolve] = Future()
    future.set_result(un)
    return future


def admit_legs(
    legs: DetectLegs, *, catalogue: Catalogue, detect_k: int, index: CodeIndex | None = None
) -> Detection:
    hits = recall_hits(legs.ours, catalogue=catalogue, detect_k=detect_k, index=index)
    return Detection(
        candidates=stand_candidates(hits, catalogue=catalogue),
        un=settled_un(admit_un_candidates(legs.un, catalogue=catalogue, detect_k=detect_k)),
        hits=hits,
    )


class SubjectsCoverage(StrEnum):
    """The three mutually-exclusive end states of one lead dcid's subject
    collection in node_subjects_many. Exactly one applies to a given
    SubjectsPage; the states cannot combine, since a lead that reached its
    cap did not run out of page budget, and one cut off by the page
    budget never reached its cap.
    """

    complete = "complete"
    """The subject set was read to exhaustion."""

    capped = "capped"
    """More than `max_results` subjects are confirmed, so `dcids` is a partial prefix. This state is
    final.
    """

    budget_exhausted = "budget_exhausted"
    """The page budget ran out first, so `dcids` is a lower bound and an empty one proves nothing.
    """


@dataclass(frozen=True)
class SubjectsPage:
    """Distinct incoming subjects for one lead dcid, in first-occurrence order."""

    dcids: tuple[str, ...]
    coverage: SubjectsCoverage


@runtime_checkable
class EngineGraphClient(Protocol):
    """Graph methods used by Search stages."""

    def node_label(self, dcid: str) -> str | None:
        """The fuller last name value, None only for confirmed absence."""
        ...

    def node_arcs(self, dcid: str) -> dict | None:
        """The full `->*` arcs, distinct in first-occurrence order, or None for confirmed absence."""
        ...

    def node_type(self, dcid: str) -> str | None: ...

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None: ...

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        """Defaults by `StatVar` and then facet axis, in one batch. Those declaring nothing are
        absent.
        """
        ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Named out-arcs for every requested dcid: None for a missing node, `()` for a missing arc.
        A dcid still omitted after an individual retry raises `GraphInfraError`.
        """
        ...

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Named out-arcs with each target's name and types. Missing nodes map to None."""
        ...

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """Each dcid's `name` and `alternateName` values, `()` for a missing node. A dcid omitted
        from both a batch and its retry raises `GraphInfraError`.
        """
        ...

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, SubjectsPage]:
        """Each dcid's incoming `<-{property}` subjects, up to `max_results`.

        The `nextToken` pages the whole batch, and a repeated one raises `GraphInfraError`. Empty
        results are valid leaves and are not retried. One absolute `deadline` bounds every page.
        """
        ...

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Resolve names by a full property expression. Missing names map to `[]`."""
        ...

    def child_places_batch(
        self, parent_dcids: list[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]: ...

    def un_availability(self) -> UnAvailabilityClient | None:
        """None when this client reaches no UN deployment."""
        ...

    def generation_stamp(self) -> GenerationStamp:
        """The stamp the client's caches key on, without I/O."""
        ...

    def source_key(self) -> str: ...

    def detect_svs(self, query: str) -> Detection:
        """Each resolve's admitted candidates by descending score.

        The graph applies no relevance floor, so callers confirm each `StatVar` with `node_arcs`.
        The UN resolve may still be running on return. A failed one settles `Detection.un` to its
        failure, while a failed resolve on our mixer raises.
        """
        ...

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        """Ordered facets for a pair, `[]` when none. `needs_dates=False` omits per-observation
        dates and values.
        """
        ...

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        """Display labels for `dcids`, omitting nodes the graph has no name for.

        The code index label is preferred, since it strips the graph name's code-system suffix. A
        dcid both reads leave out of the response raises `GraphInfraError`.
        """
        ...

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """Every `->typeOf` dcid of each node, in graph order, omitting missing and type-less nodes.
        A dcid both reads leave out raises `GraphInfraError`.
        """
        ...

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """`->observationProperties` for each dcid, `()` for a missing node or arc. A key still
        omitted after one retry raises `GraphInfraError`, and a `declared_role_refresh_deadline`
        scope may raise `TimeoutError`.
        """
        ...

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        """Full `->*` arcs for every requested dcid, None for an empty node. Absent or empty entries
        are retried once, and a key the retry omits raises `GraphInfraError`, as does passing
        `deadline`.
        """
        ...

    def observation_facets_batch(
        self,
        stat_vars: list[str],
        entities: list[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        """Ordered facets per `StatVar` and entity, `[]` for a missing pair.

        `max_bytes` caps only the cache-miss response, so a pair cache filled by an uncapped read
        can exceed it. Callers needing a hard limit must check the returned facets.
        """
        ...

    def observation_read_groups(
        self, stat_vars: list[str], entities: list[str], needs_dates: bool = False
    ) -> list[list[str]]:
        """The groups an `observation_facets_batch` read sends apart, computed locally. A caller
        that may stop early reads one group at a time.
        """
        ...

    def child_dcids(self, parent_dcid: str) -> list[str]: ...

    def enum_members(self, property_dcid: str) -> list[str]:
        """Members of the property's declared enum ranges, `[]` when there are none, in which case
        caller seeds can drift from the live enum.
        """
        ...

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        """CurrencyUnit dcid to ISO 4217 code, omitting members with zero or several codes.

        The first success is cached for the process lifetime. No members is an error, and passing
        `deadline` raises `GraphDeadlineFailure`.
        """
        ...

    def entities_with_data(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        max_bytes: int | None = None,
    ) -> list[str]:
        """The entities, in input order, with data for any of the variables.

        The read names `entity.dcids` with entity and variable fields: `entity.expression` returns
        no per-entity rows here, facets collapse to one key and dates or values pull whole
        histories. It is chunked because `/v2/observation` has no row cap and a response is capped
        at 32 MiB. `max_bytes` applies to each chunk and raises `GraphCapExceededError`.
        """
        ...

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Entities with data for each variable, in one request, `[]` for a variable missing from
        the response.
        """
        ...
