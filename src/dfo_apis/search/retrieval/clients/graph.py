"""Search graph contracts, value types, and request-scoped facet controls.

Transport, HTTP, JSON, and ordinary timeout failures raise ``GraphInfraError``. Deadline
reads may raise ``TimeoutError``. Byte caps raise ``GraphCapExceededError``. ``node_label``
and ``node_arcs`` return ``None`` only for a confirmed absent or empty node. This module
stays outside ``search.eval``.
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

# Let coverage probes and later observation reads share a cache key within one request.
# ContextVar keeps concurrent requests' settings isolated.
force_full_facets_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "search_force_full_facets", default=False
)


@contextlib.contextmanager
def force_full_facets(enabled: bool):
    """Control ``needs_dates`` for facet calls in this context.

    ``True`` upgrades every call. ``False`` lets nested probes opt out of an outer upgrade.
    Restore the previous setting on exit.
    """
    token = force_full_facets_var.set(enabled)
    try:
        yield
    finally:
        force_full_facets_var.reset(token)


@pydantic.dataclasses.dataclass
class DetectedSV:
    """One ``/v2/resolve`` candidate, validated as a Pydantic field on ``interpret.Recall``.

    Keep every graph candidate. Later stages use ``score`` and ``type_of`` to handle weak or
    non-SV matches.
    """

    dcid: str
    score: float
    type_of: str | None  # candidate.typeOf, used to decide Topic expansion.
    sentence: str | None  # candidate.metadata.sentence, included for diagnostics and labels.
    # A row `with_rival_families` or `with_reading_families` adds for its five-tuple, which
    # the resolve did not return.
    rival: bool = False
    # On a rival row, whether `with_reading_families` added it for a query phrase no recalled
    # family of its five-tuple reads.
    closure: bool = False
    # On a rival row of a family measuring another convention basis of recalled families
    # (`with_rival_families`), those families (`family_ref`). Its shape joins the house
    # policies' pool only beside one of them.
    basis_of: frozenset[str] = frozenset()


class UnRefused(Enum):
    """The type of `UN_REFUSED`."""

    refused = "refused"


UN_REFUSED: Final = UnRefused.refused
"""The UN resolve of a text failed as it will each time the text is asked
(`errors.may_answer_later`)."""

type UnResolve = tuple[DetectedSV, ...] | UnRefused | None
"""What the UN System Data Commons' resolve gave: its candidates, `UN_REFUSED`, or ``None``
when it failed or timed out and may answer when asked again."""


@dataclass(frozen=True, slots=True)
class DetectLegs:
    """The two resolves behind one recall, as each deployment answered them.

    `ours` is our mixer's resolve under ``SEARCH_RESOLVE_TARGET``. `un` is the UN System Data
    Commons' ``custom_only`` resolve: empty when the request's catalogue has the UN origin off,
    and `UN_REFUSED` or ``None`` when the resolve failed (`UnResolve`).
    """

    ours: tuple[DetectedSV, ...]
    un: UnResolve


@dataclass(frozen=True, slots=True)
class Detection:
    """Recall's candidates per resolve, each admitted, in descending score and capped at
    ``SEARCH_DETECT_K``, ours with the rival-family rows `recall_hits` adds past the cap.
    `candidates` come from our resolve. `un` settles to the UN System Data
    Commons' candidates, or to its failure (`UnResolve`); it may still be running when
    the detection returns. When scope allows, derive UN shapes alongside DFO shapes.
    Only a part whose DFO pass returns `no_data` or answers on a pick its binder doubted (`region.pipeline._fill_gap`) waits for them, at most
    ``SEARCH_UN_FIRST_PASS_WAIT_S`` from the start of derivation
    (`region.phase_intake.un_pool_shapes`)."""

    candidates: tuple[DetectedSV, ...]
    un: Future[UnResolve]
    # Our resolve's hits inside the cut, under their dcids, superseded ones included
    # (`cut_hits`), and the rival rows past it. Derivation confirms the hits inside the cut
    # and the rival rows in one arc read (`derive.derive_shapes`). `None` reads as
    # `candidates`.
    hits: tuple[DetectedSV, ...] | None = None


def stand_in(dcid: str, *, catalogue: Catalogue) -> str | None:
    """The dcid an admitted or superseded variable stands as in Search: its successor
    (`Catalogue.successor`) when it is superseded, `None` for a superseded one with no
    successor, as with the UN origin off, and the dcid itself otherwise."""
    if catalogue.is_superseded(dcid):
        return catalogue.successor(dcid)
    return dcid


def standing_dcid(dcid: str, *, catalogue: Catalogue) -> str | None:
    """The dcid a recalled or Topic-expanded variable stands as in Search (`stand_in`), or
    `None` for one `catalogue` neither admits nor supersedes."""
    if catalogue.is_superseded(dcid) or catalogue.admit_candidate(dcid) is not None:
        return stand_in(dcid, catalogue=catalogue)
    return None


def cut_hits(
    pool: Iterable[DetectedSV], *, catalogue: Catalogue, detect_k: int
) -> tuple[DetectedSV, ...]:
    """`pool`'s hits that `catalogue` admits or supersedes, in descending score and cut at
    `detect_k`, each under its dcid.

    A rejected hit leaves its slot to the next one. A superseded hit
    (`Catalogue.is_superseded`) has its slot whatever it stands as. So the cut is the cut
    the resolve got while the superseded provenance was admitted, less the hits refused for
    other reasons."""
    kept = [
        c
        for c in pool
        if catalogue.is_superseded(c.dcid) or catalogue.admit_candidate(c.dcid) is not None
    ]
    kept.sort(key=lambda c: c.score, reverse=True)
    return tuple(kept[:detect_k])


def _family_roles(family: IndexFamily) -> frozenset[str]:
    """The roles any row of `family` declares."""
    return frozenset(role for row in family.rows for role in row.observation_properties)


@per_index
def _rows_broadest_first(
    index: CodeIndex,
) -> dict[tuple[FiveTuple, frozenset[str]], tuple[StatVarRow, ...]]:
    """Each index family's rows, keyed by five-tuple and family properties, fewest constraint
    properties first and in index order within a count."""
    return {
        (family.five_tuple, family.properties): tuple(
            sorted(family.rows, key=lambda row: len(row.constraint_properties))
        )
        for families in index.families_by_five_tuple.values()
        for family in families
    }


@per_index
def _measure_values(index: CodeIndex) -> dict[tuple[FiveTuple, frozenset[str]], dict[str, str]]:
    """Each index family's measure values, keyed by five-tuple and family properties: the
    value every row of the family states on each constraint measure axis
    (`MeasureIndex.axes`), as gross disbursement on IATI's flows. An axis the rows state
    differently, or some leave unstated, is left out."""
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
    """The value every row of `family` states on each constraint measure axis
    (`_measure_values`)."""
    return _measure_values(index)[family.five_tuple, family.properties]


def opt_in_family(family: IndexFamily, *, index: CodeIndex) -> bool:
    """Whether only opt-in datasets publish `family` (`is_opt_in`)."""
    return bool(family.datasets) and all(is_opt_in(index, d) for d in family.datasets)


def default_families_of(family: IndexFamily, *, index: CodeIndex) -> tuple[IndexFamily, ...]:
    """The families of `family`'s five-tuple that a dataset which is not opt-in publishes
    and that have `family`'s measure values (`CodeIndex.default_families_on`)."""
    return index.default_families_on(family.five_tuple, family_measure_values(family, index=index))


def late_families_of(family: IndexFamily, *, index: CodeIndex) -> tuple[IndexFamily, ...]:
    """The other families of `family`'s five-tuple every dataset of which declares
    `default_after_others` and among whose default families `family` is
    (`default_families_of`), in serving order. They are the tables that answer `family`'s
    question for the years after its datasets' last. On the CRS flows' five-tuple, IATI's gross
    disbursements are the late family of the CRS, DAC1, DAC2a and DAC2b families, each of
    which has a gross disbursement row."""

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
    """`hits` and, for each five-tuple an index row among them belongs to, one row for each
    set of roles that a family publishing it declares and that falls strictly inside the
    roles of a family among the hits (`CodeIndex.families_by_five_tuple`), in descending
    score.

    A family on fewer roles publishes the totals over the axes the other breaks down: DAC1
    has a provider's grant-equivalent ODA, the CRS the same by provider and recipient. The
    resolve ranks sentences, so the parts can fill the cut and keep the whole out: fifty CRS
    variables fill it for "official development assistance grant equivalents" and no DAC1
    variable reaches it. Which of the two answers turns on the roles the query names
    (`place_roles.without_unasked_axes`), which a sentence score cannot see. Families on the
    same roles differ in wording, which the score does rank, and a query naming the axis the
    whole lacks recalls the parts by its words, so the cut stands for both. Among
    families on one set of roles the first in serving order stands for them.

    Search builds one shape per family it confirms a member of (`derive.derive_shapes`), and
    an index family's shape reads its slots from every row of the family, so one row stands
    for it. The row is the family's first in index order among those `catalogue` admits with
    the fewest constraint properties, as DAC1's `DAC1AidType1010` total, and takes the best
    score of the five-tuple's hits. A family with no admitted row gives way to the next on
    its roles.

    A row added here is marked `DetectedSV.rival`. It adds to what the cut yields and
    displaces none of it: derivation confirms it beside every recalled hit, and its shape
    displaces only shapes of its five-tuple (`without_unasked_axes`). The query did not
    recall it, so it has no claim against a table of another five-tuple.

    Each five-tuple adds at most one row per role set its families declare, less one. In
    today's index three five-tuples gain a row, each a DAC1 total by provider: grant-equivalent
    flows and FinancialObligation amounts, which the CRS publishes by provider and recipient,
    and flow amounts per GNI, which DAC2a does. The FinancialFlow amount gains none, since
    DAC1 declares `financingProvider` and `financingRecipient` there, as the CRS, DAC2a and
    DAC2b do.

    Under a source scope (`Catalogue.scope`), a five-tuple among the hits none of whose
    recalled families a provenance in the scope publishes gains a row of each of its
    families that one does, whatever its roles. A part naming DAC2a recalls the DAC2a family
    of a five-tuple whose CRS variables filled the cut. A five-tuple with a recalled family
    in scope gains none, so a part naming the DAC tables answers from the DAC2a family it
    recalled as the unscoped question does, and an exclusion that removes no recalled family
    leaves recall as it is without the exclusion.

    A family among the hits that a dataset the measure-basis conventions read publishes
    gains a row of each family of that dataset measuring a basis the conventions count it on
    (`scope.basis.convention_measures`) on the hit's statistic, qualifier and denominator,
    when no family among the hits measures that basis there. The conventions elect the basis
    from the part's shape and window, so its family must reach the house policies whatever
    words recalled the other. "ODA" from the United States, for example, recalls DAC1's ODA
    amounts and none of its grant equivalents, the headline basis from 2018. A row added
    this way is marked `DetectedSV.rival`, names the recalled families it measures another
    basis of (`DetectedSV.basis_of`) and takes their best score. A basis is a scope choice
    of the reading the binder elects, so the binder does not read its shape while one of
    those families stands on the menu, and the shape joins the policies' pool only beside
    one of them (`phase_rank_bind._HousePolicyStep`): DAC1's ODA amounts at the tail of the
    cut for "greenhouse gas emissions" put no grant equivalents before the binder.

    A recalled family only opt-in datasets publish (`opt_in_family`) brings in a row of
    each family of its five-tuple that a dataset which is not opt-in publishes and that
    has its measure values (`default_families_of`), as the CRS family includes the same gross
    disbursement measure as IATI, regardless of other recall results. A part naming no source answers an
    opt-in table only when it names a breakdown no such family offers
    (`phase_rank_bind._without_unasked_opt_in`), and that rule reads the same families, so
    every family it compares an opt-in shape against is in the pool. "ODA to Kenya" that
    recalls IATI's rows beside DAC1's provider totals gains the CRS, DAC2a and DAC2b families,
    one of which answers once IATI leaves and DAC1 is refused for want of a recipient. Such
    a row stands in for the opt-in families that brought it in, so it takes their best
    score and no higher, whatever another recalled family of the five-tuple scored. Under a
    source scope only the families a provenance in the scope publishes join, so a part
    naming IATI gains none.

    To compare `Catalogue.scope` with a family's datasets, map its publisher provenances
    to datasets (`CodeIndex.dataset_of`). At recall, selecting some provenances in a
    dataset admits every family it publishes, even a family published only by the
    unselected provenances. The scoped read then refuses that family if rows under the selected provenances are absent."""
    scope = catalogue.scope
    # Compare the scope and family by dataset id.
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
        present.setdefault(family.five_tuple, set()).add(_family_roles(family))
        best[family.five_tuple] = max(best.get(family.five_tuple, hit.score), hit.score)
        family_best[id(family)] = max(family_best.get(id(family), hit.score), hit.score)
        if scope_datasets is not None and not scope_datasets.isdisjoint(family.datasets):
            recalled_in_scope.add(family.five_tuple)

    # Each default family of a recalled opt-in family, with the best score of the opt-in
    # families it stands in for.
    defaults: dict[int, float] = {}
    for family in recalled:
        if not opt_in_family(family, index=index):
            continue
        score = family_best[id(family)]
        for default in default_families_of(family, index=index):
            defaults[id(default)] = max(defaults.get(id(default), score), score)

    rivals: list[DetectedSV] = []
    for five_tuple, score in best.items():
        # Use recalled role sets to test for rivals. Track covered role sets to limit
        # additions to one per set.
        recalled_roles = frozenset(present[five_tuple])
        covered = set(recalled_roles)
        for family in index.families_by_five_tuple[five_tuple]:
            if id(family) in held:
                continue
            roles = _family_roles(family)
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
    """`family`'s first row in index order among those `catalogue` admits with the fewest
    constraint properties, None when it admits none."""
    rows = _rows_broadest_first(index)[family.five_tuple, family.properties]
    return next((r for r in rows if catalogue.admit_candidate(r.dcid) is not None), None)


def house_family_rows(
    five_tuple: FiveTuple, dataset: str, *, catalogue: Catalogue, index: CodeIndex
) -> tuple[StatVarRow, ...]:
    """One row for each family of `five_tuple` that `dataset` publishes, in serving order,
    the family's broadest row `catalogue` admits (`_broadest_admitted_row`). None when the
    scope (`Catalogue.scope`) leaves `dataset` out. It reads no graph.

    The house policies elect a dataset by the kind of question a part asks
    (`house_policy.default_dataset`), while recall ranks sentences: "ODA from the United
    States to Kenya" recalls the CRS flows alone and none of DAC2a's, the recipient's
    house default. Once the binder elects the CRS flows, the bind derives these rows'
    shapes and seats the one standing beside the CRS (`phase_rank_bind._house_dataset_step`)."""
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
    """`hits` and, for each five-tuple an index row among them belongs to, one row of each
    family of that five-tuple that reads a query phrase no family among the hits there
    reads, in descending score.

    `phrases` has the code rows each phrase of the query names, read in every code system
    (`qualifier_match.read_by_vocabulary`), less those a phrase names only through a synonym
    that names its code within its code system (`qualifier_lookup.cross_vocabulary_codes`).
    A family reads a phrase when its rows read one of the phrase's codes (`family_reads`), by
    the rule the family election reads a shape's phrases by (`retrieval.code_reads`). The
    resolve ranks sentences, and a sentence states no code: it can return the CRS's
    disbursements, which have no climate objective, and leave out the climate finance
    disbursements that share the CRS's five-tuple and have the adaptation objective. Within
    a five-tuple the family reading more of the query's phrases is elected
    (`bound_values.elect_five_tuple_family`), so a family the resolve left out must join the
    pool to be compared. "Adaptation finance disbursements" beside the CRS's disbursements
    brings the climate finance disbursements in. Bare "adaptation", "mitigation" and
    "climate" name the objectives only on a climate shape, since beside a CRS question they
    include other senses ("disaster risk mitigation"), so "disaster risk mitigation aid" with
    the CRS's disaster risk reduction row recalled gains no family.

    The closure stays within the five-tuples among the hits, so a phrase brings in no
    family of a five-tuple the resolve did not return, and a phrase some family among the
    hits reads brings in none. "Health aid" with CRS rows recalled gains nothing.

    For a five-tuple represented only by basis rows (`DetectedSV.basis_of`), the families among the
    hits on the five-tuples of the recalled families those rows measure another basis of
    read too, so a phrase one of them reads brings in no family. "Humanitarian aid from the United Kingdom" recalls
    DAC2a's humanitarian aid line and no grant equivalents, and DAC1's grant equivalents
    join as a basis row of DAC1's aid amounts. DAC2a reads "humanitarian" on the amounts'
    five-tuple, so the CRS grant equivalents, which read it where DAC1's do not, stay out.
    "Adaptation aid from Germany in 2022" recalls CRS grant equivalents, which bring in the
    CRS's disbursements as a basis row, and climate finance commitments. Its bare
    "adaptation" brings in no family, so the recalled commitments alone include the objective;
    a question saying "adaptation finance" brings in the climate finance disbursements beside
    the CRS's, since no family of the grant equivalents' five-tuple reads it.

    A row added here is the family's broadest admitted row (`_broadest_admitted_row`),
    takes the best score of the five-tuple's hits, and is marked `DetectedSV.rival` as a
    row of `with_rival_families` is, so it displaces only shapes of its five-tuple, and
    `DetectedSV.closure` distinguishes these additions in the pool log."""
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
    """Each index family's values by property (`code_reads.carried_values`): its rows'
    constraint values and its five-tuple's axis values, keyed by five-tuple and family
    properties."""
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
    """Whether the rows of `family` read one of `codes`, the codes of one query phrase
    (`code_reads.reads_code`)."""
    carried = _family_values(index)[family.five_tuple, family.properties]
    return any(reads_code(carried, code.code_system, code.dcid, index=index) for code in codes)


def family_ref(family: IndexFamily) -> str:
    """The dcid that names `family`: its first row in index order, which belongs to no
    other family."""
    return family.rows[0].dcid


def with_entry_basis_siblings(
    hits: Sequence[DetectedSV],
    *,
    measure: BasisMeasure,
    catalogue: Catalogue,
    index: CodeIndex,
) -> tuple[DetectedSV, ...]:
    """`hits`, a part's recall hits, and a row of each family measuring `measure`, the basis
    the part's stated or included scope entry names (`scope.basis.entry_measure`), that they
    leave out (`_basis_siblings`), in descending score. A follow-up asking for "ODA" with
    commitments included recalls DAC2a's receipts alone, and the CRS alone publishes
    commitments to a recipient. A row added here is marked as recall marks a convention
    basis (`with_rival_families`): `DetectedSV.rival`, `DetectedSV.basis_of` the families it
    measures another basis of, and their best score. `hits` as they are when it adds none."""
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
    """A row of each of `siblings` not yet `held` (`_broadest_admitted_row`), naming the
    recalled families it is a sibling of and taking their best score (`best`). Adds each
    family it rows to `held`."""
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
    """The families measuring another basis that `recalled`, the families among the hits,
    leave out, each with the recalled families it is a sibling of, in recalled order and
    each once (`_sibling_targets`): with no `measure`, each convention basis of a recalled
    family's dataset (`with_rival_families`), and with one, `measure` itself
    (`with_entry_basis_siblings`)."""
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
    """Each five-tuple measuring another basis of `family`'s on its statistic, qualifier
    and denominator, with the datasets a sibling family of it must be published by: those
    of which no recalled family measures it (`measured`, by dataset and five-tuple).

    With no `measure`, the convention bases of each of `family`'s datasets
    (`scope.basis.sibling_measures`), from that dataset. With `measure`, that basis, from
    every dataset the conventions read (`scope.basis.CONVENTION_DATASETS`), since a basis is
    often published by another table alone: a recalled DAC1 total of commitments serves no
    part naming a recipient, which the CRS's commitments do. A family no convention reads
    has none, so a recalled DAC2b family keeps its table."""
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
    """`pool`'s hits cut at `detect_k` (`cut_hits`), with a row of each index family the cut
    left out of a five-tuple it includes (`with_rival_families`)."""
    hits = cut_hits(pool, catalogue=catalogue, detect_k=detect_k)
    return with_rival_families(hits, catalogue=catalogue, index=index or get_index())


def stand_candidates(hits: Iterable[DetectedSV], *, catalogue: Catalogue) -> tuple[DetectedSV, ...]:
    """`hits`, in descending score, as they stand (`stand_in`): a superseded hit as its
    successor at the score the resolve gave it, one with no successor dropped, and several
    standing as one dcid kept once at their best score."""
    best: dict[str, DetectedSV] = {}
    for hit in sorted(hits, key=lambda c: c.score, reverse=True):
        dcid = stand_in(hit.dcid, catalogue=catalogue)
        if dcid is not None and dcid not in best:
            best[dcid] = hit if dcid == hit.dcid else dataclasses.replace(hit, dcid=dcid)
    return tuple(best.values())


def admit_candidates(
    pool: Iterable[DetectedSV], *, catalogue: Catalogue, detect_k: int
) -> tuple[DetectedSV, ...]:
    """`pool`'s candidates as they stand, cut at `detect_k` hits (`cut_hits`,
    `stand_candidates`): supersession changes and removes candidates and brings in none the
    cut would have left out."""
    hits = cut_hits(pool, catalogue=catalogue, detect_k=detect_k)
    return stand_candidates(hits, catalogue=catalogue)


def admit_un_candidates(un: UnResolve, *, catalogue: Catalogue, detect_k: int) -> UnResolve:
    """The UN resolve's admitted ``undata/`` candidates, the ones the origin client reads from
    the UN deployment (`admit_candidates`), or a failed resolve's failure."""
    if not isinstance(un, tuple):
        return un
    return admit_candidates(
        (c for c in un if c.dcid.startswith(UN_ID_PREFIX)), catalogue=catalogue, detect_k=detect_k
    )


def settled_un(un: UnResolve) -> Future[UnResolve]:
    """A completed `Detection.un` future with result `un`."""
    future: Future[UnResolve] = Future()
    future.set_result(un)
    return future


def admit_legs(
    legs: DetectLegs, *, catalogue: Catalogue, detect_k: int, index: CodeIndex | None = None
) -> Detection:
    """Both finished resolves, each admitted through `catalogue` and cut at `detect_k`, ours
    with the rival families of its five-tuples (`recall_hits`)."""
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
    """The lead's distinct subject set is fully collected: either it was
    read to exhaustion under max_results, or the batch's page budget ran
    out with this lead's own set already known-exhausted. dcids is the
    real subject set."""

    capped = "capped"
    """A (max_results + 1)th distinct subject was confirmed for this
    dcid: dcids holds only the first max_results of them, a known-partial
    prefix of a subject set confirmed to hold more than the cap. Reaching
    the cap is itself a final determination -- a page beyond it can hold
    only duplicates of subjects already collected -- so this state is
    never revised by budget exhaustion."""

    budget_exhausted = "budget_exhausted"
    """The batch's page budget ran out before this dcid either capped or
    had its subject set confirmed exhausted. dcids holds whatever was
    collected so far, a lower bound on the true set rather than the set
    itself; an empty dcids in this state proves nothing, unlike an empty
    dcids under complete."""


@dataclass(frozen=True)
class SubjectsPage:
    """Distinct incoming subjects for one lead dcid, in first-occurrence order, with coverage.

    ``capped`` gives a known prefix, ``budget_exhausted`` a lower bound, and ``complete`` the
    full subject set.
    """

    dcids: tuple[str, ...]
    coverage: SubjectsCoverage


@runtime_checkable
class EngineGraphClient(Protocol):
    """Graph methods used by Search stages.

    ``node_arcs_many``, ``node_names_many``, and ``resolve_by_arc`` also satisfy
    ``dfo_data_tools.indexes.entity_resolution.types.GraphLookup``. ``LiveGraphClient`` adds ``exists_batch`` for
    ``search.eval``.
    """

    def node_label(self, dcid: str) -> str | None:
        """Return the fuller last name value, or the first when it is the only one.

        ``None`` means confirmed absence. Transport and HTTP failures raise ``GraphInfraError``.
        """
        ...

    def node_arcs(self, dcid: str) -> dict | None:
        """Return the full ``->*`` arcs, or ``None`` for a confirmed absence.

        Values are distinct in first-occurrence order across provenance entries. Transport
        and HTTP failures raise ``GraphInfraError``.
        """
        ...

    def node_type(self, dcid: str) -> str | None:
        """Return the first typeOf dcid for a node, or None if absent."""
        ...

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        """Return the default facet the graph declares for `stat_var` on `axis`, or None."""
        ...

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        """Return the defaults each of `stat_vars`, bare dcids, declares on each facet axis,
        by `StatVar` and then by axis, read in one batch
        (`dfo_data_tools.datacommons.graph.client.GraphClient.default_facet_policies`). A `StatVar` or axis declaring nothing
        is absent. Transport and HTTP failures raise ``GraphInfraError``.
        """
        ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Fetch named out-arcs for each dcid via ``POST /v2/node``.

        Return every requested dcid. Missing nodes map to ``None``. Present nodes map each
        requested property to a tuple, with ``()`` for a missing arc. Raise
        ``GraphInfraError`` on transport or HTTP failure, or when a dcid remains omitted
        after an individual retry.
        """
        ...

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Fetch named out-arcs for each dcid with each target's name and types
        (``dfo_data_tools.datacommons.graph.client.GraphClient.node_arc_targets_many``). Missing nodes map to ``None``.
        Transport or HTTP failures raise ``GraphInfraError``.
        """
        ...

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """Fetch each node's ``name`` and ``alternateName`` arcs.

        Return every unique input dcid as a key. Names combine both arcs in first-occurrence
        order, with duplicates removed. Missing nodes and nameless nodes map to ``()``. Empty
        input returns ``{}`` without a request. Transport or HTTP failures, and dcids omitted
        from both a batch and individual retry, raise ``GraphInfraError``.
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
        """Fetch each requested dcid's incoming ``<-{property}`` subjects.

        Return every dcid as a ``SubjectsPage``. Missing nodes and absent arcs are complete
        empty sets. Subjects are distinct and ordered by first occurrence, up to
        ``max_results``. A confirmed ``max_results + 1``th subject marks that lead as capped.

        The top-level ``nextToken`` pages the whole batch. Repeated consecutive tokens raise
        ``GraphInfraError``. Capped leads leave later page requests while the rest continue.
        If the page budget ends first, mark only unfinished leads ``budget_exhausted``. Capped
        leads retain their final ``capped`` state.

        Empty reverse-arc results are valid leaves and receive no retry. Transport and HTTP
        failures raise ``GraphInfraError``. One absolute ``deadline`` bounds every page.
        """
        ...

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Resolve names through ``POST /core/api/v2/resolve`` using a full property expression.

        Return every name as a key, with distinct dcids in mixer order. Missing names map to
        ``[]``. Empty input returns ``{}`` without a request. Transport and HTTP failures
        raise ``GraphInfraError``.
        """
        ...

    def child_places_batch(
        self, parent_dcids: list[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Fetch each parent's descendant places of ``child_type`` in one POST.

        Return every parent as a key. Missing parents map to ``[]``. Child dcids are distinct
        in first-occurrence order. Transport and HTTP failures raise ``GraphInfraError``.
        """
        ...

    def un_availability(self) -> UnAvailabilityClient | None:
        """Return the UN deployment's SDMX ``/availability`` read, which places a UN variable
        for a query that names no place, or ``None`` when this client reaches no UN deployment.
        """
        ...

    def generation_stamp(self) -> GenerationStamp:
        """Return the stamp the client's caches key on, without I/O. The default place scope's
        memo keys on it (`dfo_data_tools.materialise.reads.place_scope`)."""
        ...

    def source_key(self) -> str:
        """Return the backends the client reads, which the default place scope's memo keys on
        beside the stamp (`dfo_data_tools.materialise.reads.place_scope`)."""
        ...

    def detect_svs(self, query: str) -> Detection:
        """Return each resolve's admitted candidates in descending score, capped at
        ``SEARCH_DETECT_K`` (`admit_candidates`).

        The graph applies no relevance floor. Later stages handle weak or non-SV candidates,
        and the engine confirms each `StatVar` with ``node_arcs`` before using it. The UN
        resolve may still be running on return. A failed one settles `Detection.un` to
        its failure (`UnResolve`). A failed resolve on our mixer raises.
        """
        ...

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        """Return ordered facets for a `StatVar`/entity pair, or ``[]`` when none exist.

        ``needs_dates=False`` omits per-observation dates and values while retaining summary
        dates and counts. Transport failures raise ``GraphInfraError``.
        """
        ...

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        """Fetch confirmed display labels in one ``POST /v2/node``, and one more for the dcids it
        leaves without a name (``dfo_data_tools.datacommons.graph.client.GraphClient.node_labels_batch``).

        Omit nodes the graph has no name for. Use the release's code index label when
        available, which strips the graph name's parenthetical code-system suffix. Otherwise
        return the graph name. Transport and HTTP failures, and a dcid both reads leave out of
        the response, raise ``GraphInfraError``.
        """
        ...

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """Fetch every distinct ``->typeOf`` dcid of each node, in the graph's order, in one
        ``POST /v2/node``, and one more for the dcids it leaves without a type.

        Omit missing and type-less nodes. Reads share a cache with ``node_type``, the first.
        Transport and HTTP failures, and a dcid both reads leave out of the response, raise
        ``GraphInfraError``.
        """
        ...

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """Fetch ``->observationProperties`` for each dcid.

        Return every unique input dcid with distinct targets in first-occurrence order.
        Missing nodes or arcs map to ``()``. A present empty arc is trusted. Retry omitted
        response keys once, then raise ``GraphInfraError`` if any remain absent.

        A ``declared_role_refresh_deadline`` scope stops the live client's further chunk
        requests at its deadline and raises ``TimeoutError``. Other implementations may
        ignore that scheduling scope. Transport, HTTP, and malformed-body failures raise
        ``GraphInfraError``.
        """
        ...

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        """Fetch full ``->*`` arcs for each dcid, returning every requested key.

        Retry absent or empty batch entries once, except a present-empty result for a
        single-dcid batch. An originally absent single-dcid entry still retries. A key
        omitted from the retry raises ``GraphInfraError``. A returned empty node maps to
        ``None``. Values are distinct per property in first-occurrence order across
        provenance entries. Transport and HTTP failures raise ``GraphInfraError``. One
        absolute ``deadline`` bounds every request. A read past it raises
        ``GraphInfraError``.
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
        """Fetch ordered facets for requested `StatVar`/entity pairs.

        Missing pairs map to ``[]``. ``max_bytes`` caps the miss-subset response while it is
        read, raising ``GraphCapExceededError`` before the remaining body is consumed.
        ``None`` leaves the read unbounded. ``deadline`` is an absolute monotonic bound on
        the miss-subset read. A read past it raises ``GraphInfraError``.

        The process-wide pair cache can serve results from an earlier uncapped read without
        applying this cap. Callers needing a hard receive limit must check the returned
        facets themselves. Transport failures raise ``GraphInfraError``.
        """
        ...

    def observation_read_groups(
        self, stat_vars: list[str], entities: list[str], needs_dates: bool = False
    ) -> list[list[str]]:
        """Split ``stat_vars``, in order, into the groups an ``observation_facets_batch``
        read of them at ``entities`` sends apart: one group where a single request names
        them all, and one per request where the deployment serving them reads by GET under
        a URL budget. A caller that may stop reading early reads one group at a time.
        Grouping is local.
        """
        ...

    def child_dcids(self, parent_dcid: str) -> list[str]:
        """Return distinct dcids pointing to the parent via ``<-isPartOf``.

        An absent parent returns ``[]``. Results follow first-occurrence order. Transport
        failures raise ``GraphInfraError``.
        """
        ...

    def enum_members(self, property_dcid: str) -> list[str]:
        """Return distinct members of the property's declared enum ranges in API order.

        Follow ``->rangeIncludes`` to enum classes, then ``<-typeOf`` to members. Return
        ``[]`` when no classes or members exist. Caller seeds can then drift from the live
        enum. Transport and HTTP failures raise ``GraphInfraError``.
        """
        ...

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        """Map each CurrencyUnit dcid to its ISO 4217 alpha-3 code.

        Follow ``<-typeOf`` to members, then read ``->iso4217AlphaCode``. Log and omit
        members with zero or multiple codes. Unit references reject them. No members is an
        error. Cache the first successful result for the process lifetime. Failed reads leave
        the cache untouched for retries. Transport and HTTP failures raise ``GraphInfraError``.
        One absolute ``deadline`` bounds every page. A read past it raises
        ``GraphDeadlineFailure``.
        """
        ...

    def entities_with_data(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        max_bytes: int | None = None,
    ) -> list[str]:
        """Return entities with data for any requested variable, as a union and presence check.

        This backs the options door without fetching observation values. In this deployment,
        ``entity.expression`` with an entity/variable-only select does not return any per-entity rows.
        adding facets collapses results to one aggregate key, while date/value selects pull
        full observation histories. Explicit ``entity.dcids`` with entity/variable fields gives one result per
        entity that has data.

        Read variables in fixed-size chunks using ``dfo_data_tools.datacommons.graph.client.GraphClient``'s
        ``entities_with_data_variable_chunk_size``.
        Derived populations can contain thousands of statistical variables, and ``/v2/observation`` has no
        row cap. An unchunked read can exceed the 32 MiB response cap. Stop when every entity
        has data for some variable, since the union cannot grow further.

        ``max_bytes`` applies independently to each chunk and raises ``GraphCapExceededError``
        while reading, before parsing. ``None`` leaves each chunk unbounded. Return entities
        in input order. Empty inputs return ``[]`` without a request. Transport and HTTP
        failures raise ``GraphInfraError``.
        """
        ...

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Return entities with data for each variable, without unioning variables.

        Use explicit ``entity.dcids`` and one ``entity``/``variable`` presence request. Caller
        variable lists are bounded, so this sends one POST for the full list. Missing response
        variables map to ``[]``. Results preserve entity input order. Empty inputs return
        ``{}`` without a request. Transport and HTTP failures raise ``GraphInfraError``.
        """
        ...
