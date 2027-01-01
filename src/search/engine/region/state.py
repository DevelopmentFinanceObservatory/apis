"""Per-call state shared by the Search resolve stages: request context fixed at construction and
pipeline state that accumulates as stages run.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import partial
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.binders.base import Binder, BindResult
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.source_code import SeriesCodeMembers, not_held
from dfo_apis.search.families.places.place import ConsultedPresence, read_default_presence
from dfo_apis.search.families.series.facts import read_name
from dfo_apis.search.families.shape import Pool, ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
    held_codes,
    query_members,
    shape_member_facts,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    identity_query,
    index_decides_membership,
    shape_query,
    shape_vocabulary,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    query_bound_values,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
)
from dfo_apis.search.models.outcomes import (
    NoDataDenominator,
    UnitAlternative,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import (
    Operation,
    ParsedQuantity,
)
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    Headline,
)
from dfo_apis.search.models.spec.options import (
    SlotOptions,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
    TraceDefaultReading,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    ProvenanceRef,
    Shape,
    Slot,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.models.terms.vocab import (
    CandidateBasis,
    EntryPath,
    FacetBasis,
    NoDataGate,
    NoDataReason,
)
from dfo_apis.search.reading.frame import Frame, door_frame
from dfo_apis.search.reading.interpretation import Interpretation, InterpretationSet
from dfo_apis.search.reading.matches.measure_verdict import Verdict
from dfo_apis.search.reading.matches.qualifier_lookup import (
    NamedMeasure,
    QualifierSpan,
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    QualifierMatch,
    QualifierReadings,
    QualifierTie,
    read_qualifiers,
)
from dfo_apis.search.reading.matches.quantity import (
    DenominatorKind,
    DenominatorRead,
    NamedDenominator,
    NamedNormalisation,
    QuantityRequirement,
    quantity_requirement,
    share_numerator_requirement,
    share_spans_variable,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_sets import GivingRole
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.reading.words.unit_text import BoundUnitRequest, RequestBasis
from dfo_apis.search.render.facts.departure_fact import DepartureFact, UndirectedReading
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved, Recall
from dfo_apis.search.retrieval.materialise.results import (
    FamilyTotalAbsent,
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import role_members_served
from dfo_apis.search.retrieval.materialise.standard_members import (
    BreakdownDecision,
    Keep,
    default_scope_members,
)
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_apis.search.retrieval.plans.read_plan import minimal_constraint_svs
from dfo_apis.search.retrieval.units.departures import (
    WarningKey,
    measure_not_applied,
    warning_key,
    window_gap_fact,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.scope.sources import SourceScope
from dfo_apis.search.scope.state import ScopeState
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import UnUnserved, unit_emptied_record
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import BroadReading, summable_axes
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.pack.pack import organisations_named
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.region.convertibility import UnitCoverage
from search.engine.region.currency_pair import CurrencyReading
from search.engine.region.materialise_step import Departed, family_total_absent_departures
from search.engine.region.observations.entities import open_role_axis
from search.engine.region.place_context import (
    PlaceContext,
    UnsettledPlace,
    default_scope_stat_vars,
    empty_place_context,
)
from search.engine.region.place_roles import (
    PlaceAssignment,
    PlaceRoleRefusal,
    place_order,
    place_texts,
)
from search.engine.region.place_set import PlaceSet
from search.engine.region.result import (
    AmbiguousEntity,
    FacetAxisFilter,
    RegionResult,
    RoleNotAdmittedEntity,
    source_code_refusal_result,
)
from search.engine.region.status_rule import CLOSED_AXES, OpenAxes, StatusPlan
from search.engine.region.whole_totals import newer_year_warnings, whole_total_warnings

if TYPE_CHECKING:
    # Deferred to break the runtime cycle through `definition_phases` and this module.
    from dfo_apis.search.reading.matches.exclusion_admission import LeftOut
    from dfo_apis.search.runtime.errors import RateGap
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from search.engine.region.alternate_guard import AlternateJudge

    # `candidates` imports this module.
    from search.engine.region.candidates import _Alternate, _Candidate

    # `phase_election` imports this module.
    from search.engine.region.phase_election import SettledShape

    # `phase_place_materialise` imports this module.
    from search.engine.region.phase_place_materialise import AlternatePlan

    # Shares the same runtime cycle, so this import is type-checking only.
    from search.engine.region.reading import ReadingDecision
    from search.engine.region.related_read import RelatedRead

    # `requirements` imports this module.
    from search.engine.region.requirements import Judgement

__all__ = [
    "EngineOptions",
    "MintedComposite",
    "ResolveState",
    "UnLeg",
    "raised_facts",
    "whole_totals_as_read",
]


# A served measure partition and its sibling partitions (`measure_families.observed_measure_family`).
type MeasureFamily = tuple[MeasurePartition | None, tuple[MeasurePartition, ...]]


@dataclass(frozen=True, slots=True, kw_only=True)
class BindingElsewhere:
    """The result of `_binding_elsewhere` beside every input it was built from, to tell when to
    rebuild.
    """

    shapes: tuple[ShapeDraft, ...]
    scope: SourceScope | None
    pinned_part_matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    operations: tuple[Operation, ...]
    found: list[ShapeDraft]


@dataclass(frozen=True, slots=True, kw_only=True)
class MintedComposite:
    """A definite answer minted as a composite. `read` is the table identity its rows were read for,
    which a resubmit reads too.
    """

    mint: CompositeMint
    read: BaseIdentity
    populations: Mapping[str, RolePopulation]


def whole_totals_as_read(
    spec: Spec, minted: MintedComposite | None, *, coverage: CoverageIndex
) -> list[Warning]:
    """Read over the identity the rows were read for, which for a minted composite is its table
    identity within its populations. The newer-year warning comes first.
    """
    if minted is None:
        identity = spec.definition.identity
        wholes = whole_total_warnings(spec, identity=identity, populations=None, coverage=coverage)
        return [*newer_year_warnings(spec), *wholes]
    return whole_total_warnings(
        spec, identity=minted.read, populations=minted.populations, coverage=coverage
    )


def raised_facts(departed: Iterable[Departed]) -> dict[WarningKey, DepartureFact]:
    return {warning_key(warning): fact for warning, fact in departed}


@dataclass(frozen=True, slots=True)
class AnswerMark:
    """A refused answer restores this mark, so it contributes no warning, departure fact or
    judgement.
    """

    warnings: tuple[Warning, ...]
    departure_facts: Mapping[WarningKey, DepartureFact]
    reelection_warning: Warning | None
    judgement: Judgement | None


@dataclass(frozen=True, slots=True, kw_only=True)
class EngineOptions:
    """Optional enrichments and clients. Defaults give the baseline answer."""

    # One graph call per slot.
    include_option_coverage: bool = False
    include_observations: bool = False
    materialise_graph: GraphReader | None = None
    materialise_sdmx: MaterialiseSdmxClient | None = None
    rate_cache: RateTableCache | None = None
    # Monotonic deadline for graph and SDMX reads. `None` means unbounded.
    deadline: float | None = None
    # Years a resubmit's preview reads, with members still elected under the identity's window. None
    # reads the plan's years.
    preview_years: frozenset[int] | None = None


def _elected_stat_vars(
    mat_result: Materialised | MaterialisedCandidates | NoDataDraft | UnsupportedDraft | None,
    shape_draft: ShapeDraft,
    *,
    allow_shape_draft_fallback: bool = False,
) -> list[GraphRef] | None:
    """Only role-incompatible terminals may fall back to the shape's confirmed members."""
    sv_dcids: list[str] | None = None
    if isinstance(mat_result, (Materialised, NoDataDraft)):
        sv_dcids = mat_result.sv_dcids
    if not sv_dcids:
        # The elected shape was already graph-confirmed, so it can use the fallback.
        materialise_role_refusal = (
            isinstance(mat_result, NoDataDraft) and mat_result.reason == "role_incompatible"
        )
        if (
            not allow_shape_draft_fallback
            or (mat_result is not None and not materialise_role_refusal)
            or not isinstance(shape_draft, ShapeDraft)
        ):
            return None
        sv_dcids = list(shape_draft.sv_arc_facts or ())
    return named_members(shape_draft, sv_dcids)


def named_members(shape_draft: ShapeDraft, sv_dcids: Sequence[str]) -> list[GraphRef] | None:
    """`sv_dcids` labelled by each one's `->name` arc, else its dcid. None for no member."""
    if not sv_dcids:
        return None
    arc_facts = shape_population_arcs(shape_draft)
    return [
        GraphRef(ref=dcid, label=read_name(arc_facts.get(dcid, {}), dcid) or dcid)
        for dcid in sv_dcids
    ]


def served_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[str]:
    """The `StatVar` members a Datasets mint serves for `shape` under `bindings` and `role_keys`."""
    if not is_role_bearing(shape):
        return default_scope_members(shape, list(bindings), role_keys.bound)
    return _served_members(
        shape, shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    )


def taker_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> tuple[str, ...]:
    """The `StatVar` members a default-scope presence read covers: those a mint serves.

    Members beyond them have a scope no decision reads. A reader that changes the bindings must top
    the presence up (`presence_covering`). An index-sourced shape is refused. For a catalogue family
    this reads the whole population, so call it off the event loop.
    """
    if shape.walk_seeds is None:
        default_scope_stat_vars([shape])
    return tuple(served_stat_vars(shape, bindings, role_keys))


def definition_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[str]:
    """A resubmit reads presence once, so where the shape stands for members past its recall this
    also covers the shape's members, and with them anything unbinding can leave.
    """
    recalled = default_scope_stat_vars([shape]) if shape.walk_seeds is None else []
    past_recall = shape.held_family is not None or shape.walk_seeds is not None
    served = served_stat_vars(shape, bindings, role_keys) if past_recall else []
    return list(dict.fromkeys([*served, *recalled]))


def presence_covering(
    presence: ConsultedPresence,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: RoleKeys,
    *,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    deadline: float | None,
) -> ConsultedPresence:
    """`presence` topped up with the members a resolve under `bindings` reads that it lacks. Raises
    what the presence read raises.
    """
    missing = [sv for sv in taker_stat_vars(shape, bindings, role_keys) if presence.lacks(sv)]
    if not missing:
        return presence
    return read_default_presence(
        graph=graph,
        sdmx=sdmx,
        stat_vars=missing,
        consulted=missing,
        known=presence,
        deadline=deadline,
    )


def identity_served_stat_vars(identity: BaseIdentity, shape: ShapeDraft) -> list[str]:
    """The `StatVar` members a Datasets mint serves for a resubmitted `identity`. `shape` must have
    its members exactly (`ShapeDraft.sv_arc_facts_complete`).
    """
    if index_decides_membership(identity):
        shape = replace(shape, sv_arc_facts_complete=False)
    return _served_members(shape, identity_query(identity))


def _served_members(shape: ShapeDraft, query: FamilyQuery) -> list[str]:
    """The members a Datasets mint serves for `shape` under `query`: antichain-minimal rows, except
    for role-bearing shapes.
    """
    read = query_members if shape.held_family is not None else shape_member_facts
    member_facts, index_sourced = read(shape, query)
    if is_role_bearing(shape) and not index_sourced:
        return role_members_served(
            member_facts, query_bound_values(query), query.role_keys, query.open_role_keys
        )
    return minimal_constraint_svs(
        list(member_facts), {sv: member.read_constraints() for sv, member in member_facts.items()}
    )


AlternateUnevaluatedReason = Literal["no_capacity", "upstream_error", "timed_out"]


def qualifier_dropped_warning(phrase: str) -> Warning:
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=f'The requested qualifier "{phrase}" was not applied.',
    )


@dataclass(frozen=True)
class CodeRule:
    """Met when the bindings bind one of `codes` or a descendant on `property_dcid`; unmet when the
    shape has the property and binds none; outside a shape lacking it.

    With `excluded` (the run of words naming codes to leave out) it reads the other way: met only
    when the property is bound and no value of it is one of them or lies under one.
    """

    property_dcid: str
    codes: tuple[str, ...]
    excluded: str | None = None


@dataclass(frozen=True)
class ValueRule:
    """The values a run of the request's words names by graph label. A shape declaring a system in
    `code_systems` leaves the words to its code readers.
    """

    values: frozenset[tuple[str, str]]
    code_systems: frozenset[str] = frozenset()
    # The set of two or more values the bind drafted `values` in, which an answer applies by
    # membership. Empty for a value drafted alone.
    drafted_set: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class MeasureRule:
    """A named measure value the elected shape lacks. A value binding repair binds later can meet
    it; otherwise it is judged as `code`.
    """

    match: QualifierMatch
    code: CodeRule


# "tie": a model tie left unresolved. "stray": drafted on a slot the elected reading lacks.
# "unheld": a value a candidate's shape cannot include.
type RequirementOrigin = Literal[
    "tie",
    "bind",
    "value",
    "stray",
    "set_value",
    "unbinding",
    "posted",
    "exclusion",
    "unheld",
]

# `"unbound"` is unmet on every answer. `None` is judged on none.
type RequirementRule = CodeRule | MeasureRule | ValueRule | Literal["unbound"] | None


@dataclass(frozen=True)
class Requirement:
    """A term the request names that every final answer is judged against, recorded once. Nothing
    departs until the final judgement.

    `departure` is None when it names nothing. `alone` discloses this phrase without the others
    sharing the departure. `generic` names no phrase in particular. `refuses` is False for a value
    only the bind model read.
    """

    term: ResolvedQualifier
    origin: RequirementOrigin
    rule: RequirementRule = None
    departure: Departed | None = None
    alone: Departed | None = None
    generic: Departed | None = None
    refuses: bool = True

    @property
    def phrase(self) -> str:
        return normalize(self.term.text)


@dataclass(frozen=True, slots=True)
class PartExclusions:
    stretches: tuple[LeftOut, ...] = ()
    requirements: tuple[Requirement, ...] = ()


def exclusion_requirements(
    per_part: Sequence[Sequence[LeftOut]], *, variables: Sequence[str]
) -> list[tuple[Requirement, ...]]:
    """One tuple of requirements per part, judging whether its answer leaves out what each excluding
    stretch ("not net") names.

    Only properties whose values partition (a measure axis or a `summable` code system) are judged,
    since binding another value elsewhere says nothing of the excluded one. A phrase is judged only
    when every word of what it leaves out names a code. One naming an organisation is not, as "WFP"
    also names a purpose whose exclusion would keep WFP's money. These have no departure: the door
    discloses the phrase unless every answer leaves out every run.
    """
    if not any(per_part):
        return [() for _ in per_part]
    index, measure_index = get_index(), get_measure_index()
    shape_axes = {axis.axis for axis in measure_index.axes if axis.kind == "shape"}
    partitioned = summable_axes(index.declarations) | {axis.axis for axis in measure_index.axes}
    read: dict[LeftOut, dict[str, list[QualifierMatch]] | None] = {}

    def words(text: str) -> set[str]:
        return {token.text.casefold() for token in word_tokens(text)}

    def runs_of(exclusion: LeftOut) -> dict[str, list[QualifierMatch]] | None:
        if exclusion not in read:
            matches, ties = read_qualifiers(exclusion.shown, index, measure_index)
            runs: dict[str, list[QualifierMatch]] = {}
            for match in matches:
                runs.setdefault(match.phrase, []).append(match)
            for tie in ties:
                runs.setdefault(tie.phrase, []).extend(tie.rows)
            things = words(" ".join(exclusion.things)) - FUNCTION_WORDS
            judged = (
                bool(things)
                and things <= set().union(*map(words, runs))
                and not any(map(organisations_named, exclusion.things))
            )
            read[exclusion] = runs if judged else None
        return read[exclusion]

    def requirement(phrase: str, run: str, prop: str, held: list[QualifierMatch]) -> Requirement:
        code = CodeRule(
            property_dcid=prop, codes=tuple(row.code_dcid for row in held), excluded=run
        )
        return Requirement(
            term=ResolvedQualifier(
                text=phrase,
                named=[GraphRef(ref=row.code_dcid, label=row.label) for row in held],
                slot=prop,
                disposition="unbound",
            ),
            origin="exclusion",
            rule=MeasureRule(match=held[0], code=code) if prop in shape_axes else code,
        )

    out: list[tuple[Requirement, ...]] = []
    for exclusions, variable in zip(per_part, variables, strict=True):
        asked = words(variable)
        requirements: list[Requirement] = []
        for exclusion in exclusions:
            runs = runs_of(exclusion)
            if runs is None:
                continue
            left_out = {run: rows for run, rows in runs.items() if not words(run) <= asked}
            if not all(
                any(row.code_system in partitioned for row in rows) for rows in left_out.values()
            ):
                continue
            for run, rows in left_out.items():
                by_property: dict[str, list[QualifierMatch]] = {}
                for row in rows:
                    if row.code_system not in partitioned:
                        continue
                    # A shape axis judges each value apart, as one positive measure term does.
                    key = (
                        f"{row.code_system}:{row.code_dcid}"
                        if row.code_system in shape_axes
                        else row.code_system
                    )
                    by_property.setdefault(key, []).append(row)
                requirements += [
                    requirement(exclusion.phrase, run, held[0].code_system, held)
                    for held in by_property.values()
                ]
        out.append(tuple(requirements))
    return out


def code_requirement(
    *,
    property_dcid: str,
    codes: tuple[str, ...],
    asked: str | None,
    named: Sequence[GraphRef],
    departure: Departed | None,
    origin: RequirementOrigin,
    alone: Departed | None = None,
    generic: Departed | None = None,
    refuses: bool = True,
) -> Requirement:
    if asked is None:
        term = ResolvedQualifier(
            text=" and ".join(codes),
            named=[GraphRef(ref=code, label=code) for code in codes],
            slot=property_dcid,
            disposition="unbound",
        )
    else:
        term = ResolvedQualifier(
            text=asked, named=list(named), slot=property_dcid, disposition="unbound"
        )
    return Requirement(
        term=term,
        origin=origin,
        rule=CodeRule(property_dcid=property_dcid, codes=codes),
        departure=departure,
        alone=alone,
        generic=generic,
        refuses=refuses,
    )


def unapplied_departure(phrase: str, *, asked: str, property_dcid: str | None) -> Departed:
    return (
        qualifier_dropped_warning(phrase),
        measure_not_applied(asked=asked, property_dcid=property_dcid),
    )


def unjudged_requirement(
    phrase: str, *, asked: str, property_dcid: str | None, origin: RequirementOrigin
) -> Requirement:
    return Requirement(
        term=ResolvedQualifier(text=asked, named=[], disposition="unbound"),
        origin=origin,
        departure=unapplied_departure(phrase, asked=asked, property_dcid=property_dcid),
    )


def with_requirement(
    requirements: tuple[Requirement, ...], requirement: Requirement
) -> tuple[Requirement, ...]:
    """A phase run again over the same state records the same requirement again, so add once."""
    return requirements if requirement in requirements else (*requirements, requirement)


def for_shape[T](
    by_vocabulary: Mapping[frozenset[str], tuple[T, ...]], shape: ShapeDraft
) -> tuple[T, ...]:
    return by_vocabulary.get(shape_vocabulary(shape), ())


def merge_lists[T](lists: Iterable[Iterable[T]]) -> tuple[T, ...]:
    """The union in first-seen order, each item as often as the list repeating it most, so matches
    common to two vocabularies read once.
    """
    merged: list[T] = []
    for items in lists:
        seen: dict[T, int] = {}
        for item in items:
            seen[item] = seen.get(item, 0) + 1
            if seen[item] > merged.count(item):
                merged.append(item)
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class UnPool:
    """What the UN leg gives. Its `unserved` and `lost` reads join the part's records only when the
    pool reaches a menu. `refused` means the same words would fail again.
    """

    shapes: list[ShapeDraft]
    missed: str | None = None
    refused: bool = False
    unserved: UnUnserved = field(default_factory=UnUnserved)
    lost: DegradedReads = field(default_factory=DegradedReads)


@dataclass(frozen=True, slots=True)
class UnLeg:
    """The UN leg as one task beside our pass, and when the wait for it ends."""

    task: asyncio.Task[UnPool]
    ends: float


@dataclass(slots=True)
class CountriesListings:
    """Earth's countries listings a pass started, shared across forks so it lists once.
    `on_alternates_pool` is the alternates' wait, which `on_loop` wraps.
    """

    on_loop: asyncio.Future[ConsultedPresence] | None = None
    on_alternates_pool: Future[ConsultedPresence] | None = None


@dataclass(frozen=True, slots=True)
class SlotDefaultDisclosure:
    """What one fired default states."""

    warnings: tuple[Warning, ...] = ()
    phrases: frozenset[str] = frozenset()
    reading: BroadReading | None = None
    fired_on_word: bool = False


# Shared by reference across forks: clients, caches, pools, read memos and the pre-election
# snapshot.
_SHARED_ON_FORK = frozenset(
    {
        "admission",
        "binder",
        "binding_elsewhere",
        "countries_listings",
        "coverage",
        "graph",
        "llm",
        "materialise_graph",
        "materialise_sdmx",
        "pre_election",
        "alternate_settles_entry",
        "rate_cache",
        "request_catalogue",
        "resolver",
        "role_class_walks",
        "sdmx",
        "shape_held_codes",
    }
)

# Memos of reads built from the state, which a fork starts empty.
_EMPTIED_ON_FORK = frozenset({"alternate_judges"})

# `timing` already includes the fork's phases, and `replayed_index` pins only the fork's election.
_KEPT_ON_ADOPT = frozenset({"timing", "replayed_index"})

# Taken from an adopted fork: its pre-election snapshot and the entry its settle memo is keyed to.
_TAKEN_ON_ADOPT = frozenset({"pre_election", "alternate_settles_entry"})

# Shared by reference since no reader mutates them. A `ConsultedPresence` top-up replaces it.
_IMMUTABLE_TYPES: tuple[type, ...] = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    Enum,
    type,
    frozenset,
    FunctionType,
    BuiltinFunctionType,
    MethodType,
    partial,
    ConsultedPresence,
    BaseException,
)

# One pending read serves the pass and every fork awaiting it.
_PENDING_TYPES: tuple[type, ...] = (Future, asyncio.Future)


def _forked(value: object, memo: dict[int, object], where: str) -> object:
    """Fork a value. `memo` keeps one copy of an object two fields share. An unclassified type
    raises `TypeError`, so a new one fails loudly.
    """
    if isinstance(value, _IMMUTABLE_TYPES + _PENDING_TYPES):
        return value
    if (copied := memo.get(id(value))) is not None:
        return copied
    if isinstance(value, tuple):
        items = [_forked(item, memo, where) for item in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        forked: object = (
            type(value)(*items)  # ty: ignore[invalid-argument-type]  # a named tuple's fields
            if hasattr(value, "_fields")
            else tuple(items)
        )
    elif isinstance(value, list):
        forked = [_forked(item, memo, f"{where}[]") for item in value]
    elif isinstance(value, dict):
        mapping = cast(dict[object, object], copy.copy(value))
        for key, item in value.items():
            mapping[key] = _forked(item, memo, f"{where}[]")
        forked = mapping
    elif isinstance(value, set):
        forked = set(value)
    elif isinstance(value, BaseModel):
        if value.model_config.get("frozen"):
            return value
        forked = value.model_copy(
            update={
                name: _forked(getattr(value, name), memo, f"{where}.{name}")
                for name in type(value).model_fields
            }
        )
    elif is_dataclass(value):
        if type(value).__dataclass_params__.frozen:  # ty: ignore[missing-attribute]
            return value
        forked = copy.copy(value)
        for item in fields(value):
            setattr(
                forked, item.name, _forked(getattr(value, item.name), memo, f"{where}.{item.name}")
            )
    else:
        raise TypeError(
            f"ResolveState.fork cannot copy {where}: {type(value).__qualname__} is neither "
            "immutable, a pending read, a container, a dataclass nor a pydantic model; "
            "name its field in _SHARED_ON_FORK or teach _forked the type"
        )
    memo[id(value)] = forked
    return forked


@dataclass(slots=True, kw_only=True)
class ResolveState:
    """Per-variable state for the stages of `resolve_variable`: request context, never reassigned,
    then state the stages evolve.
    """

    # --- (a) request context -------------------------------------------------
    identity_version: IdentityVersion
    variable: str
    entities: list[str]
    date_request: DateRequest | None
    detect_query: str
    # Checks the directions the door states against the query's wording, and never supplies one.
    role_query: str
    # A self-flow can list both axes. An absent name uses the default handling.
    entity_roles: dict[str, list[DoorRole]] = field(default_factory=dict)
    # Entity names requested as a breakdown by member.
    member_entities: frozenset[str] = frozenset()
    # Names the door states are read whole. A name in neither set is read as the resolver reads its
    # words.
    whole_entities: frozenset[str] = frozenset()
    # Shared across every variable leg, followed on the raw-text door by this leg's operation
    # phrases.
    dropped_qualifier_phrases: list[str] = field(default_factory=list)
    # This leg's admitted operations.
    operations: tuple[Operation, ...] = ()
    # The filter that cut sources, codes and scope phrases from `variable`. Apply the same one to
    # the `share_of` phrase, which quotes the part's words.
    measure_words: Callable[[str], str] = str
    open_axes: frozenset[RoleAxis] = frozenset()
    # Set only for a single-variable raw-text request, where query phrases have one owner.
    query_text: str | None = None
    # What the bind reads when there is no `query_text`; `role_query` if None.
    bind_query: str | None = None
    # Stretches of `query_text` no field of the reader's reading claims. Their measure values are
    # read as the variable's are.
    unclaimed: tuple[str, ...] = ()
    # Spans address each phrase, not `variable`.
    qualifiers: tuple[CodedQualifier, ...] | None = None
    pac: bool
    graph: EngineGraphClient
    resolver: EntityResolver
    admission: Admission
    llm: SupportsLLM
    binder: Binder = field(default_factory=GeminiBinder)
    sdmx: EngineSdmxClient
    deadline: float | None
    pre_resolved: dict[str, Resolution] | None
    # Raw-text door only.
    entity_surfaces: dict[str, str] = field(default_factory=dict)
    entity_words: dict[str, str] = field(default_factory=dict)
    # Ranges of the variable naming a party by an alias ("US" in "total US ODA"). Coverage and the
    # candidate menu count them as read. The model still reads the phrase unchanged.
    party_alias_spans: tuple[tuple[int, int], ...] = ()
    variable_index: int
    # The words naming tables when the text names sources alone, so parts may answer as a catalogue;
    # "" where it covers none, None on other text.
    sources_alone: str | None = None
    # None reads as a plain amount or count.
    posted_quantity: ParsedQuantity | None = None
    givers_alone: GivingRole | None = None
    # Recorded when the shape is installed, so a later rewrite of `shape_draft` leaves it as
    # settled.
    settled_measure_unnamed: bool = False
    include_option_coverage: bool
    include_observations: bool
    unit_text: str | None
    # Data that cannot convert answers unconverted, with the phrase departing.
    unit_text_best_effort: bool = False
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None = None
    # Shared by passes and alternates. None without a member graph.
    role_class_walks: RoleClassWalks | None = None
    # One snapshot for materialisation, units and observations, so they cannot read inconsistent
    # coverage.
    coverage: CoverageSnapshot
    door: EntryPath = "parsed"
    pool: Pool = "ours"

    frame: Frame = field(init=False)

    # --- (b) evolving pipeline state ------------------------------------------
    timing: dict[str, int]
    scope_selection: ScopeState = field(default_factory=ScopeState)
    # Set beside `mat_result`; the answer's scope is built from it. A stand-in's read replaces it.
    # None where no total has a bilateral source.
    reading: ReadingDecision | None = None
    # Set once the answer's check returns a decision.
    minted: MintedComposite | None = None
    # Shared list: mutations affect every stage.
    warnings: list[Warning]
    # Keep a fact only if its warning reaches the final part.
    departure_facts: dict[WarningKey, DepartureFact] = field(default_factory=dict)
    # By `spec_id`: grounded Specs whose single `StatVar` is not its family's total.
    family_total_absent: dict[str, FamilyTotalAbsent] = field(default_factory=dict)
    var_usage: dict | None = None
    # None when no walk settled the members.
    walked: WalkedMembers | None = None
    # Keeps a place-less `no_matching_slice` on the single-shape path, which can attach its required
    # `flagged_match`.
    force_single_shape_path: bool = False
    bound_unit_outcome: BoundUnitRequest | None = None
    unit_facet_filter: dict[str, FacetAxisFilter] | None = None
    # Used only when `bound_unit_outcome` is set.
    unit_request: IdentityUnitRequest | None = None
    # Pinned by the part's publisher code. The identity includes it and every read preserves it,
    # unconverted.
    code_unit: IdentityFacetBinding | None = None
    # The twin cluster currency the elected read aligned to, which the identity binds.
    cluster_currency: str | None = None
    bound_facet_axes: dict[str, FacetBasis] = field(default_factory=dict)
    unit_request_basis: dict[str, RequestBasis] | None = None
    # The leg asked for the series' declared unit, which its request then leaves out.
    unit_as_declared: bool = False
    # Reused by later reads to avoid repeating the graph and SDMX lookup.
    unit_elected_selections: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None
    rcl: Recall | None = None
    # Set only for an exchange rate part.
    currency_reading: CurrencyReading | None = None
    # Country dcids before expansion, which `derive_shapes` uses.
    recall_only_place_dcids: list[str] | None = None
    # Resolved places by the request's text: groups first, then places and regions. A missing name
    # did not resolve.
    place_sets: dict[str, PlaceSet] = field(default_factory=dict)
    # Place sets of parties the part's words name, by party dcid.
    party_sets: dict[str, PlaceSet] = field(default_factory=dict)
    # Set on the fallback reading where the party reading binds no party, and on every UN pass.
    party_words_off: bool = False
    # Place sets of whole totals the part can bind, by dcid.
    whole_sets: dict[str, PlaceSet] = field(default_factory=dict)
    # Texts naming a whole population, which have no place set: their parties bind as named parties.
    whole_named: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Those asked member by member: no total is named and the side is in `open_axes`.
    whole_listed: dict[str, RoleAxis] = field(default_factory=dict)
    whole_listed_parties: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Directed to the side other than their parties', which refuses the part `role_incompatible`
    # before any shape is derived.
    whole_misdirected: tuple[str, ...] = ()
    shape_t0: int = 0
    # All confirmed shapes, before eligibility and ranking.
    shapes_found: list[ShapeDraft] = field(default_factory=list)
    role_bearing_outranks: bool = False
    # Includes the quantity read's stated form when no phrase named one.
    quantity_requirement: QuantityRequirement = field(init=False)
    # The variable names a share and its whole, so the leg reads as the numerator and the quantity
    # read's share, rate and base are ignored.
    share_spans_variable: bool = field(init=False)
    denominator_reads: dict[str, DenominatorRead] = field(default_factory=dict)
    # Stored so a failed read fails the part only once a form or denominator is named.
    denominator_read_failure: GraphInfraError | None = None
    denominator_kinds: dict[str, DenominatorKind] = field(default_factory=dict)
    # Recorded on the trace as model-stated.
    stated_form: NamedNormalisation | None = None
    named_denominator: NamedDenominator | None = None
    declared_names: tuple[NamedMeasure, ...] = ()
    # Measure nouns outside places and the quoted base, which admissibility rule 4 judges.
    named_measures: tuple[NamedMeasure, ...] = ()
    measure_verdicts: dict[str, list[Verdict]] = field(default_factory=dict)
    eligible_shapes: list[ShapeDraft] = field(default_factory=list)
    # Uncut, in rank order. Only tests and diagnostics read it after its phase.
    ranked_shapes: list[ShapeDraft] = field(default_factory=list)
    # The seated bind menu; `chosen_shape_index` indexes it.
    capped_shapes: list[ShapeDraft] = field(default_factory=list)
    # Not read by the binder; they join only the house policies' pool.
    basis_siblings: list[ShapeDraft] = field(default_factory=list)
    # `capped_shapes` indices from here on are shapes the binder read no word on.
    bind_menu_size: int | None = None
    interpretations: InterpretationSet = field(default_factory=InterpretationSet)
    # A refused reading standing in so the refusal can flag it; the part refuses before materialise.
    declined: Interpretation | None = None
    # One list per vocabulary among eligible shapes, computed once before measure collapse.
    query_qualifier_matches: dict[frozenset[str], tuple[QualifierMatch, ...]] = field(
        default_factory=dict
    )
    pinned_part_matches: dict[frozenset[str], tuple[QualifierMatch, ...]] = field(
        default_factory=dict
    )
    # Raw `query_text` is excluded: span recognition accepts ambiguous terms admission rejects,
    # which would refuse falsely.
    variable_spans_by_vocabulary: dict[frozenset[str], tuple[QualifierSpan, ...]] = field(
        default_factory=dict
    )
    variable_spans_in_every_system: tuple[QualifierSpan, ...] = ()
    # Excludes dropped-only phrases, whose warnings raw-text entry owns.
    variable_matched_qualifier_phrases: frozenset[str] = frozenset()
    scope: SourceScope | None = None
    # Before narrowing to `scope`, so a composite's component reads bind their pin alone.
    request_catalogue: Catalogue | None = None
    source_code: SeriesCodeMembers | None = None
    # The part skips the quantity read and may bind on its publisher code alone.
    code_pinned: bool = False
    # The part refuses naming its sources only when set.
    scope_removed_readings: bool = False
    # An exclusion-only part refused on its exclusion: our catalogue has the measure, so the UN gap
    # pass does not run.
    scope_settled: bool = False
    # None on the UN pass and where the scope allows no UN provenance.
    un_leg: UnLeg | None = None
    # Set when our pass took the UN pool under `SEARCH_UN_ON_FIRST_MENU`.
    un_pool: UnPool | None = None
    # Binds each answer's identity to the provenances the scope admits.
    pin_scope: SourceScope | None = None
    # One list per vocabulary.
    query_qualifier_ties: dict[frozenset[str], tuple[QualifierTie, ...]] = field(
        default_factory=dict
    )
    # Each is admitted only against a shape that includes it alone.
    query_qualifier_readings: tuple[QualifierReadings, ...] = ()
    # The shape is stored beside its reading so its id stays valid for the whole resolve.
    shape_held_codes: dict[int, tuple[ShapeDraft, Callable[[QualifierMatch], bool]]] = field(
        default_factory=dict, repr=False
    )
    binding_elsewhere: BindingElsewhere | None = field(default=None, repr=False)
    # Stands down the default-reading collapse and the guard's default operation.
    unread_price_basis: bool = False
    default_reading: TraceDefaultReading | None = None
    admitted_ties: tuple[QualifierTie, ...] = ()
    elected_tie_phrases: frozenset[str] = frozenset()
    measure_query_matches: tuple[QualifierMatch, ...] = ()
    # Warned only when this region owns the phrase.
    measure_qualifier_conflict_phrases: frozenset[str] = frozenset()
    # Count as admitted even when the measure axis is not a slot key.
    satisfied_measure_phrases: frozenset[str] = frozenset()
    # Validated `requested_all` phrases, which suppress the entry warning.
    applied_dropped_qualifier_phrases: frozenset[str] = frozenset()
    admitted_qualifiers: tuple[QualifierMatch, ...] = ()
    menu_choices: tuple[QualifierMatch, ...] = ()
    # Bind assigns this before any read.
    bind_result: _UniversalBindOutput = field(default=cast(_UniversalBindOutput, None))
    # Drafts before any grounding, which each alternate grounds on its shape.
    reply_drafts: tuple[SlotBindingDraft, ...] = ()
    stray_drafts: tuple[SlotBindingDraft, ...] = ()
    # The binder's reply before `split_stray_bindings`.
    bind_decision: BindResult | None = None
    shape_draft: ShapeDraft = field(default=cast(ShapeDraft, None))
    # Parallel to `capped_shapes`, empty when the part names no place.
    menu_availability: list[bool | None] = field(default_factory=list)
    # Every reader of which menu reading is P uses this; `bind_result.chosen_shape_index` stays the
    # model's answer. -1 before election.
    elected_index: int = -1
    bindings: list[SlotBindingDraft] = field(default_factory=list)
    # Values drafted on slots the elected shape lacks. Those only the model read depart instead of
    # refusing.
    stray_requirements: tuple[Requirement, ...] = ()
    # A `Narrow` decision narrows the elected shape's slot keys.
    breakdown: BreakdownDecision = field(default_factory=Keep)
    # The shape with every slot key.
    breakdown_shape: ShapeDraft | None = None
    # Added to `inapplicable_slots`, as they are absent from the slot keys.
    measure_dropped_axes: tuple[str, ...] = ()
    # The materialised rows elect the served partition independently.
    measure_elected_partition: MeasurePartition | None = None
    # None until grounding starts.
    measure_family: MeasureFamily | None = None
    related_read: RelatedRead | None = None
    # Includes replaced reads, all of which the pass waits for.
    related_reads: list[RelatedRead] = field(default_factory=list)
    text_recognized_properties: frozenset[str] = frozenset()
    # A subset of `text_recognized_properties`, marked `declared_grouping`.
    grouped_properties: frozenset[str] = frozenset()
    measure_elected_properties: frozenset[str] = frozenset()
    defaulted_properties: frozenset[str] = frozenset()
    slot_defaults: dict[str, SlotDefaultDisclosure] = field(default_factory=dict)
    query_qualifiers: list[ResolvedQualifier] = field(default_factory=list)
    # Terms that would refuse under `qualifier_coverage="log"`, logged when the pass ends.
    would_refuse: tuple[ResolvedQualifier, ...] = ()
    headline_providers: tuple[str, ...] = ()
    headline_phrases: frozenset[str] = frozenset()
    word_verdicts: tuple[tuple[str, str], ...] = ()
    # Rating of each word the rule leaves unrated; below `stated_word_bar` reads as unread.
    stated_word_ratings: Mapping[str, float] = field(default_factory=dict)
    # Coverage is judged once.
    coverage_judged: bool = False
    requirements: tuple[Requirement, ...] = ()
    # Already blanked from every text the part reads.
    exclusions: tuple[LeftOut, ...] = ()
    # None until a final answer is judged.
    judgement: Judgement | None = None
    # Their text cannot replace graph labels.
    pinned_entity_dcids: frozenset[str] = frozenset()
    # Place sets a read decides stay at their members until the elected shape is read.
    place: PlaceContext = field(default_factory=empty_place_context)
    # A part refused before then binds none of its places.
    places_bound: bool = False
    unsettled_place: UnsettledPlace | None = None
    node_admissions: dict[tuple[str, str], bool] = field(default_factory=dict)
    # None until a shape needs one.
    default_presence: ConsultedPresence | None = None
    # Taken with a whole total only where the installed bindings have data for it.
    query_place_roles: PlaceAssignment | PlaceRoleRefusal | None = None
    # Taken before the role-class election narrows the shape; alternates read it.
    elected_place_roles: PlaceAssignment | None = None
    alternate_place_roles: dict[int, PlaceAssignment] = field(default_factory=dict)
    unbindable_alternates: dict[int, str] = field(default_factory=dict)
    # Planned when alternates' places bind and again once the elected read settles.
    status_plan: StatusPlan = field(default_factory=StatusPlan)
    # Every axis is closed until the first plan.
    open_measure_axes: OpenAxes = field(default=CLOSED_AXES)
    offer_bases: dict[int, CandidateBasis] = field(default_factory=dict)
    # The other direction of an undirected place, offered when both contain data.
    direction_rivals: dict[int, PlaceAssignment] = field(default_factory=dict)
    undirected: UndirectedReading | None = None
    # Also has exchange rate copies for other named currencies.
    breakdown_rivals: dict[int, list[SlotBindingDraft]] = field(default_factory=dict)
    breakdown_truncated: bool = False
    inferred_facts: list[DepartureFact] = field(default_factory=list)
    # The input every menu shape's settling reads, so no install reaches it. Nothing writes to it.
    pre_election: ResolveState | None = field(default=None, repr=False)
    # Confirmed absences on a stand-in's fork, neither judged nor read again.
    read_empty: frozenset[int] = frozenset()
    # Elected outright, with no rank tie-break.
    replayed_index: int | None = None
    # Tried in order: equivalent readings, then measurement-qualifier siblings.
    reelection_siblings: list[int] = field(default_factory=list)
    # Its `elected` is the stand-in's draft label until a Spec is built.
    reelection_warning: Warning | None = None
    alternates_presence: Future[ConsultedPresence] | None = None
    # One untaken at the end of the pass is cancelled.
    countries_listing: asyncio.Future[ConsultedPresence] | None = None
    countries_listings: CountriesListings = field(default_factory=CountriesListings)
    # Never queued: not started while that pool is busy.
    alternates_listing: Future[ConsultedPresence] | None = None
    # Keyed by alternate, members, role keys and bindings. Queued walks are cancelled when the pass
    # ends.
    alternate_walks: dict[tuple[object, ...], Future[_Alternate | None]] = field(
        default_factory=dict
    )
    # Each alternate's settled bindings, read from `pre_election` only and stored with the place
    # assignment used, so a changed assignment settles again. Emptied when the election entry
    # changes.
    alternate_settles: dict[int, tuple[PlaceAssignment | None, SettledShape]] = field(
        default_factory=dict
    )
    alternate_settles_entry: ResolveState | None = field(default=None, repr=False)
    # Cleared with `alternate_settles`.
    alternate_plans: dict[int, AlternatePlan] = field(default_factory=dict)
    alternate_judges: list[AlternateJudge] = field(default_factory=list)
    # After one failure the pass tries no other optional presence read.
    alternates_presence_failure: AlternateUnevaluatedReason | None = None
    alternates_may_answer_later: bool = False
    unevaluated_alternates: dict[int, AlternateUnevaluatedReason] = field(default_factory=dict)
    # Each entry stores its shape, so no other shape takes its id while the state lives.
    taker_stat_vars: dict[
        tuple[int, tuple[str, ...], RoleKeys], tuple[ShapeDraft, tuple[str, ...]]
    ] = field(default_factory=dict)
    # Materialised once; candidate admission takes them from here.
    sibling_candidates: dict[int, _Candidate] = field(default_factory=dict)
    mat_result: Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft | None = None
    # The elected shape does not serve the quantity but an alternate does; it answers nothing alone.
    quantity_refusal: (
        Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft | None
    ) = None
    elected_has_data: bool = False
    elected_coverage: Coverage = field(default=cast(Coverage, None))
    elected_headline: Headline | None = None
    elected_plan: ReadPlan | None = None
    # The plan, coverage and headline above already leave out the rows it omits.
    unit_coverage: UnitCoverage = field(default_factory=UnitCoverage)
    # None when the gate is never reached.
    unit_gate_plan: ReadPlan | None = None
    # Holds what `label_reader` reads, not this state, to avoid a self-reference.
    opposite_labels: Callable[[Sequence[str]], Sequence[str]] | None = None
    slots: list[Slot] = field(default_factory=list)
    source_refs: list[ProvenanceRef] = field(default_factory=list)
    answer_facets: dict[str, ResolvedFacet] = field(default_factory=dict)
    slot_options: list[SlotOptions] = field(default_factory=list)
    inapplicable_slots: list[str] = field(default_factory=list)
    unresolved_slots: list[str] = field(default_factory=list)
    # Built after answer.
    shape_model: Shape = field(default=cast(Shape, None))
    stat_vars: list[StatVar] = field(default_factory=list)
    entity_objects: list[Entity] = field(default_factory=list)
    # None leaves them to the Spec's build.
    scope_names: tuple[dict[str, str], dict[str, str]] | None = None
    identity_entities: list[Entity] = field(default_factory=list)

    def __post_init__(self) -> None:
        qualifier_phrases = [coded.phrase for coded in self.qualifiers or ()]
        self.share_spans_variable = share_spans_variable(
            self.variable,
            [
                op.model_copy(update={"phrase": self.measure_words(op.phrase)})
                for op in self.operations
            ],
        )
        self.quantity_requirement = (
            share_numerator_requirement(self.variable, qualifier_phrases)
            if self.share_spans_variable
            else quantity_requirement([self.variable, *qualifier_phrases])
        )
        self.state_frame()

    def state_frame(self) -> None:
        self.frame = door_frame(
            door=self.door,
            variable=self.variable,
            entities=self.entities,
            entity_roles=self.entity_roles,
            member_entities=self.member_entities,
            pins={
                name: resolution.entity.dcid
                for name, resolution in (self.pre_resolved or {}).items()
                if isinstance(resolution, PinnedResolved)
            },
            date_request=self.date_request,
            unit_text=self.unit_text,
            scope=self.scope,
            operations=self.operations,
            open_axes=self.open_axes,
        )

    @property
    def excluded_sources(self) -> frozenset[str]:
        """A pass under another scope keeps them."""
        return frozenset() if self.scope is None else self.scope.excluded

    @property
    def undirected_axis(self) -> RoleAxis | None:
        return self.undirected.axis if self.undirected is not None else None

    @property
    def slot_default_phrases(self) -> frozenset[str]:
        """The part's `slot_defaulted` warning replaces these phrases' entry warning."""
        return frozenset().union(*(default.phrases for default in self.slot_defaults.values()))

    def question_named_properties(self) -> frozenset[str]:
        """The properties whose binding the question named. Sole options, measure elections, pins
        and defaults the question did not word are the engine's.
        """
        excluded = {
            requirement.rule.property_dcid
            for requirement in self.requirements
            if requirement.origin == "exclusion"
            and isinstance(requirement.rule, CodeRule)
            and requirement.rule.excluded is None
        }
        named: set[str] = set()
        for binding in self.bindings:
            prop = binding.property_dcid
            if prop is None or binding.kind not in ("value", "set"):
                continue
            if prop in self.text_recognized_properties or prop in excluded:
                named.add(prop)
            elif prop in self.measure_elected_properties:
                continue
            elif prop in self.defaulted_properties:
                default = self.slot_defaults.get(prop)
                if default is not None and default.fired_on_word:
                    named.add(prop)
            elif binding.drafted_by == "reply" and binding.evidence == "mentioned":
                named.add(prop)
        return frozenset(named)

    def forget_bound(self, properties: AbstractSet[str]) -> None:
        """Drop what the engine derived from binding `properties`, including the measure election's
        partition when a measure property goes.
        """
        if properties & self.measure_elected_properties:
            self.measure_elected_partition = None
            self.measure_dropped_axes = ()
        self.requirements = tuple(
            requirement
            for requirement in self.requirements
            if not (
                requirement.origin == "exclusion"
                and isinstance(requirement.rule, CodeRule)
                and requirement.rule.excluded is None
                and requirement.rule.property_dcid in properties
            )
        )
        self.text_recognized_properties -= properties
        self.grouped_properties -= properties
        self.measure_elected_properties -= properties
        self.defaulted_properties -= properties
        stale = [self.slot_defaults.pop(prop) for prop in properties if prop in self.slot_defaults]
        dropped = {id(warning) for default in stale for warning in default.warnings}
        self.warnings[:] = [warning for warning in self.warnings if id(warning) not in dropped]

    def fork(self) -> ResolveState:
        """A copy sharing nothing a stage mutates. Fields in `_SHARED_ON_FORK` are shared, those in
        `_EMPTIED_ON_FORK` start empty and the rest are forked by value type.
        """
        clone = copy.copy(self)
        memo: dict[int, object] = {}
        for item in fields(self):
            if item.name in _EMPTIED_ON_FORK:
                setattr(clone, item.name, item.default_factory())  # ty: ignore[not-callable]
            elif item.name not in _SHARED_ON_FORK:
                setattr(clone, item.name, _forked(getattr(self, item.name), memo, item.name))
        return clone

    def adopt(self, fork: ResolveState) -> None:
        """Take `fork`'s reading in place of this one's, and cancel the reads the adopted reading
        does not use.
        """
        held = {id(read) for read in (*fork.alternate_walks.values(), *fork.related_reads)}
        for read in [
            *(walk for walk in self.alternate_walks.values() if id(walk) not in held),
            *(related.task for related in self.related_reads if id(related) not in held),
            *(
                own
                for own, taken in (
                    (self.alternates_presence, fork.alternates_presence),
                    (self.alternates_listing, fork.alternates_listing),
                    (self.countries_listing, fork.countries_listing),
                )
                if own is not None and own is not taken
            ),
        ]:
            read.cancel()
        for item in fields(self):
            if item.name in _EMPTIED_ON_FORK:
                setattr(self, item.name, item.default_factory())  # ty: ignore[not-callable]
            elif item.name in _TAKEN_ON_ADOPT or (
                item.name not in _SHARED_ON_FORK and item.name not in _KEPT_ON_ADOPT
            ):
                setattr(self, item.name, getattr(fork, item.name))

    def words_of(self, name: str) -> str:
        return self.entity_words.get(name, name)

    @property
    def entity_texts(self) -> tuple[str, ...]:
        """Readers mask these tokens, so a place named inside the phrase reads as the place."""
        return (*self.entities, *self.entity_words.values())

    @property
    def standard_place_dcids(self) -> list[str]:
        return place_order(dcid for dcid, _role in self.place.roles.roles)

    @property
    def destination_dcid(self) -> str | None:
        return next(iter(self.standard_place_dcids), None)

    @property
    def query_entity_text_by_dcid(self) -> dict[str, str]:
        """Shared so the elected Spec and an alternate label a place alike. Display only: identity
        is keyed by dcid.
        """
        return place_texts(self.entities, self.place_sets)

    @property
    def entity_label_text_by_dcid(self) -> dict[str, str]:
        return {
            dcid: text
            for dcid, text in self.query_entity_text_by_dcid.items()
            if dcid not in self.pinned_entity_dcids
        }

    def held_codes_of(self, shape: ShapeDraft) -> Callable[[QualifierMatch], bool]:
        entry = self.shape_held_codes.get(id(shape))
        if entry is None or entry[0] is not shape:
            entry = self.shape_held_codes[id(shape)] = (shape, held_codes(shape))
        return entry[1]

    def all_qualifier_matches(self) -> tuple[QualifierMatch, ...]:
        return merge_lists(self.query_qualifier_matches.values())

    def mark_answer(self) -> AnswerMark:
        """Taken where a definite answer becomes specific: what comes after belongs to it."""
        return AnswerMark(
            warnings=tuple(self.warnings),
            departure_facts=dict(self.departure_facts),
            reelection_warning=self.reelection_warning,
            judgement=self.judgement,
        )

    def restore(self, mark: AnswerMark) -> None:
        """Restores the list and mapping in place, since stages hold them."""
        self.warnings[:] = mark.warnings
        self.departure_facts.clear()
        self.departure_facts.update(mark.departure_facts)
        self.reelection_warning = mark.reelection_warning
        self.judgement = mark.judgement

    def depart(self, warning: Warning, fact: DepartureFact) -> None:
        self.warnings.append(warning)
        self.departure_facts[warning_key(warning)] = fact

    def state_reelected_reading(self, spec: Spec) -> None:
        """The warning keeps its position in `warnings`."""
        warning = self.reelection_warning
        if warning is None:
            return
        stated = warning.model_copy(
            update={"params": {**(warning.params or {}), "elected": [spec.resolved.shape.label]}}
        )
        self.warnings[:] = [stated if kept is warning else kept for kept in self.warnings]
        # The candidates path can build the stand-in's Spec and hand the part back to
        # definite assembly, which states its Spec.
        self.reelection_warning = stated

    def codes_named(self, asked: str, prop: str) -> list[GraphRef]:
        """Empty when the request named the value only by its bound name."""
        phrase = normalize(asked)
        matches = (
            *self.measure_query_matches,
            *self.all_qualifier_matches(),
            *self.admitted_qualifiers,
            *(
                row
                for ties in self.query_qualifier_ties.values()
                for tie in ties
                for row in tie.rows
            ),
        )
        refs = {
            m.code_dcid: GraphRef(ref=m.code_dcid, label=m.label)
            for m in matches
            if m.code_system == prop and m.phrase == phrase
        }
        if not refs:
            refs = {
                ref.ref: ref
                for q in self.query_qualifiers
                if normalize(q.text) == phrase
                for ref in q.named
            }
        return list(refs.values())

    def require_unapplied(
        self, phrase: str, *, asked: str, property_dcid: str | None, origin: RequirementOrigin
    ) -> None:
        if property_dcid is None:
            requirement = unjudged_requirement(
                phrase, asked=asked, property_dcid=None, origin=origin
            )
        else:
            named = tuple(self.codes_named(asked, property_dcid))
            requirement = code_requirement(
                property_dcid=property_dcid,
                codes=tuple(ref.ref for ref in named),
                asked=asked,
                named=named,
                departure=unapplied_departure(phrase, asked=asked, property_dcid=property_dcid),
                origin=origin,
            )
        self.requirements = with_requirement(self.requirements, requirement)

    def require_named_exclusion(self, phrase: str, *, property_dcid: str, value: str) -> None:
        """Departs and refuses nothing. `forget_bound` drops it with the binding."""
        label = (
            (self.shape_draft.value_labels or {}).get(value, value) if self.shape_draft else value
        )
        self.requirements = with_requirement(
            self.requirements,
            Requirement(
                term=ResolvedQualifier(
                    text=phrase,
                    named=[GraphRef(ref=value, label=label)],
                    slot=property_dcid,
                    disposition="bound",
                ),
                origin="exclusion",
                rule=CodeRule(property_dcid=property_dcid, codes=(value,)),
                refuses=False,
            ),
        )

    def require_measure(self, phrase: str, match: QualifierMatch, *, discloses: bool) -> None:
        """A phrase the raw text owns departs and refuses nothing here, since its raw-text warning
        discloses it.
        """
        asked, prop = match.matched_text, match.code_system
        named = tuple(self.codes_named(asked, prop))
        codes = tuple(ref.ref for ref in named)
        requirement = code_requirement(
            property_dcid=prop,
            codes=codes,
            asked=asked,
            named=named,
            departure=unapplied_departure(phrase, asked=asked, property_dcid=prop),
            origin="bind",
        )
        rule = MeasureRule(match=match, code=CodeRule(property_dcid=prop, codes=codes))
        if not discloses:
            requirement = replace(requirement, departure=None, refuses=False)
        self.requirements = with_requirement(self.requirements, replace(requirement, rule=rule))

    def label_dcids(self, dcids: Sequence[str]) -> list[str]:
        return self.label_reader()(dcids)

    def label_reader(self) -> Callable[[Sequence[str]], list[str]]:
        """Does not refer to the part, so a field of the part can hold it."""
        graph, label_text_by_dcid = self.graph, self.entity_label_text_by_dcid

        def label(dcids: Sequence[str]) -> list[str]:
            unnamed = [dcid for dcid in dcids if not label_text_by_dcid.get(dcid)]
            graph_labels = graph.node_labels_batch(unnamed) if unnamed else {}
            return [label_text_by_dcid.get(dcid) or graph_labels.get(dcid, dcid) for dcid in dcids]

        return label

    def family_total_absent_departures(self, specs: Iterable[Spec]) -> list[Departed]:
        return family_total_absent_departures(
            specs, self.family_total_absent, variable_text=self.variable, label_of=self.label_dcids
        )

    def minted_as(
        self, spec: Spec, matched: Sequence[MintedComposite] = ()
    ) -> MintedComposite | None:
        return next(
            (
                minted
                for minted in (self.minted, *matched)
                if minted is not None and spec.spec_id == minted.mint.spec_id
            ),
            None,
        )

    def settled_dataset(self, candidate: _Candidate | None = None) -> str | None:
        """None before bind or where the shape names no dataset."""
        shape = self.shape_draft if candidate is None else candidate.shape
        return shape.named_dataset if isinstance(shape, ShapeDraft) else None

    def source_code_no_data(
        self, reason: str, *, llm_usage: dict | None = None, candidate: _Candidate | None = None
    ) -> RegionResult | None:
        """The `source_code_not_held` or `facet_not_available` form of a no-data `reason` for a
        publisher-code part, else None. Every no-data exit uses this or `no_data`.
        """
        if self.source_code is None:
            return None
        if reason == "no_observations" and self.emptied_by_unit_pin(candidate):
            return self.no_data("facet_not_available", llm_usage=llm_usage, candidate=candidate)
        if reason != "variable_not_resolved":
            return None
        refusal = not_held(
            self.source_code.code,
            cause="unanswerable" if self.shapes_found else "not_served",
            index=get_index(),
        )
        return source_code_refusal_result(
            self.variable,
            refusal,
            timing_by_step=self.timing,
            warnings=tuple(self.warnings),
            llm_usage=llm_usage,
        )

    def emptied_by_unit_pin(self, candidate: _Candidate | None = None) -> bool:
        """Whether the code's unit pin left every place read without facets."""
        record = unit_emptied_record()
        place = self.place if candidate is None else candidate.place
        places = place_order(dcid for dcid, _role in place.roles.roles)
        if record is None or self.source_code is None or not places:
            return False
        return set(places) <= record.entities(self.source_code.dcids)

    def no_data(
        self,
        reason: NoDataReason,
        *,
        flagged_match: tuple[Spec, ...] | None = None,
        gate: NoDataGate | None = None,
        alternate_match: Spec | None = None,
        nearest_real: tuple[NearestRealSpec, ...] | None = None,
        llm_usage: dict | None = None,
        unresolved_entity_names: tuple[str, ...] = (),
        untold_groups: tuple[tuple[str, ...], ...] = (),
        untold_labels: tuple[str | None, ...] = (),
        ambiguous_entities: tuple[AmbiguousEntity, ...] = (),
        resolved_entity_dcids: Mapping[str, str] | None = None,
        role_not_admitted_entities: tuple[RoleNotAdmittedEntity, ...] = (),
        cause: Cause | None = None,
        rate_gap: RateGap | None = None,
        unbound_qualifiers: tuple[ResolvedQualifier, ...] = (),
        unbound_sources: tuple[ResolvedQualifier, ...] = (),
        unit_alternatives: tuple[UnitAlternative, ...] = (),
        denominator: NoDataDenominator | None = None,
        role_assignments: tuple[Mapping[str, RoleAxis], ...] = (),
        candidate: _Candidate | None = None,
        matched: Sequence[MintedComposite] = (),
        no_measure_matched: bool = False,
    ) -> RegionResult:
        """Build a no-data result.

        Shape-derived fields describe `candidate` when the candidates door answers with its refusal.
        A publisher-code part refuses `source_code_not_held` in place of `variable_not_resolved`.
        The caller sets `no_measure_matched`. Matches minted as composites are read by their table
        identity (`matched`).
        """
        if (
            refused := self.source_code_no_data(reason, llm_usage=llm_usage, candidate=candidate)
        ) is not None:
            return refused
        if candidate is None:
            _shape, _mat_result, _place = self.shape_draft, self.mat_result, self.place
        else:
            _shape, _mat_result, _place = candidate.shape, candidate.mat, candidate.place
        matches = [*(flagged_match or ()), *([alternate_match] if alternate_match else [])]
        family = self.family_total_absent_departures(matches)
        # Report an open role axis only when materialisation's no-observation
        # result confirms the discovery gap. Later refusals may follow successful discovery.
        return RegionResult(
            variable_text=self.variable,
            status="no_data",
            specs=(),
            no_data_reason=reason,
            warnings=(
                *self.warnings,
                *(warning for warning, _fact in family),
                *(
                    warning
                    for match in matches
                    for warning in whole_totals_as_read(
                        match, self.minted_as(match, matched), coverage=self.coverage.index
                    )
                ),
            ),
            departure_facts={**self.departure_facts, **raised_facts(family)},
            timing_by_step=dict(self.timing),
            flagged_match=flagged_match,
            settled_dataset=self.settled_dataset(candidate),
            gate=gate,
            alternate_match=alternate_match,
            nearest_real=nearest_real,
            elected_stat_vars=_elected_stat_vars(
                _mat_result,
                _shape,
                allow_shape_draft_fallback=reason == "role_incompatible",
            ),
            llm_usage=llm_usage,
            unresolved_entity_names=unresolved_entity_names,
            untold_groups=untold_groups,
            untold_labels=untold_labels,
            ambiguous_entities=ambiguous_entities,
            resolved_entity_dcids=dict(resolved_entity_dcids or {}),
            no_measure_matched=no_measure_matched,
            role_not_admitted_entities=role_not_admitted_entities,
            cause=cause,
            rate_gap=rate_gap,
            window_gap_fact=(
                window_gap_fact(_mat_result.window_gap)
                if reason == "no_observations" and isinstance(_mat_result, Materialised)
                else None
            ),
            unbound_qualifiers=unbound_qualifiers,
            unbound_sources=unbound_sources,
            unit_alternatives=unit_alternatives,
            denominator=denominator,
            role_assignments=role_assignments,
            headline_providers=self.headline_providers if reason == "qualifier_not_bound" else (),
            no_data_role_axis=(
                open_role_axis(_shape, _place.roles.resolved_entities)
                if isinstance(_mat_result, NoDataDraft) and _mat_result.reason == "no_observations"
                else None
            ),
            refused_answer=(
                None
                if candidate is None
                else (candidate.shape, tuple(candidate.bindings), candidate.uncovered)
            ),
        )
