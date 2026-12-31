"""Per-call state shared by the Search resolve stages.

Request context is fixed at construction. Pipeline state accumulates as stages
run. Both `region.pipeline` and `region.candidates` import the type here.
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
from search.engine.events import EventSink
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
    # Deferred to break the runtime cycle through `resubmit_promote` and this module.
    from dfo_apis.search.reading.matches.exclusion_admission import LeftOut
    from dfo_apis.search.runtime.errors import RateGap
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from search.engine.options.population_memo import OptionsPopulationMemo
    from search.engine.region.alternate_guard import AlternateJudge

    # `candidates` imports this module.
    from search.engine.region.candidates import _Alternate, _Candidate

    # `phase_election` imports this module.
    from search.engine.region.phase_election import SettledShape

    # `phase_place_materialise` imports this module.
    from search.engine.region.phase_place_materialise import AlternatePlan

    # Shares the same runtime cycle, so this import is type-checking only.
    from search.engine.region.place_options import PlaceOptionsPool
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
    """The shapes another shape's candidate menu reads as bound elsewhere (`found`,
    `phase_rank_bind._binding_elsewhere`), beside every input they were built from: the
    recalled shapes, the source scope, the part's pinned matches and its operations."""

    shapes: tuple[ShapeDraft, ...]
    scope: SourceScope | None
    pinned_part_matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    operations: tuple[Operation, ...]
    found: list[ShapeDraft]


@dataclass(frozen=True, slots=True, kw_only=True)
class MintedComposite:
    """A definite answer minted as the composite `mint` names (`spec_build.build_spec`):
    `read` is the identity its rows were read for, the composite's table identity with each
    population role open within its members, and `populations` the roles bound to a
    population (`identity_edit.TableRead.populations`), as a resubmit of the composite reads
    them (`resubmit.resolve_spec_resubmit`)."""

    mint: CompositeMint
    read: BaseIdentity
    populations: Mapping[str, RolePopulation]


def whole_totals_as_read(
    spec: Spec, minted: MintedComposite | None, *, coverage: CoverageIndex
) -> list[Warning]:
    """`whole_total_available` for `spec` (`whole_totals.whole_total_warnings`), read over the
    identity its rows were read for: where `spec` is the Spec minted as `minted`, the
    composite's table identity, read within its populations (`MintedComposite.read`,
    `MintedComposite.populations`), else the identity in `spec`. The warning of a newer year that
    some of the named places lack (`whole_totals.newer_year_warnings`) comes first."""
    if minted is None:
        identity = spec.definition.identity
        wholes = whole_total_warnings(spec, identity=identity, populations=None, coverage=coverage)
        return [*newer_year_warnings(spec), *wholes]
    return whole_total_warnings(
        spec, identity=minted.read, populations=minted.populations, coverage=coverage
    )


def raised_facts(departed: Iterable[Departed]) -> dict[WarningKey, DepartureFact]:
    """Each departure fact in `departed` under the key of the warning that discloses it."""
    return {warning_key(warning): fact for warning, fact in departed}


@dataclass(frozen=True, slots=True)
class AnswerMark:
    """What a part had raised and judged when a producer started on its definite answer
    (`ResolveState.mark_answer`): its warnings, departure facts, re-election warning and
    judgement. A refused answer restores them (`ResolveState.restore`), so it contributes
    no warning, departure fact or judgement."""

    warnings: tuple[Warning, ...]
    departure_facts: Mapping[WarningKey, DepartureFact]
    reelection_warning: Warning | None
    judgement: Judgement | None


@dataclass(frozen=True, slots=True, kw_only=True)
class EngineOptions:
    """Optional enrichments and clients for resolve and resubmit calls.

    Defaults preserve the baseline answer without enrichment.
    """

    # Probe each returned Spec's slot options and embed coverage (one graph call per slot).
    include_option_coverage: bool = False
    # Probe slot coverage in the background. The caller awaits the task after yielding the response.
    # Independent of include_option_coverage and leaves returned slot options unchanged.
    stream_slot_options: bool = False
    # Embed observations for definite Specs, using full small groups or a bounded latest-points preview.
    include_observations: bool = False
    # Fetch observations in the background, independently of include_observations.
    stream_observations: bool = False
    # GraphReader passed to each observations-preview call. `None` is forwarded as-is.
    materialise_graph: GraphReader | None = None
    # SdmxClient passed to observations-preview calls alongside `materialise_graph`.
    materialise_sdmx: MaterialiseSdmxClient | None = None
    # Rate table cache passed to observations-preview calls. `None` is forwarded as-is.
    rate_cache: RateTableCache | None = None
    # Request-scoped memo passed to `build_place_options_events`. `None` skips the lookup.
    population_memo: OptionsPopulationMemo | None = None
    # Request-scoped pool passed with `population_memo`. `None` skips place-option tasks.
    place_options_pool: PlaceOptionsPool | None = None
    # Monotonic deadline for graph and SDMX reads. `None` means unbounded.
    deadline: float | None = None
    # Years a resubmit's preview reads rows in, with members elected under the identity's
    # window (`fetch._build_observations`). `None` reads the plan's years. A composite's
    # component read sets the years the component serves.
    preview_years: frozenset[int] | None = None


def _elected_stat_vars(
    mat_result: Materialised | MaterialisedCandidates | NoDataDraft | UnsupportedDraft | None,
    shape_draft: ShapeDraft,
    *,
    allow_shape_draft_fallback: bool = False,
) -> list[GraphRef] | None:
    """Return confirmed statistical variables from the materialise result, or `None`.

    Only role-incompatible terminals may opt into the ShapeDraft's
    confirmed-member fallback. Labels use each member's `->name` arc among the members the
    shape stands for (`shape_population_arcs`), falling back to its dcid.
    """
    sv_dcids: list[str] | None = None
    if isinstance(mat_result, (Materialised, NoDataDraft)):
        sv_dcids = mat_result.sv_dcids
    if not sv_dcids:
        # This role refusal can precede a surviving-member list. The elected shape
        # was already graph-confirmed, so it can use the terminal fallback.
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
    # materialise runs only after bind sets `shape_draft`.
    return named_members(shape_draft, sv_dcids)


def named_members(shape_draft: ShapeDraft, sv_dcids: Sequence[str]) -> list[GraphRef] | None:
    """`sv_dcids`, members of `shape_draft`, as references labelled by each one's `->name`
    arc, falling back to its dcid. `None` for no member."""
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
    """The statistical variables a Datasets mint serves for the Spec `shape` grounds under `bindings` with
    its places bound under `role_keys`, in member order.

    A subject-only shape's are the members `standard_resolve` reads at their default
    place scope (`standard_members.default_scope_members`), the family the mint keeps and the
    members the resolve answers through. A role-bearing shape's are `_served_members` over
    `shape_query`."""
    if not is_role_bearing(shape):
        return default_scope_members(shape, list(bindings), role_keys.bound)
    return _served_members(
        shape, shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    )


def taker_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> tuple[str, ...]:
    """The statistical variables a default-scope presence read covers for `shape`, a shape taking a
    default scope under `bindings` with its places bound under `role_keys`: those a mint serves
    for it (`served_stat_vars`). They are every one whose scope the answer reads
    (`standard_members.default_scope_members`): the place context takes their union, the
    resolve reads each at its scope, and the facet prewarm (`candidates._prewarm_places`) warms
    them there. The members of `shape` beyond them have a scope no decision reads, so no
    availability read or node check is made for them. A reader that changes the bindings, as
    unbinding does, tops the presence up for the new ones (`presence_covering`).

    An index-sourced shape is refused (`default_scope_stat_vars`). For a shape representing a
    catalogue family the election reads the whole population, so the phases make it off the
    event loop."""
    if shape.walk_seeds is None:
        default_scope_stat_vars([shape])
    return tuple(served_stat_vars(shape, bindings, role_keys))


def resubmit_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[str]:
    """The statistical variables the presence read of a resubmitted subject-only `shape` covers: those
    a mint serves for it under `bindings` (`served_stat_vars`) where it stands for members past
    its recall, a shape with a catalogue family (`ShapeDraft.held_family`) or one narrowed from
    a family's members (`ShapeDraft.walk_seeds`), then its own members
    (`default_scope_stat_vars`, which refuses an index-sourced shape). A resubmit reads its
    presence once, so the read covers what the resolve reads under any bindings unbinding
    leaves."""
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
    """`presence` topped up, in one presence read (`place.read_default_presence`), with the
    statistical variables a resolve of `shape` under `bindings` reads at their default scope that it
    lacks (`taker_stat_vars`), for a reader that resolves `shape` under bindings the read
    was not made for, as unbinding values that match no member together does. `presence`
    itself when it covers them and contains none of them unsettled
    (`ConsultedPresence.lacks`). Raises what the presence read raises."""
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
    """The statistical variables a Datasets mint serves for a resubmitted `identity`, in member order.

    `shape` has its members exactly (`ShapeDraft.sv_arc_facts_complete`): the family the
    mint's walk resolves for the identity (`elected_role_class_shape`). `ResubmitWalk`
    runs without recalled seeds. The mint resolves an identity the code
    index decides through the index (`index_decides_membership`), so for that identity the
    index's family answers."""
    if index_decides_membership(identity):
        shape = replace(shape, sv_arc_facts_complete=False)
    return _served_members(shape, identity_query(identity))


def _served_members(shape: ShapeDraft, query: FamilyQuery) -> list[str]:
    """The statistical variables a Datasets mint serves for `shape` under `query`.

    The population is the one `shape_member_facts` resolves. For a query the code index
    decides, that is the elected dataset's family (`dfo_data_tools.indexes.code_index.views.members.index_family`), and
    the mint serves its antichain-minimal rows. For a shape the index does not decide, it is
    the walked family once the mint's walk settles the members, which then exactly match the shape (`elected_role_class_shape`), and the shape's members otherwise, which
    the answer flags `membership_unverified`. A shape that stands for a family the catalogue
    has a catalogue family (`ShapeDraft.held_family`) whose members are confirmed against
    the query's bound values, so its
    population is the one `query_members` confirms for the query's slots, as the walk
    would. A role-bearing population is reduced to the members the answer lists
    (`role_resolve.role_members_served`), and any other to its antichain-minimal members."""
    read = query_members if shape.held_family is not None else shape_member_facts
    member_facts, index_sourced = read(shape, query)
    if is_role_bearing(shape) and not index_sourced:
        return role_members_served(
            member_facts, query_bound_values(query), query.role_keys, query.open_role_keys
        )
    return minimal_constraint_svs(
        list(member_facts), {sv: member.read_constraints() for sv, member in member_facts.items()}
    )


# Why the presence read an alternate's default scope needs did not complete: no worker of
# the alternates' presence pool was free, the presence source failed, or it timed out.
AlternateUnevaluatedReason = Literal["no_capacity", "upstream_error", "timed_out"]


def qualifier_dropped_warning(phrase: str) -> Warning:
    """The `query_qualifier_dropped` warning for a qualifier phrase the answer does not
    apply."""
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=f'The requested qualifier "{phrase}" was not applied.',
    )


@dataclass(frozen=True)
class CodeRule:
    """An answer meets the rule when its bindings bind one of `codes`, or a descendant
    (`CodeIndex.expansion`), on `property_dcid`, and leaves it unmet when its shape's slots
    have the property (`shape_vocabulary`) and its bindings bind none of them. An answer
    whose shape lacks the property is outside it: the code is the model's judgement of the
    measure.

    A rule with `excluded` set lists codes the request text says to leave out, and reads the
    other way: an answer meets it when it binds `property_dcid` and none of its values matches
    one of `codes` or lies under one, and leaves it unmet when it binds one or leaves the
    property open. `excluded` is the run of the request's words that names the codes
    ("grants" in "excluding grants and humanitarian aid"), `None` on every other rule."""

    property_dcid: str
    codes: tuple[str, ...]
    excluded: str | None = None


@dataclass(frozen=True)
class ValueRule:
    """The values a run of the request's words names by its graph label, as (property,
    value) pairs, and the code systems of the code terms the words overlap ("primary
    education" is the text of CRS purpose 11220). An answer applies the run as
    `phase_rank_bind.judge_value_requirements` decides, and an answer whose shape declares a system in `code_systems` leaves the words to its code readers."""

    values: frozenset[tuple[str, str]]
    code_systems: frozenset[str] = frozenset()
    # The values of the set the bind drafted `values` in, for a value the words name among
    # others ("health and education"). An answer applies it when it applies the set by
    # membership and a binding or some selected member has the value. Empty otherwise.
    drafted_set: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class MeasureRule:
    """A measure value the request's words name (`match`) that the elected shape does not
    include under the bindings it was elected with. An answer meets the rule when its shape
    includes the value or a value its settled bindings bind reads it
    (`qualifier_readings.answer_reads_measure`), which binding repair can bind after
    election: activitySource GrossDomesticProduction reads "gross". Otherwise it is judged
    as `code`, the `CodeRule` on the measure axis."""

    match: QualifierMatch
    code: CodeRule


# Where a requirement was recorded: a model tie the bindings leave unresolved ("tie"), the
# elected reading's measure phrases, coverage words and query records ("bind"), a run
# naming a value by its graph label ("value"), a value the bind drafted on a slot the
# elected reading lacks ("stray"), each value of such a set of two or more ("set_value"), a
# request-named value unbinding drops ("unbinding"), a value a resubmit posts and cannot
# apply ("posted"), a phrase the request text says to leave out ("exclusion"), or a value the
# phrase names that the elected reading binds and a candidate's shape cannot include
# ("unheld").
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

# How an answer is judged on a requirement: by its codes (`CodeRule`), by the measure value
# its words name (`MeasureRule`), by the values its words name (`ValueRule`), as unmet on
# every answer ("unbound", a query record of the elected reading no binding covers), or on none (`None`, a term no one slot clears, which
# departs unless a refusal names it).
type RequirementRule = CodeRule | MeasureRule | ValueRule | Literal["unbound"] | None


@dataclass(frozen=True)
class Requirement:
    """A term the request identifies that every final answer is judged against
    (`requirements.judge`), recorded once in the part's ledger (`ResolveState.requirements`).
    Nothing departs when it is recorded: the judgement of the final answer decides whether
    `departure` is emitted (`requirements.with_requirement_departures`).

    `term` is what a trace and a `qualifier_not_bound` refusal name when an answer leaves it
    unmet, and its normalised text is the requirement's `phrase`. `departure` is the
    warning and `measure_not_applied` fact that disclose it when no refusal names it,
    `None` when it names nothing (a value no name exists for). A departure several
    requirements include discloses each of their phrases. `alone` then discloses this one's
    phrase without the others, for when some of them do not need any disclosure. `generic` is a
    departure naming no phrase in particular ("A requested gender value was not applied."),
    true of any of its requirements left unapplied, so it discloses those of its phrases
    that need it whatever the others. `refuses` is `False` for a value only the bind model
    read (`value_labels.named_values` leaves it out). An answer is judged on it, and one leaving
    it unapplied discloses it and stands."""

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
    """The stretches of the request that leave something out and qualify one part's measure
    (`stretches`), and the requirements its answers are judged on for them (`requirements`,
    `exclusion_requirements`)."""

    stretches: tuple[LeftOut, ...] = ()
    requirements: tuple[Requirement, ...] = ()


def exclusion_requirements(
    per_part: Sequence[Sequence[LeftOut]], *, variables: Sequence[str]
) -> list[tuple[Requirement, ...]]:
    """The requirements that judge whether a part's answer leaves out what each stretch of
    the request that leaves something out ("not net", "excluding loans") and qualifies the
    part names: one tuple per part, `per_part[i]` its stretches and `variables[i]` the measure
    it answers. Each phrase is read once, whatever parts it qualifies.

    A stretch is judged on its words alone (`LeftOut.shown`), the words its blank
    removed, so an applied scope phrase it is quoted beside judges nothing. Each run of those
    words that names codes, read in every code system as
    `qualifier_match.read_qualifiers` reads them (a tie giving each of its rows),
    gives one rule per property, `excluded` associated with the run. When every word in a run also
    occurs in the part's variable, skip the run. For example, skip "ODA" in "not net ODA" for the
    variable "ODA". A value of an axis the measure's shape includes
    (`populationType`, `measuredProperty`, `measurementQualifier`) gives the `MeasureRule`
    a positive measure term gives, so an answer meets it when it does not read the value
    (`qualifier_readings.answer_reads_measure`): "GDP not in constant prices" answered in
    current prices leaves "constant prices" out. Any other property gives a `CodeRule`.

    Only a property whose values partition what it classifies is judged: a measure axis,
    whose values are alternative readings, and a code system declared `summable`. Binding
    another value of any other system says nothing of the excluded one: DAC2a's "official
    development assistance" counts its "humanitarian aid". A phrase with a run that names
    codes of no such property cannot be shown to be left out and does not give any requirement.

    A phrase is judged only when every word of what it leaves out (`LeftOut.things`, less
    function words) lies in one of its runs that names codes. A word no code names leaves
    the phrase unjudged, and so does a phrase that names no thing: "not net fragile" judges
    no answer, for "fragile" names no code, and "excluding French standard grants" judges
    none, for leaving out every standard grant leaves out more than the French ones. A phrase
    that names an organisation is unjudged too: "WFP" is also a word for the purpose "general
    food assistance", and an answer that leaves that purpose out can count WFP's money.

    The requirements have no departure. The door that has the phrase discloses it unless
    every answer leaves out every run (`requirements.Judgement.met_exclusions`).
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
        """The runs of `exclusion` naming codes, by run, `None` when it is not judged."""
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
    """A requirement that an answer apply `codes` on `property_dcid` (`CodeRule`), named by
    `asked`, the request's words, and `named`, the code rows they read as. A value no name
    exists for (`asked` `None`) is named by its dcid. `departure`, `alone`, `generic` and
    `refuses` are the `Requirement`'s."""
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
    """The `query_qualifier_dropped` warning for `phrase` and the `measure_not_applied` fact
    it discloses for the request's words `asked`, cleared by the slot of `property_dcid`."""
    return (
        qualifier_dropped_warning(phrase),
        measure_not_applied(asked=asked, property_dcid=property_dcid),
    )


def unjudged_requirement(
    phrase: str, *, asked: str, property_dcid: str | None, origin: RequirementOrigin
) -> Requirement:
    """A term no answer is judged on (rule `None`): it departs `measure_not_applied` for
    the request's words `asked`, cleared by the slot of `property_dcid`, unless a refusal
    names `phrase`."""
    return Requirement(
        term=ResolvedQualifier(text=asked, named=[], disposition="unbound"),
        origin=origin,
        departure=unapplied_departure(phrase, asked=asked, property_dcid=property_dcid),
    )


def with_requirement(
    requirements: tuple[Requirement, ...], requirement: Requirement
) -> tuple[Requirement, ...]:
    """`requirements` with `requirement` added, once: a phase that runs again over the
    same state records the same requirement again."""
    return requirements if requirement in requirements else (*requirements, requirement)


def for_shape[T](
    by_vocabulary: Mapping[frozenset[str], tuple[T, ...]], shape: ShapeDraft
) -> tuple[T, ...]:
    """`shape`'s entry of a map keyed by vocabulary (`shape_vocabulary`), empty when the
    query was not read in its vocabulary."""
    return by_vocabulary.get(shape_vocabulary(shape), ())


def merge_lists[T](lists: Iterable[Iterable[T]]) -> tuple[T, ...]:
    """The union of `lists` in first-seen order, each item as often as the one list that
    repeats it most. Two vocabularies' lists of one query share their common matches, and a
    match the variable and the query text both name appears twice in each, so the union
    reads as one list would."""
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
    """What the UN leg gives (`phase_intake._un_shapes`): the UN pool's shapes, why the part
    has none to fill a gap with (`None` when it need not), and what the leg's reads could
    not serve, the UN places they named that the UN front door refuses and their failed UN
    reads (`unserved`), and the reads they swallowed (`lost`). Those reads describe the UN
    pool alone, so they join the part's records only when the pool reaches a menu: on the
    UN pass (`pipeline._fill_gap`), or merged onto ours (`phase_intake._merge_un_pool`).
    `refused` says that the failure `missed` names meets the same words each time they are
    asked (`errors.may_answer_later`)."""

    shapes: list[ShapeDraft]
    missed: str | None = None
    refused: bool = False
    unserved: UnUnserved = field(default_factory=UnUnserved)
    lost: DegradedReads = field(default_factory=DegradedReads)


@dataclass(frozen=True, slots=True)
class UnLeg:
    """The UN System Data Commons' resolve and the derivation of its shapes, running as one
    task beside our pass (`phase_intake._un_shapes`), and the monotonic time the wait for
    it ends: `SEARCH_UN_FIRST_PASS_WAIT_S` past the start of our derivation."""

    task: asyncio.Task[UnPool]
    ends: float


@dataclass(slots=True)
class CountriesListings:
    """The listings of Earth's countries a pass started
    (`phase_place_materialise._start_countries_listing`), shared across forks of the pass (`_SHARED_ON_FORK`), so a stand-in's replayed election takes the listing the
    elected shape's election started and Earth is listed once a pass. `on_loop` is the
    listing a default-scope presence read awaits. `on_alternates_pool` is the one a
    role-bearing elected shape's alternates' presence read waits for, which `on_loop`
    wraps when it started that way."""

    on_loop: asyncio.Future[ConsultedPresence] | None = None
    on_alternates_pool: Future[ConsultedPresence] | None = None


@dataclass(frozen=True, slots=True)
class SlotDefaultDisclosure:
    """What one declared default that fired states (`phase_election.settle_shape`): its
    `slot_defaulted` warnings, the normalised dropped phrases it answers, whose
    entry-level warning those replace, and the broad reading it is, if any
    (`bind_repair.apply_broad_readings`), whose broader value applies the words of its
    narrow one (`phase_rank_bind.judge_value_requirements`), and whether a `when_named`
    word the question states fired it (`bind_repair.FiredDefault.trigger`)."""

    warnings: tuple[Warning, ...] = ()
    phrases: frozenset[str] = frozenset()
    reading: BroadReading | None = None
    fired_on_word: bool = False


# The fields of `ResolveState` shared by reference across forks: the request's clients and
# catalogue, its caches, pools and memos of reads keyed by what they read, and the
# pre-election snapshot, which nothing writes, with the entry the settle memo is keyed to.
# A pass and every fork of it read and add to these alike, so a fork shares them
# by reference (`ResolveState.fork`).
_SHARED_ON_FORK = frozenset(
    {
        "admission",
        "binder",
        "binding_elsewhere",
        "countries_listings",
        "coverage",
        "emit",
        "graph",
        "llm",
        "materialise_graph",
        "materialise_sdmx",
        "place_options_pool",
        "population_memo",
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

# The fields of `ResolveState` a fork starts empty: memos of what was read from the state
# that built them, as each alternate judge keeps verdicts on its state's settlings
# (`phase_place_materialise._guard_judge`). The fork builds this memo on first use.
_EMPTIED_ON_FORK = frozenset({"alternate_judges"})

# The fields of `ResolveState` a part keeps when it adopts a fork's reading
# (`ResolveState.adopt`): the pass's step timings, which already include the fork's phases,
# and its `replayed_index`, which pins only the fork's election, so a later
# election of the part ranks its menu as usual.
_KEPT_ON_ADOPT = frozenset({"timing", "replayed_index"})

# The fields of `_SHARED_ON_FORK` a part takes from a fork it adopts (`ResolveState.adopt`):
# the pre-election snapshot the fork took when its election began, and the entry its
# alternates' settlings were made on (`alternate_settles_entry`), which the settle memo the
# part takes with it was keyed to.
_TAKEN_ON_ADOPT = frozenset({"pre_election", "alternate_settles_entry"})

# Values a fork shares by reference wherever they sit, as no reader mutates them: scalars,
# strings, enum members, classes, functions, frozensets, default-scope presence reads, which
# a top-up replaces (`ConsultedPresence.read_more`), and the errors a failed read left,
# which a later phase raises as they are. The label memo (`ResolveState.opposite_labels`)
# is a function over the request's one graph client.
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

# Pending reads a fork shares by reference wherever they sit: one read serves the pass and
# every fork that awaits it.
_PENDING_TYPES: tuple[type, ...] = (Future, asyncio.Future)


def _forked(value: object, memo: dict[int, object], where: str) -> object:
    """`value` as a fork contains it: shared when immutable or a pending read; a list, dict or
    set copied with each item forked. A mutable dataclass or pydantic model copied with
    each field forked; a frozen one, or a tuple whose items are all shared, shared. `memo`
    maps each copied object's id to its copy, so an object referenced by two fields is one copy in
    the fork, as they refer to one object in the original. Raises `TypeError` naming `where` for a
    value of any other type, so a field of a type nobody decided on fails loudly."""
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
    """Per-variable state for the stages extracted out of resolve_variable.

    (a) Request context: resolve_variable's parameters, set once at
    construction and never reassigned by any stage.
    (b) Evolving pipeline state: produced by earlier stages and read (some
    also written) by later ones. Optional/late-bound where a stage may not
    have run yet.
    """

    # --- (a) request context -------------------------------------------------
    identity_version: IdentityVersion
    variable: str
    entities: list[str]
    date_request: DateRequest | None
    detect_query: str
    role_query: str
    # Door-supplied roles per entity name, in mention order. A self-flow can
    # list both axes. An absent name has no role and uses the default handling.
    entity_roles: dict[str, list[DoorRole]] = field(default_factory=dict)
    # Entity names requested as a breakdown by member.
    # Place resolution gives each one's set the members reading (`PlaceSet.reading`).
    member_entities: frozenset[str] = frozenset()
    # Entity names the door states are read whole: a row posts `members` false and none
    # true. A name in neither set is read as the resolver reads its words
    # (`phase_intake.place_sets`).
    whole_entities: frozenset[str] = frozenset()
    # Extracted dropped phrases shared across every variable leg, followed on the
    # raw-text door by this leg's operation phrases. Each binder checks them
    # against its shape, then warnings combine admission across regions.
    dropped_qualifier_phrases: list[str] = field(default_factory=list)
    # This leg's admitted operations. One over `category` opens the slots it names on
    # the elected shape (`phase_rank_bind._open_operation_slots`).
    operations: tuple[Operation, ...] = ()
    # The filter that removed sources, publisher code and scope phrases from `variable`
    # (`fanout.measure_text`). Apply the same filter to the `share_of` phrase
    # (`share_spans_variable`) because it quotes the part's words.
    measure_words: Callable[[str], str] = str
    # The flow axes this leg asks every member of. `bind_place_roles` leaves open those no
    # place binds (`PlaceRoles.open_axes`).
    open_axes: frozenset[RoleAxis] = frozenset()
    # Verbatim query for qualifier matching. Set only for a single-variable
    # raw-text request, where query-level phrases have an unambiguous owner.
    query_text: str | None = None
    # What the bind reads where there is no `query_text`, `role_query` where it is None.
    bind_query: str | None = None
    # The stretches of `query_text` no field of the reader's reading claims, set with it
    # by the raw-text door (`source_spans.unclaimed_stretches`). The part names the measure values
    # they name as it names those of its variable (`phase_rank_bind._phase_bind`), so
    # "attributed" left outside the variable names attributed amounts as well.
    unclaimed: tuple[str, ...] = ()
    # Typed qualifier sidecar for this variable, populated by raw-text extraction.
    # Its spans address each phrase, not `variable`; `detect_query` includes its recall text.
    qualifiers: tuple[CodedQualifier, ...] | None = None
    pac: bool
    graph: EngineGraphClient
    resolver: EntityResolver
    admission: Admission
    llm: SupportsLLM
    # The binder the part's quantity read and bind call go through, on `llm`.
    binder: Binder = field(default_factory=GeminiBinder)
    sdmx: EngineSdmxClient
    deadline: float | None
    pre_resolved: dict[str, Resolution] | None
    # The query words naming an entity, which recall resolves it through
    # (`surface_resolution.resolve_names`). The raw-text door alone supplies them.
    entity_surfaces: dict[str, str] = field(default_factory=dict)
    # The request's words for each entity name (`RegionResult.entity_words`), which supply
    # that name's tokens in the variable phrase (`entity_texts`).
    entity_words: dict[str, str] = field(default_factory=dict)
    # The character ranges of the variable phrase that name a party the part binds by a name
    # Search reads it by ("US" in "total US ODA" beside the provider United States), set once at
    # intake (`party_aliases.bound_party_spans`). The coverage rule and the nomination of
    # unread words (`phase_rank_bind._free_readers`) and the candidate menu
    # (`phase_rank_bind._candidate_menus`) count these ranges as read, and no other copy of
    # their words. The phrase a model reads is unchanged.
    party_alias_spans: tuple[tuple[int, int], ...] = ()
    variable_index: int
    emit: EventSink | None
    # The request's words for the tables the part covers, the provenances and Datasets
    # its text names (`source_scan.SourcesAlone.table_words`), when the request's text names
    # sources and nothing else, so its parts may answer as a catalogue; "" where it covers
    # none, as "World Bank data" names a publisher alone. The pass's result records whether
    # these words name a measure it rests on (`phase_election.elected_measure_unnamed`). None
    # on any other text.
    sources_alone: str | None = None
    # The quantity the part posts: its form and base (`ParsedPart.quantity`). None reads as
    # a plain amount or count (`quantity.posted_quantity_answer`).
    posted_quantity: ParsedQuantity | None = None
    # The word a part that asks for each of its givers, and names no class of places beside
    # them, asks by (`InterpretedPart.givers_alone`): "donor" for "GDP by donor".
    givers_alone: GivingRole | None = None
    # Whether `sources_alone` names none of the measure the election settled, read once its
    # shape is installed, whether or not the install refuses the part
    # (`phase_election._phase_settle`). A copy settled on a stand-in records its reading, which
    # the part takes when it adopts the copy. A result with no specs rests on it
    # (`phase_election.elected_measure_unnamed`), so a later rewrite of `shape_draft` (a
    # ratio's aggregate class, a promoted label) leaves it as settled.
    settled_measure_unnamed: bool = False
    include_option_coverage: bool
    stream_slot_options: bool
    include_observations: bool
    stream_observations: bool
    unit_text: str | None
    # The raw-text door's unit phrase is best effort: data that cannot convert answers
    # unconverted, with the phrase departing (`phase_shared.withdraw_typed_unit`).
    unit_text_best_effort: bool = False
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None = None
    population_memo: OptionsPopulationMemo | None = None
    place_options_pool: PlaceOptionsPool | None = None
    # The mint's member walks this request has run, shared by its passes and alternates.
    # None when no member graph is supplied, and no walk runs.
    role_class_walks: RoleClassWalks | None = None
    # One request snapshot shared by materialisation, unit selection, and observations.
    # Required so consumers cannot take inconsistent coverage-service reads.
    coverage: CoverageSnapshot
    # The door the leg was posted on, which decides who states each frame field
    # (`frame.door_frame`). The dataset_resubmit door's parsed entries resolve as parsed.
    door: EntryPath = "parsed"
    # The recall pool the pass elects over: our candidates, or the UN System Data Commons'
    # on the pass that runs when ours ends no_data (`pipeline._fill_gap`).
    pool: Pool = "ours"

    # What the part asks (`frame.Frame`): its door-time fields from construction, completed
    # with what the offered readings' vocabularies read in its words once the part seats a
    # reading or refuses on a source exclusion (`phase_rank_bind._hold_offer`), or with the
    # refused readings' when it offers none (`phase_rank_bind._refused_menu`).
    frame: Frame = field(init=False)

    # --- (b) evolving pipeline state ------------------------------------------
    timing: dict[str, int]
    # The part's explicit and included scope entries, which binders read on their axis, and
    # the record of each axis they settle, from which the pass's definite answer states its
    # scope choices (`pipeline._with_scope_choices`).
    scope_selection: ScopeState = field(default_factory=ScopeState)
    # The provider reading the elected shape's read elected before it read
    # (`reading.elect_reading`), set beside `mat_result` by
    # `phase_place_materialise._run_materialise_task`: the choice the definite answer's
    # scope is built from (`phase_answer._decide_answer_scope`) and the composite's table read
    # the read read within. A stand-in whose read answers in place of the elected shape's
    # sets the reading its read elected
    # (`phase_place_materialise._reelect_zero_observation_sibling`). None where the part's
    # identity counts no total with a bilateral source, and before the part reads.
    reading: ReadingDecision | None = None
    # The composite the definite answer's Spec is minted as (`spec_build.build_spec`), with
    # the identity its rows were read for and the populations its roles were read within,
    # set once the answer's check returns a decision (`phase_answer.finished_scope`).
    # A flagged match minted at its build includes its answer (`phase_shared.FlaggedMatch`).
    minted: MintedComposite | None = None
    # Shared warning list. Mutations here affect every stage that uses it.
    warnings: list[Warning]
    # The departure facts raised beside warnings, each under its warning's key
    # (`departures.warning_key`). Keep a fact only if its warning appears in the final part.
    departure_facts: dict[WarningKey, DepartureFact] = field(default_factory=dict)
    # By `spec_id`, each grounded Spec whose single `StatVar` is not its family's total.
    # A terminal raises the warning for the Specs attached to its part.
    family_total_absent: dict[str, FamilyTotalAbsent] = field(default_factory=dict)
    # Accumulates LLM token usage for this variable's pipeline calls.
    var_usage: dict | None = None
    # What the mint states of the members the walk settled for the shape in play, `None`
    # when no walk settled them (`MembershipResolution.walked`).
    walked: WalkedMembers | None = None
    # Keep a place-less `no_matching_slice` deferral on the single-shape path,
    # where minting can attach its required `flagged_match`.
    force_single_shape_path: bool = False
    # Set when a bound, expressible unit request should narrow this
    # variable's observation facets. None for every other request (the
    # overwhelmingly common case).
    bound_unit_outcome: BoundUnitRequest | None = None
    unit_facet_filter: dict[str, FacetAxisFilter] | None = None
    # Parsed unit identity, used only when `bound_unit_outcome` is set.
    unit_request: IdentityUnitRequest | None = None
    # The unit binding the part's publisher code pins (`source_code.pin_binding`), which the
    # answer's identity includes and every read of the part preserves (`pipeline._unit_hold`),
    # served unconverted (`phase_place_materialise._bind_code_unit`). None when the code
    # pins none.
    code_unit: IdentityFacetBinding | None = None
    # The twin cluster currency against which the elected read aligned its facets
    # (`phase_place_materialise._cluster_hold`), which the answer's identity binds
    # (`phase_answer._cluster_currency_bindings`). None when no cluster currency constraint applied.
    cluster_currency: str | None = None
    bound_facet_axes: dict[str, FacetBasis] = field(default_factory=dict)
    unit_request_basis: dict[str, RequestBasis] | None = None
    # Whether the leg asked for the unit the elected series is declared in, which its request then
    # leaves out (`phase_shared.asks_for_declared_unit`).
    unit_as_declared: bool = False
    # Per-`StatVar` unit election from `phase_answer._ground_elected_answer`. Later scope and
    # observation reads reuse it to avoid repeating the graph/SDMX lookup.
    unit_elected_selections: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None
    # The per-variable recall() result: candidate stat-vars and the
    # Country-level entity names recall() alone resolved. None before recall runs.
    rcl: Recall | None = None
    # The currencies the part names, on a part recall reads as an exchange rate
    # (`phase_intake._read_part_currencies`). They decide the currency slots of every shape
    # the part settles on. None on any other part.
    currency_reading: CurrencyReading | None = None
    # Pre-expansion Country dcids from recall. Derive_shapes uses this original set.
    recall_only_place_dcids: list[str] | None = None
    # Each place the request identifies that resolved, by the request's text for it, with groups
    # first, then places and regions, each in recall's order. Set by `_phase_resolve_places`. A name
    # with no entry did not resolve.
    place_sets: dict[str, PlaceSet] = field(default_factory=dict)
    # The place set of the party each word of the part names on an axis the request leaves
    # unnamed (`place_roles.stated_party_words`), by the party's dcid. Set by
    # `_phase_resolve_places`. `place_roles.bind_place_roles` binds one on a shape whose
    # datasets declare the word.
    party_sets: dict[str, PlaceSet] = field(default_factory=dict)
    # Whether the part is read without any word naming a party
    # (`place_roles.stated_party_words` then returns none): the reading
    # `pipeline.resolve_variable` falls back to when the party reading binds no party, and
    # the reading of every UN pass.
    party_words_off: bool = False
    # The place set of each whole total the part can bind (`whole_totals`), by dcid: the
    # parties a text of the part names as a whole population (`whole_named`) and the totals
    # of every party on each side the part totals (`place_roles.totalled_axes`). Set by
    # `_phase_resolve_places`. Binding repair binds a side's total on a shape whose datasets
    # read it whole (`place_roles.whole_total_candidates`), and a named one binds as a party
    # on its side (`place_roles.bind_place_roles`).
    whole_sets: dict[str, PlaceSet] = field(default_factory=dict)
    # Each text of the part naming a whole population (`"all donors"`), with the dcids it
    # names, in query order. Such a text has no place set: its parties bind as named
    # parties on its side, read whole where the shape's datasets mark them, and its side
    # stays unnamed only on a shape that publishes no total of a population covering it
    # (`place_roles._named_wholes`).
    whole_named: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Each text of the part naming a whole population that the part asks for member by
    # member (`member_entities`), with the side it names: it has no place set and names
    # no total, and the side is among `open_axes`, so the answer lists that side's parties.
    whole_listed: dict[str, RoleAxis] = field(default_factory=dict)
    # The dcids each text of `whole_listed` names (`whole_totals.named_whole`), in query
    # order: the population its side lists, which the text states as its refs
    # (`place_roles.bound_entity_refs`).
    whole_listed_parties: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # The texts of the part naming a whole population, listed or not, that the request
    # directs to the side other than the one its parties are published on, in query order.
    # They refuse the part `role_incompatible` before any shape is derived, which names
    # them (`_phase_check_entities`). Set by `_phase_resolve_places`.
    whole_misdirected: tuple[str, ...] = ()
    # Start tick for the shape timing span, including derivation and ranking.
    shape_t0: int = 0
    # All confirmed shapes, before eligibility and ranking filters.
    shapes_found: list[ShapeDraft] = field(default_factory=list)
    # Whether a role-bearing eligible shape outranks the subject-only ones
    # (`phase_rank_bind._role_bearing_outranks`), set by `_phase_prune_and_rank`.
    role_bearing_outranks: bool = False
    # The normalisation this leg names, read from its variable and its sidecar qualifier
    # phrases (`quantity.quantity_requirement`), with the form the quantity read states
    # joined before admissibility when no phrase named one (`quantity.with_stated_form`).
    quantity_requirement: QuantityRequirement = field(init=False)
    # Whether a `share_of` has the whole variable as its phrase, each read through
    # `measure_words` (`quantity.share_spans_variable`). The variable then names the share
    # and its whole, so the leg reads as the share's numerator measure:
    # `quantity_requirement` drops the forms computed by the share from the variable's requirements
    # (`quantity.share_numerator_requirement`), and the quantity read's share, rate and base
    # are ignored (`phase_rank_bind._read_quantity_answer`).
    share_spans_variable: bool = field(init=False)
    # The kind and name of each `StatVar` denominator the shapes admitted on their measure
    # and roles divide by, read in one batch before the form rule
    # (`phase_rank_bind._read_denominators`). The quantity read matches a stated base among
    # them (`quantity.posted_quantity_answer`).
    denominator_reads: dict[str, DenominatorRead] = field(default_factory=dict)
    # The error a failed denominator read raised on a leg that named no form, stored so the
    # read fails the part once the quantity read states a form or names a denominator
    # (`phase_rank_bind._read_quantity_answer`). `None` when the read succeeded.
    denominator_read_failure: GraphInfraError | None = None
    # The kinds of those denominators, stored once the requirement names a form, from the
    # leg's phrases or the form the quantity read states. Admissibility, materialise and
    # the alternate guard read them.
    denominator_kinds: dict[str, DenominatorKind] = field(default_factory=dict)
    # The form the quantity read stated when no phrase named one, joined to
    # `quantity_requirement` and recorded on the trace as model-stated. `None` otherwise.
    stated_form: NamedNormalisation | None = None
    # The denominator the question names, as the quantity read chose it from `denominator_reads`
    # (`quantity.NamedDenominator`). `None` when the question names none. Materialise
    # checks the elected shape against it (`quantity.check_denominator`).
    named_denominator: NamedDenominator | None = None
    # Every name of declared measures the variable contains, partition labels and the quoted base
    # included (`qualifier_match.declared_measures_named`), read once per part by
    # `phase_rank_bind._phase_prune_and_rank`. `named_measures` and the coverage of code terms
    # by a measure name (`phase_rank_bind._measure_named_ranges`) read it.
    declared_names: tuple[NamedMeasure, ...] = ()
    # The measure nouns named outside its places and quoted base,
    # which admissibility rule 4 judges each shape on (`phase_rank_bind._named_measure_nouns`).
    named_measures: tuple[NamedMeasure, ...] = ()
    # Rule 4's verdict on each of `named_measures` for each admissible shape it judged, by
    # shape id (`admissibility.rule_four_verdicts`), which the `bind_decision` line logs.
    measure_verdicts: dict[str, list[Verdict]] = field(default_factory=dict)
    # The admissible shapes the narrowing leaves before the measure-family collapse, less
    # those a source exclusion removes. Written once the menu seats one of them or the
    # exclusion leaves none.
    eligible_shapes: list[ShapeDraft] = field(default_factory=list)
    # The admissible shapes the menu is seated from, uncut: in rank order (recall or
    # topic-root score, then breadth and shape id), with measure-family siblings of the
    # indexed default collapsed and a part's excluded sources out. No engine code reads
    # it after the phase that writes it. Tests and diagnostics do.
    ranked_shapes: list[ShapeDraft] = field(default_factory=list)
    # The seated bind menu, at most `bind_top_k` shapes; `chosen_shape_index` indexes it.
    capped_shapes: list[ShapeDraft] = field(default_factory=list)
    # The basis siblings of the seated families (`ShapeDraft.basis_of`), which the binder
    # does not read and which join only the house policies' pool. The bind clears them
    # (`phase_rank_bind._phase_bind`).
    basis_siblings: list[ShapeDraft] = field(default_factory=list)
    # How many shapes were in the binder's menu, set once before the bind
    # (`phase_rank_bind._phase_bind`). Every `capped_shapes` index from it on is a shape the
    # binder read no word on: a basis sibling or the house rule's dataset's derived shape
    # the election moved to (`phase_rank_bind._take_seat`), or a declined reading standing
    # in (`phase_rank_bind._stand_in_declined`). None before the bind runs.
    bind_menu_size: int | None = None
    # Every reading of the part, admitted or refused, with the admissible ones the bind
    # menu shows and the ones refused only on a pinned part (`region.admissibility`).
    interpretations: InterpretationSet = field(default_factory=InterpretationSet)
    # The reading refused on a pinned part that the bind model named as nearest when it
    # declined every admissible one. It stands in as the elected shape so the refusal can
    # flag it with its bindings and places settled, and the part refuses before
    # materialise (`phase_place_materialise._declined_refusal`). `None` otherwise.
    declined: Interpretation | None = None
    # Recognised qualifiers from the variable, query text, dropped phrases and the typed
    # sidecar, one list per vocabulary (`shape_vocabulary`) among the eligible shapes, each
    # read in that vocabulary's code systems alone. Computed once before measure collapse
    # and reused for narrowing and admission. `for_shape` reads one shape's list and
    # `all_qualifier_matches` their union.
    query_qualifier_matches: dict[frozenset[str], tuple[QualifierMatch, ...]] = field(
        default_factory=dict
    )
    # The query's code matches in the vocabulary of every reading judged on the pinned parts
    # (`admissibility.judge_pinned_parts`), those refused on one included.
    pinned_part_matches: dict[frozenset[str], tuple[QualifierMatch, ...]] = field(
        default_factory=dict
    )
    # Every recognised span in `variable`, including ambiguities, as each candidate
    # shape's vocabulary reads it. The elected shape's builds `ResolvedQualifier.named`
    # (`for_shape`). Raw `query_text` is excluded: span recognition accepts ambiguous terms
    # that admission rejects, which would trigger a false `qualifier_not_bound` refusal.
    # Query-text matches still reach admission.
    variable_spans_by_vocabulary: dict[frozenset[str], tuple[QualifierSpan, ...]] = field(
        default_factory=dict
    )
    # Every recognised span in `variable` read in every code system together: the code
    # terms the named-dataset check refuses and the elected shape's unread words warn on.
    variable_spans_in_every_system: tuple[QualifierSpan, ...] = ()
    # Normalised phrases matched in `variable` or `query_text`, plus tie phrases.
    # Excludes dropped-only phrases, whose warning ownership belongs to raw-text entry.
    variable_matched_qualifier_phrases: frozenset[str] = frozenset()
    # The provenances the part may answer from, compiled from its source mentions
    # (`dfo_apis.search.scope.sources`), or `None` when it names and excludes none. Shape
    # candidacy (`phase_rank_bind._dataset_candidates`) and every election read it, and the
    # read applies it through the bound catalogue (`pipeline.resolve_variable`).
    scope: SourceScope | None = None
    # The request's catalogue before the part's reads narrow it to `scope`, which a composite
    # answer's component reads bind so each reads under its pin alone
    # (`composite_answer.ComponentReads.catalogue`). `resolve_variable` captures it. A state
    # built elsewhere contains None, and its reads use the catalogue bound when they run.
    request_catalogue: Catalogue | None = None
    # The statistical variables the part's publisher code names (`dfo_apis.search.binding.source_code`), which recall
    # reads in place of the embedding resolve (`interpret.recall`), or `None` when the part
    # names no code.
    source_code: SeriesCodeMembers | None = None
    # Whether the part skips the stated quantity read and may bind on its publisher code alone,
    # decided once before the quantity read (`phase_rank_bind._pins_on_code`): its variable
    # text writes only the code, one shape is admissible and it drops no qualifier phrase.
    # The bind then calls no model when its request leaves the model nothing to decide
    # (`binders.code_pinned.binds_on_code`).
    code_pinned: bool = False
    # Whether the part's scope removed a reading where it applies: candidacy for a part that
    # names a source, and for one that only excludes a reading the menu would have offered
    # without the exclusion and does not offer with it
    # (`phase_rank_bind._phase_prune_and_rank`). A part left with no reading it accepts
    # refuses naming its sources only then (`phase_rank_bind._declined_terminal`).
    scope_removed_readings: bool = False
    # Whether the part, which only excludes sources, refused `qualifier_not_bound` on its
    # exclusion (`phase_rank_bind.exclusion_records`, the one place that sets it): the
    # exclusion did not leave any reading that seats, the model declined what it left, or the scoped
    # read found the elected reading's data excluded at the places. Our catalogue has the
    # measure and the part left its publishers out, so the UN pass, which fills gaps in our
    # catalogue, does not run (`pipeline._un_pass_skip`). A part naming a source never sets
    # it, and nor does a refusal of the election for codes or rows the part's tables lack
    # (`phase_election.settle_shape`, `phase_election._unserved_sources`).
    scope_settled: bool = False
    # The UN System Data Commons' resolve and shape derivation, started beside our pool's
    # derivation (`phase_intake._phase_derive_shapes`), `None` on the UN pass and on a part
    # whose scope allows no UN provenance or that ended before derivation.
    un_leg: UnLeg | None = None
    # The UN leg's pool when our pass took it under `SEARCH_UN_ON_FIRST_MENU`
    # (`phase_intake._merge_un_pool`): merged onto its menu, or late or failed after the
    # pass waited for it, which `pipeline._fill_gap` warns on. `None` when the pass left the
    # leg to the UN pass.
    un_pool: UnPool | None = None
    # The part's source scope when it posted source mentions, so each answer's identity
    # binds the provenances that served it as the scope admits them
    # (`spec_build.build_spec`'s `pin_scope`).
    pin_scope: SourceScope | None = None
    # Ambiguous qualifier matches across variable, single-variable query text, dropped
    # phrases and the sidecar, one list per vocabulary as `query_qualifier_matches`. Bind
    # narrows them to one value or alternatives.
    query_qualifier_ties: dict[frozenset[str], tuple[QualifierTie, ...]] = field(
        default_factory=dict
    )
    # Spans naming one code row and one measure value, from the same sources as the ties.
    # Each reading is admitted only against a shape that includes it alone.
    query_qualifier_readings: tuple[QualifierReadings, ...] = ()
    # Each shape's value reading (`bound_values.held_codes`), built once per shape for
    # the family election, the axes rule and tie admission (`held_codes_of`). The shape
    # stays beside its reading, so its id identifies that shape for the whole resolve.
    shape_held_codes: dict[int, tuple[ShapeDraft, Callable[[QualifierMatch], bool]]] = field(
        default_factory=dict, repr=False
    )
    # The shapes another shape's candidate menu reads as bound elsewhere, beside the
    # inputs they were built from (`BindingElsewhere`), so they are built once per part and
    # again only when an input changes.
    binding_elsewhere: BindingElsewhere | None = field(default=None, repr=False)
    # Whether a dropped qualifier phrase uses a price-basis word no match read
    # (`alternate_guard.leaves_price_basis_unread`). The default-reading collapse and the
    # guard's default operation both stand down on such a leg.
    unread_price_basis: bool = False
    # What the default-reading collapse did before bind, which every Spec's trace states.
    default_reading: TraceDefaultReading | None = None
    # Ties with multiple rows after declared-property narrowing, admitted against the capped
    # shapes and then narrowed to the elected shape's rows. Bind shows each shape its
    # alternatives, and qualifier guards treat them as attempted matches. A single surviving
    # row becomes an admitted qualifier instead.
    admitted_ties: tuple[QualifierTie, ...] = ()
    # Normalised phrases from ties the bind model elected. Used to suppress a
    # dropped-qualifier warning once this region resolves the phrase.
    elected_tie_phrases: frozenset[str] = frozenset()
    # One recognised value per measure axis, including basis axes. Free-axis
    # matches steer family election. Vetting warns when the elected shape lacks one.
    measure_query_matches: tuple[QualifierMatch, ...] = ()
    # Phrases naming conflicting values on one measure axis. They do not steer
    # election and are warned only when this region owns the phrase.
    measure_qualifier_conflict_phrases: frozenset[str] = frozenset()
    # Matched measure phrases accepted by the elected shape. These also count as
    # admitted even when the measure axis is not a slot key.
    satisfied_measure_phrases: frozenset[str] = frozenset()
    # Validated `requested_all` phrases from dropped qualifiers. Invalid claims
    # are demoted to `mentioned`. Valid phrases suppress the entry-level warning.
    applied_dropped_qualifier_phrases: frozenset[str] = frozenset()
    # Qualifiers admitted against the capped shapes, then narrowed to the elected shape.
    admitted_qualifiers: tuple[QualifierMatch, ...] = ()
    # The codes the bind model chose for the elected shape from a phrase's candidate menu
    # that read that phrase, each located at it (`phase_rank_bind._menu_choices`). Vetting
    # sets them.
    menu_choices: tuple[QualifierMatch, ...] = ()
    # Bind assigns this before any reader. `cast(None)` avoids an invalid sentinel or Optional checks.
    bind_result: _UniversalBindOutput = field(default=cast(_UniversalBindOutput, None))
    # The elected reply's drafts as the binder wrote them, before any grounding on a shape
    # (`bind._UniversalBindOutput.drafted`), which vetting settles in their place on
    # `bind_result` (`phase_election._elect`). Each alternate grounds them on its shape.
    # Empty before election.
    reply_drafts: tuple[SlotBindingDraft, ...] = ()
    # The reply's drafts that bind a value on a property the shape it elects has no slot
    # for, as drafted (`bind.split_stray_bindings`). Bind records a requirement for each
    # (`stray_requirements`). Empty before bind and where the reply drafts none.
    stray_drafts: tuple[SlotBindingDraft, ...] = ()
    # The binder's whole answer to the bind call (`binders.base.BindResult`): its reply before
    # `split_stray_bindings`, with what the engine reads beside it. `None` before bind.
    bind_decision: BindResult | None = None
    # Shape selected by the bind call.
    shape_draft: ShapeDraft = field(default=cast(ShapeDraft, None))
    # What each bind menu shape stated of data at the places the part names, in
    # `capped_shapes` order (`phase_rank_bind._phase_bind`). Empty when the part names no
    # place, so the menu stated none.
    menu_availability: list[bool | None] = field(default_factory=list)
    # The capped-shape index of the shape in play: at election, the first shape the menu
    # states as the reading the model chose (`bind.rank_elected`,
    # `phase_election._elect`), and the winner's once re-election installs a
    # stand-in (`phase_place_materialise._install_shape`). Every reader of which menu
    # reading is P reads it. `bind_result.chosen_shape_index` stays the model's answer.
    # -1 before election.
    elected_index: int = -1
    # The chosen shape's constraint bindings from the universal bind call.
    bindings: list[SlotBindingDraft] = field(default_factory=list)
    # One requirement per value the bind drafted on a property the elected shape has no
    # slot for, judged as a value the request names and named by its label
    # (`phase_rank_bind._stray_requirements`). The drafts leave the bind output, bind
    # records these in the ledger, and `_resolve_query_qualifiers` records the terms of
    # those that refuse. A part whose answer leaves one a recorded term supports unapplied
    # refuses `qualifier_not_bound` naming it, and a `qualifier_not_bound` refusal of
    # settlement, which judges no answer, names it too (`requirements.settle_unanswered`).
    # One only the model read departs instead (`Requirement.refuses`).
    stray_requirements: tuple[Requirement, ...] = ()
    # Which what and how slots the elected shape's identity includes, decided once its
    # bindings settle (`standard_members.breakdown_decision`, `phase_election._narrow_to_breakdown`).
    # A `Narrow` decision has narrowed the elected shape's slot keys to its properties.
    breakdown: BreakdownDecision = field(default_factory=Keep)
    # The elected shape the decision read, with every slot key: the shape itself unless a
    # `Narrow` decision narrowed it. None before the decision runs.
    breakdown_shape: ShapeDraft | None = None
    # Open constraint axes the elected measure's members do not declare. Added to
    # `inapplicable_slots` because they are absent from the shape's slot keys.
    measure_dropped_axes: tuple[str, ...] = ()
    # The bind-time measure election (`measure_election.elect_measure_family`). The
    # materialised rows elect the served partition independently.
    measure_elected_partition: MeasurePartition | None = None
    # The served partition and its siblings (`measure_families.observed_measure_family`), read
    # once grounding starts. `None` before that.
    measure_family: MeasureFamily | None = None
    # The related-measures reads started once materialisation names the elected shape's
    # members (`region.related_read`), which a definite answer takes. `None` when none
    # qualifies.
    related_read: RelatedRead | None = None
    # Every related-measures read the pass started, including ones a later read replaced in
    # `related_read`. The pass waits for them all before it returns (`pipeline._run_phases`).
    related_reads: list[RelatedRead] = field(default_factory=list)
    # Properties whose admitted qualifier matches bound the slot
    # (`phase_rank_bind._force_qualifier_bindings`). `build_spec` marks their provenance.
    text_recognized_properties: frozenset[str] = frozenset()
    # The text-recognised properties a sector concept the text named bound to its declared
    # grouping (`phase_election._bind_query_codes`). `build_spec` marks their provenance
    # `declared_grouping`. A subset of `text_recognized_properties`, since the text bound them.
    grouped_properties: frozenset[str] = frozenset()
    # Measure properties inserted by family election. `build_spec` marks their provenance.
    measure_elected_properties: frozenset[str] = frozenset()
    # Properties defaulted by `apply_declared_defaults`. `build_spec` marks their provenance.
    defaulted_properties: frozenset[str] = frozenset()
    # What each declared default that fired states, by its property (`slot_default_phrases`).
    slot_defaults: dict[str, SlotDefaultDisclosure] = field(default_factory=dict)
    # Each named narrowing term and its outcome; build_spec records these, and
    # coverage and final assembly use them for their guards.
    query_qualifiers: list[ResolvedQualifier] = field(default_factory=list)
    # Under `SearchSettings.qualifier_coverage="log"`, the terms the elected answer would
    # refuse on in refuse mode, and each word of the variable with the reader that reads
    # it (`phase_rank_bind._coverage_reading`), which the pass logs once it ends
    # (`phase_election.log_would_refuse`). Empty in refuse mode.
    would_refuse: tuple[ResolvedQualifier, ...] = ()
    # The providers whose headline a refusal of "headline" offers
    # (`headline_word.providers_with_the_headline`).
    headline_providers: tuple[str, ...] = ()
    # The phrases beside the variable that say "headline", normalised, where the elected answer
    # shows the headline (`headline_word.stated_headline_phrases`).
    headline_phrases: frozenset[str] = frozenset()
    word_verdicts: tuple[tuple[str, str], ...] = ()
    # The binder's rating of each casefolded word the coverage rule leaves unrated on the
    # elected shape over the final bindings: the probability that the elected reading states
    # what the word names (`phase_election._rate_unread_words`). The rule reads a word
    # rated below `SearchSettings.stated_word_bar` as unread. Empty until the pass judges
    # coverage, and for a read that failed.
    stated_word_ratings: Mapping[str, float] = field(default_factory=dict)
    # Whether the pass judged stated-word coverage (`phase_election.judge_coverage`), which
    # it does once.
    coverage_judged: bool = False
    # Every term the request identifies that each final answer is judged against
    # (`Requirement`), in the order recorded.
    requirements: tuple[Requirement, ...] = ()
    # The stretches of the request that leave something out and qualify this part's measure
    # (`exclusion_admission.LeftOut`), which the door blanked from every text the part reads.
    # `apply_named_exclusions` reads them.
    exclusions: tuple[LeftOut, ...] = ()
    # The judgement of the part's final answers (`requirements.settle_answer`,
    # `requirements.settle_flagged`, `requirements.settle_candidate_set`), `None` until one
    # is judged. The region
    # pipeline emits the departures it leaves at its exit
    # (`requirements.with_requirement_departures`).
    judgement: Judgement | None = None
    # Caller-pinned dcids are type-checked only. Their text cannot replace graph labels.
    pinned_entity_dcids: frozenset[str] = frozenset()
    # The place context of the shape in `shape_draft`: its roles, the places it is probed
    # and read over, and its place warnings. `_install_shape` sets it with the shape. Until
    # the elected shape is read it has each place set that read decides at its members
    # (`UnsettledPlace.unread`). Once the elected result stands it is the context the
    # answer is read over (`PlaceContext.settled`).
    place: PlaceContext = field(default_factory=empty_place_context)
    # Whether a shape's places are installed in `place` (`_install_shape`). A part refused
    # before then binds none of its places, whether or not a shape is elected
    # (`place_roles.bound_entity_refs`).
    places_bound: bool = False
    # The elected shape's places before its place sets settle. Materialisation settles
    # them on the shape's read (`place_context.settle_sets`).
    unsettled_place: UnsettledPlace | None = None
    # Whether a role admits a graph type, by role name and type, as role admission
    # answered for the nodes and members of the query's place sets
    # (`phase_intake._prune_shapes_by_admission`,
    # `phase_place_materialise._unsettled_places`).
    node_admissions: dict[tuple[str, str], bool] = field(default_factory=dict)
    # Where the statistical variables of the last default-scope read have data. The default scope of the
    # shape in play, when it has one, is taken from it. `None` until a shape needs one.
    default_presence: ConsultedPresence | None = None
    # The elected shape's assignment of the query's place sets, or its refusal, taken once
    # by binding repair (`phase_election._settle_query_places`): with a whole total only where
    # the bindings settled under its role keys have data for the total, and those are the
    # bindings installed. Place binding (`phase_place_materialise._phase_place_bindings`)
    # reads it. `None` before repair.
    query_place_roles: PlaceAssignment | PlaceRoleRefusal | None = None
    # The elected shape's assignment of the query's place sets as admitted, before the
    # role-class election narrows it. An alternate puts a place named with no direction on
    # the axis this assignment gives it (`place_roles._undirected_place_axis`).
    elected_place_roles: PlaceAssignment | None = None
    # Each alternate's assignment of the query's place sets, by capped-shape index, and why
    # each alternate that takes none is left out. `_phase_place_bindings` assigns them once.
    alternate_place_roles: dict[int, PlaceAssignment] = field(default_factory=dict)
    unbindable_alternates: dict[int, str] = field(default_factory=dict)
    # What the status rule makes of the elected shape's menu (`status_rule.plan_status`),
    # planned once its alternates' places are bound and again once the elected shape's
    # read settles its data (`phase_place_materialise._plan_status`).
    status_plan: StatusPlan = field(default_factory=StatusPlan)
    # The measure axes the question leaves open for the shape in play
    # (`phase_place_materialise._open_axes`), set each time the status rule plans its menu.
    # The status rule and the alternate guard both read it (`QueryPins.open_axes`). Every
    # axis is closed until the first plan.
    open_measure_axes: OpenAxes = field(default=CLOSED_AXES)
    # Why the status rule offers each alternate it plans to materialise, by capped-shape
    # index. A candidate built from one includes it (`_Candidate.basis`).
    offer_bases: dict[int, CandidateBasis] = field(default_factory=dict)
    # The elected shape read with the other direction of a place the question names without
    # one, by capped-shape index of its copy, when both directions contain data: offered beside
    # it as a `direction` candidate (`phase_place_materialise._settle_direction`).
    direction_rivals: dict[int, PlaceAssignment] = field(default_factory=dict)
    # The axis a place the question names without a direction is read on, settled before
    # the menu seats (`undirected.settle_undirected_axis`), so every shape, the house
    # policies and the measure basis read the part as its directed twin, with the rule that
    # settled it. `None` when no place is named without one, or no rule settles it.
    undirected: UndirectedReading | None = None
    # The elected shape narrowed to another breakdown of a family with no total, by
    # capped-shape index of its copy, with its bindings: offered beside the elected
    # breakdown as a `breakdown` candidate (`phase_place_materialise._settle_breakdown`).
    # An exchange rate's copies for the other currencies the question names are kept here too.
    breakdown_rivals: dict[int, list[SlotBindingDraft]] = field(default_factory=dict)
    # Whether `max_candidates` cut breakdown signatures before their copies were made, so
    # the candidate set states the cut (`CandidateSet.truncated`).
    breakdown_truncated: bool = False
    # The departures a definite answer states that no warning discloses: the direction it
    # reads a place named without one on (`RegionResult.inferred_facts`).
    inferred_facts: list[DepartureFact] = field(default_factory=list)
    # The part as it stood when election began (`fork`), taken at the entry of
    # `phase_election._phase_settle` before any of the elected reading is installed: the
    # input a settling of any menu shape reads, which no install reaches. `None` before
    # settlement. Nothing writes to it.
    pre_election: ResolveState | None = field(default=None, repr=False)
    # The capped-shape indices this request has read at their places and found with no
    # observations, on the fork that elects a stand-in
    # (`phase_place_materialise._replayed_election`): the elected shape the stand-in
    # replaces, and each stand-in whose probe read completed empty. The status rule takes
    # each as a confirmed absence (`phase_place_materialise._plan_status`), so the fork
    # neither judges nor reads it again.
    read_empty: frozenset[int] = frozenset()
    # The capped-shape index a stand-in's replayed election elects outright, with no menu
    # rank tie-break (`phase_election._elected_index`), on the fork that elects it
    # (`phase_place_materialise._replayed_election`). `None` on a part's election.
    replayed_index: int | None = None
    # The capped-shape indices of the readings status rule 1 tries in the elected shape's
    # place when it has no observations at its places: its equivalent readings, then its
    # measurement-qualifier siblings (`phase_place_materialise._stand_in_indices`).
    reelection_siblings: list[int] = field(default_factory=list)
    # The `elected_shape_no_data` warning of a stand-in that re-election installed in the
    # elected shape's place, listed in `warnings`. Its `elected` lists the stand-in's draft
    # label until a Spec is built for the stand-in, whose shape label it then lists
    # (`state_reelected_reading`).
    reelection_warning: Warning | None = None
    # The presence read a role-bearing elected shape's alternates need, running beside its
    # materialisation (`_start_alternates_presence_read`). Candidate admission awaits it.
    # `None` when none was started or once it is taken.
    alternates_presence: Future[ConsultedPresence] | None = None
    # The listing of Earth's countries started beside the elected shape's walk on a query
    # naming no place (`phase_place_materialise._start_countries_listing`). The first
    # default-scope presence read takes it. `None` when none was started or once it is taken.
    # One untaken when the pass ends is cancelled (`pipeline._cancel_queued_reads`).
    countries_listing: asyncio.Future[ConsultedPresence] | None = None
    # Every listing of Earth's countries this pass and its forks started, so each is
    # started once a pass (`CountriesListings`).
    countries_listings: CountriesListings = field(default_factory=CountriesListings)
    # The same listing when it runs on the alternates' pool for a role-bearing elected
    # shape's alternates (`phase_place_materialise._start_countries_listing`). Their
    # presence read, on that pool, waits for it. `None` otherwise. It never queues, since
    # it is not started while that pool is busy (`_submit_alternates_read`).
    alternates_listing: Future[ConsultedPresence] | None = None
    # The walks of the alternates and re-election siblings, started beside the elected
    # shape's walk and materialisation and keyed by alternate, members, place role keys and
    # derived bindings (`phase_place_materialise._start_alternate_walks`, `_walk_key`). A
    # walk from a superseded plan stays here until the pass ends. A walk still queued when
    # its pass ends is cancelled, and a running one finishes with its result dropped
    # (`pipeline._cancel_queued_reads`).
    alternate_walks: dict[tuple[object, ...], Future[_Alternate | None]] = field(
        default_factory=dict
    )
    # Each alternate's bindings as the election's pipeline settles the reply on its shape
    # (`phase_election.settle_shape`), by capped-shape index, settled once per election
    # (`phase_place_materialise._alternate_settled`). A settling reads the part as it
    # stood on entry to the election (`pre_election`) and the alternate's places, and
    # nothing of the elected shape, so the memo contains settlings made on one entry,
    # `alternate_settles_entry`, and empties when another election takes its place, as a
    # stand-in's adopted replay does. Each settling is paired with the assignment of the
    # alternate's places it was made under (`alternate_place_roles`), and is made again
    # under another. Each pass, ours and the UN pass, has a separate state.
    alternate_settles: dict[int, tuple[PlaceAssignment | None, SettledShape]] = field(
        default_factory=dict
    )
    alternate_settles_entry: ResolveState | None = field(default=None, repr=False)
    # Each alternate's plan, by capped-shape index: what its walk reads, or why it drops
    # (`phase_place_materialise.alternate_plan`). Built from its settling and the part's
    # election entry alone, reading nothing of the elected shape, so it is stored with and cleared alongside
    # `alternate_settles`.
    alternate_plans: dict[int, AlternatePlan] = field(default_factory=dict)
    # The alternate guard's judges of the elected shape this pass, one per set of pins
    # (`phase_place_materialise._guard_judge`), so admission, re-election and the walks read
    # each alternate's members once.
    alternate_judges: list[AlternateJudge] = field(default_factory=list)
    # Why the alternates' presence read did not complete, once one has not in this pass
    # (`_read_alternates_presence`). The pass tries no other optional presence read after
    # it, whichever alternates it would have served.
    alternates_presence_failure: AlternateUnevaluatedReason | None = None
    # Whether that read may complete when the question is asked again.
    alternates_may_answer_later: bool = False
    # The alternates that passed the admission guards and were left unevaluated by that
    # failure, by capped-shape index, each with its reason. The result of the pass states
    # them (`pipeline._stating_unevaluated`).
    unevaluated_alternates: dict[int, AlternateUnevaluatedReason] = field(default_factory=dict)
    # Each default-scope taker's statistical variables (`taker_stat_vars`), elected off the
    # event loop once per shape, bindings and role keys
    # (`phase_place_materialise._read_taker_stat_vars`). Each entry has its shape, so no
    # other shape takes its id while the state lives.
    taker_stat_vars: dict[
        tuple[int, tuple[str, ...], RoleKeys], tuple[ShapeDraft, tuple[str, ...]]
    ] = field(default_factory=dict)
    # The siblings zero-observation re-election materialised with data and offered beside
    # the elected shape, by capped-shape index. Candidate admission takes each from here,
    # so a sibling is materialised once.
    sibling_candidates: dict[int, _Candidate] = field(default_factory=dict)
    mat_result: Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft | None = None
    # The elected shape's materialise result when the quantity gate found that shape does
    # not serve the leg's quantity but an admitted alternate does, so the fan-out runs. The
    # elected shape then answers nothing alone: an outcome with no other reading refuses
    # `denominator_not_available` (`phase_place_materialise.refuse_unserved_quantity`).
    quantity_refusal: (
        Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft | None
    ) = None
    # Whether the elected shape has data. Alternate-shape handling distinguishes
    # candidate competition from reconnaissance with this value.
    elected_has_data: bool = False
    # Elected coverage, narrowed to bound unit facets when present. No empty union arm exists.
    # assigned after answer, like `bind_result`.
    elected_coverage: Coverage = field(default=cast(Coverage, None))
    # The headline and preview read plan under the same facet filter as `elected_coverage`
    # (`region.facets.filter_answer`). Assigned after answer.
    elected_headline: Headline | None = None
    elected_plan: ReadPlan | None = None
    # What the elected conversion does to the rows the filtered plan serves
    # (`convertibility.convertible_answer`), computed once before grounding: the plan,
    # coverage and headline above already leave out the rows it omits, and the bound-unit
    # gate reports its refusal or omission warning.
    unit_coverage: UnitCoverage = field(default_factory=UnitCoverage)
    # The plan the bound-unit gate reads (`convertibility.unit_gate`): the filtered plan, less
    # what a `latest` read omits before it takes each `StatVar`'s latest period, until the
    # conversion narrows the answer's plan. None when the gate is never reached.
    unit_gate_plan: ReadPlan | None = None
    # The memoised opposite-role label lookup the materialised warnings were built with
    # (`grounding.memoised_labels`). Grounding restates them through it. It holds what
    # `label_reader` reads and not this state, which would otherwise refer to itself.
    opposite_labels: Callable[[Sequence[str]], Sequence[str]] | None = None
    slots: list[Slot] = field(default_factory=list)
    source_refs: list[ProvenanceRef] = field(default_factory=list)
    # `resolved.facets`: the facets the answer's read plan serves (`facets.answer_facets`).
    answer_facets: dict[str, ResolvedFacet] = field(default_factory=dict)
    slot_options: list[SlotOptions] = field(default_factory=list)
    # Constraint slots no confirmed `StatVar` asserts, determined from member arcs.
    inapplicable_slots: list[str] = field(default_factory=list)
    unresolved_slots: list[str] = field(default_factory=list)
    # Built after answer; the type has no empty arm, like `elected_coverage`.
    shape_model: Shape = field(default=cast(Shape, None))
    stat_vars: list[StatVar] = field(default_factory=list)
    entity_objects: list[Entity] = field(default_factory=list)
    # The labels and first types of the answer's scope members, when they are read beside
    # grounding (`phase_answer._scope_beside_grounding`). None leaves them to the Spec's build,
    # as when that read failed.
    scope_names: tuple[dict[str, str], dict[str, str]] | None = None
    # Grounded entities used for spec identity hashing.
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
        """State the part's door-time frame (`frame.door_frame`) from its request fields."""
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
        """The member provenances the part's source mentions exclude (`SourceScope.excluded`),
        which the scope rules read (`PartFacts.excluded`). A pass under another scope keeps
        them, since its scope compiles the part's mentions with its datasets."""
        return frozenset() if self.scope is None else self.scope.excluded

    @property
    def undirected_axis(self) -> RoleAxis | None:
        """The axis of `undirected`, `None` while the direction stays open."""
        return self.undirected.axis if self.undirected is not None else None

    @property
    def slot_default_phrases(self) -> frozenset[str]:
        """Normalised dropped phrases a named slot default answers ("flows" when the flow
        defaults to ODA). The part's `slot_defaulted` warning replaces their entry-level
        one."""
        return frozenset().union(*(default.phrases for default in self.slot_defaults.values()))

    def question_named_properties(self) -> frozenset[str]:
        """The properties whose value or set binding the question named, by the provenance
        `spec_build` marks: a query code (`text_recognized_properties`), a value bound for
        a stretch the request leaves out (`require_named_exclusion`), a declared default a
        `when_named` word fired (`SlotDefaultDisclosure.fired_on_word`), and a value the bind
        reply drafted as mentioned on a slot no measure election or default took. A sole
        option, a measure election, a pin and a default that fired on an open slot or a
        bound scope are the engine's, which the question did not name."""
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
        """Drop what the engine derived from binding `properties`, once they are unbound:
        the value binding repair bound for a stretch left out of the request
        (`require_named_exclusion`), their place among the text-recognised, grouped,
        defaulted and measure-elected properties,
        each fired default's warnings and the phrases it answers (`slot_defaults`), and,
        when a measure-elected property goes, the measure election's partition and dropped
        axes, which describe a family the bindings leave out."""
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
        """A copy of the part that shares nothing a stage mutates with it, so a phase run on
        the fork leaves the part as it was.

        The rule is per field, over `dataclasses.fields`: a field in `_SHARED_ON_FORK` (the
        request's clients, caches, pools and memos, and the pre-election snapshot) is shared
        by reference. Every other field is forked by its value's type (`_forked`):
        immutable values and pending reads are shared, lists, dicts and sets are copied with
        their items forked, and mutable dataclasses and pydantic models, `bind_result` and
        `scope_selection` among them, are copied with their fields forked. Frozen
        dataclasses and models, and tuples of shared items, are shared. A field in
        `_EMPTIED_ON_FORK`, a memo of what was read from the state that built it,
        starts empty. A value of any other type raises `TypeError`, so a new field of an
        unclassified type fails loudly."""
        clone = copy.copy(self)
        memo: dict[int, object] = {}
        for item in fields(self):
            if item.name in _EMPTIED_ON_FORK:
                setattr(clone, item.name, item.default_factory())  # ty: ignore[not-callable]
            elif item.name not in _SHARED_ON_FORK:
                setattr(clone, item.name, _forked(getattr(self, item.name), memo, item.name))
        return clone

    def adopt(self, fork: ResolveState) -> None:
        """Take `fork`'s reading of the part in place of this one's, as if the pass had run
        the fork's phases itself.

        The rule mirrors `fork`'s, over `dataclasses.fields`: a field in `_SHARED_ON_FORK`
        is the one shared object and stays. Two shared fields are taken from the fork
        (`_TAKEN_ON_ADOPT`): the pre-election snapshot, which the fork took when its
        election began, and the entry its settle memo is keyed to. A field in `_EMPTIED_ON_FORK`
        starts empty again, since the fork's entries were read from the fork. A field in
        `_KEPT_ON_ADOPT` stays. Every other field is the fork's.

        The part takes the reads the fork started and cancels each read not used by the adopted
        reading, since no read of that reading takes it: its member walks,
        its alternates' presence read, its related-measures reads, and its listings of
        Earth's countries. A listing the fork retains is the pass's one listing
        (`countries_listings`), whichever of the two started it. A read still queued never
        runs, and a running one finishes on its worker with its result dropped."""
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
        """The request's words for the entity `name` (`entity_words`), else `name`: what
        a warning or departure quotes for it."""
        return self.entity_words.get(name, name)

    @property
    def entity_texts(self) -> tuple[str, ...]:
        """The texts that name the part's entities in its variable phrase: each name, and
        the request's words for it (`entity_words`). Readers mask their tokens, so a
        place named inside the phrase is read as the place."""
        return (*self.entities, *self.entity_words.values())

    @property
    def standard_place_dcids(self) -> list[str]:
        """Every place the shape in play binds, on any role, distinct and sorted by dcid
        (`place_roles.place_order`)."""
        return place_order(dcid for dcid, _role in self.place.roles.roles)

    @property
    def destination_dcid(self) -> str | None:
        """The first place the shape in play binds, by dcid, for paths that require one
        place. `None` when it binds none."""
        return next(iter(self.standard_place_dcids), None)

    @property
    def query_entity_text_by_dcid(self) -> dict[str, str]:
        """The request's text for each place in its sets (`place_roles.place_texts`),
        so the elected Spec and an alternate label a place alike. Grounding uses it for
        display, while identity remains keyed by dcid."""
        return place_texts(self.entities, self.place_sets)

    @property
    def entity_label_text_by_dcid(self) -> dict[str, str]:
        """Return display aliases for resolved, non-pinned entities."""
        return {
            dcid: text
            for dcid, text in self.query_entity_text_by_dcid.items()
            if dcid not in self.pinned_entity_dcids
        }

    def held_codes_of(self, shape: ShapeDraft) -> Callable[[QualifierMatch], bool]:
        """`shape`'s value reading (`bound_values.held_codes`), built on first use."""
        entry = self.shape_held_codes.get(id(shape))
        if entry is None or entry[0] is not shape:
            entry = self.shape_held_codes[id(shape)] = (shape, held_codes(shape))
        return entry[1]

    def all_qualifier_matches(self) -> tuple[QualifierMatch, ...]:
        """Every vocabulary's qualifier matches, in vocabulary order (`merge_lists`)."""
        return merge_lists(self.query_qualifier_matches.values())

    def mark_answer(self) -> AnswerMark:
        """What the part has raised and judged so far, taken where a producer's definite
        answer becomes specific: everything raised or judged after it is that answer."""
        return AnswerMark(
            warnings=tuple(self.warnings),
            departure_facts=dict(self.departure_facts),
            reelection_warning=self.reelection_warning,
            judgement=self.judgement,
        )

    def restore(self, mark: AnswerMark) -> None:
        """Make the part's warnings, departure facts, re-election warning and judgement
        those of `mark`, the list and the mapping in place, since stages contain them: a
        warning raised since is dropped, one reworded since reads as it did, and the
        answer's judgement is undone."""
        self.warnings[:] = mark.warnings
        self.departure_facts.clear()
        self.departure_facts.update(mark.departure_facts)
        self.reelection_warning = mark.reelection_warning
        self.judgement = mark.judgement

    def depart(self, warning: Warning, fact: DepartureFact) -> None:
        """Append `warning` and record `fact`, the departure it discloses, under its key."""
        self.warnings.append(warning)
        self.departure_facts[warning_key(warning)] = fact

    def state_reelected_reading(self, spec: Spec) -> None:
        """Make `elected` of the re-election warning (`reelection_warning`) the shape label
        of `spec`, the Spec built for the stand-in. The warning keeps its position in
        `warnings`. Without a re-election this does nothing."""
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
        """The code rows on `prop` that the query's qualifier matches, ties and admitted
        qualifiers read `asked` as, else the rows the query term of that text names. Empty
        when neither names one (a value the request named only by its bound name)."""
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
        """Record that the bindings leave the request's words `asked`, normalised `phrase`,
        unapplied: a code requirement on `property_dcid` whose codes are the rows the words
        read as there (`codes_named`), else, when no one slot clears them, a term no answer
        is judged on (`unjudged_requirement`)."""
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
        """Record that binding repair bound `value` on `property_dcid` because a stretch the
        request text says to leave out, `phrase` as written, is its label
        (`bind_repair.apply_named_exclusions`). Each final answer is judged on it, and one that binds the
        value leaves the phrase out (`requirements.Judgement.met_exclusions`). It departs and
        refuses nothing, and `forget_bound` drops it with the binding."""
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
        """Record that the elected shape does not include the measure value `match` names, by
        the request's words of normalised `phrase`, as a requirement each final answer is
        judged on by its shape and settled bindings (`MeasureRule`). When the part
        `discloses` the phrase it departs as the code requirement `require_unapplied`
        records on the measure axis. A phrase the raw text owns (a dropped qualifier) departs
        and refuses nothing: its raw-text warning discloses it, and the part admits it when
        every final answer meets it (`requirements.met_measure_phrases`)."""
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
        """Label DCIDs from query text, one batched graph lookup, or the DCID fallback."""
        return self.label_reader()(dcids)

    def label_reader(self) -> Callable[[Sequence[str]], list[str]]:
        """`label_dcids` over the part's graph client and entity texts as they stand, for a
        field of the part to hold: it does not refer to the part."""
        graph, label_text_by_dcid = self.graph, self.entity_label_text_by_dcid

        def label(dcids: Sequence[str]) -> list[str]:
            unnamed = [dcid for dcid in dcids if not label_text_by_dcid.get(dcid)]
            graph_labels = graph.node_labels_batch(unnamed) if unnamed else {}
            return [label_text_by_dcid.get(dcid) or graph_labels.get(dcid, dcid) for dcid in dcids]

        return label

    def family_total_absent_departures(self, specs: Iterable[Spec]) -> list[Departed]:
        """`family_total_absent` and its `closest_match` departure for each of `specs`, the
        Specs associated with a part (`materialise_step.family_total_absent_departure`)."""
        return family_total_absent_departures(
            specs, self.family_total_absent, variable_text=self.variable, label_of=self.label_dcids
        )

    def minted_as(
        self, spec: Spec, matched: Sequence[MintedComposite] = ()
    ) -> MintedComposite | None:
        """The composite `spec` is minted as, among the part's answer's (`minted`) and
        `matched`, None where it is minted as none."""
        return next(
            (
                minted
                for minted in (self.minted, *matched)
                if minted is not None and spec.spec_id == minted.mint.spec_id
            ),
            None,
        )

    def settled_dataset(self, candidate: _Candidate | None = None) -> str | None:
        """The dataset the part's run has settled on for `candidate`, else for the elected
        shape: the one the shape names (`ShapeDraft.named_dataset`), which is the dataset
        the part's scope leaves serving it or the opt-in dataset electing it chose
        (`phase_election._name_served_dataset`). `None` when it names none, and before
        bind elects a shape. A candidate's shape names its dataset, since vetting
        stamps every shape the part is offered.
        """
        shape = self.shape_draft if candidate is None else candidate.shape
        return shape.named_dataset if isinstance(shape, ShapeDraft) else None

    def source_code_no_data(
        self, reason: str, *, llm_usage: dict | None = None, candidate: _Candidate | None = None
    ) -> RegionResult | None:
        """The ``source_code_not_held`` refusal a no-data result of `reason` becomes for a part
        whose publisher code named its statistical variables (`source_code`), or `None` for any other part and
        reason. Every no-data exit builds its result through this or `no_data`.

        A part whose code pins a unit answers ``no_observations`` as ``facet_not_available``
        when the pin emptied every place it reads (`emptied_by_unit_pin`), those `candidate`
        binds when the candidates door answers with its refusal: each contains data, none in the
        pinned unit. A place with no facets keeps ``no_observations``."""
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
        """Whether the publisher code's unit pin (`pipeline._unit_hold`) left every place the
        part reads, or `candidate` reads, without the facets present for the code's statistical variables there
        (`dfo_data_tools.indexes.binding.catalogue.unit_emptied_record`). False for a part reading no place or
        under no pin."""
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
        """Build a no-data result, preserving `cause`. A `no_observations` answer over an
        elected result with data outside the years read includes its `year_unavailable`
        fact (`window_gap_fact`), whatever else the answer names. The result includes the
        dataset the run settled on (`settled_dataset`), with or without a flagged match.

        Shape-derived fields (the elected statistical variables and the open role axis)
        describe `candidate` when the candidates door answers with its refusal, else the
        elected shape.

        A part whose publisher code named its statistical variables (`source_code`) refuses
        ``source_code_not_held`` in place of ``variable_not_resolved``, since the variable is
        the code's. The cause is `not_served` when no shape derived
        from the statistical variables (the catalogue admits none, or the graph confirms none) and
        `unanswerable` when one did and the part still could not be answered from it.

        The part has `flagged_match` and `alternate_match`, so those Specs raise
        `family_total_absent` and `whole_total_available` (`whole_totals.whole_total_warnings`),
        each read over the identity its rows were read for (`whole_totals_as_read`): `matched` identifies
        the composites created when a match was minted, which the part's answer
        (`minted`) is not. `elected_stat_vars` names members without a Spec and raises none.

        `no_measure_matched` marks the refusals that did not find any measure in the part's words
        (`RegionResult.no_measure_matched`): derivation did not find any shape, or the bind, or the
        source scope before it, declined every shape recall offered. The caller sets it.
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
