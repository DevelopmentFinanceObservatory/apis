"""Per-variable resolution outcomes and leaf result types for region resolvers."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, cast

from dfo_apis.search.binding.source_code import SourceCodeRefusal
from dfo_apis.search.families.places.place import is_worldwide_scope
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.series_declarations import declared_side
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    OpenAxisFact,
)
from dfo_apis.search.models.outcomes import (
    NoDataDenominator,
    UnitAlternative,
)
from dfo_apis.search.models.parts.departure import WHERE_REF
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    ALTERNATES_UNEVALUATED,
    ELECTED_SHAPE_NO_DATA,
    INCOMPLETE_READ_CODES,
    QUERY_QUALIFIER_DROPPED,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.request import (
    Operation,
    ParsedPart,
)
from dfo_apis.search.models.response import (
    Unsupported,
)
from dfo_apis.search.models.spec.scope import (
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import IdentityShapeSchema
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    NoDataGate,
    NoDataReason,
    StatusLiteral,
)
from dfo_apis.search.reading.words.role_sets import GivingRole, Receiver, givers_noun
from dfo_apis.search.reading.words.role_text import every_member_axis, every_member_breakdown
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.render.parts.departures import givers_not_marked_text
from dfo_apis.search.render.parts.no_data import (
    OtherPartyRatio,
    UnfilteredRatio,
    UnlistedPopulation,
)
from dfo_apis.search.retrieval.materialise.results import MemberPopulation
from dfo_apis.search.retrieval.units.departures import (
    NO_ENTITY_WORDS,
    FactsByWarning,
    WarningKey,
    breakdown_not_applied,
    givers_not_marked,
    served_datasets,
    warning_key,
)
from dfo_apis.search.scope.sources import AmbiguousSource, SourceRefusal, SourceScope
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    axis_for_role,
)
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.region.facet_probe import FacetProbe
from search.engine.spec_build import RoleAxisFactInput

if TYPE_CHECKING:
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.retrieval.plans.coverage import CoverageForm
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.runtime.degraded_reads import DegradedReads
    from dfo_apis.search.runtime.errors import RateGap
    from search.engine.region.composite_answer import PendingPreview
    from search.engine.region.observations.dispatch import PreviewRead
    from search.engine.region.option_coverage import RoleServedFilter
    from search.engine.region.scope_decision import ScopeDecision

FacetPredicate = Callable[[Facet], bool]
"""Here so `RegionResult` can type it without importing filtering modules."""


@dataclass(frozen=True)
class FacetAxisFilter:
    predicate: FacetPredicate


@dataclass(frozen=True)
class AmbiguousEntityCandidate:
    """One graph node that could match an ambiguous query wording.

    `group_node` is set when the candidate is a group's node and the part asks for the
    wording's members: a pin on a group's node cannot ask for its members, so the
    candidate's option posts `group_name`, the group's registered name that resolves to it
    alone. A group node with no such name (`group_name` `None`) has no option.
    `group_name` is `None` on every other candidate."""

    dcid: str
    name: str
    kind: str
    group_node: bool = False
    group_name: str | None = None


@dataclass(frozen=True)
class AmbiguousEntity:
    """`role` is None when the door gave none. A wording on both flow ends is one group per end."""

    text: str
    candidates: tuple[AmbiguousEntityCandidate, ...]
    role: RoleAxis | None = None


@dataclass(frozen=True)
class RoleNotAdmittedEntity:
    """A place set is named by its node, and one with no node by its first member."""

    text: str
    dcid: str
    # `None` for a set with no node whose members do not share any stated type.
    graph_type: str | None
    # Set for a whole population asked member by member that no shape lists exactly.
    unlisted: UnlistedPopulation | None = None


NO_DATA_REASONS: Final[frozenset[NoDataReason]] = frozenset(
    {"no_observations", "no_matching_slice"}
)
"""The reasons that say a matched series has no data for the question."""


@dataclass(frozen=True)
class RegionResult:
    """Outcome for one variable, including its Specs and diagnostics."""

    variable_text: str | None
    status: StatusLiteral
    specs: tuple[Spec, ...]  # definite: 1, candidates: 2+, no_data/unsupported: 0
    no_data_reason: NoDataReason | None
    warnings: tuple[Warning, ...]
    timing_by_step: dict[str, int]
    earliest_index: int = 0
    # Unsupported results return HTTP 200 with no Spec, no-data reason or warning.
    unsupported: Unsupported | None = None
    nearest_real: tuple[NearestRealSpec, ...] | None = None
    # STANDARD only: the one elected Spec with no observation at the resolved place. Differs from
    # `nearest_real`.
    flagged_match: tuple[Spec, ...] | None = None
    # The dataset a no-data run settled on, if any.
    settled_dataset: str | None = None
    gate: NoDataGate | None = None
    alternate_match: Spec | None = None
    # Matches `flagged_match` on no-member gates, but differs for `only_alternate_has_data`.
    elected_stat_vars: list[GraphRef] | None = None
    # Names the answer could not place, in input order, ambiguous ones included.
    unresolved_entity_names: tuple[str, ...] = ()
    # The untold `role_not_resolved` names, one tuple per place, so the sentence counts places.
    untold_groups: tuple[tuple[str, ...], ...] = ()
    # Parallel to `untold_groups`, to tell apart places written alike.
    untold_labels: tuple[str | None, ...] = ()
    # Only for `qualifier_not_bound`. Full records are on
    # `flagged_match.resolved.trace.query_qualifiers`.
    unbound_qualifiers: tuple[ResolvedQualifier, ...] = ()
    # Apart from `unbound_qualifiers` so the sentence names them as sources.
    unbound_sources: tuple[ResolvedQualifier, ...] = ()
    # Set on every no-data result of a part with source mentions, so it names what limited it.
    source_scope: SourceScope | None = None
    suggested_places: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    # On any entity-check refusal. The wire includes them only for `entity_ambiguous`.
    ambiguous_entities: tuple[AmbiguousEntity, ...] = ()
    source_terms: tuple[str, ...] = ()
    ambiguous_sources: tuple[AmbiguousSource, ...] = ()
    source_code_refusal: SourceCodeRefusal | None = None
    # Names that resolved to exactly one node. Populated only for `entity_ambiguous`.
    resolved_entity_dcids: Mapping[str, str] = field(default_factory=dict)
    # Whether shape derivation came back empty, or the binder or source scope declined every
    # recalled shape. Every other exit leaves it unset.
    no_measure_matched: bool = False
    # Whether a later pass that could have changed the answer did not finish, for lack of time or a
    # failure that may pass. Makes the part `partial` in a version 2 answer.
    search_unfinished: bool = False
    # Both binders rated "none of the shapes" above their pick, so this is only the closest measure.
    closest_only: bool = False
    # A later pass that could have answered failed, so no answer may say that no other dataset
    # serves the part.
    source_unsearched: bool = False
    # A `timed_out` refusal from a data source or error, so its sentence says the search did not
    # finish. False when the request's time limit cut it.
    source_unanswered: bool = False
    # Whether a sources-only text rests only on measures its words do not name, so the entry door
    # can read it as a catalogue question.
    elected_measure_unnamed: bool = False
    # Less the givers of `unmarked_givers`.
    role_not_admitted_entities: tuple[RoleNotAdmittedEntity, ...] = ()
    # The givers asked for by a role word ("donors") on a series that declares no role.
    unmarked_givers: str | None = None
    # The open wire role the renderer names. `None` for subject-only shapes and other outcomes.
    no_data_role_axis: EntityRoleKey | None = None
    # The candidate a refusal is about, as shape, bindings and unread-word records. `None` for a
    # refusal about the elected reading.
    refused_answer: (
        tuple[ShapeDraft, tuple[SlotBindingDraft, ...], tuple[ResolvedQualifier, ...] | None] | None
    ) = None
    # Same-shape merges union the sets. The entry door uses them to keep or drop
    # `QUERY_QUALIFIER_DROPPED` warnings.
    admitted_qualifier_phrases: frozenset[str] = frozenset()
    # Exclusions every answer here applies, as written, so the entry door drops their warnings.
    met_exclusions: frozenset[str] = frozenset()
    # Outside the identity and its hash.
    every_member_axes: frozenset[RoleAxis] = frozenset()
    # Outside the identity and its hash. A same-shape merge keeps the first member's.
    name_corrections: tuple[NameCorrection, ...] = ()
    cause: Cause | None = None
    rate_gap: RateGap | None = None
    unit_alternatives: tuple[UnitAlternative, ...] = ()
    # Empty past `MAX_DIRECTION_READINGS` readings or when none contains data.
    role_assignments: tuple[Mapping[str, RoleAxis], ...] = ()
    denominator: NoDataDenominator | None = None
    held_instead: OtherPartyRatio | UnfilteredRatio | None = None
    headline_providers: tuple[str, ...] = ()
    # Outside `departure_facts` because it has no warning.
    window_gap_fact: DepartureFact | None = None
    # Departures of an answer that no warning discloses.
    inferred_facts: tuple[DepartureFact, ...] = ()
    # By `spec_id`. No warning discloses them.
    unpublished_whole_facts: Mapping[str, tuple[DepartureFact, ...]] = field(default_factory=dict)
    withheld_donors: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # A same-shape merge keeps the first member's. Request totals are aggregated separately.
    llm_usage: dict | None = None
    # Excludes retrieval top-K and score-floor filtering.
    candidate_budget_truncated: bool = False
    # (axis, value dcid) pairs the request named, against which `asked` classes identity values as
    # named or elected. Outside the identity and its hash. Empty on a described dataset.
    named_measure: frozenset[tuple[str, str]] = frozenset()
    # Member provenances the source mentions exclude. A same-shape merge joins only members that
    # agree.
    excluded_sources: frozenset[str] = frozenset()
    # A part folded into a same-shape merge does not attach it.
    scope_choices: PartScope | None = None
    scope_decision: ScopeDecision | None = None
    # Words of each excluding mention that removed nothing.
    idle_exclusions: tuple[str, ...] = ()
    # Empty for a described dataset.
    whole_named: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    facet_probe: FacetProbe | None = None
    # A preview still to be read. None once read or where none is asked.
    pending_preview: PendingPreview | None = None
    preview_read: PreviewRead | None = None
    # Populated on definite resubmit results.
    observation_entities: dict[str, list[str]] | None = None
    # Resubmit filters, applied before facet selection.
    facet_filter: Mapping[str, FacetAxisFilter] | None = None
    # Inputs that would reproduce this region. Part assembly reads it from each original region.
    restatement: ParsedPart | None = None
    # Set whether or not `restatement` echoes it. None when `ParsedPart` bounds reject the inputs,
    # on placeholders and on resubmit identity and candidate regions.
    parsed_form: ParsedPart | None = None
    # False only where the refusal came from reads before the first binder call, so its part states
    # its form.
    binder_awaited: bool = True
    # The fold keeps it as its part.
    separate: bool = False
    posted_identity: bool = False
    # Part assembly reads them from each original region.
    operations: tuple[Operation, ...] = ()
    # The roles the answering shape declares, the first candidate's for a candidate set.
    answered_roles: tuple[str, ...] | None = None
    candidate_answered_roles: tuple[tuple[str, ...], ...] | None = None
    # Same-shape merges need it to mint new identities.
    measure_partition: MeasurePartition | None = None
    measure_siblings: tuple[MeasurePartition, ...] = ()
    open_axis_facts: tuple[OpenAxisFact, ...] = ()
    # A same-shape merge counts its menus from the union of these.
    option_axis_facts: tuple[OptionServedFact, ...] = ()
    # A same-shape merge recounts alternatives over the union of the members' tests. None off the
    # definite path and for a subject-place family.
    served_filter: RoleServedFilter | None = None
    served_members: tuple[MemberFacts, ...] = ()
    served_plans: tuple[ReadPlan, ...] = ()
    coverage_form: CoverageForm | None = None
    # Units were elected over this group, so a same-shape merge rebuilds no plan.
    units_elected: bool = False
    # A same-shape merge counts members from the union of these, since overlapping wire counts
    # cannot be summed.
    role_axis_facts: tuple[RoleAxisFactInput, ...] = ()
    # Merges recompute member count and digest from all members.
    member_population: MemberPopulation | None = None
    # A read failed or ran late and was swallowed, or the part's leg errored. Every door reports the
    # leg as degraded, so no cache stores the response.
    degraded: bool = False
    # The `time.monotonic()` instant the region's reads run to.
    reads_deadline: float | None = None
    # Part assembly keeps a fact only if it keeps the warning.
    departure_facts: FactsByWarning = field(default_factory=dict)
    # The request's words for each name the answer states, quoted in departures. A missing name is
    # quoted as given. None on a resubmit, which has no words.
    entity_words: Mapping[str, str] | None = field(default_factory=dict)
    # Words resolution read beside a name where they differ. A choice posts them, so the parsed door
    # settles the name as this region did.
    entity_surfaces: Mapping[str, str] = field(default_factory=dict)
    # Read from a question, which asks for a side's members in words, not `open_roles`.
    members_in_words: bool = False
    entity_refs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    listed_axes: frozenset[RoleAxis] = frozenset()

    @property
    def spec(self) -> Spec:
        return self.specs[0]

    def words_of(self, name: str) -> str:
        return (self.entity_words or {}).get(name, name)

    @property
    def alternates_left_out(self) -> bool:
        return any(warning.code == ALTERNATES_UNEVALUATED for warning in self.warnings)


logger = logging.getLogger(__name__)


def unserved_scope_refusal(region: RegionResult) -> RegionResult | None:
    """The refusal replacing a definite answer whose scope choices describe rows of an identity
    other than its Spec. That is a producer fault, logged and marked `degraded`.
    """
    scope = region.scope_choices
    if (
        region.status != "definite"
        or scope is None
        or scope.compiled.spec_id == region.spec.spec_id
    ):
        return None
    logger.error(
        "the answer %s states a scope compiling %s; the part fails closed and is not cached",
        region.spec.spec_id,
        scope.compiled.spec_id,
        extra={"spec_id": region.spec.spec_id, "compiled_spec_id": scope.compiled.spec_id},
    )
    return RegionResult(
        variable_text=region.variable_text,
        status="no_data",
        specs=(),
        no_data_reason="facet_not_available",
        warnings=(),
        timing_by_step=dict(region.timing_by_step),
        earliest_index=region.earliest_index,
        llm_usage=region.llm_usage,
        restatement=region.restatement,
        parsed_form=region.parsed_form,
        separate=region.separate,
        operations=region.operations,
        entity_words=region.entity_words,
        entity_refs=region.entity_refs,
        admitted_qualifier_phrases=region.admitted_qualifier_phrases,
        name_corrections=region.name_corrections,
        degraded=True,
    )


def offers_next_step(region: RegionResult) -> bool:
    """Whether a `no_data` answer gives the reader something to act on."""
    return bool(
        region.untold_groups
        or region.unit_alternatives
        or region.held_instead
        or region.alternate_match
        or region.nearest_real
        or region.window_gap_fact
        or (region.flagged_match and region.no_data_reason not in NO_DATA_REASONS)
    )


# Refusals that read what the graph has at a default scope's places, so more places could answer.
_READ_AT_PLACES: frozenset[NoDataReason] = frozenset(
    {"no_observations", "facet_not_available", "rate_coverage_gap"}
)


def stating_lost_reads(region: RegionResult, lost: DegradedReads) -> RegionResult:
    """Mark `region` degraded for a lost read, and unfinished where a later request may answer
    otherwise.
    """
    if not lost.degraded:
        return region
    fell_back = (
        bool(lost.unsettled)
        and region.status == "no_data"
        and region.no_data_reason in _READ_AT_PLACES
    )
    return dataclasses.replace(
        region,
        degraded=True,
        search_unfinished=region.search_unfinished or bool(lost.unfinished) or fell_back,
    )


def unfinished_search_result(region: RegionResult, *, later_years: bool = False) -> RegionResult:
    """The answer of a part an unfinished pass might have filled. An actionable refusal stands,
    marked `degraded`. With `later_years`, other years of the series are no reason to keep it.
    """
    offered = dataclasses.replace(region, window_gap_fact=None) if later_years else region
    if offers_next_step(offered):
        return dataclasses.replace(region, degraded=True)
    return source_unanswered_result(region)


def source_unanswered_result(region: RegionResult) -> RegionResult:
    """The `timed_out` answer replacing a `no_data` one. It keeps nothing of the refusal, which
    would tell the reader to change a question that may answer if asked again.
    """
    return RegionResult(
        variable_text=region.variable_text,
        status="no_data",
        specs=(),
        no_data_reason="timed_out",
        warnings=tuple(
            warning
            for warning in region.warnings
            if warning.spec_id is None and warning.code != ELECTED_SHAPE_NO_DATA
        ),
        timing_by_step=dict(region.timing_by_step),
        earliest_index=region.earliest_index,
        llm_usage=region.llm_usage,
        operations=region.operations,
        separate=region.separate,
        entity_words=region.entity_words,
        entity_surfaces=region.entity_surfaces,
        entity_refs=region.entity_refs,
        name_corrections=region.name_corrections,
        admitted_qualifier_phrases=region.admitted_qualifier_phrases,
        whole_named=region.whole_named,
        source_unanswered=True,
        degraded=True,
    )


def any_degraded(regions: Iterable[RegionResult]) -> bool:
    return any(region.degraded for region in regions)


def read_as_catalogue(regions: Iterable[RegionResult]) -> bool:
    """Whether every part of a sources-only request reads as a catalogue question, with no degraded
    leg.
    """
    return all(
        (
            (region.status == "no_data" and region.no_measure_matched)
            or region.elected_measure_unnamed
        )
        and not region.degraded
        for region in regions
    )


def source_refusal_result(
    variable_text: str, refusal: SourceRefusal, *, timing_by_step: Mapping[str, int]
) -> RegionResult:
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason=refusal.reason,
        warnings=(),
        timing_by_step=dict(timing_by_step),
        binder_awaited=False,
        source_terms=refusal.terms,
        ambiguous_sources=refusal.ambiguous,
    )


def source_code_refusal_result(
    variable_text: str,
    refusal: SourceCodeRefusal,
    *,
    timing_by_step: Mapping[str, int],
    warnings: tuple[Warning, ...] = (),
    llm_usage: dict | None = None,
) -> RegionResult:
    ambiguous = (
        (AmbiguousSource(text=refusal.code, candidates=refusal.sources),)
        if refusal.reason == "source_code_ambiguous"
        else ()
    )
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason=refusal.reason,
        warnings=warnings,
        timing_by_step=dict(timing_by_step),
        binder_awaited=False,
        llm_usage=llm_usage,
        source_terms=(refusal.code,),
        ambiguous_sources=ambiguous,
        source_code_refusal=refusal,
    )


def empty_scope_result(
    variable_text: str, scope: SourceScope, *, timing_by_step: Mapping[str, int]
) -> RegionResult:
    """The part's source mentions allow no provenance."""
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason="qualifier_not_bound",
        warnings=(),
        timing_by_step=dict(timing_by_step),
        binder_awaited=False,
        source_scope=scope,
    )


def answered_roles(shape: ShapeDraft) -> tuple[str, ...]:
    return shape.declared_roles or ("observationAbout",)


def with_runnable_operations(region: RegionResult, operations: Sequence[Operation]) -> RegionResult:
    """Keep the operations the answer's data can run and warn for each other one.

    An operation over a flow axis cannot run on a role-bearing answer that declares no role there. A
    subject-only answer and an empty result keep every operation. Every door stamps operations
    through here.
    """
    roles = tuple(role for role in region.answered_roles or () if role != "observationAbout")
    if not roles:
        return dataclasses.replace(region, operations=tuple(operations))
    axes = {axis_for_role(role) for role in roles}
    unrunnable = [
        operation
        for operation in operations
        if operation.over in ("origin", "destination") and operation.over not in axes
    ]
    warnings = list(region.warnings)
    departure_facts = dict(region.departure_facts)
    for operation in unrunnable:
        warning = _unrunnable_warning(operation)
        # A parsed entry of a resubmit is stamped by the fan-out and again by its door.
        if warning not in warnings:
            warnings.append(warning)
        departure_facts[warning_key(warning)] = breakdown_not_applied(
            cast(RoleAxis, operation.over), asked=operation.phrase
        )
    return dataclasses.replace(
        region,
        operations=tuple(operation for operation in operations if operation not in unrunnable),
        warnings=tuple(warnings),
        departure_facts=departure_facts,
    )


def marks_no_side(region: RegionResult) -> bool:
    answers = region.candidate_answered_roles or (region.answered_roles or (),)
    return bool(region.specs) and all(answer == ("observationAbout",) for answer in answers)


def with_dropped_open_roles(
    region: RegionResult,
    open_axes: Collection[RoleAxis],
    *,
    giving_role: GivingRole | None = None,
    every_place: bool = False,
    each_giver: bool = False,
    by_giver: bool = False,
    by_receiver: Receiver | None = None,
) -> RegionResult:
    """Warn for each open axis the answer drops, including sides a member-by-member population
    opens.

    A bound axis wins over an open one, and an answer declaring no role on an axis is only the total
    over it. A part asking for each giver and naming no place is refused, unless the places
    themselves are the givers or no table declares its subjects.
    """
    bound = {key for spec in region.specs for key in spec.definition.identity.entities}
    bound_alone = {
        key
        for spec in region.specs
        for key in spec.definition.identity.entities
        if not _reads_members(spec, key)
    }
    roles = tuple(role for role in region.answered_roles or () if role != "observationAbout")
    declared = {axis_for_role(role) for role in roles}
    departed = {
        fact.over
        for fact in region.departure_facts.values()
        if fact.code == "breakdown_not_applied"
    }
    warnings = list(region.warnings)
    departure_facts = dict(region.departure_facts)
    for axis in sorted(open_axes):
        if axis in bound_alone:
            warnings.append(_bound_open_role_warning(axis))
        elif axis in bound:
            continue
        elif roles and axis not in declared and axis not in departed:
            warning = _undeclared_open_role_warning(axis)
            warnings.append(warning)
            departure_facts[warning_key(warning)] = breakdown_not_applied(axis, asked=None)
    giving: set[GivingPlaces] = (
        {places_give(spec, giving_role) for spec in region.specs}
        if giving_role is not None and marks_no_side(region)
        else set()
    )
    if giving_role is not None and giving - {"all"}:
        places = {
            dcid
            for spec in region.specs
            for dcids in spec.definition.identity.entities.values()
            for dcid in dcids
        }
        alone = each_giver and not places and not every_place
        if alone and giving == {"none"} and _declares_subjects():
            return _givers_refusal(region, giving_role)
        # Every place is several, though the Spec lists none.
        fact = givers_not_marked(giving_role, places=len(places) or (2 if every_place else 0))
        warning = Warning(
            code=QUERY_QUALIFIER_DROPPED, severity="degraded", message=givers_not_marked_text(fact)
        )
        warnings.append(warning)
        departure_facts[warning_key(warning)] = fact
    elif by_giver and giving and all(map(_one_total, region.specs)):
        _note_one_total(region, "origin", warnings=warnings, facts=departure_facts)
    if (
        by_receiver is not None
        and "destination" not in departed
        and marks_no_side(region)
        and all(map(_one_total, region.specs))
        and (
            by_receiver == "recipient"
            or "destination" in open_axes
            or _all_sit_on(region, "destination")
        )
    ):
        _note_one_total(region, "destination", warnings=warnings, facts=departure_facts)
    return dataclasses.replace(region, warnings=tuple(warnings), departure_facts=departure_facts)


def _note_one_total(
    region: RegionResult,
    axis: RoleAxis,
    *,
    warnings: list[Warning],
    facts: dict[WarningKey, DepartureFact],
) -> None:
    """A series read for the World by default has no other place, so there no edit clears the
    departure.
    """
    nameable = all(map(_group_total, region.specs)) and (
        axis == "origin" or _all_sit_on(region, axis)
    )
    warning = _undeclared_open_role_warning(axis, nameable=nameable)
    warnings.append(warning)
    facts[warning_key(warning)] = dataclasses.replace(
        breakdown_not_applied(axis, asked=None), binding_ref=WHERE_REF if nameable else None
    )


def _group_total(spec: Spec) -> bool:
    return any(group.total is not None for group in (spec.resolved.entity_groups or {}).values())


def _one_total(spec: Spec) -> bool:
    if _group_total(spec):
        return True
    scope = spec.resolved.scope
    named = [dcid for dcids in spec.definition.identity.entities.values() for dcid in dcids]
    return is_worldwide_scope([member.ref for member in scope.members] if scope else named)


def _declares_subjects() -> bool:
    """Without `DatasetDeclaration.subject_axis` no table says its places give, and a refusal would
    withhold DAC1's GNI of the donors.
    """
    return any(row.subject_axis is not None for row in get_index().datasets.values())


type GivingPlaces = Literal["all", "some", "none"]


def places_give(spec: Spec, role: GivingRole) -> GivingPlaces:
    """How much of `spec` is about places that are `role`s. Only donors or providers are declared
    so.
    """
    if role not in ("donor", "provider", "origin"):
        return "none"
    index = get_index()
    groups = (spec.resolved.entity_groups or {}).values()
    totals = [index.totals_by_group.get(group.ref or group.group_id or "") for group in groups]
    if totals and all(
        total is not None and total.publishes("origin", ANY_DATASET) for total in totals
    ):
        return "all"
    return _places_sit_on(spec, "origin")


def _all_sit_on(region: RegionResult, axis: RoleAxis) -> bool:
    return all(_places_sit_on(spec, axis) == "all" for spec in region.specs)


def _places_sit_on(spec: Spec, axis: RoleAxis) -> GivingPlaces:
    index = get_index()
    shape = spec.definition.identity.shape
    if isinstance(shape, IdentityShapeSchema) and declared_side(shape.population_type) == axis:
        return "all"
    served = [index.datasets.get(dataset) for dataset in served_datasets(spec)]
    sitting = [row is not None and row.subject_axis == axis for row in served]
    return "none" if not any(sitting) else "all" if all(sitting) else "some"


_UNFINISHED_SEARCH_MESSAGE = (
    "a read behind this search did not finish, so trying again may find data for the question."
)


def _givers_refusal(region: RegionResult, giving_role: GivingRole) -> RegionResult:
    """The refusal keeps what `region` says of an unfinished read, so no cache stores it and no door
    says nothing else serves the part.
    """
    return RegionResult(
        variable_text=region.variable_text,
        status="no_data",
        specs=(),
        no_data_reason="entity_role_not_admitted",
        warnings=tuple(
            warning.model_copy(
                update={"spec_id": None}
                if warning.code == UN_SYSTEM_UNAVAILABLE
                else {"spec_id": None, "message": _UNFINISHED_SEARCH_MESSAGE}
            )
            for warning in region.warnings
            if warning.code in INCOMPLETE_READ_CODES
        ),
        search_unfinished=region.search_unfinished,
        source_unsearched=region.source_unsearched,
        admitted_qualifier_phrases=region.admitted_qualifier_phrases,
        timing_by_step=region.timing_by_step,
        earliest_index=region.earliest_index,
        operations=region.operations,
        separate=region.separate,
        degraded=region.degraded or region.search_unfinished,
        llm_usage=region.llm_usage,
        unmarked_givers=givers_noun(giving_role),
    )


def _reads_members(spec: Spec, role: str) -> bool:
    """A published total or whole population serves an aggregate, not members."""
    group = (spec.resolved.entity_groups or {}).get(role)
    return group is not None and group.total is None and not group.whole_of


def every_member_phrases(
    region: RegionResult, phrases: Sequence[str], *, query: str
) -> dict[str, RoleAxis]:
    """The `phrases` asking for every member of a flow axis that the answer meets, mapped to the
    axis.

    An "all" phrase is met by a breakdown or a total. "each" and "every" need a declared role. A
    candidate set meets a phrase only if every candidate does.
    """
    if not region.specs:
        return {}
    answers = region.candidate_answered_roles or (region.answered_roles or (),)
    declared_by_answer = [
        {axis_for_role(role) for role in roles if role != "observationAbout"} for roles in answers
    ]
    if not all(declared_by_answer):
        return {}
    declared_by_all = set.intersection(*declared_by_answer)
    bound = {key for spec in region.specs for key in spec.definition.identity.entities}
    return {
        phrase.strip().casefold(): axis
        for phrase in phrases
        if (axis := every_member_axis(phrase, query=query)) is not None
        and axis not in bound
        and (axis in declared_by_all or not every_member_breakdown(phrase))
    }


def _bound_open_role_warning(axis: RoleAxis) -> Warning:
    noun = axis_noun(axis)
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f"The requested breakdown over every {noun} was not applied: the part names "
            f"a {noun}, and the answer is for that {noun}."
        ),
    )


def _undeclared_open_role_warning(axis: RoleAxis, *, nameable: bool = True) -> Warning:
    """`nameable` is whether a place named on that side gives a breakdown."""
    noun = axis_noun(axis)
    offer = f", and a breakdown by {noun} needs a named {noun}" if nameable else ""
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f"The requested breakdown over every {noun} was not applied: the answer is the "
            f"total over every {noun}{offer}."
        ),
    )


def with_departure_facts(region: RegionResult, facts: FactsByWarning) -> RegionResult:
    """Where both raised a fact beside one warning, the region's wins."""
    if not facts:
        return region
    return dataclasses.replace(region, departure_facts={**facts, **region.departure_facts})


def _unrunnable_warning(operation: Operation) -> Warning:
    noun = axis_noun(cast(RoleAxis, operation.over))
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f'The requested "{operation.phrase}" was not applied: the answer is the total '
            f"over every {noun}, and a breakdown by {noun} needs a named {noun}."
        ),
    )


def with_entity_words(
    region: RegionResult,
    words: Mapping[str, str],
    *,
    surfaces: Mapping[str, str] = NO_ENTITY_WORDS,
) -> RegionResult:
    """A group label already mapped to the request's name maps on to that name's words."""
    if not words and not surfaces:
        return region
    by_label = {label: words.get(name, name) for label, name in (region.entity_words or {}).items()}
    return dataclasses.replace(
        region,
        entity_words={**words, **by_label},
        entity_surfaces={**region.entity_surfaces, **surfaces},
    )
