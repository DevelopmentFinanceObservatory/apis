"""Orchestrate per-variable search through recall, binding, materialisation, and answer assembly."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from typing import Final

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.source_code import SeriesCodeMembers, pin_binding
from dfo_apis.search.families.shape import Pool, ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
    elects_within,
)
from dfo_apis.search.families.values.measure_families import (
    shape_family,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    held_family_memo,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.refusing_departures import REFUSING_DEPARTURES
from dfo_apis.search.models.parts.warning_codes import (
    ALTERNATES_UNEVALUATED,
    STATED_CHOICE_NOT_APPLIED,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.request import (
    Operation,
    ParsedQuantity,
    SourceMention,
)
from dfo_apis.search.models.spec.scope import (
    Entry,
    PartScope,
)
from dfo_apis.search.models.terms.vocab import (
    EntryPath,
)
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_sets import GivingRole
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient, late_families_of
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.units.departures import (
    dataset_defaulted,
    measure_shown_instead,
    spec_departure_facts,
    warning_key,
)
from dfo_apis.search.runtime.budgets.concurrency import continuation_semaphore
from dfo_apis.search.runtime.budgets.leg_phase import enter_phase
from dfo_apis.search.runtime.clients.llm_clients import (
    SupportsLLM,
    recording_llm_usage,
    sum_usage,
)
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    carry,
    note_degraded_read,
    note_lost_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    DefaultScopeIndexSourcedError,
    EngineInfraError,
    EngineInputError,
    may_answer_later,
)
from dfo_apis.search.scope.axes.basis import identity_basis_record
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.sources import (
    SourceScope,
    compile_sources,
    read_provenances,
    source_label,
)
from dfo_apis.search.scope.state import ScopeIntake
from dfo_apis.stores.specs.issued import IdentityVersion, validate_identity_version
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    note_un_unserved,
    recording_un_blocked_places,
    scoped_reads,
    unit_held_reads,
)
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyWord
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import (
    UnitHold,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.conversion.member_conversion import request_conversion_reader
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.asked import named_measure_values, noted_warnings
from search.engine.envelope import now_ms
from search.engine.region.candidate_admission import alternates_unevaluated_warning
from search.engine.region.composite_answer import CompositePreview, settled_composite
from search.engine.region.coverage_series import (
    elected_measure_values,
    requested_window,
    variables_years_held_anywhere,
    years_held_anywhere,
)
from search.engine.region.decisions import PartyReadingWithdrawn
from search.engine.region.facets import identity_unit_hold, unit_binding_unheld
from search.engine.region.phase_answer import _phase_outcome
from search.engine.region.phase_election import (
    _phase_settle,
    elected_measure_unnamed,
    judge_coverage,
    log_would_refuse,
)
from search.engine.region.phase_intake import (
    _phase_check_entities,
    _phase_derive_shapes,
    _phase_recall,
    _phase_resolve_places,
    un_pool_shapes,
)
from search.engine.region.phase_place_materialise import (
    _phase_facet_requests,
    _phase_materialise,
    _phase_place_bindings,
    refuse_unread_answer,
)
from search.engine.region.phase_rank_bind import (
    _admitted_qualifier_phrases,
    _phase_bind,
    _phase_prune_and_rank,
    exclusion_records,
    listed_breakdown_phrases,
    question_noted_words,
)
from search.engine.region.phase_shared import _unsupported, settle_unjudged_refusal
from search.engine.region.phase_timing import book_unbooked_time, booked_ms
from search.engine.region.place_roles import (
    bound_entity_refs,
    group_request_names,
    stated_party_words,
)
from search.engine.region.reading import noting_refusals_once
from search.engine.region.related_read import cancel_related_reads, settle_related_reads
from search.engine.region.requirements import (
    met_measure_phrases,
    refusal_terms,
    unbinding_phrases,
    with_requirement_departures,
)
from search.engine.region.result import (
    RegionResult,
    every_member_phrases,
    stating_lost_reads,
    unfinished_search_result,
    unserved_scope_refusal,
)
from search.engine.region.scope_decision import (
    ScopeDecision,
    answer_scope,
    carries_withheld,
    scope_facts,
    stated_scope_warnings,
)
from search.engine.region.source_choice import (
    allows_un_system,
    answer_provenances,
    idle_exclusion_warnings,
    idle_exclusion_words,
    idle_inclusion_warnings,
    with_idle_inclusions,
    with_withheld_composites,
)
from search.engine.region.state import EngineOptions, PartExclusions, ResolveState
from search.engine.region.suggested_places import with_suggested_places
from search.engine.region.un_system import with_un_unavailable_warning
from search.engine.region.weak_score import _representative_score_is_weak
from search.engine.region.whole_totals import stating_wholes
from search.engine.region.withheld import elected_series, with_withheld_warning
from search.engine.spec_build import measure_label_for_partition

logger = logging.getLogger(__name__)

# No-data reasons about the request's entities. The UN pass fills a gap in our variables, so it does
# not run after these.
_ENTITY_TERMINALS: Final = frozenset(
    {"entity_not_resolved", "entity_ambiguous", "entity_set_too_large", "entity_role_not_admitted"}
)

# The UN pass ends this long before the request deadline, which the fan-out cancels legs at. That
# leaves time to unwind it, run the `withheld_by_registry` re-read and queue our answer.
_UN_PASS_RESERVE_S: Final = 3.0

# A failed upstream read or capacity limit. In the UN pass our answer stands with
# `un_system_unavailable`.
_UPSTREAM_FAILURES: Final = (
    EngineInfraError,
    TimeoutError,
    errors.GraphReadError,
    errors.GraphCapExceededError,
    SdmxCapExceededError,
)

_REQUEST_REFUSALS: Final = (
    DefaultScopeIndexSourcedError,
    *RATE_TABLE_REFUSALS,
)

_UN_PASS_INCOMPLETE: Final = (
    "The search over the UN System Data Commons' variables did not complete; "
    "only our Data Commons was searched in full."
)


async def resolve_variable(
    variable: str,
    *,
    identity_version: IdentityVersion,
    entities: list[str],
    date_request: DateRequest | None,
    detect_query: str,
    role_query: str,
    entity_roles: dict[str, list[DoorRole]] | None = None,
    member_entities: frozenset[str] = frozenset(),
    whole_entities: frozenset[str] = frozenset(),
    dropped_qualifier_phrases: list[str] | None = None,
    exclusions: PartExclusions | None = None,
    operations: Sequence[Operation] = (),
    measure_words: Callable[[str], str] = str,
    open_axes: frozenset[RoleAxis] = frozenset(),
    bind_query: str | None = None,
    query_text: str | None = None,
    unclaimed: tuple[str, ...] = (),
    qualifiers: tuple[CodedQualifier, ...] | None = None,
    pac: bool,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission | None = None,
    llm: SupportsLLM,
    binder: Binder | None = None,
    sdmx: EngineSdmxClient,
    base_timing: dict[str, int],
    pre_resolved: dict[str, Resolution] | None = None,
    entity_surfaces: dict[str, str] | None = None,
    entity_words: dict[str, str] | None = None,
    variable_index: int = 0,
    unit_text: str | None = None,
    unit_text_best_effort: bool = False,
    source_scope: SourceScope | None = None,
    source_code: SeriesCodeMembers | None = None,
    coverage: CoverageSnapshot,
    options: EngineOptions | None = None,
    door: EntryPath = "parsed",
    scope_intake: ScopeIntake | None = None,
    sources_alone: str | None = None,
    posted_quantity: ParsedQuantity | None = None,
    givers_alone: GivingRole | None = None,
) -> RegionResult:
    """Run recall, binding, materialisation and answer assembly for one variable.

    `detect_query` feeds recall, and `variable` feeds binding and deduplication. `coverage` is the
    request snapshot every read shares. `graph` and `sdmx` must be thread-safe. `degraded` marks a
    swallowed read.
    """
    validate_identity_version(identity_version)
    _admission = admission if admission is not None else Admission(graph=graph)
    _options = options if options is not None else EngineOptions()
    _binder = binder if binder is not None else GeminiBinder()
    # Captured before `scoped_reads` narrows it.
    request_catalogue = current_catalogue()

    materialise_graph = (
        request_conversion_reader(_options.materialise_graph)
        if _options.materialise_graph is not None
        else None
    )
    role_class_walks = (
        RoleClassWalks(_options.materialise_graph)
        if _options.materialise_graph is not None
        else None
    )

    exclusions = exclusions or PartExclusions()
    default_pass = _DefaultPassStarted()

    def new_state(
        *,
        pool: Pool,
        deadline: float | None,
        timing: dict[str, int],
        party_words_off: bool,
        scope: SourceScope | None = source_scope,
    ) -> ResolveState:
        return ResolveState(
            identity_version=identity_version,
            sources_alone=sources_alone,
            posted_quantity=posted_quantity,
            givers_alone=givers_alone,
            party_words_off=party_words_off,
            variable=variable,
            entities=entities,
            date_request=date_request,
            detect_query=detect_query,
            role_query=role_query,
            entity_roles=entity_roles or {},
            member_entities=member_entities,
            whole_entities=whole_entities,
            dropped_qualifier_phrases=dropped_qualifier_phrases or [],
            requirements=exclusions.requirements,
            exclusions=exclusions.stretches,
            operations=tuple(operations),
            measure_words=measure_words,
            open_axes=open_axes,
            bind_query=bind_query,
            query_text=query_text,
            unclaimed=unclaimed,
            qualifiers=qualifiers,
            door=door,
            pool=pool,
            pac=pac,
            graph=graph,
            resolver=resolver,
            admission=_admission,
            llm=llm,
            binder=_binder,
            sdmx=sdmx,
            deadline=deadline,
            pre_resolved=pre_resolved,
            entity_surfaces=entity_surfaces or {},
            entity_words=entity_words or {},
            variable_index=variable_index,
            include_option_coverage=_options.include_option_coverage,
            include_observations=_options.include_observations,
            unit_text=unit_text,
            unit_text_best_effort=unit_text_best_effort,
            scope=scope,
            request_catalogue=request_catalogue,
            source_code=source_code,
            pin_scope=_pin_scope(scope, source_code),
            materialise_graph=materialise_graph,
            materialise_sdmx=_options.materialise_sdmx,
            rate_cache=_options.rate_cache,
            role_class_walks=role_class_walks,
            coverage=coverage,
            timing=timing,
            warnings=[],
            var_usage=None,
            # A `no_matching_slice` deferral needs the single-shape path to attach `flagged_match`.
            force_single_shape_path=False,
            bound_unit_outcome=None,
            unit_facet_filter=None,
            scope_selection=(scope_intake or ScopeIntake()).state(),
        )

    async def attempt(
        *,
        party_words_off: bool,
        carried: DegradedReads | None = None,
        carried_consulted: bool = False,
    ) -> tuple[RegionResult, DegradedReads]:
        """One resolution of the part and its record, with or without the words that name a party."""
        state = new_state(
            pool="ours",
            deadline=_options.deadline,
            timing=dict(base_timing),
            party_words_off=party_words_off,
        )
        # A swallowed read marks the part degraded, so no cache stores it. A scope that only
        # excludes ranks unscoped and binds for recall and once the menu stands.
        allowed = None if source_scope is None else source_scope.provenances
        lost = DegradedReads()
        try:
            with (
                held_family_memo(),
                place_scope.waiting_once(),
                recording_degraded_reads() as lost,
                scoped_reads(_read_scope(source_scope, source_code)),
                unit_held_reads(_unit_hold(source_code)),
            ):
                if carried is not None:
                    carry(carried, consulted=carried_consulted)
                with recording_un_blocked_places() as un_blocked:
                    try:
                        enter_phase("recall")
                        with scoped_reads(allowed):
                            await _phase_recall(state)
                        result = _within_source_code(
                            _excluded_from_the_place(await _run_phases(state), state), state
                        )
                        enter_phase("fill_gap")
                        result = await _fill_gap(
                            result,
                            first=state,
                            deadline=_options.deadline,
                            un_state=lambda bound: new_state(
                                pool="un_system",
                                deadline=bound,
                                timing={},
                                party_words_off=True,
                            ),
                        )
                        # Once per part: a pass run without party words after a party reading would
                        # drop the party.
                        if not default_pass.started:
                            enter_phase("default_after_others")
                            result = await _default_after_others(
                                result,
                                first=state,
                                deadline=_options.deadline,
                                scoped_state=lambda scope, bound: new_state(
                                    pool="ours",
                                    deadline=bound,
                                    timing={},
                                    party_words_off=party_words_off,
                                    scope=scope,
                                ),
                                started=default_pass,
                            )
                        if default_pass.failed and result.status == "no_data":
                            unfinished = (
                                default_pass.unfinished
                                and result.no_data_reason == "no_observations"
                            )
                            result = dataclasses.replace(
                                result,
                                source_unsearched=True,
                                search_unfinished=result.search_unfinished or unfinished,
                            )
                    finally:
                        if state.un_leg is not None:
                            state.un_leg.task.cancel()
                result = with_un_unavailable_warning(result, un_blocked)
                # Stated after the default-after-others pass, which may answer the part.
                if party_words_off and result.status == "no_data" and result.search_unfinished:
                    result = unfinished_search_result(result, later_years=default_pass.unfinished)
                # The withheld re-read runs once per request, so a party reading must leave it to
                # the reading that answers.
                if party_words_off:
                    with scoped_reads(allowed):
                        result = await with_withheld_warning(
                            result, state.graph, deadline=state.deadline
                        )
        except PartyReadingWithdrawn as exc:
            raise PartyReadingWithdrawn(lost=lost) from exc
        except Exception as exc:
            # A party reading that fails or refuses is withdrawn, so the part fails as it would
            # without it. Only a failed read marks the part degraded.
            if party_words_off:
                raise
            failed_read = isinstance(exc, _UPSTREAM_FAILURES)
            if failed_read or isinstance(exc, _REQUEST_REFUSALS):
                logger.warning(
                    "the party reading of part %d (%r) withdrawn on %s: %s",
                    variable_index,
                    variable,
                    type(exc).__name__,
                    exc,
                )
            else:
                logger.exception(
                    "the party reading of part %d (%r) failed", variable_index, variable
                )
            if failed_read:
                lost.reads.append("party reading")
                if may_answer_later(exc):
                    lost.unfinished.append("party reading")
            raise PartyReadingWithdrawn(lost=lost) from exc
        if result.specs and state.scope is not None and state.scope.named:
            served = answer_provenances(result.specs)
            if served is not None:
                marked = with_idle_inclusions(state.scope, served)
                warnings = (*result.warnings, *idle_inclusion_warnings(marked))
                result = dataclasses.replace(result, warnings=warnings)
        if source_scope is not None:
            result = dataclasses.replace(result, excluded_sources=source_scope.excluded)
        if result.status == "no_data" and state.scope is not None:
            # Every no-data outcome of a scoped part names the sources that limited it.
            result = dataclasses.replace(result, source_scope=state.scope)
        return stating_lost_reads(result, lost), lost

    # A party reading stands only when every Spec binds the party, else nothing of it reaches the
    # reply, though usage and lost reads are reported. Passing its record on notes a refused
    # composite once.
    with noting_refusals_once():
        probe = new_state(pool="ours", deadline=_options.deadline, timing={}, party_words_off=False)
        named = stated_party_words(probe)
        if not named:
            result, _lost = await attempt(party_words_off=True)
            return result
        with recording_llm_usage() as spent:
            try:
                first, carried = await attempt(party_words_off=False)
            except PartyReadingWithdrawn as withdrawn:
                carried, no_data = withdrawn.lost, False
                default_pass.party_withdrawn = True
            else:
                if binds_each_party(first, named):
                    return first
                no_data = first.status == "no_data"
        result, _lost = await attempt(
            party_words_off=True, carried=carried, carried_consulted=no_data
        )
        usage = functools.reduce(sum_usage, spent.calls, result.llm_usage)
        return dataclasses.replace(result, llm_usage=usage)


def binds_each_party(result: RegionResult, named: Sequence[PartyWord]) -> bool:
    return bool(result.specs) and all(
        any(spec.definition.identity.entities.get(word.axis) == [word.party] for word in named)
        for spec in result.specs
    )


def _read_scope(
    source_scope: SourceScope | None, source_code: SeriesCodeMembers | None
) -> frozenset[str] | None:
    """The provenances every read of a part admits: the code's dataset, else a named source's, else
    none.
    """
    if source_code is not None:
        return read_provenances({source_code.provenance}, code_index=get_index())
    if source_scope is not None and source_scope.named:
        return source_scope.provenances
    return None


def _pin_scope(
    scope: SourceScope | None, source_code: SeriesCodeMembers | None
) -> SourceScope | None:
    """The scope under which each answer's identity binds the datasets that served it."""
    if scope is not None:
        return scope
    if source_code is not None:
        return SourceScope(allowed=frozenset({source_code.provenance}), named=True)
    return None


def _unit_hold(source_code: SeriesCodeMembers | None) -> UnitHold | None:
    """The publisher code's unit pin, applied to every read of the code's variables.

    `None` for no pin, or a national-currency pin off `observationAbout`, which the shape phase
    refuses. A national-currency pin with no conversion catalogue loaded raises a retryable
    `EngineInfraError`.
    """
    if source_code is None or source_code.unit is None:
        return None
    binding = pin_binding(source_code.unit)
    if unit_binding_unheld(binding) is not None:
        return None
    return identity_unit_hold(binding, stat_vars=source_code.dcids)


_SUBJECT_ROLE: Final = "observationAbout"


async def _phase_unit_hold_shape(state: ResolveState) -> RegionResult | None:
    """Refuse a unit pin on a role-bearing shape or off the subject, since the unit filter admits
    facets by place.
    """
    code = state.source_code
    if code is None or code.unit is None:
        return None
    if not is_role_bearing(state.shape_draft) and (
        isinstance(code.unit, str) or code.unit.role == _SUBJECT_ROLE
    ):
        return None
    return _unsupported(
        state,
        "facet_binding_unsupported",
        pointer="/identity/facets/unit",
        detail=(
            f"the series code {code.code!r} pins a unit, which serves a subject-only variable "
            "at its observationAbout places; this answer binds other roles"
        ),
        llm_usage=state.var_usage,
        facets={"unit": state.code_unit} if state.code_unit is not None else None,
    )


def _within_source_code(result: RegionResult, state: ResolveState) -> RegionResult:
    """Refuse a result whose identity would serve data outside the publisher code's scope.

    The orchestrator fetches a Spec by `spec_id`, so variables or provenances outside the code would
    be served.
    """
    code = state.source_code
    if code is None:
        return result
    filing = {code.provenance, *get_index().provenances_of(code.provenance)}
    for spec in result.specs:
        served = answer_provenances([spec])
        if not elects_within(spec.definition.identity, code.dcids) or (
            served is not None and (not served or not served <= filing)
        ):
            logger.info(
                "source code %s: spec %s serves StatVars outside the code's, ones the code "
                "index does not resolve, or another provenance than %s",
                code.code,
                spec.spec_id,
                code.provenance,
            )
            return state.no_data("variable_not_resolved", llm_usage=result.llm_usage)
    return result


def _excluded_from_the_place(result: RegionResult, state: ResolveState) -> RegionResult:
    """Refuse `qualifier_not_bound` where exclusions alone removed an elected shape's data.

    Only a shape the unscoped place probe found data for counts, and the refusal stops the UN pass.
    """
    scope = state.scope
    series = elected_series(result)
    shape = state.shape_draft
    if scope is None or scope.named or series is None or shape is None:
        return result
    coverage = shape.member_coverage
    variables, places = series
    if coverage is None or not any(
        place in coverage.get(variable, {}) for variable in variables for place in places
    ):
        return result
    return dataclasses.replace(
        result,
        no_data_reason="qualifier_not_bound",
        gate=None,
        unbound_sources=exclusion_records(state, scope),
    )


def _stating_unpublished_wholes(result: RegionResult, state: ResolveState) -> RegionResult:
    return stating_wholes(result, state.coverage.index, state.whole_named)


def _with_scope_choices(result: RegionResult) -> RegionResult:
    """State the scope decision a definite answer includes, as `scope_choices`.

    Both producers of a definite answer check the decision before launching anything, so a definite
    result with none raises `TypeError`.
    """
    if result.status != "definite":
        return result
    if result.scope_decision is None:
        raise TypeError(f"definite answer {result.spec.spec_id} carries no scope decision")
    return _with_decided_scope(result, result.scope_decision)


def _with_decided_scope(result: RegionResult, decision: ScopeDecision) -> RegionResult:
    held = set(map(warning_key, result.warnings))
    found = (*decision.warnings, *_stated_warnings(result, decision))
    added = [warning for warning in found if warning_key(warning) not in held]
    if added:
        result = dataclasses.replace(result, warnings=(*result.warnings, *added))
    if decision.scope is None:
        return result
    return dataclasses.replace(result, scope_choices=decision.scope)


async def _with_composite_preview(result: RegionResult, state: ResolveState) -> RegionResult:
    """`result` with its composite's component plans and preview.

    The preview uses the part's existing leg permit, since acquiring another could deadlock. Never
    wait for `concurrency.continuation_semaphore` holding one of its permits.
    """
    if not isinstance(result.pending_preview, CompositePreview):
        return result
    return await settled_composite(
        result,
        embed=state.include_observations,
        plans_semaphore=continuation_semaphore(),
        preview_semaphore=None,
    )


def _stated_warnings(result: RegionResult, decision: ScopeDecision) -> tuple[Warning, ...]:
    spec_id = result.spec.spec_id
    return stated_scope_warnings(
        spec_id,
        decision.scope,
        facts=decision.facts,
        withheld=carries_withheld(spec_id, (*result.warnings, *decision.warnings)),
    )


def merged_scope_choices(
    merged: RegionResult,
    group: Sequence[RegionResult],
    *,
    coverage: CoverageSnapshot,
    identity_version: IdentityVersion,
) -> ScopeDecision | None:
    """The scope decision of a same-shape merge, built as a resubmit of the merged identity builds
    it.

    A stated entry a member left out is judged again under the merged identity. `None` when there is
    nothing to state.
    """
    scopes = [region.scope_choices for region in group if region.scope_choices is not None]
    if not scopes:
        return None
    spec = merged.spec
    identity = spec.definition.identity
    entries = _union(entry for scope in scopes for entry in scope.entries)
    stated = _union(
        dropped.entry
        for scope in scopes
        for dropped in scope.dropped_entries
        if dropped.code == STATED_CHOICE_NOT_APPLIED
    )
    basis = identity_basis_record(identity, get_index(), entries)
    facts = scope_facts(
        spec,
        identity_version=identity_version,
        operations=merged.operations,
        excluded=merged.excluded_sources,
        coverage=coverage,
    )
    built = build_part_scope(
        base=identity,
        entries=entries,
        records={} if basis is None else {"measure_basis": basis},
        facts=facts,
        read=stated,
        refuse=False,
    )
    assert isinstance(built, PartScope)
    composite = binds_composite(built.compiled.identity.model_dump(mode="json", include={"facets"}))
    scope = answer_scope(built, spec_id=spec.spec_id, composite=composite)
    if scope is None:
        return None
    return ScopeDecision(spec_id=spec.spec_id, facts=facts, scope=scope, composite=composite)


def _union(entries: Iterable[Entry]) -> list[Entry]:
    union: list[Entry] = []
    for entry in entries:
        if entry not in union:
            union.append(entry)
    return union


def _stating_unevaluated(result: RegionResult, state: ResolveState) -> RegionResult:
    """State `alternates_unevaluated` and note a lost read, which keeps the part out of the response
    cache.
    """
    if not state.unevaluated_alternates:
        return result
    assert state.alternates_presence_failure is not None
    note_degraded_read("alternate presence", unfinished=state.alternates_may_answer_later)
    warning = alternates_unevaluated_warning(state.alternates_presence_failure)
    return dataclasses.replace(result, warnings=(*result.warnings, warning))


@dataclasses.dataclass(slots=True)
class _DefaultPassStarted:
    """Whether a reading of the part started the default-after-others pass, which runs once per
    part.
    """

    started: bool = False
    party_withdrawn: bool = False
    failed: bool = False
    unfinished: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _DefaultAfterOthers:
    """The scope the default-after-others pass reads under, and our shape's datasets and last year."""

    scope: SourceScope
    defaults: tuple[str, ...]
    last_year: int


def _default_after_others_plan(
    result: RegionResult, first: ResolveState
) -> _DefaultAfterOthers | str:
    """The default-after-others pass to run after `result`, or why none runs.

    It needs `no_observations` for a window starting after our family's last year, a part naming no
    source or code, and a `default_after_others` family with data in the window. The code index
    decides those families, so recall missing them does not matter.
    """
    elected = first.shape_draft
    if result.status != "no_data" or result.no_data_reason != "no_observations":
        return "no_observations_absent"
    if elected is None or not elected.datasets:
        return "no_elected_dataset"
    if (first.scope is not None and first.scope.named) or first.source_code is not None:
        return "source_named"
    window = requested_window(first.date_request)
    start = None if window is None else window.start_year
    if window is None or start is None:
        return "no_start_year"
    last = max(years_held_anywhere(first, elected), default=None)
    if last is None:
        return "default_years_unknown"
    if last >= start:
        return "default_holds_window"
    first_year, end = start, window.end_year
    index = get_index()
    family = shape_family(elected, index)
    if family is None:
        return "no_elected_family"

    def reaches(late: IndexFamily) -> bool:
        return any(
            year >= first_year and (end is None or year <= end)
            for year in variables_years_held_anywhere(first, [row.dcid for row in late.rows])
        )

    datasets = sorted(
        {
            dataset
            for late in late_families_of(family, index=index)
            if reaches(late)
            for dataset in late.datasets
        }
    )
    if not datasets:
        return "no_late_dataset"
    mentions = (
        *(() if first.scope is None else first.scope.mentions),
        *(SourceMention(ref=dataset) for dataset in datasets),
    )
    catalogue = first.request_catalogue
    if catalogue is None:
        return "no_catalogue"
    try:
        scope = compile_sources(
            mentions,
            catalogue=catalogue,
            pointers=[f"/sources/{i}" for i in range(len(mentions))],
            refuse_empty=False,
        )
    except EngineInputError:
        return "scope_refused"
    if not isinstance(scope, SourceScope) or not scope.allowed:
        return "scope_empty"
    return _DefaultAfterOthers(scope=scope, defaults=tuple(elected.datasets), last_year=last)


async def _default_after_others(
    result: RegionResult,
    *,
    first: ResolveState,
    deadline: float | None,
    scoped_state: Callable[[SourceScope, float | None], ResolveState],
    started: _DefaultPassStarted,
) -> RegionResult:
    """`result`, or the answer of a pass over the datasets that publish years after our shape's
    last.

    Its answer stands only when definite, undoubted, on shared measure values, applying what the
    question named and with no refusing departure. A dropped pass's lost reads are handed on as cut,
    so no cache stores the part without degrading it.

    It runs once per part, and not after a withdrawn party reading, since it would drop the party.
    Failures leave `result` standing; cancellation propagates.
    """
    # A mark left by a stopped plan or deadline of another reading says nothing of this one.
    started.failed = started.unfinished = False
    try:
        plan = _default_after_others_plan(result, first)
    except Exception as exc:
        logger.exception("the default-after-others plan of part %d failed", first.variable_index)
        note_lost_read("default-after-others pass", exc, cut=True)
        started.failed = True
        return result
    if isinstance(plan, str):
        _log_default_after_others(first, result, outcome=f"skipped:{plan}")
        return result
    if started.party_withdrawn:
        started.failed = True
        _log_default_after_others(first, result, outcome="skipped:party_withdrawn")
        return result
    bound = None if deadline is None else deadline - _UN_PASS_RESERVE_S
    if bound is not None and time.monotonic() >= bound:
        _log_default_after_others(first, result, outcome="skipped:deadline")
        note_lost_read(
            "default-after-others pass", TimeoutError("no time left for the pass"), cut=True
        )
        started.failed = started.unfinished = True
        return result
    started.started = True
    state = scoped_state(plan.scope, bound)
    reads = DegradedReads()
    second: RegionResult | None = None
    facts: tuple[DepartureFact, ...] = ()
    t0 = now_ms()
    try:
        with recording_degraded_reads(into=reads):
            async with asyncio.timeout(None if bound is None else bound - time.monotonic()):
                with scoped_reads(plan.scope.provenances):
                    await _phase_recall(state)
                    second = await _run_phases(state)
        facts, outcome = _defaulted_facts(second, first=first, state=state, plan=plan)
    except Exception as exc:
        started.failed = True
        withdrawn = isinstance(exc, PartyReadingWithdrawn)
        outcome = "kept:party_reading_withdrawn" if withdrawn else f"error:{type(exc).__name__}"
        _log_default_after_others(first, result, outcome=outcome, ms=now_ms() - t0)
        if isinstance(exc, _UPSTREAM_FAILURES):
            started.unfinished = may_answer_later(exc)
            note_degraded_read("default-after-others pass", unfinished=started.unfinished)
        elif not withdrawn and not isinstance(exc, _REQUEST_REFUSALS):
            logger.exception(
                "the default-after-others pass of part %d failed", first.variable_index
            )
            note_lost_read("default-after-others pass", exc, cut=True)
        carry(DegradedReads(cut=[*reads.reads, *reads.cut]))
        return result
    finally:
        if state.un_leg is not None:
            state.un_leg.task.cancel()
    _log_default_after_others(first, result, outcome=outcome, ms=now_ms() - t0)
    if not facts:
        carry(DegradedReads(cut=[*reads.reads, *reads.cut]))
        if reads.unfinished and second.status == "no_data":
            started.failed = started.unfinished = True
        chosen, inferred, warnings = result, result.inferred_facts, result.warnings
    else:
        carry(reads)
        unavailable = tuple(
            warning
            for warning in result.warnings
            if warning.code == UN_SYSTEM_UNAVAILABLE and warning not in second.warnings
        )
        chosen, inferred = second, (*second.inferred_facts, *facts)
        warnings = (*second.warnings, *unavailable)
    timing = dict(result.timing_by_step)
    for step, ms in second.timing_by_step.items():
        timing[step] = timing.get(step, 0) + ms
    return dataclasses.replace(
        chosen,
        inferred_facts=inferred,
        warnings=warnings,
        timing_by_step=timing,
        llm_usage=sum_usage(result.llm_usage, second.llm_usage),
    )


def _defaulted_facts(
    second: RegionResult,
    *,
    first: ResolveState,
    state: ResolveState,
    plan: _DefaultAfterOthers,
) -> tuple[tuple[DepartureFact, ...], str]:
    """The departures `second` includes if it stands in place of our answer, or none, and the logged
    outcome.
    """
    if second.status != "definite":
        return (), f"kept:{second.status}/{second.no_data_reason}"
    if _pick_doubted(state):
        return (), "kept:doubted"
    ours = elected_measure_values(first.shape_draft, first.bindings)
    theirs = elected_measure_values(state.shape_draft, state.bindings)
    if ours is None or theirs is None:
        return (), "kept:measure_unknown"
    elected = state.shape_draft
    if elected is None or not _applies_bindings(first, state.bindings, elected):
        return (), "kept:binding_dropped"
    if departed := _refusing_departures(second):
        return (), f"kept:departed:{','.join(departed)}"
    shown = join_labels([source_label(dataset) for dataset in elected.datasets or ()])
    if not shown:
        return (), "kept:no_dataset"
    defaulted = dataset_defaulted(
        shown=shown,
        defaulted_from=[source_label(dataset) for dataset in plan.defaults],
        last_year=plan.last_year,
    )
    if ours.values == theirs.values:
        return (defaulted,), "answered"
    asked = measure_label_for_partition(ours).text
    answered = measure_label_for_partition(theirs).text
    if asked is None or answered is None:
        return (), "kept:measure_unlabelled"
    return (measure_shown_instead(read=asked, shown=answered), defaulted), "answered:measure"


def _applies_bindings(
    first: ResolveState, theirs: Sequence[SlotBindingDraft], shape: ShapeDraft
) -> bool:
    """Whether `theirs` binds, to the same codes, every property the question named that `shape`
    declares.

    Values the engine bound name nothing the question asked.
    """
    named = first.question_named_properties()
    declared = {key.property_dcid for key in shape.slot_keys if key.property_dcid is not None}
    bound = {
        binding.property_dcid: frozenset(binding.value_dcids)
        for binding in theirs
        if binding.kind in ("value", "set") and binding.property_dcid is not None
    }
    return all(
        bound.get(binding.property_dcid) == frozenset(binding.value_dcids)
        for binding in first.bindings
        if binding.kind in ("value", "set")
        and binding.property_dcid in named
        and binding.property_dcid in declared
    )


def _refusing_departures(result: RegionResult) -> tuple[str, ...]:
    """Every raised fact counts, since which warnings the envelope keeps is not yet known."""
    facts = [
        *result.departure_facts.values(),
        *result.inferred_facts,
        *(fact for spec in result.specs for fact in spec_departure_facts(spec, operations=())),
    ]
    return tuple(dict.fromkeys(fact.code for fact in facts if fact.code in REFUSING_DEPARTURES))


_SKIPPED_BEFORE_LATE_WINDOW: Final = frozenset(
    {
        "skipped:no_observations_absent",
        "skipped:no_elected_dataset",
        "skipped:source_named",
        "skipped:no_start_year",
        "skipped:default_years_unknown",
        "skipped:default_holds_window",
    }
)


def _log_default_after_others(
    first: ResolveState, result: RegionResult, *, outcome: str, ms: int = 0
) -> None:
    logger.log(
        logging.DEBUG if outcome in _SKIPPED_BEFORE_LATE_WINDOW else logging.INFO,
        "default_after_others part=%d status=%s/%s outcome=%s ms=%d",
        first.variable_index,
        result.status,
        result.no_data_reason,
        outcome,
        ms,
    )


async def _fill_gap(
    result: RegionResult,
    *,
    first: ResolveState,
    deadline: float | None,
    un_state: Callable[[float | None], ResolveState],
) -> RegionResult:
    """`result`, or the UN pass's answer where the UN System Data Commons may fill its gap.

    The UN pass runs when ours is `no_data` or doubted, over the UN leg's shapes, less ours when it
    had no observations or was doubted, and ends `_UN_PASS_RESERVE_S` before `deadline`.

    A UN leg or pass that failed upstream leaves ours standing with `un_system_unavailable`, marked
    `search_unfinished` if a retry may succeed. Refusals of the whole request propagate, and other
    failures are logged defects that leave a cut read noted, so nothing is cached.

    After a doubted answer, a UN pass whose binder also doubts ends after its bind.
    """
    bound = None if deadline is None else deadline - _UN_PASS_RESERVE_S
    merged = first.un_pool
    skip = _un_pass_skip(result, first)
    if merged is not None and merged.missed is not None:
        _log_gap_fill(first, result, un_pass="skipped:un_unavailable")
        unfinished = skip is None and not merged.refused
        return _with_un_search_warning(result, merged.missed, unfinished=unfinished)
    leg = first.un_leg
    if skip is not None or leg is None:
        # A part that ended before derivation started no UN leg.
        _log_gap_fill(first, result, un_pass=f"skipped:{skip or 'no_un_leg'}")
        return result
    pool = merged if merged is not None else await un_pool_shapes(leg, bound=bound)
    if pool.missed is not None:
        _log_gap_fill(first, result, un_pass="skipped:un_unavailable")
        return _with_un_search_warning(result, pool.missed, unfinished=not pool.refused)
    doubted = _doubted(result, first)
    shapes = _unseated_un_shapes(first) if merged is not None and doubted else pool.shapes
    elected = first.shape_draft
    if (result.no_data_reason == "no_observations" or doubted) and elected is not None:
        read = set(elected.sv_arc_facts or {})
        shapes = [
            shape
            for shape in shapes
            if shape.shape_id != elected.shape_id or not set(shape.sv_arc_facts or {}) <= read
        ]
    if not shapes:
        _log_gap_fill(first, result, un_pass="skipped:no_un_shapes")
        return result
    if bound is not None and time.monotonic() >= bound:
        _log_gap_fill(first, result, un_pass="skipped:deadline")
        return _with_un_search_warning(result, _UN_PASS_INCOMPLETE, unfinished=True)

    # The leg's reads bear on the answer only if the UN pass runs over shapes our menu lacked.
    if merged is None:
        note_un_unserved(pool.unserved)
        carry(pool.lost)
    state = un_state(bound)
    state.rcl = first.rcl
    state.shapes_found = shapes
    # A measure the words do not name needs the UN specs to compare, so that pass runs to its end.
    ends_on_doubt = doubted and not result.elected_measure_unnamed
    t0 = now_ms()
    try:
        async with asyncio.timeout(None if bound is None else bound - time.monotonic()):
            second = await _run_phases(state, ends_on_doubt=ends_on_doubt)
    except Exception as exc:
        _log_gap_fill(
            first,
            result,
            un_pass=f"error:{type(exc).__name__}",
            un_ms=now_ms() - t0,
        )
        if isinstance(exc, _REQUEST_REFUSALS):
            raise
        if isinstance(exc, _UPSTREAM_FAILURES):
            return _with_un_search_warning(
                result, _UN_PASS_INCOMPLETE, unfinished=may_answer_later(exc)
            )
        logger.exception("the UN pass of part %d failed", first.variable_index)
        note_lost_read("UN pass", exc, cut=True)
        return _unproven_no_measure(
            dataclasses.replace(result, source_unsearched=result.status == "no_data")
        )
    un_elected = state.shape_draft
    un_doubted = _pick_doubted(state)
    ended = ends_on_doubt and un_doubted
    _log_gap_fill(
        first,
        result,
        un_pass="ended:doubted" if ended else f"ran:{second.status}/{second.no_data_reason}",
        un_ms=now_ms() - t0,
    )
    un_score = None if un_elected is None else un_elected.measured_score
    un_weak = _representative_score_is_weak(un_score)
    # A UN answer that matches the phrase only weakly has no better claim than our `alternate_match`,
    # which has data at the place.
    displaces_alternate = result.alternate_match is None or (un_elected is not None and not un_weak)
    answers = (
        second.status in ("definite", "candidates")
        and displaces_alternate
        and not (doubted and un_doubted)
    )
    refused = result.status == "no_data" and second.status == "no_data"
    offers_alternate = (
        refused and second.alternate_match is not None and result.alternate_match is None
    )
    # A UN refusal that matched a variable says more than our `variable_not_resolved`, unless its
    # score is weak or unmeasured.
    matched_further = (
        refused
        and result.no_data_reason == "variable_not_resolved"
        and second.no_data_reason != "variable_not_resolved"
        and un_score is not None
        and not un_weak
    )
    chosen = second if answers or offers_alternate or matched_further else result
    timing = dict(result.timing_by_step)
    for step, ms in second.timing_by_step.items():
        timing[step] = timing.get(step, 0) + ms
    other = result if chosen is second else second
    carried = (
        ()
        if chosen.alternates_left_out
        else tuple(w for w in other.warnings if w.code == ALTERNATES_UNEVALUATED)
    )
    # The words name no measure only when neither pass found one they name.
    other_unnamed = other.no_measure_matched or other.elected_measure_unnamed
    our_decision = first.bind_decision
    return dataclasses.replace(
        chosen,
        warnings=(*chosen.warnings, *carried),
        timing_by_step=timing,
        llm_usage=sum_usage(result.llm_usage, second.llm_usage),
        no_measure_matched=chosen.no_measure_matched and other_unnamed,
        elected_measure_unnamed=chosen.elected_measure_unnamed and other_unnamed,
        closest_only=un_doubted and our_decision is not None and our_decision.none_first,
    )


def _pick_doubted(state: ResolveState) -> bool:
    return state.bind_decision is not None and state.bind_decision.none_first


def _doubted(result: RegionResult, first: ResolveState) -> bool:
    """Only the resolution without party words counts: a UN answer binds no party."""
    return (
        result.status in ("definite", "candidates")
        and first.party_words_off
        and _pick_doubted(first)
    )


def _un_pass_skip(result: RegionResult, first: ResolveState) -> str | None:
    """Why the UN pass does not run after our answer, or `None` when it runs.

    Request-entity refusals, `source_ambiguous` and code-pinned parts stand, as do parts whose scope
    leaves out the UN. A part naming a UN source still reaches it.
    """
    if result.status != "no_data":
        if not _doubted(result, first):
            return "answered"
        merged = first.un_pool
        if merged is not None and merged.missed is None and not _unseated_un_shapes(first):
            return "merged"
    if result.no_data_reason in _ENTITY_TERMINALS:
        return "entity"
    if result.no_data_reason == "source_ambiguous":
        return "source_ambiguous"
    if first.source_code is not None:
        return "source_code"
    if first.scope_settled or not allows_un_system(first.scope):
        return "source_scope"
    return None


def _unseated_un_shapes(first: ResolveState) -> list[ShapeDraft]:
    """UN pool shapes merged onto our menu that were not seated, so the binder never saw them."""
    merged = first.un_pool
    if merged is None:
        return []
    seated = {shape.shape_id for shape in first.capped_shapes}
    return [shape for shape in merged.shapes if shape.shape_id not in seated]


def _with_un_search_warning(
    result: RegionResult, message: str, *, unfinished: bool
) -> RegionResult:
    """`unfinished` marks `search_unfinished`: asking again may fill or replace `result`."""
    warning = Warning(code=UN_SYSTEM_UNAVAILABLE, severity="warn", message=message)
    return _unproven_no_measure(
        dataclasses.replace(
            result,
            warnings=(*result.warnings, warning),
            search_unfinished=unfinished,
        )
    )


def _unproven_no_measure(result: RegionResult) -> RegionResult:
    """A UN pass that did not finish proves neither that no measure matched nor that it was unnamed."""
    return dataclasses.replace(result, no_measure_matched=False, elected_measure_unnamed=False)


def _log_gap_fill(
    first: ResolveState, result: RegionResult, *, un_pass: str, un_ms: int = 0
) -> None:
    elected = first.shape_draft
    bind = first.bind_result
    merged = first.un_pool
    logger.info(
        "gap_fill part=%d status=%s/%s pool=%s un_pass=%s un_ms=%d bind_asked=%s un_merged=%s "
        "doubted=%s",
        first.variable_index,
        result.status,
        result.no_data_reason,
        "-" if elected is None else elected.pool,
        un_pass,
        un_ms,
        "true" if bind is not None and bind.ask is not None else "false",
        "true" if merged is not None and merged.missed is None else "false",
        "true" if _doubted(result, first) else "false",
    )


def _stating_idle_exclusions(result: RegionResult, state: ResolveState) -> RegionResult:
    """Warn `query_qualifier_dropped` for each excluding source mention that removed nothing."""
    if state.scope is None:
        return result
    stated = (result.scope_choices, *(spec.resolved.scope_choices for spec in result.specs))
    state.scope = with_withheld_composites(state.scope, stated)
    words = idle_exclusion_words(state.scope)
    if not words:
        return result
    warned = idle_exclusion_warnings(state.scope)
    return dataclasses.replace(
        result, warnings=(*result.warnings, *warned), idle_exclusions=tuple(words)
    )


def _stating_noted_words(result: RegionResult, state: ResolveState) -> RegionResult:
    """State each dataset's note on the words of the part it serves. A refusal states none."""
    if result.status not in ("definite", "candidates"):
        return result
    words = question_noted_words(state)
    if not words:
        return result
    scoped = result.status == "candidates"
    # An unscoped note is the same warning on every spec, so it is stated once.
    noted = tuple(
        {
            (warning.message, warning.spec_id): warning
            for spec in result.specs
            for warning in noted_warnings(spec, words, spec_id=spec.spec_id if scoped else None)
        }.values()
    )
    return dataclasses.replace(result, warnings=(*result.warnings, *noted))


async def _run_phases(state: ResolveState, *, ends_on_doubt: bool = False) -> RegionResult:
    """Run `_PHASES` until one returns a terminal result, then cancel queued reads.

    Reads are scoped to the part's sources only once the menu stands. With `ends_on_doubt`, a pass
    whose binder doubts its pick ends before election as `variable_not_resolved`, which is not an
    answer to serve.
    """
    scoped = False
    settled = False
    unbooked: dict[str, int] = {}
    try:
        with ExitStack() as reads:
            for phase in _PHASES:
                name = phase.__name__.removeprefix("_phase_")  # ty: ignore[missing-attribute]
                enter_phase(name, pool=state.pool)
                t0, booked_before = now_ms(), booked_ms(state)
                try:
                    result = await phase(state)
                except _REQUEST_REFUSALS:
                    # Once bindings are final, an elected answer leaving terms unmet refuses on them
                    # instead.
                    if not settled:
                        raise
                    await judge_coverage(state)
                    if not refusal_terms(state, state.shape_draft, state.bindings):
                        raise
                    result = await refuse_unread_answer(state)
                except FamilyUnplaced as exc:
                    logger.warning("answer placed in no dataset family: %s", exc)
                    result = state.no_data("facet_not_available", llm_usage=state.var_usage)
                if (
                    result is not None
                    and settled
                    and state.judgement is None
                    and result.status in ("no_data", "unsupported")
                ):
                    await judge_coverage(state)
                    result = await settle_unjudged_refusal(state, result)
                if result is None and phase is _phase_materialise:
                    await judge_coverage(state)
                book_unbooked_time(
                    state,
                    unbooked,
                    f"phase_{name}",
                    elapsed=now_ms() - t0,
                    booked=booked_ms(state) - booked_before,
                )
                if result is None:
                    settled = settled or phase is _phase_settle
                    if ends_on_doubt and _pick_doubted(state):
                        return state.no_data("variable_not_resolved", llm_usage=state.var_usage)
                else:
                    # Only a vetted election can report qualifier matches.
                    every_member = (
                        every_member_phrases(
                            result, state.dropped_qualifier_phrases, query=state.role_query
                        )
                        if state.shape_draft is not None
                        else {}
                    )
                    admitted = _admitted_phrases(state, result, every_member)
                    # Requirements depart here only, once, on the final answer.
                    log_would_refuse(state, result)
                    result = await with_suggested_places(result, state)
                    result = _stating_unevaluated(
                        dataclasses.replace(
                            with_requirement_departures(
                                result, state.requirements, state.judgement
                            ),
                            admitted_qualifier_phrases=admitted,
                            met_exclusions=(
                                state.judgement.met_exclusions()
                                if state.judgement is not None
                                else frozenset()
                            ),
                            every_member_axes=frozenset(every_member.values()),
                            named_measure=named_measure_values(
                                state.measure_query_matches, state.scope_selection
                            ),
                            timing_by_step={**result.timing_by_step, **unbooked},
                            entity_words=group_request_names(state),
                            entity_refs=bound_entity_refs(state),
                            listed_axes=frozenset(state.whole_listed.values()),
                            binder_awaited=phase not in _BINDER_FREE_PHASES,
                            inferred_facts=(
                                tuple(state.inferred_facts) if result.status == "definite" else ()
                            ),
                            whole_named=dict(state.whole_named),
                        ),
                        state,
                    )
                    result = _stating_currencies(result, state)
                    answered = _stating_idle_exclusions(
                        _with_scope_choices(_stating_unpublished_wholes(result, state)), state
                    )
                    if (refused := unserved_scope_refusal(answered)) is not None:
                        return _with_pass_facts(refused, state)
                    previewed = await _with_composite_preview(answered, state)
                    return _with_pass_facts(_stating_noted_words(previewed, state), state)
                if state.capped_shapes and state.scope is not None and not scoped:
                    reads.enter_context(scoped_reads(state.scope.provenances))
                    scoped = True
        raise AssertionError("_phase_outcome is terminal")
    finally:
        _cancel_queued_reads(state)
        enter_phase("end_related_reads", pool=state.pool)
        await _end_related_reads(state)


def _stating_currencies(result: RegionResult, state: ResolveState) -> RegionResult:
    if state.currency_reading is None or result.status in ("no_data", "unsupported"):
        return result
    warnings = state.currency_reading.warnings(state.bindings)
    return dataclasses.replace(result, warnings=(*result.warnings, *warnings))


def _with_pass_facts(result: RegionResult, state: ResolveState) -> RegionResult:
    return dataclasses.replace(
        result, elected_measure_unnamed=elected_measure_unnamed(state, result)
    )


def _admitted_phrases(
    state: ResolveState, result: RegionResult, every_member: Mapping[str, RoleAxis]
) -> frozenset[str]:
    """The phrases `result` admits, which no dropped-qualifier warning names."""
    if state.shape_draft is None:
        return _refused_pinned_phrases(state, result) | _currency_phrases(state)
    return (
        _admitted_qualifier_phrases(state.admitted_qualifiers, state.qualifiers)
        | state.satisfied_measure_phrases
        | met_measure_phrases(state.judgement)
        | state.elected_tie_phrases
        | state.applied_dropped_qualifier_phrases
        | unbinding_phrases(state.requirements)
        | state.slot_default_phrases
        | state.headline_phrases
        | frozenset(every_member)
        | listed_breakdown_phrases(result.specs, state.dropped_qualifier_phrases)
        | _currency_phrases(state)
    )


def _currency_phrases(state: ResolveState) -> frozenset[str]:
    reading = state.currency_reading
    if reading is None:
        return frozenset()
    return frozenset(
        normalize(phrase) for phrase in state.dropped_qualifier_phrases if reading.states(phrase)
    )


def _refused_pinned_phrases(state: ResolveState, result: RegionResult) -> frozenset[str]:
    if result.no_data_reason != "qualifier_not_bound":
        return frozenset()
    return frozenset(
        match.phrase
        for interpretation in state.interpretations.interpretations
        for match in interpretation.pinned_codes
    )


def _cancel_queued_reads(state: ResolveState) -> None:
    for walk in state.alternate_walks.values():
        walk.cancel()
    if state.countries_listing is not None:
        state.countries_listing.cancel()


async def _end_related_reads(state: ResolveState) -> None:
    """Wait for the related-measures reads so none outlives the answer; cancel them if the pass is
    being cancelled.
    """
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        cancel_related_reads(state.related_reads)
    else:
        await settle_related_reads(state.related_reads)


# `_PHASES` follows `NO_DATA_RESOLUTION_ORDER`: each phase mints reasons ranked after earlier ones,
# so the first terminal is the earliest applicable.
#
# The exception is `entity_set_too_large` for an elected shape, since the count depends on its
# roles, so `variable_not_resolved` wins.
#
# A later refusal that judged no answer gives way to `qualifier_not_bound` when the elected answer
# leaves terms unmet.
#
# `resolve_variable` runs `_phase_recall` once, before these.
_PHASES: tuple[Callable[[ResolveState], Awaitable[RegionResult | None]], ...] = (
    _phase_resolve_places,
    _phase_check_entities,
    _phase_derive_shapes,
    _phase_prune_and_rank,
    _phase_bind,
    _phase_settle,
    _phase_place_bindings,
    _phase_facet_requests,
    _phase_unit_hold_shape,
    _phase_materialise,
    _phase_outcome,
)

# Phases that call no binder, so their terminals are decided before any reading is offered.
_BINDER_FREE_PHASES = frozenset(
    {_phase_resolve_places, _phase_check_entities, _phase_derive_shapes}
)
