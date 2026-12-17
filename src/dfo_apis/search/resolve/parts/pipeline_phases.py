from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import ExitStack
from typing import Final

from dfo_apis.search.binding.source_code import SeriesCodeMembers, pin_binding
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import elects_within
from dfo_apis.search.families.values.measure_families import shape_family
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import SourceMention
from dfo_apis.search.models.parts.asked import AskedReading
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.refusing_departures import REFUSING_DEPARTURES
from dfo_apis.search.render.facts.departure_fact import DepartureFact, StatedDirection
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.resolve.answer.asked import named_measure_values, noted_warnings
from dfo_apis.search.resolve.answer.candidates.admission import alternates_unevaluated_warning
from dfo_apis.search.resolve.answer.candidates.phase_place_materialise import (
    _phase_materialise,
    refuse_unread_answer,
)
from dfo_apis.search.resolve.answer.candidates.place_bindings import (
    _phase_facet_requests,
    _phase_place_bindings,
)
from dfo_apis.search.resolve.answer.composite_answer import CompositeRelaunch, settled_composite
from dfo_apis.search.resolve.answer.phase_answer import _phase_outcome
from dfo_apis.search.resolve.answer.phase_shared import settle_unjudged_refusal
from dfo_apis.search.resolve.answer.refusals import _unsupported
from dfo_apis.search.resolve.answer.withheld import elected_series
from dfo_apis.search.resolve.election.phase_election import (
    _phase_settle,
    judge_coverage,
    log_would_refuse,
)
from dfo_apis.search.resolve.election.phase_intake import (
    _phase_check_entities,
    _phase_derive_shapes,
    _phase_resolve_places,
)
from dfo_apis.search.resolve.election.rank_bind.house_shapes import exclusion_records
from dfo_apis.search.resolve.election.rank_bind.phase import _phase_bind, _phase_prune_and_rank
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import (
    _admitted_qualifier_phrases,
    question_noted_words,
)
from dfo_apis.search.resolve.election.requirements import (
    met_measure_phrases,
    refusal_terms,
    unbinding_phrases,
    with_requirement_departures,
)
from dfo_apis.search.resolve.election.source_choice import (
    answer_provenances,
    idle_exclusion_warnings,
    idle_exclusion_words,
    with_withheld_composites,
)
from dfo_apis.search.resolve.election.vetted_reply import elected_measure_unnamed
from dfo_apis.search.resolve.facets.filters import identity_unit_hold, unit_binding_unheld
from dfo_apis.search.resolve.facets.scope_decision import (
    ScopeDecision,
    carries_withheld,
    stated_scope_warnings,
)
from dfo_apis.search.resolve.grounding.related_read import (
    cancel_related_reads,
    settle_related_reads,
)
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.places.place_roles import (
    bound_entity_refs,
    group_request_names,
    undirected_set,
)
from dfo_apis.search.resolve.places.wholes.coverage_series import (
    elected_measure_values,
    requested_window,
    variables_years_held_anywhere,
    years_held_anywhere,
)
from dfo_apis.search.resolve.places.wholes.whole_totals import stating_wholes
from dfo_apis.search.resolve.records.envelope import now_ms
from dfo_apis.search.resolve.records.phase_timing import book_unbooked_time, booked_ms
from dfo_apis.search.resolve.records.result import (
    RegionResult,
    every_member_phrases,
    unserved_scope_refusal,
)
from dfo_apis.search.resolve.records.spec.spec_build import measure_label_for_partition
from dfo_apis.search.retrieval.clients.graph import late_families_of
from dfo_apis.search.retrieval.units.departures import (
    dataset_defaulted,
    measure_shown_instead,
    spec_departure_facts,
    warning_key,
)
from dfo_apis.search.runtime.budgets.concurrency import continuation_semaphore
from dfo_apis.search.runtime.budgets.deadline import cancel_trailing_tasks
from dfo_apis.search.runtime.budgets.leg_phase import enter_phase
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    DefaultScopeIndexSourcedError,
    EngineInfraError,
    EngineInputError,
)
from dfo_apis.search.scope.sources import (
    SourceScope,
    compile_sources,
    read_provenances,
    source_label,
)
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.indexes.binding.catalogue import scoped_reads
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyWord
from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitHold
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

logger = logging.getLogger(__name__)


# No-data reasons about the request's entities. The UN pass fills a gap in our variables,
# so it does not run after these.
_ENTITY_TERMINALS: Final = frozenset(
    {"entity_not_resolved", "entity_ambiguous", "entity_set_too_large", "entity_role_not_admitted"}
)


# The UN pass ends this long before the request deadline. The fan-out cancels a leg still
# running at the deadline and serves a placeholder in place of its answer, so the leg needs
# this time to unwind the cancelled pass, run the `withheld_by_registry` re-read (one facet
# read, which the graph's periodic stall can delay for 2 to 4 s) and queue our pass's
# answer.
_UN_PASS_RESERVE_S: Final = 3.0


# Failures that mean an upstream read failed or hit a capacity limit. In the UN pass each
# leaves our pass's answer standing with `un_system_unavailable`. Any other exception there
# is a defect, logged with its traceback, and leaves our answer standing unwarned. In a
# party reading each is a failed read, noted as degraded when the reading is withdrawn
# (`resolve_variable`).
_UPSTREAM_FAILURES: Final = (
    EngineInfraError,
    TimeoutError,
    errors.GraphReadError,
    errors.GraphCapExceededError,
    SdmxCapExceededError,
)


# Refusals of the whole request that a pass raises on purpose (`_fill_gap`).
_REQUEST_REFUSALS: Final = (
    DefaultScopeIndexSourcedError,
    *RATE_TABLE_REFUSALS,
)


_UN_PASS_INCOMPLETE: Final = (
    "The search over the UN System Data Commons' variables did not complete; "
    "candidates come from our Data Commons only."
)


def binds_each_party(result: RegionResult, named: Sequence[PartyWord]) -> bool:
    """Whether `result` answers and every Spec binds the party of one of `named`
    alone on that word's axis."""
    return bool(result.specs) and all(
        any(spec.definition.identity.entities.get(word.axis) == [word.party] for word in named)
        for spec in result.specs
    )


def _read_scope(
    source_scope: SourceScope | None, source_code: SeriesCodeMembers | None
) -> frozenset[str] | None:
    """The provenances every read of a part admits from its start (`scoped_reads`): the
    members of the dataset that files the part's publisher code (`SeriesCodeMembers.provenance`,
    `source_scope.read_provenances`), which its source mentions allow
    (`source_code.compile_part_code`). Else the ones a part naming a source allows
    (`SourceScope.provenances`); else none, for a part that names no source or only excludes
    some."""
    if source_code is not None:
        return read_provenances({source_code.provenance}, code_index=get_index())
    if source_scope is not None and source_scope.named:
        return source_scope.provenances
    return None


def _pin_scope(
    scope: SourceScope | None, source_code: SeriesCodeMembers | None
) -> SourceScope | None:
    """The scope under which each answer's identity binds the datasets that served it
    (`ResolveState.pin_scope`): the pass's source scope where the part names or excludes a
    source. For a part naming only a publisher code, use the dataset that files it
    (`SeriesCodeMembers.provenance`), so the identity binds it as a part naming that source
    does. Else none."""
    if scope is not None:
        return scope
    if source_code is not None:
        return SourceScope(allowed=frozenset({source_code.provenance}), named=True)
    return None


def _unit_hold(source_code: SeriesCodeMembers | None) -> UnitHold | None:
    """Apply the publisher code's unit pin to every read (`unit_held_reads`). Use the
    same unit binding as the minted identity (`facets.identity_unit_hold`,
    `source_code.pin_binding`) for the code's variables (`SeriesCodeMembers.dcids`).
    Reads of other variables keep all units. Return `None` for a part without a pin or for a
    national-currency pin on a role other than `observationAbout`, which the shape phase
    refuses (`_phase_unit_hold_shape`). Raises a retryable `EngineInfraError` for a
    national-currency pin with no conversion catalogue loaded."""
    if source_code is None or source_code.unit is None:
        return None
    binding = pin_binding(source_code.unit)
    if unit_binding_unheld(binding) is not None:
        return None
    return identity_unit_hold(binding, stat_vars=source_code.dcids)


_SUBJECT_ROLE: Final = "observationAbout"


async def _phase_unit_hold_shape(state: ResolveState) -> RegionResult | None:
    """Refuse `facet_binding_unsupported` for a part whose publisher code pins a unit
    (`_unit_hold`) when the elected shape is role-bearing or a national-currency pin names
    a role other than the subject's. The unit filter admits facets by place, which a role-bearing
    read does not reach through. Every declared pin is subject-only."""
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
    """`result`, or the refusal of a part whose publisher code named its statistical variables
    (`ResolveState.source_code`) and one of whose Specs mints an identity whose Datasets
    mint serves statistical variables outside them, or ones the code index does not resolve in memory
    (`bound_values.elects_within`), or that binds a provenance outside the dataset that files
    the code and its members (`source_choice.answer_provenances`,
    `CodeIndex.provenances_of`). The orchestrator fetches the Spec by its spec_id,
    so such an answer would serve data outside the code's scope. A code that shares its
    statistical variables answers only when it pins a unit (`source_code.compile_part_code`), and every
    Spec of such a part binds its unit facet to the pin (`ResolveState.code_unit`), so the
    unit does not need any check here."""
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
    """`result`, or the refusal of a part whose exclusions alone left its answer without
    data. A part that only excludes sources ranks on the evidence the unscoped question
    reaches, so derive's place probe read its elected shape's members unscoped
    (`ShapeDraft.member_coverage`). When that probe found an elected member with data at one
    of the places and the scoped read did not find any elected member with data at any of them
    (`withheld.elected_series`), the exclusions removed it. The part refuses
    ``qualifier_not_bound`` naming the excluded sources, which marks the scope as settling
    the answer (`house_shapes.exclusion_records`), so the UN pass does not run. A shape
    the probe did not cover keeps `result`."""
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
    """`result` stating the whole populations the request named and the official providers its
    datasets read (`whole_totals.stating_wholes`). Such a side warns no
    `role_scope_defaulted` (`PlaceRoles.unnamed_wholes`)."""
    return stating_wholes(result, state.coverage.index, state.whole_named)


def _with_scope_choices(result: RegionResult) -> RegionResult:
    """`result` stating how its definite answer was counted (`RegionResult.scope_choices`),
    the scope decision it includes (`RegionResult.scope_decision`). Both producers of a
    definite answer, `phase_answer._assemble_definite_answer` and
    `candidate_collapse._assemble_definite`, check that decision once before the answer
    launches anything (`closing.finished_scope`), answer no_data where none states the
    Spec, and include the one they checked. A definite result including none is a producer's
    fault and raises `TypeError`. A result that is not definite states none and is returned
    as it is.
    The rules read the bound release's code index, the request's coverage snapshot and the
    part's operations, groups and served datasets (`scope_facts`). Only a dataset_resubmit's
    posted `scope_entries` refuse 422.

    When the binders settle a composite option (the inclusive provider scope, the OECD
    headline per year), the scope's base is the composite. The answer phase mints the
    answer's Spec as it, read within the population its table read binds, with the closure
    that reads its preview per component (`composite_answer.CompositeRelaunch`) for
    `_with_composite_preview` to launch on the event loop (`state_records.MintedComposite`), so the
    scope is stated as decided. A DAC2a answer with no provider axis that reads total ODA
    because the bilateral default could not apply includes the decision's
    `bilateral_reading_unavailable` warning (`ScopeDecision.warnings`), and a part leaving
    out a scope choice its words state that the data cannot serve has its
    `stated_choice_not_applied` warning (`scope_decision.stated_scope_warnings`).

    Each reading a result that is not definite shows in place of a definite answer (its
    candidates, the alternate a refusal offers, its flagged matches and its nearest real
    suggestions) elected its provider reading at its read and was minted as the
    composite that reading names where it names one (`reading.decide_read_scope`)."""
    if result.status != "definite":
        return result
    if result.scope_decision is None:
        raise TypeError(f"definite answer {result.spec.spec_id} carries no scope decision")
    return _with_decided_scope(result, result.scope_decision)


def _with_decided_scope(result: RegionResult, decision: ScopeDecision) -> RegionResult:
    """`result`, a definite answer, stating the scope `decision` decided for it
    (`RegionResult.scope_choices`), which states its Spec (`scope_decision.states_answer`),
    and including each of the decision's warnings once (`ScopeDecision.warnings`) and the
    `stated_choice_not_applied` warnings of the scope it attaches
    (`scope_decision.stated_scope_warnings`)."""
    held = set(map(warning_key, result.warnings))
    found = (*decision.warnings, *_stated_warnings(result, decision))
    added = [warning for warning in found if warning_key(warning) not in held]
    if added:
        result = dataclasses.replace(result, warnings=(*result.warnings, *added))
    if decision.scope is None:
        return result
    return dataclasses.replace(result, scope_choices=decision.scope)


async def _with_composite_preview(result: RegionResult, state: ResolveState) -> RegionResult:
    """`result` with the component plans and preview of the composite it answers, which
    `_with_scope_choices` leaves unlaunched (`composite_answer.settled_composite`). The plans
    settle first on every path, so the answer states the continuation and excluded runs they
    serve whether it streams, embeds or reads no preview. The preview then launches as a
    trailing task where the request streams observations, so the `response` event waits on
    the plan resolves alone, and reads inline where the request embeds them. Any other result
    returns unchanged.

    Inline reads use the part's existing leg permit (`fanout`). Acquiring another permit
    when every leg permit is occupied would deadlock. Plan resolution uses the separate
    `concurrency.continuation_semaphore`. Callers never wait for it with one of its
    permits already acquired."""
    relaunch = result.observations_relaunch
    if not isinstance(relaunch, CompositeRelaunch) or result.observations_task is not None:
        return result
    settled = await settled_composite(
        result,
        stream=state.stream_observations,
        embed=state.include_observations,
        plans_semaphore=continuation_semaphore(),
        preview_semaphore=None,
    )
    if state.stream_observations:
        return dataclasses.replace(settled, observations_task=relaunch(settled.spec.spec_id))
    return settled


def _stated_warnings(result: RegionResult, decision: ScopeDecision) -> tuple[Warning, ...]:
    """The `stated_choice_not_applied` warnings of the scope `decision` attaches to `result`
    (`scope_decision.stated_scope_warnings`), withheld where the answer has
    `bilateral_reading_unavailable`."""
    spec_id = result.spec.spec_id
    return stated_scope_warnings(
        spec_id,
        decision.scope,
        facts=decision.facts,
        withheld=carries_withheld(spec_id, (*result.warnings, *decision.warnings)),
    )


def _stating_unevaluated(result: RegionResult, state: ResolveState) -> RegionResult:
    """`result`, stating `alternates_unevaluated` when the pass left an alternate
    unevaluated, on every path that reached admission, a capped alternate's refusal
    included. The read is noted as lost, which keeps the part out of the response cache
    whichever pass answers it."""
    if not state.unevaluated_alternates:
        return result
    assert state.alternates_presence_failure is not None
    note_degraded_read("alternate presence")
    warning = alternates_unevaluated_warning(state.alternates_presence_failure)
    return dataclasses.replace(result, warnings=(*result.warnings, warning))


@dataclasses.dataclass(slots=True)
class _DefaultPassStarted:
    """Whether a reading of the part started the pass `_default_after_others` runs, which
    runs once per part whatever readings resolve it, and whether the part's party reading
    was withdrawn (`PartyReadingWithdrawn`), after which no reading runs it."""

    started: bool = False
    party_withdrawn: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _DefaultAfterOthers:
    """The plan of the pass `_default_after_others` runs: the scope it reads the part
    under, the datasets of our pass's elected shape and the last year they publish at any
    place."""

    scope: SourceScope
    defaults: tuple[str, ...]
    last_year: int


def _default_after_others_plan(
    result: RegionResult, first: ResolveState
) -> _DefaultAfterOthers | str:
    """The pass `_default_after_others` runs after our pass's `result`, or why it runs none.

    It runs under these conditions:

    - `result` is `no_data` with `no_observations` on an elected shape whose datasets
      (`ShapeDraft.datasets`) are known.
    - the part names no source and no publisher code: its scope only excludes, or it has
      none, and `ResolveState.source_code` is `None`;
    - the part's window (`coverage_series.requested_window`) has a start year, which a
      request for the latest year lacks.
    - that start year is later than the last year the elected shape's family has at any
      place (`coverage_series.years_held_anywhere`). A family the coverage has no year
      of runs none.
    - some late family of the elected shape's family (`clients.graph.late_families_of`),
      a family of its five-tuple whose datasets all declare `default_after_others` and
      that has its measure values, has a year of the window at some place. Those
      families' datasets are the pass's. The code index decides them, so a part whose
      recall did not find any shape of the late dataset runs the pass as one that did.

    The scope compiles the part's mentions with one mention of each such dataset by
    its ref (`source_scope.compile_sources`), so a part excluding the dataset compiles to an
    empty scope and runs none, as does a scope the catalogue refuses."""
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


def _defaulted_facts(
    second: RegionResult,
    *,
    first: ResolveState,
    state: ResolveState,
    plan: _DefaultAfterOthers,
) -> tuple[tuple[DepartureFact, ...], str]:
    """The departures `second`, the answer of the pass resolving `state`, includes when it
    stands in place of our pass's (`first`), or none, and the outcome the pass's log line
    names.

    `second` stands when it is `definite`, undoubted, its members and our pass's share
    known measure values, it applies every binding the question named in our pass's
    reading on a property its shape declares (`_applies_bindings`), and it includes no
    departure that answers another question (`REFUSING_DEPARTURES`, read by
    `_refusing_departures`). It includes `dataset_defaulted`, and where its measure values
    differ from ours, `measure_shown_instead` naming both measures: "ODA to Kenya in 2026"
    reads DAC2a's net ODA, and IATI answers with its gross disbursements."""
    if second.status != "definite":
        return (), f"kept:{second.status}/{second.no_data_reason}"
    if state.bind_decision is not None and state.bind_decision.none_first:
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
    """Whether `theirs` binds every property our pass's reading (`first`) binds to a value
    or a set on the question's words (`ResolveState.question_named_properties`), and
    `shape` declares, to the same codes. "Tobacco use control disbursements" binds the CRS
    purpose 12320; an answer leaving that purpose open, or binding another, reads another
    question. A value the engine bound, such as a CRS family's sole purpose, names nothing
    the question asked, so an answer leaving it open still answers the question."""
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
    """The codes in `REFUSING_DEPARTURES` among the departures `result` raised beside its
    warnings, those no warning discloses, and those read off its Specs, in that order.

    Every raised fact counts, whether or not its warning reaches the part, since the
    envelope's warnings that may keep one are not known yet. The Specs are read without the
    part's operations: our pass runs none of them either, so an operation not run says
    nothing about which answer stands."""
    facts = [
        *result.departure_facts.values(),
        *result.inferred_facts,
        *(fact for spec in result.specs for fact in spec_departure_facts(spec, operations=())),
    ]
    return tuple(dict.fromkeys(fact.code for fact in facts if fact.code in REFUSING_DEPARTURES))


# The reasons `_default_after_others_plan` gives before it knows the part's window starts
# after the last year of the elected shape's datasets.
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
    """One line per part: the status of the answer standing before the
    default-after-others pass and what the pass did (why it was skipped, or the status it
    reached, or that its answer stood) and its time. A skip logs at DEBUG while the part's
    window may start within the years the elected shape's datasets cover
    (`_SKIPPED_BEFORE_LATE_WINDOW`), and at INFO once it starts after their last year."""
    logger.log(
        logging.DEBUG if outcome in _SKIPPED_BEFORE_LATE_WINDOW else logging.INFO,
        "default_after_others part=%d status=%s/%s outcome=%s ms=%d",
        first.variable_index,
        result.status,
        result.no_data_reason,
        outcome,
        ms,
    )


def _stating_idle_exclusions(result: RegionResult, state: ResolveState) -> RegionResult:
    """`result`, the outcome of the pass `state` resolved, warning `query_qualifier_dropped`
    for each excluding mention of its scope that is idle once the answer is decided. A
    mention is idle when it removed no recalled shape (`source_choice.with_idle_exclusions`)
    and withheld no composite the outcome's scope choices offer (`with_withheld_composites`).
    The decided marks stay on `state.scope`, which a refusal identifies its sources from, and the
    idle words on the result (`RegionResult.idle_exclusions`), which its `asked` records."""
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
    """`result`, the outcome of the pass `state` resolved, stating the note each dataset a
    reading of it is served from declares on the words of the part some declared dataset
    notes (`qualifier_admission.question_noted_words`, `asked.noted_warnings`): a definite
    answer's unscoped, each note once however many of its specs are served from a dataset
    declaring it, and each reading's of a candidates part under its spec_id, so a reading
    served from a dataset noting none of the words states none. The words and the
    stated notes ride on the result (`RegionResult.noted_words`,
    `RegionResult.noted_warnings`), which its `asked.question` records once, as words. A
    refusal states no note."""
    if result.status not in ("definite", "candidates"):
        return result
    words = question_noted_words(state)
    if not words:
        return result
    scoped = result.status == "candidates"
    # An unscoped note is the same warning on every spec that serves it, so it is stated once.
    noted = tuple(
        {
            (warning.message, warning.spec_id): warning
            for spec in result.specs
            for warning in noted_warnings(spec, words, spec_id=spec.spec_id if scoped else None)
        }.values()
    )
    return dataclasses.replace(
        result,
        warnings=(*result.warnings, *noted),
        noted_words=words,
        noted_warnings=noted,
    )


async def _run_phases(state: ResolveState) -> RegionResult:
    """Run `_PHASES` in order until one returns the terminal result. Once the pass's menu
    stands (`ResolveState.capped_shapes`), every later read goes through the catalogue scoped
    to the part's sources (`ResolveState.scope`), so a part that only excludes sources ranks
    unscoped and reads scoped from election on. However the pass ends, it then cancels what
    it queued (`_cancel_queued_reads`) and ends its related-measures reads
    (`_end_related_reads`). Each phase's time that no step booked lands under
    `phase_<name>` (`phase_timing.book_unbooked_time`). A refusal of the whole request
    (`_REQUEST_REFUSALS`) a phase raises once the bindings are final, on an elected answer
    leaving terms unmet, gives way to the part's `qualifier_not_bound` refusal
    (`refuse_unread_answer`). Stated-word coverage is judged once
    (`phase_election.judge_coverage`): when materialisation has read the answer, or
    before a refusal returned once the bindings are final is first judged. Each candidate
    offered beside or in place of it is judged on its read at assembly
    (`phase_election.judge_answer_coverage`)."""
    scoped = False
    settled = False
    unbooked: dict[str, int] = {}
    try:
        with ExitStack() as reads:
            for phase in _PHASES:
                # Every `_PHASES` entry is a plain function, but `Callable` hides its `__name__`.
                name = phase.__name__.removeprefix("_phase_")  # ty: ignore[missing-attribute]
                enter_phase(name, pool=state.pool)
                t0, booked_before = now_ms(), booked_ms(state)
                try:
                    result = await phase(state)
                except _REQUEST_REFUSALS:
                    # A refusal of the whole request comes only from the reading the part
                    # answers on. Once the bindings are final, an elected answer leaving
                    # terms unmet answers nothing, so the part refuses on them instead
                    # (`refuse_unread_answer`).
                    if not settled:
                        raise
                    await judge_coverage(state)
                    if not refusal_terms(state, state.shape_draft, state.bindings):
                        raise
                    result = await refuse_unread_answer(state)
                # A refusal once the bindings are final that judged no answer is judged
                # on the elected answer, so each requirement is named or departs
                # (`settle_unjudged_refusal`).
                if (
                    result is not None
                    and settled
                    and state.judgement is None
                    and result.status in ("no_data", "unsupported")
                ):
                    await judge_coverage(state)
                    result = await settle_unjudged_refusal(state, result)
                # The read has served the answer's members, so stated-word coverage is
                # judged on them before the outcome judges the answer.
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
                else:
                    # Only a vetted election can report qualifier matches: earlier terminals
                    # may include pre-bind candidates without a forced binding or elected shape.
                    every_member = (
                        every_member_phrases(
                            result, state.dropped_qualifier_phrases, query=state.role_query
                        )
                        if state.shape_draft is not None
                        else {}
                    )
                    admitted = _admitted_phrases(state, result, every_member)
                    group_words, group_readings = _group_labels(state)
                    # Every requirement departs here, once, as the judgement of the part's
                    # final answer leaves it (`with_requirement_departures`).
                    log_would_refuse(state, result)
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
                            entity_words=group_words,
                            entity_readings=group_readings,
                            entity_refs=bound_entity_refs(state),
                            listed_axes=frozenset(state.whole_listed.values()),
                            binder_awaited=phase not in _BINDER_FREE_PHASES,
                            inferred_facts=(
                                tuple(state.inferred_facts) if result.status == "definite" else ()
                            ),
                            whole_named=dict(state.whole_named),
                            stated_direction=(
                                _stated_direction(state) if result.status == "definite" else None
                            ),
                        ),
                        state,
                    )
                    answered = _stating_idle_exclusions(
                        _with_scope_choices(_stating_unpublished_wholes(result, state)), state
                    )
                    if (refused := unserved_scope_refusal(answered)) is not None:
                        await cancel_trailing_tasks([answered])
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


def _stated_direction(state: ResolveState) -> StatedDirection | None:
    """The `direction_inferred` departure the pass `state` resolved states, with the places
    its binding assigns to the words it names (`place_roles.bound_entity_refs`) and, for a
    `declaration` reading, the datasets that declare them a provider, which a rebuilt part
    restates it from (`asked.restated_direction`). None where it states none."""
    fact = next((f for f in state.inferred_facts if f.code == "direction_inferred"), None)
    place_set = undirected_set(state)
    if fact is None or place_set is None:
        return None
    reading = state.undirected
    listed = reading.listed_by if reading is not None and fact.read_by == "declaration" else ()
    return StatedDirection(
        fact=fact,
        places=bound_entity_refs(state).get(place_set.name, place_set.dcids()),
        listed_by=listed,
    )


def _with_pass_facts(result: RegionResult, state: ResolveState) -> RegionResult:
    """`result`, the pass's terminal result, including whether it rests only on measures the
    request's words for the part's tables do not name
    (`vetted_reply.elected_measure_unnamed`), whatever exit produced it: from its specs,
    or for a refusal from the election the pass settled. The entry door reads it to answer a text naming sources alone as a
    catalogue question, whatever the part's outcome (`extraction_prep._answers_as_catalogue`)."""
    return dataclasses.replace(
        result, elected_measure_unnamed=elected_measure_unnamed(state, result)
    )


def _admitted_phrases(
    state: ResolveState, result: RegionResult, every_member: Mapping[str, RoleAxis]
) -> frozenset[str]:
    """The phrases the part's `result` admits, which no dropped-qualifier warning names
    (`assemble._surviving_qualifier_warnings`). Only a vetted election can report qualifier
    matches: earlier terminals may include pre-bind candidates without a forced binding or
    elected shape, and admit only what their refusal names. A measure value is admitted
    when the elected shape includes it or every final answer meets it
    (`met_measure_phrases`), and a phrase of `every_member`, which asks for every member of
    a flow role the answer represents (`every_member_phrases`)."""
    if state.shape_draft is None:
        return _refused_pinned_phrases(state, result)
    return (
        _admitted_qualifier_phrases(state.admitted_qualifiers)
        | state.satisfied_measure_phrases
        | met_measure_phrases(state.judgement)
        | state.elected_tie_phrases
        | state.applied_dropped_qualifier_phrases
        | unbinding_phrases(state.requirements)
        | state.slot_default_phrases
        | frozenset(every_member)
    )


def _refused_pinned_phrases(state: ResolveState, result: RegionResult) -> frozenset[str]:
    """The phrases of the codes a refusal before bind names as pinned codes no reading of
    the part can bind (`admissibility.judge_pinned_parts`). The refusal states each one, so
    no dropped-qualifier warning repeats it."""
    if result.no_data_reason != "qualifier_not_bound":
        return frozenset()
    return frozenset(
        match.phrase
        for interpretation in state.interpretations.interpretations
        for match in interpretation.pinned_codes
    )


def _cancel_queued_reads(state: ResolveState) -> None:
    """Cancel the pass's member walks (`state.alternate_walks`) and its untaken listing of
    Earth's countries (`state.countries_listing`). A walk or listing still queued is
    cancelled, and a running one finishes with its result dropped."""
    for walk in state.alternate_walks.values():
        walk.cancel()
    if state.countries_listing is not None:
        state.countries_listing.cancel()


async def _end_related_reads(state: ResolveState) -> None:
    """Wait for every related-measures read the pass started (`state.related_reads`), so
    none outlives the answer. A pass being cancelled cancels them instead, since waiting
    would have its cancellation."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        cancel_related_reads(state.related_reads)
    else:
        await settle_related_reads(state.related_reads)


# `_PHASES` follows `NO_DATA_RESOLUTION_ORDER`. Each phase mints reasons ranked after those
# available earlier, so the first terminal is the earliest applicable reason, with one
# exception, `entity_set_too_large` for an elected shape, below.
# `source_not_resolved` and `source_ambiguous` come first, then the part's publisher-code refusals.
# The door compiles each part's source mentions and publisher code. A refusal answers the leg
# before any phase runs (`fanout._stream_one_variable`). A stored code's part mints
# `source_code_not_held` at every phase that would mint `variable_not_resolved`
# (`ResolveState.no_data`), so it ranks at the variable position there.
# Entity errors come from `_phase_check_entities`, which runs before shape derivation and
# the bind call. Each name with no place set mints `entity_not_resolved`, `entity_ambiguous`
# (an Ambiguous resolution) or `entity_set_too_large` (a Group with more members than a
# Spec binds), and `elect_no_data_reason` picks the part's reason from them. Where every name
# resolved, it mints `role_incompatible` for a whole population the request directs to the
# opposite side, ahead of variable reasons, because the conflict applies to every shape.
# `_phase_place_bindings` mints `entity_set_too_large` too, for an
# elected shape whose places exceed that bound. The count depends on the elected shape's
# roles, so it is known only once a shape is elected. A request whose variable does not
# resolve answers `variable_not_resolved` even when its places exceed the bound.
# `_phase_derive_shapes` mints `entity_role_not_admitted` when each shape fails to admit at
# least one resolved request entity. It mints `role_signature_incompatible` for
# mismatched signatures across candidate groups.
# `variable_not_resolved` comes from derive_shapes (no confirmed shape), prune/rank (no eligible
# shape), or bind (an ask, an out-of-range election, or an answer the schema refuses at parse,
# a binding that names no value).
# `_phase_place_bindings` mints `role_not_resolved` for unresolved multi-place axes, a solitary
# place without a supplied axis, or contradicted wording. It mints `role_incompatible` for a
# directional query against a non-role shape or an unplaceable role entity.
# Materialise can also mint `role_not_resolved` when declared roles miss destination vocabulary.
# `_phase_facet_requests` handles `unit_not_resolved` when a bound unit fails parsing. It also
# rejects inexpressible units as unsupported.
# `qualifier_not_bound` comes from prune/rank for a source scope that does not leave any recalled
# shape; from `_phase_bind` for pinned codes no reading can bind (`_refusal_before_bind`),
# code terms that no offered shape matches (`_unelected_qualifiers`) and sources whose readings
# none inside the scope accepts (`_declined_terminal`). From `_phase_settle` for codes or
# a row absent from the part's tables, which judges no answer and names the ledger's
# requirements only an answer can meet (`requirements.settle_unanswered`); from
# `_phase_materialise` for a declined reading's pinned codes (`_declined_refusal`), and
# from definite assembly after identity confirmation or candidates' single-survivor
# collapse, and from `_run_phases` when a later phase raises a refusal of the whole request
# on an elected answer leaving terms unmet (`refuse_unread_answer`). The last three call
# `requirements.settle_answer`, so each value bind drafted on a slot the elected shape
# lacks is among the terms they name. A later refusal that judged
# no answer and whose reason ranks after `qualifier_not_bound` gives way to it when the
# elected answer leaves terms unmet (`phase_shared.settle_unjudged_refusal`).
# Materialise can mint `no_matching_slice`, deferred to the place-less mint, or `binding_mismatch`.
# `_phase_outcome` forwards materialised `binding_mismatch` reasons.
# `_phase_materialise` reports `denominator_not_available` after `no_matching_slice` is resolved.
# `no_observations` and `facet_not_available` come from `_phase_outcome`: the elected
# shape's no-data read, candidates, grounding's window answer, or definite assembly for the
# first; candidates or assembly for an unmatched unit facet, or grounding before fetch when
# no convertible facet can be selected, for the second.
# `resolve_variable` runs `_phase_recall` once, before the phases.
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


# The phases that run before the first binder call, `_phase_prune_and_rank`'s quantity read
# (`quantity_reads._read_stated_quantity`). A terminal one of them returns is decided by
# reads alone (`RegionResult.binder_awaited`). The early quantity read a Jev binder sends
# before recall (`start_quantity_read`) decides nothing until that phase takes its answer.
_BINDER_FREE_PHASES = frozenset(
    {_phase_resolve_places, _phase_check_entities, _phase_derive_shapes}
)


def _group_labels(
    state: ResolveState,
) -> tuple[dict[str, str], dict[str, AskedReading]]:
    """The request's words for each group label of the part and the reading each label
    names (`RegionResult.entity_words`, `entity_readings`), split from one map
    (`place_roles.group_request_names`)."""
    names = group_request_names(state)
    words = {label: words for label, (words, _reading) in names.items()}
    readings = {label: reading for label, (_words, reading) in names.items() if reading is not None}
    return words, readings
