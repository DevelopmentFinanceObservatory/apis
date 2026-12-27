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
from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedQuantity,
    SourceMention,
)
from dfo_apis.search.models.parts.asked import (
    AskedReading,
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
from dfo_apis.search.models.spec.scope import (
    Entry,
    PartScope,
)
from dfo_apis.search.models.terms.vocab import (
    EntryPath,
)
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.render.facts.departure_fact import DepartureFact, StatedDirection
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient, late_families_of
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.measure_list.match import MeasureLookup, MeasureMatch
from dfo_apis.search.retrieval.units.departures import (
    dataset_defaulted,
    measure_shown_instead,
    spec_departure_facts,
    warning_key,
)
from dfo_apis.search.runtime.budgets.concurrency import continuation_semaphore
from dfo_apis.search.runtime.budgets.deadline import (
    cancel_trailing_tasks,
    gather_cancelling_siblings,
)
from dfo_apis.search.runtime.budgets.leg_phase import enter_phase
from dfo_apis.search.runtime.clients.llm_clients import (
    SupportsLLM,
    recording_llm_usage,
    sum_usage,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    attach,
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
    graph_read_cut,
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
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.indexes.binding.catalogue import (
    UnUnserved,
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
from search.engine.events import Event, EventSink
from search.engine.region.candidate_admission import alternates_unevaluated_warning
from search.engine.region.composite_answer import CompositeRelaunch, settled_composite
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
    question_noted_words,
)
from search.engine.region.phase_shared import _unsupported, settle_unjudged_refusal
from search.engine.region.phase_timing import book_unbooked_time, booked_ms
from search.engine.region.place_roles import (
    bound_entity_refs,
    group_request_names,
    stated_party_words,
    undirected_set,
)
from search.engine.region.read_by_meaning import (
    differs_in_negation,
    lookup_phrase,
    lookup_skip,
    match_text,
    merged_readings,
    place_dcids,
    read_as_fact,
    refused_variables,
    stating_no_total,
    unfit_answer,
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
from search.engine.region.un_system import with_un_unavailable_warning
from search.engine.region.weak_score import _representative_score_is_weak
from search.engine.region.whole_totals import stating_wholes
from search.engine.region.withheld import elected_series, with_withheld_warning
from search.engine.spec_build import measure_label_for_partition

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


async def resolve_variable(
    variable: str,
    *,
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
    emit: EventSink | None = None,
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
) -> RegionResult:
    """Run recall, binding, materialisation, and answer assembly for one variable.

    `detect_query` supplies recall text, including typed qualifier phrases. The bare `variable`
    feeds binding, qualifier matching, and deduplication. `role_query` checks door-supplied axes
    against query wording and never supplies one. Raw-text doors share the full query across legs. Parsed doors use a
    per-part query. `entity_roles` maps surface names to door-supplied flow axes. An empty map
    treats entities as undirected. `member_entities` are the entities the door asks for as
    their members (`ResolveState.member_entities`), and `whole_entities` those it states are
    read whole (`ResolveState.whole_entities`).

    `dropped_qualifier_phrases` are the request's match text, plus on the raw-text door this
    variable's operation phrases, which bind treats alike. `operations` are the leg's
    admitted operations. One over `category` opens the slots its phrase names on the
    elected shape whether or not bind claims them. `measure_words` is the cut that took the
    leg's source, publisher-code and scope phrase words out of `variable`
    (`ResolveState.measure_words`). `open_axes` are the flow axes the leg
    asks every member of (`ResolveState.open_axes`). `exclusions` are the stretches of the
    request that leave something out and qualify this part, with the requirements judging
    its answers on them (`state.exclusion_requirements`). The result names those every
    answer meets (`RegionResult.met_exclusions`). `query_text` adds the query, each such stretch blanked,
    as a match source for a single-variable request, and `unclaimed` the stretches of it no
    field of the reading claims, whose measure values the part names
    (`ResolveState.unclaimed`). `qualifiers` adds a typed source. Its phrase-relative spans stay separate from variable spans. The raw-text door
    supplies both qualifier inputs.

    `admission` checks derived shape roles before election. Direct callers default to
    `Admission(graph=graph)`. The request path supplies a shared instance. `resolver` resolves
    named entities during recall and place expansion. `pre_resolved` avoids per-variable
    resolver calls for shared entities. `entity_surfaces` maps an entity name to the query
    words recall resolves it through (`surface_resolution.resolve_names`). `entity_words`
    maps an entity name to the request's words for it, which bind
    reads as the entity's in the variable phrase (`ResolveState.entity_texts`). `pac` enables place-as-constraint. `coverage` is the
    required request snapshot, shared with materialisation, unit decisions, and observation
    dispatch.

    `emit` adds `frame`, `shape` and `step` events concurrently with pipeline work.
    `variable_index` correlates them. The part's one `sentence` event goes out with the
    response (`sentence_events.response_sentence_events`). `source_scope` is the provenances the part's source mentions allow
    (`dfo_apis.search.scope.sources`). Shape candidacy and election read it
    (`ResolveState.scope`), both passes read through the request's catalogue scoped to it
    (`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.Catalogue.scoped`), from the start when it names a source and once
    the pass's menu stands when it only excludes, each answer's identity binds the
    provenances that served it, and a no-data result includes the scope
    (`RegionResult.source_scope`). `source_code` identifies the statistical variables for the part's publisher code
    (`dfo_apis.search.binding.source_code`), which recall reads in place of the embedding resolve
    (`ResolveState.source_code`). Such a part does not get any UN pass (`_un_pass_skip`). It reads
    only the dataset that files the code, every member of it, as a part naming that source
    does, and each answer's identity binds it (`_read_scope`, `_pin_scope`); its scope and stated sources stay the ones its
    mentions name.
    `unit_text` includes a parsed-door request and the raw-text door's typed unit phrase. A bound, expressible unit narrows
    observation facets. With `unit_text_best_effort`, a unit the elected data cannot convert
    to is withdrawn and the leg answers unconverted (`phase_shared.withdraw_typed_unit`).
    `options` configures enrichment, streaming, clients, caches, and the deadline. `None` uses default `EngineOptions()` settings.
    `door` is the door the part was posted on, which decides who states each field of the
    part's frame (`ResolveState.frame`). A direct caller states them as the parsed door's does.
    `scope_intake` is the part's posted scope entries and total intent, which every
    resolution of the part starts its `ResolveState.scope_selection` from. None posts none.
    `sources_alone` is the request's words for the tables the part covers, set when the
    request's text names sources and nothing else (`ResolveState.sources_alone`). Each
    pass's result records whether those words name a measure it rests on
    (`RegionResult.elected_measure_unnamed`). `posted_quantity` is the quantity the part
    posts (`ResolveState.posted_quantity`), and None reads as a plain amount or count.

    `graph` and `sdmx` are shared, thread-safe clients. Dev-finance role-keyed observation and
    availability reads use `sdmx`. `llm` is stateless per call. `binder` reads the quantity
    and binds on `llm`. `core` routes it once per request (`binder_choice.configured_binder`)
    and every door passes it down, or the Gemini binder for a
    direct caller that passes none. `date_request` is the shared window, while `base_timing`
    includes extraction timing.

    Recall runs once. Our pass elects over our candidates first, while the UN System Data
    Commons' resolve and shape derivation run beside it (`ResolveState.un_leg`). When our
    pass ends `no_data`, or answers on a pick its binder rated "none of the shapes" above,
    a UN pass elects over the UN pool's shapes (`_fill_gap`). Any other part answered on
    our pass never waits for the UN leg. When the answer that stands then is `no_data` with
    `no_observations`, for years after the last year our elected shape's datasets publish,
    a further pass resolves the part again within the datasets that declare
    `default_after_others` and publish those years, on the time left before the deadline,
    and its answer stands when it is definite, undoubted, reads known measure values,
    applies what the question named in our pass's reading and departs from the question in
    no way that answers another (`_default_after_others`). One on another measure states
    it. The pass reads the part as the reading
    that starts it does, and it runs once per part: a party reading's pass can bind the
    party within that dataset, and the reading without party words after a party reading
    that started it or was withdrawn runs none. A part whose UN leg failed or was late and that
    the UN pass could have changed includes `un_system_unavailable`, which keeps the
    response out of the response cache. With `SEARCH_UN_ON_FIRST_MENU`, a part with no
    strong shape of its waits for the UN leg and its menu also has the UN pool's
    shapes (`phase_intake._merge_un_pool`); when the leg failed or was late, the part
    includes `un_system_unavailable` whatever its status. A part with a strong shape never
    takes the UN pool on its pass. A merged pass that ends `no_data` still runs the UN pass,
    and a doubted answer on a merged pass runs it over the UN shapes our menu left unseated.

    Returns a `RegionResult` with status `definite`, `candidates`, `no_data`, or `unsupported`.
    When the pipeline's UN System Data Commons reads named places the UN front door refuses,
    the result includes `un_system_unavailable` naming them. The request's first subject-only
    no-data answer with an elected shape includes `withheld_by_registry` when the catalogue
    withholds the provenances publishing its data (`region.withheld`). The result is `degraded`
    when the call swallowed a read (`degraded_reads`).
    """
    _admission = admission if admission is not None else Admission(graph=graph)
    _options = options if options is not None else EngineOptions()
    _binder = binder if binder is not None else GeminiBinder()
    # Captured before any read narrows it to the part's source scope (`scoped_reads`).
    request_catalogue = current_catalogue()

    # One conversion memo serves every unit decision, coverage check and preview of the call.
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
    # Whether a reading of the part has started the default-after-others pass.
    default_pass = _DefaultPassStarted()

    def new_state(
        *,
        pool: Pool,
        emit: EventSink | None,
        deadline: float | None,
        timing: dict[str, int],
        party_words_off: bool,
        scope: SourceScope | None = source_scope,
        match: MeasureMatch | None = None,
    ) -> ResolveState:
        """A resolution of the part in `pool`. `scope` is the part's source scope, unless a
        pass reads it under another. A `match` stands in for the part's measure: its name
        and the request's words that narrow it (`match_text`) for the variable and recall
        texts, and its members for recall's candidates."""
        text = None if match is None else match_text(match)
        return ResolveState(
            sources_alone=sources_alone,
            posted_quantity=posted_quantity,
            party_words_off=party_words_off,
            variable=text or variable,
            entities=entities,
            date_request=date_request,
            detect_query=text or detect_query,
            measure_members=None if match is None else match.dcids,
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
            emit=emit,
            include_option_coverage=_options.include_option_coverage,
            stream_slot_options=_options.stream_slot_options,
            include_observations=_options.include_observations,
            stream_observations=_options.stream_observations,
            unit_text=unit_text,
            unit_text_best_effort=unit_text_best_effort,
            scope=scope,
            request_catalogue=request_catalogue,
            source_code=source_code,
            pin_scope=_pin_scope(scope, source_code),
            materialise_graph=materialise_graph,
            materialise_sdmx=_options.materialise_sdmx,
            rate_cache=_options.rate_cache,
            population_memo=_options.population_memo,
            place_options_pool=_options.place_options_pool,
            role_class_walks=role_class_walks,
            coverage=coverage,
            timing=timing,
            warnings=[],
            var_usage=None,
            # A `no_matching_slice` deferral needs the place-less mint to attach
            # `flagged_match`, so it sets this to keep the single-shape path.
            force_single_shape_path=False,
            # A bound, expressible unit narrows observation facets and enters the
            # spec identity, fetch facet filter, and resolved unit request basis.
            bound_unit_outcome=None,
            unit_facet_filter=None,
            scope_selection=(scope_intake or ScopeIntake()).state(),
        )

    async def on_match(
        match: MeasureMatch, bound: float | None
    ) -> tuple[RegionResult, ResolveState]:
        """The part resolved on `match`, under its own places, roles, dates, unit and sources."""
        state = new_state(
            pool=match.pool,
            emit=None,
            deadline=bound,
            timing={},
            party_words_off=True,
            match=match,
        )
        with scoped_reads(None if source_scope is None else source_scope.provenances):
            await _phase_recall(state)
        return _excluded_from_the_place(await _run_phases(state), state), state

    async def attempt(
        *,
        party_words_off: bool,
        by_meaning: bool,
        sink: EventSink | None,
        carried: DegradedReads | None = None,
        carried_consulted: bool = False,
    ) -> tuple[RegionResult, DegradedReads]:
        """One resolution of the part and its record, read with or without the words that
        name a party. `by_meaning` lets a refusal be read by meaning. `carried` is the record
        of an abandoned resolution, passed into this one with its consulted scopes when
        `carried_consulted` (`degraded_reads.carry`)."""
        state = new_state(
            pool="ours",
            emit=sink,
            deadline=_options.deadline,
            timing=dict(base_timing),
            party_words_off=party_words_off,
        )
        # A read the pass swallows marks the part degraded, so no cache stores it. A part whose
        # scope names a source reads through the catalogue scoped to it throughout. One that only
        # excludes sources ranks on the evidence the unscoped question reaches
        # (`_phase_prune_and_rank`): its scope binds for recall, which reads it only to recall
        # in-scope families past the cut (`with_rival_families`), for each pass once its menu
        # stands (`_run_phases`), and for the withheld warning.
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
                                emit=None,
                                deadline=bound,
                                timing={},
                                party_words_off=True,
                            ),
                        )
                        # The pass reads the part as this reading does, so a party reading's
                        # pass can bind the party within the later dataset. It runs once per
                        # part: a reading without party words after a party reading that
                        # started it, or was withdrawn, runs none, since its answer would
                        # drop the party.
                        if not default_pass.started:
                            enter_phase("default_after_others")
                            result = await _default_after_others(
                                result,
                                first=state,
                                deadline=_options.deadline,
                                scoped_state=lambda scope, bound: new_state(
                                    pool="ours",
                                    emit=None,
                                    deadline=bound,
                                    timing={},
                                    party_words_off=party_words_off,
                                    scope=scope,
                                ),
                                started=default_pass,
                            )
                        if by_meaning and _options.measure_lookup is not None:
                            enter_phase("read_by_meaning")
                            result = await _read_by_meaning(
                                result,
                                first=state,
                                deadline=_options.deadline,
                                lookup=_options.measure_lookup,
                                on_match=on_match,
                            )
                    finally:
                        if state.un_leg is not None:
                            state.un_leg.task.cancel()
                result = with_un_unavailable_warning(result, un_blocked)
                # The withheld re-read runs once per request (`claim_withheld_read`) and serves
                # only a subject-only no-data answer (`withheld.elected_series`). A party
                # reading stands only when it answers with the party on its axis
                # (`binds_each_party`), so it never needs the re-read, and one it is withdrawn
                # from must leave the re-read to the reading that answers.
                if party_words_off:
                    with scoped_reads(allowed):
                        result = await with_withheld_warning(
                            result, state.graph, deadline=state.deadline
                        )
        except PartyReadingWithdrawn as exc:
            raise PartyReadingWithdrawn(lost=lost) from exc
        except Exception as exc:
            # A party reading that fails or refuses is withdrawn, whatever the cause: the
            # resolution without party words makes the reads and elections the base makes,
            # and fails or refuses as it does. Only a failed read marks the part degraded,
            # and any other exception than a failed read or a refusal is a defect.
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
                notes = lost.cut if graph_read_cut(exc) else lost.reads
                notes.append("party reading")
            raise PartyReadingWithdrawn(lost=lost) from exc
        if result.specs and state.scope is not None and state.scope.named:
            # An included source none of whose provenances serves the answer served nothing of
            # it, and only the read knows which provenances served (`answer_provenances`).
            served = answer_provenances(result.specs)
            if served is not None:
                marked = with_idle_inclusions(state.scope, served)
                warnings = (*result.warnings, *idle_inclusion_warnings(marked))
                result = dataclasses.replace(result, warnings=warnings)
        if source_scope is not None:
            result = dataclasses.replace(result, excluded_sources=source_scope.excluded)
        if result.status == "no_data" and state.scope is not None:
            # Every no-data outcome of a scoped part, from candidacy, election or the read, names
            # the sources that limited it. A no-data result is our pass's, whose scope marks
            # the exclusions that removed nothing.
            result = dataclasses.replace(result, source_scope=state.scope)
        result = dataclasses.replace(result, degraded=True) if lost.degraded else result
        return result, lost

    # A part stating a word that names a party (`place_roles.stated_party_words`) is read
    # with it first. The answer stands only when every Spec binds the party on the word's
    # axis. Otherwise the part is resolved again without party words, which is the reading
    # of a request that states none, so nothing of the first reading reaches the reply: its
    # events are buffered until the result stands. The reply reports the model usage of both
    # readings, the first's read from every call it made wherever it ended
    # (`recording_llm_usage`), and includes the first's record: its lost reads always, and the
    # scopes it consulted when its answer was withdrawn for want of data, which those scopes
    # decided.
    # A composite whose table read refuses is noted once in the region however many reads
    # elect it, the party reading's and the reading without party words alike: the record
    # of the first is always passed into the second.
    with noting_refusals_once():
        probe = new_state(
            pool="ours", emit=None, deadline=_options.deadline, timing={}, party_words_off=False
        )
        named = stated_party_words(probe)
        if not named:
            result, _lost = await attempt(party_words_off=True, by_meaning=True, sink=emit)
            return result
        held: list[Event] = []

        async def hold(event: Event) -> None:
            held.append(event)

        with recording_llm_usage() as spent:
            try:
                first, carried = await attempt(
                    party_words_off=False, by_meaning=False, sink=None if emit is None else hold
                )
            except PartyReadingWithdrawn as withdrawn:
                carried, no_data = withdrawn.lost, False
                default_pass.party_withdrawn = True
            else:
                if binds_each_party(first, named):
                    if emit is not None:
                        for event in held:
                            await emit(event)
                    return first
                no_data = first.status == "no_data"
        # A match's name states no party, so an answer by meaning would drop the one the
        # question names.
        result, _lost = await attempt(
            party_words_off=True,
            by_meaning=False,
            sink=emit,
            carried=carried,
            carried_consulted=no_data,
        )
        usage = functools.reduce(sum_usage, spent.calls, result.llm_usage)
        return dataclasses.replace(result, llm_usage=usage)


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
    the answer (`phase_rank_bind.exclusion_records`), so the UN pass does not run. A shape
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
    launches anything (`phase_answer.finished_scope`), answer no_data where none states the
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
    `_with_composite_preview` to launch on the event loop (`state.MintedComposite`), so the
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


def merged_scope_choices(
    merged: RegionResult, group: Sequence[RegionResult], *, coverage: CoverageSnapshot
) -> ScopeDecision | None:
    """The scope decision of `merged`, the region a same-shape merge folded `group` into.
    Its scope is built as a resubmit of its identity builds it, over the merged identity, with
    the union of the members' applied entries and the basis record its identity reads
    (`basis.identity_basis_record`), and with each stated entry a member left out
    (`stated_choice_not_applied` in `PartScope.dropped_entries`) read as a fresh search reads
    one, so the merged identity judges it again after its compile and reports it with its
    cause (`provider.unserved_provider_cause` for a provider entry). The merge states
    the `stated_choice_not_applied` warnings of the scope it attaches
    (`same_shape._collapse_group`, `scope_decision.stated_scope_warnings`), so the decision
    includes none.

    None when no member states a scope, or the merged scope has no choice, compiles to no
    composite and leaves out no stated entry. A scope with no choice whose compiled identity
    is a composite stands, as a single part's does, and one with neither that leaves out a
    stated entry stands where its compiled identity is the merged answer's, and is None
    otherwise (`scope_decision.answer_scope`). An entry
    the merged identity cannot take is reported in `PartScope.dropped_entries`."""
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
    """`entries` in order, each once."""
    union: list[Entry] = []
    for entry in entries:
        if entry not in union:
            union.append(entry)
    return union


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


async def _default_after_others(
    result: RegionResult,
    *,
    first: ResolveState,
    deadline: float | None,
    scoped_state: Callable[[SourceScope, float | None], ResolveState],
    started: _DefaultPassStarted,
) -> RegionResult:
    """`result`, the answer that stands after our pass and the UN pass (`_fill_gap`), or the
    answer of a pass reading the part within the datasets that publish the years after our
    elected shape's last year.

    The pass runs when `_default_after_others_plan` gives a plan, so only while `result`
    is `no_data` with `no_observations`. It is a full resolution of the part under the
    plan's scope (`scoped_state`): its recall and phases, read through the catalogue
    scoped to the scope, with no detection of the door's and no events, the stream's
    describing our pass. It runs on the time the passes before it left, ending
    `_UN_PASS_RESERVE_S` before `deadline`, and a pass with none left does not start, which
    notes a cut read so no cache stores the no data that an eligible source might answer. Its
    answer stands when it is `definite`, its binder did not rate "none of the shapes" above
    its pick (`BindResult.none_first`), its elected shape names its datasets, and the
    members its bindings elect and those our pass's bindings elect each share known
    measure values, such as flow type and netting basis
    (`coverage_series.elected_measure_values`). Either side's values being unknown keeps
    `result`. It also binds every property the question named in our pass's bindings and
    its shape declares to the same codes, and has no departure in
    `REFUSING_DEPARTURES` (`_defaulted_facts`). A standing answer includes
    `dataset_defaulted` (`departures.dataset_defaulted`) among its unwarned departures
    (`RegionResult.inferred_facts`), naming both datasets by their index labels and the
    last year of ours, and the `un_system_unavailable` warnings `result` includes, since the
    UN pass that could have changed the answer did not complete either way. An answer on
    other measure values also includes `measure_not_applied` naming both measures
    (`departures.measure_shown_instead`): "ODA to Kenya in 2026" reads DAC2a's net ODA, and
    IATI answers with its gross disbursements.

    The pass records its reads apart. A standing answer hands them all on (`carry`). A
    dropped one hands on its lost and cut reads as cut alone, so no cache stores the part
    and the part is not degraded by an answer it does not show. A pass that fails upstream
    (`_UPSTREAM_FAILURES`) leaves `result` standing and the part degraded, so no cache
    stores it. The pass marks `started` once it starts, whatever its answer, so a later
    reading of the part runs none. A part whose party reading was withdrawn runs none
    (`_DefaultPassStarted.party_withdrawn`): the reading without party words would answer
    for every party of the later dataset, dropping the one the question names, so our
    pass's no data stands. A party reading the pass withdraws (`PartyReadingWithdrawn`) and a refusal
    of the whole request (`_REQUEST_REFUSALS`) in the pass leave `result` standing, since
    `result` answered the question before any such dataset existed, and any other failure,
    in the plan, the pass or the check of its answer, is a defect, logged, that leaves it
    standing too. Cancellation propagates. Whichever answer stands includes both passes'
    step timings and model usage, and the dropped answer's trailing tasks are cancelled
    (`deadline.cancel_trailing_tasks`)."""
    try:
        plan = _default_after_others_plan(result, first)
    except Exception:
        logger.exception("the default-after-others plan of part %d failed", first.variable_index)
        return result
    if isinstance(plan, str):
        _log_default_after_others(first, result, outcome=f"skipped:{plan}")
        return result
    if started.party_withdrawn:
        _log_default_after_others(first, result, outcome="skipped:party_withdrawn")
        return result
    bound = None if deadline is None else deadline - _UN_PASS_RESERVE_S
    if bound is not None and time.monotonic() >= bound:
        _log_default_after_others(first, result, outcome="skipped:deadline")
        note_lost_read(
            "default-after-others pass", TimeoutError("no time left for the pass"), cut=True
        )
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
        withdrawn = isinstance(exc, PartyReadingWithdrawn)
        outcome = "kept:party_reading_withdrawn" if withdrawn else f"error:{type(exc).__name__}"
        _log_default_after_others(first, result, outcome=outcome, ms=now_ms() - t0)
        if isinstance(exc, _UPSTREAM_FAILURES):
            if graph_read_cut(exc):
                note_lost_read("default-after-others pass", exc, cut=True)
            else:
                note_degraded_read("default-after-others pass")
        elif not withdrawn and not isinstance(exc, _REQUEST_REFUSALS):
            logger.exception(
                "the default-after-others pass of part %d failed", first.variable_index
            )
        carry(DegradedReads(cut=[*reads.reads, *reads.cut]))
        if second is not None:
            await cancel_trailing_tasks([second])
        return result
    finally:
        if state.un_leg is not None:
            state.un_leg.task.cancel()
    _log_default_after_others(first, result, outcome=outcome, ms=now_ms() - t0)
    if not facts:
        carry(DegradedReads(cut=[*reads.reads, *reads.cut]))
        await cancel_trailing_tasks([second])
        chosen, inferred, warnings = result, result.inferred_facts, result.warnings
    else:
        carry(reads)
        await cancel_trailing_tasks([result])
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


@dataclasses.dataclass(frozen=True)
class _MatchRead:
    """One match's pass: its answer, `None` when it failed, why the answer does not stand
    (`None` when it does), and the reads it made."""

    match: MeasureMatch
    region: RegionResult | None
    kept: str | None
    reads: DegradedReads
    unserved: UnUnserved


async def _read_by_meaning(
    result: RegionResult,
    *,
    first: ResolveState,
    deadline: float | None,
    lookup: MeasureLookup,
    on_match: Callable[[MeasureMatch, float | None], Awaitable[tuple[RegionResult, ResolveState]]],
) -> RegionResult:
    """`result`, the answer that stands after every other pass, or for a refusal of the part's
    measure words the part's answer on the measures those words mean.

    `lookup` reads the part's measure words (`lookup_phrase`) in the measure list, on a worker
    thread. Each match that does not mean their opposite (`differs_in_negation`), and whose
    pool the part's sources allow, resolves the part again (`on_match`), side by side. The
    matches' answers that stand (`unfit_answer`) become one (`merged_readings`), which states
    the request's words and the measures read for them (`RegionResult.read_by_meaning`). When
    none stands, `result` does. `lookup_skip` gives the parts that are not looked up.

    The pass ends `_UN_PASS_RESERVE_S` before `deadline`. A lookup or a match that runs out of
    time, or for which none is left, notes a cut read, so no cache stores the refusal, and a
    match that does is logged with the number of its variables. An upstream failure marks the
    part degraded, a refusal of the whole request leaves the match out, and any other failure
    is a defect, logged, that leaves it out and marks the part degraded too. A dropped answer
    hands on its lost reads as cut. Whichever answer stands includes the model usage of every
    pass and, for matches read side by side, the longest time of each step."""
    skip = lookup_skip(result, first)
    if skip is not None:
        logger.debug("read_by_meaning part=%d outcome=skipped:%s", first.variable_index, skip)
        return result
    phrase = lookup_phrase(first)
    bound = None if deadline is None else deadline - _UN_PASS_RESERVE_S
    if bound is not None and time.monotonic() >= bound:
        _log_read_by_meaning(first, result, outcome="skipped:deadline", ms=0)
        note_lost_read("read-by-meaning pass", TimeoutError("no time left for the pass"), cut=True)
        return result
    t0 = now_ms()
    try:
        async with asyncio.timeout(None if bound is None else bound - time.monotonic()):
            found = await asyncio.to_thread(lookup, phrase, places=place_dcids(first))
    except TimeoutError as exc:
        note_lost_read("measure list lookup", exc, cut=True)
        _log_read_by_meaning(first, result, outcome="cut", ms=now_ms() - t0)
        return result
    except Exception:
        note_degraded_read("measure list lookup")
        logger.exception("the measure list lookup of part %d failed", first.variable_index)
        return result
    timing = {**result.timing_by_step, "measure_lookup": now_ms() - t0}
    matches = [
        match
        for match in found
        if not differs_in_negation(phrase, match.name)
        and (match.pool == "ours" or allows_un_system(first.scope))
    ]
    if not matches:
        outcome = "no_match" if not found else "matches_left_out"
        _log_read_by_meaning(first, result, outcome=outcome, ms=now_ms() - t0)
        return dataclasses.replace(result, timing_by_step=timing)

    refused = refused_variables(result, first)
    reads = await gather_cancelling_siblings(
        _read_on_match(match, first=first, bound=bound, on_match=on_match, refused=refused)
        for match in matches
    )
    standing: list[tuple[MeasureMatch, RegionResult]] = []
    dropped: list[RegionResult] = []
    for read in reads:
        if read.region is not None and read.kept is None:
            standing.append((read.match, read.region))
            attach(read.reads)
            note_un_unserved(read.unserved)
            continue
        carry(DegradedReads(cut=[*read.reads.reads, *read.reads.cut]))
        if read.region is not None:
            dropped.append(read.region)
    ran = [read.region for read in reads if read.region is not None]
    for step in dict.fromkeys(step for region in ran for step in region.timing_by_step):
        longest = max(region.timing_by_step.get(step, 0) for region in ran)
        timing[step] = timing.get(step, 0) + longest
    usage = functools.reduce(sum_usage, (region.llm_usage for region in ran), result.llm_usage)
    _log_read_by_meaning(
        first,
        result,
        outcome=",".join(read.kept or "answered" for read in reads),
        ms=now_ms() - t0,
    )
    if not standing:
        await cancel_trailing_tasks(dropped)
        return dataclasses.replace(result, timing_by_step=timing, llm_usage=usage)
    answers = [region for _match, region in standing]
    chosen, names = merged_readings(
        standing, asked=first.variable, max_candidates=max(2, settings().max_candidates)
    )
    await cancel_trailing_tasks(
        [result, *dropped, *(region for region in answers if region is not chosen)]
    )
    unavailable = tuple(
        warning
        for warning in result.warnings
        if warning.code == UN_SYSTEM_UNAVAILABLE and warning not in chosen.warnings
    )
    return dataclasses.replace(
        chosen,
        variable_text=first.variable,
        read_by_meaning=read_as_fact(first.variable, names),
        # `read_by_meaning` states the measure shown. The answer's own departure on it, of a
        # series with no total, compares it to the match's name.
        departure_facts={
            key: fact
            for key, fact in chosen.departure_facts.items()
            if fact.code != "closest_match"
        },
        warnings=(*chosen.warnings, *unavailable),
        # The match's words are not the request's, so the part records what the request named.
        named_measure=result.named_measure,
        timing_by_step=timing,
        llm_usage=usage,
    )


async def _read_on_match(
    match: MeasureMatch,
    *,
    first: ResolveState,
    bound: float | None,
    on_match: Callable[[MeasureMatch, float | None], Awaitable[tuple[RegionResult, ResolveState]]],
    refused: Sequence[frozenset[str]],
) -> _MatchRead:
    """The part resolved on `match` until `bound`, with its reads recorded apart. A failure
    is noted here and gives no answer. Cancellation propagates."""
    reads = DegradedReads()
    region: RegionResult | None = None
    with recording_un_blocked_places() as un_blocked:
        try:
            with recording_degraded_reads(into=reads):
                async with asyncio.timeout(None if bound is None else bound - time.monotonic()):
                    region, state = await on_match(match, bound)
            kept = unfit_answer(region, state, match, refused=refused, reads=reads.reads)
            if kept is None:
                region = stating_no_total(region, state)
        except Exception as exc:
            kept = f"error:{type(exc).__name__}"
            if isinstance(exc, _UPSTREAM_FAILURES):
                out_of_time = bound is not None and time.monotonic() >= bound
                note_lost_read("read-by-meaning pass", exc, cut=out_of_time or graph_read_cut(exc))
                if out_of_time:
                    kept = "out_of_time"
                    logger.warning(
                        "the read-by-meaning pass of part %d on %r (%d variables) ran out of time",
                        first.variable_index,
                        match.name,
                        len(match.dcids),
                    )
            elif not isinstance(exc, _REQUEST_REFUSALS):
                note_degraded_read("read-by-meaning pass")
                logger.exception(
                    "the read-by-meaning pass of part %d on %r failed",
                    first.variable_index,
                    match.name,
                )
    return _MatchRead(
        match=match, region=region, kept=kept, reads=reads, unserved=un_blocked.snapshot()
    )


def _log_read_by_meaning(
    first: ResolveState, result: RegionResult, *, outcome: str, ms: int
) -> None:
    """One line per part looked up: the refusal standing before the pass, what each match's
    answer came to, and the pass's time."""
    logger.info(
        "read_by_meaning part=%d status=%s/%s outcome=%s ms=%d",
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
    """`result`, our pass's answer, or the UN pass's answer when the UN System Data Commons
    may fill a gap in it (`_un_pass_skip`): `result` is `no_data`, or it answers on a pick
    its binder rated "none of the shapes" above (`_doubted`).

    The UN pass runs the phases again over the shapes the UN leg derived beside our pass
    (`ResolveState.un_leg`), sharing recall, less the shape our pass elected when it found
    it without observations or answered on it doubted: a superseded variable stands in our
    pass as the UN variable the UN resolve may recall too, and the UN pass would elect it
    again. It waits for the leg at most `SEARCH_UN_FIRST_PASS_WAIT_S` from the start
    of our derivation, and ends `_UN_PASS_RESERVE_S` before `deadline`. Its answer stands
    when it is `definite` or `candidates`, unless both binders doubted their picks, or when
    both passes refuse and it includes an `alternate_match` and `result` includes none. Of
    two refusals, the one offering a reading with data at the place stands, as status rule
    1 has a nominee ride on a refusal, and so does a UN refusal on a shape it elected with a
    measured score that is not weak (`_representative_score_is_weak`) over ours
    `variable_not_resolved`:
    "no data for Japan" says more than "could not match". Otherwise `result` stands with its reason. A `result` with an
    `alternate_match`, a reading the model nominated from our pool with data at the place,
    also stands when the UN pass's elected shape matches the phrase only weakly
    (`_representative_score_is_weak`): such an answer has no better claim to the question
    than the alternate. The answer includes both passes' step timings and model usage, and
    states `alternates_unevaluated` when either pass left an alternate unevaluated. The
    dropped answer's trailing tasks are cancelled (`deadline.cancel_trailing_tasks`).

    A UN leg that failed, or was not in by its wait, and a UN pass that fails upstream
    (`_UPSTREAM_FAILURES`) or has no time to start, leave `result` standing with
    `un_system_unavailable`, only ever on an answer the UN pool could have changed: a
    `no_data` one or a doubted one. A leg our pass waited for and missed
    (`ResolveState.un_pool`) is the exception: the menu lacked the pool, so every answer
    includes the warning and no UN pass runs. A pool merged onto our pass's menu is the UN
    pass's pool when ours ends `no_data`. After a doubted answer the UN pass runs over the
    merged shapes the menu did not select (`_unseated_un_shapes`), since the binder
    rated "none" above only the ones it saw. What the leg's reads could not serve
    (`UnPool.unserved`, `UnPool.lost`) joins the part's records only when the pool reaches
    a menu, so an answer our pass serves without it includes none of it. An index-sourced shape
    meeting a default scope (`DefaultScopeIndexSourcedError`) or a conversion-table refusal
    (`RATE_TABLE_REFUSALS`)
    in the UN pass propagates, since each refuses the request on every door; a UN answer
    leaving terms unmet refuses `qualifier_not_bound` before any of them (`_run_phases`),
    and that refusal meets ours by the rules above. Any other
    failure is a defect, logged, and leaves `result` standing. Cancellation propagates. The UN pass does not send any events: the frame, shape and
    step events on the stream describe our pass.
    """
    bound = None if deadline is None else deadline - _UN_PASS_RESERVE_S
    merged = first.un_pool
    if merged is not None and merged.missed is not None:
        _log_gap_fill(first, result, un_pass="skipped:un_unavailable")
        return _with_un_search_warning(result, merged.missed)
    skip = _un_pass_skip(result, first)
    leg = first.un_leg
    if skip is not None or leg is None:
        # A part that ended before derivation started no UN leg.
        _log_gap_fill(first, result, un_pass=f"skipped:{skip or 'no_un_leg'}")
        return result
    pool = merged if merged is not None else await un_pool_shapes(leg, bound=bound)
    if pool.missed is not None:
        _log_gap_fill(first, result, un_pass="skipped:un_unavailable")
        return _with_un_search_warning(result, pool.missed)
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
        return _with_un_search_warning(result, _UN_PASS_INCOMPLETE)

    # The leg's reads bear on the answer only now the UN pass runs over its shapes, unless
    # our pass's menu already included them.
    if merged is None:
        note_un_unserved(pool.unserved)
        carry(pool.lost)
    state = un_state(bound)
    state.rcl = first.rcl
    state.shapes_found = shapes
    t0 = now_ms()
    try:
        async with asyncio.timeout(None if bound is None else bound - time.monotonic()):
            second = await _run_phases(state)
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
            return _with_un_search_warning(result, _UN_PASS_INCOMPLETE)
        logger.exception("the UN pass of part %d failed", first.variable_index)
        return _unproven_no_measure(result)
    un_elected = state.shape_draft
    _log_gap_fill(
        first,
        result,
        un_pass=f"ran:{second.status}/{second.no_data_reason}",
        un_ms=now_ms() - t0,
    )
    un_score = None if un_elected is None else un_elected.measured_score
    un_weak = _representative_score_is_weak(un_score)
    displaces_alternate = result.alternate_match is None or (un_elected is not None and not un_weak)
    un_doubted = state.bind_decision is not None and state.bind_decision.none_first
    answers = (
        second.status in ("definite", "candidates")
        and displaces_alternate
        and not (doubted and un_doubted)
    )
    refused = result.status == "no_data" and second.status == "no_data"
    # Of two refusals, the one including a nominee with data stands (status rule 1).
    offers_alternate = (
        refused and second.alternate_match is not None and result.alternate_match is None
    )
    # A UN refusal that matched a variable says more than ours that matched none, and the
    # shape it elected is the evidence of the match. Its reason is none: the UN pass can
    # refuse `denominator_not_available` before it elects any shape, as on a count recalled
    # for a rate. A shape with no measured score, or a weak one, says no more than ours:
    # "measles incidence rate" is no burden-of-disease rate.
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
    # The dropped answer's trailing reads serve a Spec the response never names.
    await cancel_trailing_tasks([other])
    carried = (
        ()
        if chosen.alternates_left_out
        else tuple(w for w in other.warnings if w.code == ALTERNATES_UNEVALUATED)
    )
    # The words name no measure only where neither pass found one they name, whichever
    # answer stands: each pass either matched none or elected one the words do not name.
    other_unnamed = other.no_measure_matched or other.elected_measure_unnamed
    return dataclasses.replace(
        chosen,
        warnings=(*chosen.warnings, *carried),
        timing_by_step=timing,
        llm_usage=sum_usage(result.llm_usage, second.llm_usage),
        no_measure_matched=chosen.no_measure_matched and other_unnamed,
        elected_measure_unnamed=chosen.elected_measure_unnamed and other_unnamed,
    )


def _doubted(result: RegionResult, first: ResolveState) -> bool:
    """Whether our pass's `result` answers on a pick its binder rated "none of the shapes"
    above (`BindResult.none_first`), on the resolution without party words
    (`ResolveState.party_words_off`). A UN answer binds no party, so on the resolution with
    them it could only fail `binds_each_party` and send the part to the other one."""
    decision = first.bind_decision
    return (
        result.status in ("definite", "candidates")
        and first.party_words_off
        and decision is not None
        and decision.none_first
    )


def _un_pass_skip(result: RegionResult, first: ResolveState) -> str | None:
    """Why the UN pass does not run after our pass's `result`, or `None` when it runs.

    Only a `no_data` answer has a gap to fill, and an answer its binder doubted
    (`_doubted`) one the UN pool may fill better, unless our pass's menu seated every shape
    of the UN pool merged onto it (`ResolveState.un_pool`, `_unseated_un_shapes`): the
    binder rated "none" above those shapes too, and a UN pass would only elect again among
    them. A refusal about the request's entities or a
    `source_ambiguous` one stands, since the UN pool resolves neither. So does the answer of
    a part with variables identified by a publisher code (`ResolveState.source_code`), which answers
    from those alone, and that of a part whose
    scope allows no UN System Data Commons provenance (`source_choice.allows_un_system`),
    since a UN answer would serve a source the part left out, or a part that only excludes
    sources and refused ``qualifier_not_bound`` on its exclusion
    (`ResolveState.scope_settled`): our catalogue has the measure and the part left its
    publishers out. A part that names a source and refuses on its scope is not settled by
    the refusal; whether its UN pass runs is `allows_un_system`'s to say, so a part naming a
    UN System Data Commons source still reaches it."""
    if result.status != "no_data":
        if not _doubted(result, first):
            return "answered"
        if first.un_pool is not None and not _unseated_un_shapes(first):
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
    """The shapes of the UN pool merged onto our pass's menu (`ResolveState.un_pool`) that
    were not selected for it (`ResolveState.capped_shapes`): our shapes are seated first
    (`seating.seat_menu`), so a menu of `bind_top_k` shapes of ours shows the binder none
    of them."""
    merged = first.un_pool
    if merged is None:
        return []
    seated = {shape.shape_id for shape in first.capped_shapes}
    return [shape for shape in merged.shapes if shape.shape_id not in seated]


def _with_un_search_warning(result: RegionResult, message: str) -> RegionResult:
    """`result` with the warning that the UN pass read less than it meant to, and with
    neither fact that the words name no measure (`_unproven_no_measure`)."""
    warning = Warning(code=UN_SYSTEM_UNAVAILABLE, severity="warn", message=message)
    return _unproven_no_measure(dataclasses.replace(result, warnings=(*result.warnings, warning)))


def _unproven_no_measure(result: RegionResult) -> RegionResult:
    """`result` without `RegionResult.no_measure_matched` and
    `RegionResult.elected_measure_unnamed`: a UN pass that did not finish might have found
    a measure the words name, so it proves neither."""
    return dataclasses.replace(result, no_measure_matched=False, elected_measure_unnamed=False)


def _log_gap_fill(
    first: ResolveState, result: RegionResult, *, un_pass: str, un_ms: int = 0
) -> None:
    """One line per part: our pass's status, the pool of the shape it elected
    (`ShapeDraft.pool`, `-` when it elected none), what the UN pass did (why it was
    skipped, or the status it reached and its time), whether our pass's bind asked
    (`_UniversalBindOutput.ask`), which its status alone does not show once a declined
    reading or a source-named term refuses in its place, whether our pass's menu included
    the UN pool (`ResolveState.un_pool`), and whether its binder doubted its answer
    (`_doubted`), which runs the UN pass on an answered part."""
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
    notes (`phase_rank_bind.question_noted_words`, `asked.noted_warnings`): a definite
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
    (`phase_election.elected_measure_unnamed`), whatever exit produced it: from its specs,
    or for a refusal from the election the pass settled. The entry door reads it to answer a text naming sources alone as a
    catalogue question, whatever the part's outcome (`region.result.read_as_catalogue`)."""
    return dataclasses.replace(
        result, elected_measure_unnamed=elected_measure_unnamed(state, result)
    )


def _admitted_phrases(
    state: ResolveState, result: RegionResult, every_member: Mapping[str, RoleAxis]
) -> frozenset[str]:
    """The phrases the part's `result` admits, which no dropped-qualifier warning names
    (`assemble.unapplied_qualifier_warnings`). Only a vetted election can report qualifier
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

# The phases that run before `_phase_prune_and_rank`, and call no binder. A terminal one of
# them returns is decided by reads alone (`RegionResult.binder_awaited`).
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
