"""Orchestrate per-variable search through recall, binding, materialisation, and answer assembly."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import time
from collections.abc import Callable, Iterable, Sequence

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.source_code import SeriesCodeMembers
from dfo_apis.search.families.shape import Pool, ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
)
from dfo_apis.search.families.values.walked_members import (
    held_family_memo,
)
from dfo_apis.search.models.doors.request import (
    Operation,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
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
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.resolve.answer.reading import noting_refusals_once
from dfo_apis.search.resolve.answer.withheld import with_withheld_warning
from dfo_apis.search.resolve.election.phase_intake import (
    _phase_recall,
    un_pool_shapes,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    drop_quantity_read,
    start_quantity_read,
)
from dfo_apis.search.resolve.election.source_choice import (
    allows_un_system,
    answer_provenances,
    idle_inclusion_warnings,
    with_idle_inclusions,
)
from dfo_apis.search.resolve.facets.scope_decision import (
    ScopeDecision,
    answer_scope,
    scope_facts,
)
from dfo_apis.search.resolve.facets.un_system import with_un_unavailable_warning
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.grounding.state_records import EngineOptions, PartExclusions
from dfo_apis.search.resolve.parts.pipeline_phases import (
    _ENTITY_TERMINALS,
    _REQUEST_REFUSALS,
    _UN_PASS_INCOMPLETE,
    _UN_PASS_RESERVE_S,
    _UPSTREAM_FAILURES,
    _default_after_others_plan,
    _defaulted_facts,
    _DefaultPassStarted,
    _excluded_from_the_place,
    _log_default_after_others,
    _pin_scope,
    _read_scope,
    _run_phases,
    _unit_hold,
    _within_source_code,
    binds_each_party,
    logger,
)
from dfo_apis.search.resolve.places.decisions import PartyReadingWithdrawn
from dfo_apis.search.resolve.places.place_assignment import (
    stated_party_words,
)
from dfo_apis.search.resolve.readings.weak_score import _representative_score_is_weak
from dfo_apis.search.resolve.records.envelope import now_ms
from dfo_apis.search.resolve.records.events import Event, EventSink
from dfo_apis.search.resolve.records.result import (
    RegionResult,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Detected
from dfo_apis.search.runtime.budgets.deadline import cancel_trailing_tasks
from dfo_apis.search.runtime.budgets.leg_phase import enter_phase
from dfo_apis.search.runtime.clients.llm_clients import (
    SupportsLLM,
    note_spent_usage,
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
    graph_read_cut,
)
from dfo_apis.search.scope.axes.basis import identity_basis_record
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.sources import (
    SourceScope,
)
from dfo_apis.search.scope.state import ScopeIntake
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    note_un_unserved,
    recording_un_blocked_places,
    scoped_reads,
    unit_held_reads,
)
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.conversion.member_conversion import request_conversion_reader
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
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
    detected: Detected | None = None,
    sources_alone: str | None = None,
) -> RegionResult:
    """Run recall, binding, materialisation, and answer assembly for one variable.

    `detect_query` supplies recall text, including typed qualifier phrases. The bare `variable`
    feeds binding, qualifier matching, and deduplication. `role_query` checks door-supplied axes
    against query wording and never supplies one. Raw-text doors share the full query across legs. Parsed doors use a
    per-part query. `entity_roles` maps surface names to door-supplied flow axes. An empty map
    treats entities as undirected. `member_entities` are the entities the door asks for as
    their members (`ResolveState.member_entities`).

    `dropped_qualifier_phrases` are the request's match text, plus on the raw-text door this
    variable's operation phrases, which bind treats alike. `operations` are the leg's
    admitted operations. One over `category` opens the slots its phrase names on the
    elected shape whether or not bind claims them. `measure_words` is the cut that took the
    leg's source, publisher-code and scope phrase words out of `variable`
    (`ResolveState.measure_words`). `open_axes` are the flow axes the leg
    asks every member of (`ResolveState.open_axes`). `exclusions` are the stretches of the
    request that leave something out and qualify this part, with the requirements judging
    its answers on them (`state_records.exclusion_requirements`). The result names those every
    answer meets (`RegionResult.met_exclusions`). `query_text` adds the query, each such stretch blanked,
    as a match source for a single-variable request, and `unclaimed` the stretches of it no
    reader of the extraction claims, whose measure values the part names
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
    `detected` is a detection of the part's recall text the door already made under the
    part's scope, which recall reuses (`interpret.recall`).
    `sources_alone` is the request's words for the tables the part covers, set when the
    request's text names sources and nothing else (`ResolveState.sources_alone`). Each
    pass's result records whether those words name a measure it rests on
    (`RegionResult.elected_measure_unnamed`).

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
    withholds the provenances publishing its data (`answer.withheld`). The result is `degraded`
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
        recall_detection: Detected | None = detected,
    ) -> ResolveState:
        """A resolution of the part in `pool`. `scope` is the part's source scope, unless a
        pass reads it under another, and `recall_detection` the door's detection, made
        under the part's scope."""
        return ResolveState(
            sources_alone=sources_alone,
            party_words_off=party_words_off,
            variable=variable,
            entities=entities,
            date_request=date_request,
            detect_query=detect_query,
            detected=recall_detection,
            role_query=role_query,
            entity_roles=entity_roles or {},
            member_entities=member_entities,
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

    async def attempt(
        *,
        party_words_off: bool,
        sink: EventSink | None,
        carried: DegradedReads | None = None,
        carried_consulted: bool = False,
    ) -> tuple[RegionResult, DegradedReads]:
        """One resolution of the part and its record, read with or without the words that
        name a party. `carried` is the record of an abandoned resolution, passed into this
        one with its consulted scopes when `carried_consulted` (`degraded_reads.carry`)."""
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
        # The early read's usage joins the answer, or, when the attempt raises and no answer
        # includes it, the enclosing `recording_llm_usage` record.
        early_usage = None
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
                    # The quantity read runs beside recall and the shape step, and the
                    # part's read takes its answer when it asks the same request.
                    start_quantity_read(state)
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
                                    recall_detection=None,
                                ),
                                started=default_pass,
                            )
                    finally:
                        early_usage = await drop_quantity_read(state)
                        if state.un_leg is not None:
                            state.un_leg.task.cancel()
                if early_usage is not None:
                    result = dataclasses.replace(
                        result, llm_usage=sum_usage(result.llm_usage, early_usage)
                    )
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
            note_spent_usage(early_usage)
            raise PartyReadingWithdrawn(lost=lost) from exc
        except Exception as exc:
            note_spent_usage(early_usage)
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

    # A part stating a word that names a party (`place_assignment.stated_party_words`) is read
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
            result, _lost = await attempt(party_words_off=True, sink=emit)
            return result
        held: list[Event] = []

        async def hold(event: Event) -> None:
            held.append(event)

        with recording_llm_usage() as spent:
            try:
                first, carried = await attempt(
                    party_words_off=False, sink=None if emit is None else hold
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
        result, _lost = await attempt(
            party_words_off=True, sink=emit, carried=carried, carried_consulted=no_data
        )
        usage = functools.reduce(sum_usage, spent.calls, result.llm_usage)
        return dataclasses.replace(result, llm_usage=usage)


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
