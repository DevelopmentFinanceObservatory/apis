"""Resolve identity, candidates, and parsed entries for `dataset_resubmit`.

Candidate entries re-materialise each posted candidate through
`resolve_spec_resubmit` under the request semaphore. `_build_candidates_region`
sets `candidate_ordering_override` so the part states the posted ordering.

Parsed entries share the parsed door's interpretation (`parsed.interpret_parts`)
and per-part fan-out, so identical parts include the same inputs and warnings on either
door. Pins are confirmed per part, while unpinned entity names share one resolution
batch.
"""

from __future__ import annotations

import asyncio
import dataclasses

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.families.identity_edit import composite_table_identity
from dfo_apis.search.models.doors.request import (
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitIdentityEntry,
    ResubmitIdentityPayload,
    ResubmitParsedEntry,
)
from dfo_apis.search.models.parts.asked import (
    AskedReading,
    PartAsked,
)
from dfo_apis.search.models.parts.assumption import (
    Assumption,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.resolve.answer.asked import (
    carried_asked,
    restated_response_warnings,
    restated_warnings,
    restored_question,
)
from dfo_apis.search.resolve.grounding.resubmit_request import served_posted_identity
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool
from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
from dfo_apis.search.resolve.places.wholes.whole_totals import stating_wholes
from dfo_apis.search.resolve.records.result import RegionResult, any_degraded
from dfo_apis.search.resolve.resubmit.flow import resolve_spec_resubmit
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.budgets.deadline import (
    cancel_trailing_tasks,
    gather_cancelling_siblings,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.axes.provider import elect_latest_window
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.search.service.entry.parsed import confirm_and_interpret, resolve_entities
from dfo_apis.search.service.fanout import _FanOutResult, _run_variables_streaming
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader


def spec_resubmit_input_for_identity(entry: ResubmitIdentityEntry) -> ResubmitIdentityPayload:
    """Copy an identity entry into its promote payload."""
    return ResubmitIdentityPayload(identity=entry.identity, entity_groups=entry.entity_groups)


# The promote payload's fields a posted candidate includes under the same names.
_CANDIDATE_FIELDS = ("/input/identity", "/input/entity_groups")


def _rewrite_candidate_pointer(
    exc: EngineInputError, *, index: int, candidate_index: int
) -> EngineInputError:
    """Point a refusal at the posted candidate's identity or entity groups, or at the candidate
    itself for a pointer outside them. Leave pointer-less refusals unchanged."""
    pointer = exc.pointer
    if pointer is None:
        return exc
    prefix = f"/input/entries/{index}/candidates/{candidate_index}"
    if any(pointer == field or pointer.startswith(f"{field}/") for field in _CANDIDATE_FIELDS):
        new_pointer = prefix + pointer.removeprefix("/input")
    else:
        new_pointer = prefix
    return EngineInputError(
        str(exc),
        code=exc.code,
        status=exc.status,
        pointer=new_pointer,
        alternatives=exc.alternatives,
    )


def _merge_timing_by_step(regions: list[RegionResult]) -> dict[str, int]:
    """Sum step timings across candidate promotes for one part."""
    merged: dict[str, int] = {}
    for region in regions:
        for step, ms in region.timing_by_step.items():
            merged[step] = merged.get(step, 0) + ms
    return merged


def _candidates_collapsed_warning(*, posted: int, resolved: int, survivors: int) -> Warning:
    """Report a collapsed candidate set with posted and surviving counts.

    One survivor yields `candidates_collapsed_definite`. The message reports how many posted
    candidates still resolve and, when more than one does, that they rebuild to one
    reading. Zero yields `candidates_collapsed_no_data`.
    """
    if survivors == 1:
        resolves = (
            "1 still resolves to a definite answer"
            if resolved == 1
            else f"{resolved} still resolve and rebuild to 1 reading"
        )
        return Warning(
            code="candidates_collapsed_definite",
            severity="warn",
            message=(
                f"{posted} candidates were posted; {resolves}, so the part is reported "
                "as that answer and not as the posted candidate set."
            ),
        )
    return Warning(
        code="candidates_collapsed_no_data",
        severity="warn",
        message=(
            f"{posted} candidates were posted; none resolves, so the part is "
            "reported as no_data and not as the posted candidate set."
        ),
    )


def _set_entity_words(survivors: list[RegionResult]) -> dict[str, str] | None:
    """The question's words a rebuilt candidates set quotes for its groups: those of each
    survivor whose question record restored them (`asked.restored_question`). None where
    no survivor's record did, as on an entry issued before the record existed, so the set
    states its departures without the question's words, as such a set did."""
    restored = [r.entity_words for r in survivors if r.entity_words is not None]
    if not restored:
        return None
    return {name: words for held in restored for name, words in held.items()}


def _set_entity_readings(survivors: list[RegionResult]) -> dict[str, AskedReading]:
    """The reading of each label a rebuilt candidates set quotes, from the survivor whose
    words it quotes for that label (`_set_entity_words`): the last survivor whose record has
    the label, and none where that survivor has no reading of it."""
    readings: dict[str, AskedReading] = {}
    for r in survivors:
        if r.entity_words is None:
            continue
        for label in r.entity_words:
            if (reading := r.entity_readings.get(label)) is None:
                readings.pop(label, None)
            else:
                readings[label] = reading
    return readings


def _build_candidates_region(
    entry: ResubmitCandidatesEntry, promoted: list[RegionResult], *, index: int
) -> RegionResult:
    """Keep definite promotes in posted order, which `gather` preserves.
    No-data and unsupported promotes both drop. Two or more survivors rebuild
    the set. One becomes definite and zero becomes no-data, each with a warning.
    Each survivor includes its candidate's assumptions echo and what it keeps of its
    candidate's echoed `asked` (`asked.carried_asked`), and warns again for the exclusions
    that `asked` records, with no model call (`asked.restated_warnings`). A
    set reads each reading with its `asked` record, and a lone survivor's definite part states
    the survivor's `asked` record and warnings. In a set, the dataset notes a survivor states again are those of the datasets its
    reading is served from, under its spec_id, as a first-pass set states them
    (`pipeline_phases._stating_noted_words`), so a note reaches only the reading it is true of.
    Candidates that rebuild
    to one spec_id keep the first, with its echo, as a first-pass set keeps one reading
    per spec_id. The part is `degraded` when any promote is, survivor or not: an answer built
    from what remained stands on less when a promote's reads failed.
    """
    degraded = any_degraded(promoted)
    echoes = [
        None if candidate.assumptions is None else tuple(candidate.assumptions)
        for candidate in entry.candidates
    ]
    carried = [
        None if candidate.asked is None else carried_asked(candidate.asked, candidate.identity)
        for candidate in entry.candidates
    ]
    kept: dict[str, tuple[RegionResult, tuple[Assumption, ...] | None, PartAsked | None]] = {}
    for r, echo, asked in zip(promoted, echoes, carried, strict=True):
        if r.status == "definite" and r.spec.spec_id not in kept:
            kept[r.spec.spec_id] = (r, echo, asked)
    in_set = len(kept) >= 2
    survivors: list[RegionResult] = []
    for r, echo, asked in kept.values():
        noted_under = r.spec.spec_id if in_set else None
        warned = (
            ()
            if asked is None
            else [
                w
                for w in restated_warnings(r.spec, asked, noted_under=noted_under)
                if w not in r.warnings
            ]
        )
        survivors.append(
            restored_question(
                dataclasses.replace(
                    r,
                    assumption_echo=echo,
                    carried_asked=asked,
                    warnings=(*r.warnings, *warned),
                    unapplied_qualifier_warnings=(
                        *r.unapplied_qualifier_warnings,
                        *(() if asked is None else restated_response_warnings(r.spec, asked)),
                    ),
                ),
                asked,
                compare=True,
            )
        )
    timing_by_step = _merge_timing_by_step(promoted)

    if len(survivors) >= 2:
        unapplied = [w for r in survivors for w in r.unapplied_qualifier_warnings]
        return RegionResult(
            variable_text=entry.variable_text,
            status="candidates",
            degraded=degraded,
            specs=tuple(r.spec for r in survivors),
            no_data_reason=None,
            warnings=tuple(w for r in survivors for w in r.warnings),
            departure_facts={
                key: fact for r in survivors for key, fact in r.departure_facts.items()
            },
            timing_by_step=timing_by_step,
            earliest_index=index,
            # Preserve posted ordering and truncation flags. A client-edited survivor
            # set cannot prove original truncation. The cap check only bounds its size.
            candidate_ordering_override=entry.ordering,
            candidate_budget_truncated=entry.truncated,
            # The first candidate's roles say which operations the set can run, as the
            # elected shape's do on a first pass.
            answered_roles=survivors[0].answered_roles,
            separate=entry.separate,
            reading_assumption_echoes={
                r.spec.spec_id: r.assumption_echo
                for r in survivors
                if r.assumption_echo is not None
            },
            unapplied_qualifier_warnings=tuple(
                w for i, w in enumerate(unapplied) if w not in unapplied[:i]
            ),
            reading_carried_asked={
                r.spec.spec_id: r.carried_asked for r in survivors if r.carried_asked is not None
            },
            # The readings answer one question, so the set quotes its words, and the reading
            # of each label, where any reading's record contains them, and states each
            # reading's unpublished wholes.
            entity_words=_set_entity_words(survivors),
            entity_readings=_set_entity_readings(survivors),
            unpublished_whole_facts={
                key: facts for r in survivors for key, facts in r.unpublished_whole_facts.items()
            },
        )
    if len(survivors) == 1:
        (only,) = survivors
        return dataclasses.replace(
            only,
            degraded=degraded,
            variable_text=entry.variable_text,
            warnings=(
                *only.warnings,
                _candidates_collapsed_warning(
                    posted=len(promoted),
                    resolved=sum(r.status == "definite" for r in promoted),
                    survivors=1,
                ),
            ),
            timing_by_step=timing_by_step,
            earliest_index=index,
            separate=entry.separate,
            posted_identity=True,
        )
    # Zero survivors. CandidateSet.specs has min_length=2, so there is no
    # "unsupported candidates" wire shape to fall back to either -- this
    # collapses to no_data regardless of which reason(s) the individual
    # promotes included, preferring the first (posted-order)
    # promote's reason when it has one, else the generic
    # reason resubmit_promote.py's member election uses for a family that
    # has no member.
    first = promoted[0]
    reason = first.no_data_reason if first.status == "no_data" else "no_matching_slice"
    return dataclasses.replace(
        first,
        degraded=degraded,
        variable_text=entry.variable_text,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        unsupported=None,
        warnings=(
            *first.warnings,
            _candidates_collapsed_warning(posted=len(promoted), resolved=0, survivors=0),
        ),
        timing_by_step=timing_by_step,
        earliest_index=index,
        separate=entry.separate,
    )


def check_candidates_ceiling(entry: ResubmitCandidatesEntry, *, index: int) -> None:
    """Raise `request_invalid` when posted candidates exceed the deployment cap.

    The deployment advertises the cap via GET `/capabilities`. This config-only
    check runs before tasks, so static errors precede resolution failures.
    """
    if len(entry.candidates) > settings().max_candidates:
        message = (
            f"entry {index} posts {len(entry.candidates)} candidates, above this "
            f"deployment's ceiling of {settings().max_candidates}"
        )
        raise EngineInputError(
            message,
            code="request_invalid",
            pointer=f"/input/entries/{index}/candidates",
        )


async def resolve_candidates_entry(
    index: int,
    entry: ResubmitCandidatesEntry,
    *,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    deadline: float | None,
    full_read_deadline: float | None,
    sem: asyncio.Semaphore,
    coverage: CoverageSnapshot,
) -> RegionResult:
    """Promote candidates concurrently under the request semaphore, each member walk's full
    read bound by `full_read_deadline`.

    One semaphore bounds all promotes across up to 6 entries with 6 candidates
    each. Candidate edits skip observations and coverage probes. The caller checks
    the configured candidate cap before scheduling this coroutine.

    A candidate posting a composite, as a fresh candidate set's reading of DAC2a's bilateral
    destinations is (`reading.decide_read_scope`), resolves its table identity
    with the populations its roles bind (`identity_edit.composite_table_identity`) and mints
    its Spec as the composite (`ResubmitIdentityPayload.composite`), over the one year it
    serves for a `latest` window (`scope.provider.elect_latest_window`), as an identity entry
    posting it does. Each candidate is served with the entry's `excluded_sources`, as an
    identity entry's identity is, and the part keeps them, so its entry posts them again.
    """
    facts = ScopeFacts(index=get_index(), coverage=coverage)
    excluded = frozenset(entry.excluded_sources)

    def _promote(candidate: ResubmitCandidate) -> RegionResult:
        # A composite its components cannot serve refuses before it is served, as an
        # identity entry posting it does (`dataset_resubmit`).
        table = composite_table_identity(
            candidate.identity, pointer="/input/identity", coverage=coverage
        )
        # A candidate has no scope entries, so the included entry a served bilateral line
        # would report has no scope to state it.
        posted, _ = served_posted_identity(
            candidate.identity, None, excluded=excluded, coverage=coverage
        )
        identity = elect_latest_window(posted, facts)
        # The table identity of the posted one stands where the window election and the
        # served bilateral line leave it unchanged.
        if identity != candidate.identity:
            table = composite_table_identity(identity, pointer="/input/identity", coverage=coverage)
        # A composite is minted as itself (`ResubmitIdentityPayload.composite`).
        return resolve_spec_resubmit(
            inp=ResubmitIdentityPayload(
                identity=table.identity,
                entity_groups=candidate.entity_groups,
                populations=dict(table.populations),
                composite=None if table.identity == identity else identity,
            ),
            graph=graph,
            sdmx=sdmx,
            coverage=coverage,
            options=EngineOptions(
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                deadline=deadline,
            ),
            full_read_deadline=full_read_deadline,
        )

    async def _promote_one(candidate_index: int, candidate: ResubmitCandidate) -> RegionResult:
        async with sem:
            try:
                return await asyncio.to_thread(_promote, candidate)
            except EngineInputError as exc:
                raise _rewrite_candidate_pointer(
                    exc, index=index, candidate_index=candidate_index
                ) from exc

    promoted = await gather_cancelling_siblings(
        _promote_one(j, candidate) for j, candidate in enumerate(entry.candidates)
    )
    # Each promote states the official providers its dataset reads (`whole_totals.stating_wholes`).
    region = _build_candidates_region(
        entry, [stating_wholes(r, coverage.index, {}) for r in promoted], index=index
    )
    return dataclasses.replace(region, excluded_sources=excluded)


async def resolve_parsed_entries(
    entries: list[tuple[int, ResubmitParsedEntry]],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    binder: Binder,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    pac: bool,
    deadline: float,
    include_option_coverage: bool,
    stream_slot_options: bool,
    include_observations: bool,
    stream_observations: bool,
    coverage: CoverageSnapshot,
) -> dict[int, RegionResult]:
    """Resolve parsed entries in one fan-out and return regions by posted index.

    Pins resolve per part. Unpinned names share one batch. Per-leg progress stays
    local because its indices are relative to this fan-out. This door emits no
    interpretation event. The fan-out cancels trailing tasks on infrastructure
    errors. On timeout, this function cancels partial-region tasks and raises
    `asyncio.TimeoutError`, preserving the fail-whole-request contract.
    """
    parts = [entry.part for _, entry in entries]

    # Confirm pins per part, then resolve unpinned names once and overlay each part's
    # pins. Identity and candidate entries resolve their dcids.
    pointer_prefixes = [f"/input/entries/{entry_index}/part" for entry_index, _ in entries]
    confirmed = await confirm_and_interpret(
        parts, graph=graph, resolver=resolver, pointer_prefixes=pointer_prefixes
    )
    interpretation = confirmed.interpretation
    per_variable_pre_resolved = await resolve_entities(
        parts, confirmed, resolver=resolver, deadline=deadline
    )

    out = _FanOutResult()
    async for _ev in _run_variables_streaming(
        interpretation.variable_texts,
        entities=[],
        date_request=None,
        query="",
        pac=pac,
        graph=graph,
        resolver=resolver,
        admission=admission,
        llm=llm,
        binder=binder,
        sdmx=sdmx,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        base_timing=confirmed.timing,
        pre_resolved=None,
        deadline=deadline,
        degrade_on_error=True,
        use_semaphore=True,
        out=out,
        include_option_coverage=include_option_coverage,
        stream_slot_options=stream_slot_options,
        include_observations=include_observations,
        stream_observations=stream_observations,
        per_variable_entities=interpretation.entities,
        per_variable_date_requests=interpretation.date_requests,
        per_variable_role_queries=interpretation.role_queries,
        per_variable_entity_roles=interpretation.entity_roles,
        per_variable_member_entities=interpretation.member_entities,
        per_variable_entity_surfaces=interpretation.entity_surfaces,
        per_variable_entity_words=interpretation.entity_words,
        per_variable_unit_texts=interpretation.unit_texts,
        per_variable_source_scopes=interpretation.source_scopes,
        per_variable_source_codes=interpretation.source_codes,
        per_variable_pre_resolved=per_variable_pre_resolved,
        per_variable_operations=interpretation.operations,
        per_variable_open_axes=interpretation.open_axes,
        per_variable_separate=interpretation.separate,
        coverage=coverage,
    ):
        # Drain local-index progress events. The fan-out cleans up its regions
        # before propagating infrastructure errors or cancellation.
        pass

    if out.timed_out:
        # Fan-out timeout leaves partial regions and live tasks. Cancel them before failing.
        await cancel_trailing_tasks(out.regions)
        raise TimeoutError("dataset_resubmit: a parsed entry exceeded the pipeline deadline")

    regions: dict[int, RegionResult] = {}
    for j, (index, _entry) in enumerate(entries):
        regions[index] = dataclasses.replace(
            interpretation.interpreted(out.regions[j], j), earliest_index=index
        )
    return regions
