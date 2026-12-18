"""Fan-out: the N-variable streaming fan-out engine. Queues each variable
leg's region events under a semaphore and a soft deadline, interleaving them
as they arrive across the pipeline's queue, plus the deadline-bounded entity
pre-resolution that runs ahead of the per-variable fan-out.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, get_args

from pydantic import ValidationError

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.source_code import (
    PartCode,
    SeriesCodeMembers,
    SourceCodeRefusal,
    without_code_words,
)
from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedEntity,
    ParsedPart,
    SourceMention,
    asked_open_axes,
)
from dfo_apis.search.models.terms.vocab import (
    NoDataReason,
)
from dfo_apis.search.reading.matches.qualifier_match import recall_text
from dfo_apis.search.reading.matches.stated_scope import without_scope_phrases
from dfo_apis.search.reading.matches.surface_resolution import resolve_names
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole, Party, asks_members, role_text_for
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.budgets.concurrency import bounded_semaphore
from dfo_apis.search.runtime.budgets.deadline import await_bounded, cancel_trailing_tasks
from dfo_apis.search.runtime.budgets.leg_phase import LegPhase, enter_phase, track_leg_phase
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.degraded_reads import note_lost_read
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    EngineInfraError,
    GraphDeadlineFailure,
    graph_read_cut,
)
from dfo_apis.search.scope.sources import SourceRefusal, SourceScope, without_source_words
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.entry.interpreted import (
    InterpretedPart,
    InterpretedRequest,
    answered_provenance,
    restated_sources,
)
from search.engine.events import Event, HeldEvents
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.region.result import (
    RegionResult,
    empty_scope_result,
    source_code_refusal_result,
    source_refusal_result,
    with_dropped_open_roles,
    with_runnable_operations,
)
from search.engine.region.state import EngineOptions

if TYPE_CHECKING:
    pass


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LegReading:
    """What a leg reads the question's names as: its entities, the roles of each
    (`DoorRole`), those asked for as their members, those the door states are read whole
    (`ResolveState.whole_entities`), its compiled source scope, and its
    publisher code compiled within that scope (`source_code.compile_part_code`)."""

    entities: list[str]
    entity_roles: dict[str, list[DoorRole]]
    member_entities: frozenset[str]
    whole_entities: frozenset[str]
    source_scope: SourceScope | SourceRefusal | None
    source_code: PartCode | None = None


# The directional role axes ParsedPart's role_text-less generic echo cannot
# express, derived from `RoleAxis` ("origin"/"destination")
# rather than hardcoded, so a sibling axis added to that vocabulary is picked
# up here automatically. RoleAxis is a PEP 695 `type` alias (dfo_data_tools.platform),
# so its Literal members sit behind __value__ -- get_args(RoleAxis) itself
# returns (). See _leg_restatement.
_DIRECTIONAL_ROLES: frozenset[str] = frozenset(get_args(RoleAxis.__value__))


@dataclass(frozen=True, slots=True)
class _RegionDone:
    """Terminal marker: one variable leg finished with a RegionResult."""

    index: int
    region: RegionResult


@dataclass(frozen=True, slots=True)
class _TaskFailed:
    """Terminal marker: one variable leg raised (infra error, or any error on N=1)."""

    index: int
    exc: BaseException


@dataclass
class _FanOutResult:
    """Out-parameter for the async generator's final state.

    The generator assigns these fields only on normal completion. `regions`
    contains one result per input leg, including deadline backfills, which `timed_out`
    reports. The generator cancels trailing tasks if it exits abnormally.
    """

    regions: list[RegionResult] = field(default_factory=list)
    timed_out: bool = False
    # Unreleased events (`HeldEvents.withheld`) from completed or cancelled legs, in leg
    # order and then event order. The door sends all of them for a resolution and only
    # `step` events for a catalogue answer.
    withheld: list[Event] = field(default_factory=list)


def _date_request_to_time_text(date_request: DateRequest | None) -> str | None:
    """Encode the date request in the parsed door's `time_text` grammar.

    Returns `latest`, `last N years` for a trailing span, a year/range/`since`
    phrase, or `None` when the request is dateless, open-start, or reversed. The
    latter windows have no phrase that round-trips through the parser.
    """
    if date_request is None:
        return None
    if date_request.latest:
        return "latest"
    if date_request.trailing is not None:
        return f"last {date_request.trailing.years} years"
    window = date_request.window
    if window is None or window.start_year is None:
        return None
    if window.end_year is None:
        return f"since {window.start_year}"
    if window.start_year > window.end_year:
        return None
    if window.start_year == window.end_year:
        return str(window.start_year)
    return f"{window.start_year} to {window.end_year}"


def _region_has_directional_entity(region: RegionResult) -> bool | None:
    """True when some Spec this leg produced bound an entity onto a
    directional role axis (_DIRECTIONAL_ROLES) rather than the subject axis.
    False when it inspected at least one Spec and none bound one.

    Inspect `specs` and the `no_data` outcome's `flagged_match`, `alternate_match` and
    `nearest_real`. Those Specs resolve against the same entities and can also bind a
    directional role.

    None (not False) when none of those fields includes any Spec at all: with
    no binding anywhere to inspect, this function has no evidence either way
    -- the leg could also have failed *because* an entity would
    have landed on a directional axis (e.g. an unresolvable region name on
    one side of an "X to Y" query) as for a reason unrelated to direction.
    Callers must not treat that absence of evidence as proof of "not
    directional"; see `_success_directional`, the only caller, for the
    conservative value it falls back to instead.
    """
    specs: list = list(region.specs)
    if region.flagged_match:
        specs.extend(region.flagged_match)
    if region.alternate_match is not None:
        specs.append(region.alternate_match)
    if region.nearest_real:
        specs.extend(region.nearest_real)
    if not specs:
        return None
    return any(
        entity.role in _DIRECTIONAL_ROLES for spec in specs for entity in spec.resolved.entities
    )


def _success_directional(
    region: RegionResult,
    *,
    role_query: str | None,
    entities: Sequence[str] = (),
    entity_roles: Mapping[str, list[DoorRole]] | None = None,
) -> bool:
    """Infer whether a successful leg needs directional restatement.

    A definite answer whose members declare one role (`RegionResult.answered_roles`)
    places every entity on that role by structure, so a bare echo resolves the same and
    the leg is not directional. Otherwise use resolved Specs when available. For
    `entity_ambiguous` without a Spec, use the door's per-entity axis map. Other cases
    without Spec evidence use `role_query`. A non-empty query marks direction as possible.
    """
    if region.status == "definite" and len(region.answered_roles or ()) == 1:
        return False
    found = _region_has_directional_entity(region)
    if found is None and region.no_data_reason == "entity_ambiguous":
        roles = entity_roles or {}
        return any(roles.get(name) for name in entities)
    if found is not None:
        return found
    return bool(role_query)


def _axis_parties(roles: Sequence[DoorRole]) -> dict[RoleAxis | None, Party | None]:
    """Each distinct axis of `roles`, in mention order, with the party its first occurrence
    names. A name with no role has the one axis None."""
    parties: dict[RoleAxis | None, Party | None] = {}
    for role in roles:
        parties.setdefault(role.axis, role.party)
    return parties or {None: None}


def _leg_parsed_form(
    variable_text: str,
    *,
    entities: Sequence[str],
    date_request: DateRequest | None,
    unit_text: str | None,
    sources: Sequence[SourceMention] = (),
    source_code: str | None = None,
    entity_roles: Mapping[str, list[DoorRole]] | None = None,
    member_entities: Collection[str] = (),
    whole_entities: Collection[str] = (),
    operations: Sequence[Operation] = (),
    open_axes: Collection[RoleAxis] = (),
    separate: bool = False,
) -> ParsedPart | None:
    """Build the leg's inputs as one parsed part, the form `NoData.options` are built from.

    Each entity appears once per distinct axis the door gave it, with that axis as
    `role_text`, as the parsed door reads a name repeated on opposite axes. A creditor or
    debtor is written as its party (`role_text.role_text_for`), so the restatement draws no
    contradiction the original did not. An entity without an axis appears bare. An entity
    of `member_entities` states `members` on each end it asks for them on
    (`role_text.asks_members`), and one of `whole_entities` states `members: false` on
    every other end, so a reposted part reads the set as this leg did.
    `sources` are the mentions it echoes (`restated_sources`), so a reposted part answers
    from the same sources, and `source_code` is the publisher code it names. The leg's
    open roles appear as their axes in `open_roles`, and the axes its operations open ride
    on the operations. A leg compared with the others states `separate`. Return `None`
    when `ParsedPart` bounds reject any input.
    """
    roles = entity_roles or {}
    try:
        return ParsedPart(
            variable_text=variable_text,
            entities=[
                ParsedEntity(
                    text=e,
                    role_text=role_text_for(axis, party=party) if axis is not None else None,
                    members=_restated_members(
                        asks_members(roles.get(e) or (), axis, asked=e in member_entities),
                        whole=e in whole_entities,
                    ),
                )
                for e in entities
                for axis, party in _axis_parties(roles.get(e) or ()).items()
            ]
            or None,
            time_text=_date_request_to_time_text(date_request),
            unit_text=unit_text,
            sources=list(sources),
            source_code=source_code,
            operations=list(operations),
            open_roles=sorted(open_axes) or None,
            separate=separate,
        )
    except ValidationError:
        return None


def _restated_members(asked: bool, *, whole: bool) -> bool | None:
    """A restated entity's `members`: true where it asks for its set's members, false where
    the door stated it whole, else left out."""
    if asked:
        return True
    return False if whole else None


def _leg_restatement(
    variable_text: str,
    *,
    entities: Sequence[str],
    date_request: DateRequest | None,
    unit_text: str | None,
    sources: Sequence[SourceMention] = (),
    source_code: str | None = None,
    directional: bool = False,
    entity_roles: Mapping[str, list[DoorRole]] | None = None,
    member_entities: Collection[str] = (),
    whole_entities: Collection[str] = (),
    operations: Sequence[Operation] = (),
    open_axes: Collection[RoleAxis] = (),
    separate: bool = False,
) -> ParsedPart | None:
    """Build the parsed-door echo, or `None` when no echo is safe.

    The echo is the leg's parsed form (`_leg_parsed_form`) when every direction is
    named. If direction is known but no entity has an axis, return `None`; an
    entity-free directional leg can still echo. If `ParsedPart` bounds reject any input,
    return `None`.
    """
    roles = entity_roles or {}
    if entities and directional and not any(roles.get(name) for name in entities):
        return None
    return _leg_parsed_form(
        variable_text,
        entities=entities,
        date_request=date_request,
        unit_text=unit_text,
        sources=sources,
        source_code=source_code,
        entity_roles=roles,
        member_entities=member_entities,
        whole_entities=whole_entities,
        operations=operations,
        open_axes=open_axes,
        separate=separate,
    )


def _placeholder_no_data(
    variable: str,
    index: int,
    *,
    reason: NoDataReason,
    entities: Sequence[str] = (),
    date_request: DateRequest | None = None,
    unit_text: str | None = None,
    sources: Sequence[SourceMention] = (),
    source_code: str | None = None,
    role_query: str | None = None,
    entity_roles: Mapping[str, list[DoorRole]] | None = None,
    member_entities: Collection[str] = (),
    whole_entities: Collection[str] = (),
    operations: tuple[Operation, ...] = (),
    open_axes: Collection[RoleAxis] = (),
    separate: bool = False,
    degraded: bool = False,
) -> RegionResult:
    """Build a `no_data` result for a leg with no separate answer: `timed_out` for one
    the soft deadline cut short, `variable_not_resolved` for one whose error was swallowed.

    Its restatement and operations use the leg's inputs. The door's axis map supplies
    entity roles; without an axis, a non-empty `role_query` makes direction
    uncertain and suppresses the echo. `degraded` marks a swallowed error, which reads as a
    real miss. The deadline's cut is reported by `timed_out`.
    """
    restatement = _leg_restatement(
        variable,
        entities=entities,
        date_request=date_request,
        unit_text=unit_text,
        sources=sources,
        source_code=source_code,
        directional=bool(role_query),
        entity_roles=entity_roles,
        member_entities=member_entities,
        whole_entities=whole_entities,
        operations=operations,
        open_axes=open_axes,
        separate=separate,
    )
    return RegionResult(
        variable_text=variable,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=(),
        timing_by_step={},
        earliest_index=index,
        restatement=restatement,
        operations=operations,
        separate=separate,
        degraded=degraded,
    )


def _bind_phrases(
    dropped_qualifier_phrases: list[str] | None, operations: Sequence[Operation]
) -> list[str] | None:
    """Return the leg's dropped phrases followed by its operation phrases, each once.

    Bind renders, matches and validates the two alike. A lone phrase that extract
    records as an operation rather than a dropped qualifier therefore sends bind the
    same prompt, and a `requested_all` claim on it opens the slot it names.
    """
    if not operations:
        return dropped_qualifier_phrases
    return list(
        dict.fromkeys([*(dropped_qualifier_phrases or ()), *(o.phrase for o in operations)])
    )


@dataclass(frozen=True, slots=True)
class FanOutDeps:
    """The clients and caches every leg of a request reads through: the graph, entity
    resolver and admission, the model client and binder, the SDMX client, the request's
    coverage snapshot, and the optional materialisation readers, rate tables, population
    memo and place-options pool (`EngineOptions`)."""

    graph: EngineGraphClient
    resolver: EntityResolver
    admission: Admission
    llm: SupportsLLM
    binder: Binder
    sdmx: EngineSdmxClient
    coverage: CoverageSnapshot
    materialise_graph: GraphReader | None = None
    materialise_sdmx: MaterialiseSdmxClient | None = None
    rate_cache: RateTableCache | None = None
    population_memo: OptionsPopulationMemo | None = None
    place_options_pool: PlaceOptionsPool | None = None


@dataclass(frozen=True, slots=True)
class RunPolicy:
    """How a request's legs run. `deadline` is the request's soft deadline. Under
    `degrade_on_error` a leg's application error becomes a `no_data` part; without it any
    error fails the response. `use_semaphore` makes the legs draw on the request's shared
    semaphore (`concurrency.bounded_semaphore`). `pac` enables place-as-constraint, and the
    remaining flags are the response's options (`EngineOptions`)."""

    deadline: float
    degrade_on_error: bool
    use_semaphore: bool
    pac: bool = False
    include_option_coverage: bool = False
    stream_slot_options: bool = False
    include_observations: bool = False
    stream_observations: bool = False


def _leg_reading(part: InterpretedPart) -> LegReading:
    """What `part`'s leg reads its names as."""
    return LegReading(
        entities=list(part.entities),
        entity_roles=dict(part.entity_roles),
        member_entities=part.member_entities,
        whole_entities=part.whole_entities,
        source_scope=part.source_scope,
        source_code=part.source_code,
    )


def _leg_recall_text(part: InterpretedPart) -> str:
    """`part`'s measure less the words its sources and code state, then every coded
    qualifier's phrase, verbatim (`recall_text`), which every user-visible surface of its
    leg reads."""
    return recall_text(
        _measure_words(part.variable_text, part.source_scope, part.source_code),
        part.coded_qualifiers,
    )


def _unanswered_leg(
    part: InterpretedPart, index: int, *, reason: NoDataReason, degraded: bool = False
) -> RegionResult:
    """The `no_data` result of `part`'s leg when it has no answer of its own
    (`_placeholder_no_data`)."""
    return _placeholder_no_data(
        _leg_recall_text(part),
        index,
        reason=reason,
        entities=list(part.entities),
        date_request=part.date_request,
        unit_text=part.unit_text,
        sources=restated_sources(part.source_scope, None),
        source_code=_code_text(part.source_code),
        role_query=part.role_query,
        entity_roles=dict(part.entity_roles),
        member_entities=part.member_entities,
        whole_entities=part.whole_entities,
        operations=part.operations,
        open_axes=part.open_axes,
        separate=part.separate,
        degraded=degraded,
    )


async def _stream_one_variable(
    part: InterpretedPart,
    i: int,
    *,
    request: InterpretedRequest,
    deps: FanOutDeps,
    policy: RunPolicy,
    pre_resolved: dict[str, Resolution] | None,
    queue: asyncio.Queue[Event | _RegionDone | _TaskFailed],
    landed: list[RegionResult],
    sem: asyncio.Semaphore | None,
    phase: LegPhase,
    hold: HeldEvents | None = None,
) -> None:
    """Run the leg of `part`, the request's part `i`, queue its events, then send one
    terminal marker.

    Under `policy.degrade_on_error` a non-infrastructure error becomes `no_data`;
    without it any error fails the response. `EngineInfraError` and the conversion-table
    failures in `RATE_TABLE_REFUSALS` always fail the response. The part's coded
    qualifiers' phrases join its measure as its recall and restatement text, while the
    measure stays bare for structured resolution. A source scope is what the leg answers
    under, and its source words leave the measure (`_measure_words`). Resolution reads the
    measure, its recall text, its role query and the request's `query_text` without the
    provider-scope phrases of the part's scope intake (`stated_scope.without_scope_phrases`);
    the restatement keeps them. A source refusal, or a scope allowing nothing, makes the
    leg answer no_data and run no step (`source_refusal_result`, `empty_scope_result`). The
    part's publisher code supplies the statistical variables for recall, its words leave
    the measure, and its refusal yields `no_data` after the source refusals
    (`source_code_refusal_result`).

    The part's operations ride on the final region and its restatement, and their phrases
    join its bind phrases for this leg's bind alone (`_bind_phrases`). Its open axes and
    the flow axes its operations run over are the axes resolution leaves open
    (`asked_open_axes`); place binding drops an axis a place binds, and the part warns for
    each axis the answer drops, including each a whole population asked member by member
    opens (`RegionResult.listed_axes`, `with_dropped_open_roles`). `pre_resolved` are the
    leg's resolved entities, pins included. The final region is appended to `landed`
    before its terminal marker is queued. `phase` records the step the leg is in
    (`dfo_apis.search.runtime.budgets.leg_phase`). `hold` buffers the leg's first `frame`
    or `shape` event and all events that follow (`HeldEvents`), released before the
    completion marker if the final region has a matching measure and an elected measure
    appears in its wording (`RegionResult.no_measure_matched`,
    `RegionResult.elected_measure_unnamed`); otherwise the fan-out collects the unreleased
    events by leg index, including from legs cancelled at the deadline.
    """
    track_leg_phase(phase)
    v = part.variable_text
    scope_intake = part.scope_intake
    operations = part.operations
    open_axes = part.open_axes
    separate = part.separate
    code = _code_text(part.source_code)
    own = _leg_reading(part)

    def texts(reading: LegReading) -> tuple[str, str]:
        """The leg's variable less the words its reading's sources and its code state, and
        that variable plus every sidecar CodedQualifier's phrase, verbatim, which every
        user-visible surface below reads."""
        words = _measure_words(v, reading.source_scope, reading.source_code)
        return words, recall_text(words, part.coded_qualifiers)

    def measure_text(text: str, reading: LegReading) -> str:
        """`text` less the words `reading`'s sources and code state (`_measure_words`) and
        the words a scope phrase states, or those words whole where the phrases fill them."""
        words = _measure_words(text, reading.source_scope, reading.source_code)
        return without_scope_phrases(words, scope_intake) or words

    def detect_text(reading: LegReading) -> str:
        """The text the pass of `reading` recalls on: its recall text less the words a
        scope phrase states, or the whole text where the phrases fill it."""
        variable_text = texts(reading)[1]
        return without_scope_phrases(variable_text, scope_intake) or variable_text

    async def to_queue(event: Event) -> None:
        await queue.put(event)

    emit = hold.emit if hold is not None else to_queue

    async def _run(reading: LegReading) -> RegionResult:
        scope = reading.source_scope
        part_code = reading.source_code
        words = texts(reading)[0]
        if isinstance(scope, SourceRefusal):
            return source_refusal_result(words, scope, timing_by_step=request.timing)
        if scope is not None and not scope.allowed:
            return empty_scope_result(words, scope, timing_by_step=request.timing)
        if isinstance(part_code, SourceCodeRefusal):
            return source_code_refusal_result(words, part_code, timing_by_step=request.timing)
        # The words a scope phrase states are the scope entry's alone, so the leg's
        # binders and qualifier matching read the texts without them. Its restatement
        # keeps them, so posting it states the same scope. A text the phrases fill whole
        # is read as it is.
        query_text = request.query_text
        return await resolve_variable(
            measure_text(v, reading),
            entities=reading.entities,
            date_request=part.date_request,
            detect_query=detect_text(reading),
            role_query=without_scope_phrases(part.role_query, scope_intake) or part.role_query,
            entity_roles=reading.entity_roles,
            member_entities=reading.member_entities,
            whole_entities=reading.whole_entities,
            unit_text=part.unit_text,
            unit_text_best_effort=part.unit_best_effort,
            source_scope=scope,
            source_code=part_code if isinstance(part_code, SeriesCodeMembers) else None,
            dropped_qualifier_phrases=_bind_phrases(list(part.bind_phrases), operations),
            exclusions=part.exclusions,
            operations=operations,
            measure_words=lambda text: measure_text(text, reading),
            open_axes=asked_open_axes(open_axes, operations),
            query_text=query_text and (without_scope_phrases(query_text, scope_intake) or None),
            unclaimed=request.unclaimed,
            qualifiers=part.coded_qualifiers,
            pac=policy.pac,
            graph=deps.graph,
            resolver=deps.resolver,
            admission=deps.admission,
            llm=deps.llm,
            binder=deps.binder,
            sdmx=deps.sdmx,
            base_timing=request.timing,
            pre_resolved=pre_resolved,
            entity_surfaces=dict(part.entity_surfaces),
            entity_words=dict(part.entity_words),
            variable_index=i,
            emit=emit,
            coverage=deps.coverage,
            door=request.door,
            scope_intake=scope_intake,
            sources_alone=part.table_words,
            posted_quantity=part.quantity,
            options=EngineOptions(
                deadline=policy.deadline,
                include_option_coverage=policy.include_option_coverage,
                stream_slot_options=policy.stream_slot_options,
                include_observations=policy.include_observations,
                stream_observations=policy.stream_observations,
                materialise_graph=deps.materialise_graph,
                materialise_sdmx=deps.materialise_sdmx,
                rate_cache=deps.rate_cache,
                population_memo=deps.population_memo,
                place_options_pool=deps.place_options_pool,
            ),
        )

    try:
        if sem is not None:
            enter_phase("variable_slot")
            async with sem:
                region = await _run(own)
        else:
            region = await _run(own)
    except Exception as exc:
        # Shared graph readers can raise the data-tools deadline directly.
        # A required read has no truthful fallback, even in a multi-part answer.
        if graph_read_cut(exc):
            note_lost_read("required graph read", exc)
            await queue.put(_TaskFailed(index=i, exc=GraphDeadlineFailure.from_cut(exc)))
            return
        # Infrastructure and conversion-table failures refuse the request. A placeholder
        # no_data would read as real missing data.
        if isinstance(exc, (EngineInfraError, *RATE_TABLE_REFUSALS)) or not policy.degrade_on_error:
            await queue.put(_TaskFailed(index=i, exc=exc))
            return
        region = _unanswered_leg(part, i, reason="variable_not_resolved", degraded=True)
    else:
        # See RegionResult.restatement -- resolve_variable itself builds no
        # restatement (it has no ParsedPart dependency), so the leg's
        # echo is attached here, from the leg's inputs.
        variable_text = texts(own)[1]
        sources = restated_sources(own.source_scope, answered_provenance(region))
        restatement = _leg_restatement(
            variable_text,
            entities=own.entities,
            date_request=part.date_request,
            unit_text=part.unit_text,
            sources=sources,
            source_code=code,
            directional=_success_directional(
                region,
                role_query=part.role_query,
                entities=own.entities,
                entity_roles=own.entity_roles,
            ),
            entity_roles=own.entity_roles,
            member_entities=own.member_entities,
            whole_entities=own.whole_entities,
            operations=operations,
            open_axes=open_axes,
            separate=separate,
        )
        region = dataclasses.replace(
            region,
            variable_text=variable_text,
            separate=separate,
            restatement=restatement,
            parsed_form=_leg_parsed_form(
                variable_text,
                entities=own.entities,
                date_request=part.date_request,
                unit_text=part.unit_text,
                sources=sources,
                source_code=code,
                entity_roles=own.entity_roles,
                member_entities=own.member_entities,
                whole_entities=own.whole_entities,
                operations=operations,
                open_axes=open_axes,
                separate=separate,
            ),
        )
        region = with_dropped_open_roles(
            with_runnable_operations(region, operations), open_axes | region.listed_axes
        )
    # Release the buffered events ahead of the marker when the final region's words name
    # what it elected, so the request cannot answer as a catalogue on this part's account.
    if hold is not None and not (region.no_measure_matched or region.elected_measure_unnamed):
        await hold.release()
    # Ownership attaches the instant `region` is final, ahead of the marker.
    landed.append(region)
    await queue.put(_RegionDone(index=i, region=region))


def _code_text(code: PartCode | None) -> str | None:
    """The publisher code to echo in the leg's restatement."""
    return None if code is None else code.code


def _measure_words(
    variable: str, scope: SourceScope | SourceRefusal | None, code: PartCode | None
) -> str:
    """`variable` less the words of the sources its leg's `scope` resolved
    (`source_scope.without_source_words`) and of its publisher `code`
    (`source_code.without_code_words`), so one span has one reading on every door."""
    if isinstance(scope, SourceScope):
        variable = without_source_words(variable, scope)
    return variable if code is None else without_code_words(variable, code.code)


@dataclass(slots=True)
class _FanOutProgress:
    """Mutable fold state `run_parts`'s queue-draining loop
    threads through `_handle_fanout_item`: which leg indices have landed so
    far and the first hard failure any leg raised.
    """

    results: dict[int, RegionResult]
    n_pending: int
    first_failure: BaseException | None = None


def _handle_fanout_item(
    progress: _FanOutProgress, item: Event | _RegionDone | _TaskFailed
) -> Event | None:
    """Fold one queue item into `progress`, or pass an Event through
    unchanged. `_stream_one_variable` has already appended a `_RegionDone`'s
    region to `landed`, so this fold feeds only the terminal
    `out.regions` assembly at the end of `run_parts`.
    """
    if isinstance(item, _RegionDone):
        progress.results[item.index] = item.region
        progress.n_pending -= 1
        return None
    if isinstance(item, _TaskFailed):
        if progress.first_failure is None:
            progress.first_failure = item.exc
        progress.n_pending -= 1
        return None
    return item


async def run_parts(
    request: InterpretedRequest,
    *,
    deps: FanOutDeps,
    policy: RunPolicy,
    out: _FanOutResult,
    pre_resolved: Sequence[Mapping[str, Resolution]] | None = None,
) -> AsyncGenerator[Event]:
    """Run one leg per part of `request` and yield each leg's events as they arrive.

    The deadline and caller-initiated close cancel unfinished legs. Any
    abnormal exit also cancels and awaits every trailing task owned by landed
    regions. Cancellation runs in two passes so a pending cancellation during
    the awaits cannot leave later handles running. Normal completion, including
    a soft timeout, returns live handles through `out.regions`, one per part in posted
    order, a part the deadline cut answering `timed_out`.

    Each leg reads its part whole (`InterpretedPart`) and the request's door, query text
    and unclaimed stretches. `pre_resolved` gives each leg its resolved entities, pins
    included; None gives each leg its part's pins, or none. When a part has table words,
    the request's text names sources and nothing else, and each leg holds its `frame` and
    `shape` events until its final region shows those words name its elected measure. Once
    every leg has finished or been cancelled at the deadline, the unreleased events go into
    `out.withheld` (`_stream_one_variable`).
    """
    parts = request.parts
    queue: asyncio.Queue = asyncio.Queue()
    landed: list[RegionResult] = []
    # The request's single shared semaphore (dfo_apis.search.runtime.budgets.concurrency),
    # not one built here: dataset_resubmit.handle's identity/candidate
    # promotes draw from the SAME instance, so a mixed request's two tracks
    # share one ceiling instead of each reaching SEARCH_MAX_VARIABLE_CONCURRENCY
    # independently. Fail-closed -- bounded_semaphore() raises when called
    # outside core.resolve_events' scope, rather than silently running
    # this fan-out unbounded.
    sem = bounded_semaphore() if policy.use_semaphore else None
    phases = [LegPhase() for _ in parts]
    # Keep each leg's buffered events by index so they can be collected after cancellation.
    holds = (
        {i: HeldEvents(queue.put) for i in range(len(parts))}
        if any(part.table_words is not None for part in parts)
        else {}
    )
    resolved = (
        [dict(resolutions) for resolutions in pre_resolved]
        if pre_resolved is not None
        else [dict(part.pins) or None for part in parts]
    )
    tasks = [
        asyncio.create_task(
            _stream_one_variable(
                part,
                i,
                request=request,
                deps=deps,
                policy=policy,
                pre_resolved=resolved[i],
                queue=queue,
                landed=landed,
                sem=sem,
                phase=phases[i],
                hold=holds.get(i),
            )
        )
        for i, part in enumerate(parts)
    ]

    progress = _FanOutProgress(results={}, n_pending=len(tasks))
    timed_out = False
    deadline = policy.deadline

    try:
        try:
            while progress.n_pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=remaining)
                except TimeoutError:
                    timed_out = True
                    break
                ev = _handle_fanout_item(progress, item)
                if ev is not None:
                    yield ev

            # The deadline fired with legs still pending: any leg that finished
            # and enqueued its terminal marker in the instant the deadline fired
            # must not be discarded because this generator was briefly slow
            # (backpressure), so drain the queue before giving up.
            while progress.n_pending > 0 and not queue.empty():
                ev = _handle_fanout_item(progress, queue.get_nowait())
                if ev is not None:
                    yield ev
            if timed_out:
                _log_unfinished_legs(tasks, phases)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        if progress.first_failure is not None:
            # Every leg finishes (or is cancelled above) before this fails loud,
            # matching `asyncio.gather(return_exceptions=True)`.
            raise progress.first_failure
    except BaseException:
        # `out.regions` is never assigned on this path, so these handles
        # reach no caller. Cancelling every task and awaiting them stay two
        # loops: this exception can be, or be shadowed by, this generator's
        # pending cancellation, and an interleaved cancel-then-await per
        # region gives that cancellation its first landing point inside
        # region 0's await, leaking every later region. `task.cancel()`
        # awaits nothing, so every task is cancelled whatever happens to the
        # awaits.
        await cancel_trailing_tasks(landed)
        raise

    for i, part in enumerate(parts):
        if i not in progress.results:
            progress.results[i] = _unanswered_leg(part, i, reason="timed_out")
    out.regions = [progress.results[i] for i in range(len(parts))]
    out.withheld = [event for i in sorted(holds) for event in holds[i].withheld]
    out.timed_out = timed_out


def _log_unfinished_legs(tasks: Sequence[asyncio.Task], phases: Sequence[LegPhase]) -> None:
    """Log one line per leg still running when the soft deadline fired, naming its step."""
    for i, (task, phase) in enumerate(zip(tasks, phases, strict=True)):
        if not task.done():
            logger.warning(
                "soft deadline: leg %d of %d unfinished in phase %s", i, len(tasks), phase.name
            )


async def _resolve_entities_bounded(
    unique_entities: list[str],
    *,
    resolver: EntityResolver,
    deadline: float,
    surfaces: Mapping[str, str] | None = None,
) -> dict[str, Resolution]:
    """Resolve the deduplicated names in one resolver call before fan-out.

    Caller-side limits cap the names at `SEARCH_MAX_ENTITIES` on every door
    (`entity_checks.check_entity_count`). `surfaces` maps a
    name to the query words it resolves through (`surface_resolution.resolve_names`).
    `await_bounded` bounds the wait by the shared monotonic deadline.
    """
    if not unique_entities:
        return {}

    resolutions = await await_bounded(
        resolve_names(unique_entities, resolver=resolver, surfaces=surfaces or {}),
        deadline=deadline,
    )
    return dict(zip(unique_entities, resolutions, strict=True))
