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
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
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
from dfo_apis.search.models.terms.identity import (
    IdentityBindingValue,
)
from dfo_apis.search.models.terms.vocab import (
    EntryPath,
    NoDataReason,
)
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier, recall_text
from dfo_apis.search.reading.matches.stated_scope import without_scope_phrases
from dfo_apis.search.reading.matches.surface_resolution import resolve_names
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole, Party, asks_members, role_text_for
from dfo_apis.search.resolve.election.source_choice import (
    ContestedOrganisation,
    read_as_party,
    read_as_source,
    read_organisations,
)
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool
from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.resolve.records.events import Event, HeldEvents
from dfo_apis.search.resolve.records.result import (
    RegionResult,
    empty_scope_result,
    source_code_refusal_result,
    source_refusal_result,
    with_dropped_open_roles,
    with_runnable_operations,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Detected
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
from dfo_apis.search.scope.state import ScopeIntake
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

if TYPE_CHECKING:
    from dfo_apis.search.resolve.grounding.state_records import PartExclusions


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LegReading:
    """What a leg reads the question's names as: its entities, the roles of each
    (`DoorRole`), those asked for as their members, its compiled source scope, and its
    publisher code compiled within that scope (`source_code.compile_part_code`)."""

    entities: list[str]
    entity_roles: dict[str, list[DoorRole]]
    member_entities: frozenset[str]
    source_scope: SourceScope | SourceRefusal | None
    source_code: PartCode | None = None


@dataclass(frozen=True, slots=True)
class PartyReading:
    """The readings of a leg whose reading reads its `contested` organisations as its
    source (`extraction_prep._ExtractionPrep.per_variable_party_readings`), one per organisation the
    query names: `reading`, with every one of them as a party to the flow, named as an entity
    and left out of the leg's sources, and `reading_with`, with those whose words it is given
    as parties and the rest as sources."""

    contested: tuple[ContestedOrganisation, ...]
    reading: LegReading
    reading_with: Callable[[frozenset[str]], LegReading]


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
    (`role_text.asks_members`).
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
                    members=asks_members(roles.get(e) or (), axis, asked=e in member_entities),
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


def answered_provenance(region: RegionResult) -> str | None:
    """The declared dataset a leg's answer binds: the one every Spec's identity binds as
    its source, else the one a no-data run settled on (`RegionResult.settled_dataset`),
    else none.

    The one opt-in table electing a shape names is bound but was not asked for, so naming
    it makes a reposted part read only that table. With no `specs`, use the region's
    `settled_dataset` even if there is no flagged match.
    """
    if not region.specs:
        return region.settled_dataset
    bound: set[str | None] = set()
    for spec in region.specs:
        binding = (spec.definition.identity.facets or {}).get("provenance")
        bound.add(binding.ref if isinstance(binding, IdentityBindingValue) else None)
    if len(bound) == 1 and (source := bound.pop()) in get_index().datasets:
        return source
    return None


def restated_sources(
    scope: SourceScope | SourceRefusal | None,
    answered: str | None,
) -> list[SourceMention]:
    """The source mentions a leg's restatement includes: those its part posted, each with
    the reference it resolved to (`SourceScope.mentions`, `SourceRefusal.mentions`), else,
    for a part that names no source, the dataset its answer binds (`answered`, from
    `answered_provenance`) as one included mention, so posting the restatement mints the
    same `spec_id`."""
    if scope is not None:
        return list(scope.mentions)
    return [SourceMention(ref=answered)] if answered is not None else []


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


async def _stream_one_variable(
    v: str,
    i: int,
    *,
    entities: list[str],
    date_request: DateRequest | None,
    query: str,
    pac: bool,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    binder: Binder,
    sdmx: EngineSdmxClient,
    base_timing: dict[str, int],
    pre_resolved: dict[str, Resolution] | None,
    deadline: float,
    queue: asyncio.Queue[Event | _RegionDone | _TaskFailed],
    landed: list[RegionResult],
    sem: asyncio.Semaphore | None,
    degrade_on_error: bool,
    entity_surfaces: dict[str, str] | None = None,
    entity_words: dict[str, str] | None = None,
    include_option_coverage: bool = False,
    stream_slot_options: bool = False,
    include_observations: bool = False,
    stream_observations: bool = False,
    role_query: str | None = None,
    entity_roles: dict[str, list[DoorRole]] | None = None,
    member_entities: frozenset[str] = frozenset(),
    unit_text: str | None = None,
    unit_text_best_effort: bool = False,
    source_scope: SourceScope | SourceRefusal | None = None,
    source_code: PartCode | None = None,
    dropped_qualifier_phrases: list[str] | None = None,
    exclusions: PartExclusions | None = None,
    operations: tuple[Operation, ...] = (),
    open_axes: frozenset[RoleAxis] = frozenset(),
    separate: bool = False,
    query_text: str | None = None,
    unclaimed: tuple[str, ...] = (),
    qualifiers: tuple[CodedQualifier, ...] | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    coverage: CoverageSnapshot,
    phase: LegPhase,
    door: EntryPath = "parsed",
    scope_intake: ScopeIntake | None = None,
    party_reading: PartyReading | None = None,
    table_words: str | None = None,
    hold: HeldEvents | None = None,
) -> None:
    """Run one variable leg, queue its events, then send one terminal marker.

    With `degrade_on_error=False`, any error fails the response. With it enabled,
    non-infrastructure errors become `no_data`. `EngineInfraError` and the conversion-table
    failures in `RATE_TABLE_REFUSALS` always fail the response. The qualifier sidecar is appended to the
    recall/restatement text while `v` stays bare for structured resolution. `source_scope`
    is the leg's compiled source mentions. A scope is what the leg answers under, and its
    source words leave `v` (`_measure_words`). Resolution reads `v`, its recall text, its
    role query and `query_text` without the provider-scope phrases in `scope_intake`
    (`stated_scope.without_scope_phrases`). The restatement keeps those phrases. A refusal, or a
    scope allowing nothing, makes the leg answer no_data and run no step
    (`source_refusal_result`, `empty_scope_result`). `source_code` is the leg's compiled
    publisher code. It supplies the statistical variables for recall, its words are
    removed from `v`, and its refusal yields `no_data` after checking source refusals
    (`source_code_refusal_result`).
    `entity_surfaces` maps an entity name to the query words its recall resolves it through.
    `entity_words` maps an entity name to the request's words for it, which bind masks
    in the variable phrase (`ResolveState.entity_texts`).
    `member_entities` are the entities asked for as their members
    (`ResolveState.member_entities`), which the restatement states.
    `entity_roles` also supplies the axes written into the leg's restatement, which includes
    its source mentions (`restated_sources`). `operations` ride on the final
    region and its restatement, their phrases join `dropped_qualifier_phrases` for this leg's
    bind alone, and the region opens the slots they run over. `open_axes` are the leg's
    open roles. Together with the flow axes its operations run over they are the axes
    resolution leaves open (`asked_open_axes`). Place binding drops an axis a place binds,
    and the part warns for each, and each a whole population asked member by
    member opens (`RegionResult.listed_axes`), that the answer drops
    (`with_dropped_open_roles`). `separate` marks a leg compared with the
    others (`RegionResult.separate`). The final region is appended to `landed` before
    its terminal marker is queued. `phase` records the step the leg is in
    (`dfo_apis.search.runtime.budgets.leg_phase`). `door` is the door the leg was posted on
    (`resolve_variable`). `scope_intake` is the leg's posted scope entries and total
    intent (`resolve_variable`). `party_reading` is the leg's reading with contested
    organisations as parties where its reads them as its source: before any pass the leg
    decides how it reads each organisation (`source_choice.read_organisations`) and runs the
    one reading that assigns them so. The answer discloses each organisation's reading and
    the restatement states it. `table_words` are the request's words for the tables
    the part covers (`source_scan.SourcesAlone.table_words`), set when the request's text
    names sources and nothing else (`resolve_variable`). `hold` buffers the leg's first
    `frame` or `shape` event and all events that follow (`HeldEvents`). Release them before
    the completion marker if the final region has a matching measure and an
    elected measure appears in its wording (`RegionResult.no_measure_matched`,
    `RegionResult.elected_measure_unnamed`). Otherwise the fan-out collects the unreleased
    events by leg index, including from legs cancelled at the deadline.
    """
    track_leg_phase(phase)
    code = _code_text(source_code)
    own = LegReading(
        entities=entities,
        entity_roles=entity_roles or {},
        member_entities=member_entities,
        source_scope=source_scope,
        source_code=source_code,
    )

    def texts(reading: LegReading) -> tuple[str, str]:
        """The leg's variable less the words its reading's sources and its code state, and
        that variable plus every sidecar CodedQualifier's phrase, verbatim, which every
        user-visible surface below reads."""
        words = _measure_words(v, reading.source_scope, reading.source_code)
        return words, recall_text(words, qualifiers)

    def pass_variable(reading: LegReading) -> str:
        """The variable the pass of `reading` resolves (`measure_text`)."""
        return measure_text(v, reading)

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

    async def _run(reading: LegReading, detected: Detected | None = None) -> RegionResult:
        scope = reading.source_scope
        part_code = reading.source_code
        words = texts(reading)[0]
        if isinstance(scope, SourceRefusal):
            return source_refusal_result(words, scope, timing_by_step=base_timing)
        if scope is not None and not scope.allowed:
            return empty_scope_result(words, scope, timing_by_step=base_timing)
        if isinstance(part_code, SourceCodeRefusal):
            return source_code_refusal_result(words, part_code, timing_by_step=base_timing)
        # The words a scope phrase states are the scope entry's alone, so the leg's
        # binders and qualifier matching read the texts without them. Its restatement
        # keeps them, so posting it states the same scope. A text the phrases fill whole
        # is read as it is.
        asked_roles = role_query if role_query is not None else query
        return await resolve_variable(
            pass_variable(reading),
            entities=reading.entities,
            date_request=date_request,
            detect_query=detect_text(reading),
            detected=detected,
            role_query=without_scope_phrases(asked_roles, scope_intake) or asked_roles,
            entity_roles=reading.entity_roles,
            member_entities=reading.member_entities,
            unit_text=unit_text,
            unit_text_best_effort=unit_text_best_effort,
            source_scope=scope,
            source_code=part_code if isinstance(part_code, SeriesCodeMembers) else None,
            dropped_qualifier_phrases=_bind_phrases(dropped_qualifier_phrases, operations),
            exclusions=exclusions,
            operations=operations,
            measure_words=lambda text: measure_text(text, reading),
            open_axes=asked_open_axes(open_axes, operations),
            query_text=query_text and (without_scope_phrases(query_text, scope_intake) or None),
            unclaimed=unclaimed,
            qualifiers=qualifiers,
            pac=pac,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            binder=binder,
            sdmx=sdmx,
            base_timing=base_timing,
            pre_resolved=pre_resolved,
            entity_surfaces=entity_surfaces,
            entity_words=entity_words,
            variable_index=i,
            emit=emit,
            coverage=coverage,
            door=door,
            scope_intake=scope_intake,
            sources_alone=table_words,
            options=EngineOptions(
                deadline=deadline,
                include_option_coverage=include_option_coverage,
                stream_slot_options=stream_slot_options,
                include_observations=include_observations,
                stream_observations=stream_observations,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
            ),
        )

    async def _read() -> tuple[RegionResult, LegReading]:
        """The leg's answer and the reading it stands on: its original reading, where the data read every
        contested organisation as its source (`source_choice.read_organisations`), the
        reading with every one as an entity where they read every one as a party, and else
        the reading with those they read as parties as entities and the rest as sources.
        The answer discloses each organisation's reading where its words or data call for
        it (`source_choice.read_as_source`, `source_choice.read_as_party`)."""
        if party_reading is None:
            return await _run(own), own
        contested = party_reading.contested
        organisations = await read_organisations(
            contested,
            party_text=detect_text(party_reading.reading),
            party_variable=pass_variable(party_reading.reading),
            party_scope=party_reading.reading.source_scope,
            party_code=party_reading.reading.source_code,
            source_text=detect_text(own),
            source_variable=pass_variable(own),
            source_scope=own.source_scope,
            source_code=own.source_code,
            graph=graph,
        )
        parties = frozenset(
            organisation.words
            for organisation, reading in zip(contested, organisations.readings, strict=True)
            if reading.role == "party"
        )
        if not parties:
            leg = own
        elif len(parties) == len(contested):
            leg = party_reading.reading
        else:
            leg = party_reading.reading_with(parties)
        # A uniform reading's pass recalls from the detection that chose it, so its text is
        # searched once (`interpret.recall`). A mixed one detects its text.
        region = await _run(leg, organisations.detected)
        for organisation, reading in zip(contested, organisations.readings, strict=True):
            if reading.role == "party":
                region = read_as_party(region, organisation, reading)
            else:
                region = read_as_source(region, organisation)
        return region, leg

    try:
        if sem is not None:
            enter_phase("variable_slot")
            async with sem:
                region, reading = await _read()
        else:
            region, reading = await _read()
    except Exception as exc:
        # Shared graph readers can raise the data-tools deadline directly.
        # A required read has no truthful fallback, even in a multi-part answer.
        if graph_read_cut(exc):
            note_lost_read("required graph read", exc)
            await queue.put(_TaskFailed(index=i, exc=GraphDeadlineFailure.from_cut(exc)))
            return
        # Infrastructure and conversion-table failures refuse the request. A placeholder
        # no_data would read as real missing data.
        if isinstance(exc, (EngineInfraError, *RATE_TABLE_REFUSALS)) or not degrade_on_error:
            await queue.put(_TaskFailed(index=i, exc=exc))
            return
        region = _placeholder_no_data(
            texts(own)[1],
            i,
            reason="variable_not_resolved",
            entities=entities,
            date_request=date_request,
            unit_text=unit_text,
            sources=restated_sources(source_scope, None),
            source_code=code,
            role_query=role_query if role_query is not None else query,
            entity_roles=entity_roles,
            member_entities=member_entities,
            operations=operations,
            open_axes=open_axes,
            separate=separate,
            degraded=True,
        )
    else:
        # See RegionResult.restatement -- resolve_variable itself builds no
        # restatement (it has no ParsedPart dependency), so the leg's
        # echo is attached here, from the inputs of the reading the answer stands on.
        variable_text = texts(reading)[1]
        sources = restated_sources(reading.source_scope, answered_provenance(region))
        restatement = _leg_restatement(
            variable_text,
            entities=reading.entities,
            date_request=date_request,
            unit_text=unit_text,
            sources=sources,
            source_code=code,
            directional=_success_directional(
                region,
                role_query=role_query if role_query is not None else query,
                entities=reading.entities,
                entity_roles=reading.entity_roles,
            ),
            entity_roles=reading.entity_roles,
            member_entities=reading.member_entities,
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
                entities=reading.entities,
                date_request=date_request,
                unit_text=unit_text,
                sources=sources,
                source_code=code,
                entity_roles=reading.entity_roles,
                member_entities=reading.member_entities,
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


@dataclass(frozen=True, slots=True)
class _LegOverrides:
    """The broadcast values and per-index overrides every leg-lookup helper
    below reads, bundled so `_run_variables_streaming` and
    `_launch_variable_tasks` pass one object instead of nine separate
    parameters. See `_run_variables_streaming` for the `per_variable_*` overrides
    and their broadcast defaults.
    """

    unique: list[str]
    entities: list[str]
    date_request: DateRequest | None
    query: str
    pre_resolved: dict[str, Resolution] | None
    entity_surfaces: dict[str, str] | None
    entity_words: dict[str, str] | None
    entity_roles: dict[str, list[DoorRole]] | None
    member_entities: frozenset[str]
    per_variable_entities: list[list[str]] | None
    per_variable_date_requests: list[DateRequest | None] | None
    per_variable_role_queries: list[str] | None
    per_variable_entity_roles: list[dict[str, list[DoorRole]]] | None
    per_variable_member_entities: list[frozenset[str]] | None
    per_variable_entity_surfaces: list[dict[str, str]] | None
    per_variable_entity_words: list[dict[str, str]] | None
    per_variable_unit_texts: list[str | None] | None
    unit_text_best_effort: bool
    per_variable_source_scopes: list[SourceScope | SourceRefusal | None] | None
    per_variable_source_codes: list[PartCode | None] | None
    per_variable_qualifiers: list[tuple[CodedQualifier, ...]] | None
    per_variable_pre_resolved: list[dict[str, Resolution]] | None
    per_variable_operations: list[tuple[Operation, ...]] | None
    per_variable_open_axes: list[frozenset[RoleAxis]] | None
    per_variable_separate: list[bool] | None
    per_variable_dropped_qualifier_phrases: list[list[str]] | None
    per_variable_exclusions: list[PartExclusions] | None
    per_variable_scope_intakes: list[ScopeIntake] | None
    door: EntryPath
    per_variable_party_readings: list[PartyReading | None] | None = None
    per_variable_table_words: Sequence[str] | None = None


def _leg_entities(overrides: _LegOverrides, i: int) -> list[str]:
    return (
        overrides.per_variable_entities[i]
        if overrides.per_variable_entities is not None
        else overrides.entities
    )


def _leg_date_request(overrides: _LegOverrides, i: int) -> DateRequest | None:
    return (
        overrides.per_variable_date_requests[i]
        if overrides.per_variable_date_requests is not None
        else overrides.date_request
    )


def _leg_unit_text(overrides: _LegOverrides, i: int) -> str | None:
    return (
        overrides.per_variable_unit_texts[i]
        if overrides.per_variable_unit_texts is not None
        else None
    )


def _leg_source_scope(overrides: _LegOverrides, i: int) -> SourceScope | SourceRefusal | None:
    return (
        overrides.per_variable_source_scopes[i]
        if overrides.per_variable_source_scopes is not None
        else None
    )


def _leg_source_code(overrides: _LegOverrides, i: int) -> PartCode | None:
    return (
        overrides.per_variable_source_codes[i]
        if overrides.per_variable_source_codes is not None
        else None
    )


def _code_text(code: PartCode | None) -> str | None:
    """The publisher code to echo in the leg's restatement."""
    return None if code is None else code.code


def _leg_qualifiers(overrides: _LegOverrides, i: int) -> tuple[CodedQualifier, ...] | None:
    return (
        overrides.per_variable_qualifiers[i]
        if overrides.per_variable_qualifiers is not None
        else None
    )


def _leg_operations(overrides: _LegOverrides, i: int) -> tuple[Operation, ...]:
    return (
        overrides.per_variable_operations[i]
        if overrides.per_variable_operations is not None
        else ()
    )


def _leg_dropped_qualifier_phrases(
    overrides: _LegOverrides, i: int, broadcast: list[str] | None
) -> list[str] | None:
    return (
        overrides.per_variable_dropped_qualifier_phrases[i]
        if overrides.per_variable_dropped_qualifier_phrases is not None
        else broadcast
    )


def _leg_open_axes(overrides: _LegOverrides, i: int) -> frozenset[RoleAxis]:
    return (
        overrides.per_variable_open_axes[i]
        if overrides.per_variable_open_axes is not None
        else frozenset()
    )


def _leg_scope_intake(overrides: _LegOverrides, i: int) -> ScopeIntake | None:
    return (
        overrides.per_variable_scope_intakes[i]
        if overrides.per_variable_scope_intakes is not None
        else None
    )


def _leg_separate(overrides: _LegOverrides, i: int) -> bool:
    return (
        overrides.per_variable_separate[i] if overrides.per_variable_separate is not None else False
    )


def _leg_pre_resolved(overrides: _LegOverrides, i: int) -> dict[str, Resolution] | None:
    return (
        overrides.per_variable_pre_resolved[i]
        if overrides.per_variable_pre_resolved is not None
        else overrides.pre_resolved
    )


def _leg_variable_text(overrides: _LegOverrides, i: int) -> str:
    """`unique[i]` composed with this leg's sidecar phrases (see
    `_stream_one_variable`'s `qualifiers=` comment) -- used for the
    soft-deadline backfill, the one `_placeholder_no_data` caller that never
    reaches `_stream_one_variable`'s composition.
    """
    return recall_text(
        _measure_words(
            overrides.unique[i], _leg_source_scope(overrides, i), _leg_source_code(overrides, i)
        ),
        _leg_qualifiers(overrides, i),
    )


def _measure_words(
    variable: str, scope: SourceScope | SourceRefusal | None, code: PartCode | None
) -> str:
    """`variable` less the words of the sources its leg's `scope` resolved
    (`source_scope.without_source_words`) and of its publisher `code`
    (`source_code.without_code_words`), so one span has one reading on every door."""
    if isinstance(scope, SourceScope):
        variable = without_source_words(variable, scope)
    return variable if code is None else without_code_words(variable, code.code)


def _leg_role_query(overrides: _LegOverrides, i: int) -> str:
    override = (
        overrides.per_variable_role_queries[i]
        if overrides.per_variable_role_queries is not None
        else None
    )
    return override if override is not None else overrides.query


def _leg_entity_roles(overrides: _LegOverrides, i: int) -> dict[str, list[DoorRole]] | None:
    if overrides.per_variable_entity_roles is not None:
        return overrides.per_variable_entity_roles[i]
    return overrides.entity_roles


def _leg_entity_surfaces(overrides: _LegOverrides, i: int) -> dict[str, str] | None:
    if overrides.per_variable_entity_surfaces is not None:
        return overrides.per_variable_entity_surfaces[i]
    return overrides.entity_surfaces


def _leg_entity_words(overrides: _LegOverrides, i: int) -> dict[str, str] | None:
    if overrides.per_variable_entity_words is not None:
        return overrides.per_variable_entity_words[i]
    return overrides.entity_words


def _leg_member_entities(overrides: _LegOverrides, i: int) -> frozenset[str]:
    if overrides.per_variable_member_entities is not None:
        return overrides.per_variable_member_entities[i]
    return overrides.member_entities


def _launch_variable_tasks(
    unique: list[str],
    overrides: _LegOverrides,
    *,
    pac: bool,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    binder: Binder,
    sdmx: EngineSdmxClient,
    base_timing: dict[str, int],
    deadline: float,
    queue: asyncio.Queue,
    landed: list[RegionResult],
    sem: asyncio.Semaphore | None,
    degrade_on_error: bool,
    include_option_coverage: bool,
    stream_slot_options: bool,
    include_observations: bool,
    stream_observations: bool,
    dropped_qualifier_phrases: list[str] | None,
    query_text: str | None,
    unclaimed: tuple[str, ...],
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    coverage: CoverageSnapshot,
    phases: Sequence[LegPhase],
    holds: Mapping[int, HeldEvents],
) -> list[asyncio.Task]:
    """Launch one `_stream_one_variable` task per `unique[i]`, applying every
    per-index override `overrides` includes (see `_LegOverrides` and the
    `_leg_*` lookup helpers above), with the have `holds` keeps for it, if any.

    `role_query` is passed as the raw per-index override (None when
    unnamed), distinct from `_leg_role_query`'s fallback to
    `overrides.query`: `_stream_one_variable` applies that identical
    fallback itself when `role_query` is None (see its docstring), so
    passing the raw override here is not a divergence from the
    soft-deadline backfill's `_leg_role_query` call.
    """
    return [
        asyncio.create_task(
            _stream_one_variable(
                v,
                i,
                entities=_leg_entities(overrides, i),
                date_request=_leg_date_request(overrides, i),
                query=overrides.query,
                pac=pac,
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                binder=binder,
                sdmx=sdmx,
                deadline=deadline,
                base_timing=base_timing,
                pre_resolved=_leg_pre_resolved(overrides, i),
                entity_surfaces=_leg_entity_surfaces(overrides, i),
                entity_words=_leg_entity_words(overrides, i),
                queue=queue,
                landed=landed,
                sem=sem,
                degrade_on_error=degrade_on_error,
                include_option_coverage=include_option_coverage,
                stream_slot_options=stream_slot_options,
                include_observations=include_observations,
                stream_observations=stream_observations,
                role_query=(
                    overrides.per_variable_role_queries[i]
                    if overrides.per_variable_role_queries is not None
                    else None
                ),
                entity_roles=_leg_entity_roles(overrides, i),
                member_entities=_leg_member_entities(overrides, i),
                unit_text=_leg_unit_text(overrides, i),
                unit_text_best_effort=overrides.unit_text_best_effort,
                source_scope=_leg_source_scope(overrides, i),
                source_code=_leg_source_code(overrides, i),
                qualifiers=_leg_qualifiers(overrides, i),
                dropped_qualifier_phrases=_leg_dropped_qualifier_phrases(
                    overrides, i, dropped_qualifier_phrases
                ),
                exclusions=(
                    overrides.per_variable_exclusions[i]
                    if overrides.per_variable_exclusions is not None
                    else None
                ),
                operations=_leg_operations(overrides, i),
                open_axes=_leg_open_axes(overrides, i),
                separate=_leg_separate(overrides, i),
                query_text=query_text,
                unclaimed=unclaimed,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                coverage=coverage,
                phase=phases[i],
                door=overrides.door,
                scope_intake=_leg_scope_intake(overrides, i),
                party_reading=(
                    overrides.per_variable_party_readings[i]
                    if overrides.per_variable_party_readings is not None
                    else None
                ),
                table_words=(
                    overrides.per_variable_table_words[i]
                    if overrides.per_variable_table_words is not None
                    else None
                ),
                hold=holds.get(i),
            )
        )
        for i, v in enumerate(unique)
    ]


@dataclass(slots=True)
class _FanOutProgress:
    """Mutable fold state `_run_variables_streaming`'s queue-draining loop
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
    `out.regions` assembly at the end of `_run_variables_streaming`.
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


async def _run_variables_streaming(
    unique: list[str],
    *,
    entities: list[str],
    date_request: DateRequest | None,
    query: str,
    pac: bool,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    binder: Binder,
    sdmx: EngineSdmxClient,
    base_timing: dict[str, int],
    pre_resolved: dict[str, Resolution] | None,
    deadline: float,
    degrade_on_error: bool,
    use_semaphore: bool,
    out: _FanOutResult,
    include_option_coverage: bool = False,
    stream_slot_options: bool = False,
    include_observations: bool = False,
    stream_observations: bool = False,
    entity_surfaces: dict[str, str] | None = None,
    entity_words: dict[str, str] | None = None,
    entity_roles: dict[str, list[DoorRole]] | None = None,
    member_entities: frozenset[str] = frozenset(),
    per_variable_entities: list[list[str]] | None = None,
    per_variable_date_requests: list[DateRequest | None] | None = None,
    per_variable_role_queries: list[str] | None = None,
    per_variable_entity_roles: list[dict[str, list[DoorRole]]] | None = None,
    per_variable_member_entities: list[frozenset[str]] | None = None,
    per_variable_entity_surfaces: list[dict[str, str]] | None = None,
    per_variable_entity_words: list[dict[str, str]] | None = None,
    per_variable_unit_texts: list[str | None] | None = None,
    unit_text_best_effort: bool = False,
    per_variable_source_scopes: list[SourceScope | SourceRefusal | None] | None = None,
    per_variable_source_codes: list[PartCode | None] | None = None,
    per_variable_qualifiers: list[tuple[CodedQualifier, ...]] | None = None,
    per_variable_pre_resolved: list[dict[str, Resolution]] | None = None,
    per_variable_operations: list[tuple[Operation, ...]] | None = None,
    per_variable_open_axes: list[frozenset[RoleAxis]] | None = None,
    per_variable_separate: list[bool] | None = None,
    dropped_qualifier_phrases: list[str] | None = None,
    per_variable_dropped_qualifier_phrases: list[list[str]] | None = None,
    per_variable_exclusions: list[PartExclusions] | None = None,
    per_variable_scope_intakes: list[ScopeIntake] | None = None,
    query_text: str | None = None,
    unclaimed: tuple[str, ...] = (),
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    coverage: CoverageSnapshot,
    door: EntryPath = "parsed",
    per_variable_party_readings: list[PartyReading | None] | None = None,
    per_variable_table_words: Sequence[str] | None = None,
) -> AsyncGenerator[Event]:
    """Run one task per variable and yield each leg's events as they arrive.

    The deadline and caller-initiated close cancel unfinished legs. Any
    abnormal exit also cancels and awaits every trailing task owned by landed
    regions. Cancellation runs in two passes so a pending cancellation during
    the awaits cannot leave later handles running. Normal completion, including
    a soft timeout, returns live handles through `out.regions`.

    Per-variable entity, date, role-query, role, unit, source, qualifier, and
    pre-resolution values override their broadcast counterparts by index.
    `None` broadcasts the shared value. `per_variable_pre_resolved` replaces
    the shared map. Parsed-door callers merge pins before passing it. `entity_surfaces`
    maps an entity name to the query words every leg's recall resolves it through, and
    `entity_words` to the request's words for it, which every leg's bind masks in its
    variable phrase.
    Request-level dependencies are broadcast unchanged.
    `per_variable_operations` gives each leg its operations, which ride on its
    region and restatement and join its bind's dropped phrases. `None` gives every
    leg none. `per_variable_source_scopes` gives each leg its compiled source mentions.
    `None` gives every leg none. `per_variable_source_codes` gives each leg its compiled
    publisher code, and `None` gives every leg none. `per_variable_open_axes` gives each leg its open
    roles, and `None` gives every leg none. `per_variable_separate` marks each leg compared
    with the others (`RegionResult.separate`), and `None` marks none.
    `per_variable_dropped_qualifier_phrases` gives each leg its dropped phrases in place
    of the broadcast `dropped_qualifier_phrases`. `None` broadcasts them.
    `per_variable_exclusions` gives each leg the stretches of the request that leave something
    out and qualify its measure, with the requirements it judges them on; `None` gives every
    leg none. `member_entities`
    are the entities every leg is asked the members of, and `per_variable_member_entities`
    supplies the override by leg. `per_variable_entity_surfaces` and `per_variable_entity_words`
    give each leg its `entity_surfaces` and `entity_words`.
    `per_variable_scope_intakes` gives each leg its posted scope entries and total intent,
    and `None` gives every leg none.
    `query_text` is supplied only for a single-variable request, and so are `unclaimed`, the
    stretches of it no reader of the extraction claims (`source_spans.unclaimed_stretches`).
    `unit_text_best_effort` marks every leg's unit text as the raw-text door's typed phrase.
    `door` is the door every leg was posted on (`resolve_variable`).
    `per_variable_party_readings` gives each leg whose reading reads contested
    organisations as its source its second reading (`_stream_one_variable`). `None` gives
    every leg none.
    `per_variable_table_words`, set when the request's text names sources and nothing else,
    gives each leg the request's words for the tables its part covers
    (`source_scan.SourcesAlone.table_words`), and each leg has its `frame` and `shape`
    events until its final region shows those words name its elected measure. Once every leg
    has finished or been cancelled at the deadline, the unreleased events go into
    `out.withheld` (`_stream_one_variable`).
    """
    overrides = _LegOverrides(
        unique=unique,
        entities=entities,
        date_request=date_request,
        query=query,
        pre_resolved=pre_resolved,
        entity_surfaces=entity_surfaces,
        entity_words=entity_words,
        entity_roles=entity_roles,
        member_entities=member_entities,
        per_variable_entities=per_variable_entities,
        per_variable_date_requests=per_variable_date_requests,
        per_variable_role_queries=per_variable_role_queries,
        per_variable_entity_roles=per_variable_entity_roles,
        per_variable_member_entities=per_variable_member_entities,
        per_variable_entity_surfaces=per_variable_entity_surfaces,
        per_variable_entity_words=per_variable_entity_words,
        per_variable_unit_texts=per_variable_unit_texts,
        unit_text_best_effort=unit_text_best_effort,
        per_variable_source_scopes=per_variable_source_scopes,
        per_variable_source_codes=per_variable_source_codes,
        per_variable_qualifiers=per_variable_qualifiers,
        per_variable_pre_resolved=per_variable_pre_resolved,
        per_variable_operations=per_variable_operations,
        per_variable_open_axes=per_variable_open_axes,
        per_variable_separate=per_variable_separate,
        per_variable_dropped_qualifier_phrases=per_variable_dropped_qualifier_phrases,
        per_variable_exclusions=per_variable_exclusions,
        per_variable_scope_intakes=per_variable_scope_intakes,
        door=door,
        per_variable_party_readings=per_variable_party_readings,
        per_variable_table_words=per_variable_table_words,
    )

    queue: asyncio.Queue = asyncio.Queue()
    landed: list[RegionResult] = []
    # The request's single shared semaphore (dfo_apis.search.runtime.budgets.concurrency),
    # not one built here: dataset_resubmit.handle's identity/candidate
    # promotes draw from the SAME instance, so a mixed request's two tracks
    # share one ceiling instead of each reaching SEARCH_MAX_VARIABLE_CONCURRENCY
    # independently. Fail-closed -- bounded_semaphore() raises when called
    # outside core.resolve_events' scope, rather than silently running
    # this fan-out unbounded.
    sem = bounded_semaphore() if use_semaphore else None
    phases = [LegPhase() for _ in unique]
    # Keep each leg's buffered events by index so they can be collected after cancellation.
    holds = (
        {i: HeldEvents(queue.put) for i in range(len(unique))}
        if per_variable_table_words is not None
        else {}
    )
    tasks = _launch_variable_tasks(
        unique,
        overrides,
        pac=pac,
        graph=graph,
        resolver=resolver,
        admission=admission,
        llm=llm,
        binder=binder,
        sdmx=sdmx,
        base_timing=base_timing,
        deadline=deadline,
        queue=queue,
        landed=landed,
        sem=sem,
        degrade_on_error=degrade_on_error,
        include_option_coverage=include_option_coverage,
        stream_slot_options=stream_slot_options,
        include_observations=include_observations,
        stream_observations=stream_observations,
        dropped_qualifier_phrases=dropped_qualifier_phrases,
        query_text=query_text,
        unclaimed=unclaimed,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        coverage=coverage,
        phases=phases,
        holds=holds,
    )

    progress = _FanOutProgress(results={}, n_pending=len(tasks))
    timed_out = False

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

    for i in range(len(unique)):
        if i not in progress.results:
            progress.results[i] = _placeholder_no_data(
                _leg_variable_text(overrides, i),
                i,
                reason="timed_out",
                entities=_leg_entities(overrides, i),
                date_request=_leg_date_request(overrides, i),
                unit_text=_leg_unit_text(overrides, i),
                sources=restated_sources(_leg_source_scope(overrides, i), None),
                source_code=_code_text(_leg_source_code(overrides, i)),
                role_query=_leg_role_query(overrides, i),
                entity_roles=_leg_entity_roles(overrides, i),
                member_entities=_leg_member_entities(overrides, i),
                operations=_leg_operations(overrides, i),
                open_axes=_leg_open_axes(overrides, i),
                separate=_leg_separate(overrides, i),
            )
    out.regions = [progress.results[i] for i in range(len(unique))]
    out.withheld = [event for i in sorted(holds) for event in holds[i].withheld]
    out.timed_out = timed_out


def _log_unfinished_legs(tasks: Sequence[asyncio.Task], phases: Sequence[LegPhase]) -> None:
    """Log one line per leg still running when the soft deadline fired, naming its step."""
    for i, (task, phase) in enumerate(zip(tasks, phases, strict=True)):
        if not task.done():
            logger.warning(
                "soft deadline: leg %d of %d unfinished in phase %s", i, len(tasks), phase.name
            )


def leg_runs(
    source_scope: SourceScope | SourceRefusal | None, source_code: PartCode | None
) -> bool:
    """Whether a leg with this source scope and publisher code runs its pipeline.

    A source refusal, an empty scope, or a publisher-code refusal settles the leg
    no_data before any step runs (`_stream_one_variable`).
    """
    return not (
        isinstance(source_scope, SourceRefusal)
        or (source_scope is not None and not source_scope.allowed)
        or isinstance(source_code, SourceCodeRefusal)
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
    (`extract._bound_entities`, `entity_checks.check_entity_count`). `surfaces` maps a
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
