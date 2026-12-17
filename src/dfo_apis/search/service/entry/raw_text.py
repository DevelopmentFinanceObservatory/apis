"""Entry point for ResolveInput.kind == "raw_text": the free-text query
door. Reads exclusions alongside `extract()`, which pulls
variables/entities/dates out of the query before fanning out, or answers a
catalogue or declined question straight after it.

Every reader of the query's words past that read takes the blanked text
(`exclusion_read.QueryReading.text`). Only the echo and the layer 1 key take the
query as written.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing

from dfo_apis.search.binding.source_code import scan_source_codes
from dfo_apis.search.models.doors.request import (
    Operation,
    RawTextInput,
)
from dfo_apis.search.models.doors.response import (
    CatalogueAnswer,
    DeclinedAnswer,
    Scope,
    ScopeSource,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.reading.matches.qualifier_lookup import (
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    recall_text,
)
from dfo_apis.search.reading.matches.source_scan import (
    SourceHit,
    SourceScan,
    code_spans,
    covered_entities,
    find_organisations,
    hit_references,
    named_references,
    scan_sources,
    source_phrases,
    sources_alone,
)
from dfo_apis.search.reading.matches.source_spans import (
    read_sources,
    unclaimed_stretches,
)
from dfo_apis.search.reading.matches.stated_scope import part_scope_intakes, without_scope_phrases
from dfo_apis.search.reading.model_reads.exclusion_read import (
    LeftOut,
    SourceRequest,
    admit_exclusions,
    read_exclusions,
    stored_exclusion_read,
)
from dfo_apis.search.reading.model_reads.extract import (
    Extraction,
    ExtractionResult,
    extract,
)
from dfo_apis.search.reading.model_reads.extracted import (
    dates_to_request,
    dedupe_stripped,
)
from dfo_apis.search.reading.model_reads.studio_router import JevRead, RouteRecord, decide
from dfo_apis.search.reading.words.role_text import (
    breakdown_axis,
)
from dfo_apis.search.resolve.answer.composite_answer import ComponentReads
from dfo_apis.search.resolve.election.source_choice import (
    ContestedOrganisation,
)
from dfo_apis.search.resolve.grounding.state_records import (
    PartExclusions,
    exclusion_requirements,
)
from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool, replayed_place_options
from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
from dfo_apis.search.resolve.parts.conjoin import VARIABLES_CLAMPED, assemble_region
from dfo_apis.search.resolve.parts.enrichment import _stream_slot_options
from dfo_apis.search.resolve.parts.sources.wire import listed_sources
from dfo_apis.search.resolve.records.envelope import (
    _terminal_events,
    make_diagnostics,
    make_query_echo,
    now_ms,
)
from dfo_apis.search.resolve.records.events import (
    DoneEvent,
    DoneTelemetry,
    Event,
    InterpretationEvent,
    LateDepartures,
    RouteEvent,
    StepEvent,
)
from dfo_apis.search.resolve.records.result import (
    any_degraded,
)
from dfo_apis.search.resolve.records.sentence_events import answer_events
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.units.departures import (
    warning_key,
)
from dfo_apis.search.runtime.budgets.deadline import await_bounded, cancel_trailing_tasks
from dfo_apis.search.runtime.clients.llm import (
    SecondSamples,
    held_by,
)
from dfo_apis.search.runtime.clients.llm_clients import (
    SupportsLLM,
    sum_usage,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_lost_read, note_words_read
from dfo_apis.search.scope.sources import (
    SourceDictionary,
    normalise_source_text,
    source_dictionary,
)
from dfo_apis.search.service.cache_flow.flow import CacheScope
from dfo_apis.search.service.entry.extraction_prep import (
    _answers_as_catalogue,
    _applied_unplaced,
    _as_catalogue,
    _breakdown_under,
    _compiled_code,
    _confirmed_country,
    _discarded_usage,
    _disclosed_exclusions,
    _DoorRead,
    _dropped_phrase_fact,
    _empty_query_response,
    _entity_key,
    _entity_surfaces,
    _exclusion_warning,
    _ExtractionPrep,
    _held_by_one,
    _held_entities,
    _holds_words,
    _leg_readings,
    _log_unclaimed_words,
    _name_corrections,
    _narrowing_words,
    _no_variables_response,
    _organisation_exclusions,
    _part_unit_text,
    _recall_timing,
    _recover_entity_surfaces,
    _role_stated,
    _scan,
    _scoping_parts,
    _split_entities,
    _split_unit_phrases,
    _with_organisations,
    _with_route,
    logger,
)
from dfo_apis.search.service.entry.multi import _stream_combined_regions
from dfo_apis.search.service.entry.params import EntryParams
from dfo_apis.search.service.fanout import (
    LegReading,
    PartyReading,
    _FanOutResult,
    _resolve_entities_bounded,
    _run_variables_streaming,
    leg_runs,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.pack.pack import organisations_named
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)


async def _run_extract_phase(
    query: str, *, llm: SupportsLLM, deadline: float
) -> tuple[ExtractionResult, dict | None, int]:
    """Run extraction under the request deadline and return its timing."""
    t0 = now_ms()
    extract_result, extract_usage = await await_bounded(extract(query, llm=llm), deadline=deadline)
    timing_extract = now_ms() - t0
    return extract_result, extract_usage, timing_extract


async def _read_and_extract(
    query: str, *, llm: SupportsLLM, deadline: float, extract_llm: SupportsLLM | None = None
) -> _DoorRead:
    """Read what `query` asks to leave out and extract the query without it.

    If the store has the exclusion read, use it and extract the resulting text, using a
    stored extraction if available. Otherwise start the exclusion read and a speculative
    extraction together. Await the read first. Keep the speculative parse if no text is
    blanked, or cancel it and extract the blanked text.

    A hit cancels the speculative parse when the read is admitted, before the parse of the
    blanked text starts, so no second extraction runs to its end. The speculative parse
    has its second sample apart from the request's holder, which adopts it when the parse
    stands. A discarded parse's second sample is cancelled with it. The discarded parse's
    tokens, its second sample's included, count in the usage when it had already finished,
    else it counts as uncounted calls (`_discarded_usage`): its requests were sent, and no
    response reports their tokens. A read whose every stretch is kept unblanked
    (an empty `LeftOut.at`) leaves the text as it was, so the speculative parse stands.

    The read and the extraction each take two samples (`read_exclusions`, `extract`) and
    serve the first. A read whose samples disagree still decides the text from its first
    sample, and the reading as a whole is agreed only when both the read and the extraction
    agreed (`_DoorRead.agreed`). A stored exclusion read counts as agreed, so record only
    the extraction's agreement.

    A failed read raises as a failed extraction does and fails the query, and the speculative
    parse goes with it: a query the read could not check for what it leaves out does not get any
    answer that may state the opposite of what it asked.

    The read calls `llm` and both parses call `extract_llm`, `llm` when None, which only a
    parser replay sets (`EntryParams.extract_llm`).
    """
    if extract_llm is None:
        extract_llm = llm
    sources = source_dictionary(current_catalogue())
    if (stored := stored_exclusion_read(query, llm=llm)) is not None:
        reading = admit_exclusions(query, stored, sources=sources)
        result, usage, timing_extract = await _run_extract_phase(
            reading.text, llm=extract_llm, deadline=deadline
        )
        timing = {"extract": timing_extract, "exclusion_read": 0}
        return _DoorRead(result, usage, reading, timing, agreed=(result.agreed,))

    t0 = now_ms()
    holder = held_by(extract_llm)
    speculative_samples = SecondSamples() if holder is not None else None
    speculative_llm = (
        speculative_samples.bind(extract_llm) if speculative_samples is not None else extract_llm
    )
    speculative = asyncio.create_task(
        _run_extract_phase(query, llm=speculative_llm, deadline=deadline)
    )
    stands = False
    try:
        read, read_usage, read_agreed = await await_bounded(
            read_exclusions(query, llm=llm, sources=sources), deadline=deadline
        )
        timing_read = now_ms() - t0
        reading = admit_exclusions(query, read, sources=sources)
        if reading.outside:
            logger.info(
                "Exclusion read places %d item(s) outside their phrase; served unstored",
                reading.outside,
            )
        if reading.text == query:
            result, usage, timing_extract = await speculative
            stands = True
        else:
            discarded = await _discarded_usage(speculative, speculative_samples)
            result, usage, timing_extract = await _run_extract_phase(
                reading.text, llm=extract_llm, deadline=deadline
            )
            usage = sum_usage(usage, discarded)
    finally:
        speculative.cancel()
        await asyncio.gather(speculative, return_exceptions=True)
        if holder is not None and speculative_samples is not None:
            if stands:
                holder.adopt(speculative_samples)
            else:
                await speculative_samples.aclose()
    timing = {"extract": timing_extract, "exclusion_read": timing_read}
    agreed = (read_agreed, result.agreed)
    return _DoorRead(result, sum_usage(read_usage, usage), reading, timing, agreed=agreed)


async def _disposition_response(
    query: str,
    extraction: Extraction,
    *,
    text: str,
    measures: Sequence[str],
    resolver: EntityResolver,
    start_ms: int,
    params: EntryParams,
    extract_usage: dict | None,
    timing: dict[str, int],
    scope: CacheScope | None,
    warnings: Sequence[Warning] = (),
    requests: Sequence[SourceRequest] = (),
    timed_out: bool = False,
    degraded_leg: bool = False,
) -> AsyncGenerator[Event]:
    """Answer a catalogue, out-of-scope or requires-analysis question straight
    after extract, with no recall, bind or second cache lookup, including `warnings`. A
    resolution whose text names sources alone and whose parts elect no shape answers here
    too, once recall ends (`_answers_as_catalogue`), combining the legs' `timed_out` and
    `degraded_leg` flags with the answer's flags.

    `scope.sources` are the sources the read's `requests` name in `text`, read against
    `measures` (`source_scan.named_references`). These are the extraction's variables, which
    a resolution moved to Studio keeps. With no measure there is no flow, so an organisation
    the entity pack also names reads as a source: "what data do you have from the World
    Bank" is scoped to the World Bank. Beside a measure such an organisation, unless the read
    marks it as the publisher, may be a party, so it names none: "Ghana debt service to the
    World Bank".

    `scope.place` is best effort: a resolver failure or timeout leaves it unset,
    still answers, and keeps the answer out of the response cache. It reads only the
    entities no source in `scope.sources` takes (`source_scan.covered_entities` of
    `text`, the query with each stretch it leaves out blanked, over the hits that name a
    reference): "Kenya" in "the Kenya Census data" is a word of the dataset's name. A scan
    that fails names no source, leaves every entity a place candidate and keeps the answer
    out of the response cache too, without marking the answer's `degraded_leg`. The scan
    books the `source_scan` step and the place check the `entity_check` step.
    """
    entity_spans = [entity.span or entity.text for entity in extraction.entities]
    degraded = degraded_leg
    scan_t0 = now_ms()
    try:
        dictionary = source_dictionary(current_catalogue())
        scan = scan_sources(
            text,
            dictionary=dictionary,
            measures=measures,
            entity_spans=entity_spans,
            index=get_index(),
            requests=requests,
        )
    except Exception as exc:
        logger.warning(
            "scope.sources: source scan failed; answering without sources", exc_info=True
        )
        # Cut, not degraded: no cache stores the answer, and the done event stays whole.
        note_lost_read("source_scan", exc, cut=True)
        named, places = (), list(extraction.entities)
    else:
        naming = [
            hit
            for hit in scan.hits
            if not (measures and hit.contested) and hit_references(hit, dictionary=dictionary)
        ]
        named = named_references(naming, dictionary=dictionary)
        taken = covered_entities(text, entity_spans=entity_spans, hits=naming)
        places = [
            entity for entity in extraction.entities if (entity.span or entity.text) not in taken
        ]
    timing_source_scan = now_ms() - scan_t0
    check_t0 = now_ms()
    try:
        place = await _confirmed_country(places, resolver=resolver, deadline=params.deadline)
    except TimeoutError:
        place, timed_out = None, True
    except Exception:
        # The place only fills the website's examples. The answer stands without it.
        logger.warning("scope.place: resolver failed; answering without a place", exc_info=True)
        place, degraded = None, True
    timing_entity_check = now_ms() - check_t0
    if scope is not None:
        scope.note_health(timed_out=timed_out, degraded_leg=degraded)

    echo = make_query_echo(query, extract_skipped=False)
    diag = make_diagnostics(
        build_commit(),
        list(warnings),
        {**timing, "source_scan": timing_source_scan, "entity_check": timing_entity_check},
        now_ms() - start_ms,
        llm_usage=extract_usage,
    )
    answer_scope = Scope(
        place=place,
        sources=[
            ScopeSource(ref=reference.ref, label=reference.label, kind=reference.kind)
            for reference in named
        ],
    )
    match extraction.kind:
        case "catalogue":
            response = CatalogueAnswer(query_echo=echo, diagnostics=diag, scope=answer_scope)
        case "out_of_scope" | "requires_analysis" as reason:
            response = DeclinedAnswer(
                query_echo=echo, diagnostics=diag, reason=reason, scope=answer_scope
            )
        case _:
            raise AssertionError(f"not a disposition kind: {extraction.kind!r}")
    for ev in _terminal_events(
        response,
        start_ms=start_ms,
        timed_out=timed_out,
        degraded_leg=degraded,
        llm_usage=extract_usage,
    ):
        yield ev


def _prepare_extraction(
    extraction: Extraction,
    extract_result: ExtractionResult,
    *,
    query: str,
    left_out: Sequence[LeftOut] = (),
    requests: Sequence[SourceRequest] = (),
) -> _ExtractionPrep:
    """Prepare deduped extraction fields, qualifiers, and warnings for `handle`.
    ``query`` is the text with each of the ``left_out`` stretches blanked, and ``requests``
    the read's source requests (`exclusion_read.QueryReading.requests`). `handle` adds the
    name corrections, read from `_ExtractionPrep.extraction`.

    An organisation the query identifies that is no source and that no entity covers
    (`source_scan.find_organisations`) joins the extraction's entities first, as if the
    model had returned it (`_with_organisations`). A contested source
    (`source_scan.SourceHit.contested`) gives its parts a reading with it as a party
    (`_party_readings`)."""
    date_request = dates_to_request(extraction.dates)
    unique: list[str] = dedupe_stripped(extraction.variables)

    # The sources the query names, each attached to the variables it qualifies. An entity
    # whose every occurrence a source covers is that source, and no entity of the part.
    catalogue = current_catalogue()
    dictionary = source_dictionary(catalogue)
    codes = code_spans(query, get_index())
    extraction = _with_organisations(
        extraction,
        [
            (mention.text, mention.targets)
            for mention in find_organisations(
                query,
                dictionary=dictionary,
                entity_spans=[entity.span or entity.text for entity in extraction.entities],
                measures=unique,
                index=get_index(),
                codes=codes,
                requests=requests,
            )
        ],
        query=query,
        unique=unique,
    )
    scan = _scan(
        extraction,
        query=query,
        unique=unique,
        left_out=left_out,
        codes=codes,
        dictionary=dictionary,
        requests=requests,
    )
    per_variable_sources = scan.per_measure
    # Each stretch qualifies the measures of the clause its blank lies in, else every one.
    disclosed = [
        *(
            (stretch, targets)
            for stretch, targets in zip(left_out, scan.stretch_targets, strict=True)
            if stretch not in scan.source_stretches
        ),
        *scan.dropped_sources,
    ]
    exclusions = tuple(stretch for stretch, _ in disclosed)
    exclusion_targets = tuple(targets for _, targets in disclosed)
    exclusion_warnings = tuple(_exclusion_warning(stretch.phrase) for stretch in exclusions)
    per_part_stretches = [
        tuple(stretch for stretch, targets in disclosed if i in targets) for i in range(len(unique))
    ]
    per_variable_exclusions = [
        PartExclusions(stretches=stretches, requirements=requirements)
        for stretches, requirements in zip(
            per_part_stretches,
            exclusion_requirements(per_part_stretches, variables=unique),
            strict=True,
        )
    ]
    # Publisher codes come from the query tokens, independent of extraction.
    per_variable_source_codes = scan_source_codes(query, measures=unique, index=get_index())
    # An entity that only asks for one value per member of a flow role (`"every donor"`,
    # `"across donors"`) names no place (`role_text.breakdown_axis`): it is a breakdown
    # phrase, which opens that role as a dropped one does (`_breakdown_under`), on the
    # parts it scopes.
    extracted_entities, entity_breakdowns = _split_entities(extraction, scan, query=query)
    entities: list[str] = list(dict.fromkeys(_entity_key(e) for e in extracted_entities))
    legs = _leg_readings(
        extracted_entities,
        scan,
        query=query,
        unique=unique,
        variables=extraction.variables,
        catalogue=catalogue,
    )

    # A relative date the extraction could not read is gone from `dates`. Its warning says so.
    clamp_warnings: list[Warning] = list(extract_result.warnings)
    # Compare distinct model measures with the cap, before emitting a warning.
    if extract_result.raw_variable_count > settings().max_variables:
        clamp_warnings.append(
            Warning(
                code=VARIABLES_CLAMPED,
                severity="warn",
                message=(
                    f"Query named {extract_result.raw_variable_count} variables; "
                    f"resolved the first {settings().max_variables}."
                ),
            )
        )
    # Keep the pre-cap count so this warning reports phrases omitted from the list.
    if extract_result.raw_dropped_qualifier_count > settings().max_dropped_qualifiers:
        overflow = extract_result.raw_dropped_qualifier_count - settings().max_dropped_qualifiers
        clamp_warnings.append(
            Warning(
                code=QUERY_QUALIFIER_DROPPED,
                severity="degraded",
                message=(
                    f"{overflow} additional unsupported qualifier"
                    f"{'s were' if overflow != 1 else ' was'} not applied."
                ),
            )
        )

    # Qualifier sidecars use stripped `unique` keys. Missing entries default to ().
    per_variable_qualifiers = [extract_result.qualifiers.get(v, ()) for v in unique]
    per_variable_date_requests = [
        dates_to_request(extract_result.dates_by_variable[v])
        if v in extract_result.dates_by_variable
        else date_request
        for v in unique
    ]
    interpretation_variables = [
        recall_text(v, q) for v, q in zip(unique, per_variable_qualifiers, strict=True)
    ]

    # A dropped phrase that only names a source is applied by its mention and does not raise any
    # warning. The words of a phrase stating a provider scope are its scope entry's
    # (`stated_scope.without_scope_phrases`), so where a part's words state that entry they
    # leave the dropped phrases and narrow no measure. A dropped phrase is in no part's
    # text, so only a request of one part, whose intake read the whole message, states the
    # entry it reads. On a request of several the phrase stays and warns.
    intakes = part_scope_intakes(message=query, part_texts=unique)
    reading = intakes[0] if len(intakes) == 1 else None
    dropped = list(
        dict.fromkeys(
            phrase
            for qualifier in extraction.dropped_qualifiers
            if (phrase := without_scope_phrases(qualifier.strip(), reading))
        )
    )
    narrowing = [
        _narrowing_words(without_scope_phrases(v, intake))
        for v, intake in zip(unique, intakes, strict=True)
    ]
    per_variable_dropped_phrases = [
        tuple(
            phrase
            for phrase in dropped
            if _held_by_one(phrase, narrowing) and phrase.casefold() in words
        )
        for words in narrowing
    ]
    dropped = [phrase for phrase in dropped if not _held_by_one(phrase, narrowing)]
    naming_sources = source_phrases(dropped, query=query, hits=scan.hits) | {
        phrase
        for phrase in dropped
        if _applied_unplaced(phrase, left_out, applied=scan.source_stretches)
    }
    unit_text, dropped_qualifier_phrases = _split_unit_phrases(
        [phrase for phrase in dropped if phrase not in naming_sources]
    )
    # An operation whose phrase only asks for one value per member of a flow role is a
    # breakdown (`_breakdown_under`): it opens that role, as `open_roles` does on the parsed
    # door, and runs no operation. A dropped phrase, or an entity asking for it on the parts
    # it scopes, opens that role on each such part whose operations read it so, by the same
    # rule. Beside a sum it opens no part, and the total meets it (`role_text.breakdown_axis`),
    # so it does not raise any warning either way.
    per_variable_operations: list[tuple[Operation, ...]] = []
    per_variable_open_axes: list[frozenset[RoleAxis]] = []
    for v in unique:
        operations = extract_result.operations.get(v, ())
        verbs = {op.verb for op in operations}
        read = [
            (op, _breakdown_under(op.phrase, verbs=(op.verb,), query=query)) for op in operations
        ]
        breakdown_phrases = [
            *(words for words, scope in entity_breakdowns if v in scope),
            *dropped_qualifier_phrases,
        ]
        phrase_axes = (
            _breakdown_under(phrase, verbs=verbs, query=query) for phrase in breakdown_phrases
        )
        per_variable_operations.append(tuple(op for op, axis in read if axis is None))
        per_variable_open_axes.append(
            frozenset(axis for _, axis in read if axis is not None)
            | {axis for axis in phrase_axes if axis is not None}
        )
    dropped_qualifier_phrases = [
        phrase
        for phrase in dropped_qualifier_phrases
        if breakdown_axis(phrase, query=query) is None
    ]
    # A source the text names that nothing read, not the read, an exclusion, an entity, a
    # measure nor a code label (`SourceScan.unread`), departs as a dropped phrase does, unless
    # a dropped phrase already has its words, so no read that misses a source is silent.
    dropped_qualifier_phrases += [
        words
        for words in scan.unread
        if not any(_holds_words(phrase, words) for phrase in [*dropped, *dropped_qualifier_phrases])
    ]
    qualifier_warnings = [
        Warning(
            code=QUERY_QUALIFIER_DROPPED,
            severity="degraded",
            message=f'The requested qualifier "{phrase}" was not applied.',
        )
        for phrase in dropped_qualifier_phrases
    ]
    qualifier_facts = {
        warning_key(warning): fact
        for warning, phrase in zip(qualifier_warnings, dropped_qualifier_phrases, strict=True)
        if (fact := _dropped_phrase_fact(phrase)) is not None
    }
    request_phrases = {normalize(phrase) for phrase in dropped}
    per_variable_measure_qualifiers = [
        tuple(word for word in words if normalize(word) not in request_phrases)
        for words in narrowing
    ]

    entity_words: dict[str, str] = {}
    for entity in extracted_entities:
        entity_words.setdefault(_entity_key(entity), (entity.span or entity.text).strip())
    entity_surfaces = _entity_surfaces(extracted_entities, query=query)

    reading = read_sources(query, interpretation_variables)

    per_variable_source_scopes = [leg.source_scope for leg in legs]
    per_variable_compiled_codes = [
        _compiled_code(code, scope)
        for code, scope in zip(per_variable_source_codes, per_variable_source_scopes, strict=True)
    ]
    per_variable_unit_texts = [
        _part_unit_text(extract_result.unit_texts.get(v), unit_text) for v in unique
    ]
    claimed = [
        *interpretation_variables,
        *(operation.phrase for operations in per_variable_operations for operation in operations),
        *(
            text
            for entity in extraction.entities
            for text in (entity.text, entity.span, entity.cue)
            if text
        ),
        *(bound for date in extraction.dates for bound in (date.start, date.end) if bound),
        *([unit_text] if unit_text else []),
        *(text for text in per_variable_unit_texts if text),
        *(m.text for mentions in per_variable_sources for m in mentions if m.text),
        *(code for code in per_variable_source_codes if code),
    ]

    return _ExtractionPrep(
        date_request=date_request,
        unique=unique,
        entities=entities,
        per_variable_entities=[leg.entities for leg in legs],
        per_variable_entity_roles=[leg.entity_roles for leg in legs],
        per_variable_member_entities=[leg.member_entities for leg in legs],
        per_variable_qualifiers=per_variable_qualifiers,
        per_variable_operations=per_variable_operations,
        per_variable_open_axes=per_variable_open_axes,
        per_variable_date_requests=per_variable_date_requests,
        interpretation_variables=interpretation_variables,
        dropped_qualifier_phrases=dropped_qualifier_phrases,
        per_variable_measure_qualifiers=per_variable_measure_qualifiers,
        per_variable_dropped_phrases=per_variable_dropped_phrases,
        clamp_warnings=clamp_warnings,
        qualifier_warnings=qualifier_warnings,
        qualifier_facts=qualifier_facts,
        entity_words=entity_words,
        entity_surfaces=entity_surfaces,
        unit_text=unit_text,
        per_variable_unit_texts=per_variable_unit_texts,
        separate=list(reading.separate),
        read_connectives=reading.read_connectives,
        per_variable_sources=per_variable_sources,
        per_variable_source_scopes=per_variable_source_scopes,
        per_variable_source_codes=per_variable_source_codes,
        per_variable_compiled_codes=per_variable_compiled_codes,
        per_variable_scope_intakes=intakes,
        text=query,
        extraction=extraction,
        unclaimed=unclaimed_stretches(
            query, claimed=claimed, read_connectives=reading.read_connectives
        ),
        exclusions=exclusions,
        exclusion_warnings=exclusion_warnings,
        exclusion_targets=exclusion_targets,
        organisation_exclusions=_organisation_exclusions(left_out, scan.stretch_targets),
        applied_exclusions=tuple(
            (stretch, targets)
            for stretch, targets in zip(left_out, scan.stretch_targets, strict=True)
            if stretch in scan.source_stretches
        ),
        per_variable_exclusions=per_variable_exclusions,
        per_variable_party_readings=_party_readings(
            scan,
            extraction,
            query=query,
            unique=unique,
            left_out=left_out,
            codes=codes,
            source_codes=per_variable_source_codes,
            catalogue=catalogue,
            dictionary=dictionary,
            requests=requests,
        ),
        sources_alone=sources_alone(
            query,
            dictionary=dictionary,
            entity_spans=[entity.span or entity.text for entity in extraction.entities],
            index=get_index(),
            left_out=left_out,
            codes=codes,
            measures=unique,
            requests=requests,
            dropped_qualifiers=extraction.dropped_qualifiers,
            dated_or_operated=bool(extraction.dates or extraction.operations),
        ),
        requests=tuple(requests),
        unread_sources=scan.unread,
    )


def _party_readings(
    scan: SourceScan,
    extraction: Extraction,
    *,
    query: str,
    unique: Sequence[str],
    left_out: Sequence[LeftOut],
    codes: Sequence[tuple[int, int]],
    source_codes: Sequence[str | None],
    catalogue: Catalogue,
    dictionary: SourceDictionary,
    requests: Sequence[SourceRequest] = (),
) -> list[PartyReading | None] | None:
    """Readings for the contested sources in `scan` (`SourceHit.contested`), parallel to
    `unique`. Return `None` if the scan has no contested sources. A part without one has
    a `None` entry.

    A part's contest records the words for each organisation, with the dcids the entity
    pack names it (`dfo_data_tools.indexes.entity_resolution.pack.pack.organisations_named`), whether the extraction
    states its role in the part (`_role_stated`), the position of its mention among the
    part's sources (`SourceScan.hit_mentions`), and the entity a reading with it as a party
    names it by: the extracted entity of its words where one contains them, else its words
    (`_with_organisations`). Its
    readings read a set of the organisations as parties (`_readings_with`): every one of
    them (`PartyReading.reading`), or the set the part's data choose
    (`PartyReading.reading_with`)."""
    contested = [hit for hit in scan.hits if hit.contested]
    if not contested:
        return None
    mentions = {
        hit: mentions
        for hit, mentions in zip(scan.hits, scan.hit_mentions, strict=True)
        if hit.contested
    }
    held = _held_entities(extraction)

    @functools.cache
    def legs(parties: frozenset[str]) -> list[LegReading]:
        return _readings_with(
            [hit for hit in contested if hit.text in parties],
            extraction,
            query=query,
            unique=unique,
            left_out=left_out,
            codes=codes,
            source_codes=source_codes,
            catalogue=catalogue,
            dictionary=dictionary,
            requests=requests,
        )

    readings: list[PartyReading | None] = []
    for i in range(len(unique)):
        hits = [hit for hit in contested if i in hit.targets]
        if not hits:
            readings.append(None)
            continue
        organisations = tuple(
            ContestedOrganisation(
                words=words,
                parties=organisations_named(words),
                role_stated=_role_stated(extraction, words, measure=unique[i], query=query),
                mention=next(
                    (mentions[hit][i] for hit in hits if hit.text == words and i in mentions[hit]),
                    None,
                ),
                entity=held.get(normalise_source_text(words), words.strip()),
            )
            for words in dict.fromkeys(hit.text for hit in hits)
        )
        every = frozenset(organisation.words for organisation in organisations)
        readings.append(
            PartyReading(
                contested=organisations,
                reading=legs(every)[i],
                reading_with=lambda parties, i=i: legs(parties)[i],
            )
        )
    return readings


def _readings_with(
    parties: Sequence[SourceHit],
    extraction: Extraction,
    *,
    query: str,
    unique: Sequence[str],
    left_out: Sequence[LeftOut],
    codes: Sequence[tuple[int, int]],
    source_codes: Sequence[str | None],
    catalogue: Catalogue,
    dictionary: SourceDictionary,
    requests: Sequence[SourceRequest] = (),
) -> list[LegReading]:
    """Each part's reading with the contested sources `parties` read as parties, parallel to
    `unique`.

    The reading adds an entity for each of `parties` the extraction did not return
    (`_with_organisations`) and scans the query again with them among the scan's `parties`,
    so the scan reads each as a party and every other source as a source; its entities,
    their roles and its source scope follow from that scan as the source reading's do
    (`_leg_readings`), and the part's publisher code from `source_codes` compiles within that
    scope."""
    party = _with_organisations(
        extraction, [(hit.text, hit.targets) for hit in parties], query=query, unique=unique
    )
    scan = _scan(
        party,
        query=query,
        unique=unique,
        left_out=left_out,
        codes=codes,
        dictionary=dictionary,
        parties=frozenset(normalise_source_text(hit.text) for hit in parties),
        requests=requests,
    )
    extracted, _ = _split_entities(party, scan, query=query)
    legs = _leg_readings(
        extracted,
        scan,
        query=query,
        unique=unique,
        variables=party.variables,
        catalogue=catalogue,
    )
    return [
        dataclasses.replace(leg, source_code=_compiled_code(code, leg.source_scope))
        for leg, code in zip(legs, source_codes, strict=True)
    ]


async def _catalogue_answer_events(
    prep: _ExtractionPrep,
    out: _FanOutResult,
    *,
    query: str,
    resolver: EntityResolver,
    start_ms: int,
    params: EntryParams,
    extract_usage: dict | None,
    timing: dict[str, int],
    scope: CacheScope | None,
) -> AsyncGenerator[Event]:
    """The catalogue answer of a resolution whose text names sources alone
    (`_answers_as_catalogue`), once its recall in `out` ends: the sources its text names,
    read with no measure since its parts elected none, its legs' health, usage and step
    timings, and the extraction's warnings.

    The answer reads `prep.text` beyond the parts, which the layer-2 key of a
    multipart request does not contain, so it notes that text as read
    (`degraded_reads.note_words_read`) and stores nothing on layer 2 under that key.

    Send buffered `step` events ahead of any `frame` or `shape` events, in order. Discard
    the other buffered events because they describe measures absent from the answer (`_FanOutResult.withheld`)."""
    await cancel_trailing_tasks(out.regions)
    for ev in out.withheld:
        if isinstance(ev, StepEvent):
            yield ev
    note_words_read(prep.text)
    usage = extract_usage
    for region in out.regions:
        usage = sum_usage(usage, region.llm_usage)
    logger.info(
        "raw_text: text names sources only; answering catalogue (parts=%d, sources=%s)",
        len(prep.unique),
        ",".join(r.ref for r in prep.sources_alone.references) if prep.sources_alone else "",
    )
    async with aclosing(
        _disposition_response(
            query,
            _as_catalogue(prep.extraction),
            text=prep.text,
            measures=(),
            requests=prep.requests,
            resolver=resolver,
            start_ms=start_ms,
            params=params,
            extract_usage=usage,
            timing=_recall_timing(timing, out.regions),
            scope=scope,
            warnings=prep.clamp_warnings,
            timed_out=out.timed_out,
            degraded_leg=any_degraded(out.regions),
        )
    ) as events:
        async for ev in events:
            yield ev


async def _handle_single_variable(
    prep: _ExtractionPrep,
    *,
    query: str,
    timing: dict[str, int],
    extract_usage: dict | None,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    params: EntryParams,
    start_ms: int,
    scope: CacheScope | None,
) -> AsyncGenerator[Event]:
    """Resolve one variable directly, bypassing the same-shape combiner. On a text naming
    sources alone the buffered events behind the leg's `frame` and `shape` events follow the
    fan-out, and a catalogue answer sends their `step` events alone
    (`_FanOutResult.withheld`)."""
    out = _FanOutResult()
    async with aclosing(
        _run_variables_streaming(
            prep.unique,
            entities=prep.entities,
            per_variable_entities=prep.per_variable_entities,
            per_variable_entity_roles=prep.per_variable_entity_roles,
            per_variable_member_entities=prep.per_variable_member_entities,
            date_request=prep.date_request,
            query=prep.text,
            pac=params.pac,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            binder=params.binder,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            base_timing=timing,
            pre_resolved=None,
            entity_surfaces=prep.entity_surfaces,
            entity_words=prep.entity_words,
            deadline=params.deadline,
            degrade_on_error=False,
            use_semaphore=False,
            out=out,
            per_variable_dropped_qualifier_phrases=[
                prep.dropped_phrases_of(i) for i in range(len(prep.unique))
            ],
            per_variable_exclusions=prep.per_variable_exclusions,
            query_text=prep.text,
            unclaimed=prep.unclaimed,
            per_variable_qualifiers=prep.per_variable_qualifiers,
            per_variable_operations=prep.per_variable_operations,
            per_variable_open_axes=prep.per_variable_open_axes,
            per_variable_date_requests=prep.per_variable_date_requests,
            per_variable_unit_texts=prep.per_variable_unit_texts,
            per_variable_source_scopes=prep.per_variable_source_scopes,
            per_variable_source_codes=prep.per_variable_compiled_codes,
            per_variable_scope_intakes=prep.per_variable_scope_intakes,
            per_variable_party_readings=prep.per_variable_party_readings,
            per_variable_table_words=(
                prep.sources_alone.table_words if prep.sources_alone is not None else None
            ),
            unit_text_best_effort=True,
            door="raw_text",
            include_option_coverage=params.include_option_coverage,
            stream_slot_options=params.stream_option_coverage,
            include_observations=params.include_observations,
            stream_observations=params.stream_observations,
            coverage=params.coverage,
        )
    ) as events:
        async for ev in events:
            yield ev
    region = out.regions[0]
    # Record run health. `is_storable` decides cache eligibility.
    if scope is not None:
        scope.note_health(timed_out=out.timed_out, degraded_leg=any_degraded(out.regions))
    total_usage = sum_usage(extract_usage, region.llm_usage)
    if _answers_as_catalogue(prep, out.regions):
        async with aclosing(
            _catalogue_answer_events(
                prep,
                out,
                query=query,
                resolver=resolver,
                start_ms=start_ms,
                params=params,
                extract_usage=extract_usage,
                timing=timing,
                scope=scope,
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    for ev in out.withheld:
        yield ev
    # The part and its late departures read the same facts and entity words.
    answered = prep.onto(region, 0, max_candidates=params.max_candidates)
    response = assemble_region(
        answered,
        query=query,
        extra_warnings=prep.clamp_warnings + prep.surviving([region]),
        start_ms=start_ms,
        engine_build=build_commit(),
        max_candidates=params.max_candidates,
        include_observations=params.include_observations,
        include_skills=params.include_skills,
        skills_index=params.skills_index,
        llm_usage=total_usage,
    )
    response = await listed_sources(
        response,
        [answered],
        coverage=params.coverage,
        deadline=params.deadline,
        timed_out=out.timed_out,
    )
    for event in answer_events(response):
        yield event
    slot_options_warnings: list[Warning] = []
    late_departures: list[LateDepartures] = []
    incomplete: list[str] = []
    async with aclosing(
        _stream_slot_options(
            [answered],
            deadline=params.deadline,
            warnings_out=slot_options_warnings,
            late_departures_out=late_departures,
            incomplete_out=incomplete,
            response=response,
            answered=[answered],
            coverage=params.coverage,
        )
    ) as events:
        async for ev in events:
            yield ev
    if scope is not None:
        scope.note_health(trailing_incomplete=bool(incomplete))
    yield DoneEvent(
        elapsed_ms=now_ms() - start_ms,
        timed_out=out.timed_out,
        degraded_leg=any_degraded(out.regions),
        trace_id=get_trace_id(),
        telemetry=DoneTelemetry(llm_usage=total_usage),
        warnings=slot_options_warnings,
        late_departures=late_departures,
    )


async def _handle_multi_variable(
    prep: _ExtractionPrep,
    *,
    query: str,
    timing: dict[str, int],
    extract_usage: dict | None,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    params: EntryParams,
    start_ms: int,
    scope: CacheScope | None,
) -> AsyncGenerator[Event]:
    """Resolve shared entities once, fan out variables concurrently, then combine.

    Non-infrastructure leg errors become no-data parts. Infrastructure failures
    fail the request. The shared resolver call runs only when some leg runs its pipeline
    (`leg_runs`), so a request whose every leg a source settles calls no resolver. On a
    text naming sources alone the buffered events behind the legs' `frame` and `shape`
    events follow the fan-out, and a catalogue answer sends their `step` events alone
    (`_FanOutResult.withheld`).
    """
    runs = any(
        leg_runs(source_scope, source_code)
        for source_scope, source_code in zip(
            prep.per_variable_source_scopes, prep.per_variable_compiled_codes, strict=True
        )
    )
    pre_resolved = (
        await _resolve_entities_bounded(
            prep.entities,
            resolver=resolver,
            deadline=params.deadline,
            surfaces=prep.entity_surfaces,
        )
        if runs
        else {}
    )
    out = _FanOutResult()
    async with aclosing(
        _run_variables_streaming(
            prep.unique,
            entities=prep.entities,
            per_variable_entities=prep.per_variable_entities,
            per_variable_entity_roles=prep.per_variable_entity_roles,
            per_variable_member_entities=prep.per_variable_member_entities,
            date_request=prep.date_request,
            query=prep.text,
            pac=params.pac,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            binder=params.binder,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            base_timing=timing,
            pre_resolved=pre_resolved,
            entity_words=prep.entity_words,
            deadline=params.deadline,
            degrade_on_error=True,
            use_semaphore=True,
            out=out,
            per_variable_dropped_qualifier_phrases=[
                prep.dropped_phrases_of(i) for i in range(len(prep.unique))
            ],
            per_variable_exclusions=prep.per_variable_exclusions,
            per_variable_qualifiers=prep.per_variable_qualifiers,
            per_variable_operations=prep.per_variable_operations,
            per_variable_open_axes=prep.per_variable_open_axes,
            per_variable_date_requests=prep.per_variable_date_requests,
            per_variable_unit_texts=prep.per_variable_unit_texts,
            per_variable_source_scopes=prep.per_variable_source_scopes,
            per_variable_source_codes=prep.per_variable_compiled_codes,
            per_variable_scope_intakes=prep.per_variable_scope_intakes,
            per_variable_party_readings=prep.per_variable_party_readings,
            per_variable_table_words=(
                prep.sources_alone.table_words if prep.sources_alone is not None else None
            ),
            unit_text_best_effort=True,
            per_variable_separate=prep.separate,
            door="raw_text",
            include_option_coverage=params.include_option_coverage,
            stream_slot_options=params.stream_option_coverage,
            include_observations=params.include_observations,
            stream_observations=params.stream_observations,
            coverage=params.coverage,
        )
    ) as events:
        async for ev in events:
            yield ev

    if _answers_as_catalogue(prep, out.regions):
        if scope is not None:
            scope.note_health(timed_out=out.timed_out, degraded_leg=any_degraded(out.regions))
        async with aclosing(
            _catalogue_answer_events(
                prep,
                out,
                query=query,
                resolver=resolver,
                start_ms=start_ms,
                params=params,
                extract_usage=extract_usage,
                timing=timing,
                scope=scope,
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    for ev in out.withheld:
        yield ev

    async with aclosing(
        _stream_combined_regions(
            [
                prep.onto(region, i, max_candidates=params.max_candidates)
                for i, region in enumerate(out.regions)
            ],
            initial_llm_usage=extract_usage,
            query=query,
            # Filter before merging. same_shape unions admitted phrases per group.
            extra_warnings=prep.clamp_warnings + prep.surviving(out.regions),
            echo=None,
            timed_out=out.timed_out,
            graph=graph,
            start_ms=start_ms,
            params=params,
            # Built once every part's source scope has exited, so the reads run
            # through the request's catalogue.
            preview_reads=ComponentReads(
                graph=graph,
                sdmx=sdmx,
                coverage=params.coverage,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                deadline=params.deadline,
                catalogue=current_catalogue(),
            ),
            scope=scope,
        )
    ) as events:
        async for event in events:
            yield event


async def handle(
    inp: RawTextInput,
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    start_ms: int,
    params: EntryParams,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    scope: CacheScope | None = None,
    route_record: RouteRecord | None = None,
) -> AsyncGenerator[Event]:
    """The raw_text door's events for `inp`.

    Under `params.studio_routing` the router's Jev read starts beside the door read
    (`studio_router.JevRead`) and the route is decided when the door read returns
    (`studio_router.decide`), recorded in `route_record`. An `auto` route answers as a
    requires-analysis question does, with a declined answer. An `offer` route sends its
    `route` event after the extract step and the run goes on. Every response a routed request
    sends includes its route, or none, whatever a layer-2 entry stored.
    """
    query: str = inp.query

    if not query.strip():
        async with aclosing(
            _empty_query_response(query, start_ms=start_ms, params=params)
        ) as events:
            async for ev in events:
                yield ev
        return

    door_llm = scope.hold_samples(llm) if scope is not None else llm
    # `hold_samples` notes whether its client stores readings, so a replay's extraction
    # client is wrapped second if supplied.
    extract_llm = door_llm
    if params.extract_llm is not None:
        extract_llm = (
            scope.hold_samples(params.extract_llm) if scope is not None else params.extract_llm
        )
    routing = params.studio_routing
    jev_read = JevRead.start(query, routing=routing) if routing is not None else None
    door_read = await _read_and_extract(
        query, llm=door_llm, extract_llm=extract_llm, deadline=params.deadline
    )
    extract_result, extract_usage, timing = (
        door_read.extract_result,
        door_read.usage,
        door_read.timing,
    )
    text, left_out = door_read.reading.text, door_read.reading.left_out
    requests = door_read.reading.requests
    if scope is not None:
        scope.note_extraction(*door_read.agreed)
    # Record extraction once before the per-variable fan-out.
    yield StepEvent(variable_index=None, step="extract", ran=True, ms=timing["extract"])
    extraction = extract_result.extraction

    route = None
    if routing is not None and jev_read is not None:
        outcome = jev_read.outcome()
        # A resolution naming no variable refuses as `variable_not_resolved` below. Studio
        # does not get any route for it, whatever Jev said.
        routed_resolution = extraction.kind == "resolution" and bool(extraction.variables)
        if routed_resolution or extraction.kind != "resolution":
            route = decide(extraction.kind, outcome, routing=routing)
        if route_record is not None:
            route_record.note(extraction.kind, outcome, route)
        if routed_resolution and outcome.unsettled and scope is not None:
            scope.note_route_unsettled()
        if route is not None and route.mode == "offer":
            yield RouteEvent.of(route, trace_id=get_trace_id())
        elif route is not None and extraction.kind == "resolution":
            # Moved to Studio, so answered as the parse answers a question requiring analysis.
            extraction = extraction.model_copy(update={"kind": "requires_analysis"})
    stamp = functools.partial(_with_route, route=route, routed=routing is not None)

    # An answer with no parts reports unapplied exclusions,
    # beside the disposition the rest of the query reads as: text left without a measure once
    # a stretch is blanked refuses as any query naming none does.
    unapplied = (
        [_exclusion_warning(stretch.phrase) for stretch in _disclosed_exclusions(left_out)]
        if left_out and (extraction.kind != "resolution" or not extraction.variables)
        else []
    )

    # `extract` turns a catalogue or requires-analysis question that names a
    # measure into a resolution.
    if extraction.kind != "resolution":
        async with aclosing(
            _disposition_response(
                query,
                extraction,
                text=text,
                measures=extraction.variables,
                resolver=resolver,
                start_ms=start_ms,
                params=params,
                extract_usage=extract_usage,
                timing=timing,
                scope=scope,
                warnings=unapplied,
                requests=requests,
            )
        ) as events:
            async for ev in events:
                yield stamp(ev)
        return

    if not extraction.variables:
        async with aclosing(
            _no_variables_response(
                query,
                start_ms=start_ms,
                params=params,
                extract_usage=extract_usage,
                timing=timing,
                warnings=unapplied,
            )
        ) as events:
            async for ev in events:
                yield stamp(ev)
        return

    extraction = extraction.model_copy(
        update={
            "entities": await _recover_entity_surfaces(
                extraction.entities,
                query=text,
                resolver=resolver,
                deadline=params.deadline,
            )
        }
    )
    prep = _prepare_extraction(
        extraction, extract_result, query=text, left_out=left_out, requests=requests
    )
    # The prep's extraction has the organisations the query names. Nothing reads the
    # extraction it was prepared from.
    extraction = prep.extraction
    prep = dataclasses.replace(
        prep,
        name_corrections=await _name_corrections(
            extraction.entities, query=text, resolver=resolver, deadline=params.deadline
        ),
    )

    yield InterpretationEvent(
        variables=prep.interpretation_variables,
        entities=prep.entities,
        dates=[date.restated() for date in extraction.dates],
        expected_results=len(prep.unique),
    )

    # Include entities, roles, dates, qualifiers, operations, sources, the read's source
    # requests, the unit text peeled
    # from each variable, the scope each part's words state, raw-text signals and the
    # extraction's warnings in the cache key so semantically distinct queries retain
    # separate entries.
    # `query_text` applies only to N=1, matching the single-variable cache readers.
    # A cache hit returns before binding. Core always supplies `scope`.
    # Direct tests may omit it.
    cached = None
    if scope is not None:
        cached = await scope.lookup_parsed(
            query=query,
            text=text,
            exclusions=prep.keyed_exclusions(),
            variables=prep.unique,
            entities=_scoping_parts(
                extraction.entities, variables=extraction.variables, parts=prep.unique
            ),
            dates=extraction.dates,
            dropped_qualifiers=extraction.dropped_qualifiers,
            unit_texts=[extract_result.unit_texts.get(v) for v in prep.unique],
            variable_qualifiers=prep.per_variable_qualifiers,
            operations=prep.per_variable_operations,
            entity_roles=prep.per_variable_entity_roles,
            sources=prep.per_variable_sources,
            source_codes=prep.per_variable_source_codes,
            query_text=text if len(prep.unique) == 1 else None,
            sources_alone=(
                prep.sources_alone.table_words
                if prep.sources_alone is not None and len(prep.unique) > 1
                else None
            ),
            separate=prep.separate,
            extraction_warnings=prep.clamp_warnings,
            measure_qualifiers=prep.per_variable_measure_qualifiers,
            open_axes=prep.per_variable_open_axes,
            stated_scopes=prep.per_variable_scope_intakes,
            source_requests=door_read.reading.requested,
            unread_sources=prep.unread_sources,
            llm_usage=extract_usage,
        )
    _log_unclaimed_words(prep)
    if scope is not None and cached is not None:
        async with aclosing(
            scope.hit_events(
                cached,
                start_ms=start_ms,
                llm_usage=extract_usage,
                place_options=replayed_place_options(
                    stream=params.stream_option_coverage,
                    graph=graph,
                    sdmx=sdmx,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    pool=place_options_pool,
                    coverage=params.coverage,
                    population_memo=population_memo,
                ),
            )
        ) as hit:
            async for ev in hit:
                yield stamp(ev)
        return

    if len(prep.unique) == 1:
        async with aclosing(
            _handle_single_variable(
                prep,
                query=query,
                timing=timing,
                extract_usage=extract_usage,
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                params=params,
                start_ms=start_ms,
                scope=scope,
            )
        ) as events:
            async for ev in events:
                yield stamp(ev)
        return

    async with aclosing(
        _handle_multi_variable(
            prep,
            query=query,
            timing=timing,
            extract_usage=extract_usage,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            params=params,
            start_ms=start_ms,
            scope=scope,
        )
    ) as events:
        async for ev in events:
            yield stamp(ev)
