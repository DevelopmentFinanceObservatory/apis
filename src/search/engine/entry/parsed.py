"""Resolve pre-parsed inputs, which bypass extraction."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from contextlib import aclosing

from pydantic import ValidationError

from dfo_apis.search.binding.source_code import PartCode, compile_part_code, without_code_words
from dfo_apis.search.models.parts.envelope import QueryEcho, Warning
from dfo_apis.search.models.request import (
    ParsedInput,
    ParsedPart,
)
from dfo_apis.search.models.response import (
    CatalogueAnswer,
    DeclinedAnswer,
    Scope,
    ScopeSource,
    StudioRoute,
)
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.vocab import EntryPath
from dfo_apis.search.reading.matches.entity_checks import (
    check_entity_count,
    part_entities,
)
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.source_scan import (
    SourcesAlone,
    covered_entities,
    hit_references,
    named_references,
    scan_sources,
    unread_posted_sources,
)
from dfo_apis.search.reading.matches.stated_scope import (
    ScopeIntake,
    part_scope_intakes,
    without_scope_phrases,
)
from dfo_apis.search.reading.words.dates import (
    dates_to_request,
)
from dfo_apis.search.reading.words.entity_text import (
    ENTITY_LIKE_PHRASING,
    detect_entity_like_phrasing,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.posted_unit import UnitReading, measure_text, unit_text
from dfo_apis.search.reading.words.role_sets import (
    REFUSING_ROLES,
    GivingRole,
    MeasurePlace,
    Receiver,
    asks_for_each,
    giver_word,
    listed_receiver,
    lists_givers,
    measure_places,
    names_every_place,
)
from dfo_apis.search.reading.words.role_text import (
    ROLE_TEXT_NOT_RECOGNISED,
    DoorRole,
    parsed_role_query,
    party_for_text,
    states_direction,
    uncued_veto_words,
)
from dfo_apis.search.reading.words.time_bind import parse_time_text, time_window_defaulted_warning
from dfo_apis.search.reading.words.word_runs import writes_words
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.budgets.deadline import (
    await_bounded,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM, sum_usage
from dfo_apis.search.runtime.degraded_reads import note_lost_read, note_words_read
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.sources import (
    SourceCollection,
    SourceReference,
    SourceRefusal,
    SourceScope,
    compile_part_sources,
    source_dictionary,
    without_source_words,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    Entity,
    Resolution,
    Resolved,
    entity_kind,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.answer_check import unconfirmed_facts
from search.engine.conjoin import assemble_region
from search.engine.entry.correction_tally import note_corrected
from search.engine.entry.corrections import normalise_read, read_parser_query
from search.engine.entry.dropped_phrases import (
    narrowing_words,
)
from search.engine.entry.interpreted import (
    InterpretedPart,
    InterpretedRequest,
    ReaderContext,
)
from search.engine.entry.multi import combined_answer_events
from search.engine.entry.operations import read_operations
from search.engine.entry.params import EntryParams
from search.engine.entry.parsed_fields import (
    ParsedExclusions,
    QualifierReading,
    extracted_dates,
    parsed_bind_query,
    parsed_exclusions,
    qualifier_phrases,
    read_qualifiers,
    scope_text,
    with_excluded_parties,
    with_excluded_sources,
    with_known_sources,
    without_excluded,
)
from search.engine.entry.parser_parts import (
    axis_entity_words,
    entity_source_requests,
    parsed_sources_alone,
    parser_name_corrections,
    parser_source_requests,
    read_parser_parts,
    with_sectors_read_as_places,
    with_sources_alone,
)
from search.engine.entry.question_words import question_words
from search.engine.entry.sector_words import compared_sectors
from search.engine.envelope import _terminal_events, make_diagnostics, make_query_echo, now_ms
from search.engine.events import (
    Event,
    InterpretationEvent,
    ResponseEvent,
)
from search.engine.fanout import (
    FanOutDeps,
    FanOutResult,
    RunPolicy,
    run_parts,
)
from search.engine.region.composite_answer import ComponentReads
from search.engine.region.refs import confirm_dcids_present
from search.engine.region.result import (
    RegionResult,
    any_degraded,
    read_as_catalogue,
)
from search.engine.region.state import qualifier_dropped_warning
from search.engine.response_cache_flow import CacheScope
from search.engine.sources.wire import listed_sources

logger = logging.getLogger(__name__)


def _time_for_part(part: ParsedPart, *, read: bool) -> tuple[list[ExtractedDate], Warning | None]:
    """A client's part with no time warns `time_window_defaulted`. A reader's does not, as the
    raw-text door does not for a query that asks for no years.
    """
    year = current_year()
    if part.dates:
        return extracted_dates(part.dates, current_year=year), None
    if part.time_text:
        return parse_time_text(part.time_text, current_year=year)
    return [], None if read else time_window_defaulted_warning()


def _role_query_for_part(part: ParsedPart) -> tuple[str, list[Warning]]:
    """Entity names are space-separated so direction cues stay local."""
    warnings: list[Warning] = []
    for entity in part.entities or ():
        axis = role_axis_for_text(entity.role_text)
        if entity.role_text is not None and axis is None:
            warnings.append(
                Warning(
                    code=ROLE_TEXT_NOT_RECOGNISED,
                    severity="warn",
                    message=(
                        f"role_text {entity.role_text!r} did not match any recognised "
                        "role word ('from'/'to', or a synonym -- donor/creditor/lender/"
                        "exporter for 'from', recipient/debtor/borrower/importer for "
                        "'to'); entity treated as undirected."
                    ),
                )
            )
    return parsed_role_query(part), warnings


def _entity_roles_for_part(
    part: ParsedPart, *, parser_query: str | None = None
) -> dict[str, list[DoorRole]]:
    """Map each entity's identity to its declared axes.

    A client's role text states its direction, while a reader's part states it only where the query
    words one beside the entity. Distinct mentions stay in order, including one name on opposite
    axes.
    """
    roles: dict[str, list[DoorRole]] = {}
    entities = part.entities or []
    preceding = (
        uncued_veto_words(
            [
                entity.text if role_axis_for_text(entity.role_text) is not None else None
                for entity in entities
            ],
            query=parser_query,
        )
        if parser_query is not None
        else [None] * len(entities)
    )
    for entity, words in zip(entities, preceding, strict=True):
        axis = role_axis_for_text(entity.role_text)
        if axis is None:
            continue
        occurrences = roles.setdefault(entity.identity, [])
        role = DoorRole(
            axis=axis,
            span=entity.text,
            stated=parser_query is None or states_direction(parser_query, span=entity.text),
            members=bool(entity.members),
            party=party_for_text(entity.role_text),
            preceding=words,
        )
        if role not in occurrences:
            occurrences.append(role)
    return roles


def _open_axes_for_part(part: ParsedPart, *, pointer_prefix: str) -> frozenset[RoleAxis]:
    """Raises `request_invalid` for an unknown word or an axis an entity's `role_text` binds."""
    bound = {role_axis_for_text(entity.role_text) for entity in part.entities or ()}
    axes: set[RoleAxis] = set()
    for j, word in enumerate(part.open_roles or ()):
        axis = role_axis_for_text(word)
        if axis is None:
            detail = (
                f"open_roles word {word!r} names no recognised role; use a role_text word "
                "such as creditor, donor, recipient, debtor, origin or destination"
            )
        elif axis in bound:
            detail = (
                f"open_roles word {word!r} asks for every {axis} member, but an entity of "
                "this part binds that role through role_text"
            )
        else:
            axes.add(axis)
            continue
        raise EngineInputError(
            detail,
            code="request_invalid",
            pointer=f"{pointer_prefix}/open_roles/{j}",
        )
    return frozenset(axes)


def _entity_text_warning(part: ParsedPart) -> Warning | None:
    if part.entities:
        return None
    token = detect_entity_like_phrasing(part.variable_text)
    if token is None:
        return None
    return Warning(
        code=ENTITY_LIKE_PHRASING,
        severity="warn",
        message=(
            f"variable_text {part.variable_text!r} appears to name an entity "
            f"({token!r}) in free text; passing it in this part's entities array "
            "instead resolves more reliably."
        ),
    )


def _per_part_warnings(
    parts: list[ParsedPart],
    times: list[tuple[list[ExtractedDate], Warning | None]],
    role_queries_and_warnings: list[tuple[str, list[Warning]]],
) -> list[list[Warning]]:
    per_part: list[list[Warning]] = [[w] if w is not None else [] for _, w in times]
    for i, (_, warnings) in enumerate(role_queries_and_warnings):
        per_part[i].extend(warnings)
    for i, part in enumerate(parts):
        entity_text_warning = _entity_text_warning(part)
        if entity_text_warning is not None:
            per_part[i].append(entity_text_warning)
    return per_part


def interpret_parts(
    posted: list[ParsedPart],
    *,
    pointer_prefixes: Sequence[str],
    query: str = "",
    exclusions: ParsedExclusions | None = None,
    reader: ReaderContext | None = None,
    scope_intakes: Sequence[ScopeIntake] | None = None,
    pins: Sequence[Mapping[str, Resolution]] | None = None,
    table_words: Sequence[str] | None = None,
    door: EntryPath = "parsed",
) -> InterpretedRequest:
    """One `InterpretedPart` per posted part, in order, for the parsed door and for a reader's
    parts.

    Refusals point into the part's entry of `pointer_prefixes`. A reader's parts are read in their
    normal form, which is their restatement, so posting restatements back reads what the reader's
    request read, apart from what only its query states. A request with no query reads each part's
    words in its place. Every part of a request that posts a structured unit reads it best effort.
    """
    if scope_intakes is None:
        scope_intakes = part_scope_intakes(
            message=None, part_texts=[scope_text(part) for part in posted]
        )
    parser_query = reader.query if reader is not None else None
    posted, normal_warnings = normalise_read(posted, reader=reader)
    if exclusions is None:
        exclusions = parsed_exclusions(posted, query=query)
    parts: list[ParsedPart] = []
    for i, part in enumerate(posted):
        resolvable, _ = without_excluded(part)
        if (measure := exclusions.measures[i]) is not None:
            resolvable = resolvable.model_copy(update={"variable_text": measure})
        parts.append(with_excluded_sources(resolvable, exclusions.sources[i]))
    # A reader's posted sources are soft, as the raw-text door's scan is.
    read_by_parser = reader is not None
    index, measure_index = get_index(), get_measure_index()
    times = [_time_for_part(p, read=read_by_parser) for p in parts]
    # A reader's forecast and ranks are posted in its normal form, so every door derives the rest
    # alike.
    derived = read_operations(
        parts,
        [dates for dates, _ in times],
        query=query,
        read=read_by_parser,
        today_year=current_year(),
    )
    qualifier_readings = [
        read_qualifiers(
            p,
            query=query,
            index=index,
            measure_index=measure_index,
            consumed=read.consumed,
            compared=bool(compared_sectors(question_words(query), [p]).codes),
        )
        for p, read in zip(parts, derived, strict=True)
    ]
    unit_readings = [
        unit_text(p.unit) if p.unit is not None else UnitReading(p.unit_text) for p in parts
    ]
    # A source the exclusions or a reader leave out is the door's reading, so a part left with no
    # source refuses alone, not the request.
    source_scopes = [
        compile_part_sources(
            p,
            catalogue=current_catalogue(),
            pointer_prefix=prefix,
            refuse_empty=not (left_out or read_by_parser),
        )
        if p.sources
        else None
        for p, prefix, left_out in zip(parts, pointer_prefixes, exclusions.sources, strict=True)
    ]
    open_axes = [
        _open_axes_for_part(p, pointer_prefix=prefix) | reading.open_axes
        for p, prefix, reading in zip(parts, pointer_prefixes, qualifier_readings, strict=True)
    ]
    entities = [
        part_entities(p, pointer_prefix=prefix)
        for p, prefix in zip(parts, pointer_prefixes, strict=True)
    ]
    # A code compiles within the part's allowed sources. A part whose sources refuse does so first.
    source_codes: list[PartCode | None] = [
        compile_part_code(
            p.source_code,
            scope=scope if isinstance(scope, SourceScope) else None,
            index=index,
        )
        if p.source_code is not None
        else None
        for p, scope in zip(parts, source_scopes, strict=True)
    ]
    # Words that name a source or write the part's code are not also the measure's.
    variable_texts = []
    for p, scope in zip(parts, source_scopes, strict=True):
        text = p.variable_text.strip()
        if isinstance(scope, SourceScope):
            text = without_source_words(text, scope)
        if p.source_code is not None:
            text = without_code_words(text, p.source_code)
        variable_texts.append(text)
    # Exclusions read the sources a stretch leaves out, so scan the blanked text for unread ones.
    unread = (
        _unread_sources(
            exclusions.text,
            parts=parts,
            source_scopes=source_scopes,
            variable_texts=variable_texts,
            index=index,
        )
        if parser_query is not None
        else ()
    )
    role_queries_and_warnings = [_role_query_for_part(p) for p in parts]
    warnings = _per_part_warnings(parts, times, role_queries_and_warnings)
    for i, cut in enumerate(normal_warnings):
        warnings[i].extend(cut)
    for i, unit in enumerate(unit_readings):
        warnings[i].extend(qualifier_dropped_warning(member) for member in unit.dropped)
    measures = [
        measure_text(text, unit.measure_words)
        for text, unit in zip(variable_texts, unit_readings, strict=True)
    ]
    intakes = scope_intakes
    measure_qualifiers = [
        tuple(
            word
            for word in narrowing_words(without_scope_phrases(measure, intake))
            if normalize(word) not in {normalize(q.phrase) for q in reading.coded}
            and normalize(word) not in {normalize(phrase) for phrase in reading.dropped}
        )
        for measure, intake, reading in zip(measures, intakes, qualifier_readings, strict=True)
    ]
    dropped_phrases = [
        (*_unscoped(reading.dropped, intake), *unread)
        for reading, intake in zip(qualifier_readings, intakes, strict=True)
    ]
    for part, pointer, reading, read, intake, bind in zip(
        parts, pointer_prefixes, qualifier_readings, derived, intakes, dropped_phrases, strict=True
    ):
        _check_phrase_partition(
            part, pointer=pointer, reading=reading, consumed=read.consumed, intake=intake, bind=bind
        )
    operations = [(*p.operations, *read.operations) for p, read in zip(parts, derived, strict=True)]
    restatements = [
        _part_restatement(with_excluded_parties(p, parties), variable_text=v)
        for p, v, parties in zip(posted, variable_texts, exclusions.parties, strict=True)
    ]
    part_pins = pins if pins is not None else [{} for _ in parts]
    part_table_words = table_words if table_words is not None else [None] * len(parts)
    unit_best_effort = any(p.unit is not None for p in parts)
    one_read = parser_query is not None and len(parts) == 1
    text = exclusions.text if parser_query is not None else None
    places = measure_places(text or "", [p.variable_text for p in parts])
    givers = _givers_asked(parts, qualifier_readings, query=text, places=places)
    # A query of several parts names places for each of them only where each asks for givers.
    places_named = None not in givers and names_every_place(exclusions.text)
    each = [
        _asks_for_each_giver(p, reading, query=text, alone=one_read)
        for p, reading in zip(parts, qualifier_readings, strict=True)
    ]
    read_sectors = reader.reading.unread_sectors if reader is not None else ()
    interpreted = tuple(
        InterpretedPart(
            pointer=pointer_prefixes[i],
            variable_text=measures[i],
            source_code=source_codes[i],
            quantity=p.quantity,
            entities=tuple(e.identity for e in p.entities or ()),
            entity_surfaces=entities[i].surfaces,
            entity_words={
                **entities[i].words,
                **(axis_entity_words(p, query=parser_query) if parser_query is not None else {}),
            },
            entity_roles=_entity_roles_for_part(p, parser_query=parser_query),
            member_entities=entities[i].member_entities,
            whole_entities=entities[i].whole_entities,
            role_query=role_queries_and_warnings[i][0],
            bind_query=parsed_bind_query(p),
            open_axes=open_axes[i],
            giving_role=givers[i],
            giver_phrases=qualifier_readings[i].givers,
            every_place=reader is not None
            and givers[i] is not None
            and (places_named or i in reader.reading.every_place),
            each_giver=each[i],
            by_giver=each[i]
            or (
                any(
                    lists_givers(phrase, place=None, lone=True)
                    for phrase in qualifier_readings[i].givers
                )
                if text is None
                else lists_givers(text, place=places[i], lone=one_read)
            ),
            by_receiver=(
                _posted_receiver(p)
                if text is None
                else listed_receiver(text, place=places[i], lone=one_read)
            ),
            pins=part_pins[i],
            dates=tuple(derived[i].dates),
            date_request=dates_to_request(derived[i].dates),
            unit_text=unit_readings[i].text,
            unit_best_effort=unit_best_effort,
            source_scope=source_scopes[i],
            coded_qualifiers=qualifier_readings[i].coded,
            bind_phrases=dropped_phrases[i],
            unread_sectors=read_sectors[i] if read_sectors else (),
            measure_qualifiers=measure_qualifiers[i],
            exclusions=exclusions.per_part[i],
            organisation_exclusions=exclusions.organisations[i],
            operations=operations[i],
            scope_intake=intakes[i],
            separate=p.separate,
            warnings=tuple(warnings[i]),
            restatement=restatements[i],
            table_words=part_table_words[i],
            unprojected=derived[i].unprojected,
        )
        for i, p in enumerate(parts)
    )
    return InterpretedRequest(
        parts=interpreted,
        door=door,
        query_text=(exclusions.text or None) if one_read else None,
        unclaimed=reader.reading.unclaimed if one_read and reader is not None else (),
        members_in_words=reader is not None,
        name_corrections=(),
        timing={},
    )


def _giver_phrases(part: ParsedPart, reading: QualifierReading) -> list[str]:
    asked = [phrase for phrase in part.qualifiers if phrase not in reading.negated]
    return [phrase for phrase in asked if giver_word(phrase) is not None]


def _giving_role(part: ParsedPart, reading: QualifierReading) -> GivingRole | None:
    for phrase in _giver_phrases(part, reading):
        return giver_word(phrase)
    sides = [word for word in part.open_roles or () if role_axis_for_text(word) == "origin"]
    return (giver_word(sides[0]) or "origin") if sides else None


def _givers_asked(
    parts: Sequence[ParsedPart],
    readings: Sequence[QualifierReading],
    *,
    query: str | None,
    places: Sequence[MeasurePlace | None],
) -> list[GivingRole | None]:
    """The word each part asks for givers by. None for a part that names its giver, or its places
    where another part asks or names none: "population of Kenya and GDP by donor" asks about the
    GDP.
    """
    own = [_giving_role(p, reading) for p, reading in zip(parts, readings, strict=True)]
    claims = [role is not None or not p.entities for p, role in zip(parts, own, strict=True)]
    asked: list[GivingRole | None] = []
    for part, role, claim, place in zip(parts, own, claims, places, strict=True):
        named = any(role_axis_for_text(e.role_text) == "origin" for e in part.entities or ())
        if query is None or (role is None and (named or (any(claims) and not claim))):
            asked.append(role)
        else:
            word = giver_word(query, after=place)
            asked.append(word if role in (None, "origin") and word is not None else role)
    return asked


def _posted_receiver(part: ParsedPart) -> Receiver | None:
    """ "destination", which a reading also writes for "to all countries", asks for no list."""
    axes = (class_noun_axis(word) for word in part.open_roles or () if word != "destination")
    return "recipient" if "destination" in axes else None


def _asks_for_each_giver(
    part: ParsedPart, reading: QualifierReading, *, query: str | None, alone: bool
) -> bool:
    """A part of several that states neither does not say which one asks."""
    phrases = _giver_phrases(part, reading)
    stated = any(giver_word(word) in REFUSING_ROLES for word in part.open_roles or ())
    if query is not None and (alone or (stated and not phrases)):
        return asks_for_each(query)
    if not phrases:
        return query is None and stated
    return all(
        asks_for_each(phrase if query is None else query, phrase=phrase) for phrase in phrases
    )


def _check_phrase_partition(
    part: ParsedPart,
    *,
    pointer: str,
    reading: QualifierReading,
    consumed: Collection[str],
    intake: ScopeIntake,
    bind: Sequence[str],
) -> None:
    """Every posted phrase must land in exactly one place.

    Raises:
        AssertionError: a phrase lands in none or several, a fault of the reading.
    """
    places = {
        "coded": {normalize(q.phrase) for q in reading.coded},
        "bind": {normalize(phrase) for phrase in bind},
        "exclusions": {normalize(phrase) for phrase in reading.negated},
        "operations": {normalize(phrase) for phrase in consumed},
        "open axes": {normalize(phrase) for phrase in reading.axis_phrases},
        "givers": {normalize(phrase) for phrase in reading.givers},
        "scope": {
            normalize(phrase)
            for phrase in reading.dropped
            if without_scope_phrases(phrase.strip(), intake) != phrase.strip()
        },
    }
    for phrase in qualifier_phrases(part):
        landed = [name for name, held in places.items() if normalize(phrase) in held]
        if len(landed) != 1:
            raise AssertionError(f"{pointer}: a posted phrase lands in {landed or 'no place'}")


def _unscoped(phrases: Sequence[str], intake: ScopeIntake | None) -> tuple[str, ...]:
    """Words stating the provider scope leave the phrases the bind reads and warns for."""
    return tuple(
        unscoped
        for phrase in phrases
        if (unscoped := without_scope_phrases(phrase.strip(), intake))
    )


def _unread_sources(
    query: str,
    *,
    parts: Sequence[ParsedPart],
    source_scopes: Sequence[SourceScope | SourceRefusal | None],
    variable_texts: Sequence[str],
    index: CodeIndex,
) -> tuple[str, ...]:
    """A phrase a part already drops that writes the words as whole words reports them, so "AIDS"
    does not contain "IDS".
    """
    posted = [
        (mention.text, reference)
        for scope in source_scopes
        if isinstance(scope, SourceScope)
        for mention, reference in zip(scope.mentions, scope.references, strict=True)
        if mention.text is not None
    ]
    unread = unread_posted_sources(
        query,
        dictionary=source_dictionary(current_catalogue()),
        posted=posted,
        entity_spans=[entity.text for part in parts for entity in part.entities or ()],
        measures=variable_texts,
        index=index,
    )
    phrases = [phrase for part in parts for phrase in qualifier_phrases(part)]
    return tuple(
        words for words in unread if not any(writes_words(phrase, words) for phrase in phrases)
    )


def _part_restatement(part: ParsedPart, *, variable_text: str) -> ParsedPart | None:
    """Rebuild a part from the inputs its leg used.

    None for empty text, which `ParsedPart` refuses, or a part past any other door limit. The log
    then gives only where it failed, never the values, which are the user's words.
    """
    if not variable_text:
        return None
    try:
        return ParsedPart(
            variable_text=variable_text,
            entities=part.entities,
            time_text=part.time_text,
            unit_text=part.unit_text,
            sources=part.sources,
            source_code=part.source_code,
            operations=part.operations,
            open_roles=part.open_roles,
            separate=part.separate,
            dates=part.dates,
            unit=part.unit,
            quantity=part.quantity,
            qualifiers=part.qualifiers,
            breakdowns=part.breakdowns,
            purpose_codes=part.purpose_codes,
        )
    except ValidationError as exc:
        logger.warning(
            "part restatement refused by the parsed door: %s",
            "; ".join(
                f"{'.'.join(str(step) for step in error['loc'])}: {error['type']}"
                for error in exc.errors()
            ),
        )
        return None


def _dedupe_parts_with_indices(parts: list[ParsedPart]) -> list[tuple[int, ParsedPart]]:
    """Original indices keep refusal pointers aligned with the client's posted `/input/parts/{i}`."""
    seen: dict[tuple, tuple[int, ParsedPart]] = {}
    for i, part in enumerate(parts):
        key = (
            part.variable_text.strip(),
            tuple(
                (e.text, e.name, e.role_text, e.dcid, e.members, e.excluded)
                for e in (part.entities or ())
            ),
            part.time_text,
            part.unit_text,
            tuple((m.text, m.ref, m.polarity) for m in part.sources),
            part.source_code,
            tuple((o.verb, o.phrase, o.over, o.target_year) for o in part.operations),
            tuple(part.open_roles or ()),
            part.separate,
            None if part.dates is None else tuple(d.model_dump_json() for d in part.dates),
            None if part.unit is None else part.unit.model_dump_json(),
            None if part.quantity is None else part.quantity.model_dump_json(),
            tuple(part.qualifiers),
            tuple(part.breakdowns),
            tuple(part.purpose_codes),
        )
        seen.setdefault(key, (i, part))
    return list(seen.values())


async def confirm_part_pins(
    parts: list[ParsedPart],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    pointer_prefixes: Sequence[str],
) -> list[dict[str, Resolution]]:
    """Confirm pinned dcids and build per-part pre-resolved maps. A dcid with no type is not
    confirmed.

    Raises:
        EngineInputError: `invalid_role_ref` for an unconfirmed dcid, `request_invalid` for a pin
            that asks for a group's members, which only resolving its name gives.
    """
    pins_by_part = [
        {entity.identity: entity.dcid for entity in part.entities or () if entity.dcid is not None}
        for part in parts
    ]

    members_of_pins = [
        (f"{prefix}/entities/{j}", entity.dcid)
        for prefix, part in zip(pointer_prefixes, parts, strict=True)
        for j, entity in enumerate(part.entities or ())
        if entity.dcid is not None and entity.members
    ]
    if members_of_pins:
        group_nodes = await resolver.group_node_dcids()
        for pointer, dcid in members_of_pins:
            if dcid in group_nodes:
                detail = (
                    f"members cannot be asked of the pinned dcid {dcid!r}, a group's own "
                    "node; post the group's name without a dcid to get its members"
                )
                raise EngineInputError(detail, code="request_invalid", pointer=pointer)

    all_dcids = list(
        dict.fromkeys(dcid for part_pins in pins_by_part for dcid in part_pins.values())
    )
    if not all_dcids:
        return [{} for _ in parts]

    def _pointer_for(_group: str, absent: list[str]) -> str:
        absent_set = set(absent)
        return next(
            f"{prefix}/entities/{j}/dcid"
            for prefix, part in zip(pointer_prefixes, parts, strict=True)
            for j, entity in enumerate(part.entities or ())
            if entity.dcid in absent_set
        )

    def confirm() -> dict[str, tuple[str, ...]]:
        return confirm_dcids_present(
            {"pins": all_dcids},
            read=graph.node_types_batch,
            pointer_for=_pointer_for,
            noun="dcid",
        )

    type_result, label_result = await asyncio.gather(
        asyncio.to_thread(confirm),
        asyncio.to_thread(graph.node_labels_batch, all_dcids),
        return_exceptions=True,
    )
    if isinstance(type_result, BaseException):
        raise type_result
    type_by_dcid = type_result
    if isinstance(label_result, BaseException):
        label_by_dcid: Mapping[str, str] = {}
        logger.warning(
            "parsed: label read failed (%s), confirm_part_pins falling back to dcid for %r",
            type(label_result).__name__,
            all_dcids,
        )
    else:
        label_by_dcid = label_result
    return [
        {
            identity: PinnedResolved(
                entity=Entity(
                    dcid=dcid,
                    name=label_by_dcid.get(dcid, dcid),
                    kind=entity_kind(type_by_dcid[dcid]),
                    graph_types=type_by_dcid[dcid],
                )
            )
            for identity, dcid in part_pins.items()
        }
        for part_pins in pins_by_part
    ]


async def confirm_and_interpret(
    parts: list[ParsedPart],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    pointer_prefixes: Sequence[str],
    query: str = "",
    exclusions: ParsedExclusions | None = None,
    reader: ReaderContext | None = None,
    scope_intakes: Sequence[ScopeIntake] | None = None,
    table_words: Sequence[str] | None = None,
    door: EntryPath = "parsed",
) -> InterpretedRequest:
    """Confirm pins then interpret, once per request ahead of the fan-out. Every leg's timing starts
    from the request's `timing`.
    """
    pins_t0 = now_ms()
    pins = await confirm_part_pins(
        parts, graph=graph, resolver=resolver, pointer_prefixes=pointer_prefixes
    )
    interpret_t0 = now_ms()
    request = interpret_parts(
        parts,
        pointer_prefixes=pointer_prefixes,
        query=query,
        exclusions=exclusions,
        reader=reader,
        scope_intakes=scope_intakes,
        pins=pins,
        table_words=table_words,
        door=door,
    )
    request.timing.update(
        {"confirm_pins": interpret_t0 - pins_t0, "interpret_parts": now_ms() - interpret_t0}
    )
    return request


def _echo(inp: ParsedInput, *, params: EntryParams) -> QueryEcho:
    if params.read_by is not None:
        return make_query_echo(inp.raw_query or "", extract_skipped=False)
    return QueryEcho(
        entry_path="parsed", raw_query=inp.raw_query, normalized_query=None, extract_skipped=True
    )


def _read_timing(params: EntryParams) -> dict[str, int]:
    read_by = params.read_by
    if read_by is None:
        return {}
    return {"extract": read_by.ms, read_by.step: read_by.ms}


def _read_warnings(params: EntryParams) -> list[Warning]:
    return list(params.read_by.warnings) if params.read_by is not None else []


def _read_usage(params: EntryParams) -> dict | None:
    return params.read_by.usage if params.read_by is not None else None


def refuse_unanswerable(inp: ParsedInput) -> None:
    """The door's checks that need no read, in the door's order.

    Raises `EngineInputError` where the door would refuse `request_invalid`.
    """
    if inp.target_kind != "resolution":
        return
    deduped = _dedupe_parts_with_indices(inp.parts)
    parts = [part for _, part in deduped]
    check_entity_count(parts, pointer="/input/parts")
    for i, part in deduped:
        resolvable, _ = without_excluded(part)
        part_entities(resolvable, pointer_prefix=f"/input/parts/{i}")
        _open_axes_for_part(resolvable, pointer_prefix=f"/input/parts/{i}")


def studio_route(inp: ParsedInput) -> StudioRoute | None:
    """None for a catalogue or out-of-scope request and for any request at none."""
    if moves_to_studio(inp):
        return StudioRoute(mode="auto", probability=None)
    if inp.target_kind == "resolution" and inp.analysis == "offer":
        return StudioRoute(mode="offer", probability=None)
    return None


def moves_to_studio(inp: ParsedInput) -> bool:
    match inp.target_kind:
        case "requires_analysis":
            return inp.analysis != "none"
        case "resolution":
            return inp.analysis == "auto"
        case _:
            return False


async def handle(
    inp: ParsedInput,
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
    scope: CacheScope | None = None,
    reader: ReaderContext | None = None,
) -> AsyncGenerator[Event]:
    """A `reader` makes the fan-out read the query and label fields as the raw_text door does. The
    Studio route is read from `analysis`, whatever a layer-2 entry stored.
    """
    route = studio_route(inp)
    async with aclosing(
        _answer(
            inp,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            start_ms=start_ms,
            params=params,
            rate_cache=rate_cache,
            scope=scope,
            reader=reader,
        )
    ) as events:
        async for ev in events:
            if route is not None and isinstance(ev, ResponseEvent):
                ev = ResponseEvent(response=ev.response.model_copy(update={"route": route}))
            yield ev


def _run_policy(params: EntryParams, *, several: bool) -> RunPolicy:
    """A request of several parts degrades a failing leg to `no_data`, and a request of one part
    fails whole.
    """
    return RunPolicy(
        deadline=params.deadline,
        degrade_on_error=several,
        use_semaphore=several,
        resolve_entities_first=several,
        max_candidates=params.max_candidates,
        pac=params.pac,
        include_option_coverage=params.include_option_coverage,
        include_observations=params.include_observations,
    )


def _intake_message(inp: ParsedInput, exclusions: ParsedExclusions) -> str | None:
    """The stated scope reads the blanked text where the message is the query, as the raw-text door
    does.
    """
    if inp.user_message is not None and inp.user_message == inp.raw_query:
        return exclusions.text
    return inp.user_message


def query_reads(
    inp: ParsedInput, parts: Sequence[ParsedPart]
) -> tuple[ParsedExclusions, list[ScopeIntake]]:
    exclusions = parsed_exclusions(list(parts), query=inp.raw_query or "")
    scope_intakes = part_scope_intakes(
        message=_intake_message(inp, exclusions),
        unblanked=inp.user_message,
        part_texts=[scope_text(part) for part in parts],
        carried=inp.carried_entries or (),
    )
    return exclusions, scope_intakes


@dataclasses.dataclass(frozen=True, slots=True)
class ReadRequest:
    parts: list[ParsedPart]
    request: InterpretedRequest
    alone: SourcesAlone | None


async def read_request(
    inp: ParsedInput,
    parts: list[ParsedPart],
    *,
    pointer_prefixes: Sequence[str],
    reader: ReaderContext | None,
    exclusions: ParsedExclusions,
    scope_intakes: Sequence[ScopeIntake],
    graph: EngineGraphClient,
    resolver: EntityResolver,
    deadline: float,
) -> ReadRequest:
    """Read `inp`'s deduplicated `parts` into the request the fan-out runs.

    A change to the parts makes `exclusions` and `scope_intakes` be read again.
    """
    name_corrections: tuple[NameCorrection, ...] = ()
    if reader is not None:
        # Admitted stretches are blanked, as on the raw-text door.
        posted = parts
        parts = await with_sectors_read_as_places(
            parts, query=exclusions.text, resolver=resolver, deadline=deadline
        )
        if parts != posted:
            note_corrected("sectors_as_places")
        reading = read_parser_query(parts, query=exclusions.text)
        reader = dataclasses.replace(reader, reading=reading)
        parts = list(reading.parts)
        # Gather raises a fault in either as itself. A part whose sources leave it none answers
        # before any step, so neither read resolves its places.
        sourced = [i for i, part in enumerate(parts) if _leaves_a_source(part)]
        name_corrections, read_sourced = await asyncio.gather(
            parser_name_corrections(
                [parts[i] for i in sourced],
                query=reader.query,
                unclaimed=reading.unclaimed,
                resolver=resolver,
                deadline=deadline,
            ),
            read_parser_parts(
                [parts[i] for i in sourced],
                query=reader.query,
                resolver=resolver,
                deadline=deadline,
            ),
        )
        read = list(parts)
        for i, part in zip(sourced, read_sourced, strict=True):
            read[i] = part
        parts = read
        if parts != posted:
            exclusions, scope_intakes = query_reads(inp, parts)

    check_entity_count(parts, pointer="/input/parts")
    scan_t0 = now_ms()
    alone = parsed_sources_alone(parts, query=reader.query) if reader is not None else None
    scan_ms = now_ms() - scan_t0
    if alone is not None:
        parts = with_sources_alone(parts, alone)
    request = await confirm_and_interpret(
        parts,
        graph=graph,
        resolver=resolver,
        pointer_prefixes=pointer_prefixes,
        query=inp.raw_query or "",
        exclusions=exclusions,
        reader=reader,
        scope_intakes=scope_intakes,
        table_words=alone.table_words if alone is not None else None,
        door="raw_text" if reader is not None else "parsed",
    )
    if reader is not None:
        request.timing["source_scan"] = scan_ms
    return ReadRequest(
        parts=parts,
        request=dataclasses.replace(request, name_corrections=name_corrections),
        alone=alone,
    )


async def _answer(
    inp: ParsedInput,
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
    scope: CacheScope | None = None,
    reader: ReaderContext | None = None,
) -> AsyncGenerator[Event]:
    """Answer a parsed request, from `scope`'s layer 2 when it has the same input.

    A fresh run reports its health to `scope`, so only a complete answer is stored. A non-resolution
    target, or a resolution that moves to Studio, answers before any part is read.
    """
    if inp.target_kind != "resolution" or moves_to_studio(inp):
        # A moved resolution's parts still name the measures and places the declined answer's scope
        # reads.
        disposed = (
            inp
            if inp.target_kind != "resolution"
            else inp.model_copy(update={"target_kind": "requires_analysis"})
        )
        async with aclosing(
            _disposition_events(
                disposed, resolver=resolver, start_ms=start_ms, params=params, scope=scope
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    parts_with_indices = _dedupe_parts_with_indices(inp.parts)
    original_indices = [i for i, _ in parts_with_indices]
    parts = [p for _, p in parts_with_indices]
    exclusions, scope_intakes = query_reads(inp, parts)

    # A reader's request has layer 1 alone.
    if scope is not None and reader is None:
        cached = await scope.lookup_parsed_input(inp, stated_scopes=scope_intakes)
        if cached is not None:
            for ev in scope.hit_events(cached):
                yield ev
            return

    read = await read_request(
        inp,
        parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in original_indices],
        reader=reader,
        exclusions=exclusions,
        scope_intakes=scope_intakes,
        graph=graph,
        resolver=resolver,
        deadline=params.deadline,
    )
    parts, alone, request = read.parts, read.alone, read.request
    request.timing.update(_read_timing(params))
    legs = request.parts

    entities_flat = list(
        dict.fromkeys(
            leg.entity_words.get(identity, identity) for leg in legs for identity in leg.entities
        )
    )
    echo = _echo(inp, params=params)
    yield InterpretationEvent(
        variables=[leg.variable_text for leg in legs],
        part_texts=[leg.variable_text for leg in legs],
        entities=entities_flat,
        dates=[date.restated() for leg in legs for date in leg.dates],
        expected_results=len(legs),
    )

    deps = FanOutDeps(
        identity_version=params.identity_version,
        graph=graph,
        resolver=resolver,
        admission=admission,
        llm=llm,
        binder=params.binder,
        sdmx=sdmx,
        coverage=params.coverage,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
    )
    several = len(legs) > 1
    out = await run_parts(request, deps=deps, policy=_run_policy(params, several=several))
    if scope is not None:
        scope.note_health(timed_out=out.timed_out, degraded_leg=any_degraded(out.regions))
    if alone is not None and read_as_catalogue(out.regions):
        async with aclosing(
            _catalogue_answer_events(
                inp,
                parts,
                request,
                out,
                query=reader.query if reader is not None else "",
                resolver=resolver,
                start_ms=start_ms,
                params=params,
                scope=scope,
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    if not several:
        (region,) = out.regions
        assemble = functools.partial(
            assemble_region,
            query="",
            extra_warnings=_read_warnings(params),
            start_ms=start_ms,
            engine_build=build_commit(),
            max_candidates=params.max_candidates,
            include_observations=params.include_observations,
            include_skills=params.include_skills,
            skills_index=params.skills_index,
            llm_usage=sum_usage(_read_usage(params), region.llm_usage),
            echo=echo,
        )
        response = assemble(region)
        if reader is not None and (
            unconfirmed := await unconfirmed_facts(
                reader.query, response, binder=params.binder, deadline=params.deadline
            )
        ):
            region = dataclasses.replace(
                region, inferred_facts=(*region.inferred_facts, *unconfirmed)
            )
            response = assemble(region)
        response = await listed_sources(
            response,
            [region],
            identity_version=params.identity_version,
            coverage=params.coverage,
            deadline=params.deadline,
            timed_out=out.timed_out,
        )
        for ev in _terminal_events(
            response, timed_out=out.timed_out, degraded_leg=any_degraded(out.regions)
        ):
            yield ev
        return

    async with aclosing(
        combined_answer_events(
            out.regions,
            initial_llm_usage=_read_usage(params),
            query="",
            extra_warnings=_read_warnings(params),
            echo=echo,
            timed_out=out.timed_out,
            graph=graph,
            start_ms=start_ms,
            params=params,
            # Built after every part's source scope has exited, so the reads run through the
            # request's catalogue.
            preview_reads=ComponentReads(
                identity_version=params.identity_version,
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
            asked=reader.query if reader is not None else None,
        )
    ) as events:
        async for ev in events:
            yield ev


def _scope_references(
    scopes: Sequence[SourceScope | SourceRefusal | None],
) -> tuple[SourceReference, ...]:
    named: dict[str, SourceReference] = {}
    for scope in scopes:
        if not isinstance(scope, SourceScope):
            continue
        for mention, reference in zip(scope.mentions, scope.references, strict=True):
            if mention.polarity != "include" or reference is None:
                continue
            members = reference.members if isinstance(reference, SourceCollection) else (reference,)
            for member in members:
                named.setdefault(member.ref, member)
    return tuple(named.values())


def _leaves_a_source(part: ParsedPart) -> bool:
    if not part.sources:
        return True
    scope = compile_part_sources(
        with_known_sources(part),
        catalogue=current_catalogue(),
        pointer_prefix="",
        refuse_empty=False,
    )
    return scope is None or (isinstance(scope, SourceScope) and bool(scope.allowed))


def _posted_references(parts: Sequence[ParsedPart]) -> tuple[SourceReference, ...]:
    scopes = [
        compile_part_sources(
            part,
            catalogue=current_catalogue(),
            pointer_prefix=f"/input/parts/{i}",
            refuse_empty=False,
        )
        for i, part in enumerate(parts)
        if part.sources
    ]
    return _scope_references(scopes)


def _recall_timing(timing: Mapping[str, int], regions: Sequence[RegionResult]) -> dict[str, int]:
    """The longest time for each step, since the legs run side by side."""
    merged = dict(timing)
    for region in regions:
        for step, ms in region.timing_by_step.items():
            if step not in timing:
                merged[step] = max(ms, merged.get(step, 0))
    return merged


async def _catalogue_answer_events(
    inp: ParsedInput,
    parts: Sequence[ParsedPart],
    request: InterpretedRequest,
    out: FanOutResult,
    *,
    query: str,
    resolver: EntityResolver,
    start_ms: int,
    params: EntryParams,
    scope: CacheScope | None,
) -> AsyncGenerator[Event]:
    """The catalogue answer of a reading that names sources alone, after its recall. It reads the
    query beyond the parts, so it notes the words as read.
    """
    note_words_read(query)
    usage = None
    for region in out.regions:
        usage = sum_usage(usage, region.llm_usage)
    references = _scope_references([part.source_scope for part in request.parts])
    logger.info(
        "parsed: parser reading names sources only; answering catalogue (parts=%d, sources=%s)",
        len(parts),
        ",".join(r.ref for r in references),
    )
    entities = [entity for part in parts for entity in part.entities or ()]
    catalogue = inp.model_copy(
        update={"target_kind": "catalogue", "parts": [], "entities": entities or None}
    )
    async with aclosing(
        _disposition_events(
            catalogue,
            resolver=resolver,
            start_ms=start_ms,
            params=params,
            scope=scope,
            sources=references,
            llm_usage=usage,
            timed_out=out.timed_out,
            degraded=any_degraded(out.regions),
            timing=_recall_timing(request.timing, out.regions),
        )
    ) as events:
        async for ev in events:
            yield ev


async def _confirmed_country(
    texts: Sequence[str], *, resolver: EntityResolver, deadline: float
) -> GraphRef | None:
    """None when the texts resolve to no country or to two."""
    names = list(dict.fromkeys(name for text in texts if (name := text.strip())))
    if not names:
        return None
    resolutions = await await_bounded(resolver.resolve(names), deadline=deadline)
    countries = {
        r.entity.dcid: r.entity
        for r in resolutions
        if isinstance(r, Resolved) and r.entity.kind == "country"
    }
    if len(countries) != 1:
        return None
    (country,) = countries.values()
    return GraphRef(ref=country.dcid, label=country.name)


async def _disposition_events(
    inp: ParsedInput,
    *,
    resolver: EntityResolver,
    start_ms: int,
    params: EntryParams,
    scope: CacheScope | None,
    sources: Sequence[SourceReference] | None = None,
    llm_usage: dict | None = None,
    timed_out: bool = False,
    degraded: bool = False,
    timing: Mapping[str, int] | None = None,
) -> AsyncGenerator[Event]:
    """Answer a catalogue, out-of-scope or requires-analysis request with no recall or bind.

    A failed source scan keeps the answer out of the response cache. An entity that only occurs
    inside a named source is a word of its name and no place: "Kenya" in "the Kenya Census data".
    """
    posted_entities = [
        *(inp.entities or ()),
        *(e for part in inp.parts for e in part.entities or ()),
    ]
    places = list(dict.fromkeys(e.text for e in posted_entities if not e.excluded))
    measures = [part.variable_text for part in inp.parts]
    timing = {**(timing or {}), **_read_timing(params)}
    named: tuple[SourceReference, ...] = tuple(sources or ())
    if sources is None:
        named = _posted_references(inp.parts)
    else:
        # A resolution read as a catalogue names sources alone, so every place it posts is a word of
        # one.
        places = []
    if sources is None and inp.raw_query:
        scan_t0 = now_ms()
        try:
            dictionary = source_dictionary(current_catalogue())
            scan = scan_sources(
                inp.raw_query,
                dictionary=dictionary,
                measures=measures,
                entity_spans=places,
                index=get_index(),
                requests=[
                    *parser_source_requests(inp.parts),
                    *entity_source_requests([entity.text for entity in posted_entities]),
                ],
            )
        except Exception as exc:
            logger.warning("parsed scope.sources: source scan failed", exc_info=True)
            note_lost_read("source_scan", exc, cut=True)
        else:
            naming = [
                hit
                for hit in scan.hits
                if not (measures and hit.contested) and hit_references(hit, dictionary=dictionary)
            ]
            kept = {reference.ref for reference in named}
            named += tuple(
                reference
                for reference in named_references(naming, dictionary=dictionary)
                if reference.ref not in kept
            )
            taken = covered_entities(inp.raw_query, entity_spans=places, hits=naming)
            places = [place for place in places if place not in taken]
        timing["source_scan"] = now_ms() - scan_t0
    check_t0 = now_ms()
    try:
        place = await _confirmed_country(places, resolver=resolver, deadline=params.deadline)
    except TimeoutError:
        place, timed_out = None, True
    except Exception:
        logger.warning("parsed scope.place: resolver failed", exc_info=True)
        place, degraded = None, True
    timing["entity_check"] = now_ms() - check_t0
    if scope is not None:
        scope.note_health(timed_out=timed_out, degraded_leg=degraded)

    echo = _echo(inp, params=params)
    diag = make_diagnostics(
        build_commit(),
        _read_warnings(params),
        timing,
        now_ms() - start_ms,
        llm_usage=sum_usage(_read_usage(params), llm_usage),
    )
    answer_scope = Scope(
        place=place,
        sources=[ScopeSource(ref=r.ref, label=r.label, kind=r.kind) for r in named],
    )
    match inp.target_kind:
        case "catalogue":
            response = CatalogueAnswer(query_echo=echo, diagnostics=diag, scope=answer_scope)
        case "out_of_scope" | "requires_analysis" as reason:
            response = DeclinedAnswer(
                query_echo=echo, diagnostics=diag, reason=reason, scope=answer_scope
            )
        case _:
            raise AssertionError(f"not a disposition kind: {inp.target_kind!r}")
    for ev in _terminal_events(response, timed_out=timed_out, degraded_leg=degraded):
        yield ev
