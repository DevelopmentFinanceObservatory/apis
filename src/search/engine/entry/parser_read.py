"""Read a raw_text query into the parsed door's request: `read_query`.

The parser service reads it, and Gemini reads it on the same contract when the service cannot, or
when its reading names wrong places, misses them or is refused. The reader id is part of the
response cache key. Refusals and logs never include the values read, which are the user's words.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import (
    ParsedInput,
    ParsedPart,
)
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.llm import reseeded
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.clients.parser_contract import Target, door_request
from dfo_apis.search.runtime.clients.parser_fallback import (
    FallbackRead,
    fallback_reader,
    read_with_gemini,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    ENGINE_INFRA_ERROR_EVENT,
    EngineInputError,
    LLMInfraError,
    LLMOutputInvalid,
    QuestionUnread,
)
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from search.engine.conjoin import VARIABLES_CLAMPED
from search.engine.entry.clause_places import (
    asked_places,
    lost_places,
    merges_clauses,
    misreads_clauses,
)
from search.engine.entry.correction_tally import note_corrected, tallying_corrections
from search.engine.entry.corrections import read_parts
from search.engine.entry.entity_guard import (
    drops_every_place,
    unsupported_entities,
    with_english_names,
)
from search.engine.entry.params import ReadRecord
from search.engine.entry.parsed import refuse_unanswerable, studio_route
from search.engine.entry.parsed_fields import measure_left_out
from search.engine.entry.part_caps import PART_CAPS, dropped_warnings, most_parts
from search.engine.entry.question_words import question_words
from search.engine.entry.studio_routing import RouteRecord
from search.engine.region.state import qualifier_dropped_warning

logger = logging.getLogger(__name__)

# Why the fallback read a query, beside the parser call's failure kinds.
NO_URL = "no_url"
ENTITY_UNSUPPORTED = "entity_unsupported"
ENTITY_DROPPED = "entity_dropped"
CLAUSES_MISREAD = "clauses_misread"
REFUSED = "refused"

ENGLISH_NAMES = "english_names"


class MeasureLeftOut(Exception):
    """The reading asks for a measure the question leaves out."""

    def __init__(self, measure: str) -> None:
        super().__init__(measure)
        self.measure = measure


@dataclasses.dataclass(frozen=True, slots=True)
class QueryRead:
    """`request` is None when the door refuses the fallback's reading, which answers as a query
    naming no measure.
    """

    request: ParsedInput | None
    by: ReadRecord
    fallback_reason: str | None = None
    corrections: frozenset[str] = frozenset()


@dataclasses.dataclass
class ReaderNote:
    """A layer-1 hit notes the reader its key names."""

    reader: str | None = None
    fallback_reason: str | None = None


def parser_reader() -> str:
    return f"parser:{settings().parser_service_model}"


def fallback_reader_id() -> str:
    return f"fallback:{fallback_reader(settings().parser_fallback_model)}"


def expected_reader() -> tuple[str, str | None]:
    """Layer 1 is looked up under the reader a query sent now would go to."""
    if not settings().parser_service_url:
        return fallback_reader_id(), NO_URL
    if not parser_service.BREAKER.admits():
        return fallback_reader_id(), "breaker_open"
    return parser_reader(), None


def question_sent(query: str) -> str:
    sent = with_english_names(query)
    if sent != query:
        note_corrected(ENGLISH_NAMES)
    return sent


def clamped(parsed: dict[str, Any]) -> tuple[dict[str, Any], tuple[Warning, ...]]:
    """`parsed` clamped to the door's caps, with a warning for each cut. Too many distinct entities
    still refuse.
    """
    parts = parsed.get("parts")
    if not isinstance(parts, list):
        return parsed, ()
    warnings: list[Warning] = []
    cap = most_parts()
    if len(parts) > cap:
        warnings.append(
            Warning(
                code=VARIABLES_CLAMPED,
                severity="warn",
                message=f"Query named {len(parts)} variables; resolved the first {cap}.",
            )
        )
        parts = parts[:cap]
    overflow = dict.fromkeys((field for field, *_ in PART_CAPS), 0)
    kept: list[Any] = []
    for part in parts:
        if isinstance(part, dict):
            for field, part_cap, _, _ in PART_CAPS:
                entries = part.get(field)
                if isinstance(entries, list) and len(entries) > part_cap:
                    overflow[field] += len(entries) - part_cap
                    part = {**part, field: entries[:part_cap]}
        kept.append(part)
    warnings.extend(dropped_warnings(overflow))
    if not warnings:
        return parsed, ()
    return {**parsed, "parts": kept}, tuple(warnings)


def _request(
    target: Target,
    *,
    query: str,
    routing: bool,
    route_record: RouteRecord | None,
) -> tuple[ParsedInput, tuple[Warning, ...]]:
    """`target` as the parsed door's request, clamped and corrected. Without `routing`, `analysis`
    is dropped.

    Raises:
        MeasureLeftOut: `query` leaves out what a part measures.
        ValidationError: the door refuses the shape.
        EngineInputError: the door refuses the request before any read.
    """
    for part in target.parts if target.kind == "resolution" else ():
        if part.measure and measure_left_out(question_words(query), part.measure, part.qualifiers):
            raise MeasureLeftOut(part.measure)
    body, warnings = clamped(door_request(target, query=query))
    request = ParsedInput.model_validate(body)
    reading = read_parts(request.parts, query=query)
    warnings = (*warnings, *map(qualifier_dropped_warning, (*target.unread, *reading.unread)))
    request = request.model_copy(update={"parts": reading.parts})
    refuse_unanswerable(request)
    if not routing:
        request = request.model_copy(update={"analysis": "none"})
    elif route_record is not None:
        route_record.note(request.target_kind, studio_route(request))
    return request, warnings


def misreading(request: ParsedInput, *, query: str) -> str | None:
    """Why the fallback should read `query` in place of the parser's `request`, or None."""
    if request.target_kind != "resolution":
        return None
    words = question_words(query)
    if lost_places(words, request.parts):
        return ENTITY_DROPPED
    if misreads_clauses(words, request.parts):
        return CLAUSES_MISREAD
    return None


def _misreading_warnings(parts: Sequence[ParsedPart], *, query: str) -> list[Warning]:
    """What the fallback's `parts` leave wrong, which no other reader corrects."""
    words = question_words(query)
    asked = asked_places(words, parts)
    lost = [place for place in lost_places(words, parts) if place in asked]
    names = dict.fromkeys(query[place.start : place.end] for place in lost)
    if names:
        return [qualifier_dropped_warning(name) for name in names]
    if not merges_clauses(words, parts):
        return []
    message = (
        "The question asks for different places in different parts, and a place may stand with "
        "the wrong part here. Check the place of each part."
    )
    return [Warning(code=QUERY_QUALIFIER_DROPPED, severity="degraded", message=message)]


async def read_query(
    query: str,
    *,
    llm: SupportsLLM,
    deadline: float,
    routing: bool,
    route_record: RouteRecord | None = None,
) -> QueryRead:
    """`query`'s parsed-door request, read by the parser service or else the fallback.

    Where the parser gave a misreading and the fallback fails, the misreading is served with
    warnings.

    Raises:
        EngineInputError: the fallback measures what `query` leaves out, or breaks the contract twice.
        LLMInfraError: the fallback's call failed and there is no misreading.
        QuestionUnread: no fallback reading, and no misreading that warnings can qualify, or no time.
        TimeoutError: the deadline passed first and there is no misreading.
    """
    t0 = time.monotonic()
    year = current_year()
    reason = NO_URL
    misread: QueryRead | None = None
    if settings().parser_service_url:
        try:
            with tallying_corrections() as made:
                reply = await parser_service.parse(
                    question_sent(query), year=year, ceiling_s=deadline - time.monotonic()
                )
                parsed = _parser_reading(
                    reply,
                    query=query,
                    routing=routing,
                    route_record=route_record,
                    t0=t0,
                )
        except parser_service.ParserUnavailable as exc:
            reason = exc.kind
        else:
            if not isinstance(parsed, str):
                parsed = dataclasses.replace(parsed, corrections=frozenset(made))
            if isinstance(parsed, str):
                reason = parsed
            elif parsed.fallback_reason is None:
                return parsed
            else:
                misread, reason = parsed, parsed.fallback_reason

    reader = fallback_reader_id()
    fallback_request: ParsedInput | None = None
    warnings: tuple[Warning, ...] = ()
    try:
        try:
            read = await await_bounded(
                read_with_gemini(query, year=year, llm=llm), deadline=deadline
            )
        except LLMOutputInvalid as exc:
            _log_invalid(exc, reader=reader)
            read = await _read_again(
                query,
                year=year,
                llm=llm,
                deadline=deadline,
                spent=exc.usage,
                final=_breaks_contract(exc) and not parser_service.may_read_later(reason),
            )
    except (LLMInfraError, QuestionUnread, EngineInputError, TimeoutError) as exc:
        unreadable = isinstance(exc, EngineInputError)
        if misread is None or (unreadable and misread.request is None):
            raise
        logger.warning("fallback gave no reading (%s): %s", reader, type(exc).__name__)
        return _standing_in(misread, t0=t0, deadline=deadline)
    try:
        with tallying_corrections() as made:
            fallback_request, warnings = _request(
                read.target, query=query, routing=routing, route_record=route_record
            )
        if fallback_request.target_kind == "resolution":
            warnings = (*warnings, *_misreading_warnings(fallback_request.parts, query=query))
    except (ValidationError, EngineInputError, MeasureLeftOut) as exc:
        logger.warning(
            "fallback reading refused by the parsed door (%s): %s", reader, _refusal(exc)
        )
        if misread is not None:
            return _standing_in(misread, t0=t0, deadline=deadline, usage=read.usage)
        if isinstance(exc, MeasureLeftOut):
            raise EngineInputError(
                f"The question leaves out {exc.measure}, and the reading asks for it. Ask for the "
                "data you want to see.",
                code="request_invalid",
            ) from exc
    ms = _elapsed_ms(t0)
    logger.info(
        "raw_text read by %s (parser %s): %d ms, %s",
        reader,
        reason,
        ms,
        fallback_request.target_kind if fallback_request is not None else "refused",
    )
    by = ReadRecord(reader=reader, step="fallback_read", ms=ms, warnings=warnings, usage=read.usage)
    return QueryRead(fallback_request, by, fallback_reason=reason, corrections=frozenset(made))


def _standing_in(
    misread: QueryRead, *, t0: float, deadline: float, usage: dict | None = None
) -> QueryRead:
    """Serve the parser's `misread` where the fallback did not read the query.

    Raises `QuestionUnread` when `misread` has no request or `deadline` has passed.
    """
    if misread.request is None or time.monotonic() >= deadline:
        raise QuestionUnread
    by = dataclasses.replace(misread.by, ms=_elapsed_ms(t0), usage=usage)
    logger.info("raw_text read by %s: %d ms", by.reader, by.ms)
    return dataclasses.replace(misread, by=by)


async def _read_again(
    query: str,
    *,
    year: int,
    llm: SupportsLLM,
    deadline: float,
    spent: dict | None,
    final: bool,
) -> FallbackRead:
    """The fallback's second reading, under another seed.

    Raises:
        EngineInputError: it breaks the contract too and the first was `final`.
        QuestionUnread: the deadline passed, or it cannot be read otherwise.
        LLMInfraError: the call failed.
    """
    try:
        read = await await_bounded(
            read_with_gemini(query, year=year, llm=reseeded(llm)), deadline=deadline
        )
    except LLMOutputInvalid as exc:
        _log_invalid(exc, reader=fallback_reader_id())
        if not (final and _breaks_contract(exc)):
            raise QuestionUnread from exc
        # Logged so each counts for the alert on failures, since many such questions mean a broken
        # reader.
        log_event(logger, logging.ERROR, ENGINE_INFRA_ERROR_EVENT)
        raise EngineInputError(
            "The question could not be read. Ask for one thing at a time, in simpler words.",
            code="request_invalid",
        ) from exc
    except TimeoutError as exc:
        raise QuestionUnread from exc
    first, second = spent or {}, read.usage or {}
    usage = {key: first.get(key, 0) + second.get(key, 0) for key in {**first, **second}}
    return dataclasses.replace(read, usage=usage or None)


def _breaks_contract(exc: LLMOutputInvalid) -> bool:
    """Whole JSON the contract refuses, as opposed to an empty or cut reply."""
    cause = exc.__cause__
    return isinstance(cause, ValidationError) and all(
        error["type"] != "json_invalid" for error in cause.errors()
    )


def _log_invalid(exc: LLMOutputInvalid, *, reader: str) -> None:
    cause = exc.__cause__
    where = _refusal(cause) if isinstance(cause, ValidationError) else "no detail"
    logger.warning("fallback reading refused by the contract (%s): %s", reader, where)


def _parser_reading(
    reply: parser_service.ParserReply,
    *,
    query: str,
    routing: bool,
    route_record: RouteRecord | None,
    t0: float,
) -> QueryRead | str:
    """The parser's `reply` as the read of `query`, or why the fallback reads the query."""
    if unsupported := unsupported_entities(reply.target, query):
        logger.info("parser reading names places the query does not: %s", ", ".join(unsupported))
        return ENTITY_UNSUPPORTED
    if drops_every_place(reply.target, query):
        return ENTITY_DROPPED
    try:
        request, warnings = _request(
            reply.target, query=query, routing=routing, route_record=route_record
        )
    except (ValidationError, EngineInputError, MeasureLeftOut) as exc:
        logger.info("parser reading refused by the parsed door: %s", _refusal(exc))
        return REFUSED
    ms = _elapsed_ms(t0)
    reader = parser_reader()
    if misread := misreading(request, query=query):
        wrong = _misreading_warnings(request.parts, query=query)
        by = ReadRecord(f"{reader}:misread", "parser_read", ms, warnings=(*warnings, *wrong))
        return QueryRead(request if wrong else None, by, fallback_reason=misread)
    logger.info(
        "raw_text read by %s: %s model, %d ms (service %.0f ms), %s",
        reader,
        reply.route,
        ms,
        reply.service_ms,
        request.target_kind,
    )
    by = ReadRecord(reader=reader, step="parser_read", ms=ms, warnings=warnings)
    return QueryRead(request=request, by=by)


def _refusal(exc: ValidationError | EngineInputError | MeasureLeftOut) -> str:
    """Location and type alone: error messages quote the input, the user's words, so keep them out
    of logs.
    """
    if isinstance(exc, MeasureLeftOut):
        return "it measures what the question leaves out"
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(step) for step in error['loc'])}: {error['type']}"
            for error in exc.errors()
        )
    return f"{exc.code or 'request_invalid'} at {exc.pointer or '/input'}"


def _elapsed_ms(t0: float) -> int:
    return round((time.monotonic() - t0) * 1000)
