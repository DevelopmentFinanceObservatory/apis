"""Read a raw_text query into the parsed door's request: `read_query`.

The parser service reads the query into the parser contract's `Target`
(`clients.parser_service.parse`). When it cannot, Gemini reads it on the same contract
(`clients.parser_fallback.read_with_gemini`): no service is configured
(`Settings.parser_service_url`), the breaker is open, the call times out or the request's
deadline cuts it, it fails to connect, gets a 5xx, a 429, a 422, a body it cannot read or a
reply from another model, its reading names a country the query does not or the check of
that cannot finish (`entity_guard.unsupported_entities`), or its reading is one the parsed
door refuses before any read (`parsed.refuse_unanswerable`). Either reading reaches the parsed
door through `parser_contract.to_parsed`, so both take one path from there.

Each reading names its reader (`ReadRecord.reader`): ``parser:<model>`` for the service on
`Settings.parser_service_model`, ``fallback:<model>@<prompt digest>`` for Gemini on
`Settings.parser_fallback_model`. The response cache keys on it, and each query logs one line
naming it and, for a fallback, the reason the parser did not read it. A reading the door
refuses logs where and how it failed (`_refusal`), never the values in it, which are the
user's words. A reading with more
parts, or a part with more entries in a capped list, than a request admits keeps the first
ones and warns, as the raw-text door clamps its extraction (`clamped`).
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any

from pydantic import ValidationError

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PARTS,
    ParsedInput,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.clients.parser_contract import Target, door_request
from dfo_apis.search.runtime.clients.parser_fallback import fallback_reader, read_with_gemini
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError, LLMOutputRefused
from search.engine.conjoin import VARIABLES_CLAMPED
from search.engine.entry.entity_guard import unsupported_entities
from search.engine.entry.params import ReadRecord
from search.engine.entry.parsed import refuse_unanswerable, studio_route
from search.engine.entry.part_caps import PART_CAPS, dropped_warnings
from search.engine.entry.studio_routing import RouteRecord

logger = logging.getLogger(__name__)

# Why the fallback read a query, beside the parser call's failure kinds
# (`parser_service.ParserErrorKind`): no service is configured, the parser's reading names a
# country the query does not (`entity_guard`) or the guard failed or ran out of time, or the
# parsed door refuses the parser's reading.
NO_URL = "no_url"
ENTITY_UNSUPPORTED = "entity_unsupported"
ENTITY_GUARD_ERROR = "entity_guard_error"
REFUSED = "refused"


@dataclasses.dataclass(frozen=True, slots=True)
class QueryRead:
    """A raw_text query's parsed-door request (`request`) and how it was read (`by`).
    `request` is None when the fallback's reading is one the parsed door refuses, which
    answers as a query naming no measure. `fallback_reason` says why the fallback read the
    query, None when the parser did."""

    request: ParsedInput | None
    by: ReadRecord
    fallback_reason: str | None = None


@dataclasses.dataclass
class ReaderNote:
    """The reader of a raw_text request and why the fallback read it, for its log line
    (`core.ResolveRecord.reader`). A layer-1 hit notes the reader its key names."""

    reader: str | None = None
    fallback_reason: str | None = None


def parser_reader() -> str:
    """The reader id of the parser service on `Settings.parser_service_model`."""
    return f"parser:{settings().parser_service_model}"


def fallback_reader_id() -> str:
    """The reader id of the Gemini fallback on `Settings.parser_fallback_model` and the
    contract's prompt (`parser_fallback.fallback_reader`)."""
    return f"fallback:{fallback_reader(settings().parser_fallback_model)}"


def expected_reader() -> tuple[str, str | None]:
    """The reader a query sent now would go to, with the reason when it is the fallback:
    the fallback when no service is configured or the breaker admits no call, the parser
    otherwise. Layer 1 is looked up under it (`CacheScope.lookup_raw`)."""
    if not settings().parser_service_url:
        return fallback_reader_id(), NO_URL
    if not parser_service.BREAKER.admits():
        return fallback_reader_id(), "breaker_open"
    return parser_reader(), None


def clamped(parsed: dict[str, Any]) -> tuple[dict[str, Any], tuple[Warning, ...]]:
    """`parsed`, a parsed-door request body, with its first `max_variables` parts (at most
    `PARSED_MAX_PARTS`) and each part's first qualifiers, breakdowns, purpose codes,
    entities, sources and operations up to the door's cap on each (`part_caps.PART_CAPS`),
    and a warning for each cut,
    worded as the raw-text door words its clamps: `variables_clamped` for the parts,
    `query_qualifier_dropped` naming how many of a list's entries were past the cap. A
    part's dates arrive within their cap (`parser_contract.door_dates`). A request past
    `Settings.max_entities` distinct entities (`entity_checks.check_entity_count`) still
    refuses, as the raw-text door refuses an extraction past it."""
    parts = parsed.get("parts")
    if not isinstance(parts, list):
        return parsed, ()
    warnings: list[Warning] = []
    cap = min(settings().max_variables, PARSED_MAX_PARTS)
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
    """`target` as the parsed door's request for `query` (`parser_contract.door_request`),
    clamped (`clamped`), with the clamp's warnings. Without `routing` the request's
    `analysis` is dropped, so the answer has no route. With it, `route_record` notes the
    route the analysis reads as.

    Raises:
        ValidationError: The door refuses the request's shape.
        EngineInputError: The door refuses it before any read (`refuse_unanswerable`).
    """
    body, warnings = clamped(door_request(target, query=query))
    request = ParsedInput.model_validate(body)
    refuse_unanswerable(request)
    if not routing:
        request = request.model_copy(update={"analysis": "none"})
    elif route_record is not None:
        route_record.note(request.target_kind, studio_route(request))
    return request, warnings


async def read_query(
    query: str,
    *,
    llm: SupportsLLM,
    deadline: float,
    routing: bool,
    route_record: RouteRecord | None = None,
) -> QueryRead:
    """`query`'s parsed-door request, read by the parser service or else the fallback.

    The parser call takes `Settings.parser_service_timeout_s` at most, less when `deadline`,
    the request's monotonic deadline, comes first. The fallback runs within `deadline`.
    `ReadRecord.ms` is the read's wall time, a failed parser call before the fallback included.

    A fallback reading the contract's rules refuse (`LLMOutputRefused`) or the parsed door
    refuses yields no request, and the door answers it as naming no measure.

    Raises:
        LLMInfraError: The fallback's call failed, or its answer does not fit the `Target`
            schema.
        TimeoutError: The deadline passed before the fallback answered.
    """
    t0 = time.monotonic()
    year = current_year()
    reason = NO_URL
    if settings().parser_service_url:
        try:
            reply = await parser_service.parse(
                query, year=year, ceiling_s=deadline - time.monotonic()
            )
        except parser_service.ParserUnavailable as exc:
            reason = exc.kind
        else:
            parsed = await _parser_reading(
                reply,
                query=query,
                routing=routing,
                route_record=route_record,
                t0=t0,
                deadline=deadline,
            )
            if isinstance(parsed, QueryRead):
                return parsed
            reason = parsed

    reader = fallback_reader_id()
    fallback_request: ParsedInput | None = None
    warnings: tuple[Warning, ...] = ()
    try:
        read = await await_bounded(read_with_gemini(query, year=year, llm=llm), deadline=deadline)
    except LLMOutputRefused as exc:
        usage = exc.usage
        cause = exc.__cause__
        where = _refusal(cause) if isinstance(cause, ValidationError) else "no detail"
        logger.warning("fallback reading refused by the contract (%s): %s", reader, where)
    else:
        usage = read.usage
        try:
            fallback_request, warnings = _request(
                read.target, query=query, routing=routing, route_record=route_record
            )
        except (ValidationError, EngineInputError) as exc:
            logger.warning(
                "fallback reading refused by the parsed door (%s): %s", reader, _refusal(exc)
            )
    ms = _elapsed_ms(t0)
    logger.info(
        "raw_text read by %s (parser %s): %d ms, %s",
        reader,
        reason,
        ms,
        fallback_request.target_kind if fallback_request is not None else "refused",
    )
    by = ReadRecord(reader=reader, step="fallback_read", ms=ms, warnings=warnings, usage=usage)
    return QueryRead(request=fallback_request, by=by, fallback_reason=reason)


async def _parser_reading(
    reply: parser_service.ParserReply,
    *,
    query: str,
    routing: bool,
    route_record: RouteRecord | None,
    t0: float,
    deadline: float,
) -> QueryRead | str:
    """The parser's reading `reply` of `query` as its read, or why the fallback reads the query.

    The fallback reads it when the reading names a country the query does not
    (`ENTITY_UNSUPPORTED`, `entity_guard.unsupported_entities`), when the guard fails or runs
    past its budget or `deadline` (`ENTITY_GUARD_ERROR`), or when the parsed door refuses the
    reading (`REFUSED`)."""
    try:
        unsupported = await unsupported_entities(reply.target, query, deadline=deadline)
    except Exception as exc:
        # The guard only vets the parser's reading; when it cannot, the fallback reads.
        logger.warning("entity guard failed (%s), so the fallback reads", type(exc).__name__)
        return ENTITY_GUARD_ERROR
    if unsupported:
        logger.info("parser reading names places the query does not: %s", ", ".join(unsupported))
        return ENTITY_UNSUPPORTED
    try:
        request, warnings = _request(
            reply.target, query=query, routing=routing, route_record=route_record
        )
    except (ValidationError, EngineInputError) as exc:
        logger.info("parser reading refused by the parsed door: %s", _refusal(exc))
        return REFUSED
    ms = _elapsed_ms(t0)
    reader = parser_reader()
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


def _refusal(exc: ValidationError | EngineInputError) -> str:
    """Where and how the parsed door refused a reading: each validation error's location
    and type, or the refusal's code and pointer. Error messages quote the input, the user's
    words, so they stay out of logs."""
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(step) for step in error['loc'])}: {error['type']}"
            for error in exc.errors()
        )
    return f"{exc.code or 'request_invalid'} at {exc.pointer or '/input'}"


def _elapsed_ms(t0: float) -> int:
    return round((time.monotonic() - t0) * 1000)
