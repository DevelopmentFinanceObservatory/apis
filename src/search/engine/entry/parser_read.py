"""Read a raw_text query into the parsed door's request: `read_query`.

The parser service reads the query into the parser contract's `Target`
(`clients.parser_service.parse`). When it cannot, Gemini reads it on the same contract
(`clients.parser_fallback.read_with_gemini`): no service is configured
(`Settings.parser_service_url`), the breaker is open, the call times out, fails to connect,
gets a 5xx, a 422 or a reply from another model, or its reading is one the parsed door
refuses before any read (`parsed.refuse_unanswerable`). Either reading reaches the parsed
door through `parser_contract.to_parsed`, so both take one path from there.

Each reading names its reader (`ReadRecord.reader`): ``parser:<model>`` for the service on
`Settings.parser_service_model`, ``fallback:<model>@<prompt digest>`` for Gemini on
`Settings.parser_fallback_model`. The response cache keys on it, and each query logs one line
naming it and, for a fallback, the reason the parser did not read it. A reading with more
parts, or a part with more qualifiers, than a request admits keeps the first ones and warns,
as the raw-text door clamps its extraction (`clamped`).
"""

from __future__ import annotations

import dataclasses
import logging
import time

from pydantic import ValidationError

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PART_QUALIFIERS,
    PARSED_MAX_PARTS,
    ParsedInput,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.reading.model_reads.studio_router import RouteRecord, StudioRouting
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.clients.parser_contract import Target, to_parsed
from dfo_apis.search.runtime.clients.parser_fallback import fallback_reader, read_with_gemini
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from search.engine.conjoin import VARIABLES_CLAMPED
from search.engine.entry.params import ReadRecord
from search.engine.entry.parsed import refuse_unanswerable, studio_route

logger = logging.getLogger(__name__)

# Why the fallback read a query, beside the parser call's failure kinds
# (`parser_service.ParserErrorKind`): no service is configured, or the parsed door refuses
# the parser's reading.
NO_URL = "no_url"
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
    """The reader a query asked now would go to, with the reason when it is the fallback:
    the fallback when no service is configured or the breaker admits no call, the parser
    otherwise. Layer 1 is looked up under it (`CacheScope.lookup_raw`)."""
    if not settings().parser_service_url:
        return fallback_reader_id(), NO_URL
    if not parser_service.BREAKER.admits():
        return fallback_reader_id(), "breaker_open"
    return parser_reader(), None


def clamped(target: Target) -> tuple[Target, tuple[Warning, ...]]:
    """`target` with its first `max_variables` parts (at most `PARSED_MAX_PARTS`) and each
    part's first `PARSED_MAX_PART_QUALIFIERS` qualifiers, and a warning for each cut, worded
    as the raw-text door words its clamps: `variables_clamped` for the parts,
    `query_qualifier_dropped` for the qualifiers past the cap."""
    warnings: list[Warning] = []
    parts = target.parts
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
    overflow = sum(max(0, len(part.qualifiers) - PARSED_MAX_PART_QUALIFIERS) for part in parts)
    if overflow:
        parts = [
            part.model_copy(update={"qualifiers": part.qualifiers[:PARSED_MAX_PART_QUALIFIERS]})
            for part in parts
        ]
        warnings.append(
            Warning(
                code=QUERY_QUALIFIER_DROPPED,
                severity="degraded",
                message=(
                    f"{overflow} additional unsupported qualifier"
                    f"{'s were' if overflow != 1 else ' was'} not applied."
                ),
            )
        )
    if not warnings:
        return target, ()
    return target.model_copy(update={"parts": parts}), tuple(warnings)


def _request(
    target: Target,
    *,
    query: str,
    routing: StudioRouting | None,
    route_record: RouteRecord | None,
) -> tuple[ParsedInput, tuple[Warning, ...]]:
    """`target` as the parsed door's request for `query`, clamped (`clamped`), with the
    clamp's warnings. Without `routing` the request's `analysis` is dropped, so the answer
    carries no route. With it, `route_record` notes the route the analysis reads as.

    Raises:
        ValidationError: The door refuses the request's shape.
        EngineInputError: The door refuses it before any read (`refuse_unanswerable`).
    """
    target, warnings = clamped(target)
    request = to_parsed(target, query=query)
    refuse_unanswerable(request)
    if routing is None:
        request = request.model_copy(update={"analysis": "none"})
    elif route_record is not None:
        route = studio_route(request)
        route_record.decision = route.mode if route is not None else "none"
        route_record.extract_kind = request.target_kind
    return request, warnings


async def read_query(
    query: str,
    *,
    llm: SupportsLLM,
    deadline: float,
    routing: StudioRouting | None,
    route_record: RouteRecord | None = None,
) -> QueryRead:
    """`query`'s parsed-door request, read by the parser service or else the fallback.

    The parser call takes `Settings.parser_service_timeout_s` at most, less when `deadline`,
    the request's monotonic deadline, comes first. The fallback runs within `deadline`.
    `ReadRecord.ms` is the read's wall time, a failed parser call before the fallback included.

    Raises:
        LLMInfraError: The fallback's call failed, or its answer is not a valid `Target`.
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
            try:
                request, warnings = _request(
                    reply.target, query=query, routing=routing, route_record=route_record
                )
            except (ValidationError, EngineInputError) as exc:
                reason = REFUSED
                logger.info("parser reading refused by the parsed door: %s", exc)
            else:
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

    read = await await_bounded(read_with_gemini(query, year=year, llm=llm), deadline=deadline)
    reader = f"fallback:{read.reader}"
    fallback_request: ParsedInput | None
    try:
        fallback_request, warnings = _request(
            read.target, query=query, routing=routing, route_record=route_record
        )
    except (ValidationError, EngineInputError) as exc:
        fallback_request, warnings = None, ()
        logger.warning("fallback reading refused by the parsed door: %s", exc)
    ms = _elapsed_ms(t0)
    logger.info(
        "raw_text read by %s (parser %s): %d ms, %s",
        reader,
        reason,
        ms,
        fallback_request.target_kind if fallback_request is not None else "refused",
    )
    by = ReadRecord(reader=reader, step="fallback_read", ms=ms, warnings=warnings, usage=read.usage)
    return QueryRead(request=fallback_request, by=by, fallback_reason=reason)


def _elapsed_ms(t0: float) -> int:
    return round((time.monotonic() - t0) * 1000)
