"""Read a raw_text query into the parsed door's request: `read_query`.

The parser service reads the query, its country and region names written in English
(`entity_guard.with_english_names`), into the parser contract's `Target`
(`clients.parser_service.parse`). When it cannot, Gemini reads it on the same contract
(`clients.parser_fallback.read_with_gemini`): no service is configured
(`Settings.parser_service_url`), the breaker is open, the call times out or the request's
deadline cuts it, it fails to connect, gets a 5xx, a 429, a 422, a body it cannot read or a
reply from another model, its reading names a country or region the query does not
(`entity_guard.unsupported_entities`), its reading has no place though the query has one
(`entity_guard.drops_every_place`), or its reading is one the parsed door refuses before any read (`parsed.refuse_unanswerable`). Either reading reaches the parsed door through `parser_contract.to_parsed`, so both take one path from there.

Each reading names its reader (`ReadRecord.reader`): ``parser:<model>`` for the service on
`Settings.parser_service_model`, ``fallback:<model>@<prompt digest>`` for Gemini on
`Settings.parser_fallback_model`. A misreading by the service that stands in for a failed
fallback (`_standing_in`) adds ``:misread`` to the service's, so that the response cache, which
keys on the reader, does not keep it as the service's own. Each query logs one line
naming the reader and, for a fallback, the reason the parser did not read it. A reading the door
refuses logs where and how it failed (`_refusal`), never the values in it, which are the
user's words. A reading with more
parts, or a part with more entries in a capped list, than a request admits keeps the first
ones and warns, as the raw-text door clamps its extraction (`clamped`).
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PARTS,
    ParsedInput,
    ParsedPart,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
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
    EngineInputError,
    LLMInfraError,
    LLMOutputInvalid,
    QuestionUnread,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.conjoin import VARIABLES_CLAMPED
from search.engine.entry.clause_places import (
    asked_places,
    lost_places,
    merges_clauses,
    misreads_clauses,
)
from search.engine.entry.currency_words import with_written_currencies
from search.engine.entry.entity_guard import (
    drops_every_place,
    unsupported_entities,
    with_english_names,
)
from search.engine.entry.invented_years import without_invented_years
from search.engine.entry.params import ReadRecord
from search.engine.entry.parsed import refuse_unanswerable, studio_route
from search.engine.entry.parsed_fields import measure_left_out
from search.engine.entry.parser_parts import claimed_words
from search.engine.entry.part_caps import PART_CAPS, dropped_warnings
from search.engine.entry.sector_words import with_compared_apart, with_written_codes
from search.engine.entry.studio_routing import RouteRecord
from search.engine.region.state import qualifier_dropped_warning

logger = logging.getLogger(__name__)

# Why the fallback read a query, beside the parser call's failure kinds
# (`parser_service.ParserErrorKind`). No service is configured, the parser's reading names a
# country or region the query does not or has no place though the query has one (`entity_guard`),
# its parts leave out a place or are not the query's clauses (`clause_places`), or the parsed door
# refuses the parser's reading.
NO_URL = "no_url"
ENTITY_UNSUPPORTED = "entity_unsupported"
ENTITY_DROPPED = "entity_dropped"
CLAUSES_MISREAD = "clauses_misread"
REFUSED = "refused"


class MeasureLeftOut(Exception):
    """A reading asks for `measure`, which the question leaves out
    (`parsed_fields.measure_left_out`)."""

    def __init__(self, measure: str) -> None:
        super().__init__(measure)
        self.measure = measure


@dataclasses.dataclass(frozen=True, slots=True)
class QueryRead:
    """A raw_text query's parsed-door request (`request`) and how it was read (`by`).
    `request` is None when the fallback's reading is one the parsed door refuses, which
    answers as a query naming no measure. `fallback_reason` says why the fallback was asked to
    read the query, None when it was not."""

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


def _most_parts() -> int:
    """The parts one request may have."""
    return min(settings().max_variables, PARSED_MAX_PARTS)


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
    cap = _most_parts()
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
    clamped (`clamped`), with the clamp's warnings, without the years `query` does not give
    (`invented_years.without_invented_years`), with the purpose codes that `query` writes and
    `target` leaves out (`sector_words.with_written_codes`), a part for each of the sectors that
    `query` compares (`sector_words.with_compared_apart`), and the currencies that `query` names
    (`currency_words.with_written_currencies`), with a warning for each no part takes. Without
    `routing` the request's `analysis` is dropped, so the answer has no route. With it,
    `route_record` notes the route the analysis reads as.

    Raises:
        MeasureLeftOut: `query` leaves out what a part measures, which no correction mends.
        ValidationError: The door refuses the request's shape.
        EngineInputError: The door refuses it before any read (`refuse_unanswerable`).
    """
    for part in target.parts if target.kind == "resolution" else ():
        if part.measure and measure_left_out(part.measure, part.qualifiers, query=query):
            raise MeasureLeftOut(part.measure)
    body, warnings = clamped(door_request(target, query=query))
    request = ParsedInput.model_validate(body)
    warnings = (*warnings, *map(qualifier_dropped_warning, target.unread))
    parts = without_invented_years(request.parts, query=query)
    parts = with_written_codes(
        parts,
        query=query,
        claimed=[claimed_words([part], entities=False) for part in parts],
        index=get_index(),
    )
    parts = with_compared_apart(parts, query=query, most=_most_parts(), index=get_index())
    parts, unread_currencies = with_written_currencies(parts, query=query)
    warnings = (*warnings, *map(qualifier_dropped_warning, unread_currencies))
    request = request.model_copy(update={"parts": parts})
    refuse_unanswerable(request)
    if not routing:
        request = request.model_copy(update={"analysis": "none"})
    elif route_record is not None:
        route_record.note(request.target_kind, studio_route(request))
    return request, warnings


def misreading(request: ParsedInput, *, query: str) -> str | None:
    """Why the fallback reads `query` in place of `request`, the parser's reading of it: a place
    of the query is in no part (`ENTITY_DROPPED`, `clause_places.lost_places`), or the parts are
    not its clauses (`CLAUSES_MISREAD`, `clause_places.misreads_clauses`). None when `request`
    stands."""
    if request.target_kind != "resolution":
        return None
    if lost_places(request.parts, query=query):
        return ENTITY_DROPPED
    if misreads_clauses(request.parts, query=query, index=get_index()):
        return CLAUSES_MISREAD
    return None


def _misreading_warnings(parts: Sequence[ParsedPart], *, query: str) -> list[Warning]:
    """What the fallback's `parts` of `query` leave wrong, which no other reader corrects: a
    warning for each place the query asks for that they lack, or one that they merge its clauses
    (`clause_places.merges_clauses`). A name in a longer one ("Bank of Uganda") asks for no
    place (`clause_places.asked_places`). A sector they lack is stated with the codes
    (`sector_words.with_sector_words`)."""
    asked = asked_places(query, parts, index=get_index())
    lost = [place for place in lost_places(parts, query=query) if place in asked]
    names = dict.fromkeys(query[place.start : place.end] for place in lost)
    if names:
        return [qualifier_dropped_warning(name) for name in names]
    if not merges_clauses(parts, query=query, index=get_index()):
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

    The parser call takes `Settings.parser_service_timeout_s` at most, less when `deadline`,
    the request's monotonic deadline, comes first. The fallback runs within `deadline`.
    `ReadRecord.ms` is the read's wall time, a failed parser call before the fallback included.

    A fallback reading the parsed door refuses yields no request, and the door answers it as
    naming no measure. One that does not fit the contract is asked for once more
    (`_read_again`). Where the parser gave a misreading, that one is served in place of a
    fallback reading that failed or is refused, with warnings for what it leaves wrong
    (`_parser_reading`).

    Raises:
        EngineInputError: The fallback measures what `query` leaves out, and the parser gave no
            misreading.
        LLMInfraError: The fallback's call failed, and the parser gave no misreading.
        QuestionUnread: Neither of the fallback's two readings fits the contract, or it gave none
            and no warning states what the parser's misreading leaves wrong, or no time is left.
        TimeoutError: The deadline passed before the fallback answered, and the parser gave no
            misreading.
    """
    t0 = time.monotonic()
    year = current_year()
    reason = NO_URL
    misread: QueryRead | None = None
    if settings().parser_service_url:
        try:
            reply = await parser_service.parse(
                with_english_names(query), year=year, ceiling_s=deadline - time.monotonic()
            )
        except parser_service.ParserUnavailable as exc:
            reason = exc.kind
        else:
            parsed = _parser_reading(
                reply,
                query=query,
                routing=routing,
                route_record=route_record,
                t0=t0,
            )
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
            read = await _read_again(query, year=year, llm=llm, deadline=deadline, spent=exc.usage)
    except (LLMInfraError, QuestionUnread, TimeoutError) as exc:
        if misread is None:
            raise
        logger.warning("fallback gave no reading (%s): %s", reader, type(exc).__name__)
        return _standing_in(misread, t0=t0, deadline=deadline)
    try:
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
    return QueryRead(request=fallback_request, by=by, fallback_reason=reason)


def _standing_in(
    misread: QueryRead, *, t0: float, deadline: float, usage: dict | None = None
) -> QueryRead:
    """The parser's `misread` (`_parser_reading`) as the read of a query the fallback did not
    read, with the tokens (`usage`) the fallback spent.

    Raises:
        QuestionUnread: `misread` has no request, or `deadline` has passed.
    """
    if misread.request is None or time.monotonic() >= deadline:
        raise QuestionUnread
    by = dataclasses.replace(misread.by, ms=_elapsed_ms(t0), usage=usage)
    logger.info("raw_text read by %s: %d ms", by.reader, by.ms)
    return dataclasses.replace(misread, by=by)


async def _read_again(
    query: str, *, year: int, llm: SupportsLLM, deadline: float, spent: dict | None
) -> FallbackRead:
    """The fallback's second reading of `query`, sampled under another seed, within `deadline`.
    Its usage has the tokens `spent` on the first.

    Raises:
        QuestionUnread: The second reading does not fit the contract either, or the deadline
            passed before it came.
        LLMInfraError: The call failed.
    """
    try:
        read = await await_bounded(
            read_with_gemini(query, year=year, llm=reseeded(llm)), deadline=deadline
        )
    except LLMOutputInvalid as exc:
        _log_invalid(exc, reader=fallback_reader_id())
        raise QuestionUnread from exc
    except TimeoutError as exc:
        raise QuestionUnread from exc
    first, second = spent or {}, read.usage or {}
    usage = {key: first.get(key, 0) + second.get(key, 0) for key in {**first, **second}}
    return dataclasses.replace(read, usage=usage or None)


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
    """The parser's reading `reply` of `query` as its read, or why the fallback reads the query.

    The fallback reads it when the reading names a country or region the query does not
    (`ENTITY_UNSUPPORTED`, `entity_guard.unsupported_entities`), when it has no place though the
    query has one (`ENTITY_DROPPED`, `entity_guard.drops_every_place`) or when the parsed
    door refuses the reading (`REFUSED`). It also does when the reading's request is a misreading
    (`misreading`), whose read has the `fallback_reason`, the warnings for what it leaves wrong
    (`_misreading_warnings`), and no request where there are none."""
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
    """Where and how the parsed door refused a reading: each validation error's location
    and type, the refusal's code and pointer, or that it asks for what the question leaves out.
    Error messages quote the input, the user's words, so they stay out of logs."""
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
