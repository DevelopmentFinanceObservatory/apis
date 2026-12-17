"""Read a raw_text query with the fine-tuned parser service, for the parsed door.

`read_with_parser` asks the service (`clients.parser_service.parse`) for the parsed-door
request a query reads as. It returns None whenever the Gemini extraction should read the
query instead: no service is configured (`Settings.parser_service_url`), the call fails or
times out, the service answers 422, its request does not validate as a `ParsedInput`, or
the parsed door would refuse it before any read (`parsed.refuse_unanswerable`), reported as
"parser refused". A reading with more parts, or a part with more entries in a capped list,
than a request admits keeps the first ones and warns, as the raw-text door clamps its
extraction (`clamped`).
Each query with a service configured logs one line naming the path that read it.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any

from pydantic import ValidationError

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PART_BREAKDOWNS,
    PARSED_MAX_PART_ENTITIES,
    PARSED_MAX_PART_OPERATIONS,
    PARSED_MAX_PART_QUALIFIERS,
    PARSED_MAX_PART_SOURCES,
    PARSED_MAX_PARTS,
    ParsedInput,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.reading.model_reads.studio_router import RouteRecord, StudioRouting
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from search.engine.conjoin import VARIABLES_CLAMPED
from search.engine.entry.parsed import refuse_unanswerable, studio_route

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class ParserRead:
    """A query's parsed-door request (`request`), the wall time of the call that read it,
    in milliseconds (`ms`), and the warnings of what the request left out (`clamped`)."""

    request: ParsedInput
    ms: int
    warnings: tuple[Warning, ...] = ()


# Each list a part caps, with its cap and the words its warning counts one and several by.
_PART_CAPS: tuple[tuple[str, int, str, str], ...] = (
    ("qualifiers", PARSED_MAX_PART_QUALIFIERS, "unsupported qualifier", "unsupported qualifiers"),
    ("breakdowns", PARSED_MAX_PART_BREAKDOWNS, "breakdown", "breakdowns"),
    ("entities", PARSED_MAX_PART_ENTITIES, "entity", "entities"),
    ("sources", PARSED_MAX_PART_SOURCES, "source", "sources"),
    ("operations", PARSED_MAX_PART_OPERATIONS, "operation", "operations"),
)


def clamped(parsed: dict[str, Any]) -> tuple[dict[str, Any], tuple[Warning, ...]]:
    """`parsed`, a parsed-door request body, with its first `max_variables` parts (at most
    `PARSED_MAX_PARTS`) and each part's first qualifiers, breakdowns, entities, sources and
    operations up to the door's cap on each (`_PART_CAPS`), and a warning for each cut,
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
    overflow = dict.fromkeys((field for field, *_ in _PART_CAPS), 0)
    kept: list[Any] = []
    for part in parts:
        if isinstance(part, dict):
            for field, part_cap, _, _ in _PART_CAPS:
                entries = part.get(field)
                if isinstance(entries, list) and len(entries) > part_cap:
                    overflow[field] += len(entries) - part_cap
                    part = {**part, field: entries[:part_cap]}
        kept.append(part)
    for field, _, one, several in _PART_CAPS:
        if count := overflow[field]:
            warnings.append(
                Warning(
                    code=QUERY_QUALIFIER_DROPPED,
                    severity="degraded",
                    message=(
                        f"{count} additional {one if count == 1 else several} "
                        f"{'was' if count == 1 else 'were'} not applied."
                    ),
                )
            )
    if not warnings:
        return parsed, ()
    return {**parsed, "parts": kept}, tuple(warnings)


async def read_with_parser(
    query: str,
    *,
    deadline: float,
    routing: StudioRouting | None,
    route_record: RouteRecord | None = None,
) -> ParserRead | None:
    """`query`'s parsed-door request from the parser service, or None for the Gemini
    extraction to read it.

    The call takes `Settings.parser_service_timeout_s` at most, less when `deadline`, the
    request's monotonic deadline, comes first. Without `routing` (`EntryParams.studio_routing`)
    the request's `analysis` is dropped, so the answer carries no route, as a raw_text
    request that does not ask for routing carries none. With it, `route_record` notes the
    route the analysis reads as (`parsed.studio_route`).
    """
    if not settings().parser_service_url:
        return None
    t0 = time.monotonic()
    try:
        reply = await parser_service.parse(
            query, year=current_year(), ceiling_s=deadline - time.monotonic()
        )
    except parser_service.ParserUnavailable as exc:
        logger.warning("raw_text read by gemini: %s", exc)
        return None
    ms = round((time.monotonic() - t0) * 1000)
    body, warnings = clamped(reply.parsed)
    try:
        request = ParsedInput.model_validate(body)
    except ValidationError as exc:
        logger.warning(
            "raw_text read by gemini: parser refused by the parsed door (%d validation errors)",
            exc.error_count(),
        )
        return None
    try:
        refuse_unanswerable(request)
    except EngineInputError as exc:
        logger.warning("raw_text read by gemini: parser refused by the parsed door (%s)", exc)
        return None
    if routing is None:
        request = request.model_copy(update={"analysis": "none"})
    elif route_record is not None:
        route = studio_route(request)
        route_record.decision = route.mode if route is not None else "none"
        route_record.extract_kind = request.target_kind
    logger.info(
        "raw_text read by parser: %s model, %d ms (service %.0f ms), %s",
        reply.route,
        ms,
        reply.service_ms,
        request.target_kind,
    )
    return ParserRead(request=request, ms=ms, warnings=warnings)
