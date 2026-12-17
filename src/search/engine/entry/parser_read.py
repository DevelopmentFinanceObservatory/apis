"""Read a raw_text query with the fine-tuned parser service, for the parsed door.

`read_with_parser` asks the service (`clients.parser_service.parse`) for the parsed-door
request a query reads as. It returns None whenever the Gemini extraction should read the
query instead: no service is configured (`Settings.parser_service_url`), the call fails or
times out, the service answers 422, its request does not validate as a `ParsedInput`, or
the parsed door would refuse it before any read (`parsed.refuse_unanswerable`), reported as
"parser refused".
Each query with a service configured logs one line naming the path that read it.
"""

from __future__ import annotations

import dataclasses
import logging
import time

from pydantic import ValidationError

from dfo_apis.search.models.doors.request import ParsedInput
from dfo_apis.search.reading.model_reads.studio_router import RouteRecord, StudioRouting
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from search.engine.entry.parsed import refuse_unanswerable, studio_route

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class ParserRead:
    """A query's parsed-door request (`request`) and the wall time of the call that read
    it, in milliseconds (`ms`)."""

    request: ParsedInput
    ms: int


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
    try:
        request = ParsedInput.model_validate(reply.parsed)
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
    return ParserRead(request=request, ms=ms)
