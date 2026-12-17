from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from typing import Annotated, NamedTuple

from fastapi import Body, Request
from fastapi.responses import Response
from pydantic import ValidationError

from dfo_apis.search.models.doors.openapi_examples import STATED_SCOPE_BODY
from dfo_apis.search.models.doors.schema import schema_payload
from dfo_apis.search.models.doors.stated_scope_door import (
    StatedScopeEntry,
    StatedScopeReading,
    StatedScopeRequest,
    StatedScopeResponse,
)
from dfo_apis.search.models.spec.scope import TextOrigin
from dfo_apis.search.reading.matches.stated_scope import read_stated_scope
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.resolve.parts.sources.mint import warm_target_rows
from dfo_apis.search.resolve.records.events import ErrorEvent
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogueService,
    bound_conversion_catalogue,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import EngineInfraError, EngineInputError
from dfo_apis.search.service.codes import CODE_CATALOG
from dfo_apis.search.service.surface.capabilities import build_capabilities
from dfo_apis.search.service.surface.deps import SearchDepsDep, SearchDocuments
from dfo_data_tools.datacommons.graph.read_policy import interactive_graph_reads
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, bound_served_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index_read
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
    release_catalogue_service,
)
from dfo_data_tools.materialise.facets.candidates import (
    VariableBreadthReader,
    bound_variable_breadth,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.web.static_response import FrozenJSON, freeze_public_json
from dfo_data_tools.platform.wire.caller import USER_KEY_PREFIX, current_delivery_identity
from dfo_data_tools.platform.wire.health import HealthResponse, health_response
from dfo_data_tools.platform.wire.problem import Envelope, ProblemSpec
from dfo_data_tools.release.serving.service import (
    Release,
    ReleaseService,
    get_release_service,
    release_release_service,
)

logger = logging.getLogger(__name__)


# The SSE path uses this envelope for the same catalogue and capability version as JSON.
_ENVELOPE = Envelope(catalogue=CODE_CATALOG, capability_version=settings().capability_version)


# Set to "1" on a buffered resolve whose answer stands on less than a later request may read
# (`DoneEvent.degraded_leg`): a lost read, an unsettled scope, an unevaluated alternate, a
# swallowed leg error, or the reads an abandoned reading included.
DEGRADED_LEG_HEADER = "X-Search-Degraded-Leg"


# Static fallback used when refusal classification or envelope rendering fails.
_FALLBACK_ERROR_TITLE = "Internal Server Error"


_FALLBACK_ERROR_DETAIL = "An unexpected error occurred."


def _accepts_sse(request: Request) -> bool:
    """Return true only for an explicit `text/event-stream` token with `q>0`. Wildcards,
    missing headers, and `q=0` select buffered JSON.
    """
    raw = request.headers.get("accept")
    if not raw:
        return False
    for part in raw.split(","):
        token, _, params = part.strip().partition(";")
        media = token.strip().lower()
        if media != "text/event-stream":
            continue
        q = 1.0
        for p in params.split(";"):
            k, _, val = p.strip().partition("=")
            if k.strip().lower() == "q":
                try:
                    q = float(val)
                except ValueError:
                    q = 0.0
        if q > 0:
            return True
    return False


def _api_key_caller() -> bool:
    """Whether the request in flight was made with an API key, that is by a vouched `user:`
    caller. The website names the account key only after it has checked the key
    (`dfo_data_tools.platform.wire.caller`)."""
    identity = current_delivery_identity()
    return (
        identity.caller_source == "vouched"
        and identity.caller is not None
        and identity.caller.startswith(USER_KEY_PREFIX)
    )


def _catch_all_problem() -> dict[str, object]:
    """The catch-all problem body, from constants, with no catalogue lookup to fail."""
    return {
        "type": f"/codes/{refusal.UNHANDLED_DEFAULT.code}",
        "title": _FALLBACK_ERROR_TITLE,
        "status": refusal.UNHANDLED_DEFAULT.status,
        "detail": _FALLBACK_ERROR_DETAIL,
        "code": refusal.UNHANDLED_DEFAULT.code,
        "trace_id": get_trace_id(),
        "capability_version": _ENVELOPE.capability_version,
        "retryable": refusal.UNHANDLED_DEFAULT.retryable,
    }


def _error_event(
    exc: BaseException, *, classify: Callable[[BaseException], ProblemSpec]
) -> ErrorEvent:
    """The problem the route serves for `exc`, on either transport, and the only reading of
    it: the envelope validates its code against the registry, and a code it refuses or a
    classification that fails serves the catch-all, as the platform's exception handler does.
    The event includes only the client detail."""
    try:
        return ErrorEvent(**_ENVELOPE.problem(classify(exc)).model_dump())
    except Exception as classify_exc:
        logger.error(
            "classifying %s for its problem body failed: %s",
            type(exc).__name__,
            classify_exc,
            exc_info=classify_exc,
        )
        return ErrorEvent.model_validate(_catch_all_problem())


class _Frame(NamedTuple):
    """One frame of the SSE merge queue, and whether it ends the stream."""

    text: str
    last: bool = False


_PING = _Frame(": ping\n\n")


def _schema_payload_response_schema() -> dict:
    """Derive the OpenAPI body schema from `schema_payload`, keeping property types aligned
    with the returned document.
    """
    document = schema_payload()
    properties: dict[str, object] = {}
    for key, value in document.items():
        if isinstance(value, dict):
            properties[key] = {"type": "object", "description": f"JSON Schema for {key}"}
        elif isinstance(value, bool):
            properties[key] = {"type": "boolean", "const": value}
        elif isinstance(value, int):
            properties[key] = {"type": "integer", "const": value}
        elif isinstance(value, str):
            properties[key] = {"type": "string"}
        else:
            raise TypeError(
                f"schema document key {key!r} holds an unsupported value kind for the "
                f"OpenAPI response schema: {type(value)!r}"
            )
    return {
        "type": "object",
        "required": list(document),
        "properties": properties,
    }


def search_documents() -> SearchDocuments:
    """Freeze the public schema, and the capability document of the index `get_index()` returns. Build
    errors propagate."""

    @per_index_read
    def capabilities(index: CodeIndex) -> FrozenJSON:
        return freeze_public_json(build_capabilities(index).model_dump(mode="json"), max_age=300)

    capabilities(get_index())
    return SearchDocuments(
        schema=freeze_public_json(schema_payload(), max_age=300), capabilities=capabilities
    )


_RESOLVE_RESPONSES: dict[int | str, dict[str, object]] = {
    200: {
        "description": (
            "A buffered ResolveResponse JSON document or, with "
            "Accept: text/event-stream, progressive Server-Sent Events. "
            "Successful streams emit a complete response event and end with "
            "done; pipeline failures end with error and emit neither response "
            "nor done."
        ),
        "content": {
            "text/event-stream": {
                "schema": {
                    "type": "string",
                    "format": "event-stream",
                    "description": (
                        "Progressive Server-Sent Events frames. On successful streams, "
                        "the response event contains the complete ResolveResponse body."
                    ),
                }
            }
        },
    }
}


def read_stated_scopes(
    body: Annotated[StatedScopeRequest, Body(openapi_examples=STATED_SCOPE_BODY)],
) -> StatedScopeResponse:
    """The scope each posted text states, in order: the entries the raw-text door would read
    from it, whether it asks for a total, and every provider option it names
    (`stated_scope.read_stated_scope`). A client confirms which provider options a text
    states, as a user message or as a requirement's measure. Each text is read normalised, as
    a part's scope is (`part_scope_intakes`), and origin offsets index the normalised text.
    A plain `def`, so the regex reads run in FastAPI's threadpool, off the event loop."""
    limit = settings().max_query_chars
    for i, text in enumerate(body.texts):
        if len(text) > limit:
            raise EngineInputError(
                f"A text exceeds this deployment's {limit}-character limit.",
                code="request_invalid",
                pointer=f"/texts/{i}",
            )
    readings = []
    for i, text in enumerate(body.texts):
        try:
            stated = read_stated_scope(normalise_query(text))
        except ValidationError as error:
            # A scope phrase longer than an origin can quote (one unbroken word beside a cue).
            raise EngineInputError(
                "A text names a scope phrase too long to quote.",
                code="request_invalid",
                pointer=f"/texts/{i}",
            ) from error
        readings.append(
            StatedScopeReading(
                entries=[
                    StatedScopeEntry(axis=e.axis, option_id=e.option_id, origin=e.origin)
                    for e in stated.entries
                    if isinstance(e.origin, TextOrigin)
                ],
                total=stated.total,
                mentions=list(stated.mentions),
                sums_providers=stated.sums_providers,
                named_years=list(stated.named_years),
                projection=stated.projection,
            )
        )
    return StatedScopeResponse(readings=readings)


async def get_health() -> HealthResponse:
    return health_response(capability_version=settings().capability_version)


async def get_json_schema(request: Request, deps: SearchDepsDep) -> Response:
    return deps.documents.schema.respond(request)


async def get_capabilities(request: Request, deps: SearchDepsDep) -> Response:
    # Deployment configuration can change capabilities without changing the contract schema.
    return deps.documents.capabilities(get_index()).respond(request)


class SearchCatalogueUnavailable(EngineInfraError):
    """Retryable 503 `service_unavailable` when no search catalogue build is loaded."""


# The job publishes at most every 15 minutes, so a client may reuse a body for five.
_CATALOGUE_CACHE_CONTROL = "public, max-age=300"


def _logged(message: str, release: Callable[..., object], *args: object) -> None:
    release(*args)
    logger.info(message)


def _register(
    registrations: ExitStack,
    generation: GenerationProvider,
    name: str,
    *,
    stats: Callable[[], Mapping[str, int]],
    clear: Callable[[], None],
) -> None:
    registrations.callback(generation.register(name, stats=stats, clear=clear).close)


def _note_breadth_fallback() -> None:
    """Note a tie the whole-variable breadth would have decided, left to the unit's name
    because the breadth was not read, so the resolution's region is marked degraded and its
    answer is not cached (`dfo_data_tools.materialise.facets.candidates.bound_variable_breadth`'s `on_fallback`)."""
    note_degraded_read("whole-variable breadth")


_CONVERSION_CATALOGUE_LOAD_S = 120.0
"""The bound on one conversion catalogue load's graph and SDMX reads."""


_CONVERSION_CATALOGUE_STARTUP_WAIT_S = 15.0
"""How long startup waits for the first conversion catalogue load to end: about eight times
a cold load's 1.9 s, so a slow upstream delays boot by 15 s at most. When the load fails or
outlasts the wait, the app serves, its currency answers warn `unit_conversion_unavailable`,
and the load goes on, retried, in the background."""


@contextmanager
def _request_scope(
    catalogue: CatalogueService,
    release: ReleaseService,
    conversion_catalogue: ConversionCatalogueService | None,
    variable_breadth: VariableBreadthReader | None,
) -> Generator[None]:
    """Bind the origin catalogue's and the conversion catalogue's loaded snapshots, the
    served graph release, and the process's whole-variable breadth reader, for one request."""
    conversion = conversion_catalogue.snapshot() if conversion_catalogue is not None else None
    with (
        bound_catalogue(catalogue.snapshot()),
        bound_served_release(release),
        bound_conversion_catalogue(conversion),
        interactive_graph_reads(),
        # Search stores no election, so a tie an unread breadth would have decided falls
        # back to the unit's name and marks the answer degraded.
        bound_variable_breadth(
            variable_breadth, refuse_unread=False, on_fallback=_note_breadth_fallback
        ),
    ):
        yield


def _warm_sources(release: Release) -> None:
    """Build the rows `release`'s sources mint from (`sources.mint.warm_target_rows`) before
    the release serves, so its first request mints from memory. A failure is logged and the
    release still serves: each mint then builds the rows it reads."""
    try:
        with bound_release(release):
            warm_target_rows(release.views.code_index)
    except Exception:
        logger.exception("the sources of release %s were not warmed", release.release_id)


def _require_jev_key() -> None:
    """Refuse to serve when `Settings.binder` is ``jev`` or ``shadow`` and no TypeSafe key
    is set, since every call routed to Jev would then fall back to Gemini."""
    config = settings()
    if config.binder in ("jev", "shadow") and not config.jev_api_key.get_secret_value():
        raise RuntimeError(f"SEARCH_BINDER={config.binder} needs TYPESAFE_API_KEY; it is unset")


def _load_catalogue_and_release() -> tuple[CatalogueService, ReleaseService]:
    """The origin catalogue and graph release services, the release loading on a daemon thread
    under the caller's context while the catalogue loads on this one, since each first load
    downloads its artefact.

    A failing or interrupted catalogue load raises at once and abandons the release load, which process
    exit does not wait for. When an abandoned load finishes, it gives back the release service
    it acquired, or logs its error as `search_startup_stage_failed`. A failing release
    load raises its error once the catalogue has loaded and gives back the catalogue service."""
    release: Future[ReleaseService] = Future()
    context = contextvars.copy_context()

    def load_release() -> None:
        release.set_running_or_notify_cancel()
        try:
            loaded = context.run(lambda: _timed_load("graph_release", get_release_service))
            release.set_result(loaded)
        except BaseException as exc:
            release.set_exception(exc)

    threading.Thread(target=load_release, name="graph-release-load", daemon=True).start()
    try:
        catalogue = _timed_load("origin_catalogue", get_catalogue_service)
    except BaseException:
        # An interrupt abandons the load too, so a process that retries startup has no
        # second release lease.
        release.add_done_callback(_abandon_release_load)
        raise
    try:
        return catalogue, release.result()
    except BaseException:
        release_catalogue_service(catalogue)
        raise


def _abandon_release_load(release: Future[ReleaseService]) -> None:
    """Gives back the service an abandoned release load acquired, or logs its error."""
    if (error := release.exception()) is None:
        release_release_service(release.result())
        return
    log_event(
        logger,
        logging.ERROR,
        "search_startup_stage_failed",
        exc_info=error,
        stage="graph_release",
        error=type(error).__name__,
    )


def _timed_load[T](stage: str, load: Callable[[], T]) -> T:
    """`load()`, logged as one `search_startup_stage` line with its duration."""
    started = time.monotonic()
    result = load()
    log_event(
        logger,
        logging.INFO,
        "search_startup_stage",
        stage=stage,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    return result
