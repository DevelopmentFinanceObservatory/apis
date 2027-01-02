"""Compose FastAPI surfaces with shared problem responses, code registry and trace ids."""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from concurrent.futures import Executor
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    AsyncExitStack,
    asynccontextmanager,
    suppress,
)
from dataclasses import dataclass
from typing import Annotated, Any

from dfo_spec_kit.registry import REGISTRY
from fastapi import APIRouter, FastAPI, Path, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp, Receive, Scope, Send
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.runtime.config import CallerSettings, request_metrics_enabled
from dfo_data_tools.platform.runtime.config import (
    executor_max_workers as _default_executor_max_workers,
)
from dfo_data_tools.platform.runtime.executor import (
    SaturationTrackingExecutor,
    current_thread_is_owned_by,
)
from dfo_data_tools.platform.runtime.heap import freeze_heap, heap_freeze_enabled, unfreeze_heap
from dfo_data_tools.platform.telemetry.trace import (
    TRACE_ID_HEADER,
    cloud_trace_id_from_headers,
    get_trace_id,
    new_trace_id,
    reset_cloud_trace_id,
    reset_trace_id,
    set_cloud_trace_id,
    set_trace_id,
)
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.web.compression import BufferedGzipMiddleware
from dfo_data_tools.platform.web.cors import PlatformCORSMiddleware
from dfo_data_tools.platform.web.examples import openapi_example
from dfo_data_tools.platform.web.request_metrics import RequestMetricsMiddleware
from dfo_data_tools.platform.web.unfinished import UnfinishedBodyMiddleware
from dfo_data_tools.platform.web.version import PLATFORM_CAPABILITY_VERSION
from dfo_data_tools.platform.wire.caller import (
    CLIENT_HEADER,
    SERVICE_ACCOUNT_LOG_FIELDS,
    VERIFIED_VISITOR_LOG_FIELDS,
    WITHHOLD_CLAIMS,
    delivery_identity,
    log_request,
    log_request_received,
    reset_delivery_identity,
    set_delivery_identity,
)
from dfo_data_tools.platform.wire.codes import (
    PLATFORM_CODE_CATALOGUE,
    CodeCatalogue,
    CodeRegistryEntry,
    merge_catalogues,
    registry_entry_body,
)
from dfo_data_tools.platform.wire.problem import (
    PROBLEM_JSON,
    Envelope,
    ProblemDetails,
    ProblemSpec,
    UnregisteredCode,
    log_problem,
)
from dfo_data_tools.platform.wire.validation import (
    BodyParams,
    reset_request_body_model,
    set_request_body_model,
    walkable_body_annotation,
)

logger = logging.getLogger(__name__)


def _classify_nothing(_exc: BaseException) -> ProblemSpec | None:
    """`None` delegates to the platform."""
    return None


@dataclass(frozen=True)
class Surface:
    """One router and its exception, admission and lifespan rules for the composed app.

    `prefix` is `/api/<segment>`, disjoint from other surfaces. `classify`'s `isinstance` order sets
    specificity. `exception_types` go to `ExceptionMiddleware`; omitted types render in the
    catch-all and Starlette re-raises them. `middleware` checks return a `ProblemSpec` as data, as
    raising there would hit the `ServerErrorMiddleware` re-raise. `request_scope` wraps each request
    after admission. A surface may not replace the loop's default executor. `public_paths` are
    readable by any origin with `GET`. Operation ids are `{name}_{handler}`, so a new route leaves
    other ids unchanged.
    """

    name: str
    prefix: str
    router: APIRouter
    capability_version: str
    codes: CodeCatalogue
    classify: Callable[[BaseException], ProblemSpec | None] = _classify_nothing
    exception_types: tuple[type[Exception], ...] = ()
    exception_exemplars: tuple[BaseException, ...] = ()
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]] | None = None
    middleware: tuple[Callable[[Request], ProblemSpec | None], ...] = ()
    request_scope: Callable[[], AbstractContextManager[object]] | None = None
    public_paths: frozenset[str] = frozenset()
    description: str = ""

    @property
    def tag(self) -> str:
        return self.name.capitalize()


_CODES_TAG = "Codes"
_CODE_EXAMPLE = openapi_example("The refusal of a malformed request", "request_invalid")


def _surface_operation_id(surface_name: str) -> Callable[[APIRoute], str]:
    def operation_id(route: APIRoute) -> str:
        return f"{surface_name}_{route.name}"

    return operation_id


class SurfaceConfigurationError(Exception):
    """A surface or composed app violates a configuration invariant."""


_API_NAMESPACE = "/api/"

# Startup fails closed past this.
_OWNERSHIP_PROBE_TIMEOUT_S = 10.0

# Shutdown probes are diagnostic, so shorter.
_SHUTDOWN_OWNERSHIP_PROBE_TIMEOUT_S = 2.0

# Log each route with an unusable body annotation once. Shared by worker threads.
_unusable_body_model_paths: set[str] = set()
_unusable_body_model_lock = threading.Lock()


def within_prefix(path: str, prefix: str) -> bool:
    stripped = prefix.rstrip("/")
    return path == stripped or path.startswith(stripped + "/")


def _validate_prefix_shape(surface: Surface) -> None:
    """The platform reserves `/codes/{code}` and FastAPI's documentation paths."""
    prefix = surface.prefix
    if not prefix.startswith(_API_NAMESPACE):
        reason = f"does not start with {_API_NAMESPACE!r}"
    elif len(prefix) == len(_API_NAMESPACE):
        reason = f"has no segment after {_API_NAMESPACE!r}"
    elif prefix.endswith("/"):
        reason = "ends with a trailing slash"
    elif "" in prefix.split("/")[1:]:
        reason = "contains an empty path segment"
    else:
        return
    raise SurfaceConfigurationError(
        f"surface {surface.name!r} declares prefix {prefix!r}, which {reason} -- "
        "the platform reserves every path outside /api/ for its own routes "
        "(/codes/{code} and FastAPI's generated documentation), and a surface "
        "mounted there would shadow them, since surface routers are included "
        "before the platform's own."
    )


def _validate_surfaces(surfaces: Sequence[Surface]) -> None:
    """Shape checks run first so a malformed prefix gets a direct error."""
    seen_names: set[str] = set()
    seen_prefixes: dict[str, str] = {}
    for surface in surfaces:
        _validate_prefix_shape(surface)
        if surface.name in seen_names:
            raise SurfaceConfigurationError(
                f"surface {surface.name!r} is declared more than once -- names identify "
                "a surface in every SurfaceConfigurationError message and parametrize "
                "the conformance suite, so duplicates make both ambiguous."
            )
        seen_names.add(surface.name)

        for other_prefix, other_name in seen_prefixes.items():
            if surface.prefix == other_prefix:
                raise SurfaceConfigurationError(
                    f"surface {surface.name!r} declares prefix {surface.prefix!r}, but "
                    f"surface {other_name!r} already claims that same prefix -- two "
                    "surfaces sharing a prefix would make exception dispatch ambiguous "
                    "between them."
                )
            if within_prefix(surface.prefix, other_prefix) or within_prefix(
                other_prefix, surface.prefix
            ):
                raise SurfaceConfigurationError(
                    f"surface {surface.name!r} (prefix {surface.prefix!r}) and surface "
                    f"{other_name!r} (prefix {other_prefix!r}) have nested prefixes -- "
                    "FastAPI dispatches an overlapping route by registration order while "
                    "_matching_surface resolves exception ownership by longest-prefix-"
                    "wins, so the two can disagree about which surface's handler actually "
                    "owns a request under the narrower prefix."
                )
        seen_prefixes[surface.prefix] = surface.name

        for route in surface.router.routes:
            path = getattr(route, "path", None)
            if path is None:
                continue
            if not within_prefix(path, surface.prefix):
                raise SurfaceConfigurationError(
                    f"surface {surface.name!r} declares prefix {surface.prefix!r}, but its "
                    f"router mounts {path!r}, which does not live under that prefix -- "
                    "exception dispatch for that route would silently fall through to "
                    "another surface's handler or the platform default instead of this "
                    "surface's own."
                )
        get_paths = {
            route.path
            for route in surface.router.routes
            if isinstance(route, APIRoute) and "GET" in (route.methods or ())
        }
        unread = sorted(surface.public_paths - get_paths)
        if unread:
            raise SurfaceConfigurationError(
                f"surface {surface.name!r} names public paths {unread!r}, which no GET route "
                "on its router declares."
            )


def matching_surface(path: str, surfaces: Sequence[Surface]) -> Surface | None:
    """Longest prefix match, on path-segment boundaries."""
    best: Surface | None = None
    best_len = -1
    for surface in surfaces:
        if within_prefix(path, surface.prefix) and len(surface.prefix) > best_len:
            best = surface
            best_len = len(surface.prefix)
    return best


_OPENAPI_HTTP_METHODS = frozenset(
    {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
)


def _openapi_operations(schema: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for path_item in schema.get("paths", {}).values():
        for method, operation in path_item.items():
            if method in _OPENAPI_HTTP_METHODS:
                yield operation


def _openapi_refs(node: object) -> Iterator[str]:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            yield ref
        for value in node.values():
            yield from _openapi_refs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _openapi_refs(item)


def _normalize_component_refs(node: object) -> object:
    if isinstance(node, dict):
        normalized = {key: _normalize_component_refs(value) for key, value in node.items()}
        ref = normalized.get("$ref")
        if isinstance(ref, str) and "/" in ref:
            normalized["$ref"] = ref.rsplit("/", 1)[-1]
        return normalized
    if isinstance(node, list):
        return [_normalize_component_refs(item) for item in node]
    return node


def _same_component_schema(existing: Any, injected: Any) -> bool:
    return _normalize_component_refs(existing) == _normalize_component_refs(injected)


def _strip_stock_validation_error_schema(schema: dict[str, Any]) -> None:
    """Raises `AssertionError` if another operation references a removed component."""
    stock_names = ("HTTPValidationError", "ValidationError")
    stock_refs = {f"#/components/schemas/{name}" for name in stock_names}

    for operation in _openapi_operations(schema):
        responses = operation.get("responses", {})
        response = responses.get("422")
        if response is not None and stock_refs & set(_openapi_refs(response)):
            del responses["422"]

    schemas = schema.get("components", {}).get("schemas", {})
    survivor_schemas = {name: body for name, body in schemas.items() if name not in stock_names}
    survivors = {"paths": schema.get("paths", {}), "components": {"schemas": survivor_schemas}}
    referenced = set(_openapi_refs(survivors))
    dangling = stock_refs & referenced
    if dangling:
        raise AssertionError(
            f"{sorted(dangling)} still referenced outside FastAPI's stock validation-error "
            "responses; refusing to delete those component schemas out from under a live $ref"
        )

    for name in stock_names:
        schemas.pop(name, None)


def problem_details_component_schemas() -> dict[str, Any]:
    raw = ProblemDetails.model_json_schema(ref_template="#/components/schemas/{model}")
    nested = raw.pop("$defs", {})
    return {"ProblemDetails": raw, **nested}


def _problem_details_response(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            PROBLEM_JSON: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}},
        },
    }


def install_problem_details_openapi(app: FastAPI) -> None:
    """Document the responses this app emits: RFC 9457 problems in place of FastAPI's 422."""

    def _openapi() -> dict[str, Any]:
        routes_version = app.router._get_routes_version()
        if app.openapi_schema and app._openapi_routes_version == routes_version:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            openapi_version=app.openapi_version,
            summary=app.summary,
            description=app.description,
            terms_of_service=app.terms_of_service,
            contact=app.contact,
            license_info=app.license_info,
            routes=app.routes,
            webhooks=app.webhooks.routes,
            tags=app.openapi_tags,
            servers=app.servers,
            separate_input_output_schemas=app.separate_input_output_schemas,
            external_docs=app.openapi_external_docs,
        )

        _strip_stock_validation_error_schema(schema)
        injected_schemas = problem_details_component_schemas()
        existing_schemas = schema.setdefault("components", {}).setdefault("schemas", {})
        mismatched = {
            name
            for name in set(existing_schemas) & set(injected_schemas)
            if not _same_component_schema(existing_schemas[name], injected_schemas[name])
        }
        if mismatched:
            raise AssertionError(
                f"{sorted(mismatched)} already present among the generated schema's "
                "components.schemas with a DIFFERENT shape; refusing to silently "
                "overwrite with the ProblemDetails envelope's own component schemas. "
                "A route's own model sharing a name with a ProblemDetails-nested one "
                "(e.g. both named `Cause`) is fine when the two schemas are identical -- "
                "only a genuine shape mismatch reaches this error."
            )
        existing_schemas.update(injected_schemas)
        for operation in _openapi_operations(schema):
            responses = operation.setdefault("responses", {})
            responses["default"] = _problem_details_response(
                "any non-2xx response uses this envelope"
            )
            if "requestBody" in operation or operation.get("parameters"):
                responses["400"] = _problem_details_response(
                    "the request body or parameters failed validation (request_invalid)"
                )

        app.openapi_schema = schema
        app._openapi_routes_version = routes_version
        return app.openapi_schema

    app.openapi = _openapi


def _install_cors_outermost_middleware_stack(app: FastAPI, *, cors_kwargs: dict[str, Any]) -> None:
    """Put CORS outside `ServerErrorMiddleware`, so browsers can read catch-all 500s.

    `app.add_middleware` would place it inside. Install before the first request.
    """
    base_build_middleware_stack = app.build_middleware_stack

    def _build_middleware_stack() -> ASGIApp:
        return PlatformCORSMiddleware(base_build_middleware_stack(), **cors_kwargs)

    app.build_middleware_stack = _build_middleware_stack


def _install_trace_id_outermost_middleware_stack(
    app: FastAPI, *, commit: str, caller: CallerSettings
) -> None:
    """Wrap CORS with the trace-id layer, so preflight responses are stamped too.

    `InFlightMiddleware` wraps that, counting a request for its whole ASGI call. Install before the
    first request.
    """
    base_build_middleware_stack = app.build_middleware_stack
    dispatch = functools.partial(trace_id_dispatch, commit=commit, caller=caller)

    def _build_middleware_stack() -> ASGIApp:
        stack = BaseHTTPMiddleware(base_build_middleware_stack(), dispatch=dispatch)
        measured = RequestMetricsMiddleware(stack) if request_metrics_enabled() else stack
        return InFlightMiddleware(UnfinishedBodyMiddleware(measured))

    app.build_middleware_stack = _build_middleware_stack


def _is_shared_cacheable(response: Response) -> bool:
    cache_control = ", ".join(response.headers.getlist("cache-control"))
    tokens = (token.strip().lower() for token in cache_control.split(","))
    return "public" in tokens


def _is_event_stream(response: Response) -> bool:
    content_type = response.headers.get("content-type", "")
    return content_type.split(";", 1)[0].strip().lower() == "text/event-stream"


HSTS_HEADER = "Strict-Transport-Security"
HSTS_VALUE = "max-age=31536000; includeSubDomains"
"""`preload` stays off: it does nothing without a submission to the browser vendors' list."""

COMMIT_HEADER = "x-dfo-commit"
"""On every response, shared-cacheable ones too, as it is constant for the process."""

SERVER_TIMING_HEADER = "Server-Timing"
"""Stamped only when a surface sets none. Skipped on `Cache-Control: public`, which a cache would
replay, and on event streams, where it would time only the headers.
"""


in_flight = 0
"""Only the event loop updates it, so it takes no lock."""


class InFlightMiddleware:
    """Counts a streamed body's final send and a send that fails when the client has gone."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        global in_flight  # a process-wide count of requests in flight
        in_flight += 1
        try:
            await self.app(scope, receive, send)
        finally:
            in_flight -= 1


async def trace_id_dispatch(
    request: Request, call_next: RequestResponseEndpoint, *, commit: str, caller: CallerSettings
) -> Response:
    """Bind the request's trace ids and delivery identity, stamp headers and log the request.

    It runs on CORS preflights too. Only non-cacheable responses get the trace id. Stores the entry
    time on `request.state.received` (`time.monotonic()`).
    """
    trace_id = new_trace_id()
    request.state.trace_id = trace_id
    request.state.received = time.monotonic()
    token = set_trace_id(trace_id)
    cloud_token = set_cloud_trace_id(cloud_trace_id_from_headers(request.headers))
    identity_token = set_delivery_identity(delivery_identity(request, caller))
    start = time.perf_counter()
    status: int | None = None
    try:
        try:
            log_request_received(
                trace_id=trace_id,
                method=request.method,
                path=request.url.path,
                in_flight=in_flight,
            )
        except Exception as exc:
            logger.warning("request_received log line failed: %s", type(exc).__name__)
        response = await call_next(request)
        status = response.status_code
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers[HSTS_HEADER] = HSTS_VALUE
        response.headers[COMMIT_HEADER] = commit
        if not _is_shared_cacheable(response):
            response.headers[TRACE_ID_HEADER] = trace_id
        if (
            SERVER_TIMING_HEADER not in response.headers
            and not _is_shared_cacheable(response)
            and not _is_event_stream(response)
        ):
            response.headers[SERVER_TIMING_HEADER] = f"total;dur={elapsed_ms:.1f}"
        return response
    finally:
        try:
            log_request(
                method=request.method,
                path=request.url.path,
                status=status,
                headers=request.headers,
                verified_visitor=getattr(request.state, VERIFIED_VISITOR_LOG_FIELDS, None),
                service_account=getattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS, None),
                withhold_claims=getattr(request.state, WITHHOLD_CLAIMS, False),
            )
        except Exception as exc:
            # The header value stays out of the record, as it can include a credential.
            logger.warning("request log line failed: %s", type(exc).__name__)
        finally:
            reset_trace_id(token)
            reset_cloud_trace_id(cloud_token)
            reset_delivery_identity(identity_token)


async def _probe_default_executor(
    loop: asyncio.AbstractEventLoop, *, platform_executor: Executor, timeout: float
) -> tuple[str, bool]:
    """Raises `asyncio.TimeoutError` on expiry and `RuntimeError` if submission fails."""
    return await asyncio.wait_for(
        loop.run_in_executor(
            None,
            lambda: (
                threading.current_thread().name,
                current_thread_is_owned_by(platform_executor),
            ),
        ),
        timeout=timeout,
    )


async def _assert_default_executor_is_ours(
    loop: asyncio.AbstractEventLoop, *, platform_executor: Executor
) -> None:
    """Covers the serving loop only; other threads' loops have separate pools."""
    try:
        observed, owned = await _probe_default_executor(
            loop, platform_executor=platform_executor, timeout=_OWNERSHIP_PROBE_TIMEOUT_S
        )
    except TimeoutError as exc:
        raise SurfaceConfigurationError(
            f"executor ownership could not be verified within "
            f"{_OWNERSHIP_PROBE_TIMEOUT_S:.0f}s -- failing closed rather "
            "than assuming the platform's own pool is still the loop's "
            "default executor. Some mounted surface's own lifespan or a "
            "request handler may have replaced it via "
            "set_default_executor with a wedged or overloaded pool."
        ) from exc
    except RuntimeError as exc:
        raise SurfaceConfigurationError(
            "the executor ownership probe could not submit its check "
            f"call ({exc}) -- either a replacement executor installed by "
            "some mounted surface's own lifespan or a request handler "
            "(via set_default_executor) is already shut down or "
            "otherwise broken, or the platform's own pool itself failed "
            "to start its workers."
        ) from exc
    if not owned:
        raise SurfaceConfigurationError(
            f"the event loop's default executor no longer routes to the "
            f"platform's own pool (observed thread {observed!r}) -- some "
            "mounted surface's own lifespan or a request handler must "
            "have replaced it via set_default_executor. At most one "
            "owner may set the loop's default executor, and the "
            "platform is that owner; a surface needing its own pool "
            "must pass it explicitly to loop.run_in_executor(pool, ...) "
            "instead."
        )


async def _log_default_executor_ownership_at_shutdown(
    loop: asyncio.AbstractEventLoop, *, platform_executor: Executor
) -> None:
    """Failures are only logged, so the platform executor can still close."""
    try:
        observed, owned = await _probe_default_executor(
            loop,
            platform_executor=platform_executor,
            timeout=_SHUTDOWN_OWNERSHIP_PROBE_TIMEOUT_S,
        )
    except TimeoutError:
        logger.warning(
            "executor ownership probe did not complete within %.0fs "
            "during shutdown; continuing so the platform's own "
            "executor.shutdown() still runs (this is a timeout, not "
            "a confirmed hijack)",
            _SHUTDOWN_OWNERSHIP_PROBE_TIMEOUT_S,
        )
        return
    except RuntimeError as exc:
        logger.error(
            "the executor ownership probe could not submit its check "
            "call at shutdown (%s) -- either a replacement executor "
            "installed by some mounted surface's own lifespan or a "
            "request handler (via set_default_executor) is already shut "
            "down or otherwise broken, or the platform's own pool "
            "itself failed to start its workers",
            exc,
        )
        return
    if not owned:
        logger.error(
            "the event loop's default executor no longer routed to the "
            "platform's own pool by shutdown (observed thread %r) -- "
            "some mounted surface's own lifespan or a request handler "
            "replaced it via set_default_executor",
            observed,
        )


def _reject_default_executor_override(_new_executor: object) -> None:
    raise SurfaceConfigurationError(
        "a mounted surface's own lifespan (or request handler) called "
        "asyncio.get_running_loop().set_default_executor(...), but the "
        "event loop's default executor is platform-owned for the whole "
        "composed app's lifetime (see dfo_platform.app.create_app's own "
        "lifespan) -- at most one owner may set it, and the platform is "
        "that owner. A surface needing its own pool must pass it "
        "explicitly to loop.run_in_executor(pool, ...) instead."
    )


@asynccontextmanager
async def _lifespan(
    _app: FastAPI, *, surfaces: Sequence[Surface], executor_max_workers: int | None
) -> AsyncGenerator[None]:
    """Install the shared executor, enter surface lifespans, freeze the heap and verify executor
    ownership.

    `executor_max_workers` is resolved at startup, after surface imports load configuration. Running
    `to_thread` calls are uninterruptible, so shutdown does not wait. The loop's previous default
    executor cannot be read or restored: a host keeping the loop must call `set_default_executor`.
    """
    loop = asyncio.get_running_loop()
    resolved_max_workers = (
        executor_max_workers
        if executor_max_workers is not None
        else _default_executor_max_workers()
    )
    executor = SaturationTrackingExecutor(
        max_workers=resolved_max_workers, thread_name_prefix="dfo-io"
    )
    shadow_installed = False
    try:
        loop.set_default_executor(executor)
        try:
            loop.set_default_executor = _reject_default_executor_override  # ty: ignore[invalid-assignment]
            shadow_installed = True
        except AttributeError:
            logger.warning(
                "cannot install the set_default_executor shadow on this "
                "event loop implementation; immediate rejection of "
                "executor replacement is unavailable, so enforcement "
                "rests entirely on the startup and shutdown ownership "
                "probes"
            )
        froze_heap = False
        try:
            async with AsyncExitStack() as stack:
                for surface in surfaces:
                    if surface.lifespan is not None:
                        await stack.enter_async_context(surface.lifespan(_app))
                await _assert_default_executor_is_ours(loop, platform_executor=executor)
                if heap_freeze_enabled():
                    freeze_heap()
                    froze_heap = True
                yield
        finally:
            if froze_heap:
                unfreeze_heap()
            # After surface teardown, so the probe cannot delay cleanup.
            await _log_default_executor_ownership_at_shutdown(loop, platform_executor=executor)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        if shadow_installed:
            # A surface that deleted the shadow leaves the probe's error on top.
            with suppress(AttributeError):
                del loop.set_default_executor


@dataclass(frozen=True)
class _AppContext:
    surfaces: Sequence[Surface]
    registry: CodeCatalogue
    envelope: Envelope
    surface_envelopes: dict[str, Envelope]


def _envelope_for(request: Request, ctx: _AppContext) -> Envelope:
    surface = matching_surface(request.url.path, ctx.surfaces)
    if surface is None:
        return ctx.envelope
    return ctx.surface_envelopes[surface.name]


def _log_refusal(surface: Surface | None, spec: ProblemSpec, exc: BaseException | None) -> None:
    """Logged here so classifiers and admission checks stay pure."""
    log_problem(spec, exc, logger=logger, context=None if surface is None else surface.name)


async def _admission_dispatch(
    request: Request, call_next: RequestResponseEndpoint, *, ctx: _AppContext
) -> Response:
    """The first `ProblemSpec` returns before dependencies or body parsing. `call_next` starts a
    task, which copies the context `request_scope` bound.
    """
    surface = matching_surface(request.url.path, ctx.surfaces)
    if surface is not None:
        for check in surface.middleware:
            spec = check(request)
            if spec is not None:
                _log_refusal(surface, spec, None)
                response = _envelope_for(request, ctx).render(spec)
                trace_id = getattr(request.state, "trace_id", None)
                response.headers[TRACE_ID_HEADER] = (
                    trace_id if trace_id is not None else get_trace_id()
                )
                return response
        if surface.request_scope is not None:
            with surface.request_scope():
                return await call_next(request)
    return await call_next(request)


def _classify_and_envelope(
    request: Request, exc: Exception, ctx: _AppContext
) -> tuple[ProblemSpec, Envelope, str | None]:
    """A classifier that raises is logged and falls through to the platform default."""
    surface = matching_surface(request.url.path, ctx.surfaces)
    envelope = _envelope_for(request, ctx)
    if surface is not None:
        try:
            spec = surface.classify(exc)
        except Exception:
            logger.exception(
                "surface %r's classify() raised while classifying %s; "
                "falling back to the platform default",
                surface.name,
                type(exc).__name__,
            )
            spec = None
        if spec is not None:
            _log_refusal(surface, spec, exc)
            if set(type(exc).__mro__).isdisjoint(surface.exception_types):
                logger.warning(
                    "surface %r's classify() recognized %s, which is absent "
                    "from its own declared exception_types; that type's "
                    "exception-handler registration falls to the bare-"
                    "Exception handler ServerErrorMiddleware owns, so its "
                    "response is followed by ServerErrorMiddleware's own "
                    "unconditional re-raise of the original exception",
                    surface.name,
                    type(exc).__name__,
                )
            return spec, envelope, surface.name
    spec = refusal.classify_default(exc)
    _log_refusal(None, spec, exc)
    return spec, envelope, None


def _request_body_model(request: Request) -> object | None:
    """The matched route's body annotation, for validation-error pointers.

    Without one the fallback can point one segment too deep when a union tag matches a sibling key.
    """
    route = request.scope.get("route")
    dependant = getattr(route, "dependant", None)
    body_params = getattr(dependant, "body_params", None)
    if not body_params:
        return None
    # Pydantic keeps an `Annotated` union's discriminator on `FieldInfo`, not the annotation.
    by_name = {body_param.alias: body_param.field_info for body_param in body_params}
    embedded = len(body_params) > 1 or bool(getattr(route, "_embed_body_fields", False))
    fallback = body_params[0].field_info if not embedded else None
    if not any(walkable_body_annotation(a) for a in (*by_name.values(), fallback)):
        path = getattr(route, "path", None) or request.url.path
        with _unusable_body_model_lock:
            first = path not in _unusable_body_model_paths
            _unusable_body_model_paths.add(path)
        if first:
            logger.warning(
                "route %s declares request body parameters but exposes no "
                "annotation a JSON Pointer walk can read (%s); the pointer "
                "for a refused body falls back to the model-free body walk",
                path,
                ", ".join(f"{name}={annotation!r}" for name, annotation in by_name.items()),
            )
        return None
    return BodyParams(by_name=by_name, fallback=fallback, embedded=embedded)


async def _dispatch(request: Request, exc: Exception, *, ctx: _AppContext) -> JSONResponse:
    trace_id = getattr(request.state, "trace_id", None)
    token = set_trace_id(trace_id) if trace_id is not None else None
    model_token = set_request_body_model(_request_body_model(request))
    try:
        spec, surface_envelope, surface_name = _classify_and_envelope(request, exc, ctx)
        # This handler may run outside `trace_id_dispatch`.
        header_trace_id = trace_id if trace_id is not None else get_trace_id()
        try:
            response = surface_envelope.render(spec)
            response.headers[TRACE_ID_HEADER] = header_trace_id
            return response
        except UnregisteredCode as unregistered:
            # An unregistered surface code renders the platform default, keeping the original error.
            logger.error(
                "surface %r's classify() returned code %r, which is not "
                "registered in its own catalogue; rendering the platform "
                "default for %s instead",
                surface_name,
                unregistered.code,
                type(exc).__name__,
                exc_info=exc,
            )
            unhandled = refusal.render_unhandled_refusal()
            response = ctx.envelope.render(unhandled)
            response.headers[TRACE_ID_HEADER] = header_trace_id
            return response
    finally:
        reset_request_body_model(model_token)
        if token is not None:
            reset_trace_id(token)


def _code_registry_route(ctx: _AppContext) -> Callable[[str], Any]:
    """A code with no entry renders through the envelope."""

    async def get_code(
        code: Annotated[str, Path(openapi_examples=_CODE_EXAMPLE)],
    ) -> CodeRegistryEntry | JSONResponse:
        if code not in REGISTRY:
            return refusal.render_code_not_found_refusal(ctx.envelope, code=code)
        return registry_entry_body(REGISTRY[code], ctx.registry.get(code))

    return get_code


def _caller_settings_from_env() -> CallerSettings:
    """Invalid values give empty settings, so the app still starts; the surfaces that resolve
    callers refuse them.
    """
    try:
        return CallerSettings.from_env()
    except ValueError as exc:
        logger.error("delivery identity reads no caller settings: %s", exc)
        return CallerSettings.model_construct()


CORS_EXPOSE_HEADERS = (TRACE_ID_HEADER, COMMIT_HEADER, "Server-Timing")


def create_app(
    surfaces: Sequence[Surface],
    *,
    cors_origins: Sequence[str] = (),
    cors_methods: Sequence[str] = ("GET", "POST", "OPTIONS"),
    cors_headers: Sequence[str] = ("Content-Type", CLIENT_HEADER),
    cors_expose_headers: Sequence[str] = CORS_EXPOSE_HEADERS,
    public_paths: Sequence[str] = (),
    public_read_headers: Sequence[str] = (),
    executor_max_workers: int | None = None,
    caller_settings: CallerSettings | None = None,
    title: str = "DFO APIs",
    version: str = "1.0",
) -> FastAPI:
    """Build the shared FastAPI app from mounted surfaces.

    Unmatched errors default to 400 for validation, retryable 504 for timeouts, 404/405 for routing
    and a logged 500 with details kept off the wire.
    """
    if not surfaces:
        raise SurfaceConfigurationError(
            "create_app requires at least one surface to mount; an app with no "
            "surfaces would serve nothing beyond the platform's own "
            "/codes/{code}, and tests/apis/app/surfaces/test_surface_conformance.py is "
            "parametrized off the surface list -- an empty list would make "
            "every conformance check there pass vacuously rather than "
            "actually exercising anything."
        )
    _validate_surfaces(surfaces)
    registry = merge_catalogues(PLATFORM_CODE_CATALOGUE, *(s.codes for s in surfaces))
    envelope = Envelope(catalogue=registry, capability_version=PLATFORM_CAPABILITY_VERSION)
    ctx = _AppContext(
        surfaces=surfaces,
        registry=registry,
        envelope=envelope,
        surface_envelopes={
            surface.name: Envelope(
                catalogue=merge_catalogues(PLATFORM_CODE_CATALOGUE, surface.codes),
                capability_version=surface.capability_version,
            )
            for surface in surfaces
        },
    )

    app = FastAPI(
        title=title,
        version=version,
        openapi_tags=[
            *({"name": surface.tag, "description": surface.description} for surface in surfaces),
            {"name": _CODES_TAG, "description": "Look up a problem code's registry entry."},
        ],
        lifespan=functools.partial(
            _lifespan, surfaces=surfaces, executor_max_workers=executor_max_workers
        ),
    )
    install_problem_details_openapi(app)

    # Outside `ServerErrorMiddleware`, to cover catch-all responses.
    _install_cors_outermost_middleware_stack(
        app,
        cors_kwargs={
            "allow_origins": list(cors_origins),
            "allow_methods": list(cors_methods),
            "allow_headers": list(cors_headers),
            "public_read_headers": list(public_read_headers),
            "expose_headers": list(cors_expose_headers),
            "public_paths": [
                *(path for surface in surfaces for path in surface.public_paths),
                *public_paths,
            ],
        },
    )

    _install_trace_id_outermost_middleware_stack(
        app,
        commit=build_commit(),
        caller=caller_settings if caller_settings is not None else _caller_settings_from_env(),
    )

    # Added first so it sits innermost: the outer layers re-emit responses as streams, which gzip
    # would leave unencoded.
    app.add_middleware(BufferedGzipMiddleware)

    # Cloud Run is the sole ingress and terminates TLS, so `X-Forwarded-Proto` is trusted. Callers
    # control the leftmost `X-Forwarded-For`, so never use `request.client` for authentication or
    # rate limits.
    app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

    app.add_middleware(BaseHTTPMiddleware, dispatch=functools.partial(_admission_dispatch, ctx=ctx))

    exception_types = {
        RequestValidationError,
        asyncio.TimeoutError,
        StarletteHTTPException,
        Exception,
    } | {exc_type for surface in surfaces for exc_type in surface.exception_types}

    dispatch = functools.partial(_dispatch, ctx=ctx)
    for exc_type in exception_types:
        app.add_exception_handler(exc_type, dispatch)

    for surface in surfaces:
        app.include_router(
            surface.router,
            tags=[surface.tag],
            generate_unique_id_function=_surface_operation_id(surface.name),
        )

    platform_router = APIRouter()
    platform_router.add_api_route(
        "/codes/{code}",
        _code_registry_route(ctx),
        methods=["GET"],
        response_model=CodeRegistryEntry,
        tags=[_CODES_TAG],
        generate_unique_id_function=_surface_operation_id("codes"),
    )
    app.include_router(platform_router)

    return app
