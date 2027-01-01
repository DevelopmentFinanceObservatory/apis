"""One Langfuse trace, `search.resolve`, per `website` or `mcp` resolve, keyed by the request's
trace id.

Tracing is off unless `SEARCH_TRACE_ENABLED` and both Langfuse keys are set, since the keys alone
also configure the eval dataset sync. It exports through a dedicated tracer provider, so no other
span reaches Langfuse. One worker thread exports, and the request waits for it because Cloud Run
with request-based CPU stalls threads between requests. Shutdown waits at most `SHUTDOWN_DRAIN_S +
EXPORT_TIMEOUT_S`, inside Cloud Run's 10 s before SIGKILL. Failures are logged by type name only,
since a message could include query text, and never reach the request.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import re
import threading
from base64 import b64encode
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from enum import StrEnum
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from dfo_apis.search.models.request import (
    ResolveInput,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DeclinedAnswer,
    DefinitePart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)

if TYPE_CHECKING:
    from langfuse import Langfuse


logger = logging.getLogger(__name__)

TRACE_NAME: Final = "search.resolve"
MAX_SPECS: Final = 10
# The site's AI policy says a search record keeps the first 500 characters of the question.
QUERY_CHARS: Final = 500
DEFINITION_CHARS: Final = 500
KEY_ENV_VARS: Final = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
ENABLED_ENV_VAR: Final = "SEARCH_TRACE_ENABLED"
# The harness traces a Studio turn itself. `api`, `direct` and `unknown` requests are mostly crawlers
# and scripts.
TRACED_SURFACES: Final = frozenset({"website", "mcp"})
# So a stalled export cannot retain payloads without bound.
PENDING_CAP: Final = 100
# How long a request waits for its trace to export while it still has CPU.
EXPORT_WAIT_S: Final = 1.0
# Includes retries, so it bounds the export in flight at shutdown.
EXPORT_TIMEOUT_S: Final = 3
SHUTDOWN_DRAIN_S: Final = 2.0
DEFAULT_BASE_URL: Final = "https://cloud.langfuse.com"
OTLP_PATH: Final = "/api/public/otel/v1/traces"

_TRACE_ID: Final = re.compile(r"[0-9a-f]{32}")
_EXECUTOR: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="resolve-trace")
_PENDING: Final = threading.BoundedSemaphore(PENDING_CAP)


class TraceOutcome(StrEnum):
    """What became of a request's trace, the `resolve` log line's `trace` field."""

    off = "off"
    skipped = "skipped"
    dropped = "dropped"
    queued = "queued"
    sent = "sent"
    timed_out = "timed_out"
    failed = "failed"


def part_specs(part: Part) -> list[Spec]:
    if isinstance(part, DefinitePart):
        return [part.spec]
    if isinstance(part, CandidatesPart):
        return part.candidates.specs[:MAX_SPECS]
    return []


def tracing_enabled() -> bool:
    enabled = os.environ.get(ENABLED_ENV_VAR, "").strip().lower() in {"1", "true"}
    return enabled and all(os.environ.get(name) for name in KEY_ENV_VARS)


def queue_resolve_trace(
    *,
    trace_id: str | None,
    inp: ResolveInput,
    response: ResolveResponse | None,
    error_code: str | None,
    surface: str,
) -> tuple[TraceOutcome, Future[TraceOutcome] | None]:
    """Queue the trace of one resolve. It never raises.

    Returns the outcome so far and, for a queued trace, the future of its export.
    """
    try:
        if not tracing_enabled():
            return TraceOutcome.off, None
        if (
            surface not in TRACED_SURFACES
            or inp.kind == "dataset_resubmit"
            or trace_id is None
            or not _TRACE_ID.fullmatch(trace_id)
        ):
            return TraceOutcome.skipped, None
        payload = {
            "input": trace_input(inp),
            "output": trace_output(response, error_code=error_code),
            "metadata": {"surface": surface},
        }
        if not _PENDING.acquire(blocking=False):
            return TraceOutcome.dropped, None
        try:
            future = _EXECUTOR.submit(_record, trace_id, payload)
        except RuntimeError:
            # The worker has shut down (`drain_resolve_traces`).
            _PENDING.release()
            return TraceOutcome.dropped, None
        except BaseException:
            _PENDING.release()
            raise
        # A callback releases the slot, so a trace cancelled before it ran releases it too.
        future.add_done_callback(lambda _done: _PENDING.release())
    except Exception as exc:
        logger.warning("resolve trace not queued: %s", type(exc).__name__)
        return TraceOutcome.failed, None
    return TraceOutcome.queued, future


async def await_resolve_trace(future: Future[TraceOutcome]) -> TraceOutcome:
    """Wait up to `EXPORT_WAIT_S` without blocking the loop. A timeout or cancellation leaves the
    export running.
    """
    try:
        async with asyncio.timeout(EXPORT_WAIT_S):
            return await asyncio.shield(asyncio.wrap_future(future))
    except TimeoutError:
        return TraceOutcome.timed_out
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if future.cancelled() and not (task is not None and task.cancelling()):
            return TraceOutcome.dropped
        raise
    except Exception as exc:
        logger.warning("resolve trace not awaited: %s", type(exc).__name__)
        return TraceOutcome.failed


async def drain_resolve_traces() -> None:
    try:
        async with asyncio.timeout(SHUTDOWN_DRAIN_S):
            await asyncio.wrap_future(_EXECUTOR.submit(lambda: None))
    except RuntimeError:
        return
    except TimeoutError:
        _EXECUTOR.shutdown(wait=False, cancel_futures=True)
        logger.warning("resolve traces still queued at shutdown were cancelled")


def trace_input(inp: ResolveInput) -> dict:
    return _clipped(inp.model_dump(mode="json", exclude_none=True))


def trace_output(response: ResolveResponse | None, *, error_code: str | None) -> dict:
    if response is None:
        return {"kind": None, "status": None, "parts": [], "error_code": error_code}
    if isinstance(response, Resolution):
        status: str | None = response.status
    elif isinstance(response, DeclinedAnswer):
        status = response.reason
    else:
        status = None
    parts = response.parts if isinstance(response, Resolution) else []
    return {
        "kind": response.kind,
        "status": status,
        "parts": [
            {
                "status": part.status,
                "specs": [
                    {
                        "spec_id": spec.spec_id,
                        "definition": _clip(spec.resolved.rendered_sentence, DEFINITION_CHARS),
                    }
                    for spec in part_specs(part)
                ],
            }
            for part in parts
        ],
        "error_code": error_code,
    }


def _clip(text: str | None, limit: int) -> str | None:
    return text[:limit] if text is not None else None


def _clipped(value: object) -> Any:
    if isinstance(value, str):
        return value[:QUERY_CHARS]
    if isinstance(value, list):
        return [_clipped(item) for item in value]
    if isinstance(value, dict):
        return {key: _clipped(item) for key, item in value.items()}
    return value


class _ExportResults(SpanExporter):
    """Keeps each export's result so the worker can tell a rejected trace from an accepted one. An
    exporter that raises reads as a failure. Unread results are capped at `PENDING_CAP`.
    """

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter
        self._results: dict[str, SpanExportResult] = {}
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = self._exporter.export(spans)
        except Exception as exc:
            logger.warning("resolve trace export raised: %s", type(exc).__name__)
            result = SpanExportResult.FAILURE
        with self._lock:
            for span in spans:
                if span.context is not None:
                    self._results[format(span.context.trace_id, "032x")] = result
            while len(self._results) > PENDING_CAP:
                del self._results[next(iter(self._results))]
        return result

    def pop(self, trace_id: str) -> SpanExportResult | None:
        with self._lock:
            return self._results.pop(trace_id, None)

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)


class _Tracing(NamedTuple):
    client: Langfuse
    results: _ExportResults


@functools.cache
def _client() -> _Tracing:
    """The Langfuse client on a dedicated tracer provider.

    Langfuse wires no host, auth or timeout into a given exporter, so this builds them as its
    default exporter does. A parity test fails if a Langfuse upgrade changes any of them.
    """
    from langfuse import Langfuse

    # Private SDK helpers; the parity test fails if a Langfuse upgrade renames or moves them.
    from langfuse._client.span_processor import (
        _resolve_compression,
        _resolve_max_batch_size_bytes,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider

    public_key, secret_key = (os.environ[name] for name in KEY_ENV_VARS)
    base_url = (
        os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST") or DEFAULT_BASE_URL
    ).rstrip("/")
    auth = b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    export_path = os.environ.get("LANGFUSE_OTEL_TRACES_EXPORT_PATH")
    exporter = OTLPSpanExporter(
        endpoint=f"{base_url}/{export_path}" if export_path else f"{base_url}{OTLP_PATH}",
        headers={
            "Authorization": f"Basic {auth}",
            "x-langfuse-sdk-name": "python",
            "x-langfuse-sdk-version": version("langfuse"),
            "x-langfuse-public-key": public_key,
            "x-langfuse-ingestion-version": "4",
        },
        timeout=EXPORT_TIMEOUT_S,
        compression=_resolve_compression(None),
        max_request_size=_resolve_max_batch_size_bytes(),
    )
    results = _ExportResults(exporter)
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        timeout=EXPORT_TIMEOUT_S,
        tracer_provider=TracerProvider(),
        span_exporter=results,
    )
    return _Tracing(client, results)


def _record(trace_id: str, payload: dict) -> TraceOutcome:
    try:
        from langfuse import propagate_attributes

        client, results = _client()
        with (
            client.start_as_current_observation(
                name=TRACE_NAME,
                as_type="span",
                trace_context={"trace_id": trace_id},
                input=payload["input"],
                output=payload["output"],
                metadata=payload["metadata"],
            ),
            propagate_attributes(trace_name=TRACE_NAME, metadata=payload["metadata"]),
        ):
            pass
        client.flush()
        result = results.pop(trace_id)
    except Exception as exc:
        logger.warning("resolve trace not recorded: %s", type(exc).__name__)
        return TraceOutcome.failed
    if result is not SpanExportResult.SUCCESS:
        logger.warning("resolve trace not exported: %s", result)
        return TraceOutcome.failed
    return TraceOutcome.sent
