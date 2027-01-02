"""Request trace ids: the platform's minted one and the load balancer's Cloud Trace id."""

from __future__ import annotations

import contextvars
import re
import secrets
import uuid
from collections.abc import Generator, Mapping
from contextlib import contextmanager

current: contextvars.ContextVar[str | None] = contextvars.ContextVar("dfo_trace_id", default=None)
_cloud_trace: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "dfo_cloud_trace_id", default=None
)

# `TRACE_ID/SPAN_ID;o=OPTIONS`, with the span and options optional.
_CLOUD_TRACE_CONTEXT_RE = re.compile(r"([0-9a-f]{1,32})(?:/|;|$)", re.IGNORECASE)
# W3C `version-traceid-parentid-flags`.
_TRACEPARENT_RE = re.compile(r"[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}", re.IGNORECASE)

TRACE_ID_HEADER = "x-dfo-trace-id"
"""On every response except one marked `Cache-Control: public`, which a cache would replay to later
requests.
"""


def new_trace_id() -> str:
    return uuid.uuid4().hex


def set_trace_id(trace_id: str) -> contextvars.Token[str | None]:
    return current.set(trace_id)


def reset_trace_id(token: contextvars.Token[str | None]) -> None:
    current.reset(token)


def get_trace_id() -> str:
    """Mints and binds one outside a request context."""
    trace_id = current.get()
    if trace_id is None:
        trace_id = new_trace_id()
        current.set(trace_id)
    return trace_id


def cloud_trace_id_from_headers(headers: Mapping[str, str]) -> str | None:
    """`headers` must look names up case-insensitively. `None` without a well-formed, non-zero id."""
    candidates = (
        (headers.get("x-cloud-trace-context"), _CLOUD_TRACE_CONTEXT_RE),
        (headers.get("traceparent"), _TRACEPARENT_RE),
    )
    for value, pattern in candidates:
        if value is None:
            continue
        match = pattern.match(value.strip())
        if match is not None and match.group(1).strip("0"):
            return match.group(1).lower()
    return None


def set_cloud_trace_id(trace_id: str | None) -> contextvars.Token[str | None]:
    return _cloud_trace.set(trace_id)


def reset_cloud_trace_id(token: contextvars.Token[str | None]) -> None:
    _cloud_trace.reset(token)


def get_cloud_trace_id() -> str | None:
    return _cloud_trace.get()


@contextmanager
def continuing_cloud_trace(headers: Mapping[str, str]) -> Generator[None]:
    token = set_cloud_trace_id(cloud_trace_id_from_headers(headers))
    try:
        yield
    finally:
        reset_cloud_trace_id(token)


def outbound_trace_headers() -> dict[str, str]:
    """The sampled flag is off, so the header links log lines and records no trace."""
    trace_id = _cloud_trace.get()
    if trace_id is None:
        return {}
    return {"traceparent": f"00-{trace_id.zfill(32)}-{_span_id()}-00"}


def _span_id() -> str:
    """An all-zero span id is invalid."""
    return f"{secrets.randbelow(2**64 - 1) + 1:016x}"
