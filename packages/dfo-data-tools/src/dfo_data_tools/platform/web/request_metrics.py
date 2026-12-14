"""Emit request metrics after the entire ASGI response, including streamed frames."""

import logging
from time import monotonic
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics

_START = monotonic()
_INSTANCE = uuid4().hex
_LOG = logging.getLogger(__name__)


class RequestMetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        metrics = RequestMetrics()
        token = current_metrics.set(metrics)
        status = 500
        first_byte = last_byte = None

        async def observe(message: Message) -> None:
            nonlocal status, first_byte, last_byte
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                if message.get("body") and first_byte is None:
                    first_byte = round((monotonic() - metrics.started) * 1000)
                if not message.get("more_body"):
                    last_byte = round((monotonic() - metrics.started) * 1000)

        try:
            await self.app(scope, receive, observe)
        finally:
            current_metrics.reset(token)
            with metrics.lock:
                reads, omitted = metrics.reads.copy(), metrics.omitted
            log_event(
                _LOG,
                logging.INFO,
                "request_metrics",
                trace_id=scope.get("state", {}).get("trace_id"),
                route=getattr(scope.get("route"), "path", None),
                status=status,
                instance_id=_INSTANCE,
                instance_age_ms=round((metrics.started - _START) * 1000),
                first_byte_ms=first_byte,
                last_byte_ms=last_byte,
                wall_ms=round((monotonic() - metrics.started) * 1000),
                upstream_reads=reads,
                omitted_reads=omitted,
                search=metrics.fields,
            )
