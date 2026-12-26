"""Refusals shared by Graph reads."""

from __future__ import annotations

from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    DcpExecutorShutDown,
    GraphDepsNotSet,
)
from dfo_data_tools.platform.wire.problem import BACKPRESSURE_HEADERS, ProblemSpec


def classify_runtime_exception(exc: BaseException) -> ProblemSpec | None:
    """Classify requests that arrive before the lifespan publishes `GRAPH_DEPS_SLOT`, reads
    refused because every DCP-read worker is busy, and reads submitted after teardown shut
    the DCP-read executor down."""
    if isinstance(exc, GraphDepsNotSet):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="the Graph surface has not finished starting; retry",
            retryable=True,
        )
    if isinstance(exc, DcpExecutorSaturated):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="the Graph surface is busy; retry",
            retryable=True,
            headers=BACKPRESSURE_HEADERS,
        )
    if isinstance(exc, DcpExecutorShutDown):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="the Graph surface is shutting down; retry",
            retryable=True,
        )
    return None
