"""Runtime failures shared by Graph readers."""

from enum import Enum

from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    DcpExecutorShutDown,
    GraphDepsNotSet,
)


class RuntimeFailure(Enum):
    NOT_READY = "the Graph surface has not finished starting; retry"
    BUSY = "the Graph surface is busy; retry"
    SHUTTING_DOWN = "the Graph surface is shutting down; retry"


def runtime_failure(exc: BaseException) -> RuntimeFailure | None:
    if isinstance(exc, GraphDepsNotSet):
        return RuntimeFailure.NOT_READY
    if isinstance(exc, DcpExecutorSaturated):
        return RuntimeFailure.BUSY
    if isinstance(exc, DcpExecutorShutDown):
        return RuntimeFailure.SHUTTING_DOWN
    return None
