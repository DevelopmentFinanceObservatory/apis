"""Request-bound state for Graph's version 1 doors."""

from fastapi import Request

from dfo_apis.graph.operations.node import NODE_ADMISSION_STATE, NODE_MEMBERSHIP_SLOT
from dfo_apis.graph.reads.deps import GraphDeps, GraphRuntime
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.platform.web.state import StateNotSet


def published_membership(request: Request) -> MembershipPolicy | None:
    """The membership policy the surface's lifespan published, or `None` where none is."""
    try:
        return NODE_MEMBERSHIP_SLOT(request)
    except StateNotSet:
        return None


def request_runtime(request: Request, deps: GraphDeps) -> GraphRuntime:
    """The v1 runtime, sharing the generation-keyed admission cache across requests."""
    held: tuple[GraphDeps, Admission] | None = getattr(
        request.app.state, NODE_ADMISSION_STATE, None
    )
    if held is None or held[0] is not deps:
        held = (
            deps,
            Admission(deps.graph, graph_executor=deps.dcp_executor, generation=deps.generation),
        )
        setattr(request.app.state, NODE_ADMISSION_STATE, held)
    return GraphRuntime(deps, published_membership(request), held[1])
