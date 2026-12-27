"""Version 1 Graph members routes."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Path, Query, Request, Response

from dfo_apis.graph.doors import routing
from dfo_apis.graph.doors.context import published_membership, request_runtime
from dfo_apis.graph.doors.node import classify_node_exception, graph_read_problem
from dfo_apis.graph.doors.pagination import limit_openapi, page_limit
from dfo_apis.graph.operations.members import (
    _MEMBERSHIP_KINDS,
    MEMBERS_PAGE_DEFAULT,
    MEMBERS_PAGE_MAX,
    ListRequestInvalid,
    MembershipUnavailable,
    MembersPage,
    MembersRelation,
    NodeTypesUnread,
    RelationLacked,
    RootEntry,
    Roots,
    _facet_filter,
    catalogue_lists,
    code_roots,
    members_failure,
    membership_policy,
    membership_roots,
    read_members_page,
)
from dfo_apis.graph.operations.node import (
    DcidTooLong,
    NodeNotHeld,
)
from dfo_apis.graph.reads.deps import (
    GraphDepsDep,
)
from dfo_apis.graph.wire.openapi_examples import (
    AS_OF,
    MEMBERS_DCID,
    MEMBERS_PROJECTION,
    MEMBERS_RELATION,
)
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    DEFAULT_PROJECTION,
    Projection,
)
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints
from dfo_data_tools.platform.web.static_response import gapped_public_json
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_members_exception(exc: BaseException) -> ProblemSpec | None:
    failure = members_failure(exc)
    if failure is None:
        return None
    exc = failure
    if isinstance(exc, ListRequestInvalid):
        return ProblemSpec(
            status=400,
            code="request_invalid",
            detail=str(exc),
            pointer=exc.pointer,
            retryable=False,
        )
    if isinstance(exc, MembershipUnavailable | NodeTypesUnread):
        return ProblemSpec(status=503, code="service_unavailable", detail=str(exc), retryable=True)
    if isinstance(exc, DcidTooLong | NodeNotHeld | GraphDeadlineExceededError):
        # The node read that tells a stored node from an unheld one refuses as the node route does.
        return classify_node_exception(exc)
    if isinstance(exc, GraphReadError):
        return graph_read_problem(exc)._replace(
            log=f"Graph members door's DCP read failed: {exc}", log_traceback=True
        )
    return None


async def list_members(
    dcid: Annotated[str, Path(openapi_examples=MEMBERS_DCID)],
    request: Request,
    deps: GraphDepsDep,
    relation: Annotated[MembersRelation, Query(openapi_examples=MEMBERS_RELATION)],
    cursor_token: Annotated[str | None, Query(alias="cursor")] = None,
    projection: Annotated[Projection | None, Query(openapi_examples=MEMBERS_PROJECTION)] = None,
    as_of: Annotated[date | None, Query(openapi_examples=AS_OF)] = None,
    source: str | None = None,
    unit: str | None = None,
    measurement_method: str | None = None,
) -> Response:
    if len(dcid) > routing.DCID_MAX_LENGTH:
        raise DcidTooLong(len(dcid))
    limit = page_limit(request, default=MEMBERS_PAGE_DEFAULT, maximum=MEMBERS_PAGE_MAX)
    if relation in _MEMBERSHIP_KINDS:
        projection = projection or DEFAULT_PROJECTION
    elif projection is not None:
        raise ListRequestInvalid("/projection", f"the {relation} list takes no projection")
    elif as_of is not None:
        raise ListRequestInvalid("/as_of", f"the {relation} list takes no as_of date")
    filters = {"source": source, "unit": unit, "measurement_method": measurement_method}
    if relation != "facets" and (
        named := next((name for name, value in filters.items() if value is not None), None)
    ):
        raise ListRequestInvalid(f"/{named}", f"the {relation} list takes no {named} filter")
    where = _facet_filter(source, unit, measurement_method)
    page, transient = await read_members_page(
        request_runtime(request, deps),
        dcid,
        relation,
        projection=projection,
        as_of=as_of,
        where=where,
        page_token=cursor_token,
        page_size=limit,
    )
    return gapped_public_json(page.model_dump(mode="json"), request, transient_gap=transient)


async def list_roots(request: Request) -> Response:
    index = get_index()
    catalogue = current_catalogue()
    lists = catalogue_lists(catalogue.build_id)
    policy = membership_policy(published_membership(request))
    roots = Roots(
        code_systems=code_roots(index),
        groups=membership_roots(policy, "group"),
        regions=membership_roots(policy, "region"),
        sources=[
            RootEntry(ref=ref, label=label, count=len(lists.datasets_by_source[ref]))
            for ref, label in sorted(lists.sources.items())
        ],
        built_from={
            "code_index": index.stamp.content_hash,
            "origin_catalogue": catalogue.build_id,
            "membership": "+".join(sorted({m.authority.version for m in policy})),
        },
    )
    return gapped_public_json(roots.model_dump(mode="json"), request, transient_gap=False)


def build_members_door() -> DoorContribution:
    """The members and roots routes. Mount this door ahead of the node door."""
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI. The handlers' responses pass
    # through.
    router.add_api_route(
        "/api/graph/node/{dcid:dcid}/members",
        list_members,
        methods=["GET"],
        response_model=MembersPage,
        openapi_extra=limit_openapi(default=MEMBERS_PAGE_DEFAULT, maximum=MEMBERS_PAGE_MAX),
    )
    router.add_api_route("/api/graph/roots", list_roots, methods=["GET"], response_model=Roots)
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(
            router,
            {
                "/api/graph/node/{dcid:dcid}/members": "graph.members",
                "/api/graph/roots": "graph.roots",
            },
        ),
        classify=classify_members_exception,
        exception_types=(
            ListRequestInvalid,
            RelationLacked,
            MembershipUnavailable,
            NodeTypesUnread,
            DcidTooLong,
            NodeNotHeld,
            GraphDeadlineExceededError,
            GraphReadError,
        ),
        exception_exemplars=(
            ListRequestInvalid("/cursor", "exemplar"),
            RelationLacked("exemplar/dcid", "codes"),
            MembershipUnavailable(),
            NodeTypesUnread("exemplar/dcid"),
            DcidTooLong(routing.DCID_MAX_LENGTH + 1),
            NodeNotHeld("exemplar/dcid"),
            GraphDeadlineExceededError("exemplar"),
            GraphReadError("exemplar", upstream_status=404),
        ),
    )
