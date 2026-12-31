"""Routes 1 and 2, the service document and the contract, both in the `short` cache class,
and the first-party catalogue operation.

The service document names the graph release the process serves, when its id has the
contract's release grammar, the formats and request caps the contract publishes, and the limits
per tier this process applies (`limits.ledger.tier_limits`). The question cap is Search's
`max_query_chars`, the cap v1 enforces. The other caps have no setting yet and are the contract's
starting values (`x-input-bounds`). `limits` also carries the response caps a client sizes
against: the parts of an answer (`answer_parts`), the series of one version facts body
(`series_page`) and the scope option id grammar (`scope_option_id`). `deprecations` lists the
operations under notice (`deprecations.deprecations`). Route 1 does not take a
query parameter, and a `view=` answers `400 request_invalid` naming the parameter.

`GET /internal/presentation/catalogue` (`catalogue_router`) serves the component catalogue the
process renders with, in the `no-store` class. It and the other first-party operations admit
only a caller whose principal holds the `refresh` grant, which the website and `ai` both send
(`first_party_route_class`, over `callers.admit_operation`). Before reading the request, they
refuse a request with no principal proof with `401 unauthenticated` and a proof without the
grant with `403 forbidden`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.routing import APIRoute

from dfo_apis.contract import document, input_bounds
from dfo_apis.datasets.admission.principals import (
    Grant,
    Principal,
    Principals,
    granted_route_class,
)
from dfo_apis.search.models.request import PARSED_MAX_CODE_PARTS
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.callers import admit_operation
from dfo_apis.v2.deprecations import NoticeSettings, deprecations
from dfo_apis.v2.limits.ledger import tier_limits
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_names import PUBLIC_OPTION_ID_PATTERN
from dfo_apis.v2.versions import SERIES_PAGE_SIZE

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import ReleaseService

STABILITY = "preview"
CATALOGUE_PATH = "/internal/presentation/catalogue"
_DATA_PATH = "/v2/datasets/{id}/versions/{cv}/data"


class ServedRelease:
    """The process's graph release service, acquired for the life of the `/v2` app, so route 1
    names the release a swap has moved to."""

    def __init__(self) -> None:
        self._service: ReleaseService | None = None

    @asynccontextmanager
    async def lifespan(self, _app: FastAPI) -> AsyncGenerator[None]:
        from dfo_data_tools.release.serving.service import (
            get_release_service,
            release_release_service,
        )

        service = await asyncio.to_thread(get_release_service)
        self._service = service
        try:
            yield
        finally:
            self._service = None
            release_release_service(service)

    def release_id(self) -> str | None:
        """The served release's id, or `None` outside the lifespan."""
        return None if self._service is None else self._service.snapshot().release_id


def _data_formats() -> list[str]:
    """The `format=` values route 11 takes."""
    for parameter in document()["paths"][_DATA_PATH]["get"]["parameters"]:
        if parameter.get("name") == "format":
            return list(parameter["schema"]["enum"])
    raise LookupError(f"the contract's GET {_DATA_PATH} has no format parameter")


def service_document(
    *,
    release_id: str | None,
    question_characters: int,
    catalogue: Mapping[str, Any] | None = None,
    notices: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    """The body of `GET /v2`. `release` is the served graph release's digest, left out only
    outside the lifespan, when no release is bound. `catalogue` is left out while none is
    loaded."""
    body: dict[str, Any] = {"stability": STABILITY}
    if release_id is not None:
        body["release"] = release_id
    body["formats"] = _data_formats()
    body["caps"] = {**input_bounds(), "question_characters": question_characters}
    body["limits"] = tier_limits() | {
        "answer_parts": PARSED_MAX_CODE_PARTS,
        "series_page": SERIES_PAGE_SIZE,
        "scope_option_id": PUBLIC_OPTION_ID_PATTERN,
    }
    if catalogue is not None:
        body["catalogue"] = catalogue
    body["deprecations"] = list(notices)
    return body


def refuse_view(request: Request) -> None:
    """Refuse a `view=` query parameter, which no `/v2` route takes.

    Raises:
        ProblemError: `400 request_invalid` naming `view`.
    """
    if "view" in request.query_params:
        raise ProblemError(
            "request_invalid", parameter="view", detail="No /v2 route takes a view parameter."
        )


def first_party_route_class(
    principals: Callable[[], Principals], *, grant: Grant = Grant.refresh
) -> type[APIRoute]:
    """The route class of the first-party operations: each request is admitted by
    `callers.admit_operation` over the principals `principals` returns, before FastAPI reads
    the request.

    Raises:
        ProblemError: `401 unauthenticated` for a request with no principal proof, and
            `403 forbidden` for a proof without the requested grant.
    """

    def check(request: Request) -> Principal:
        return admit_operation(request, principals=principals(), grant=grant)

    return granted_route_class(check)


@cache
def _presentation_release() -> dict[str, object]:
    """The same baked catalogue used to render components in this process."""
    from dfo_apis.presentation.components.selection import (
        CHART_PAYLOAD_BYTES,
        ROW_ENVELOPE_BYTES,
        ROW_LIMIT,
    )
    from dfo_apis.presentation.reads.release import release_document
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry

    served = release_document(BakedReleaseRegistry().pinned())
    return {
        **served,
        "limits": {
            **cast("Mapping[str, int]", served["limits"]),
            "MAX_COMPONENT_ROWS": ROW_LIMIT,
            "MAX_ENVELOPE_BYTES": ROW_ENVELOPE_BYTES,
            "MAX_CHART_PAYLOAD_BYTES": CHART_PAYLOAD_BYTES,
        },
    }


def service_router(
    *,
    release_id: Callable[[], str | None],
    catalogue: Callable[[], Mapping[str, Any] | None] = lambda: None,
) -> APIRouter:
    """Routes 1 and 2. `release_id` returns the id of the release the process serves, and
    `catalogue` what its search holds (`search.service_catalogue`). Route 2
    serves the app's `state.openapi_bytes`, the document `mount.build_v2_app` cuts to the
    operations it mounts."""
    router = APIRouter()
    notices = deprecations(NoticeSettings().notices)

    @router.get("/v2")
    def get_service(request: Request) -> Response:
        refuse_view(request)
        # Search's settings validate the environment as their module loads, so a `/v2` app
        # built without Search's environment, as in a test, imports them only when it serves.
        from dfo_apis.search.runtime.config import settings as search_settings

        body = service_document(
            release_id=release_id(),
            question_characters=search_settings().max_query_chars,
            catalogue=catalogue(),
            notices=notices,
        )
        content = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        return cached_response(request, content, CacheClass.SHORT)

    @router.get("/v2/openapi.json")
    def get_openapi(request: Request) -> Response:
        return cached_response(request, request.app.state.openapi_bytes, CacheClass.SHORT)

    return router


def catalogue_router(*, principals: Callable[[], Principals]) -> APIRouter:
    """`GET /internal/presentation/catalogue`, admitting a principal of `principals` with the
    `refresh` grant (`first_party_route_class`)."""
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(CATALOGUE_PATH, include_in_schema=False)
    def get_catalogue(request: Request) -> Response:
        content = json.dumps(
            _presentation_release(), ensure_ascii=False, separators=(",", ":")
        ).encode()
        return cached_response(request, content, CacheClass.NO_STORE)

    return router
