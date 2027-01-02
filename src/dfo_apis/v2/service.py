"""Routes 1 and 2, the service document and the contract, and the first-party catalogue operation.

Limits with no setting are the contract's starting values (`x-input-bounds`). The first-party
operations admit only a principal with the `refresh` grant, checked before the request is read.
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
from dfo_apis.v2.scope_names import PUBLIC_OPTION_ID_PATTERN
from dfo_apis.v2.versions import SERIES_PAGE_SIZE

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import ReleaseService

STABILITY = "preview"
CATALOGUE_PATH = "/internal/presentation/catalogue"
_DATA_PATH = "/v2/datasets/{id}/versions/{cv}/data"


class ServedRelease:
    """Held for the life of the app, so route 1 names the release a swap has moved to."""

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
        return None if self._service is None else self._service.snapshot().release_id


def _data_formats() -> list[str]:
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


def first_party_route_class(
    principals: Callable[[], Principals], *, grant: Grant = Grant.refresh
) -> type[APIRoute]:
    """Admit each request before FastAPI reads it.

    Raises:
        ProblemError: `401 unauthenticated` without a principal proof, `403 forbidden` without
            the grant.
    """

    def check(request: Request) -> Principal:
        return admit_operation(request, principals=principals(), grant=grant)

    return granted_route_class(check)


@cache
def _presentation_release() -> dict[str, object]:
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
    router = APIRouter()
    notices = deprecations(NoticeSettings().notices)

    @router.get("/v2")
    def get_service(request: Request) -> Response:
        # Search's settings validate the environment on import, so a `/v2` app built without it, as
        # in a test, imports them only when it serves.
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
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(CATALOGUE_PATH, include_in_schema=False)
    def get_catalogue(request: Request) -> Response:
        content = json.dumps(
            _presentation_release(), ensure_ascii=False, separators=(",", ":")
        ).encode()
        return cached_response(request, content, CacheClass.NO_STORE)

    return router
