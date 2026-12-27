"""Import website share records through the migration job's first-party route.

`PUT /api/presentation/shares/{share_id}/import` stores a website share under its id, for
the website's share migration job (`dfo_apis.presentation.store.share_import`). It admits one caller, the
value of `PRESENTATION_SHARE_IMPORT_PRINCIPAL` in the principal header, checked before the body
is read; another caller, and every caller while the principal is unset, refuses 403
`share_import_not_permitted`. The body is the share's export line less its `id`, plus
`write_token_sha256`, the hex digest of the website's write token, or null for a
guest's share. It pins the frames the share shows as an operator's import does, spending no
limit or budget, and stores a payload that shows withdrawn data as given, which every read
withholds. It answers 201 `{id, imported: true}` when it stores the share and 200 with
`imported` false when an earlier import stored it, with the same kind, `created_at` and digest,
taken down since or not; the first import wins, so other content answers 200 too. An id already used by another share or by this share under another digest, or a
digest already used by another share, returns 409
`share_id_taken`. Neither pins anything. A body that is not such a line refuses 400 `request_invalid`, a card
revision absent from this service 404 `not_found`, and a frame that cannot be pinned
`frame_unavailable`, as a create does.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Annotated

from fastapi import APIRouter, Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.datasets.admission.principals import Grant, Principal, Principals, granted_route_class
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.shares import operations
from dfo_apis.presentation.shares.operations import SharesDepsDep, SharesUnavailable
from dfo_apis.presentation.store.share_import import (
    ShareImport,
    SlotDrawsNoFrame,
    import_website_share,
)
from dfo_apis.presentation.store.shares import ShareIdTaken
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_apis.presentation.wire.openapi_examples import SHARE_IMPORT_BODY, ShareIdPath
from dfo_apis.presentation.wire.path_params import PathParamInvalid, require_share_id
from dfo_apis.presentation.wire.refusals import FRAME_UNAVAILABLE_EXEMPLARS
from dfo_apis.presentation.wire.routes import (
    SHARE_IMPORT_PATH,
    SHARES_ENDPOINT,
    door_registry_endpoints,
)
from dfo_data_tools.assembler.core.errors import RevisionNotFound
from dfo_data_tools.assembler.core.ports import DraftNotFound, FrameUnavailable
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.wire.problem import ProblemSpec, refused

_NO_PRINCIPALS = Principals(header="x-dfo-principal", secrets=())


class ShareImportResponse(BaseModel):
    """`PUT /api/presentation/shares/{share_id}/import`'s 201 and 200 body."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="the share's id, 8 letters and digits, as the path names it")
    imported: bool = Field(
        description="true when this call stored the share, false when an earlier import had"
    )


class ShareImportNotPermitted(Exception):
    """The caller lacks the `share_import` grant. Maps to 403 `share_import_not_permitted`."""

    def __init__(self, *, presented: bool) -> None:
        self.presented = presented
        detail = "the share import is restricted to its first-party principal"
        if not presented:
            detail = f"no principal header was presented; {detail}"
        super().__init__(detail)


def share_import_gate(principals: Principals) -> Callable[[Request], Principal]:
    """The check the import route runs before FastAPI reads its body: the caller must have
    `share_import` under `principals`.

    Raises:
        ShareImportNotPermitted: The caller lacks the grant.
    """

    def check(request: Request) -> Principal:
        principal = principals.parse(request)
        if Grant.share_import not in principal.grants:
            raise ShareImportNotPermitted(presented=principal.presented is not None)
        return principal

    return check


_IMPORT_EXCEPTION_TYPES = (
    ShareImportNotPermitted,
    SlotDrawsNoFrame,
    ShareIdTaken,
    PathParamInvalid,
    DraftNotFound,
    RevisionNotFound,
    FrameUnavailable,
    SharesUnavailable,
    PresentationStoreUnavailable,
    DatasetsStoreUnavailable,
    RequestValidationError,
)

_IMPORT_EXEMPLARS = (
    ShareImportNotPermitted(presented=False),
    SlotDrawsNoFrame(index=0, component_id="cmp_a", revision=1),
    ShareIdTaken("Ab3dEf7h"),
    PathParamInvalid(name="share_id", value="exemplar"),
    DraftNotFound(subject_kind="component", subject_id="cmp_exemplar"),
    RevisionNotFound(component_id="cmp_exemplar", revision=1, detail="exemplar"),
    *FRAME_UNAVAILABLE_EXEMPLARS,
    SharesUnavailable(),
    PresentationStoreUnavailable("exemplar"),
    PresentationStoreUnavailable("exemplar", sqlstate="42601"),
    DatasetsStoreUnavailable("exemplar"),
    DatasetsStoreUnavailable("exemplar", sqlstate="23503"),
    RequestValidationError(
        [{"loc": ("body", "slots"), "msg": "Field required", "type": "missing"}], body={}
    ),
)


def classify_share_import_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, ShareImportNotPermitted):
        return refused("share_import_not_permitted", detail=str(exc), retryable=False)
    return operations.classify_shares_exception(exc)


async def put_share_import(
    share_id: ShareIdPath,
    body: Annotated[ShareImport, Body(openapi_examples=SHARE_IMPORT_BODY)],
    deps: SharesDepsDep,
) -> Response:
    require_share_id(share_id)

    def job() -> Response:
        imported = import_website_share(
            share_id,
            body,
            share_store=deps.share_store,
            revision_store=deps.revision_store,
            frame_store=deps.import_frame_store,
        )
        return JSONResponse(
            {"id": share_id, "imported": imported},
            status_code=201 if imported else 200,
            headers={"Cache-Control": "no-store"},
        )

    return await operations.run_share_job(deps, job)


def add_share_import_route(router: APIRouter, *, principals: Principals | None) -> None:
    """Register the retained migration route at its existing address."""
    effective_principals = principals if principals is not None else _NO_PRINCIPALS
    router.add_api_route(
        SHARE_IMPORT_PATH,
        put_share_import,
        methods=["PUT"],
        status_code=201,
        response_model=ShareImportResponse,
        responses={
            200: {
                "description": "An earlier import stored this share, which is left as it is.",
                "model": ShareImportResponse,
            }
        },
        route_class_override=granted_route_class(share_import_gate(effective_principals)),
        description="Store one of the website's shares under its own id, for the website's "
        "share migration job. Admits the share import principal alone. The body is the "
        "share's export line less its id, plus write_token_sha256. Pins the frames the share "
        "shows, spending no allowance. 201 when stored, 200 when an earlier import stored it.",
    )


def build_share_import_door(
    *,
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]],
    principals: Principals | None,
) -> DoorContribution:
    """Serve the migration route with the same share stores used by private reads."""
    router = APIRouter()
    add_share_import_route(router, principals=principals)
    return DoorContribution(
        router=router,
        registry_endpoints=door_registry_endpoints(router),
        classify=classify_share_import_exception,
        exception_types=_IMPORT_EXCEPTION_TYPES,
        endpoint_exemplars={SHARES_ENDPOINT: _IMPORT_EXEMPLARS},
        lifespan=lifespan,
    )
