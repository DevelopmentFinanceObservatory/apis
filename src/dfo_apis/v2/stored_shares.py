"""Private operations on shares that predate component pages.

The service grant admits the website. Only the original write token authorises
a snapshot or deletion. Creation uses the caller's existing limit and the
website's token for idempotent retries, including a retry during rollback.
"""

import asyncio
import logging
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Header, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel

from dfo_apis.contract import code_rules
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.presentation.components.mapping import card_answers
from dfo_apis.presentation.shares import operations as shares
from dfo_apis.presentation.shares.models import CreateAnswerShareBody
from dfo_apis.presentation.shares.search_parts import DatasetNotCarriedOver
from dfo_apis.presentation.shares.slots import HISTORY_PAGE_DEFAULT, HISTORY_PAGE_MAX, SlotFormat
from dfo_apis.presentation.store.ids import SHARE_ID_PATTERN
from dfo_apis.presentation.store.shares import ShareNotFound
from dfo_apis.presentation.wire.headers import WRITE_TOKEN_HEADER
from dfo_apis.presentation.wire.path_params import PathParamInvalid
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.components import saved_drawing, search_part_references
from dfo_apis.v2.known import not_carried_over
from dfo_apis.v2.limits.ledger import READ_HEAVY_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.service import first_party_route_class
from dfo_data_tools.assembler.core.ports import EditConflict
from dfo_data_tools.assembler.pipeline.export_component import export_component_data
from dfo_data_tools.platform.wire.problem import log_problem

logger = logging.getLogger(__name__)

_COLLECTION = "/internal/presentation/shares"
_SHARE = _COLLECTION + "/{share_id}"
_SLOT = _SHARE + "/slots/{slot}"
OwnerToken = Annotated[str | None, Header(alias=WRITE_TOKEN_HEADER)]
Slot = Annotated[int, Path(ge=1)]


class Pin(BaseModel):
    """The frame and optional card a viewer saw when it asked for a download."""

    spec_id: str | None = None
    content_version: str | None = None
    component_id: str | None = None
    revision: int | None = None


class Download(Pin):
    format: SlotFormat = "json"
    bundle: bool = False


_REDRAW_REFUSALS = frozenset({"binding_invalid", "constraint_violation", "resource_exhausted"})
"""Refusals of a stored chart that this release can no longer draw. No share operation of the
contract lists them, so the answer is `request_invalid` with the code as its cause."""


@contextmanager
def _operation(request: Request, runtime: DatasetsRuntime):
    try:
        with runtime.request_scope():
            yield shares.SHARES_DEPS_SLOT(request)
    except (ProblemError, RequestValidationError):
        raise
    except ShareNotFound:
        # A missing route or slot cannot prove that the owner can discard the write token.
        raise ProblemError("not_found", cause="share_not_found") from None
    except DatasetNotCarriedOver as exc:
        raise not_carried_over(exc.dataset_id) from None
    except PathParamInvalid as exc:
        raise ProblemError("request_invalid", parameter=exc.name) from None
    except Exception as exc:
        failure = shares.classify_shares_exception(exc)
        if failure is None:
            raise
        log_problem(failure, exc, logger=logger, context="Stored share refused")
        code = failure.code
        reason = failure.cause.code if failure.cause else None
        if reason == "revoked":
            code = "version_withdrawn"
        elif code.startswith("write_token_"):
            code = "forbidden"
        elif code == "frame_expired":
            code = "version_expired"
        elif reason == "expired":
            # The website then shares a canvas or a conversation with the figures the page holds.
            code = "not_found"
        elif code in _REDRAW_REFUSALS:
            code = "request_invalid"
        elif code not in code_rules():
            if failure.retryable:
                code = "service_unavailable"
            elif failure.status == 404:
                code = "not_found"
            else:
                code = "request_invalid"
        params = {}
        if reason:
            params["frame_reason"] = reason
        if failure.issues:
            params["share_issues"] = [
                issue.model_dump(include={"pointer", "member"}, exclude_none=True)
                for issue in failure.issues
                if issue.pointer is not None
            ]
        raise ProblemError(
            code,
            cause=failure.code if failure.code != code else None,
            params=params or None,
            pointer=failure.pointer,
            headers=failure.headers,
        ) from None


async def withdraw_with_token(
    request: Request,
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    component_id: str,
    token: str,
) -> tuple[str, ...]:
    """Take down the version 1 share that `component_id` names, by its own id or by its page's,
    for the holder of its write token. Returns the cache tags of what it withdrew.

    Raises:
        ProblemError: `404 not_found` where no share has the id, and `403 forbidden` for
            another token, or where an account owns the page.
    """

    def read() -> tuple[str, str | None, bool]:
        with presentation.transaction() as tx:
            row = tx.fetch_one(
                "SELECT m.old_id, m.comp_id, c.owner_kind FROM presentation.v2_component_map m "
                "JOIN presentation.v2_component c ON c.id = m.comp_id "
                "WHERE m.kind = 'share' AND (m.old_id = %s OR m.comp_id = %s) LIMIT 1",
                (component_id, component_id),
            )
        if row is None:
            return component_id, None, False
        return cast(str, row["old_id"]), cast(str, row["comp_id"]), row["owner_kind"] is not None

    share_id, page_id, owned = await asyncio.to_thread(read)
    if page_id is None and not SHARE_ID_PATTERN.fullmatch(share_id):
        raise ProblemError("not_found")
    with _operation(request, runtime) as deps:
        try:
            if owned:
                raise EditConflict(share_id)
            await shares.delete_share(share_id, deps, token)
        except EditConflict:
            raise ProblemError(
                "forbidden",
                detail="An account owns this page. Withdraw it with a token of that account.",
            ) from None
    return (share_id, page_id) if page_id else (share_id,)


def stored_shares_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
    principals: Callable[[], Principals],
) -> APIRouter:
    """Expose the website operations without the public share importer or sample."""
    router = APIRouter(route_class=first_party_route_class(principals), include_in_schema=False)

    @router.post(_COLLECTION)
    async def create(request: Request, body: CreateAnswerShareBody) -> Response:
        with _operation(request, datasets()) as deps:
            if not body.write_token:
                raise ProblemError("request_invalid", pointer="/write_token")
            if (
                body.kind == "search"
                and body.answer is None
                and search_part_references(body.payload) is None
            ):
                raise ProblemError(
                    "request_invalid",
                    pointer="/payload/parts",
                    detail="A search share needs its parts, each with a part_index of its own.",
                )
            return await shares.create_answer_share(body, request, deps, private_reply=True)

    @router.delete(_SHARE)
    async def delete(request: Request, share_id: str, token: OwnerToken = None) -> Response:
        with _operation(request, datasets()) as deps:
            return await shares.delete_share(share_id, deps, token)

    @router.post(_SHARE + "/snapshot")
    async def snapshot(request: Request, share_id: str, token: OwnerToken = None) -> Response:
        with _operation(request, datasets()) as deps:
            return await shares.post_share_snapshot(
                share_id, request, deps, token, private_reply=True
            )

    @router.get(_SHARE + "/history")
    async def history(
        request: Request,
        share_id: str,
        limit: Annotated[int, Query(ge=1, le=HISTORY_PAGE_MAX)] = HISTORY_PAGE_DEFAULT,
        before: str | None = None,
    ) -> Response:
        runtime = datasets()
        await runtime.admission.admit(request, READ_HEAVY_CLASS)
        with _operation(request, runtime) as deps:
            return await shares.read_share_history(share_id, deps, limit, before)

    @router.get(_SLOT)
    async def slot_card(
        request: Request,
        share_id: str,
        slot: Slot,
        pin: Annotated[Pin, Query()],
        if_none_match: Annotated[str | None, Header()] = None,
    ) -> Response:
        runtime = datasets()
        await runtime.admission.admit(request, READ_HEAVY_CLASS)
        with _operation(request, runtime) as deps:
            return await shares.read_share_slot_card(
                share_id,
                deps,
                slot,
                pin.spec_id,
                pin.content_version,
                pin.component_id,
                pin.revision,
                if_none_match,
            )

    @router.get(_SLOT + "/data")
    async def slot_data(
        request: Request,
        share_id: str,
        slot: Slot,
        download: Annotated[Download, Query()],
        if_none_match: Annotated[str | None, Header()] = None,
    ) -> Response:
        runtime = datasets()
        await runtime.admission.admit(request, READ_HEAVY_CLASS)
        with _operation(request, runtime) as deps:
            return await shares.read_share_slot_data(
                share_id,
                replace(deps, card_answers=partial(card_answers, presentation())),
                slot,
                download.format,
                download.bundle,
                download.spec_id,
                download.content_version,
                download.component_id,
                download.revision,
                if_none_match,
            )

    @router.get("/internal/presentation/components/{component_id}/legacy/data")
    async def export_original(
        request: Request,
        component_id: str,
        revision: Annotated[int, Query(ge=1, le=2_147_483_647)],
        format_: Annotated[Literal["csv", "xlsx", "parquet"], Query(alias="format")] = "csv",
        bundle: bool = True,
    ) -> Response:
        runtime = datasets()
        await runtime.admission.admit(request, READ_HEAVY_CLASS)
        with _operation(request, runtime) as deps:

            def export() -> Response:
                drawing, _ = saved_drawing(
                    store=presentation(),
                    component_id=component_id,
                    revision=revision,
                    runtime=runtime,
                )
                if drawing["component_id"] != component_id or drawing["revision"] != revision:
                    raise ProblemError("not_found")
                file = export_component_data(
                    component_id=component_id,
                    revision=revision,
                    format=format_,
                    bundle=bundle,
                    revision_store=deps.revision_store,
                    frame_store=deps.frame_store,
                    site_url=deps.site.public_site_url,
                    linked=bundle and card_answers(presentation(), component_id, revision),
                )
                return Response(
                    file.data,
                    media_type=file.media_type,
                    headers={
                        "Content-Disposition": artifact_content_disposition(file.file_name),
                        "Cache-Control": "no-store",
                    },
                )

            return await shares.run_share_job(deps, export)

    return router
