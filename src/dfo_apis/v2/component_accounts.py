"""Private account operations for the website's verified service identity."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dfo_apis.datasets.admission.principals import Grant, Principal, granted_route_class
from dfo_apis.datasets.runtime.config import PrincipalSource
from dfo_apis.datasets.serving.builds.component_retention import ReservationCancelled
from dfo_apis.datasets.serving.builds.keeping import KeepUnfinished
from dfo_apis.presentation.components.accounts import delete_account, move_guest
from dfo_apis.presentation.components.write import EditConflict, IntentAbandoned
from dfo_apis.presentation.store.v2_components import SubjectInactive
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.access import valid_subject
from dfo_apis.v2.api_keys import AccountSubject, KeyId
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.limits.ledger import key_count_key
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime

MOVE_GUEST = "/internal/components/move-guest"
DELETE_ACCOUNT = "/internal/components/delete-account"
KEY_USAGE = "/internal/accounts/key-usage"
RESET_KEY_USAGE = "/internal/accounts/reset-key-usage"
KEYS_MAX = 500
"""The keys one usage request names, as many as the website lists on a page."""


class _Counted(BaseModel):
    """The accounts and keys whose calls of the UTC day are read or reset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accounts: Annotated[tuple[AccountSubject, ...], Field(max_length=KEYS_MAX)] = ()
    keys: Annotated[tuple[KeyId, ...], Field(max_length=KEYS_MAX)] = ()

    def caller_keys(self) -> list[str]:
        return [*self.accounts, *(key_count_key(key) for key in self.keys)]


def account_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
    writes: bool,
) -> APIRouter:
    """Account cleanup stays available while writes are frozen."""

    def authorize(request: Request) -> Principal:
        principal = datasets().principals.parse(request)
        if (
            principal.source is not PrincipalSource.ACCOUNT
            or not principal.service_account
            or Grant.component_accounts not in principal.grants
        ):
            raise ProblemError("forbidden", detail="The website account service is required.")
        return principal

    router = APIRouter(route_class=granted_route_class(authorize))
    read = json_body()

    async def subjects(request: Request, *, move: bool) -> dict[str, str]:
        body = await read(request)
        fields = {"user", "guest"} if move else {"user"}
        if (
            not isinstance(body, dict)
            or body.keys() != fields
            or not valid_subject(body["user"], guest=False)
            or body["user"] == "website"
            or (move and not valid_subject(body["guest"], guest=True))
        ):
            raise ProblemError(
                "request_invalid",
                detail="Supply the website user and, for a move, the guest subject.",
            )
        return body

    async def counted(request: Request) -> _Counted:
        try:
            return _Counted.model_validate(await read(request))
        except ValidationError:
            raise ProblemError(
                "request_invalid", detail=f"Supply up to {KEYS_MAX} accounts and keys."
            ) from None

    @router.post(KEY_USAGE, include_in_schema=False)
    async def key_usage(request: Request) -> Response:
        asked = await counted(request)
        used = await asyncio.to_thread(datasets().ledger().calls_today, asked.caller_keys())
        return json_response(
            {
                "accounts": {account: used.get(account, 0) for account in asked.accounts},
                "keys": {key: used.get(key_count_key(key), 0) for key in asked.keys},
            }
        )

    @router.post(RESET_KEY_USAGE, include_in_schema=False)
    async def reset_key_usage(request: Request) -> Response:
        asked = await counted(request)
        await asyncio.to_thread(datasets().ledger().reset_calls, asked.caller_keys())
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @router.post(DELETE_ACCOUNT, include_in_schema=False)
    async def remove(request: Request) -> Response:
        data = await subjects(request, move=False)
        result = await asyncio.to_thread(
            delete_account,
            presentation=presentation(),
            datasets=datasets().store,
            user=data["user"],
        )
        return json_response(asdict(result))

    @router.post(MOVE_GUEST, include_in_schema=False)
    async def move(request: Request) -> Response:
        if not writes:
            raise ProblemError("service_unavailable", detail="Guest moves are paused.")
        data = await subjects(request, move=True)
        runtime = datasets()
        copies = runtime.build_services.copies
        if copies is None:
            raise ProblemError("service_unavailable", detail="The component store is not ready.")
        try:
            result = await asyncio.to_thread(
                move_guest,
                presentation=presentation(),
                datasets=runtime.store,
                copies=copies,
                guest=data["guest"],
                user=data["user"],
            )
        except SubjectInactive:
            raise ProblemError(
                "subject_inactive", detail="The account or guest is no longer active."
            ) from None
        except (EditConflict, IntentAbandoned, KeepUnfinished, ReservationCancelled):
            raise ProblemError("service_unavailable", detail="Retry the guest move.") from None
        return json_response(asdict(result))

    return router
