from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Header, Request

from dfo_apis.datasets.admission.principals import Grant, Principal, Principals
from dfo_apis.presentation.doors.components import WRITE_TOKEN_HEADER
from dfo_apis.presentation.store.shares import ShareRecord
from dfo_data_tools.assembler.core.write_token import write_token_matches


class WriteTokenRequired(Exception):
    """A replace or delete has no write token. Maps to 403 `write_token_required`."""

    def __init__(self, share_id: str) -> None:
        self.share_id = share_id
        super().__init__(
            f"replacing or deleting share {share_id!r} needs its write token in "
            f"{WRITE_TOKEN_HEADER}"
        )


class WriteTokenInvalid(Exception):
    """The token sent is not the share's, or the share has none. Maps to 403
    `write_token_invalid`."""

    def __init__(self, share_id: str) -> None:
        self.share_id = share_id
        super().__init__(
            f"the {WRITE_TOKEN_HEADER} sent does not grant changing share {share_id!r}; send "
            "the write_token its create returned"
        )


class ShareImportNotPermitted(Exception):
    """The caller lacks the `share_import` grant. Maps to 403 `share_import_not_permitted`."""

    def __init__(self, *, presented: bool) -> None:
        self.presented = presented
        detail = "the share import is restricted to its first-party principal"
        if not presented:
            detail = f"no principal header was presented; {detail}"
        super().__init__(detail)


def _share_import_gate(principals: Principals) -> Callable[[Request], Principal]:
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


WriteTokenHeader = Annotated[str | None, Header(alias=WRITE_TOKEN_HEADER)]


def authorise_share_write(share: ShareRecord, *, presented: str | None) -> None:
    """Refuse a replace or delete of `share` unless `presented` is its write token.

    Raises:
        WriteTokenRequired: No token was sent.
        WriteTokenInvalid: The token is not the share's, or the share has none.
    """
    if presented is None:
        raise WriteTokenRequired(share.id)
    if not write_token_matches(presented=presented, stored_digest=share.write_token_sha256):
        raise WriteTokenInvalid(share.id)
