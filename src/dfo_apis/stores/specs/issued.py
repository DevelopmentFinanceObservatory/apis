"""Identity versions and the wire identity admission context.

Search receives the version it issues as an explicit argument from each route or job.
The admission context remains for Pydantic validators: under
version 1 they reject version 2 fields, while `/v2` and internal readers may validate them.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

type IdentityVersion = Literal["spec1", 2]

_ADMISSION: ContextVar[IdentityVersion] = ContextVar("identity_admission_version")


def validate_identity_version(version: IdentityVersion) -> None:
    """Reject an identity version the engine cannot issue."""
    if version != "spec1" and (type(version) is not int or version != 2):
        raise ValueError(f"unsupported identity version: {version!r}")


@contextmanager
def admitting(version: IdentityVersion) -> Generator[None]:
    """Set the wire identity versions accepted by model validation in this block."""
    validate_identity_version(version)
    token = _ADMISSION.set(version)
    try:
        yield
    finally:
        _ADMISSION.reset(token)


def admits_version_2() -> bool:
    """Whether Pydantic may accept version 2 identity fields at this boundary."""
    return _ADMISSION.get(None) != "spec1"


class IdentityAdmission:
    """Run each HTTP request with its wire identity admission policy."""

    def __init__(self, app: ASGIApp, *, version: IdentityVersion) -> None:
        self.app = app
        self.version = version

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with admitting(self.version):
            await self.app(scope, receive, send)
