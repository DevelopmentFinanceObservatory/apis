"""The identity version a request issues: 1 on `/api`, 2 on `/v2`.

Each surface states its version at its edge, in the middleware that runs the whole request:
Search's `Surface.request_scope` (`search.engine.app.search_surface`) on `/api`, and `Issuing`
on the `/v2` app (`dfo_apis.v2.mount.build_v2_app`). A streamed answer keeps it until its last
byte, and the tasks and worker threads that copy the request's context read it. Work without
a route states it with `issuing`.

The value has no default, so work that states none fails (`IssuedVersionUnstated`). It does
not follow `DFO_V2_IDENTITY` (`runtime.opens_new_definitions`).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

type IdentityVersion = Literal["spec1", 2]

_ISSUED: ContextVar[IdentityVersion] = ContextVar("issued_identity_version")


class IssuedVersionUnstated(RuntimeError):
    """Code that issues an identity ran where no surface or job stated its version."""


@contextmanager
def issuing(version: IdentityVersion) -> Generator[None]:
    """Issue identities of `version` in the block."""
    token = _ISSUED.set(version)
    try:
        yield
    finally:
        _ISSUED.reset(token)


def issued_version() -> IdentityVersion:
    """The identity version the running request or job issues.

    Raises:
        IssuedVersionUnstated: nothing stated one (`issuing`).
    """
    try:
        return _ISSUED.get()
    except LookupError:
        raise IssuedVersionUnstated(
            "no identity version is stated: run this inside issuing(...)"
        ) from None


def admits_version_2() -> bool:
    """Whether a version 2 identity may be read here: everywhere but in a request that issues
    version 1, whose caller holds none."""
    return _ISSUED.get(None) != "spec1"


class Issuing:
    """Run each HTTP request of `app` issuing identities of `version`."""

    def __init__(self, app: ASGIApp, *, version: IdentityVersion) -> None:
        self.app = app
        self.version = version

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with issuing(self.version):
            await self.app(scope, receive, send)
