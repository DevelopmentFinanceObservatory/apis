"""Admit callers of the Presentation render routes.

The render routes admit the `refresh` grant, from `LIVE_REFRESH_PRINCIPAL` in secret mode
or a verified service account in account mode. `LiveRefreshPrincipal` applies the same
credential policy as the Datasets frame refresh route.

This module imports no door, so a door on either surface can use it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

from fastapi import Request
from fastapi.routing import APIRoute

from dfo_apis.datasets.admission.principals import (
    Grant,
    Principal,
    Principals,
    RefreshNotPermitted,
    granted_route_class,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_data_tools.platform.wire.codes import registered_status
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_live_refresh_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, RefreshNotPermitted):
        status = registered_status(exc.code)
        return ProblemSpec(status=status, code=exc.code, detail=str(exc), retryable=False)
    return None


@dataclass(frozen=True)
class LiveRefreshPrincipal:
    """The refresh grant resolver for the Presentation render routes."""

    header: str
    principal: str = field(repr=False)
    _resolver: Principals | None = field(default=None, repr=False)

    @classmethod
    def resolve(
        cls,
        *,
        settings: DatasetsBuildSettings,
        principal_header: str | None = None,
        principal: str | None = None,
    ) -> Self:
        """Read the same refresh credential policy as the Datasets frame refresh door."""
        secret = principal if principal is not None else settings.live_refresh_principal
        resolver = Principals.resolve(
            settings=settings,
            principal_header=principal_header,
            publish=frozenset(),
            pin=frozenset(),
            refresh=frozenset({secret}),
            share_import=frozenset(),
            verify=frozenset(),
        )
        return cls(
            header=resolver.header,
            principal=secret,
            _resolver=replace(
                resolver,
                accounts={Grant.refresh: resolver.accounts.get(Grant.refresh, frozenset())},
            ),
        )

    def admit(self, request: Request) -> Principal:
        """Check the caller from the headers alone, before a door reads the body.

        Raises:
            RefreshNotPermitted: The request does not name the live-refresh principal.
        """
        resolver = self._resolver or Principals(
            header=self.header, secrets=((self.principal, Grant.refresh),)
        )
        return resolver.require(Grant.refresh)(request)

    def route_class(self) -> type[APIRoute]:
        """A route class that runs `admit` before FastAPI validates the path or reads a body."""
        return granted_route_class(self.admit)


__all__ = [
    "LiveRefreshPrincipal",
    "RefreshNotPermitted",
    "classify_live_refresh_exception",
]
