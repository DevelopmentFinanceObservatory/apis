"""Typed errors for the SDMX client.

Messages are matched by substring to typed subclasses. A body-byte cap takes precedence over HTTP
error mapping.
"""

from __future__ import annotations

from typing import Literal


class SdmxClientError(Exception):
    """Base class for every error this client raises."""


class SdmxQueryError(SdmxClientError):
    """A request rejected before HTTP."""


class SdmxTransportError(SdmxClientError):
    """An `httpx.RequestError`, such as a connection failure or timeout."""


class SdmxHttpError(SdmxClientError):
    """A non-2xx response. `upstream_status` is `None` for errors raised by the client itself."""

    def __init__(self, message: str, *, upstream_status: int | None) -> None:
        status_text = (
            str(upstream_status)
            if upstream_status is not None
            else "none (rejected client-side before any HTTP call)"
        )
        super().__init__(f"SDMX request failed with status {status_text}: {message}")
        self.upstream_status = upstream_status
        self.message = message


class SdmxResponseError(SdmxClientError):
    """A 2xx response that is not the expected SDMX format.

    Some deployments answer `/data` with 200 `{}` until Envoy routes SDMX.
    """

    def __init__(self, message: str, *, upstream_status: int | None = None) -> None:
        super().__init__(message)
        self.upstream_status = upstream_status


class SdmxMissingFilterError(SdmxHttpError):
    """The mixer reports a missing `variableMeasured` filter."""


class SdmxUnsupportedFilterError(SdmxHttpError):
    """The mixer rejects a filter or availability component."""


class SdmxContainmentFilterError(SdmxHttpError):
    """A containment filter lacks `containedInPlace+` or `typeOf`."""


class SdmxIncompatibleVariablesError(SdmxHttpError):
    """Variables in one request resolve to different entity-role sets."""


class SdmxRoleCeilingError(SdmxHttpError):
    """A variable exceeds the mixer's limit of 3 entity roles."""


class SdmxUnexpectedResponseShapeError(SdmxHttpError):
    """An HTML WAF or proxy challenge."""


class SdmxCapExceededError(SdmxClientError):
    """A read exceeded a caller's row, byte or availability-value cap.

    `observed` is a lower bound for rows and bytes. `list_open` means the capped bytes of an
    `/availability` answer stop inside its list; other bodies past the cap say nothing of the data's
    size.
    """

    def __init__(
        self,
        message: str,
        *,
        cap_kind: Literal["rows", "bytes", "values"],
        cap: int,
        observed: int,
        list_open: bool = False,
    ) -> None:
        super().__init__(message)
        self.cap_kind = cap_kind
        self.cap = cap
        self.observed = observed
        self.list_open = list_open
