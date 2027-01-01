"""Errors for `GraphClient` reads.

A `GraphNotAdvancingError` or `GraphOmittedDcidsError` in the cause chain marks a failure a later
read would not clear. Caller subclasses must keep the constructor signature.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol


class ReadErrorFactory(Protocol):
    def __call__(self, *args: object, upstream_status: int | None = None) -> Exception: ...


class CapErrorFactory(Protocol):
    def __call__(
        self, message: str, *, cap_kind: Literal["bytes"], cap: int, observed: int
    ) -> Exception: ...


class GraphReadError(Exception):
    """Read failure from transport, HTTP, JSON or paging.

    `upstream_status` is `None` when no response arrived. `retry_after` is set by `GraphClient`
    after construction, so that subclasses keep their constructor.
    """

    retry_after: float | None = None

    def __init__(self, *args: object, upstream_status: int | None = None) -> None:
        super().__init__(*args)
        self.upstream_status = upstream_status


class GraphDeadlineExceededError(GraphReadError):
    """The caller's deadline has passed. A timeout with budget left stays an ordinary failure."""


class GraphNotAdvancingError(GraphReadError):
    """A paged read whose `nextToken` repeats, runs past its page cap or keeps giving empty pages."""

    def __init__(
        self,
        *args: object,
        dcid: str,
        property: str,
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(*args, upstream_status=upstream_status)
        self.dcid = dcid
        self.property = property


class GraphOmittedDcidsError(GraphReadError):
    """The graph leaves `dcids` out of a response and of the scoped re-request, so a retry would
    too.
    """

    def __init__(
        self, *args: object, dcids: Sequence[str], upstream_status: int | None = None
    ) -> None:
        super().__init__(*args, upstream_status=upstream_status)
        self.dcids = tuple(dcids)


class GraphCapExceededError(Exception):
    """The decoded body exceeds `max_bytes`. `observed` is a lower bound on its size."""

    def __init__(
        self, message: str, *, cap_kind: Literal["bytes"], cap: int, observed: int
    ) -> None:
        super().__init__(message)
        self.cap_kind = cap_kind
        self.cap = cap
        self.observed = observed
