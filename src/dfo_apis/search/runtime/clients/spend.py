"""The spend scope through which a request's model calls reserve their cost before sending.

The `/v2` answer route sets a metering scope; every other entry sets `UNMETERED`. The variable has
no default, so a path that loses the context raises instead of calling a model for free. A sent call
with unknown usage is charged its full reservation. Only provider faults are left out of a caller's
cap, since a question can cause any other failure.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Protocol

import httpx


@dataclass(frozen=True, slots=True, kw_only=True)
class SpendHold:
    """A reservation for calls of `model`."""

    model: str
    max_output_tokens: int | None
    per_call_micros: int
    reservation: object


class SpendScope(Protocol):
    async def reserve(
        self,
        *,
        model: str,
        input_tokens: int,
        outputs: int = 1,
        calls: int = 1,
        capped: bool,
        output_tokens: int | None = None,
    ) -> SpendHold:
        """Reserve the most `calls` calls can cost. A refusal raises and the call is not sent.

        `capped` states that the client sends the output limit with the call, which a model billed
        per output token requires. `input_tokens` is the total over all the calls.
        """
        ...

    def output_cap(self, model: str, *, output_tokens: int | None = None) -> int | None:
        """The output limit a capped call is sent with, or None. Single-flighted calls key on it."""
        ...

    async def settle(
        self,
        hold: SpendHold,
        *,
        input_tokens: int,
        output_tokens: int,
        calls: int,
        unmeasured: int = 0,
    ) -> None:
        """Correct `hold` to what the calls cost, once. Zero tokens and zero calls release it.

        `unmeasured` counts calls whose reply reported no usage, which keep their reserved share.
        """
        ...

    def provider_failed(self, hold: SpendHold, *, calls: int = 1) -> None:
        """Note calls the provider failed after they were sent: they stay charged but outside the
        caller's cap.
        """
        ...

    def for_service(self) -> SpendScope:
        """The scope for calls the service makes for itself beside this request."""
        ...


class Unmetered(Enum):
    """The scope of a request whose model calls reserve nothing."""

    UNMETERED = "unmetered"


UNMETERED: Literal[Unmetered.UNMETERED] = Unmetered.UNMETERED

SPEND_SCOPE: ContextVar[SpendScope | Unmetered] = ContextVar("spend_scope")


class NoSpendScope(RuntimeError):
    """A model call ran outside every spend scope, so it is not sent."""

    def __init__(self) -> None:
        super().__init__(
            "a model call ran outside any spend scope; set a SpendScope or UNMETERED at the "
            "request's entry"
        )


def active_scope() -> SpendScope | None:
    """The request's spend scope, None when `UNMETERED`.

    Raises:
        NoSpendScope: no scope was set.
    """
    try:
        scope = SPEND_SCOPE.get()
    except LookupError:
        raise NoSpendScope from None
    return None if scope is UNMETERED else scope


def service_scope() -> SpendScope | Unmetered:
    """The scope a comparison call reserves in.

    Raises:
        NoSpendScope: no scope was set.
    """
    scope = active_scope()
    return UNMETERED if scope is None else scope.for_service()


@contextmanager
def unmetered() -> Generator[None]:
    token = SPEND_SCOPE.set(UNMETERED)
    try:
        yield
    finally:
        SPEND_SCOPE.reset(token)


def is_provider_status(status: int, *, writes_output: bool) -> bool:
    """Whether `status` is a failure no question brings about. 408 and 504 count only for a model
    that writes no output.
    """
    if status in (408, 504):
        return not writes_output
    return status in (401, 402, 403, 429) or status >= 500


def is_provider_fault(
    failure: BaseException, *, status: int | None = None, writes_output: bool
) -> bool:
    """Whether the provider failed a sent call. A local timeout is the client's to judge."""
    if status is not None:
        return is_provider_status(status, writes_output=writes_output)
    return isinstance(failure, httpx.NetworkError | httpx.RemoteProtocolError)


async def release(scope: SpendScope, hold: SpendHold) -> None:
    await scope.settle(hold, input_tokens=0, output_tokens=0, calls=0)
