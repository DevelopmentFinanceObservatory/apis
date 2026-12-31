"""The spend scope of one request, through which its model calls reserve their cost before
they are sent.

Every request that can call a model runs under a scope set in `SPEND_SCOPE` at its entry.
The scope is a `SpendScope` that makes its reservations, which the `/v2` answer route sets
(`dfo_apis.v2.limits.spend`). The other is `UNMETERED`, which the Search surface's request scope, the
eval harness, the catalogue job and the scripts set (`unmetered`). The variable has no default, so a model call
made outside both raises `NoSpendScope` before it is sent. A path that loses the context
cannot call a model for free.

Under a `SpendScope`, `LLM._fetch_text`, `jev_client.ask` and the Gemini decision binder's
`decide` reserve the most a call can cost before sending it and settle the reservation to the
call's usage afterwards. A client states whether it sends an output-token cap with the call
(`capped`). A price row billed per output token admits only a client that does
(`dfo_apis.v2.limits.prices`). `LLM._fetch_text` sends its call within the output-token limit
the reservation priced. A call whose outcome or usage is unknown, because it failed after it
was sent or its reply reported no usage, is charged its full reservation. The client says so when
the provider failed it (`SpendScope.provider_failed`), and one caller's cap then leaves it out. Every
other failure counts against the caller, since a question can bring it about: it can make the model
write until its output limit or the time limit cuts the answer. A call proven never sent
settles to nothing. A retry reserves when it is sent. Under `UNMETERED` the clients reserve nothing and send every call as
configured.

A comparison call that no answer waits on, such as a shadow binder's, reserves through
`service_scope`, the request scope's `for_service` in the first-party tier. Its cost is the
service's, and a refusal of it fails the comparison alone.

The scope's implementation sits above Search, so this module has only its interface.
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
    """A reservation made for calls of `model`: the output tokens per output the reservation
    priced, `None` where the scope prices none; what one call of the reservation reserved,
    `per_call_micros`; and the scope's record of the reservation."""

    model: str
    max_output_tokens: int | None
    per_call_micros: int
    reservation: object


class SpendScope(Protocol):
    """Reservations and settlements of one request's model calls."""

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
        """Reserve the most `calls` calls of `model` can cost: `input_tokens` of input over
        them all, and the output-token limit `outputs` times. The limit is `output_tokens`, the
        call's stage cap, within the model's own limit, or the model's limit when it is `None`.
        `capped` says the client sends the reservation's output-token limit with the call. A refusal raises, and the
        call is not sent. A reservation made while the request is being admitted waits for
        that outcome first."""
        ...

    def output_cap(self, model: str, *, output_tokens: int | None = None) -> int | None:
        """The output-token limit a capped call of `model` at the stage cap `output_tokens` is
        sent with under this scope, as `reserve` prices it, or `None` when it is sent with
        none. Single-flighted calls key on it, so a flight never
        serves a caller whose call would be sent with another configuration."""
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
        """Correct `hold` to what the calls cost, once: `calls` calls with the tokens they
        report, and `unmeasured` more whose usage no reply reports, which keep their reserved
        share. Zero tokens and zero calls release it."""
        ...

    def provider_failed(self, hold: SpendHold, *, calls: int = 1) -> None:
        """Note that the provider failed `calls` calls of `hold` once they were sent, for a cause no
        question brings about (`is_provider_fault`). They keep their reserved share, since the
        provider may bill them, but it does not count toward the caller's cap."""
        ...

    def for_service(self) -> SpendScope:
        """The scope of calls the service makes for itself beside this request, reserved in
        the first-party tier."""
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
    """The request's spend scope, or `None` when the request is `UNMETERED`.

    Raises:
        NoSpendScope: no scope was set.
    """
    try:
        scope = SPEND_SCOPE.get()
    except LookupError:
        raise NoSpendScope from None
    return None if scope is UNMETERED else scope


def service_scope() -> SpendScope | Unmetered:
    """The scope a comparison call beside the request reserves in: `for_service` of the
    request's scope, or `UNMETERED` when the request is.

    Raises:
        NoSpendScope: no scope was set.
    """
    scope = active_scope()
    return UNMETERED if scope is None else scope.for_service()


@contextmanager
def unmetered() -> Generator[None]:
    """Run the code inside, and the tasks it starts, `UNMETERED`."""
    token = SPEND_SCOPE.set(UNMETERED)
    try:
        yield
    finally:
        SPEND_SCOPE.reset(token)


def is_provider_status(status: int, *, writes_output: bool) -> bool:
    """Whether `status`, a provider's answer to a sent call, is a failure no question brings about:
    our key, credit or rate refused, or a server error. A 408 or 504, the provider's own timeout,
    is one only of a model that writes no output, since a question can make a model write until
    time runs out."""
    if status in (408, 504):
        return not writes_output
    return status in (401, 402, 403, 429) or status >= 500


def is_provider_fault(
    failure: BaseException, *, status: int | None = None, writes_output: bool
) -> bool:
    """Whether the provider failed a sent call for a cause no question brings about: it answered
    `status` (`is_provider_status`), or broke the connection. A call that timed out here is the
    client's to judge."""
    if status is not None:
        return is_provider_status(status, writes_output=writes_output)
    return isinstance(failure, httpx.NetworkError | httpx.RemoteProtocolError)


async def release(scope: SpendScope, hold: SpendHold) -> None:
    """Settle `hold` to nothing, for calls that were never sent."""
    await scope.settle(hold, input_tokens=0, output_tokens=0, calls=0)
