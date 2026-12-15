"""The spend scope of one request, through which its model calls reserve their cost before
they are sent.

A request that pays for its model calls sets a `SpendScope` in `SPEND_SCOPE` for the length of
the request. The `/v2` answer route sets it (`dfo_apis.v2.limits.spend`). With a scope set,
`LLM._fetch_text`, `jev_client.ask` and the Gemini decision binder's `decide` reserve the most
a call can cost before sending it and settle the reservation to the call's usage afterwards.
`LLM._fetch_text` sends its call within the output-token limit the reservation priced. A call whose outcome or usage is unknown, because
it failed after it was sent or its reply reported no usage, keeps its reservation. A call that
was never sent settles to nothing. With no scope set the clients reserve nothing and send what
they always sent.

The scope's implementation sits above Search, so this module has only its interface.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True, kw_only=True)
class SpendHold:
    """A reservation made for one call of `model`: the output tokens per output that the
    reservation priced, and the scope's record of the reservation."""

    model: str
    max_output_tokens: int
    reservation: object


class SpendScope(Protocol):
    """Reservations and settlements of one request's model calls."""

    async def reserve(
        self, *, model: str, input_tokens: int, outputs: int = 1, calls: int = 1
    ) -> SpendHold:
        """Reserve the most `calls` calls of `model` can cost: `input_tokens` of input over
        them all, and the model's output-token limit `outputs` times. A refusal raises, and
        the call is not sent."""
        ...

    async def settle(
        self, hold: SpendHold, *, input_tokens: int, output_tokens: int, calls: int
    ) -> None:
        """Correct `hold` to what the calls cost, once. Zero tokens and zero calls release
        it."""
        ...


SPEND_SCOPE: ContextVar[SpendScope | None] = ContextVar("spend_scope", default=None)


def active_scope() -> SpendScope | None:
    """The request's spend scope, or `None` when the request reserves nothing."""
    return SPEND_SCOPE.get()


async def release(scope: SpendScope, hold: SpendHold) -> None:
    """Settle `hold` to nothing, for calls that were never sent."""
    await scope.settle(hold, input_tokens=0, output_tokens=0, calls=0)
