"""The spend scope of one `/v2` answer, which makes its caller's reservations in the
`SpendLedger`, and counts the answer's parts with them.

The answer route builds a `RequestSpend` for its caller and the parts its body asks, and sets it
for the length of the request with `spending`. Search's model clients find it there
(`dfo_apis.search.runtime.clients.spend`) and reserve the maximum cost of every call through it,
priced from `PRICES`. The first reservation adds the parts not yet counted to the caller's
daily `answer` count in the same statement, so a count and its reservation are written together
or not at all. Parts no reservation counted, in an answer that did not make a model call or parts the
answer has past those its body asked, are counted when the answer is emitted (`count_pending`).

A reservation runs in a worker thread that a cancellation does not stop. A call cancelled before
it was sent waits for its reservation to finish and settles it to nothing. The parts it counted
stay counted. A call sent whose outcome is unknown keeps its reservation.

`for_service` is the scope of comparison calls the service makes beside the answer: the same
ledger, the first-party tier, and the scope's refusals.

The ledger is synchronous, so every reservation and settlement runs in a worker thread. The
ledger's store borrows a pooled connection within `SPEND_BORROW_TIMEOUT_S`, so a wait for the
pool fails as `LedgerUnavailable` within the ledger's bound and the call is not sent. The
process builds one live ledger (`live_ledger`), which keeps one borrow of the shared pool until
`close_live_ledger` releases it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import threading
from collections.abc import Coroutine, Generator
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE, SpendHold
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, SpendLedger
from dfo_apis.v2.limits.prices import (
    FlatPrice,
    ModelPrice,
    SpendSettings,
    TokenPrice,
    UnpricedModel,
    cost_micros,
    max_cost_micros,
    price_of,
)
from dfo_apis.v2.problems import ProblemError

logger = logging.getLogger(__name__)

SPEND_BORROW_TIMEOUT_S = 0.25

_live: SpendLedger | None = None
_live_lock = threading.Lock()


def live_ledger() -> SpendLedger:
    """The process's ledger over the shared pool, borrowing connections within
    `SPEND_BORROW_TIMEOUT_S`. The first call builds it and borrows the pool once."""
    global _live
    with _live_lock:
        if _live is None:
            store = LiveDatasetStore(
                connections=shared_pool(), borrow_timeout=SPEND_BORROW_TIMEOUT_S
            )
            _live = SpendLedger(store=store, settings=SpendSettings())
        return _live


def close_live_ledger() -> None:
    """Drop the process's ledger and release its borrow of the shared pool, if it was built."""
    global _live
    with _live_lock:
        if _live is None:
            return
        _live = None
        close_shared_pool()


SERVICE_CALLER = V2Caller(tier=Tier.FIRST_PARTY, key="service:comparison")
"""The caller comparison calls beside an answer reserve as (`RequestSpend.for_service`)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _Held:
    reservation: Reservation


class RequestSpend:
    """One request's reservations, made for `caller` in `ledger`, and its `parts` not yet
    counted in the caller's daily `answer` count.

    `reserved_micros` is what the request has reserved, `spent_micros` what its settled calls
    cost, `open_micros` what it reserved and has not settled: calls in flight, and calls whose
    outcome is unknown, which keep their reservation. `overshoot_micros` is what settled calls
    cost past their reservations. `refusal` is the first refusal the ledger raised, kept so the
    route answers it even where code between the route and the model call caught it.
    """

    def __init__(self, *, ledger: SpendLedger, caller: V2Caller, parts: int = 0) -> None:
        self._ledger = ledger
        self.caller = caller
        self.pending_parts = parts
        self.reserved_micros = 0
        self.spent_micros = 0
        self.open_micros = 0
        self.overshoot_micros = 0
        self.refusal: ProblemError | None = None

    @property
    def tier(self) -> Tier:
        return self.caller.tier

    def for_service(self) -> RequestSpend:
        """The scope of calls the service makes for itself beside this answer
        (`SpendScope.for_service`): reserved in the first-party tier, counting no parts."""
        return RequestSpend(ledger=self._ledger, caller=SERVICE_CALLER)

    async def reserve(
        self,
        *,
        model: str,
        input_tokens: int,
        outputs: int = 1,
        calls: int = 1,
        capped: bool,
    ) -> SpendHold:
        """Reserve the most the calls can cost (`SpendScope.reserve`), adding the parts not yet
        counted to the caller's daily `answer` count in the same statement.

        Raises:
            ProblemError: `model_unavailable` when the price table has no row for `model`, or
                its row bills output per token and the client does not send a cap.
            SpendExhausted, CountExhausted, LedgerUnavailable: the ledger refused.
            CancelledError: the call was cancelled. A reservation the ledger made is settled
                to nothing.
        """
        try:
            price = price_of(model)
            if isinstance(price, TokenPrice) and price.bills_output and not capped:
                raise UnboundedCall(model)
            amount = _reserve_micros(price, input_tokens=input_tokens, outputs=outputs, calls=calls)
        except (UnpricedModel, UnboundedCall) as unpriced:
            logger.error("refused a model call: %s", unpriced)
            raise self._refused(
                ProblemError(
                    "model_unavailable", detail="model spend could not be priced; retry later"
                )
            ) from unpriced
        parts, self.pending_parts = self.pending_parts, 0
        writing = asyncio.ensure_future(
            asyncio.to_thread(self._ledger.reserve, self.caller, amount, parts=parts)
        )
        try:
            reservation = await asyncio.shield(writing)
        except asyncio.CancelledError:
            await _finish(self._release_unsent(writing, parts))
            raise
        except ProblemError as refused:
            self.pending_parts += parts
            raise self._refused(refused) from None
        except BaseException:
            self.pending_parts += parts
            raise
        self.reserved_micros += amount
        self.open_micros += amount
        return SpendHold(
            model=model,
            max_output_tokens=price.max_output_tokens if isinstance(price, TokenPrice) else None,
            per_call_micros=math.ceil(amount / calls) if calls else amount,
            reservation=_Held(reservation=reservation),
        )

    async def _release_unsent(self, writing: asyncio.Future[Reservation], parts: int) -> None:
        """Settle the reservation `writing` makes to nothing once it is written, for a call
        cancelled before it was sent. Parts a failed write did not count wait for the next."""
        try:
            reservation = await writing
        except Exception:
            self.pending_parts += parts
            return
        await asyncio.to_thread(self._ledger.settle, reservation, 0)

    def _refused(self, refused: ProblemError) -> ProblemError:
        if self.refusal is None:
            self.refusal = refused
        return refused

    async def settle(
        self,
        hold: SpendHold,
        *,
        input_tokens: int,
        output_tokens: int,
        calls: int,
        unmeasured: int = 0,
    ) -> None:
        """Correct `hold` to what the calls cost (`SpendScope.settle`). A cost past the
        reservation is recorded as it is and logged as an overshoot."""
        held = hold.reservation
        assert isinstance(held, _Held)
        reserved = held.reservation.amount_micros
        actual = (
            cost_micros(
                price_of(hold.model),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                calls=calls,
            )
            + unmeasured * hold.per_call_micros
        )
        if actual > reserved:
            self.overshoot_micros += actual - reserved
            logger.warning(
                "a %s call settled past its reservation",
                hold.model,
                extra={
                    "spend_overshoot_micros": actual - reserved,
                    "spend_reserved_micros": reserved,
                    "model": hold.model,
                },
            )
        self.open_micros -= reserved
        self.spent_micros += actual
        await asyncio.to_thread(self._ledger.settle, held.reservation, actual)

    def add_parts(self, parts: int) -> None:
        """Count `parts` more with the next reservation, or when the answer is emitted."""
        self.pending_parts += parts

    async def count_pending(self) -> None:
        """Add the parts no reservation counted to the caller's daily `answer` count, for an
        answer emitted with them. A count the store cannot write is skipped
        (`SpendLedger.count`).

        Raises:
            CountExhausted: the count would pass the tier's daily limit.
        """
        parts, self.pending_parts = self.pending_parts, 0
        if parts > 0:
            await asyncio.to_thread(self._ledger.count, self.caller, parts)


class UnboundedCall(LookupError):
    """A client that does not send an output-token cap called a model whose row bills output per
    token, so no reservation bounds the call."""

    def __init__(self, model: str) -> None:
        super().__init__(f"model {model!r} bills output per token and the call sends no cap")


def _reserve_micros(price: ModelPrice, *, input_tokens: int, outputs: int, calls: int) -> int:
    """The most the calls can cost: for a `TokenPrice` row, `input_tokens` over them all and
    the output-token limit `outputs` times; for a `FlatPrice` row, its per-call bound."""
    if isinstance(price, FlatPrice):
        return max_cost_micros(price, input_tokens=0, calls=calls)
    return cost_micros(
        price,
        input_tokens=input_tokens,
        output_tokens=outputs * price.max_output_tokens,
        calls=calls,
    )


_RELEASING: set[asyncio.Future[None]] = set()
"""Releases of cancelled calls in flight, held so none is collected before it settles."""


async def _finish(release: Coroutine[None, None, None]) -> None:
    """Run `release` to its end, even when the caller is cancelled again while it waits."""
    task = asyncio.ensure_future(release)
    _RELEASING.add(task)
    task.add_done_callback(_RELEASING.discard)
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.shield(task)


@contextmanager
def spending(scope: RequestSpend) -> Generator[RequestSpend]:
    """Make `scope` the spend scope of the code run inside, and of the tasks it starts."""
    token = SPEND_SCOPE.set(scope)
    try:
        yield scope
    finally:
        SPEND_SCOPE.reset(token)


__all__ = [
    "SERVICE_CALLER",
    "SPEND_BORROW_TIMEOUT_S",
    "RequestSpend",
    "UnboundedCall",
    "close_live_ledger",
    "live_ledger",
    "spending",
]
