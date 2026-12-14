"""The spend scope of one `/v2` answer, which makes its caller's reservations in the
`SpendLedger`.

The answer route builds a `RequestSpend` for its caller and sets it for the length of the
request with `spending`. Search's model clients find it there
(`dfo_apis.search.runtime.clients.spend`) and reserve the maximum cost of every call through it,
priced from `PRICES`. Nothing else sets a scope, so a `/v1` request reserves nothing.

The ledger is synchronous, so every reservation and settlement runs in a worker thread. The
ledger's store borrows a pooled connection within `SPEND_BORROW_TIMEOUT_S`, so a wait for the
pool fails as `LedgerUnavailable` within the ledger's bound and the call is not sent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE, SpendHold
from dfo_apis.stores.database.provider import shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, SpendLedger
from dfo_apis.v2.limits.prices import SpendSettings, cost_micros, price_of
from dfo_apis.v2.problems import ProblemError

SPEND_BORROW_TIMEOUT_S = 0.05


def live_ledger(settings: SpendSettings | None = None) -> SpendLedger:
    """A ledger over the process's shared pool, borrowing within `SPEND_BORROW_TIMEOUT_S`."""
    store = LiveDatasetStore(connections=shared_pool(), borrow_timeout=SPEND_BORROW_TIMEOUT_S)
    return SpendLedger(store=store, settings=settings or SpendSettings())


@dataclass(frozen=True, slots=True, kw_only=True)
class _Held:
    reservation: Reservation


class RequestSpend:
    """One request's reservations, made for `caller` in `ledger`.

    `reserved_micros` is what the request has reserved, `spent_micros` what its settled calls
    cost, and `open_micros` what it reserved and has not settled: calls in flight, and calls
    whose outcome is unknown, which keep their reservation. `refusal` is the first refusal the
    ledger raised, kept so the route answers it even where code between the route and the
    model call caught it.
    """

    def __init__(self, *, ledger: SpendLedger, caller: V2Caller) -> None:
        self._ledger = ledger
        self.caller = caller
        self.reserved_micros = 0
        self.spent_micros = 0
        self.open_micros = 0
        self.refusal: ProblemError | None = None

    @property
    def tier(self) -> Tier:
        return self.caller.tier

    async def reserve(
        self, *, model: str, input_tokens: int, outputs: int = 1, calls: int = 1
    ) -> SpendHold:
        """Reserve the most the calls can cost (`SpendScope.reserve`).

        Raises:
            UnpricedModel: the price table has no row for `model`.
            SpendExhausted, CountExhausted, LedgerUnavailable: the ledger refused.
        """
        price = price_of(model)
        amount = cost_micros(
            price,
            input_tokens=input_tokens,
            output_tokens=outputs * price.max_output_tokens,
            calls=calls,
        )
        try:
            reservation = await asyncio.to_thread(self._ledger.reserve, self.caller, amount)
        except ProblemError as refused:
            if self.refusal is None:
                self.refusal = refused
            raise
        self.reserved_micros += amount
        self.open_micros += amount
        return SpendHold(
            model=model,
            max_output_tokens=price.max_output_tokens,
            reservation=_Held(reservation=reservation),
        )

    async def settle(
        self, hold: SpendHold, *, input_tokens: int, output_tokens: int, calls: int
    ) -> None:
        """Correct `hold` to what the calls cost (`SpendScope.settle`)."""
        held = hold.reservation
        assert isinstance(held, _Held)
        actual = cost_micros(
            price_of(hold.model),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            calls=calls,
        )
        self.open_micros -= held.reservation.amount_micros
        self.spent_micros += actual
        await asyncio.to_thread(self._ledger.settle, held.reservation, actual)


@contextmanager
def spending(scope: RequestSpend) -> Generator[RequestSpend]:
    """Make `scope` the spend scope of the code run inside, and of the tasks it starts."""
    token = SPEND_SCOPE.set(scope)
    try:
        yield scope
    finally:
        SPEND_SCOPE.reset(token)


__all__ = ["SPEND_BORROW_TIMEOUT_S", "RequestSpend", "live_ledger", "spending"]
