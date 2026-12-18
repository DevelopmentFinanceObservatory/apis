"""The spend scope of one `/v2` answer, which makes its caller's reservations in the
`SpendLedger`, and counts the answer's parts with them.

The answer route builds a `RequestSpend` for its caller and the parts its body asks, and sets it
for the length of the request with `spending`. Search's model clients find it there
(`dfo_apis.search.runtime.clients.spend`) and reserve the maximum cost of every call through it,
priced from `PRICES`. The first reservation adds the parts not yet counted to the caller's
daily `answer` count in the same statement, so a count and its reservation are written together
or not at all. Parts no reservation counted, in an answer that did not make a model call or parts the
answer has past those its body asked, are counted before the answer delivers them (`count_to`).

Every part counted is a reservation. When the answer ends, on every path, the route settles the count
to the parts it delivered (`settle_parts`), which takes back every part counted past them from
the day that counted it. So an answer that fails, is cut, or delivers nothing is charged only
what it delivered.

That first reservation is the request's admission. A sibling call that reserves while it is
being written waits for its outcome before writing its reservation. A refusal raises the same
`ProblemError` in every sibling, so none is sent, and an admission written lets every one go on to
its reservation. A failed admission leaves the next reservation to admit the request.

A reservation runs in a worker thread that a cancellation does not stop. A call cancelled before
it was sent waits for its reservation to finish and settles it to nothing. The parts it counted
stay reserved until the answer settles them. A call sent whose outcome is unknown keeps its
reservation.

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
from collections import Counter
from collections.abc import Coroutine, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE, SpendHold
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, SpendLedger
from dfo_apis.v2.limits.prices import (
    SpendSettings,
    TokenPrice,
    UnpricedModel,
    cost_micros,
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
    counted in the caller's daily `answer` count. `pending_parts` are the parts the next
    reservation counts, and `counted_parts` the parts counted so far, reserved until
    `settle_parts`.

    `reserved_micros` is what the request has reserved, `spent_micros` what its settled calls
    cost, `open_micros` what it reserved and has not settled: calls in flight, and calls whose
    outcome is unknown, which keep their reservation. `overshoot_micros` is what settled calls
    cost past their reservations. `refusal` is the first refusal the ledger raised, kept so the
    route answers it even where code between the route and the model call caught it.
    `skipped_settles` counts the settlements and part releases the ledger skipped on a store
    fault, every one of which keeps its full reservation until the UTC day row expires.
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
        self.skipped_settles = 0
        # The parts counted, by the UTC day that counted them.
        self._counted: Counter[date] = Counter()
        # The outcome of the reservation that admits the request: `None` until one is
        # written, or after one failed; then a future that ends with no exception once it is
        # written, or with its failure.
        self._admission: asyncio.Future[None] | None = None

    @property
    def tier(self) -> Tier:
        return self.caller.tier

    def for_service(self) -> RequestSpend:
        """The scope of calls the service makes for itself beside this answer
        (`SpendScope.for_service`): reserved in the first-party tier, counting no parts."""
        return RequestSpend(ledger=self._ledger, caller=SERVICE_CALLER)

    def output_cap(self, model: str) -> int | None:
        """The output-token limit a capped call of `model` is sent with (`SpendScope.output_cap`):
        its price row's, or `None` when the table has no row for it or the row bills no output."""
        try:
            price = price_of(model)
        except UnpricedModel:
            return None
        return price.max_output_tokens if price.bills_output else None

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
        counted to the caller's daily `answer` count in the same statement. A reservation made
        while the request's admission is being written waits for its outcome (module
        docstring).

        Raises:
            ProblemError: `model_unavailable` when the price table has no row for `model`, or
                its row bills output per token and the client does not send a cap.
            SpendExhausted, CountExhausted, LedgerUnavailable: the ledger refused this
                reservation, or the admission it waited for.
            CancelledError: the call was cancelled. A reservation the ledger made is settled
                to nothing.
        """
        try:
            price = price_of(model)
            if price.bills_output and not capped:
                raise UnboundedCall(model)
            amount = _reserve_micros(price, input_tokens=input_tokens, outputs=outputs, calls=calls)
        except (UnpricedModel, UnboundedCall) as unpriced:
            logger.error("refused a model call: %s", unpriced)
            raise self._refused(
                ProblemError(
                    "model_unavailable", detail="model spend could not be priced; retry later"
                )
            ) from unpriced
        admitting = await self._admission_turn()
        parts, self.pending_parts = self.pending_parts, 0
        writing = asyncio.ensure_future(
            asyncio.to_thread(self._ledger.reserve, self.caller, amount, parts=parts)
        )
        try:
            reservation = await asyncio.shield(writing)
        except asyncio.CancelledError:
            await _finish(self._release_unsent(writing, parts, admitting=admitting))
            raise
        except Exception as failed:
            self.pending_parts += parts
            if admitting:
                self._admission_failed(failed)
            if isinstance(failed, ProblemError):
                raise self._refused(failed) from None
            raise
        if admitting:
            self._admitted()
        self._counted[reservation.day] += parts
        self.reserved_micros += amount
        self.open_micros += amount
        return SpendHold(
            model=model,
            max_output_tokens=price.max_output_tokens,
            per_call_micros=math.ceil(amount / calls) if calls else amount,
            reservation=_Held(reservation=reservation),
        )

    async def _admission_turn(self) -> bool:
        """Whether this reservation admits the request. A reservation made while another is
        admitting it waits for that outcome, and raises its failure.

        Raises:
            ProblemError: the admission it waited for was refused.
        """
        admission = self._admission
        if admission is None:
            self._admission = asyncio.get_running_loop().create_future()
            return True
        if not admission.done():
            # `wait` leaves the shared future running when this caller is cancelled.
            await asyncio.wait([admission])
        failure = admission.exception()
        if failure is None:
            return False
        if isinstance(failure, ProblemError):
            raise self._refused(failure)
        raise failure

    def _admitted(self) -> None:
        if self._admission is not None and not self._admission.done():
            self._admission.set_result(None)

    def _admission_failed(self, failure: Exception) -> None:
        """End the admission with `failure` for the siblings waiting on it, and leave the next
        reservation to admit the request."""
        admission, self._admission = self._admission, None
        if admission is not None and not admission.done():
            admission.set_exception(failure)
            admission.exception()  # Retrieved, so an admission no sibling awaited logs nothing.

    async def _release_unsent(
        self, writing: asyncio.Future[Reservation], parts: int, *, admitting: bool
    ) -> None:
        """Settle the reservation `writing` makes to nothing once it is written, for a call
        cancelled before it was sent. Parts a failed write did not count wait for the next, and
        parts it counted are reserved. A written admission admits the request."""
        try:
            reservation = await writing
        except Exception as failed:
            self.pending_parts += parts
            if admitting:
                self._admission_failed(failed)
            return
        if admitting:
            self._admitted()
        self._counted[reservation.day] += parts
        self._note_settled(await asyncio.to_thread(self._ledger.settle, reservation, 0))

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
        reservation is a broken bound: it is logged as an overshoot, and the ledger charges
        the reservation (`SpendLedger.settle`)."""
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
            logger.error(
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
        self._note_settled(await asyncio.to_thread(self._ledger.settle, held.reservation, actual))

    def _note_settled(self, written: bool | None) -> None:
        """Count a settlement or release the ledger skipped (`written` False)."""
        if written is False:
            self.skipped_settles += 1

    @property
    def counted_parts(self) -> int:
        """The parts counted in the caller's daily `answer` count so far."""
        return sum(self._counted.values())

    async def count_to(self, parts: int, *, deadline: float | None = None) -> None:
        """Count parts until `parts` are counted, before the answer delivers them. A count the
        store cannot write, or that `deadline`, a `time.monotonic` instant, cuts, is skipped
        (`SpendLedger.count_parts`), and the next `count_to` counts its parts again. The count
        runs in a worker thread that a cancellation does not stop. A cancelled `count_to`
        records the day of a count that thread writes, so `settle_parts` can take it back.

        Raises:
            CountExhausted: the count would pass the tier's daily limit.
        """
        missing = parts - self.counted_parts
        if missing <= 0:
            return
        self.pending_parts = max(0, self.pending_parts - missing)
        counting = asyncio.ensure_future(
            asyncio.to_thread(self._ledger.count_parts, self.caller, missing, deadline=deadline)
        )
        try:
            day = await asyncio.shield(counting)
        except asyncio.CancelledError:
            await _finish(self._record_count(counting, missing))
            raise
        if day is not None:
            self._counted[day] += missing

    async def _record_count(self, counting: asyncio.Future[date | None], parts: int) -> None:
        """Record the day of the count `counting` writes, for a `count_to` cancelled while it
        was written. A refused or skipped count records nothing."""
        try:
            day = await counting
        except Exception:
            return
        if day is not None:
            self._counted[day] += parts

    async def settle_parts(self, delivered: int) -> None:
        """Settle the parts counted to the `delivered` parts, taking back every part counted
        past them from the day that counted it, the latest day first
        (`SpendLedger.release_parts`). Runs to its end even when the caller is cancelled."""
        await _finish(self._release_parts(self.counted_parts - delivered))

    async def _release_parts(self, excess: int) -> None:
        for day in sorted(self._counted, reverse=True):
            if excess <= 0:
                return
            parts = min(excess, self._counted[day])
            excess -= parts
            self._counted[day] -= parts
            if parts:
                self._note_settled(
                    await asyncio.to_thread(self._ledger.release_parts, self.caller, parts, day=day)
                )


class UnboundedCall(LookupError):
    """A client that does not send an output-token cap called a model whose row bills output per
    token, so no reservation bounds the call."""

    def __init__(self, model: str) -> None:
        super().__init__(f"model {model!r} bills output per token and the call sends no cap")


def _reserve_micros(price: TokenPrice, *, input_tokens: int, outputs: int, calls: int) -> int:
    """The most the calls can cost: `input_tokens` over them all and the row's output-token
    limit `outputs` times."""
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
