"""The spend scope of one `/v2` answer, which makes its caller's reservation in the
`SpendLedger`, and counts the answer's parts with it.

The answer route builds a `RequestSpend` for its caller and the parts its body asks, with
`per_answer`, and sets it for the length of the request with `spending`. Search's model
clients find it there (`dfo_apis.search.runtime.clients.spend`) and reserve the maximum cost of
every call through it, priced from `PRICES`.

The answer makes one ledger reservation and one ledger settlement. The first call's
reservation writes the answer's reservation: the most the stages the configured answer runs
can cost, each on its model's row at its stage's cap (`stages.answer_reserve_micros`), or the
call's bound when that is larger.
Every call then draws its bound from what the answer reserved, in memory, and its settlement
gives back what it did not cost, so later calls draw it again. The answer is admitted or
refused whole at that first reservation, before any call is sent. A call whose bound passes
what the answer has left writes one more ledger reservation for the shortfall, logged at
warning, and is refused only when the ledger refuses that reservation. An answer writes its ledger
reservations one at a time, since each states what the answer holds already, which its caller's
cap does not count. Once one of the
answer's reservations is refused, every later call raises that refusal before it is sent.
The parts the question read finds past those the body asked (`found_parts`) are reserved
once, at the first call after the read. When the answer's events end, on
success, failure and cancellation alike, the route closes the scope (`close`), which settles the
reservations once, to what the calls cost. A call whose outcome is unknown, or whose answer the
output-token limit cut, is charged its full draw. Where the provider failed the call
(`provider_failed`), the shared rows alone carry that draw: a provider that did bill the call is
covered by the pool, and an outage does not use up one caller's cap. A question cannot choose such a
failure. It can bring about the others, a cut answer, a timeout of a model that bills its output, and
a call the answer's deadline cancelled, so those count against its caller too, who could otherwise
spend the pool past its own cap. A reservation written after `close` is
settled to nothing at once and its call is refused. An answer's settlement the store refuses
is retried from a held task, with a backoff, for `SETTLE_RETRY_S` from its first attempt. The
retries can end after the reservation's slot is counted out; a settlement made then charges
its cost and releases nothing, so it stays correct. One the store refuses throughout is logged
at error with what it could not record. Only a reservation whose process stops before it
settles, or whose settlement the store refuses throughout, is counted out by its slot
(`ledger.RESERVATION_SLOT_S`). A settlement cancelled, at its first attempt or in its retries,
is logged at error with what the ledger may not record.

The answer's first reservation adds the parts not yet counted to the caller's daily `answer`
count in the same statement, so a count and its reservation are written together or not at
all. Parts no reservation counted, in an answer that did not make a model call or parts the
answer has past those its body asked, are counted before the answer delivers them
(`count_to`).

Every part counted is a reservation. When the answer ends, on every path, the route settles the
count to the parts it delivered (`settle_parts`), which takes back every part counted past them
from the day that counted it. So an answer that fails, is cut, or delivers nothing is charged
only what it delivered.

That first reservation is the request's admission. A sibling call that reserves while it is
being written waits for its outcome before writing or drawing. A refusal raises the same
`ProblemError` in every sibling, so none is sent, and an admission written lets every one go on
to draw. In an answer, a failed admission is the answer's refusal, and every later call
raises it. In a service scope, a failed admission leaves the next reservation to admit the
request.

A ledger reservation runs in a worker thread that a cancellation does not stop. A call cancelled
before it was sent adds what the thread reserved to what the answer has left, and draws nothing.
A call sent whose outcome is unknown is charged its draw.

`for_service` is the scope of comparison calls the service makes beside the answer, such as
a shadow binder's: the same ledger, the first-party tier, and the scope's refusals.
Nothing closes such a scope, so each of its calls reserves its own bound in the spent total
(`SpendLedger.reserve` with `spent`), and its settlement gives back what the call did not cost.
A call whose outcome is unknown, which no client settles, stays charged its full reservation.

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
import time
from collections import Counter
from collections.abc import Coroutine, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE, SpendHold
from dfo_apis.search.runtime.config import settings as search_settings
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Settled, SpendLedger
from dfo_apis.v2.limits.prices import (
    SpendSettings,
    TokenPrice,
    UnpricedModel,
    cost_micros,
    price_of,
)
from dfo_apis.v2.limits.stages import answer_reserve_micros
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
    """One call's draw, `amount_micros`, and for a service call the ledger reservation it
    settles when the call does."""

    amount_micros: int
    reservation: Reservation | None = None


class RequestSpend:
    """One request's model spend, reserved for `caller` in `ledger`, and its `parts` not yet
    counted in the caller's daily `answer` count. `pending_parts` are the parts the next
    ledger reservation counts, and `counted_parts` the parts counted so far, reserved until
    `settle_parts`. With `per_answer` the request reserves for the whole answer and settles in
    `close` (module docstring), as route 4 does. Without it each call reserves its own bound in
    the ledger and settles it when the call settles, as service calls do (`for_service`).

    `reserved_micros` is what the request's calls drew, `spent_micros` what its settled calls
    cost, `open_micros` what calls drew and have not settled: calls in flight, and calls whose
    outcome is unknown, which are charged their draw. `failed_micros` is the part of the two that calls
    the provider failed keep, which the caller's own rows do not carry. `overshoot_micros` is what settled calls
    cost past their draws. `ledger_reservations` counts the request's ledger reservations. `refusal`
    is the first refusal the ledger or the answer's reservation raised, kept so the route answers it
    even where code between the route and the model call caught it. `skipped_settles` counts the
    settlements and part releases the store refused at the first attempt. A settlement is retried
    (module docstring); a part release is not, which leaves its count in place.
    """

    def __init__(
        self,
        *,
        ledger: SpendLedger,
        caller: V2Caller,
        parts: int = 0,
        per_answer: bool = False,
    ) -> None:
        self._ledger = ledger
        self.caller = caller
        self.pending_parts = parts
        self._answer = per_answer
        self._asked_parts = parts
        # The parts the question read found (`found_parts`), and the parts the answer's
        # reservations cover so far.
        self._found_parts = 0
        self._reserved_parts = 0
        self.reserved_micros = 0
        self.spent_micros = 0
        self.open_micros = 0
        self.failed_micros = 0
        self.overshoot_micros = 0
        self.input_tokens = 0
        self.output_tokens = 0
        # Settled model calls, those of them whose reply lacked its token counts, and draws not
        # yet settled.
        self._settled_calls = 0
        self._unmeasured_calls = 0
        self._open_draws = 0
        self.ledger_reservations = 0
        self.refusal: ProblemError | None = None
        self.skipped_settles = 0
        # The answer's ledger reservations, what calls may still draw from them, what settled
        # calls were charged, and whether `close` has settled them.
        self._reservations: list[Reservation] = []
        self._free_micros = 0
        self._charged_micros = 0
        self._closed = False
        # Held while an answer writes a ledger reservation (module docstring).
        self._writing = asyncio.Lock()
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
        (`SpendScope.for_service`): reserved in the first-party tier, call by call, counting
        no parts."""
        return RequestSpend(ledger=self._ledger, caller=SERVICE_CALLER)

    def output_cap(self, model: str, *, output_tokens: int | None = None) -> int | None:
        """The output-token limit a capped call of `model` is sent with (`SpendScope.output_cap`):
        its stage's cap `output_tokens` within its price row's limit, or `None` when the table
        has no row for it or the row bills no output."""
        try:
            price = price_of(model)
        except UnpricedModel:
            return None
        return _output_limit(price, output_tokens) if price.bills_output else None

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
        """Draw the most the calls can cost, at the stage cap `output_tokens` within the row's
        limit, from the answer's reservation
        (`SpendScope.reserve`), writing that reservation first when the answer has none, and a
        reservation for the shortfall when the answer has too little left (module docstring).
        The first ledger reservation adds the parts not yet counted to the caller's daily
        `answer` count in the same statement. A reservation made while the request's admission
        is being written waits for its outcome.

        Raises:
            ProblemError: `model_unavailable` when the price table has no row for `model`, its
                row bills output per token and the client does not send a cap, or the answer has
                closed.
            SpendExhausted, CallerSpendExhausted, CountExhausted, LedgerUnavailable: the ledger
                refused this reservation, or the admission it waited for.
            CancelledError: the call was cancelled. A ledger reservation the thread wrote is
                left to the answer, or, for a service call, settled to nothing.

        An answer whose spend was refused once (`refusal`) ends `model_unavailable`, so each
        later call of it raises that refusal at once, with no draw, ledger write or request.
        """
        if self._answer and self.refusal is not None:
            raise self.refusal
        try:
            price = price_of(model)
            if price.bills_output and not capped:
                raise UnboundedCall(model)
            limit = _output_limit(price, output_tokens)
            amount = _reserve_micros(
                price, input_tokens=input_tokens, outputs=outputs, calls=calls, limit=limit
            )
        except (UnpricedModel, UnboundedCall) as unpriced:
            logger.error("refused a model call: %s", unpriced)
            raise self._refused(
                ProblemError(
                    "model_unavailable", detail="model spend could not be priced; retry later"
                )
            ) from unpriced
        if self._closed:
            raise _ended()
        admitting = await self._admission_turn()
        if not self._answer:
            reservation = await self._write(amount, admitting=admitting)
            return self._draw(limit, model, amount, calls=calls, reservation=reservation)
        if not self._reservations:
            self._reserved_parts = max(self._asked_parts, self._found_parts)
            whole = max(
                amount, answer_reserve_micros(search_settings(), parts=self._reserved_parts)
            )
            self._free_micros += (await self._write(whole, admitting=admitting)).amount_micros
        elif self._found_parts > self._reserved_parts:
            await self._reserve_found_parts()
        # Siblings may draw while a top-up is written, so each write covers what is short then.
        while amount > self._free_micros:
            short = amount - self._free_micros
            logger.warning(
                "a %s call passed what its answer reserved; reserving the shortfall",
                model,
                extra={
                    "spend_reserved_micros": amount,
                    "spend_left_micros": self._free_micros,
                    "spend_topup_micros": short,
                    "model": model,
                },
            )
            self._free_micros += (await self._write(short, admitting=False)).amount_micros
        if self._closed:
            # `close` ran while this call waited for its admission.
            raise _ended()
        return self._draw(limit, model, amount, calls=calls)

    def found_parts(self, parts: int) -> None:
        """Note the parts the question read found. The answer's next reservation covers those
        past the parts it was admitted for, once (`_reserve_found_parts`)."""
        self._found_parts = max(self._found_parts, parts)

    async def _reserve_found_parts(self) -> None:
        """Reserve the primary route for the parts the read found past those the answer's
        reservations cover, in one ledger reservation, logged at warning."""
        covered, self._reserved_parts = self._reserved_parts, self._found_parts
        settings = search_settings()
        short = answer_reserve_micros(settings, parts=self._found_parts) - answer_reserve_micros(
            settings, parts=covered
        )
        logger.warning(
            "the question read found %d parts where its answer reserved for %d; reserving them",
            self._found_parts,
            covered,
            extra={"spend_topup_micros": short, "spend_found_parts": self._found_parts},
        )
        self._free_micros += (await self._write(short, admitting=False)).amount_micros

    def _draw(
        self,
        limit: int,
        model: str,
        amount: int,
        *,
        calls: int,
        reservation: Reservation | None = None,
    ) -> SpendHold:
        if reservation is None:
            self._free_micros -= amount
        self.reserved_micros += amount
        self.open_micros += amount
        self._open_draws += 1
        return SpendHold(
            model=model,
            max_output_tokens=limit,
            per_call_micros=math.ceil(amount / calls) if calls else amount,
            reservation=_Held(amount_micros=amount, reservation=reservation),
        )

    async def _write(self, amount: int, *, admitting: bool) -> Reservation:
        """Write a ledger reservation of `amount`, counting the pending parts with it.

        Raises:
            SpendExhausted, CallerSpendExhausted, CountExhausted, LedgerUnavailable: the ledger
                refused it.
            CancelledError: the call was cancelled while the reservation was written.
        """
        if not self._answer:
            return await self._write_one(amount, admitting=admitting)
        async with self._writing:
            # A sibling's write can have been refused, or the answer closed, during the wait.
            if self.refusal is not None:
                raise self.refusal
            if self._closed:
                raise _ended()
            return await self._write_one(amount, admitting=admitting)

    async def _write_one(self, amount: int, *, admitting: bool) -> Reservation:
        parts, self.pending_parts = self.pending_parts, 0
        try:
            reservation = await self._ledger_reserve(amount, parts, admitting=admitting)
        except asyncio.CancelledError:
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
        self._note_reserved(reservation, parts)
        if self._answer and self._closed:
            await _finish(self._settle_in_ledger(reservation, 0))
            raise _ended()
        return reservation

    async def _ledger_reserve(self, amount: int, parts: int, *, admitting: bool) -> Reservation:
        writing = asyncio.ensure_future(
            asyncio.to_thread(
                self._ledger.reserve,
                self.caller,
                amount,
                parts=parts,
                spent=not self._answer,
                held_micros=sum(held.amount_micros for held in self._reservations),
            )
        )
        try:
            return await asyncio.shield(writing)
        except asyncio.CancelledError:
            await _finish(self._keep_unsent(writing, parts, admitting=admitting))
            raise

    def _note_reserved(self, reservation: Reservation, parts: int) -> None:
        self._counted[reservation.day] += parts
        self.ledger_reservations += 1
        if self._answer and not self._closed:
            self._reservations.append(reservation)

    async def _keep_unsent(
        self, writing: asyncio.Future[Reservation], parts: int, *, admitting: bool
    ) -> None:
        """Keep the reservation `writing` makes once it is written, for a call cancelled before
        it was sent: the answer's calls may draw it and `close` settles it. A service call's,
        and one written after the answer closed, is settled to nothing. Parts a failed write
        did not count wait for the next, and parts it counted are reserved. A written
        admission admits the request."""
        try:
            reservation = await writing
        except Exception as failed:
            self.pending_parts += parts
            if admitting:
                self._admission_failed(failed)
            return
        if admitting:
            self._admitted()
        self._note_reserved(reservation, parts)
        if self._answer and not self._closed:
            self._free_micros += reservation.amount_micros
            return
        await self._settle_in_ledger(reservation, 0)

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
        """Correct `hold` to what the calls cost (`SpendScope.settle`), charging at most its
        draw and giving the rest back to the answer. A cost past the draw is a broken bound: it
        is logged as an overshoot. A service call settles its ledger reservation here; an
        answer's calls are settled in the ledger by `close`."""
        held = hold.reservation
        assert isinstance(held, _Held)
        drawn = held.amount_micros
        actual = (
            cost_micros(
                price_of(hold.model),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                calls=calls,
            )
            + unmeasured * hold.per_call_micros
        )
        if actual > drawn:
            self.overshoot_micros += actual - drawn
            logger.error(
                "a %s call settled past its reservation",
                hold.model,
                extra={
                    "spend_overshoot_micros": actual - drawn,
                    "spend_reserved_micros": drawn,
                    "model": hold.model,
                },
            )
        self.open_micros -= drawn
        self._open_draws -= 1
        self.spent_micros += actual
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self._settled_calls += calls + unmeasured
        self._unmeasured_calls += unmeasured
        if held.reservation is not None:
            await self._settle_in_ledger(held.reservation, actual)
            return
        charged = min(actual, drawn)
        self._charged_micros += charged
        if not self._closed:
            self._free_micros += drawn - charged

    def provider_failed(self, hold: SpendHold, *, calls: int = 1) -> None:
        """Keep the share of `calls` calls of `hold` out of what the caller's own rows are settled to
        (`SpendScope.provider_failed`)."""
        held = hold.reservation
        assert isinstance(held, _Held)
        self.failed_micros += min(calls * hold.per_call_micros, held.amount_micros)

    def log_fields(self) -> dict[str, int]:
        """The answer's model use so far, for the request's log line. A draw not settled counts
        as one call at its full draw: a call in flight, or one sent whose outcome is unknown.
        `uncounted_calls` are the calls whose tokens the token sums leave out."""
        return {
            "model_calls": self._settled_calls + self._open_draws,
            "uncounted_calls": self._unmeasured_calls + self._open_draws,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_cost_micros": self.spent_micros + self.open_micros,
        }

    async def close(self) -> None:
        """Settle the answer's ledger reservations once, to what its calls were charged: each
        settled call at most its draw, and each call not settled its whole draw. Later
        reservations are refused. Runs to its end even when the caller is cancelled."""
        if self._closed:
            return
        self._closed = True
        await _finish(self._settle_reservations())

    async def _settle_reservations(self) -> None:
        """Settle each reservation to its share of the charge, the draws of calls the provider
        failed last. A cancel, as at shutdown, logs at error each settlement the ledger may not
        record and ends cancelled: the one in its thread, which may still commit, and every later
        one, which never starts."""
        charged = self._charged_micros + self.open_micros
        own = max(0, charged - self.failed_micros)
        settlements: list[tuple[Reservation, int, int]] = []
        for reservation in self._reservations:
            share = min(charged, reservation.amount_micros)
            own_share = min(own, share)
            charged -= share
            own -= own_share
            settlements.append((reservation, share, share - own_share))
        for index, (reservation, share, failed) in enumerate(settlements):
            try:
                await self._settle_in_ledger(reservation, share, failed_micros=failed)
            except asyncio.CancelledError:
                # `_settle_in_ledger` awaits only its settle's thread, so the cancel lands there.
                for later, (unsettled, amount, _) in enumerate(settlements[index:]):
                    logger.error(
                        "an answer's settlement was cancelled, so the ledger may not record it",
                        extra={
                            "spend_event": "settlement_cancelled",
                            **_unrecorded(unsettled, amount, maybe_written=later == 0),
                        },
                    )
                raise
        self._reservations = []
        self._free_micros = 0

    async def _settle_in_ledger(
        self, reservation: Reservation, actual_micros: int, *, failed_micros: int = 0
    ) -> None:
        """Settle `reservation` to `actual_micros`, of which the caller's own rows leave out
        `failed_micros`. An answer's settlement the store refused,
        or whose commit may have landed, is retried from a held task (`_retry_settlement`). A
        service call's refund the store did not confirm is not retried, so the call stays
        charged in full (`ledger` module docstring)."""
        outcome = await asyncio.to_thread(
            self._ledger.settle, reservation, actual_micros, failed_micros=failed_micros
        )
        if outcome not in (Settled.REFUSED, Settled.AMBIGUOUS, Settled.BROKEN):
            return
        self.skipped_settles += 1
        if outcome is Settled.BROKEN:
            return
        if reservation.spent:
            logger.warning(
                "a service refund the store did not confirm is not retried, so the call stays "
                "charged in full",
                extra={
                    "spend_unrefunded_micros": reservation.amount_micros
                    - min(actual_micros, reservation.amount_micros),
                    "spend_outcome": outcome.value,
                },
            )
            return
        if outcome is Settled.AMBIGUOUS:
            _note_ambiguous(reservation, actual_micros)
        _hold(
            _retry_settlement(
                self._ledger,
                reservation,
                actual_micros,
                failed_micros=failed_micros,
                maybe_written=outcome is Settled.AMBIGUOUS,
            )
        )

    def _note_settled(self, written: bool | None) -> None:
        """Count a part release the ledger skipped (`written` False)."""
        if written is False:
            self.skipped_settles += 1

    @property
    def counted_parts(self) -> int:
        """The parts counted in the caller's daily `answer` count so far."""
        return sum(self._counted.values())

    async def count_to(self, parts: int, *, deadline: float | None = None) -> None:
        """Count parts until `parts` are counted, before the answer delivers them. A count the
        store cannot write, or that `deadline`, a `time.monotonic` instant, cuts, is skipped
        (`SpendLedger.take`), and the next `count_to` counts its parts again. The count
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
            asyncio.to_thread(self._ledger.take, self.caller, missing, deadline=deadline)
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
        (`SpendLedger.give_back`). Runs to its end even when the caller is cancelled."""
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
                    await asyncio.to_thread(self._ledger.give_back, self.caller, parts, day=day)
                )


class UnboundedCall(LookupError):
    """A client that does not send an output-token cap called a model whose row bills output per
    token, so no reservation bounds the call."""

    def __init__(self, model: str) -> None:
        super().__init__(f"model {model!r} bills output per token and the call sends no cap")


def _output_limit(price: TokenPrice, output_tokens: int | None) -> int:
    """The output tokens a call is sent with: the stage cap `output_tokens` within the row's
    limit, or the row's limit when the stage sets none."""
    if output_tokens is None:
        return price.max_output_tokens
    return min(output_tokens, price.max_output_tokens)


def _reserve_micros(
    price: TokenPrice, *, input_tokens: int, outputs: int, calls: int, limit: int
) -> int:
    """The most the calls can cost: `input_tokens` over them all and `limit` output tokens
    `outputs` times."""
    return cost_micros(price, input_tokens=input_tokens, output_tokens=outputs * limit, calls=calls)


def _ended() -> ProblemError:
    logger.error("a model call reserved after its answer closed its spend")
    return ProblemError("model_unavailable", detail="the answer has ended")


SETTLE_RETRY_S = 60.0
"""How long an answer's settlement the store refused is retried, from its first attempt at
the answer's close. The close comes up to about 92 s after the reservation, so the retries can
end past the slot's guaranteed 120 s; a settlement after the slot is counted out charges its
cost and releases nothing (`ledger.RESERVATION_SLOT_S`)."""
SETTLE_RETRY_FIRST_S = 1.0
"""The wait before the first retry. Each retry waits twice the one before, up to the time
`SETTLE_RETRY_S` has left."""


async def _retry_settlement(
    ledger: SpendLedger,
    reservation: Reservation,
    actual_micros: int,
    *,
    maybe_written: bool,
    failed_micros: int = 0,
) -> None:
    """Retry settling an answer's `reservation` to `actual_micros` until the store writes it or
    `SETTLE_RETRY_S` has passed, then log at error what the ledger could not record. Once an
    attempt may have committed (`maybe_written`), every retry adds the cost and releases
    nothing, so the reservation is never released twice, and the retries stop at the second
    attempt that may have committed. A cancelled task, as at shutdown, logs at error what the
    ledger does not record and ends cancelled."""
    started = time.monotonic()
    wait = SETTLE_RETRY_FIRST_S
    # A cancel cannot stop a settle already sent to its thread, which may still commit.
    settling = False
    try:
        # The last wait is cut to the time left, so the last retry falls at `SETTLE_RETRY_S`.
        while (left := SETTLE_RETRY_S - (time.monotonic() - started)) > 0:
            await asyncio.sleep(min(wait, left))
            settling = True
            outcome = await asyncio.to_thread(
                ledger.settle,
                reservation,
                actual_micros,
                failed_micros=failed_micros,
                release=not maybe_written,
            )
            settling = False
            if outcome is Settled.AMBIGUOUS:
                _note_ambiguous(reservation, actual_micros)
                if maybe_written:
                    return
                maybe_written = True
            elif outcome is not Settled.REFUSED:
                return
            wait *= 2
    except asyncio.CancelledError:
        # A shutdown cancels the held task: the amount is logged before the task ends.
        logger.error(
            "a settlement's retries were cancelled after %.0f s, so the ledger does not record it",
            time.monotonic() - started,
            extra={
                "spend_event": "settlement_retry_cancelled",
                **_unrecorded(reservation, actual_micros, maybe_written=maybe_written or settling),
            },
        )
        raise
    logger.error(
        "the store refused a settlement for %.0f s, so the ledger does not record it",
        time.monotonic() - started,
        extra=_unrecorded(reservation, actual_micros, maybe_written=maybe_written),
    )


def _unrecorded(
    reservation: Reservation, actual_micros: int, *, maybe_written: bool
) -> dict[str, object]:
    """The log fields of a settlement the ledger does not record: its amount, its
    reservation, and the rows it was to settle, by share, day, hour and slot."""
    return {
        "spend_unrecorded_micros": min(actual_micros, reservation.amount_micros),
        "spend_reserved_micros": reservation.amount_micros,
        "spend_share": reservation.share.value,
        "spend_day": reservation.day.isoformat(),
        "spend_hour": reservation.hour,
        "spend_slots": [list(slot) for slot in reservation.slots],
        "spend_maybe_recorded": maybe_written,
    }


def _note_ambiguous(reservation: Reservation, actual_micros: int) -> None:
    """Log an answer's settlement whose commit failed while it was sent: its cost may be
    recorded twice, and its reservation stays in its slot until the slot is counted out."""
    charged = min(actual_micros, reservation.amount_micros)
    logger.warning(
        "a settlement's commit failed while it was sent, so it may have been written",
        extra={
            "spend_ambiguous_micros": charged,
            "spend_retried": True,
            "spend_reserved_micros": reservation.amount_micros,
        },
    )


_RELEASING: set[asyncio.Future[None]] = set()
"""Releases of cancelled calls and settlement retries in flight, held so none is collected
before it ends."""


def _hold(work: Coroutine[None, None, None]) -> asyncio.Future[None]:
    task = asyncio.ensure_future(work)
    _RELEASING.add(task)
    task.add_done_callback(_RELEASING.discard)
    return task


async def _finish(release: Coroutine[None, None, None]) -> None:
    """Run `release` to its end, even when the caller is cancelled again while it waits."""
    task = _hold(release)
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
    "SETTLE_RETRY_FIRST_S",
    "SETTLE_RETRY_S",
    "SPEND_BORROW_TIMEOUT_S",
    "RequestSpend",
    "UnboundedCall",
    "close_live_ledger",
    "live_ledger",
    "spending",
]
