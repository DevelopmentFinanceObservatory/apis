"""The spend scope of one `/v2` answer: its ledger reservation and settlement, and its part count.

The answer is admitted or refused whole at its first reservation, before any call is sent, and every
call draws from it in memory. A call of unknown outcome, or whose answer was cut, is charged its
full draw. Where the provider failed the call, only the shared rows are charged it, so that an
outage does not use up one caller's cap. A question can bring about the other failures, so they
count against its caller, who could otherwise spend the pool past that cap. A reservation runs in a
worker thread that a cancellation does not stop.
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
    """The first call builds it and borrows the pool once."""
    global _live
    with _live_lock:
        if _live is None:
            store = LiveDatasetStore(
                connections=shared_pool(), borrow_timeout=SPEND_BORROW_TIMEOUT_S
            )
            _live = SpendLedger(store=store, settings=SpendSettings())
        return _live


def close_live_ledger() -> None:
    global _live
    with _live_lock:
        if _live is None:
            return
        _live = None
        close_shared_pool()


SERVICE_CALLER = V2Caller(tier=Tier.FIRST_PARTY, key="service:comparison")


@dataclass(frozen=True, slots=True, kw_only=True)
class _Held:
    amount_micros: int
    reservation: Reservation | None = None


class RequestSpend:
    """One request's model spend, reserved for `caller`, and its `parts` not yet counted.

    With `per_answer` it reserves for the whole answer and settles in `close`. Without it each call
    reserves and settles for itself. `open_micros` is drawn and not settled, `failed_micros` is kept
    off the caller's rows, and `refusal` is kept so that the route answers it even where code caught
    it.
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
        self._found_parts = 0
        self._reserved_parts = 0
        self.reserved_micros = 0
        self.spent_micros = 0
        self.open_micros = 0
        self.failed_micros = 0
        self.overshoot_micros = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._settled_calls = 0
        self._unmeasured_calls = 0
        self._open_draws = 0
        self.ledger_reservations = 0
        self.refusal: ProblemError | None = None
        self.skipped_settles = 0
        self._reservations: list[Reservation] = []
        self._free_micros = 0
        self._charged_micros = 0
        self._closed = False
        # Held while an answer writes a ledger reservation, one at a time, since each states what
        # the answer has already, which its caller's cap does not count.
        self._writing = asyncio.Lock()
        self._counted: Counter[date] = Counter()
        # The admitting reservation's outcome: `None` until one is written, or after one failed.
        self._admission: asyncio.Future[None] | None = None

    @property
    def tier(self) -> Tier:
        return self.caller.tier

    def for_service(self) -> RequestSpend:
        return RequestSpend(ledger=self._ledger, caller=SERVICE_CALLER)

    def output_cap(self, model: str, *, output_tokens: int | None = None) -> int | None:
        """`None` when the price table has no row for `model` or the row bills no output."""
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
        """Draw the most the calls can cost, writing a ledger reservation first when the answer has
        none or too little left.

        Raises `ProblemError`, the ledger's refusals and `CancelledError`. Once spend is refused,
        every later call raises that refusal at once.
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
        self._found_parts = max(self._found_parts, parts)

    async def _reserve_found_parts(self) -> None:
        """Reserve once for the parts the read found beyond those already reserved."""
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
        """Write a ledger reservation of `amount`, counting the pending parts with it."""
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
                held=tuple(self._reservations),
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
        """Keep the reservation of a call cancelled before it was sent: the answer's calls may draw
        it. A service call's, or one written after the answer closed, is settled to nothing.
        """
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
        """A reservation made while another is admitting the request waits for that outcome."""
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
        """Leaves the next reservation to admit the request."""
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
        """Correct `hold` to what the calls cost, at most its draw."""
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
        held = hold.reservation
        assert isinstance(held, _Held)
        self.failed_micros += min(calls * hold.per_call_micros, held.amount_micros)

    def log_fields(self) -> dict[str, int]:
        """A draw not settled counts as one call at its full draw."""
        return {
            "model_calls": self._settled_calls + self._open_draws,
            "uncounted_calls": self._unmeasured_calls + self._open_draws,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_cost_micros": self.spent_micros + self.open_micros,
        }

    async def close(self) -> None:
        """Settle the answer's ledger reservations once. Runs to its end even when the caller is
        cancelled.
        """
        if self._closed:
            return
        self._closed = True
        await _finish(self._settle_reservations())

    async def _settle_reservations(self) -> None:
        """The draws of failed calls settle last. A cancel logs each settlement the ledger may not
        record.
        """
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
        """A refused answer settlement is retried. A service call's refund is not, so that call
        stays charged in full.
        """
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
        if written is False:
            self.skipped_settles += 1

    @property
    def counted_parts(self) -> int:
        return sum(self._counted.values())

    async def count_to(self, parts: int, *, deadline: float | None = None) -> None:
        """Count parts until `parts` are counted, before the answer delivers them.

        A skipped count is tried again by the next call, and a cancelled call still records what its
        thread writes. Raises `CountExhausted`.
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
        try:
            day = await counting
        except Exception:
            return
        if day is not None:
            self._counted[day] += parts

    async def settle_parts(self, delivered: int) -> None:
        """Take back every part counted past `delivered`, the latest day first. Runs to its end even
        when the caller is cancelled.
        """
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
    """A client with no output-token cap called a model whose row bills output, so no reservation
    bounds the call.
    """

    def __init__(self, model: str) -> None:
        super().__init__(f"model {model!r} bills output per token and the call sends no cap")


def _output_limit(price: TokenPrice, output_tokens: int | None) -> int:
    if output_tokens is None:
        return price.max_output_tokens
    return min(output_tokens, price.max_output_tokens)


def _reserve_micros(
    price: TokenPrice, *, input_tokens: int, outputs: int, calls: int, limit: int
) -> int:
    return cost_micros(price, input_tokens=input_tokens, output_tokens=outputs * limit, calls=calls)


def _ended() -> ProblemError:
    logger.error("a model call reserved after its answer closed its spend")
    return ProblemError("model_unavailable", detail="the answer has ended")


SETTLE_RETRY_S = 60.0
"""The close comes up to about 92 s after the reservation, so retries can end after its slot is
counted out, and a settlement then charges its cost and releases nothing.
"""
SETTLE_RETRY_FIRST_S = 1.0
"""Each retry waits twice the one before."""


async def _retry_settlement(
    ledger: SpendLedger,
    reservation: Reservation,
    actual_micros: int,
    *,
    maybe_written: bool,
    failed_micros: int = 0,
) -> None:
    """Retry an answer's settlement until written or `SETTLE_RETRY_S` passes, then log what was
    lost.

    Once an attempt may have committed, a retry releases nothing, so that nothing is released twice,
    and the retries stop at the second such attempt.
    """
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
    """Its cost may be recorded twice, and its reservation stays in its slot."""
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
"""Held so that no release or retry in flight is collected before it ends."""


def _hold(work: Coroutine[None, None, None]) -> asyncio.Future[None]:
    task = asyncio.ensure_future(work)
    _RELEASING.add(task)
    task.add_done_callback(_RELEASING.discard)
    return task


async def _finish(release: Coroutine[None, None, None]) -> None:
    task = _hold(release)
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.shield(task)


@contextmanager
def spending(scope: RequestSpend) -> Generator[RequestSpend]:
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
