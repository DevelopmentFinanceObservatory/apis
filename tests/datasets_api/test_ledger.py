"""Tests the byte ledger (`datasets_api.ledger`) and the work seats by caller class
(`datasets_api.door_executor.ClassSeats`): the caps every grant keeps, arrival order, the
refused ask above a class cap, scopes beside a held reservation, and a default-sized service that keeps a Studio
build free while outside mints fill their share.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import logging
import random
import threading
import time

import httpx
import pytest

from datasets_api import pricing
from datasets_api.admission import (
    LEDGER_LIFT_KEPT,
    LEDGER_NESTED_SCOPE,
    RebuildFlights,
    bounded_materialise_slot,
)
from datasets_api.config import DatasetsBuildSettings
from datasets_api.deps import DepsCell, build_ledger
from datasets_api.door_executor import ClassSeats
from datasets_api.doors.mint_errors import MintBackgroundDeclined, MintBackpressure
from datasets_api.doors.publish import publish_charge, publish_decoded_cap
from datasets_api.ledger import (
    AskAboveCap,
    ByteLedger,
    CallerClass,
    Reservation,
    _Waiter,
    admitting_as,
    caller_class,
    hand_over_held,
    shrink_held,
)
from datasets_api.operation_store import NullOperationStore
from datasets_api.pricing import Price, PriceKind
from datasets_api.version_store import LiveHeadStore
from dc_sdmx import SdmxClient
from dfo_platform.caller import (
    UNRESOLVED_IDENTITY,
    CallerSource,
    DeliverySurface,
    reset_delivery_identity,
    set_delivery_identity,
)
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from materialise.errors import OverCeilingError
from series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from spec_registry import LiveSpecRegistry
from spec_registry.reader import LiveSpecReader
from tests.engine._fake_coverage import FakeCoverageService, build_coverage_index

from ._app_factories import make_client
from ._artifact_doubles import FakeArtifactStore
from ._graph_doubles import FakeMintGraphReader
from ._snapshot_doubles import FakeSnapshotReader
from ._version_record_store import FakeVersionRecordDatasetStore
from .conftest import FakeDatasetStore
from .test_materialise_semaphore import _CSV_HEADER, _FACET, _csv_row, _scope
from .test_pin_door import FakeArtifactReferenceWriter

_UNIT = 100
_STUDIO, _OUTSIDE, _BACKGROUND = CallerClass.studio, CallerClass.outside, CallerClass.background


def _small_ledger(cls: type[ByteLedger] = ByteLedger) -> ByteLedger:
    """Ten units of budget, three kept for Studio, two the background cap."""
    return cls(
        budget_bytes=10 * _UNIT,
        studio_reserve_bytes=3 * _UNIT,
        background_cap_bytes=2 * _UNIT,
        build_charge=_UNIT,
        flat_charge=_UNIT,
    )


class _CheckedLedger(ByteLedger):
    """A ledger that checks the class caps each time it grants, under its own lock."""

    violations: list[str]

    def _take(self, waiter: _Waiter) -> None:
        super()._take(waiter)
        held = self._held
        if not hasattr(self, "violations"):
            self.violations = []
        if self._exclusive_held:
            others = [c for c in CallerClass if c is not waiter.caller and held[c]]
            if waiter.exclusive and others:
                self.violations.append(f"exclusive beside {others}")
            return
        if sum(held.values()) > self.budget:
            self.violations.append(f"budget {held}")
        if held[_OUTSIDE] + held[_BACKGROUND] > self.cap(_OUTSIDE):
            self.violations.append(f"outside cap {held}")
        if held[_BACKGROUND] > self.cap(_BACKGROUND):
            self.violations.append(f"background cap {held}")


@pytest.mark.parametrize("seed", range(20))
def test_no_sequence_of_reservations_passes_a_cap(seed: int) -> None:
    """Random asks of one to four units by every class, taken without waiting and given back
    in random order, never put the ledger past its budget, the outside cap or the background
    cap. An ask past its class cap raises and holds nothing, and a ledger whose holders all
    gave back is empty."""
    rng = random.Random(seed)
    ledger = _small_ledger()
    held: list[Reservation] = []
    for _ in range(400):
        if held and rng.random() < 0.45:
            held.pop(rng.randrange(len(held))).release()
        else:
            caller = rng.choice(list(CallerClass))
            ask = rng.randint(1, 4) * _UNIT
            if ask > ledger.cap(caller):
                with pytest.raises(AskAboveCap):
                    ledger.try_reserve(ask, caller=caller)
                continue
            reservation = ledger.try_reserve(ask, caller=caller)
            if reservation is not None:
                held.append(reservation)
        by_class = ledger.held_by_class()
        assert sum(by_class.values()) <= ledger.budget, by_class
        assert by_class[_OUTSIDE] + by_class[_BACKGROUND] <= ledger.cap(_OUTSIDE), by_class
        assert by_class[_BACKGROUND] <= ledger.cap(_BACKGROUND), by_class
        assert by_class == {c: sum(r.ask for r in held if r.caller is c) for c in CallerClass}
    for reservation in held:
        reservation.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def test_threads_reserving_at_random_never_pass_a_cap() -> None:
    """Eight threads of mixed classes reserve, hold briefly and give back for a while, some
    asks past their class cap, which raise. Every grant keeps the caps, and the ledger is empty
    at the end."""
    ledger = _small_ledger(_CheckedLedger)
    ledger.violations = []
    stop = time.monotonic() + 1.0
    errors: list[BaseException] = []

    def worker(seed: int) -> None:
        rng = random.Random(seed)
        try:
            while time.monotonic() < stop:
                caller = rng.choice(list(CallerClass))
                ask = rng.choice([1, 2, 3, 8]) * _UNIT
                if ask > ledger.cap(caller):
                    with pytest.raises(AskAboveCap):
                        ledger.reserve(ask, caller=caller, timeout=0.05)
                    continue
                reservation = ledger.reserve(ask, caller=caller, timeout=0.05)
                if reservation is not None:
                    time.sleep(rng.random() / 500)
                    reservation.release()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    assert ledger.violations == []
    assert ledger.queued() == 0
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def test_a_studio_ask_passes_a_blocked_outside_ask_and_takes_the_reserve() -> None:
    """Outside callers fill their cap. A later outside ask waits, a Studio ask behind it is
    granted from the reserve at once, and the outside ask is granted when an outside holder
    gives back."""
    ledger = _small_ledger()
    outside = [ledger.try_reserve(_UNIT, caller=_OUTSIDE) for _ in range(7)]
    assert all(outside)
    granted: list[str] = []

    def wait_outside() -> None:
        reservation = ledger.reserve(_UNIT, caller=_OUTSIDE, timeout=5)
        assert reservation is not None
        granted.append("outside")
        reservation.release()

    waiter = threading.Thread(target=wait_outside)
    waiter.start()
    assert _within(lambda: ledger.queued() == 1)
    studio = ledger.reserve(3 * _UNIT, caller=_STUDIO, timeout=0)
    assert studio is not None
    assert granted == []
    outside[0].release()
    waiter.join(timeout=5)
    assert granted == ["outside"]
    studio.release()
    for reservation in outside[1:]:
        reservation.release()


def test_a_waiting_outside_ask_keeps_its_place_before_later_outside_asks() -> None:
    """An outside ask of three units waits on a ledger with two outside units free. A later
    one-unit outside ask, which would fit, waits behind it, so the large ask is not starved."""
    ledger = _small_ledger()
    held = ledger.try_reserve(5 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    order: list[str] = []

    def ask(units: int, name: str) -> None:
        reservation = ledger.reserve(units * _UNIT, caller=_OUTSIDE, timeout=5)
        assert reservation is not None
        order.append(name)
        reservation.release()

    large = threading.Thread(target=ask, args=(3, "large"))
    large.start()
    assert _within(lambda: ledger.queued() == 1)
    small = threading.Thread(target=ask, args=(1, "small"))
    small.start()
    assert _within(lambda: ledger.queued() == 2)
    time.sleep(0.05)
    assert order == []
    held.release()
    large.join(timeout=5)
    small.join(timeout=5)
    assert sorted(order) == ["large", "small"]


@pytest.mark.parametrize(("caller", "units"), [(_OUTSIDE, 8), (_BACKGROUND, 3), (_STUDIO, 11)])
def test_an_ask_past_its_class_cap_raises_and_holds_nothing(
    caller: CallerClass, units: int
) -> None:
    """An ask above its class's cap raises `AskAboveCap`, waiting or not, and leaves nothing
    queued or held, so no holder takes more than its class may."""
    ledger = _small_ledger()

    with pytest.raises(AskAboveCap):
        ledger.try_reserve(units * _UNIT, caller=caller)
    with pytest.raises(AskAboveCap):
        ledger.reserve(units * _UNIT, caller=caller, timeout=5)

    assert ledger.queued() == 0
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    reservation = ledger.try_reserve(ledger.cap(caller), caller=caller)
    assert reservation is not None
    reservation.release()


def test_a_background_ask_never_waits_and_is_refused_while_any_ask_is_queued() -> None:
    """A background ask within its cap is granted on a ledger with room, refused at once
    beyond its cap whatever its timeout, and refused while a foreground ask waits."""
    ledger = _small_ledger()
    first = ledger.reserve(2 * _UNIT, caller=_BACKGROUND, timeout=10)
    assert first is not None
    started = time.monotonic()
    assert ledger.reserve(_UNIT, caller=_BACKGROUND, timeout=10) is None
    assert time.monotonic() - started < 0.5
    first.release()

    held = ledger.try_reserve(7 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    waiter = threading.Thread(target=lambda: ledger.reserve(_UNIT, caller=_OUTSIDE, timeout=0.5))
    waiter.start()
    assert _within(lambda: ledger.queued() == 1)
    studio = ledger.try_reserve(_UNIT, caller=_STUDIO)
    assert studio is None, "a try with an ask queued takes nothing"
    assert ledger.reserve(_UNIT, caller=_BACKGROUND, timeout=10) is None
    waiter.join(timeout=5)
    held.release()


def test_a_scope_beside_takes_only_free_bytes_within_the_class_cap_and_never_waits() -> None:
    """A held reservation holds bytes the budget and its class caps have free for a scope,
    staying one holder, and gets them back when the scope ends. It refuses at once with
    `MintBackpressure` while an ask is queued or the bytes are not free, and with
    `OverCeilingError` past its class's cap, holding nothing more."""
    ledger = _small_ledger()
    background = ledger.try_reserve(_UNIT, caller=_BACKGROUND)
    other_background = ledger.try_reserve(_UNIT, caller=_BACKGROUND)
    outside = ledger.try_reserve(2 * _UNIT, caller=_OUTSIDE)
    assert background is not None and other_background is not None and outside is not None

    with pytest.raises(MintBackpressure), background.beside(_UNIT):
        pytest.fail("past the background cap beside another")
    with pytest.raises(OverCeilingError), background.beside(2 * _UNIT):
        pytest.fail("past the background cap alone")
    with outside.beside(3 * _UNIT):
        with pytest.raises(MintBackpressure), outside.beside(_UNIT):
            pytest.fail("past the outside cap beside the background")
        with pytest.raises(OverCeilingError) as past_cap, outside.beside(3 * _UNIT):
            pytest.fail("past the outside cap alone")
        assert (past_cap.value.ceiling_kind, past_cap.value.count) == ("bytes", 8 * _UNIT)
        assert ledger.held_by_class() == {_STUDIO: 0, _OUTSIDE: 5 * _UNIT, _BACKGROUND: 2 * _UNIT}
    assert ledger.held_by_class() == {_STUDIO: 0, _OUTSIDE: 2 * _UNIT, _BACKGROUND: 2 * _UNIT}

    studio = ledger.try_reserve(2 * _UNIT, caller=_STUDIO)
    assert studio is not None
    waiter = threading.Thread(target=lambda: ledger.reserve(5 * _UNIT, caller=_STUDIO, timeout=0.5))
    waiter.start()
    assert _within(lambda: ledger.queued() == 1)
    started = time.monotonic()
    with pytest.raises(MintBackpressure), studio.beside(_UNIT):
        pytest.fail("the unit is free, but an ask is queued")
    assert time.monotonic() - started < 0.5
    waiter.join(timeout=5)
    with studio.beside(_UNIT):
        assert ledger.held_by_class()[_STUDIO] == 3 * _UNIT

    for reservation in (background, other_background, outside, studio):
        reservation.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    with pytest.raises(ValueError, match="scope"), outside.beside(_UNIT):
        pytest.fail("a released reservation opened a scope")


@pytest.mark.parametrize("ends", ["returns", "raises"])
def test_sequential_scopes_beside_hold_one_scope_at_a_time_and_give_every_byte_back(
    ends: str,
) -> None:
    """Each scope gives its bytes back when it ends, on an exception too, so scopes run one
    after another hold one scope's bytes beside the reservation at a time, and the class holds
    the reservation's own ask after them."""
    ledger = _small_ledger()
    held = ledger.try_reserve(2 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    peaks: list[int] = []
    for _ in range(5):
        with contextlib.suppress(RuntimeError), held.beside(3 * _UNIT):
            peaks.append(ledger.held_by_class()[_OUTSIDE])
            if ends == "raises":
                raise RuntimeError("the scope's work failed")
    assert peaks == [5 * _UNIT] * 5
    assert ledger.held_by_class()[_OUTSIDE] == 2 * _UNIT
    assert held.beside_bytes == 0
    held.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def test_a_shrunk_reservation_gives_its_bytes_back_and_wakes_a_waiter() -> None:
    """`shrink_to` gives back the bytes a holder no longer keeps at once, and grants the
    waiter they free while the holder still holds the rest."""
    ledger = _small_ledger()
    held = ledger.try_reserve(7 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    granted: list[Reservation | None] = []
    waiter = threading.Thread(
        target=lambda: granted.append(ledger.reserve(3 * _UNIT, caller=_OUTSIDE, timeout=5))
    )
    waiter.start()
    assert _within(lambda: ledger.queued() == 1)

    held.shrink_to(4 * _UNIT)
    waiter.join(timeout=5)

    [woken] = granted
    assert woken is not None
    assert ledger.held_by_class()[_OUTSIDE] == 7 * _UNIT
    with pytest.raises(ValueError, match="shrinks"):
        held.shrink_to(5 * _UNIT)
    held.release()
    woken.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


@pytest.mark.parametrize("scope", ["outside-any-scope", "inside-a-scope"])
def test_shrinking_the_held_reservation_gives_back_only_its_holders_own_bytes(scope: str) -> None:
    """A holder shrinks the reservation in context to the bytes it keeps and learns what it
    gave back. Inside a scope beside that reservation the code is a nested holder, which knows
    nothing of the outer holder's bytes, so the reservation keeps them all."""
    ledger = _small_ledger()
    held = ledger.try_reserve(4 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    with held:
        if scope == "inside-a-scope":
            with held.beside(_UNIT):
                assert shrink_held(_UNIT) == 0
            assert held.ask == 4 * _UNIT
        else:
            assert shrink_held(_UNIT) == 3 * _UNIT
            assert held.ask == _UNIT
            assert shrink_held(2 * _UNIT) == 0
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def test_a_slot_inside_a_held_reservation_holds_its_charge_beside_it_without_waiting(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A slot entered while the context holds a reservation takes no reservation of its own:
    it holds its charge beside the held one for its block, logs the held and the nested
    charge's kinds, and gives the bytes back. On a ledger with no room beside, it refuses at
    once, `over_ceiling` past the class cap and `MintBackpressure` when the bytes are taken, and
    the held reservation keeps what it holds. A direct ask on the ledger raises."""
    ledger = _small_ledger()
    with (
        caplog.at_level(logging.INFO, logger="datasets_api.admission"),
        bounded_materialise_slot(
            ledger, charge=pricing.build(ledger.build_charge), wait_seconds=10
        ),
    ):
        with bounded_materialise_slot(
            ledger, charge=Price(2 * _UNIT, PriceKind.render), wait_seconds=10
        ):
            assert ledger.held_by_class()[_OUTSIDE] == 3 * _UNIT
        assert ledger.held_by_class()[_OUTSIDE] == _UNIT
        started = time.monotonic()
        with (
            pytest.raises(OverCeilingError),
            bounded_materialise_slot(
                ledger, charge=Price(7 * _UNIT, PriceKind.render), wait_seconds=10
            ),
        ):
            pytest.fail("held past the outside cap")
        # Another holder, as one in a context of its own takes it.
        other = contextvars.Context().run(ledger.try_reserve, 6 * _UNIT, caller=_OUTSIDE)
        assert other is not None
        with (
            pytest.raises(MintBackpressure),
            bounded_materialise_slot(
                ledger, charge=Price(ledger.flat_charge, PriceKind.render), wait_seconds=10
            ),
        ):
            pytest.fail("held bytes another holder holds")
        other.release()
        with pytest.raises(RuntimeError, match="already holds"):
            ledger.reserve(_UNIT, caller=_OUTSIDE, timeout=10)
        assert time.monotonic() - started < 0.5
        assert ledger.held_by_class()[_OUTSIDE] == _UNIT
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    lines = [
        fields
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, None))
        and fields.get("event") == LEDGER_NESTED_SCOPE
    ]
    assert [(line["outer_kind"], line["inner_kind"], line["inner_bytes"]) for line in lines] == [
        ("build", "render", 2 * _UNIT),
        ("build", "render", 7 * _UNIT),
        ("build", "render", _UNIT),
    ]


def test_a_background_slot_inside_a_held_background_reservation_declines() -> None:
    """A background holder's nested slot that cannot hold its charge beside declines, as the
    background class does where a foreground caller is refused."""
    ledger = _small_ledger()
    with (
        admitting_as(_BACKGROUND),
        bounded_materialise_slot(
            ledger, charge=Price(ledger.flat_charge, PriceKind.render), wait_seconds=0
        ),
        pytest.raises(MintBackgroundDeclined),
        bounded_materialise_slot(ledger, charge=Price(2 * _UNIT, PriceKind.render), wait_seconds=0),
    ):
        pytest.fail("held past the background cap")
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def test_a_reservation_given_back_twice_raises() -> None:
    ledger = ByteLedger.single(_UNIT)
    reservation = ledger.try_reserve(_UNIT, caller=_OUTSIDE)
    assert reservation is not None
    reservation.release()
    with pytest.raises(ValueError, match="twice"):
        reservation.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def test_a_reservation_whose_context_reset_raises_still_gives_its_bytes_back() -> None:
    """A reservation exited in another context than the one that entered it fails to reset
    the held marker. The error propagates and the bytes still go back."""
    ledger = ByteLedger.single(_UNIT)
    reservation = ledger.try_reserve(_UNIT, caller=_OUTSIDE)
    assert reservation is not None
    contextvars.copy_context().run(reservation.__enter__)

    with pytest.raises(ValueError, match="different Context"):
        contextvars.copy_context().run(reservation.__exit__, None, None, None)

    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    assert ledger.try_reserve(_UNIT, caller=_OUTSIDE) is not None


class _Owner:
    """An object a handed-over reservation's bytes live in."""


@pytest.mark.parametrize("ends", ["called", "owner-freed", "block-raised"])
def test_a_handed_over_reservation_is_held_past_its_block_until_its_bytes_go(ends: str) -> None:
    """A reservation handed over inside its block keeps the bytes it was told to keep, gives
    the rest back at once and leaves the ledger's holders, so another holder is granted while
    its bytes are held and an exclusive hold waits for them. It is given back once: by the
    call the hand-over returns, by its owner being freed, or at once when the block raises."""
    ledger = ByteLedger.single(_UNIT)
    kept = _UNIT // 4
    owner: _Owner | None = _Owner()
    reservation = ledger.try_reserve(_UNIT, caller=_OUTSIDE)
    assert reservation is not None
    raised = pytest.raises(RuntimeError) if ends == "block-raised" else contextlib.nullcontext()
    with raised, reservation:
        release = hand_over_held(owner, keep=kept)
        assert hand_over_held(owner, keep=_UNIT) is release
        assert ledger.held_by_class()[_OUTSIDE] == kept
        if ends == "block-raised":
            raise RuntimeError("the send was never built")
    if ends == "block-raised":
        assert ledger.held_by_class()[_OUTSIDE] == 0
        return
    assert ledger.held_by_class()[_OUTSIDE] == kept
    beside = ledger.try_reserve(_UNIT - kept, caller=_OUTSIDE)
    assert beside is not None
    beside.release()
    swapped = threading.Event()

    def swap() -> None:
        with ledger.exclusive():
            swapped.set()

    swapping = threading.Thread(target=swap)
    swapping.start()
    assert _within(lambda: ledger.queued() == 1)
    assert not swapped.is_set()
    if ends == "called":
        release()
    else:
        owner = None
    swapping.join(5)
    assert swapped.is_set()
    assert ledger.held_by_class()[_OUTSIDE] == 0
    release()
    owner = None
    assert ledger.held_by_class()[_OUTSIDE] == 0
    assert ledger.try_reserve(_UNIT, caller=_OUTSIDE) is not None


def test_an_owner_freed_inside_a_grant_gives_its_bytes_back_after_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Garbage collection can free a handed-over reservation's owner on a thread already
    inside `_grant`, holding the ledger's lock. The owner's finalizer only queues the release,
    so the grant loop runs on unchanged: no exception, the waiter it was weighing is granted
    once when the queued bytes come back, and every byte and holder returns."""
    ledger = ByteLedger(
        budget_bytes=10 * _UNIT,
        studio_reserve_bytes=0,
        background_cap_bytes=10 * _UNIT,
        build_charge=5 * _UNIT,
        flat_charge=5 * _UNIT,
    )
    owners = [_Owner()]
    sending = ledger.try_reserve(6 * _UNIT, caller=_OUTSIDE)
    assert sending is not None
    with sending:
        sending.hand_over(owners[0], keep=6 * _UNIT)
    fits, take = ledger._fits, ledger._take
    freed_inside: list[bool] = []
    taken: list[object] = []

    def freeing_the_owner(waiter) -> bool:
        if owners:
            freed_inside.append(ledger._cond._is_owned())  # type: ignore[attr-defined]
            # The last reference goes, so the owner's finalizer runs here, inside `_grant`.
            owners.clear()
        return fits(waiter)

    def counted(waiter) -> None:
        taken.append(waiter)
        take(waiter)

    monkeypatch.setattr(ledger, "_fits", freeing_the_owner)
    monkeypatch.setattr(ledger, "_take", counted)

    granted = ledger.reserve(5 * _UNIT, caller=_OUTSIDE, timeout=5)

    assert freed_inside == [True]
    assert granted is not None
    assert len(taken) == 1
    assert ledger.held_by_class() == {**dict.fromkeys(CallerClass, 0), _OUTSIDE: 5 * _UNIT}
    assert (ledger._holders, ledger.queued()) == (1, 0)
    granted.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    assert (ledger._holders, ledger._non_studio_holders) == (0, 0)


def test_a_swap_cuts_off_sends_handed_over_and_waits_on_holders_alone() -> None:
    """A release swap waits on holders alone. When it queues it cuts off every send handed
    over before, which gives its bytes back as it stops, so a client that reads nothing for
    30 seconds stalls neither the swap nor the asks queued behind it: they wait as long as a
    holder granted before the swap takes to end. A hand-over while the swap waits refuses
    retryably and gives its bytes back with its block."""
    ledger = _small_ledger()
    slow_client = 30.0
    cut = threading.Event()
    stopped = threading.Event()

    def send(bytes_handed) -> None:
        # A client that reads nothing: the send stops only when it is cut off.
        cut.wait(slow_client)
        bytes_handed()
        stopped.set()

    file = _Owner()
    sending = ledger.try_reserve(4 * _UNIT, caller=_OUTSIDE)
    assert sending is not None
    with sending:
        handed = hand_over_held(file, keep=2 * _UNIT)
    handed.on_cut_off(cut.set)
    threading.Thread(target=send, args=(handed,), daemon=True).start()

    holder = ledger.try_reserve(_UNIT, caller=_OUTSIDE)
    late = ledger.try_reserve(_UNIT, caller=_STUDIO)
    assert holder is not None and late is not None
    held_in_swap: list[dict[CallerClass, int]] = []
    swapped_at: list[float] = []

    def swap() -> None:
        with ledger.exclusive():
            swapped_at.append(time.monotonic())
            held_in_swap.append(ledger.held_by_class())

    started = time.monotonic()
    swapping = threading.Thread(target=swap)
    swapping.start()
    assert _within(lambda: ledger.queued() == 1)
    behind: list[Reservation | None] = []
    asking = threading.Thread(
        target=lambda: behind.append(ledger.reserve(_UNIT, caller=_OUTSIDE, timeout=10))
    )
    asking.start()
    assert _within(lambda: ledger.queued() == 2)
    assert stopped.wait(5)
    # A holder granted before the swap hands over while it waits: refused, its bytes back.
    with pytest.raises(MintBackpressure), late:
        hand_over_held(_Owner(), keep=_UNIT)
    assert late.released
    time.sleep(0.2)
    holder.release()
    swapping.join(5)
    asking.join(5)

    assert held_in_swap == [{**dict.fromkeys(CallerClass, 0), _STUDIO: 10 * _UNIT}]
    assert swapped_at[0] - started < 5 < slow_client
    (granted,) = behind
    assert granted is not None
    granted.release()
    assert handed.cut
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    assert ledger.try_reserve(_UNIT, caller=_OUTSIDE) is not None


@pytest.mark.parametrize("seed", range(25))
def test_a_swap_a_hand_over_and_a_lapsing_lift_racing_conserve_every_byte(seed: int) -> None:
    """A send hands over, a release swap queues and a rebuild granted as Studio loses its
    Studio caller, all at once on three threads. Whichever order the ledger sees them in, none
    deadlocks: the hand-over is cut off or refused, the lift moves back to its class or keeps
    Studio's bytes, and the swap holds the whole budget as Studio alone. Every byte and every
    holder comes back."""
    rng = random.Random(seed)
    ledger = _small_ledger(_CheckedLedger)
    lifted = ledger.reserve(2 * _UNIT, caller=_OUTSIDE, timeout=5, lift=lambda: True)
    assert lifted is not None and lifted.caller is _STUDIO
    # Six outside units leave no room for the lifted two until the send shrinks or ends.
    sending = ledger.try_reserve(6 * _UNIT, caller=_OUTSIDE)
    assert sending is not None
    start = threading.Barrier(3)
    cut = threading.Event()
    held_in_swap: list[dict[CallerClass, int]] = []
    outcomes: dict[str, object] = {}
    errors: list[BaseException] = []

    def jitter() -> None:
        time.sleep(rng.random() / 1000)

    def send() -> None:
        try:
            file = _Owner()
            start.wait(5)
            jitter()
            try:
                with sending:
                    handed = hand_over_held(file, keep=2 * _UNIT)
            except MintBackpressure:
                outcomes["send"] = "refused"
                return
            # The swap's thread runs this; like the derived send's, it does not wait.
            handed.on_cut_off(cut.set)
            assert cut.wait(5), "the swap never cut the send off"
            handed()
            outcomes["send"] = "cut"
        except BaseException as exc:
            errors.append(exc)

    def swap() -> None:
        try:
            start.wait(5)
            jitter()
            with ledger.exclusive():
                held_in_swap.append(ledger.held_by_class())
        except BaseException as exc:
            errors.append(exc)

    def lapse() -> None:
        try:
            start.wait(5)
            jitter()
            outcomes["unlifted"] = lifted.unlift()
            lifted.release()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, daemon=True) for run in (send, swap, lapse)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert not any(thread.is_alive() for thread in threads), outcomes
    assert errors == []
    assert outcomes["send"] in {"cut", "refused"}
    assert held_in_swap == [{**dict.fromkeys(CallerClass, 0), _STUDIO: 10 * _UNIT}]
    assert getattr(ledger, "violations", []) == []
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    assert (ledger._holders, ledger._non_studio_holders) == (0, 0)
    assert ledger.try_reserve(7 * _UNIT, caller=_OUTSIDE) is not None


def test_a_release_of_more_than_was_granted_changes_nothing_and_stalls_no_waiter() -> None:
    """A give-back past what a class holds raises and leaves every balance as it was, so a
    later honest release still frees its bytes and the waiter behind them is granted."""
    ledger = _small_ledger()
    held = ledger.try_reserve(7 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    granted: list[Reservation | None] = []
    waiter = threading.Thread(
        target=lambda: granted.append(ledger.reserve(_UNIT, caller=_OUTSIDE, timeout=5))
    )
    waiter.start()
    assert _within(lambda: ledger.queued() == 1)

    overdrawn = Reservation(ledger=ledger, ask=8 * _UNIT, caller=_OUTSIDE, exclusive=False)
    with pytest.raises(ValueError, match="more than it granted"):
        overdrawn.release()

    assert ledger.held_by_class() == {_STUDIO: 0, _OUTSIDE: 7 * _UNIT, _BACKGROUND: 0}
    assert ledger.queued() == 1
    held.release()
    waiter.join(5)
    [reservation] = granted
    assert reservation is not None
    assert ledger.held_by_class() == {_STUDIO: 0, _OUTSIDE: _UNIT, _BACKGROUND: 0}
    reservation.release()


def test_no_door_asks_an_exclusive_hold_on_default_settings() -> None:
    """On the default settings every charge a door reserves, and the largest publish, fit the
    cap of each class that asks them, so no door's ask raises `AskAboveCap`."""
    ledger = build_ledger(DatasetsBuildSettings.from_env())
    asks = {
        (charge, caller): ask
        for charge, ask in (("build", ledger.build_charge), ("flat", ledger.flat_charge))
        for caller in CallerClass
    }
    asks |= {
        ("largest publish", caller): publish_charge(publish_decoded_cap(ledger, caller=caller))
        for caller in (_STUDIO, _OUTSIDE)
    }
    assert {key: ask for key, ask in asks.items() if ask > ledger.cap(key[1])} == {}


@pytest.mark.parametrize(
    ("caller", "source", "surface", "expected"),
    [
        ("conversation:" + "ab" * 16, "vouched", DeliverySurface.studio, _STUDIO),
        ("ip:203.0.113.7", "vouched", DeliverySurface.studio, _OUTSIDE),
        ("user:" + "cd" * 16, "vouched", DeliverySurface.studio, _OUTSIDE),
        ("conversation:" + "ab" * 16, "address", DeliverySurface.direct, _OUTSIDE),
        (None, "none", DeliverySurface.unknown, _OUTSIDE),
    ],
    ids=[
        "vouched-conversation",
        "vouched-ip-naming-studio",
        "vouched-user-naming-studio",
        "unvouched",
        "unresolved",
    ],
)
def test_only_a_vouched_conversation_caller_is_charged_as_studio(
    caller: str | None,
    source: CallerSource,
    surface: DeliverySurface,
    expected: CallerClass,
) -> None:
    """The Studio class may hold the whole budget and every work seat, so it goes to a vouched
    `conversation:` caller alone. A vouched address or account that names the Studio surface in
    `x-dfo-surface` is charged as outside."""
    token = set_delivery_identity(
        dataclasses.replace(
            UNRESOLVED_IDENTITY, caller=caller, caller_source=source, surface=surface
        )
    )
    try:
        assert caller_class() is expected
    finally:
        reset_delivery_identity(token)


def test_a_small_ask_holds_its_own_bytes_and_most_holders_bounds_every_holder() -> None:
    """An ask of one byte holds one byte, and the ledger admits no more than `most_holders`
    reservations at once however few bytes each holds, the count the store pool is sized
    for."""
    ledger = build_ledger(DatasetsBuildSettings.from_env())
    held = [ledger.try_reserve(1, caller=_STUDIO) for _ in range(ledger.most_holders)]
    assert all(reservation is not None for reservation in held)
    assert ledger.held_by_class()[_STUDIO] == ledger.most_holders
    assert ledger.try_reserve(1, caller=_STUDIO) is None
    for reservation in held:
        assert reservation is not None
        reservation.release()


@pytest.mark.parametrize(
    "callers",
    [(_OUTSIDE,) * 4, (_OUTSIDE, _BACKGROUND, _OUTSIDE, _OUTSIDE)],
    ids=["outside", "outside-and-background"],
)
def test_a_studio_build_finds_a_holder_beside_small_publishes_on_default_settings(
    callers: tuple[CallerClass, ...],
) -> None:
    """Studio keeps a holder as it keeps bytes. On default settings three small publishes by
    other callers, a decoded MiB each, take every holder other callers may hold and leave more
    than a build's bytes free: a fourth is refused, and a Studio build is granted at once,
    within the holders the default store pool serves."""
    settings = DatasetsBuildSettings.from_env()
    ledger = build_ledger(settings)
    ask = publish_charge(2**20)
    *granted, refused = (ledger.try_reserve(ask, caller=caller) for caller in callers)
    assert all(reservation is not None for reservation in granted)
    assert refused is None
    assert ledger.budget - sum(ledger.held_by_class().values()) >= ledger.build_charge
    studio = ledger.reserve(ledger.build_charge, caller=_STUDIO, timeout=0)
    assert studio is not None
    assert (ledger.most_holders, settings.store_pool_size) == (4, 10)
    studio.release()
    for reservation in granted:
        assert reservation is not None
        reservation.release()


def test_keep_waiting_is_asked_outside_the_ledger_lock() -> None:
    """`keep_waiting` may take other locks or read a store, so the ledger never holds its own
    lock while asking it, and a false answer ends the wait with nothing held."""
    ledger = ByteLedger.single(_UNIT)
    held = ledger.try_reserve(_UNIT, caller=_OUTSIDE)
    assert held is not None
    owned: list[bool] = []

    def keep_waiting() -> bool:
        owned.append(ledger._cond._is_owned())  # type: ignore[attr-defined]
        return len(owned) < 4

    assert (
        ledger.reserve(
            _UNIT, caller=_OUTSIDE, timeout=5, keep_waiting=keep_waiting, poll_seconds=0.01
        )
        is None
    )
    assert owned == [False] * 4
    assert ledger.queued() == 0
    held.release()


def test_a_wait_that_raises_leaves_no_ask_queued_and_no_bytes_held() -> None:
    """A `keep_waiting` that raises, and an interrupted wait, withdraw the ask. Nothing stays
    queued to block the outside asks behind it, and no bytes are granted to a caller that
    left."""
    ledger = _small_ledger()
    held = ledger.try_reserve(7 * _UNIT, caller=_OUTSIDE)
    assert held is not None
    calls: list[int] = []

    def keep_waiting() -> bool:
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("the store read failed")
        return True

    with pytest.raises(RuntimeError, match="store read"):
        ledger.reserve(
            _UNIT, caller=_OUTSIDE, timeout=5, keep_waiting=keep_waiting, poll_seconds=0.01
        )
    assert ledger.queued() == 0
    held.release()
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)
    assert ledger.try_reserve(7 * _UNIT, caller=_OUTSIDE) is not None


def test_an_interrupted_swap_wait_leaves_no_exclusive_ask_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A swap whose wait for the whole ledger is interrupted leaves the queue. The asks behind
    it are granted, and a swap that left does not hold the ledger whole."""
    ledger = _small_ledger()
    held = ledger.try_reserve(_UNIT, caller=_OUTSIDE)
    assert held is not None

    def interrupted(timeout: float | None = None) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(ledger._cond, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt), ledger.exclusive():
        pytest.fail("entered an exclusive hold while a build held bytes")
    monkeypatch.undo()
    assert ledger.queued() == 0
    assert ledger.try_reserve(_UNIT, caller=_OUTSIDE) is not None
    held.release()


@pytest.mark.parametrize(
    ("caller", "held", "taken"),
    [
        pytest.param(_OUTSIDE, {_OUTSIDE: 3}, True, id="outside-within-its-seats"),
        pytest.param(_OUTSIDE, {_OUTSIDE: 2, _BACKGROUND: 2}, False, id="outside-seats-full"),
        pytest.param(_BACKGROUND, {_OUTSIDE: 1, _BACKGROUND: 1}, True, id="background-free"),
        pytest.param(_BACKGROUND, {_BACKGROUND: 2}, False, id="background-seats-full"),
        pytest.param(_BACKGROUND, {_OUTSIDE: 4}, False, id="background-in-outside-seats"),
        pytest.param(_STUDIO, {_OUTSIDE: 2, _BACKGROUND: 2, _STUDIO: 5}, True, id="studio-any"),
    ],
)
def test_class_seats_keep_outside_and_background_callers_to_their_share(
    caller: CallerClass, held: dict[CallerClass, int], taken: bool
) -> None:
    """Four outside seats, two of them open to background callers, and Studio bound by
    nothing but the executor."""
    seats = ClassSeats(outside=4, background=2)
    for held_class, count in held.items():
        for _ in range(count):
            assert seats.take(held_class)
    assert seats.take(caller) is taken
    expected = dict.fromkeys(CallerClass, 0) | held
    if taken:
        expected[caller] += 1
        seats.give(caller)
        expected[caller] -= 1
    assert seats.held() == expected


# The default-sized service: six work threads, four outside seats, a ledger of three builds
# with one kept for Studio.
_MINTS = 6
_STAT_VARS = [f"LedgerGrant{letter}" for letter in "ABCDEFG"[: _MINTS + 1]]
_BASE_URL = "https://datacommons.one.org/core/api"
_PRINCIPAL = "website-secret"
_STUDIO_HEADERS = {
    "x-dfo-caller-principal": _PRINCIPAL,
    "x-dfo-caller": "conversation:" + "ab" * 16,
}


class _HeldBuilds:
    """An SDMX transport that holds every build in its fetch until released, recording the
    caller class each fetch runs as."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.entered: list[CallerClass] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            self.entered.append(caller_class())
        assert self.release.wait(timeout=10), "the test never released the builds"
        variable_param = request.url.params.get("c[variableMeasured]", "")
        stat_var = next(sv for sv in _STAT_VARS if sv in variable_param)
        return httpx.Response(
            200,
            text=_CSV_HEADER + _csv_row(stat_var=stat_var),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    def classes(self) -> list[CallerClass]:
        with self.lock:
            return list(self.entered)


def _graph() -> FakeMintGraphReader:
    arcs = {
        "typeOf": ("StatisticalVariable",),
        "observationProperties": ("recipient",),
        "measuredProperty": ("amount",),
    }
    return FakeMintGraphReader(
        arcs=dict.fromkeys(_STAT_VARS, arcs),
        facets={(sv, "country/KEN"): [_FACET] for sv in _STAT_VARS},
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )


def _coverage() -> FakeCoverageService:
    return FakeCoverageService(
        build_coverage_index(
            [(sv, "facet1", ABSENT_ENTITY, "country/KEN", [2015]) for sv in _STAT_VARS],
            role_names={sv: RoleNames(donor=None, recipient="recipient") for sv in _STAT_VARS},
            facet_metadata={
                "facet1": FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )


def test_a_studio_mint_builds_at_once_beside_six_outside_mints_on_default_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On default settings six outside mints arrive at once: four take the outside seats, two
    are refused 503, two of the seated build and two wait for ledger bytes. A Studio mint then
    takes a seat Studio keeps and the build Studio keeps, and builds while the outside builds
    still hold theirs."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)
    settings = DatasetsBuildSettings.from_env()
    assert (settings.work_max_concurrency, settings.work_outside_seats) == (6, 4)
    assert settings.materialise_budget_bytes == 3 * settings.materialise_build_charge_bytes
    assert settings.materialise_studio_reserve_bytes == settings.materialise_build_charge_bytes
    builds = _HeldBuilds()
    store = FakeDatasetStore()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(builds)),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=NullOperationStore(),
        coverage=_coverage(),
        settings=settings,
    )
    statuses: dict[str, int] = {}

    def mint(stat_var: str, headers: dict[str, str] | None) -> threading.Thread:
        def post() -> None:
            response = client.post(
                "/api/datasets", json=_scope(statvar=f"dcid:{stat_var}"), headers=headers
            )
            statuses[stat_var] = response.status_code

        thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
        thread.start()
        return thread

    try:
        outside = [mint(sv, None) for sv in _STAT_VARS[:_MINTS]]
        assert _within(lambda: sorted(statuses.values()) == [503, 503], seconds=10), statuses
        assert _within(lambda: len(builds.classes()) == 2, seconds=10)
        time.sleep(0.2)
        assert builds.classes() == [_OUTSIDE, _OUTSIDE], "an outside mint built past the cap"

        studio = mint(_STAT_VARS[_MINTS], _STUDIO_HEADERS)
        assert _within(lambda: len(builds.classes()) == 3, seconds=10)
        assert builds.classes()[-1] is _STUDIO
    finally:
        builds.release.set()
        for thread in [*outside, studio]:
            thread.join(timeout=20)
        client.__exit__(None, None, None)

    assert sorted(statuses.values()) == [200] * 5 + [503] * 2, statuses
    assert statuses[_STAT_VARS[_MINTS]] == 200
    assert builds.classes().count(_OUTSIDE) == 4


def test_a_studio_mint_joining_a_queued_outside_rebuild_moves_it_to_the_studio_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On default settings six outside mints arrive one after another: two build, two wait for
    ledger bytes and two are refused 503. A Studio mint of the scope the first waiting mint
    rebuilds joins that rebuild, which then reserves from the Studio class: it builds while the
    two outside builds still hold theirs, and the Studio mint answers once it ends."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)
    settings = DatasetsBuildSettings.from_env()
    builds = _HeldBuilds()
    store = FakeDatasetStore()
    cell = DepsCell()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(builds)),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=NullOperationStore(),
        coverage=_coverage(),
        settings=settings,
        deps_cell=cell,
    )
    ledger = cell.get().materialise_ledger
    statuses: dict[str, int] = {}
    threads: list[threading.Thread] = []

    def mint(key: str, stat_var: str, headers: dict[str, str] | None) -> None:
        def post() -> None:
            response = client.post(
                "/api/datasets", json=_scope(statvar=f"dcid:{stat_var}"), headers=headers
            )
            statuses[key] = response.status_code

        thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
        thread.start()
        threads.append(thread)

    try:
        for position, stat_var in enumerate(_STAT_VARS[:2]):
            mint(stat_var, stat_var, None)
            assert _within(lambda n=position + 1: len(builds.classes()) == n, seconds=10)
        for position, stat_var in enumerate(_STAT_VARS[2:4]):
            mint(stat_var, stat_var, None)
            assert _within(lambda n=position + 1: ledger.queued() == n, seconds=10)
        for stat_var in _STAT_VARS[4:_MINTS]:
            mint(stat_var, stat_var, None)
        assert _within(lambda: sorted(statuses.values()) == [503, 503], seconds=10), statuses

        mint("studio", _STAT_VARS[2], _STUDIO_HEADERS)
        # Well inside the ten seconds the held builds wait before they fail.
        assert _within(lambda: len(builds.classes()) == 3, seconds=3), ledger.held_by_class()
        assert ledger.held_by_class() == {
            _STUDIO: settings.materialise_build_charge_bytes,
            _OUTSIDE: 2 * settings.materialise_build_charge_bytes,
            _BACKGROUND: 0,
        }
    finally:
        builds.release.set()
        for thread in threads:
            thread.join(timeout=20)
        client.__exit__(None, None, None)

    assert statuses == {
        **dict.fromkeys(_STAT_VARS[:4], 200),
        **dict.fromkeys(_STAT_VARS[4:_MINTS], 503),
        "studio": 200,
    }


def test_a_studio_mint_joining_an_outside_build_that_holds_its_bytes_shares_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outside mint builds, holding outside bytes. A Studio mint of the same scope waits for
    that build under its own deadline and reserves nothing: the build keeps its outside
    charge, no second build starts, and both mints answer once it ends."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)
    settings = DatasetsBuildSettings.from_env()
    builds = _HeldBuilds()
    store = FakeDatasetStore()
    cell = DepsCell()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(builds)),
        artifact_store=FakeArtifactStore(),
        head_writer=LiveHeadStore(store=FakeVersionRecordDatasetStore()),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=NullOperationStore(),
        coverage=_coverage(),
        settings=settings,
        deps_cell=cell,
    )
    ledger = cell.get().materialise_ledger
    statuses: dict[str, int] = {}
    threads: list[threading.Thread] = []

    def mint(key: str, headers: dict[str, str] | None) -> None:
        def post() -> None:
            response = client.post(
                "/api/datasets", json=_scope(statvar=f"dcid:{_STAT_VARS[0]}"), headers=headers
            )
            statuses[key] = response.status_code

        thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
        thread.start()
        threads.append(thread)

    try:
        mint("outside", None)
        assert _within(lambda: builds.classes() == [_OUTSIDE], seconds=10)
        mint("studio", _STUDIO_HEADERS)
        time.sleep(0.3)
        assert builds.classes() == [_OUTSIDE]
        assert statuses == {}
        assert ledger.queued() == 0
        assert ledger.held_by_class() == {
            _STUDIO: 0,
            _OUTSIDE: settings.materialise_build_charge_bytes,
            _BACKGROUND: 0,
        }
    finally:
        builds.release.set()
        for thread in threads:
            thread.join(timeout=20)
        client.__exit__(None, None, None)

    assert statuses == {"outside": 200, "studio": 200}
    assert builds.classes() == [_OUTSIDE]


_SUBJECT = "spec_" + "c" * 32


def _three_unit_ledger() -> ByteLedger:
    """Three units of budget, one kept for Studio."""
    return ByteLedger(
        budget_bytes=3 * _UNIT,
        studio_reserve_bytes=_UNIT,
        background_cap_bytes=_UNIT,
        build_charge=_UNIT,
        flat_charge=_UNIT,
    )


def _studio_joins(flights: RebuildFlights, *, deadline: float) -> None:
    """A Studio caller of the subject joins its running rebuild and is refused at `deadline`."""
    with (
        admitting_as(_STUDIO),
        pytest.raises(MintBackpressure),
        flights.turn(_SUBJECT, deadline=deadline, wait_seconds=5.0),
    ):
        pytest.fail("entered while the rebuild was running")


def test_a_studio_caller_past_its_deadline_lifts_no_outside_rebuild() -> None:
    """Outside holders fill their class. An outside caller leads a rebuild, and a Studio caller
    whose deadline has passed joins it and is refused. The leader then asks as outside and is
    refused, and the Studio reserve stays free for the next Studio build."""
    ledger = _three_unit_ledger()
    fresh = contextvars.copy_context()
    filler = ledger.try_reserve(2 * _UNIT, caller=_OUTSIDE)
    assert filler is not None
    flights = RebuildFlights()
    with admitting_as(_OUTSIDE), flights.turn(_SUBJECT, deadline=None, wait_seconds=5.0):
        contextvars.copy_context().run(_studio_joins, flights, deadline=time.monotonic() - 1)
        with (
            pytest.raises(MintBackpressure),
            bounded_materialise_slot(
                ledger, charge=pricing.build(ledger.build_charge), wait_seconds=0
            ),
        ):
            pytest.fail("the leader built on the Studio reserve")

        def studio_build() -> dict[CallerClass, int]:
            with (
                admitting_as(_STUDIO),
                bounded_materialise_slot(
                    ledger, charge=pricing.build(ledger.build_charge), wait_seconds=0
                ),
            ):
                return ledger.held_by_class()

        assert fresh.run(studio_build) == {_STUDIO: _UNIT, _OUTSIDE: 2 * _UNIT, _BACKGROUND: 0}
    filler.release()


def test_an_outside_rebuild_returns_to_its_class_when_its_studio_caller_leaves() -> None:
    """Outside and Studio holders fill the ledger. An outside caller leading a rebuild waits for
    bytes, and a Studio caller joins it, which lifts the leader's ask to Studio, then leaves at
    its deadline. The leader's ask returns to the outside class before any bytes are free, so
    the Studio bytes given back go to the next Studio ask."""
    ledger = _three_unit_ledger()
    fresh = contextvars.copy_context()
    outside_filler = ledger.try_reserve(2 * _UNIT, caller=_OUTSIDE)
    studio_filler = ledger.try_reserve(_UNIT, caller=_STUDIO)
    assert outside_filler is not None
    assert studio_filler is not None
    flights = RebuildFlights()
    entered = threading.Event()
    leader_error: list[BaseException] = []

    def lead() -> None:
        try:
            with admitting_as(_OUTSIDE), flights.turn(_SUBJECT, deadline=None, wait_seconds=5):
                entered.set()
                with bounded_materialise_slot(
                    ledger, charge=pricing.build(ledger.build_charge), wait_seconds=5
                ):
                    pass
        except BaseException as exc:
            leader_error.append(exc)

    leader = threading.Thread(target=contextvars.copy_context().run, args=(lead,))
    leader.start()
    try:
        assert entered.wait(timeout=5)
        assert _within(lambda: ledger.queued() == 1)
        joiner = threading.Thread(
            target=contextvars.copy_context().run,
            args=(_studio_joins, flights),
            kwargs={"deadline": time.monotonic() + 0.5},
        )
        joiner.start()
        assert _within(lambda: [waiter.caller for waiter in ledger._queue] == [_STUDIO])
        joiner.join(timeout=5)
        assert _within(lambda: [waiter.caller for waiter in ledger._queue] == [_OUTSIDE], seconds=2)
        studio_filler.release()
        assert ledger.held_by_class() == {_STUDIO: 0, _OUTSIDE: 2 * _UNIT, _BACKGROUND: 0}

        def studio_build() -> int:
            with (
                admitting_as(_STUDIO),
                bounded_materialise_slot(
                    ledger, charge=pricing.build(ledger.build_charge), wait_seconds=0
                ),
            ):
                return ledger.held_by_class()[_STUDIO]

        assert fresh.run(studio_build) == _UNIT
    finally:
        outside_filler.release()
        leader.join(timeout=10)
    assert leader_error == []
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


@pytest.mark.parametrize(("outside_held", "fits"), [(_UNIT, True), (2 * _UNIT, False)])
def test_a_rebuild_granted_as_studio_returns_to_its_class_when_its_studio_caller_leaves(
    caplog: pytest.LogCaptureFixture, outside_held: int, fits: bool
) -> None:
    """A Studio caller waits on an outside caller's rebuild, so the leader is granted its bytes
    as Studio, and then leaves at its deadline while the rebuild runs. With room in the outside
    class the leader's bytes move there and the Studio reserve is free again. With the outside
    class full they stay Studio's, the build runs on, and one line says the lift was kept.
    Either way every byte goes back to the class that holds it when the build ends."""
    ledger = _three_unit_ledger()
    filler = ledger.try_reserve(outside_held, caller=_OUTSIDE)
    assert filler is not None
    flights = RebuildFlights()
    entered, go, granted, done = (threading.Event() for _ in range(4))
    leader_error: list[BaseException] = []

    def lead() -> None:
        try:
            with admitting_as(_OUTSIDE), flights.turn(_SUBJECT, deadline=None, wait_seconds=5):
                entered.set()
                assert go.wait(timeout=5)
                with bounded_materialise_slot(
                    ledger, charge=pricing.build(ledger.build_charge), wait_seconds=5
                ):
                    granted.set()
                    assert done.wait(timeout=10)
        except BaseException as exc:
            leader_error.append(exc)

    leader = threading.Thread(target=contextvars.copy_context().run, args=(lead,))
    leader.start()
    joiner = threading.Thread(
        target=contextvars.copy_context().run,
        args=(_studio_joins, flights),
        kwargs={"deadline": time.monotonic() + 1.0},
    )
    try:
        assert entered.wait(timeout=5)
        with caplog.at_level(logging.INFO, logger="datasets_api.admission"):
            joiner.start()
            assert _within(lambda: flights._running[_SUBJECT].is_lifted())
            go.set()
            assert granted.wait(timeout=5)
            assert ledger.held_by_class() == {
                _STUDIO: _UNIT,
                _OUTSIDE: outside_held,
                _BACKGROUND: 0,
            }
            joiner.join(timeout=5)
            assert not joiner.is_alive()
            held = ledger.held_by_class()
        kept = [
            getattr(record, JSON_FIELDS_ATTR)
            for record in caplog.records
            if getattr(record, JSON_FIELDS_ATTR, {}).get("event") == LEDGER_LIFT_KEPT
        ]
        if fits:
            assert held == {_STUDIO: 0, _OUTSIDE: 2 * _UNIT, _BACKGROUND: 0}
            assert kept == []
        else:
            assert held == {_STUDIO: _UNIT, _OUTSIDE: 2 * _UNIT, _BACKGROUND: 0}
            assert [(line["held_bytes"], line["asked_as"]) for line in kept] == [
                (_UNIT, _OUTSIDE.value)
            ]
    finally:
        go.set()
        done.set()
        leader.join(timeout=10)
        filler.release()
    assert leader_error == []
    assert ledger.held_by_class() == dict.fromkeys(CallerClass, 0)


def _within(condition, *, seconds: float = 5.0) -> bool:
    ends = time.monotonic() + seconds
    while time.monotonic() < ends:
        if condition():
            return True
        time.sleep(0.01)
    return condition()
