"""A guard that refuses a database transaction opened while the context holds a ledger
reservation (`pricing`, rules 2 and 3), or bytes a reservation handed over to a send that are
not yet given back, in the context that handed them or on the event loop the send runs on
(rule 7): every record read and write of the stores the tests build goes
through `FakeVersionRecordDatasetStore.transaction`, an inventory write included, so an artifact
write under a reservation that is not deferred to the slot's end refuses too. The artifact
store's own lookup of where an object's bytes sit (`LiveArtifactInventory.get_location`) is part
of the store read of those bytes, which rule 2 allows, and opens its transaction unrefused.
`conftest.refused_held_transactions` installs it for every test in `tests/datasets_api`."""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import pytest

from datasets_api.ledger import HandedBytes, Reservation, holding

from ._version_record_store import FakeVersionRecordDatasetStore, _VersionRecordFakeTransaction

_SRC = str(Path(__file__).resolve().parents[2] / "src")


class HeldTransactionRefused(AssertionError):
    """A database transaction opened while the context held a ledger reservation."""


# The one transaction a store read of an object's bytes opens.
_STORE_READ = ("inventory.py", "get_location")

# The bytes the context's reservation handed over (`Reservation.hand_over`), as the code that
# handed them goes on in that context. Read only beside the test's own record of hand-overs,
# so a value a context keeps from an earlier test counts for nothing.
_handed_here: ContextVar[HandedBytes | None] = ContextVar("held_io_handed", default=None)


def _live(handed: HandedBytes) -> bool:
    """Whether `handed` is not yet given back: its give-back, a finalizer, is still alive."""
    return bool(getattr(handed._give_back, "alive", False))


def _on_event_loop() -> bool:
    """Whether the caller runs on a thread running an asyncio event loop, where a send of
    handed bytes runs (`doors.derived._HeldFileResponse`)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _holding_handed(handed: list[HandedBytes]) -> bool:
    """Whether the caller may hold bytes of `handed`, the test's hand-overs, not yet given
    back: the context handed them over, or the caller runs on the event loop while any is
    live. A request handled on a worker thread meanwhile holds none of them."""
    here = _handed_here.get()
    if here is not None and any(here is bytes_ for bytes_ in handed) and _live(here):
        return True
    return _on_event_loop() and any(_live(bytes_) for bytes_ in handed)


def _service_frames() -> list[traceback.FrameSummary]:
    """The service's frames on the stack, innermost last."""
    return [frame for frame in traceback.extract_stack() if frame.filename.startswith(_SRC)]


def _opened_by(frames: list[traceback.FrameSummary]) -> str:
    """The innermost service functions of `frames`, naming where a transaction was opened."""
    return " <- ".join(
        f"{Path(frame.filename).name}:{frame.name}" for frame in reversed(frames[-4:])
    )


def refuse_held_transactions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make a transaction opened while the context holds a ledger reservation, or bytes a
    reservation handed over in the test that are not yet given back (`_holding_handed`), raise
    `HeldTransactionRefused`, and return where each refused one was opened. The test's record
    of hand-overs ends with it, when the patch is undone. The patch is on the class, so every
    store view and copy refuses alike. Called again in the same test, it returns the list the
    guard already installed."""
    transaction = FakeVersionRecordDatasetStore.transaction
    installed = transaction.__dict__.get("refused")
    if isinstance(installed, list):
        return installed
    refused: list[str] = []
    handed: list[HandedBytes] = []
    hand_over = Reservation.hand_over

    def handing_over(self: Reservation, owner: object, *, keep: int) -> HandedBytes:
        bytes_ = hand_over(self, owner, keep=keep)
        handed.append(bytes_)
        _handed_here.set(bytes_)
        return bytes_

    @contextmanager
    def refusing(
        self: FakeVersionRecordDatasetStore,
    ) -> Generator[_VersionRecordFakeTransaction, None, None]:
        frames = _service_frames()
        store_read = bool(frames) and (Path(frames[-1].filename).name, frames[-1].name) == (
            _STORE_READ
        )
        if (holding() or _holding_handed(handed)) and not store_read:
            opened = _opened_by(frames)
            refused.append(opened)
            raise HeldTransactionRefused(opened)
        with transaction(self) as tx:
            yield tx

    # Read back by a second call in the same test.
    refusing.__dict__["refused"] = refused
    monkeypatch.setattr(FakeVersionRecordDatasetStore, "transaction", refusing)
    monkeypatch.setattr(Reservation, "hand_over", handing_over)
    return refused
