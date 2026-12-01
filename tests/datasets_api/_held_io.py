"""A guard that refuses a database transaction opened while the context holds a ledger
reservation (`pricing`, rules 2 and 3), or holds bytes a reservation handed over to a send that
are not yet given back (rule 7): every record read and write of the stores the tests build goes
through `FakeVersionRecordDatasetStore.transaction`, an inventory write included, so an artifact
write under a reservation that is not deferred to the slot's end refuses too. The artifact
store's own lookup of where an object's bytes sit (`LiveArtifactInventory.get_location`) is part
of the store read of those bytes, which rule 2 allows, and opens its transaction unrefused.
`conftest.refused_held_transactions` installs it for every test in `tests/datasets_api`."""

from __future__ import annotations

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
# goes on to hold them runs in that context.
_handed: ContextVar[HandedBytes | None] = ContextVar("held_io_handed", default=None)


def _holding_handed() -> bool:
    """Whether the context handed bytes over that are not yet given back: their give-back, a
    finalizer, is still alive."""
    handed = _handed.get()
    return handed is not None and getattr(handed._give_back, "alive", False)


def _service_frames() -> list[traceback.FrameSummary]:
    """The service's frames on the stack, innermost last."""
    return [frame for frame in traceback.extract_stack() if frame.filename.startswith(_SRC)]


def _opened_by(frames: list[traceback.FrameSummary]) -> str:
    """The innermost service functions of `frames`, naming where a transaction was opened."""
    return " <- ".join(
        f"{Path(frame.filename).name}:{frame.name}" for frame in reversed(frames[-4:])
    )


def refuse_held_transactions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make a transaction opened while the context holds a ledger reservation, or bytes one
    handed over and has not had back, raise `HeldTransactionRefused`, and return where each
    refused one was opened. The patch is on
    the class, so every store view and copy refuses alike. Called again in the same test, it
    returns the list the guard already installed."""
    transaction = FakeVersionRecordDatasetStore.transaction
    installed = transaction.__dict__.get("refused")
    if isinstance(installed, list):
        return installed
    refused: list[str] = []
    hand_over = Reservation.hand_over

    def handing_over(self: Reservation, owner: object, *, keep: int) -> HandedBytes:
        handed = hand_over(self, owner, keep=keep)
        _handed.set(handed)
        return handed

    @contextmanager
    def refusing(
        self: FakeVersionRecordDatasetStore,
    ) -> Generator[_VersionRecordFakeTransaction, None, None]:
        frames = _service_frames()
        store_read = bool(frames) and (Path(frames[-1].filename).name, frames[-1].name) == (
            _STORE_READ
        )
        if (holding() or _holding_handed()) and not store_read:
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
