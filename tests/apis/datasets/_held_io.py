"""A guard that refuses a database transaction opened while the context holds a ledger
reservation (`pricing`, rules 2 and 3), or bytes a reservation handed over to a send that are
not yet given back, in the context that handed them or in the task sending them
(`doors.derived._HeldFileResponse.stream_response`, rule 7): every record read and write of
the stores the tests build goes through `FakeVersionRecordDatasetStore.transaction`, an
inventory write included, so an artifact write under a reservation that is not deferred to the
slot's end refuses too. The artifact
store's own lookup of where an object's bytes sit (`LiveArtifactInventory.get_location`) is part
of the store read of those bytes, which rule 2 allows, and opens its transaction unrefused.
`conftest.refused_held_transactions` installs it for every test in `tests/apis/datasets`."""

from __future__ import annotations

import traceback
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.util import find_spec
from pathlib import Path

import pytest
from starlette.types import Send

from dfo_apis.datasets.admission import ledger
from dfo_apis.datasets.admission.ledger import HandedBytes, Reservation, holding
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
    _VersionRecordFakeTransaction,
)

_SRC = Path(ledger.__file__).resolve().parents[3]


class HeldTransactionRefused(AssertionError):
    """A database transaction opened while the context held a ledger reservation."""


# The one transaction a store read of an object's bytes opens.
_STORE_READ = ("inventory.py", "get_location")

# The bytes the context's reservation handed over (`Reservation.hand_over`), as the code that
# handed them goes on in that context, until it gives them back. Read only beside the test's
# own record of hand-overs, so a value a context keeps from an earlier test counts for nothing.
_handed_here: ContextVar[HandedBytes | None] = ContextVar("held_io_handed", default=None)

# The bytes the task's send holds (`HeldFileResponse.stream_response`) while it runs.
_sending: ContextVar[HandedBytes | None] = ContextVar("held_io_sending", default=None)


def _live(handed: HandedBytes) -> bool:
    """Whether `handed` is not yet given back: its give-back, a finalizer, is still alive."""
    return bool(getattr(handed._give_back, "alive", False))


def _holding_handed(handed: list[HandedBytes]) -> bool:
    """Whether the caller holds bytes of `handed`, the test's hand-overs, not yet given back:
    the context handed them over, or the caller is the task sending them. Other work, on a
    worker thread or on any event loop, holds none of them."""
    return any(
        held is not None and any(held is bytes_ for bytes_ in handed) and _live(held)
        for held in (_handed_here.get(), _sending.get())
    )


def _service_frames() -> list[traceback.FrameSummary]:
    """The service's frames on the stack, innermost last."""
    return [
        frame for frame in traceback.extract_stack() if Path(frame.filename).is_relative_to(_SRC)
    ]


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
    give_back = HandedBytes.__call__

    def handing_over(self: Reservation, owner: object, *, keep: int) -> HandedBytes:
        bytes_ = hand_over(self, owner, keep=keep)
        handed.append(bytes_)
        _handed_here.set(bytes_)
        return bytes_

    def giving_back(self: HandedBytes) -> None:
        give_back(self)
        if _handed_here.get() is self:
            _handed_here.set(None)

    @contextmanager
    def refusing(
        self: FakeVersionRecordDatasetStore, *, deadline: float | None = None
    ) -> Generator[_VersionRecordFakeTransaction, None, None]:
        frames = _service_frames()
        store_read = bool(frames) and (Path(frames[-1].filename).name, frames[-1].name) == (
            _STORE_READ
        )
        if (holding() or _holding_handed(handed)) and not store_read:
            opened = _opened_by(frames)
            refused.append(opened)
            raise HeldTransactionRefused(opened)
        with transaction(self, deadline=deadline) as tx:
            yield tx

    # Read back by a second call in the same test.
    refusing.__dict__["refused"] = refused
    monkeypatch.setattr(FakeVersionRecordDatasetStore, "transaction", refusing)
    monkeypatch.setattr(Reservation, "hand_over", handing_over)
    monkeypatch.setattr(HandedBytes, "__call__", giving_back)
    _watch_legacy_file_sends(monkeypatch)
    return refused


def _watch_legacy_file_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    """The legacy streaming response has its own sending task."""
    if find_spec("dfo_apis.datasets.doors.computed.derived") is None:
        return

    from dfo_apis.datasets.doors.computed.derived import HeldFileResponse

    stream_response = HeldFileResponse.stream_response

    async def sending(self: HeldFileResponse, send: Send) -> None:
        token = _sending.set(self._release)
        try:
            await stream_response(self, send)
        finally:
            _sending.reset(token)

    monkeypatch.setattr(HeldFileResponse, "stream_response", sending)
