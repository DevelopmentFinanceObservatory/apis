"""A guard that refuses a database transaction opened while the context holds a ledger
reservation (`pricing`, rules 2 and 3).
Every record read and write of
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
from pathlib import Path

import pytest

from dfo_apis.datasets.admission import ledger
from dfo_apis.datasets.admission.ledger import holding
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
    _VersionRecordFakeTransaction,
)

_SRC = Path(ledger.__file__).resolve().parents[3]


class HeldTransactionRefused(AssertionError):
    """A database transaction opened while the context held a ledger reservation."""


# The one transaction a store read of an object's bytes opens.
_STORE_READ = ("inventory.py", "get_location")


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


def refuse_held_transactions(
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """Make a transaction opened while the context holds a ledger reservation raise
    `HeldTransactionRefused`, and return where each refused one was opened. The patch is on the
    class, so every store view and copy refuses alike. Called again in the same test, it returns the
    list the guard already installed."""
    transaction = FakeVersionRecordDatasetStore.transaction
    installed = transaction.__dict__.get("refused")
    if isinstance(installed, list):
        return installed
    refused: list[str] = []

    @contextmanager
    def refusing(
        self: FakeVersionRecordDatasetStore, *, deadline: float | None = None
    ) -> Generator[_VersionRecordFakeTransaction, None, None]:
        frames = _service_frames()
        store_read = bool(frames) and (Path(frames[-1].filename).name, frames[-1].name) == (
            _STORE_READ
        )
        if holding() and not store_read:
            opened = _opened_by(frames)
            refused.append(opened)
            raise HeldTransactionRefused(opened)
        with transaction(self, deadline=deadline) as tx:
            yield tx

    # Read back by a second call in the same test.
    refusing.__dict__["refused"] = refused
    monkeypatch.setattr(FakeVersionRecordDatasetStore, "transaction", refusing)
    return refused
