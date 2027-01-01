"""Refuses a database transaction opened while the context holds a ledger reservation (`pricing`,
rules 2 and 3). The store's lookup of where an object's bytes sit is part of that read, which
rule 2 allows. `conftest.refused_held_transactions` installs it for every test.
"""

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
    """A transaction opened under a ledger reservation."""


_STORE_READ = ("inventory.py", "get_location")


def _service_frames() -> list[traceback.FrameSummary]:
    return [
        frame for frame in traceback.extract_stack() if Path(frame.filename).is_relative_to(_SRC)
    ]


def _opened_by(frames: list[traceback.FrameSummary]) -> str:
    return " <- ".join(
        f"{Path(frame.filename).name}:{frame.name}" for frame in reversed(frames[-4:])
    )


def refuse_held_transactions(
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """Patched on the class, so every store view and copy refuses. A second call returns the
    installed list.
    """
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

    refusing.__dict__["refused"] = refused
    monkeypatch.setattr(FakeVersionRecordDatasetStore, "transaction", refusing)
    return refused
