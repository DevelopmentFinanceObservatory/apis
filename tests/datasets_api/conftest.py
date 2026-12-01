"""Re-export spec-registry fixtures, provide the shared SQLite version store, refuse a
database transaction under a ledger reservation in every test, and keep every test off the
machine's memory limit. Other datasets API test doubles live in sibling modules.
"""

import pytest

from datasets_api import config
from tests.spec_registry.conftest import (  # noqa: F401 -- re-exported for datasets_api tests
    FakeDatasetStore,
    FakeRegistryState,
    FakeTransaction,
    identity_of_encoded_size,
    minimal_identity,
    wire_definition_for,
)

from ._held_io import refuse_held_transactions
from ._version_record_store import FakeVersionRecordDatasetStore


@pytest.fixture(autouse=True)
def refused_held_transactions(monkeypatch: pytest.MonkeyPatch):
    """Refuse every database transaction a test opens while the context holds a ledger
    reservation, or bytes one handed over (`_held_io.refuse_held_transactions`), and fail the
    test on any refused one, a refusal the service caught included. The store read's location
    lookup is the one exemption."""
    refused = refuse_held_transactions(monkeypatch)
    yield refused
    assert refused == [], (
        f"transactions opened under a ledger reservation or handed bytes: {refused}"
    )


@pytest.fixture(autouse=True)
def unknown_memory_limit(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Point the memory limit's sources (`config.CGROUP_MEMORY_LIMITS`, `config.MEMINFO`) at
    missing files, so no test reads the machine it runs on. A test that wants a limit patches
    its own."""
    missing = tmp_path / "no-memory-limit"
    monkeypatch.setattr(config, "CGROUP_MEMORY_LIMITS", (missing / "memory.max",))
    monkeypatch.setattr(config, "MEMINFO", missing / "meminfo")


@pytest.fixture
def version_store():
    store = FakeVersionRecordDatasetStore()
    try:
        yield store
    finally:
        store.close()
