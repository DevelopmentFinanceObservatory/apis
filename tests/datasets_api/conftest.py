"""Re-export spec-registry fixtures, provide the shared SQLite version store, and refuse a
database transaction under a ledger reservation in every test. Other datasets API test doubles
live in sibling modules.
"""

import pytest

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


@pytest.fixture
def version_store():
    store = FakeVersionRecordDatasetStore()
    try:
        yield store
    finally:
        store.close()
