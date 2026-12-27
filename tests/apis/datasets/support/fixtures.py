"""Re-export spec-registry fixtures, provide the shared SQLite version store, check every
analysis summary served against the client contract (`served_summaries_are_checked`), and refuse
a database transaction under a ledger reservation in every test. Other datasets API test doubles
live in sibling modules.
"""

from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from dfo_client_contract.analysis_summary import check_wire_summary

from dfo_apis.datasets.analysis.runner import answers
from dfo_apis.datasets.analysis.runner import requests as analysis
from dfo_data_tools.indexes.binding import release as release_context
from tests.apis.datasets._held_io import refuse_held_transactions
from tests.apis.datasets._legacy_held_io import watch_legacy_file_sends
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.stores.specs.conftest import (  # noqa: F401 -- re-exported for datasets_api tests
    FakeDatasetStore,
    FakeRegistryState,
    FakeTransaction,
    identity_of_encoded_size,
    minimal_identity,
    wire_definition_for,
)


@pytest.fixture(autouse=True)
def refused_held_transactions(monkeypatch: pytest.MonkeyPatch):
    """Refuse every database transaction a test opens while the context holds a ledger
    reservation, or bytes one handed over (`_held_io.refuse_held_transactions`), and fail the
    test on any refused one, a refusal the service caught included. The store read's location
    lookup is the one exemption."""
    refused = refuse_held_transactions(monkeypatch, sending=watch_legacy_file_sends(monkeypatch))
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


@pytest.fixture(autouse=True)
def served_summaries_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every summary `analysis.wire_summary` serves, fresh or stored, passes the contract's
    `check_wire_summary`. A test that replaces `wire_summary` serves what it gives."""
    served = analysis.wire_summary

    def checked(summary: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
        fitted = served(summary, **kwargs)
        check_wire_summary(fitted)
        return fitted

    monkeypatch.setattr(analysis, "wire_summary", checked)
    monkeypatch.setattr(answers, "wire_summary", checked)


@pytest.fixture
def release_from_request_scope() -> Iterator[None]:
    """Bind no release in the test's context, which a test client's app thread copies, so a
    request sees only the release its surface's request scope binds, as in production, and
    surface middleware, which runs before that scope, sees none."""
    token = release_context.BOUND.set(None)
    try:
        yield
    finally:
        release_context.BOUND.reset(token)
