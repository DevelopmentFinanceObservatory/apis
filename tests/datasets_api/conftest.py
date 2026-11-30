"""Re-export spec-registry fixtures, provide the shared SQLite version store, and check every
analysis summary served against the client contract (`served_summaries_are_checked`).
Other datasets API test doubles live in sibling modules.
"""

from collections.abc import Mapping
from typing import Any

import pytest
from dfo_client_contract.analysis_summary import check_wire_summary

from datasets_api import analysis
from tests.spec_registry.conftest import (  # noqa: F401 -- re-exported for datasets_api tests
    FakeDatasetStore,
    FakeRegistryState,
    FakeTransaction,
    identity_of_encoded_size,
    minimal_identity,
    wire_definition_for,
)

from ._version_record_store import FakeVersionRecordDatasetStore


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
