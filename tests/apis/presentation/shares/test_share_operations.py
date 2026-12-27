"""Share refusals and answer reads composed by both service surfaces."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.admission.retention_admission import (
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
)
from dfo_apis.presentation.shares import operations, search_parts
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.platform.wire.problem import Refusal

_DAY = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("refusal", "detail"),
    [
        (PinUnitHeld(retry_after=10), PinUnitHeld.detail),
        (PinBudgetExhausted(limit=1, now=_DAY), PinBudgetExhausted.detail),
        (OpenPinBudgetExhausted(limit=1, now=_DAY), OpenPinBudgetExhausted.detail),
    ],
    ids=["held", "budget", "open-budget"],
)
def test_a_pin_capacity_refusal_answers_the_pin_doors_detail(refusal: Refusal, detail: str):
    spec = operations.classify_shares_exception(refusal)

    assert (spec.status, spec.code, spec.detail) == (503, "service_unavailable", detail)


def test_a_version_without_a_csv_refuses_a_share_as_expired(monkeypatch: pytest.MonkeyPatch):
    """The remedy is an expired version's, a new version, so the cause is the same."""
    monkeypatch.setattr(search_parts.v2_versions, "get_withdrawal", lambda *_: None)
    version = SimpleNamespace(
        version_id="cv_" + "a" * 32,
        dataset_id="spec_" + "1" * 32,
        expires_at=None,
        files={},
    )

    part, refusal = search_parts._servable(object(), version)

    assert part is None
    assert refusal is not None and refusal.reason == "expired"


def test_only_a_derived_definition_has_no_legacy_query(monkeypatch: pytest.MonkeyPatch):
    def stored(identity: dict[str, object]) -> StoredDefinition:
        return StoredDefinition(
            spec_id="spec_" + "1" * 32,
            schema_version=1,
            identity=identity,
            identity_bytes=b"{}",
            identity_digest="",
            identity_version="2",
        )

    derived = {"identity_version": 2, "inputs": {"a": "spec_" + "2" * 32}, "steps": []}
    assert search_parts._query(stored(derived)) is None

    def broken(document):
        raise KeyError("slots")

    monkeypatch.setattr(search_parts, "definition_plan", broken)
    with pytest.raises(KeyError):
        search_parts._query(stored({"identity_version": 2, "shape": {"kind": "stat_var"}}))
