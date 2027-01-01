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
from dfo_apis.presentation.store.shares import SlotCheck
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.assembler.core.ports import FrameUnavailable
from dfo_data_tools.platform.wire.problem import Refusal
from tests.apis.presentation.shares.operation_support import ShareOperations, serving_shares
from tests.apis.presentation.shares.support import MOVED, STORED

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


def _live_share_checked_on_moved(shares: ShareOperations) -> dict:
    """A live share of one card made on `STORED`, whose slot's last check found `MOVED`."""
    share = shares.share(shares.card(), latest=True)
    card = shares.deps.share_store.read_share(share_id=share["id"]).slots[0].card
    assert card is not None
    at = shares.clock()
    assert shares.deps.share_store.set_slot_check(
        share_id=share["id"],
        slot=1,
        card=card,
        check=SlotCheck(frame=MOVED, freshness="current", checked_at=at, next_check_at=at),
        read=None,
    )
    return share


@pytest.mark.parametrize(
    ("reason", "kept"),
    [(None, MOVED), ("expired", STORED), ("revoked", STORED), ("recipe_missing", STORED)],
)
def test_a_snapshot_keeps_the_cards_frame_when_the_checked_one_is_gone(monkeypatch, reason, kept):
    with serving_shares() as shares:
        share = _live_share_checked_on_moved(shares)
        _refuse_pins(monkeypatch, shares, reason)

        reply = shares.snapshot(share["id"], token=share["write_token"])

        assert reply.status_code == 200, reply.text
        stored = shares.deps.share_store.read_share(share_id=share["id"])
        assert stored.mode == "snapshot"
        assert stored.slots[0].card is not None
        assert stored.slots[0].card.frame == kept


@pytest.mark.parametrize("reason", ["io", "busy"])
def test_a_snapshot_waits_for_a_checked_frame_a_later_pin_may_keep(monkeypatch, reason):
    with serving_shares() as shares:
        share = _live_share_checked_on_moved(shares)
        _refuse_pins(monkeypatch, shares, reason)

        with pytest.raises(FrameUnavailable) as refused:
            shares.snapshot(share["id"], token=share["write_token"])

        assert refused.value.reason == reason
        assert shares.deps.share_store.read_share(share_id=share["id"]).mode == "live"


def _refuse_pins(monkeypatch, shares: ShareOperations, reason) -> None:
    """Makes a pin of `MOVED` raise `reason`, when given."""
    pin = shares.frame_store.pin

    def refusing(*, frame_ref, component_id, caller=None):
        if reason is not None and frame_ref == MOVED:
            raise FrameUnavailable(reason=reason, detail="gone")
        return pin(frame_ref=frame_ref, component_id=component_id, caller=caller)

    monkeypatch.setattr(shares.frame_store, "pin", refusing)
