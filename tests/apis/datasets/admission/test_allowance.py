"""`LiveAllowanceLedger.spend` counts each caller's writes per kind and UTC day, and refuses past
the limit with a wait to the next UTC midnight. `refund` and `spending` give a unit back."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone

import pytest

from dfo_apis.datasets.admission.allowance import (
    BUDGET_KEY,
    AllowanceExhausted,
    AllowanceKind,
    LiveAllowanceLedger,
    Spend,
    spending,
)
from dfo_apis.datasets.admission.retention_admission import (
    PinBudgetExhausted,
    copy_to_pinned,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.artifacts.errors import ArtifactWriteError
from dfo_apis.stores.artifacts.store import Tier
from dfo_data_tools.platform.wire.caller import Caller
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

_NOON = datetime(2026, 6, 1, 12, tzinfo=UTC)
_ALICE = Caller(kind="address", key="ip:" + "a" * 32)
_BOB = Caller(kind="address", key="ip:" + "b" * 32)
_ACCOUNT = Caller(kind="account", key="user:" + "c" * 32)


@pytest.fixture
def ledger():
    store = FakeVersionRecordDatasetStore()
    try:
        yield LiveAllowanceLedger(
            store=store, limits={AllowanceKind.pin: 2, AllowanceKind.share: 1}
        )
    finally:
        store.close()


def test_a_caller_spends_up_to_its_limit_then_waits_for_utc_midnight(ledger):
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)

    with pytest.raises(AllowanceExhausted) as refused:
        ledger.spend(_ALICE, AllowanceKind.pin, _NOON)

    assert refused.value.code == "allowance_exhausted"
    assert refused.value.retryable is False
    assert refused.value.headers == {"Retry-After": str(12 * 3600)}


@pytest.mark.parametrize("other", [_BOB, _ACCOUNT], ids=["address", "account"])
def test_callers_kinds_and_days_count_apart(ledger, other: Caller):
    ledger.spend(_ALICE, AllowanceKind.share, _NOON)

    ledger.spend(other, AllowanceKind.share, _NOON)
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)
    ledger.spend(_ALICE, AllowanceKind.share, _NOON + timedelta(hours=12))
    with pytest.raises(AllowanceExhausted):
        ledger.spend(_ALICE, AllowanceKind.share, _NOON + timedelta(hours=11, minutes=59))


def test_the_day_is_the_utc_day_whatever_the_clocks_zone(ledger):
    """23:30 at UTC-2 on 31 May is 01:30 UTC on 1 June, the day `_NOON` falls on."""
    late = datetime(2026, 5, 31, 23, 30, tzinfo=timezone(timedelta(hours=-2)))
    ledger.spend(_ALICE, AllowanceKind.share, late)

    with pytest.raises(AllowanceExhausted) as refused:
        ledger.spend(_ALICE, AllowanceKind.share, _NOON)

    assert refused.value.headers == {"Retry-After": str(12 * 3600)}


def test_a_zero_limit_refuses_the_first_spend():
    ledger = LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(), limits={AllowanceKind.pin: 0}
    )

    with pytest.raises(AllowanceExhausted):
        ledger.spend(_ALICE, AllowanceKind.pin, _NOON)


@pytest.fixture
def claims():
    store = FakeVersionRecordDatasetStore()
    try:
        yield LiveAllowanceLedger(
            store=store,
            limits={AllowanceKind.pin: 1, AllowanceKind.pin_budget: 5},
        )
    finally:
        store.close()


def _counts(ledger: LiveAllowanceLedger) -> dict[tuple[str, str], int]:
    with ledger._store.transaction() as tx:
        rows = tx.fetch_all("SELECT caller_key, kind, count FROM datasets.caller_allowance")
    return {(row["caller_key"], row["kind"]): row["count"] for row in rows}


def test_spends_and_refunds_lock_rows_in_one_order_whatever_order_they_are_named(monkeypatch):
    store = FakeVersionRecordDatasetStore()
    ledger = LiveAllowanceLedger(store=store, limits=dict.fromkeys(AllowanceKind, 5))
    named = [
        Spend(_ALICE.key, AllowanceKind.pin),
        Spend(BUDGET_KEY, AllowanceKind.open_pin_budget),
        Spend(BUDGET_KEY, AllowanceKind.pin_budget),
    ]
    locked: list[tuple[str, ...]] = []

    class _Tx:
        def __init__(self, tx):
            self._tx = tx

        def __getattr__(self, name):
            return getattr(self._tx, name)

        def fetch_one(self, sql, params=()):
            if "datasets.caller_allowance" in sql:
                locked.append(tuple(params[:2]))
            return self._tx.fetch_one(sql, params)

    transaction = store.transaction

    @contextmanager
    def spied(**kwargs):
        with transaction(**kwargs) as tx:
            yield _Tx(tx)

    monkeypatch.setattr(store, "transaction", spied)

    spent_at = ledger.spend_units(named, clock=lambda: _NOON)
    spent = locked[:]
    locked.clear()
    ledger.refund_units(named, spent_at=spent_at)

    try:
        assert spent == locked
        assert [row[1] for row in spent[:2]] == ["pin_budget", "open_pin_budget"]
    finally:
        store.close()


class _Bucket(FakeArtifactStore):
    """A bucket whose copy raises `copy_raises`, after landing when `lands`, and whose pinned read
    fails when `read_fails`."""

    def __init__(self, *, lands=False, copy_raises=None, read_fails=False) -> None:
        super().__init__()
        self.lands = lands
        self.copy_raises = copy_raises
        self.read_fails = read_fails

    def copy(self, digest, *, from_tier, to_tier, source=None):
        if self.copy_raises is None or self.lands:
            copied = super().copy(digest, from_tier=from_tier, to_tier=to_tier)
        if self.copy_raises is not None:
            raise self.copy_raises
        return copied

    def exists(self, digest, *, tier, read=None):
        if self.read_fails:
            raise ArtifactWriteError(object_name=digest, digest=digest)
        return super().exists(digest, tier=tier)


_DIGEST = "sha256:a"


_WRITE_FAILED = ArtifactWriteError(object_name=_DIGEST, digest=_DIGEST)


def _pin(ledger: LiveAllowanceLedger, bucket: FakeArtifactStore, *, clock=lambda: _NOON) -> None:
    copy_to_pinned(
        bucket,
        _DIGEST,
        source=("working", _DIGEST),
        allowances=ledger,
        caller=None,
        clock=clock,
    )


_PIN_UNIT = {(BUDGET_KEY, "pin_budget"): 1}


@pytest.mark.parametrize(
    ("bucket", "units"),
    [
        pytest.param(
            _Bucket(lands=True, copy_raises=_WRITE_FAILED), _PIN_UNIT, id="landed-then-raised"
        ),
        pytest.param(_Bucket(copy_raises=_WRITE_FAILED), {}, id="never-landed"),
        pytest.param(
            _Bucket(copy_raises=_WRITE_FAILED, read_fails=True),
            _PIN_UNIT,
            id="unknown",
        ),
    ],
)
def test_a_copy_that_raises_settles_by_the_pinned_object(claims, bucket, units):
    bucket._objects[(_DIGEST, Tier.working.value)] = b"bytes"

    with pytest.raises(ArtifactWriteError):
        _pin(claims, bucket)

    assert _counts(claims) == units


@pytest.mark.parametrize(
    ("case", "transactions", "units"),
    [
        pytest.param("new", 1, {(BUDGET_KEY, "pin_budget"): 1}, id="new-copy"),
        pytest.param("deduplicated", 2, {}, id="deduplicated"),
        pytest.param("refused", 1, {(BUDGET_KEY, "pin_budget"): 1}, id="refused"),
    ],
)
def test_a_pin_opens_one_ledger_transaction_and_a_second_only_to_give_units_back(
    monkeypatch: pytest.MonkeyPatch, case: str, transactions: int, units: dict
):
    """A refund is a second transaction, and a copy that stands needs none."""
    store = FakeVersionRecordDatasetStore()
    ledger = LiveAllowanceLedger(store=store, limits={AllowanceKind.pin_budget: 1})
    bucket = _Bucket()
    bucket._objects[(_DIGEST, Tier.working.value)] = b"bytes"
    if case == "deduplicated":
        bucket._objects[(_DIGEST, Tier.pinned.value)] = b"bytes"
    if case == "refused":
        ledger.spend(Caller(kind="address", key=BUDGET_KEY), AllowanceKind.pin_budget, _NOON)
    opened = 0
    transaction = store.transaction

    def counted(**kwargs):
        nonlocal opened
        opened += 1
        return transaction(**kwargs)

    monkeypatch.setattr(store, "transaction", counted)

    try:
        copy_to_pinned(
            bucket,
            _DIGEST,
            source=("working", _DIGEST),
            allowances=ledger,
            caller=None,
            clock=lambda: _NOON,
        )
    except PinBudgetExhausted:
        assert case == "refused"

    assert opened == transactions
    assert _counts(ledger) == units


@pytest.mark.parametrize("committed", [True, False])
def test_a_pin_logs_a_refund_that_fails_and_does_not_repeat_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, committed: bool
):
    """The copy stands, so the failure is not raised. A connection can break after the refund was
    committed, and a second refund would then give back the unit of another copy."""
    ledger = LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(), limits={AllowanceKind.pin_budget: 5}
    )
    another = Spend(BUDGET_KEY, AllowanceKind.pin_budget)
    ledger.spend_units([another], clock=lambda: _NOON)
    bucket = _Bucket()
    bucket._objects[(_DIGEST, Tier.working.value)] = b"bytes"
    bucket._objects[(_DIGEST, Tier.pinned.value)] = b"bytes"
    refund_units = ledger.refund_units

    def broken(spends, *, spent_at: datetime) -> None:
        if committed:
            refund_units(spends, spent_at=spent_at)
        raise DatasetsStoreUnavailable("refunding failed", connection_broken=True)

    monkeypatch.setattr(ledger, "refund_units", broken)

    with caplog.at_level(logging.ERROR):
        copy_to_pinned(
            bucket,
            _DIGEST,
            source=("working", _DIGEST),
            allowances=ledger,
            caller=None,
            clock=lambda: _NOON,
        )

    assert _counts(ledger) == {(BUDGET_KEY, "pin_budget"): 1 if committed else 2}
    assert len([each for each in caplog.records if each.levelno == logging.ERROR]) == 1


class _Unreachable:
    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        raise OSError("connection reset")
        yield


def test_a_broken_connection_is_named_on_the_failure_it_raises():
    ledger = LiveAllowanceLedger(store=_Unreachable(), limits={AllowanceKind.pin: 1})

    with pytest.raises(DatasetsStoreUnavailable) as failed:
        ledger.refund(_ALICE, AllowanceKind.pin, _NOON)

    assert failed.value.connection_broken


def test_spends_together_take_every_unit_or_none():
    """A pin spends the shared budget and the caller's allowance together, so a caller past its
    allowance takes nothing from the budget every caller shares."""
    store = FakeVersionRecordDatasetStore()
    ledger = LiveAllowanceLedger(
        store=store, limits={AllowanceKind.open_pin_budget: 2, AllowanceKind.pin: 1}
    )
    budget = Spend(BUDGET_KEY, AllowanceKind.open_pin_budget)

    def pin(*spends: Spend) -> None:
        ledger.spend_units(spends, clock=lambda: _NOON)

    pin(budget, Spend(_ALICE.key, AllowanceKind.pin))
    with pytest.raises(AllowanceExhausted) as refused:
        pin(budget, Spend(_ALICE.key, AllowanceKind.pin))
    pin(budget, Spend(_BOB.key, AllowanceKind.pin))

    assert refused.value.kind is AllowanceKind.pin
    with pytest.raises(AllowanceExhausted) as spent_out:
        pin(budget)
    assert spent_out.value.kind is AllowanceKind.open_pin_budget


def test_a_refund_gives_one_unit_back_and_a_spent_out_day_spends_again(ledger):
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)

    ledger.refund(_ALICE, AllowanceKind.pin, _NOON)
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)
    ledger.refund(_ALICE, AllowanceKind.pin, _NOON)
    ledger.refund(_ALICE, AllowanceKind.pin, _NOON)
    ledger.refund(_ALICE, AllowanceKind.pin, _NOON)

    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)
    ledger.spend(_ALICE, AllowanceKind.pin, _NOON)
    with pytest.raises(AllowanceExhausted):
        ledger.spend(_ALICE, AllowanceKind.pin, _NOON)


def test_spending_refunds_the_unit_when_the_write_fails(ledger):
    with pytest.raises(RuntimeError), spending(ledger, _ALICE, AllowanceKind.share, _NOON):
        raise RuntimeError("the write failed")
    with spending(ledger, _ALICE, AllowanceKind.share, _NOON):
        pass

    with pytest.raises(AllowanceExhausted):
        ledger.spend(_ALICE, AllowanceKind.share, _NOON)


class _FullStore:
    """A dataset store at every limit, with no claim and no `hold` row, which records each
    statement."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        yield self

    def fetch_one(self, sql, params=()):
        self.statements.append(sql)

    def fetch_all(self, sql, params=()):
        self.statements.append(sql)
        return []


@pytest.mark.parametrize(
    ("setting", "statements"),
    [
        # The skipped upsert.
        pytest.param(None, 1, id="defaults"),
        # Then the `hold` read of an unfinished keep.
        pytest.param("DFO_V2_KEEPING", 2, id="keeping-on"),
        pytest.param("DFO_V2_MOUNT_DATASETS", 2, id="mount-datasets-on"),
    ],
)
def test_a_limit_reads_unfinished_keeps_only_with_a_v2_setting_on(monkeypatch, setting, statements):
    for name in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(name, raising=False)
    if setting is not None:
        monkeypatch.setenv(setting, "1")
    store = _FullStore()
    ledger = LiveAllowanceLedger(store=store, limits={AllowanceKind.pin: 1})  # ty: ignore[invalid-argument-type]

    with pytest.raises(AllowanceExhausted) as refused:
        ledger.spend(_ALICE, AllowanceKind.pin, _NOON)

    assert (refused.value.held_for, len(store.statements)) == (None, statements)
