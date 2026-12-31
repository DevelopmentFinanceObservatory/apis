"""Component reservation and release interleavings on PostgreSQL."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from threading import Event

import pytest

from dfo_apis.datasets.admission.retention_admission import PinBudgetExhausted
from dfo_apis.datasets.serving.builds import component_retention, keeping, permanent_bytes
from dfo_apis.datasets.serving.builds.component_retention import Write
from dfo_apis.stores.database import takedown_causes
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.component_counts import keyed_count_key
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.telemetry.cloud_logging import JsonFormatter
from tests.apis.datasets.serving.builds._support import DirectoryCopies, DirectoryObjects, grant_for
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run"),
]

_DATASET = "spec_" + "a" * 32
_INPUT = "cv_" + "1" * 32
_DERIVED = "cv_" + "2" * 32
_OTHER = "cv_" + "3" * 32
_COUNTS = (("account", "component", 5), ("account", "cite", 5))
_WRITE = Write(
    intent_key="edit", component_id="comp_a", state_seq=1, versions=(_DERIVED,), keep=True
)
_CITE = replace(_WRITE, cite=_DERIVED, counts=_COUNTS)


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    runtime = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(runtime) if runtime else connect_live, size=3)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def copies(store: LiveDatasetStore, tmp_path: Path) -> DirectoryCopies:
    working = DirectoryObjects(tmp_path / "working")
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) VALUES (%s, 'spec2', %s, '')",
            (_DATASET, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="spec2")
        now = v2.database_now(tx)
        for version, inputs in ((_INPUT, {}), (_DERIVED, {"member": _INPUT}), (_OTHER, {})):
            name = f"{version}/job_1.1/csv"
            data = (version + "\n").encode()
            with working.create(name, grant=grant_for(working, name), content_type="") as sink:
                sink.write(data)
            v2.insert_version(
                tx,
                v2.Version(
                    version_id=version,
                    dataset_id=_DATASET,
                    built_at=now,
                    read_at=now,
                    release=None,
                    release_read_at=now,
                    facts=facts_of(rows_sha256=hashlib.sha256(data).hexdigest()),
                    files={
                        "csv": v2.RecordedFile(name, len(data), hashlib.sha256(data).hexdigest())
                    },
                    inputs=inputs,
                    expires_at=now + timedelta(days=30),
                ),
            )
    return DirectoryCopies(working, tmp_path / "pinned")


def _settle(store, write, outcome="committed"):
    return component_retention.settle(
        store, component_id=write.component_id, intent_key=write.intent_key, outcome=outcome
    )


def _holders(store, version):
    with store.transaction() as tx:
        return {(row.holder_kind, row.holder_id) for row in v2.live_holds(tx, version)}


def _version(store, version):
    with store.transaction() as tx:
        row = v2.get_version(tx, version)
    assert row is not None
    return row


def _counts(store):
    with store.transaction() as tx:
        return {
            (row["caller_key"], row["class"]): row["count"]
            for row in tx.fetch_all("SELECT caller_key, class, count FROM datasets.daily_count")
        }


def _permanent_bytes(store):
    with store.transaction() as tx:
        return tx.fetch_one("SELECT total FROM datasets.permanent_bytes")["total"]


def _expire(store, version):
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            (version,),
        )


def test_source_preflight_refuses_an_expired_transitive_input(store, copies):
    _expire(store, _INPUT)
    with pytest.raises(keeping.VersionExpired) as preflight:
        component_retention.check_sources(store, [_DERIVED])
    with pytest.raises(keeping.VersionExpired) as reservation:
        component_retention.reserve(store, copies, write=_WRITE)
    assert preflight.value.version_id == reservation.value.version_id == _INPUT


@pytest.mark.parametrize("gone", ["expired", "object-lost"])
def test_a_saved_source_is_held_without_an_input_that_cannot_be_copied(store, copies, gone):
    if gone == "expired":
        _expire(store, _INPUT)
    else:
        for path in (copies.source.root / _INPUT).rglob("*"):
            if path.is_file():
                path.unlink()
    saved = replace(_WRITE, saved=(_DERIVED,))
    for refused in (
        replace(_WRITE, intent_key="new"),
        replace(_CITE, intent_key="cited", saved=(_DERIVED,)),
    ):
        with pytest.raises(keeping.VersionExpired) as refusal:
            component_retention.reserve(store, copies, write=refused)
        assert refusal.value.version_id == _INPUT
        _settle(store, refused, "lost")

    component_retention.reserve(store, copies, write=saved)
    assert _settle(store, saved).state == "settled"
    assert _holders(store, _DERIVED) == {("component", saved.component_id)}
    assert _holders(store, _INPUT) == set()
    assert _version(store, _DERIVED).expires_at is None

    # The rule still needs the source itself.
    _expire(store, _OTHER)
    with pytest.raises(keeping.VersionExpired):
        component_retention.reserve(
            store,
            copies,
            write=replace(saved, intent_key="gone", versions=(_OTHER,), saved=(_OTHER,)),
        )


@pytest.mark.parametrize(
    ("paid_before", "budget", "kept", "asked"),
    [
        ((), 0, set(), 2),
        ((), 1, {_DERIVED}, 3),
        ((), 2, {_DERIVED, _OTHER}, 3),
        ((), 3, {_DERIVED, _OTHER, _INPUT}, 3),
        ((_OTHER,), 0, {_OTHER}, 1),
        ((_DERIVED,), 0, {_DERIVED}, 2),
    ],
)
def test_a_refused_spend_costs_only_the_version_it_was_refused_for(
    store, copies, paid_before, budget, kept, asked
):
    """The page keeps every version already paid for. A refused source is left out with its input,
    for which nothing is asked, and a refused input is left out alone."""
    for version in paid_before:
        keeping.keep(
            store, copies, version_id=version, holder=keeping.Holder("component", "comp_b")
        )
    asks = []

    def spend(tx):
        asks.append(tx)
        if len(asks) > budget:
            raise PinBudgetExhausted(limit=budget, now=v2.database_now(tx))

    sources = (_DERIVED, _OTHER)
    page = replace(_WRITE, versions=sources, saved=sources)
    component_retention.reserve(store, copies, write=page, spend=spend)
    assert _settle(store, page).state == "settled"
    holder = ("component", page.component_id)
    assert {v for v in (_INPUT, *sources) if holder in _holders(store, v)} == kept
    assert len(asks) == asked


def test_repair_before_reserve_leaves_a_tombstone(store, copies):
    assert _settle(store, _CITE, "lost").state == "refunded"
    with pytest.raises(component_retention.ReservationCancelled):
        component_retention.reserve(store, copies, write=_CITE)

    assert _settle(store, _CITE, "lost").state == "refunded"
    assert _counts(store) == {}
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()


@pytest.mark.parametrize("withdraw", [False, True])
def test_repair_while_keep_is_parked_prevents_late_hold(store, copies, monkeypatch, withdraw):
    entered = Event()
    resume = Event()
    keep = keeping.keep

    def parked_keep(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        return keep(*args, **kwargs)

    monkeypatch.setattr(keeping, "keep", parked_keep)
    with ThreadPoolExecutor(max_workers=1) as thread:
        writer = thread.submit(component_retention.reserve, store, copies, write=_CITE)
        try:
            assert entered.wait(5)
            if withdraw:
                component_retention.release_withdrawn(
                    store, component_id=_CITE.component_id, state_seq=2
                )
            else:
                assert _settle(store, _CITE, "lost").state == "refunded"
        finally:
            resume.set()
        refusal = (
            component_retention.ComponentWithdrawn
            if withdraw
            else component_retention.ReservationCancelled
        )
        with pytest.raises(refusal):
            writer.result(5)

    assert _settle(store, _CITE, "lost").state == "refunded"
    assert not any(_counts(store).values())
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()


def test_writer_stops_immediately_after_placing_a_hold(store, copies, monkeypatch):
    class WriterStopped(BaseException):
        pass

    def stop_after_insert(*args, **kwargs):
        assert _holders(store, _INPUT) == {("component_attempt", _CITE.intent_key)}
        raise WriterStopped

    with monkeypatch.context() as patch:
        patch.setattr(keeping, "_finish", stop_after_insert)
        with pytest.raises(WriterStopped):
            component_retention.reserve(store, copies, write=_CITE)

    assert _settle(store, _CITE, "lost").state == "refunded"
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()
    assert not any(_counts(store).values())
    with pytest.raises(component_retention.ReservationCancelled):
        component_retention.reserve(store, copies, write=_CITE)


def test_one_failed_citation_spares_another_attempt_and_the_winner_cites_once(
    store, copies, monkeypatch, caplog
):
    winner = replace(_CITE, intent_key="winner", component_id="comp_b")
    monkeypatch.setenv("DATASETS_PERMANENT_BYTES_BUDGET", "1")
    component_retention.reserve(store, copies, write=_CITE)
    component_retention.reserve(store, copies, write=winner)
    assert _settle(store, _CITE, "lost").state == "refunded"
    assert _holders(store, _INPUT) == {("component_attempt", winner.intent_key)}
    assert _version(store, _INPUT).cited_at is None

    assert _settle(store, winner).state == "settled"
    assert _settle(store, winner).state == "settled"
    total = sum(_version(store, version).files["csv"].bytes for version in (_DERIVED, _INPUT))
    assert _permanent_bytes(store) == total
    (warning,) = [
        record for record in caplog.records if record.getMessage() == "permanent_bytes_over_budget"
    ]
    entry = json.loads(JsonFormatter(project=None).format(warning))
    assert entry["event"] == "permanent_bytes_over_budget"
    assert entry["severity"] == "WARNING"
    assert entry["total"] == total
    assert entry["budget"] == 1
    assert _counts(store) == {("account", "component"): 1, ("account", "cite"): 1}
    component_retention.release_withdrawn(store, component_id=winner.component_id, state_seq=2)
    for version in (_DERIVED, _INPUT):
        assert _holders(store, version) == set()
        row = _version(store, version)
        assert row.cited_at is not None
        assert row.expires_at is None


def test_both_failed_citations_end_temporary_holds_after_a_partial_copy(store, copies):
    class IncompleteCopy:
        def copy(self, object_name, **kwargs):
            if object_name.startswith(_DERIVED):
                raise OSError("the derived copy stalled")
            return copies.copy(object_name, **kwargs)

    other = replace(_CITE, intent_key="other", component_id="comp_b")
    for attempt in (_CITE, other):
        with pytest.raises(keeping.KeepUnfinished):
            component_retention.reserve(store, IncompleteCopy(), write=attempt)
    assert _settle(store, _CITE, "lost").state == "refunded"
    assert _version(store, _INPUT).expires_at is None
    assert _settle(store, other, "lost").state == "refunded"
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()
    row = _version(store, _INPUT)
    assert row.expires_at == row.released_at + timedelta(days=30)
    assert row.cited_at is None
    assert _permanent_bytes(store) == 0
    assert not any(_counts(store).values())


def test_ordinary_derived_components_keep_transitive_inputs_until_the_last_release(store, copies):
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET inputs = %s WHERE id = %s",
            ({"intermediate": _DERIVED}, _OTHER),
        )
    write = replace(_WRITE, versions=(_OTHER,))
    other = replace(_WRITE, intent_key="other", component_id="comp_b")
    for attempt in (write, other):
        component_retention.reserve(store, copies, write=attempt)
        assert _settle(store, attempt).state == "settled"
    component_retention.release_withdrawn(store, component_id=other.component_id, state_seq=2)
    assert _holders(store, _INPUT) == {("component", write.component_id)}
    assert _version(store, _INPUT).expires_at is None
    component_retention.release_withdrawn(store, component_id=write.component_id, state_seq=2)
    for version in (_INPUT, _DERIVED, _OTHER):
        assert _holders(store, version) == set()
        row = _version(store, version)
        assert row.expires_at == row.released_at + timedelta(days=30)
        assert row.cited_at is None


def test_an_old_settlement_cannot_release_new_draws_or_pending_attempts(store, copies):
    newer = replace(_WRITE, intent_key="newer", state_seq=2, versions=(_OTHER,))
    pending = replace(_WRITE, intent_key="pending", state_seq=3, versions=(_INPUT,))
    for attempt in (_WRITE, newer, pending):
        component_retention.reserve(store, copies, write=attempt)
    assert _settle(store, newer).state == "settled"
    assert _settle(store, _WRITE).state == "settled"
    assert _settle(store, _WRITE).state == "settled"
    assert _holders(store, _DERIVED) == set()
    assert _holders(store, _OTHER) == {("component", _WRITE.component_id)}
    assert _holders(store, _INPUT) == {("component_attempt", pending.intent_key)}
    assert _settle(store, pending, "lost").state == "refunded"
    assert _holders(store, _INPUT) == set()


@pytest.mark.parametrize("order", [(2, 3, 4), (3, 2, 4), (4, 3, 2), (3, 4, 2)])
def test_a_page_draw_catches_up_with_unchecked_writes_that_settled_before_it(store, copies, order):
    """Whatever order a page's edit and the two unchecked writes after it settle in, the edit's
    draw stands with its `hold` rows, and a later takedown still finds it at the last sequence."""
    page = replace(_WRITE, versions=(_OTHER, _DERIVED))
    edit = replace(page, intent_key="edit 2", state_seq=2)
    unchecked = [
        replace(page, intent_key=f"edit {seq}", state_seq=seq, checked=False) for seq in (3, 4)
    ]
    component_retention.reserve(store, copies, write=replace(page, versions=(_OTHER,)))
    _settle(store, _WRITE)
    writes = {write.state_seq: write for write in (edit, *unchecked)}
    for write in writes.values():
        component_retention.reserve(store, copies, write=write)
    for seq in order:
        settled = component_retention.settle(
            store,
            component_id=page.component_id,
            intent_key=writes[seq].intent_key,
            outcome="committed",
            page_roots=page.versions,
            checked=writes[seq].checked,
        )
        assert settled.state == "settled"
    holder = ("component", page.component_id)
    assert _holders(store, _OTHER) == _holders(store, _DERIVED) == {holder}
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=_DERIVED, withdrawn_by="operator", reason="takedown")
    component_retention.reconcile_page_holds(
        store, component_id=page.component_id, state_seq=4, page_roots=page.versions
    )
    assert _holders(store, _DERIVED) == set()
    assert _holders(store, _OTHER) == {holder}


@pytest.mark.parametrize("newest_first", [False, True])
def test_refresh_preserves_existing_holds_across_replayed_settlements(store, copies, newest_first):
    component_retention.reserve(store, copies, write=_WRITE)
    assert _settle(store, _WRITE).state == "settled"
    fallback = replace(_WRITE, intent_key="fallback", state_seq=2, keep=False, keep_existing=True)
    refreshed = replace(fallback, intent_key="new-head", state_seq=3, versions=(_OTHER,))
    for intent in (fallback, refreshed):
        component_retention.reserve(store, copies, write=intent)
        component_retention.reserve(store, copies, write=intent)
    earlier, later = (refreshed, fallback) if newest_first else (fallback, refreshed)
    for intent in (earlier, later, earlier, later):
        assert _settle(store, intent).state == "settled"
    assert _holders(store, _INPUT) == _holders(store, _DERIVED) == set()
    assert _holders(store, _OTHER) == {("component", _WRITE.component_id)}


def test_owner_withdrawal_ends_pending_holds_even_at_the_daily_limit(store, copies):
    edit = replace(_CITE, counts=(("account", "component", 1),))
    deletion = replace(
        _WRITE, intent_key="delete", state_seq=2, versions=(), keep=False, withdraw=True
    )
    component_retention.reserve(store, copies, write=edit)
    component_retention.reserve(store, copies, write=deletion)
    assert _settle(store, deletion).state == "settled"
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()
    with pytest.raises(component_retention.ComponentWithdrawn):
        component_retention.reserve(store, copies, write=edit)
    assert _settle(store, edit, "lost").state == "refunded"
    assert not any(_counts(store).values())


def test_a_refused_count_rolls_back_every_charge_and_hold(store, copies):
    admitted = replace(_CITE, counts=(("account", "cite", 1),))
    blocked = replace(
        _CITE,
        intent_key="other",
        component_id="comp_b",
        counts=(("account", "cite", 1), ("a-address", "component", 1)),
    )
    component_retention.reserve(store, copies, write=admitted)
    assert _settle(store, admitted).state == "settled"
    with pytest.raises(component_retention.CountRefused) as refused:
        component_retention.reserve(store, copies, write=blocked)
    assert refused.value.metered_class == "cite"
    assert refused.value.limit == refused.value.used == 1
    assert _counts(store) == {("account", "cite"): 1}
    assert _holders(store, _DERIVED) == {("component", admitted.component_id)}


def test_refund_uses_the_reservation_day_and_leaves_other_callers_alone(store, copies):
    guest = replace(
        _WRITE, keep=False, counts=(("account", "component", 5), ("ip", "component", 5))
    )
    component_retention.reserve(store, copies, write=guest)
    with store.transaction() as tx:
        tx.execute("UPDATE datasets.component_settlement SET day = day - 1")
        tx.execute("UPDATE datasets.daily_count SET day = day - 1")
        tx.execute(
            "INSERT INTO datasets.daily_count (caller_key, class, day, count) "
            "VALUES ('ip', 'component', CURRENT_DATE, 3)"
        )
    component_retention.forget_caller(store, "account")
    assert _settle(store, guest, "lost").state == "refunded"
    assert _settle(store, guest, "lost").state == "refunded"
    with store.transaction() as tx:
        assert tx.fetch_all("SELECT caller_key, count FROM datasets.daily_count ORDER BY day") == [
            {"caller_key": "ip", "count": 0},
            {"caller_key": "ip", "count": 3},
        ]


def test_a_deleted_accounts_counts_and_charges_go_with_those_of_its_keys(store, copies):
    keyed = keyed_count_key("account")
    counts = (("account", "component", 5), (keyed, "component", 9), ("other", "component", 5))
    component_retention.reserve(store, copies, write=replace(_WRITE, keep=False, counts=counts))
    component_retention.forget_caller(store, "account")
    assert _counts(store) == {("other", "component"): 1}
    with store.transaction() as tx:
        (row,) = tx.fetch_all("SELECT counts FROM datasets.component_settlement")
    assert set(row["counts"]) == {"other"}


def test_takedown_after_reserve_keeps_count_but_refuses_citation(store, copies):
    component_retention.reserve(store, copies, write=_CITE)
    with store.transaction() as tx:
        v2.lock_retention(tx, exclusive=True)
        v2.insert_withdrawal(tx, version_id=_INPUT, withdrawn_by="operator", reason="withdrawn")
    result = _settle(store, _CITE)
    assert result.state == "withdrawn"
    assert result.withdrawal.version_id == _INPUT
    assert _settle(store, _CITE) == result
    with store.transaction() as tx:
        # A lift freed the version, and a build issued it again.
        takedown_causes.free_rows(tx, [_INPUT], [], freed_by="operator", reason="corrected")
        later = v2.database_now(tx) + timedelta(seconds=1)
        assert takedown_causes.end(tx, _INPUT, read_at=later, job="job_1")
    assert _settle(store, _CITE) == result
    assert _counts(store) == {("account", "component"): 1, ("account", "cite"): 1}
    assert _holders(store, _INPUT) == _holders(store, _DERIVED) == set()
    assert _version(store, _DERIVED).cited_at is None


def test_reconcile_measures_files_written_after_citation(store, copies):
    component_retention.reserve(store, copies, write=_CITE)
    assert _settle(store, _CITE).state == "settled"
    earlier = _permanent_bytes(store)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET files = files || %s WHERE id = %s",
            ({"xlsx": {"object_name": "later", "bytes": 25, "sha256": "digest"}}, _DERIVED),
        )
    assert permanent_bytes.reconcile(store) == earlier + 25
    assert _permanent_bytes(store) == earlier + 25
