"""Guest and account fences across the Presentation and Dataset stores."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from dfo_apis.datasets.serving.builds import component_retention, expiry, keeping
from dfo_apis.maintenance import upkeep
from dfo_apis.presentation.components import accounts, withdraw, write
from dfo_apis.presentation.store.v2_components import Owner, SubjectInactive, fence_subject
from dfo_apis.stores.database import v2_versions
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import SpendLedger
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_data_tools.platform.wire.caller import account_key
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.test_component_retention_live import (
    _DERIVED,
    _INPUT,
    _OTHER,
    _counts,
    _holders,
)
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

copies = dataset_fixtures.copies
store = dataset_fixtures.store
presentation = writer_fixtures.presentation

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both live store DSNs",
    ),
]

_SOURCE = writer_fixtures._SOURCE
_write = writer_fixtures._write
_GUEST = _SOURCE.model_copy(
    update={
        "actor_key": "guest:visitor",
        "owner": Owner(kind="guest", subject="visitor"),
        "cite": None,
        "counts": (("visitor", "component", 500), ("address", "component", 500)),
    }
)
# An unpublished component of a guest keeps nothing, so its version can expire.
_UNHELD = _GUEST.model_copy(update={"editing_state": {"kind": "citation", "published": False}})


def test_account_deletion_withdraws_all_501_components_and_leaves_the_cite(
    presentation, store, copies, monkeypatch
):
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", "test-key")
    asked, other = (
        V2Caller(Tier.SIGNED_IN, user, spend_key=account_key(user, hmac_key="test-key"))
        for user in ("account", "another")
    )
    ledger = SpendLedger(store=store, settings=SpendSettings())
    for caller in (asked, other):
        ledger.settle(ledger.reserve(caller, 5_000), 1_000)
    _write(presentation, store, copies, _SOURCE)
    with presentation.transaction() as tx:
        rows = tx.fetch_all(
            """
            WITH created AS (
                INSERT INTO presentation.v2_component
                    (id, kind, owner_kind, owner, published, current_revision, state_seq)
                SELECT 'comp_' || lpad(n::text, 26, '0'), 'note', 'user', 'account', true, 1, 1
                FROM generate_series(1, 500) n RETURNING id
            )
            INSERT INTO presentation.v2_component_revision (component_id, revision, editing_state)
            SELECT id, 1, '{"kind":"note"}' FROM created RETURNING component_id
            """
        )
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
            "SELECT %s, 'component', unnest(%s::text[])",
            (_DERIVED, [row["component_id"] for row in rows]),
        )
        tx.execute(
            "INSERT INTO datasets.daily_count (caller_key, class, count, day) "
            "SELECT 'account', 'component', 500, (now() AT TIME ZONE 'UTC')::date"
        )
    assert accounts.delete_account(
        presentation=presentation, datasets=store, user="account"
    ) == accounts.AccountDeletion(withdrawn=501, cancelled=0)
    assert accounts.delete_account(
        presentation=presentation, datasets=store, user="account"
    ) == accounts.AccountDeletion(withdrawn=0, cancelled=0)
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT caller_key FROM datasets.daily_count ORDER BY caller_key")
    assert [row["caller_key"] for row in rows] == ["tier:other", "tier:total", other.spend_key]
    for version_id in (_DERIVED, _INPUT):
        assert _holders(store, version_id) == set()
        with store.transaction() as tx:
            row = v2_versions.get_version(tx, version_id)
        assert row.cited_at is not None
        assert row.expires_at is None
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            "SELECT count(*) AS total FROM presentation.component_withdrawal WHERE released_at IS NOT NULL"
        ) == {"total": 501}


def _account(subject: str) -> write.Edit:
    return writer_fixtures._NOTE.model_copy(
        update={"actor_key": f"user:{subject}", "owner": Owner(kind="user", subject=subject)}
    )


def _finish(presentation, store, monkeypatch) -> accounts.FinishedDeletions:
    """The deletion step of `recover`, on the test's Presentation database."""
    monkeypatch.setenv("PRESENTATION_STORE_RUNTIME_DB_USER", "runtime")
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    return upkeep.finish_account_deletions(store)


@pytest.mark.parametrize("cut", ["between-withdrawals", "before-the-release", "moved-guest"])
def test_the_upkeep_finishes_a_deletion_that_was_cut_off(
    presentation, store, copies, monkeypatch, cut
):
    kept = _write(presentation, store, copies, _account("another"))
    edits = [_SOURCE]
    if cut == "between-withdrawals":
        edits.append(_account("account"))
    elif cut == "moved-guest":
        edits = [_GUEST]
    owned = [_write(presentation, store, copies, edit).component_id for edit in edits]
    if cut == "moved-guest":
        with presentation.transaction() as tx:
            fence_subject(tx, _GUEST.owner, moved_to=_SOURCE.owner)
    assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions()

    withdraw_one = accounts.withdraw_component
    calls = []

    def stop(*args, **kwargs):
        raise writer_fixtures.WriterStopped

    def stop_at_the_last(**kwargs):
        calls.append(kwargs["component_id"])
        if len(calls) == len(owned):
            stop()
        return withdraw_one(**kwargs)

    with monkeypatch.context() as patch:
        if cut == "before-the-release":
            patch.setattr(withdraw, "release_withdrawal", stop)
        else:
            patch.setattr(accounts, "withdraw_component", stop_at_the_last)
        with pytest.raises(writer_fixtures.WriterStopped):
            accounts.delete_account(presentation=presentation, datasets=store, user="account")

    assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions(finished=1)
    with presentation.transaction() as tx:
        released = tx.fetch_all(
            "SELECT component_id FROM presentation.component_withdrawal "
            "WHERE released_at IS NOT NULL"
        )
    assert {row["component_id"] for row in released} == set(owned)
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()
    with store.transaction() as tx:
        assert tx.fetch_all("SELECT 1 FROM datasets.daily_count WHERE caller_key = 'account'") == []
    assert writer_fixtures._component(presentation, kept.component_id)["withdrawn_at"] is None
    assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions()


def test_a_closed_account_whose_deletion_fails_is_finished_later_and_does_not_stop_the_others(
    presentation, store, copies, monkeypatch
):
    subjects = ("account-1", "account-2")
    owned = {
        subject: _write(presentation, store, copies, _account(subject)).component_id
        for subject in subjects
    }
    again = _account("account-1").model_copy(
        update={"component_id": write.mint_v2_component_id(), "dedup_key": "again"}
    )
    beside = _write(presentation, store, copies, again).component_id
    # Withdrawals go in the order of the ids, so the one that fails comes first.
    owned["account-1"], beside = sorted([owned["account-1"], beside])

    def no_database(*args, **kwargs):
        raise OSError("the database is unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(accounts.v2_components, "fence_subject", no_database)
        with pytest.raises(OSError):
            accounts.delete_account(presentation=presentation, datasets=store, user="account-1")
    assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions()
    with presentation.transaction() as tx:
        fence_subject(tx, Owner(kind="user", subject="account-2"))
    withdraw_one = accounts.withdraw_component

    def refuse_the_first(**kwargs):
        if kwargs["component_id"] == owned["account-1"]:
            no_database()
        return withdraw_one(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(accounts, "withdraw_component", refuse_the_first)
        closed = accounts.delete_account(
            presentation=presentation, datasets=store, user="account-1"
        )
        assert not closed.erased
        with pytest.raises(SubjectInactive):
            _write(
                presentation, store, copies, again.model_copy(update={"dedup_key": "after-closing"})
            )
        assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions(
            finished=1, failed=1
        )
    for gone in (beside, owned["account-2"]):
        assert writer_fixtures._component(presentation, gone)["withdrawn_at"] is not None
    assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions(finished=1)
    assert writer_fixtures._component(presentation, owned["account-1"])["withdrawn_at"] is not None
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()
    assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions()


def test_deleting_an_account_erases_what_the_person_wrote(presentation, store, copies, monkeypatch):
    """The text goes from every revision and every write, a component withdrawn before, a moved
    guest's and a create that never committed included, and nothing of another account's does.
    The account is finished once its last v1 share is taken down."""
    words = {"title": "My title", "text": "My words"}

    def wrote(edit: write.Edit) -> str:
        state = edit.editing_state | words
        edit = edit.model_copy(update={"editing_state": state})
        return _write(presentation, store, copies, edit).component_id

    def states(*ids: str) -> list[dict]:
        with presentation.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT editing_state FROM presentation.v2_component_revision "
                "WHERE component_id = ANY(%s)",
                (list(ids),),
            )
        return [row["editing_state"] for row in rows]

    own, guests, others = wrote(_SOURCE), wrote(_GUEST), wrote(_account("another"))
    earlier = wrote(_account("account"))
    withdraw.withdraw_component(
        presentation=presentation, datasets=store, component_id=earlier, cause="owner", by="account"
    )
    with presentation.transaction() as tx:
        # A write whose settlement was cut off, and two creates that never made a component.
        tx.execute(
            "UPDATE presentation.component_write SET state = 'committed' WHERE component_id = %s",
            (own,),
        )
        for place, made in enumerate((own, guests)):
            tx.execute(
                "INSERT INTO presentation.component_write SELECT (jsonb_populate_record(w, "
                "to_jsonb(w) || jsonb_build_object('intent_key', %s::text, 'dedup_key', %s::text, "
                "'batch_id', gen_random_uuid(), 'component_id', %s::text, "
                "'state', 'refunded', 'result_revision', NULL))).* "
                "FROM presentation.component_write w WHERE component_id = %s",
                (str(place) * 64, f"refused-{place}", write.mint_v2_component_id(), made),
            )
        fence_subject(tx, _GUEST.owner, moved_to=_SOURCE.owner)
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, title, payload, owner, deleted_at) "
            "VALUES ('aaaaaaaa', 'canvas', 'live', 'Mine', '{}', 'account', now()), "
            "('bbbbbbbb', 'canvas', 'live', 'Theirs', '{}', 'another', now()), "
            "('cccccccc', 'canvas', 'live', 'Shown', '{}', 'account', NULL)"
        )
        erase = "SELECT presentation.erase_account_text('account') AS erased"
        # An account that is not deleted keeps its text, whoever calls the function.
        assert tx.fetch_one(erase) == {"erased": False}

    waiting = accounts.delete_account(presentation=presentation, datasets=store, user="account")
    assert not waiting.erased

    for state in states(own, guests, earlier):
        assert state.keys() <= {"kind", "published"}
    assert [words.items() <= state.items() for state in states(others)] == [True]
    with presentation.transaction() as tx:
        requests = tx.fetch_all(
            "SELECT DISTINCT component_id FROM presentation.component_write "
            "WHERE request::text LIKE '%My words%'"
        )
        assert requests == [{"component_id": others}]
        shares = tx.fetch_all("SELECT title FROM presentation.share ORDER BY id")
        assert shares == [{"title": None}, {"title": "Theirs"}, {"title": "Shown"}]
        tx.execute("UPDATE presentation.share SET deleted_at = now() WHERE id = 'cccccccc'")
    for finished in (1, 0):
        assert _finish(presentation, store, monkeypatch) == accounts.FinishedDeletions(
            finished=finished
        )
    with presentation.transaction() as tx:
        assert tx.fetch_all("SELECT title FROM presentation.share WHERE id = 'cccccccc'") == [
            {"title": None}
        ]


def _page(owner: Owner, dedup_key: str, items: list[str]) -> write.Edit:
    return write.Edit(
        actor_key=f"{owner.kind}:{owner.subject}",
        dedup_key=dedup_key,
        component_id=write.mint_v2_component_id(),
        owner=owner,
        editing_state={"kind": "page", "items": items},
        items=tuple(write.PageItem(id=item) for item in items),
    )


def _with_copies(presentation, store, copies, *, named: str) -> tuple[write.WriteResult, list[str]]:
    """A page of the account that shows `named` and three charts made in the page's own write."""
    charts = [
        _SOURCE.model_copy(
            update={
                "component_id": write.mint_v2_component_id(),
                "dedup_key": f"copy-{place}",
                "cite": None,
                "counts": (),
            }
        )
        for place in range(3)
    ]
    made = [chart.component_id for chart in charts]
    page = _page(_SOURCE.owner, "page", [named, *made])
    results = write.write_components(
        presentation=presentation, datasets=store, copies=copies, edits=[*charts, page]
    )
    return results[-1], made


def _live(presentation, component_ids) -> set[str]:
    with presentation.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT id FROM presentation.v2_component WHERE id = ANY(%s) AND withdrawn_at IS NULL",
            (list(component_ids),),
        )
    return {row["id"] for row in rows}


@pytest.mark.parametrize("finish", ["at-once", "repeat", "upkeep"])
def test_a_withdrawn_page_takes_the_copies_made_with_it(
    presentation, store, copies, monkeypatch, finish
):
    named = _write(presentation, store, copies, _account("account")).component_id
    page, made = _with_copies(presentation, store, copies, named=named)
    *gone, shared = made
    other = _write(
        presentation,
        store,
        copies,
        _page(Owner(kind="user", subject="another"), "other", [shared]),
    ).component_id
    withdrawal = write.Edit(
        actor_key=_SOURCE.actor_key,
        dedup_key="withdraw",
        component_id=page.component_id,
        base_seq=page.state_seq,
        operation="withdraw",
        expected_owner=_SOURCE.owner,
        owner=_SOURCE.owner,
    )
    if finish == "at-once":
        _write(presentation, store, copies, withdrawal)
    else:
        release, released = component_retention.release_withdrawn, []

        def stop_at_the_second(*args, **kwargs):
            if released:
                raise writer_fixtures.WriterStopped
            released.append(kwargs["component_id"])
            return release(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(component_retention, "release_withdrawn", stop_at_the_second)
            with pytest.raises(writer_fixtures.WriterStopped):
                _write(presentation, store, copies, withdrawal)
        assert {holder for _, holder in _holders(store, _DERIVED)} == set(made) - set(released)
        if finish == "repeat":
            assert _write(presentation, store, copies, withdrawal).replayed
        else:
            recovered = write.recover_component_writes(presentation=presentation, datasets=store)
            assert recovered.failed == 0

    assert _live(presentation, [page.component_id, named, other, *made]) == {named, other, shared}
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == {("component", shared)}
    with presentation.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT component_id FROM presentation.component_withdrawal "
            "WHERE released_at IS NOT NULL"
        )
    assert {row["component_id"] for row in rows} == {page.component_id, *gone}


def test_a_page_withdrawn_by_an_operator_leaves_its_copies(presentation, store, copies):
    named = _write(presentation, store, copies, _account("account")).component_id
    page, made = _with_copies(presentation, store, copies, named=named)
    assert withdraw.withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=page.component_id,
        cause="admin:takedown",
        by="operator",
    )
    assert _live(presentation, [page.component_id, named, *made]) == {named, *made}


def test_complete_delete_tombstones_a_create_paused_before_reserve(
    presentation, store, copies, monkeypatch
):
    entered = Event()
    resume = Event()
    reserve = component_retention.reserve

    def park(*args, **kwargs):
        entered.set()
        assert resume.wait(8)
        return reserve(*args, **kwargs)

    monkeypatch.setattr(component_retention, "reserve", park)
    with ThreadPoolExecutor(max_workers=1) as threads:
        future = threads.submit(_write, presentation, store, copies, _SOURCE)
        try:
            assert entered.wait(5)
            assert accounts.delete_account(
                presentation=presentation, datasets=store, user="account"
            ) == accounts.AccountDeletion(withdrawn=0, cancelled=1)
        finally:
            resume.set()
        with pytest.raises(component_retention.ReservationCancelled):
            future.result(10)

    with pytest.raises(SubjectInactive):
        _write(presentation, store, copies, _SOURCE.model_copy(update={"dedup_key": "late-create"}))
    assert _counts(store) == {}
    assert _holders(store, _DERIVED) == set()
    with presentation.transaction() as tx:
        assert tx.fetch_all("SELECT id FROM presentation.v2_component") == []


def test_a_guest_moves_permanently_and_its_versions_keep_their_holds_without_a_daily_charge(
    presentation, store, copies
):
    component = _write(presentation, store, copies, _GUEST)
    held = {("component", component.component_id)}
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == held
    initial_counts = _counts(store)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=1, cancelled=0)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=0, cancelled=0)
    assert _counts(store) == initial_counts
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == held
    row = writer_fixtures._component(presentation, component.component_id)
    assert (row["owner_kind"], row["owner"], row["current_revision"]) == ("user", "account", 1)
    with pytest.raises(SubjectInactive):
        _write(presentation, store, copies, _GUEST.model_copy(update={"dedup_key": "late-guest"}))
    accounts.delete_account(presentation=presentation, datasets=store, user="account")
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()


def test_a_guest_move_cannot_commit_after_its_target_account_is_deleted(
    presentation, store, copies, monkeypatch
):
    component = _write(presentation, store, copies, _GUEST)
    entered, resume = Event(), Event()
    commit = write._commit_batch

    def park(*args):
        entered.set()
        assert resume.wait(8)
        return commit(*args)

    monkeypatch.setattr(write, "_commit_batch", park)
    with ThreadPoolExecutor(max_workers=1) as threads:
        future = threads.submit(
            accounts.move_guest,
            presentation=presentation,
            datasets=store,
            copies=copies,
            guest="visitor",
            user="account",
        )
        try:
            assert entered.wait(5)
            assert accounts.delete_account(
                presentation=presentation, datasets=store, user="account"
            ) == accounts.AccountDeletion(withdrawn=1, cancelled=1)
        finally:
            resume.set()
        with pytest.raises(write.IntentAbandoned):
            future.result(10)

    row = writer_fixtures._component(presentation, component.component_id)
    assert row["withdrawn_at"] is not None
    assert _holders(store, _DERIVED) == set()
    assert accounts.delete_account(
        presentation=presentation, datasets=store, user="account"
    ) == accounts.AccountDeletion(withdrawn=0, cancelled=0)


def test_guest_move_preserves_expired_item_and_keeps_later_valid_item(
    presentation, store, copies, monkeypatch
):
    ids = iter([f"comp_{index:026d}" for index in (1, 2)])
    monkeypatch.setattr(write, "mint_v2_component_id", lambda: next(ids))
    expired = _write(presentation, store, copies, _UNHELD)
    valid = _write(
        presentation,
        store,
        copies,
        _GUEST.model_copy(update={"dedup_key": "later", "source_version": _OTHER}),
    )
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            (_DERIVED,),
        )
    initial_counts = _counts(store)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=2, cancelled=0)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=0, cancelled=0)

    assert _counts(store) == initial_counts
    assert _holders(store, _DERIVED) == _holders(store, _INPUT) == set()
    assert _holders(store, _OTHER) == {("component", valid.component_id)}
    row = writer_fixtures._component(presentation, expired.component_id)
    assert (row["owner_kind"], row["owner"], row["current_revision"]) == ("user", "account", 1)
    assert row["source_version"] == row["drawn_on"] == _DERIVED
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            "SELECT version_id FROM presentation.v2_component_version WHERE comp_id = %s LIMIT 1",
            (expired.component_id,),
        ) == {"version_id": _DERIVED}
    with store.transaction() as tx:
        assert tx.fetch_one(
            "SELECT expires_at < now() AS expired FROM datasets.v2_version WHERE id = %s",
            (_DERIVED,),
        ) == {"expired": True}


def test_guest_move_after_unused_definition_expiry(presentation, store, copies, monkeypatch):
    ids = iter([f"comp_{index:026d}" for index in (1, 2, 3)])
    monkeypatch.setattr(write, "mint_v2_component_id", lambda: next(ids))
    dataset_id = "spec_" + "b" * 32
    version_id = "cv_" + "4" * 32
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) VALUES (%s, 'spec2', %s, '')",
            (dataset_id, b"{}"),
        )
        v2_versions.insert_dataset(tx, dataset_id=dataset_id, identity_version="spec2")
        original = v2_versions.get_version(tx, _OTHER)
        assert original is not None
        v2_versions.insert_version(
            tx, replace(original, dataset_id=dataset_id, version_id=version_id)
        )
    expired = _write(
        presentation,
        store,
        copies,
        _UNHELD.model_copy(update={"source_dataset": dataset_id, "source_version": version_id}),
    )
    valid = _write(
        presentation,
        store,
        copies,
        _GUEST.model_copy(update={"dedup_key": "later", "source_version": _OTHER}),
    )
    page = _write(
        presentation,
        store,
        copies,
        write.Edit(
            actor_key=_GUEST.actor_key,
            dedup_key="mixed-snapshot",
            owner=_GUEST.owner,
            editing_state={
                "kind": "page",
                "items": [expired.component_id, valid.component_id],
                "published": False,
            },
            items=(
                write.PageItem(
                    id=expired.component_id,
                    revision=1,
                    frame_spec_id=dataset_id,
                    frame_content_version=version_id,
                ),
                write.PageItem(
                    id=valid.component_id,
                    revision=1,
                    frame_spec_id=_GUEST.source_dataset,
                    frame_content_version=_OTHER,
                ),
            ),
            versions=(version_id, _OTHER),
        ),
    )
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '2 years' "
            "WHERE dataset_id = %s",
            (dataset_id,),
        )
    assert expiry.delete_unused_definitions(store).versions == 1
    with store.transaction() as tx:
        assert v2_versions.get_version(tx, version_id) is None

    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=3, cancelled=0)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=0, cancelled=0)

    row = writer_fixtures._component(presentation, expired.component_id)
    assert (row["owner_kind"], row["owner"], row["current_revision"]) == ("user", "account", 1)
    assert row["source_version"] == row["drawn_on"] == version_id
    assert _holders(store, version_id) == set()
    assert _holders(store, _OTHER) == {
        ("component", valid.component_id),
        ("component", page.component_id),
    }


def test_guest_move_retries_a_transient_keep(presentation, store, copies, monkeypatch):
    item = _write(presentation, store, copies, _UNHELD)
    initial_counts = _counts(store)

    def interrupted(*args, **kwargs):
        raise OSError("the object store is unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(type(copies), "copy", interrupted)
        with pytest.raises(keeping.KeepUnfinished):
            accounts.move_guest(
                presentation=presentation,
                datasets=store,
                copies=copies,
                guest="visitor",
                user="account",
            )
    assert writer_fixtures._component(presentation, item.component_id)["owner_kind"] == "guest"
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=1, cancelled=0)
    assert _holders(store, _DERIVED) == {("component", item.component_id)}
    assert _counts(store) == initial_counts


def test_guest_move_starts_again_after_recovery_cancels_its_reservation(
    presentation, store, copies, monkeypatch
):
    item = _write(presentation, store, copies, _GUEST)
    keep = keeping.keep
    recovered = []

    def keep_after_recovery(*args, **kwargs):
        if not recovered:
            writer_fixtures._expire(presentation)
            recovered.append(
                write.recover_component_writes(presentation=presentation, datasets=store)
            )
        return keep(*args, **kwargs)

    monkeypatch.setattr(keeping, "keep", keep_after_recovery)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=1, cancelled=0)
    assert recovered
    assert writer_fixtures._component(presentation, item.component_id)["owner_kind"] == "user"
    assert _holders(store, _DERIVED) == {("component", item.component_id)}


def test_guest_move_retries_when_recovery_abandons_a_note_before_its_commit(
    presentation, store, copies, monkeypatch
):
    note = _write(
        presentation,
        store,
        copies,
        write.Edit(
            actor_key=_GUEST.actor_key,
            dedup_key="note",
            owner=_GUEST.owner,
            editing_state={"kind": "note", "text": "A note draws no version."},
        ),
    )
    commit = write._commit_batch
    recovered = []

    def commit_after_recovery(*args, **kwargs):
        if not recovered:
            writer_fixtures._expire(presentation)
            recovered.append(
                write.recover_component_writes(presentation=presentation, datasets=store)
            )
        return commit(*args, **kwargs)

    monkeypatch.setattr(write, "_commit_batch", commit_after_recovery)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=1, cancelled=0)
    assert recovered
    assert writer_fixtures._component(presentation, note.component_id)["owner_kind"] == "user"


def test_guest_move_does_not_withdraw_a_component_redrawn_since_it_was_read(
    presentation, store, copies, monkeypatch
):
    item = _write(presentation, store, copies, _GUEST)
    with store.transaction() as tx:
        v2_versions.insert_withdrawal(
            tx, version_id=_INPUT, withdrawn_by="operator", reason="takedown"
        )
    withdraw = accounts.withdraw_component

    def redraw_then_withdraw(**kwargs):
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.v2_component SET state_seq = state_seq + 1, "
                "source_version = %s, drawn_on = %s WHERE id = %s AND state_seq = %s",
                (_OTHER, _OTHER, item.component_id, item.state_seq),
            )
        return withdraw(**kwargs)

    monkeypatch.setattr(accounts, "withdraw_component", redraw_then_withdraw)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=1, cancelled=0)
    row = writer_fixtures._component(presentation, item.component_id)
    assert (row["withdrawn_at"], row["owner_kind"], row["drawn_on"]) == (None, "user", _OTHER)


@pytest.mark.parametrize("withdrawn", [False, True])
def test_guest_move_keeps_available_snapshot_roots_without_reviving_failed_input(
    presentation, store, copies, monkeypatch, withdrawn
):
    ids = iter([f"comp_{index:026d}" for index in (1, 2, 3)])
    monkeypatch.setattr(write, "mint_v2_component_id", lambda: next(ids))
    unavailable = _write(presentation, store, copies, _GUEST)
    valid = _write(
        presentation,
        store,
        copies,
        _GUEST.model_copy(update={"dedup_key": "later", "source_version": _OTHER}),
    )
    page = _write(
        presentation,
        store,
        copies,
        write.Edit(
            actor_key=_GUEST.actor_key,
            dedup_key="mixed-snapshot",
            owner=_GUEST.owner,
            editing_state={"kind": "page", "items": [unavailable.component_id, valid.component_id]},
            items=(
                write.PageItem(
                    id=unavailable.component_id,
                    revision=1,
                    frame_spec_id=_GUEST.source_dataset,
                    frame_content_version=_DERIVED,
                ),
                write.PageItem(
                    id=valid.component_id,
                    revision=1,
                    frame_spec_id=_GUEST.source_dataset,
                    frame_content_version=_OTHER,
                ),
            ),
            versions=(_DERIVED, _OTHER),
        ),
    )
    initial_counts = _counts(store)
    with store.transaction() as tx:
        if withdrawn:
            v2_versions.insert_withdrawal(
                tx, version_id=_INPUT, withdrawn_by="operator", reason="takedown"
            )
        else:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
                (_INPUT,),
            )

    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=2 if withdrawn else 3, cancelled=0)
    assert accounts.move_guest(
        presentation=presentation, datasets=store, copies=copies, guest="visitor", user="account"
    ) == accounts.AccountMove(moved=0, cancelled=0)
    assert _counts(store) == initial_counts
    assert _holders(store, _INPUT) == set()
    expected = (
        set()
        if withdrawn
        else {
            ("component", unavailable.component_id),
            ("component", page.component_id),
        }
    )
    assert _holders(store, _DERIVED) == expected
    assert _holders(store, _OTHER) == {
        ("component", page.component_id),
        ("component", valid.component_id),
    }
    moved_item = writer_fixtures._component(presentation, unavailable.component_id)
    if withdrawn:
        assert moved_item["withdrawn_at"] is not None
        with presentation.transaction() as tx:
            assert tx.fetch_one(
                "SELECT cause, withdrawn_by FROM presentation.component_withdrawal WHERE component_id = %s",
                (unavailable.component_id,),
            ) == {"cause": f"takedown:{_INPUT}", "withdrawn_by": "operator"}
    else:
        assert moved_item["owner_kind"] == "user"
    owner = writer_fixtures._component(presentation, page.component_id)
    assert (owner["owner_kind"], owner["owner"], owner["current_revision"]) == (
        "user",
        "account",
        1,
    )
    with presentation.transaction() as tx:
        saved = tx.fetch_all(
            "SELECT frame_content_version FROM presentation.v2_page_item WHERE page_id = %s "
            "ORDER BY position",
            (page.component_id,),
        )
        indexed = tx.fetch_all(
            "SELECT version_id FROM presentation.v2_component_version "
            "WHERE comp_id = %s AND role = 'snapshot' ORDER BY version_id",
            (page.component_id,),
        )
    assert [row["frame_content_version"] for row in saved] == [_DERIVED, _OTHER]
    assert [row["version_id"] for row in indexed] == [_DERIVED, _OTHER]
