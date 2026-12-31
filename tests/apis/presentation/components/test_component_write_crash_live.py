"""Crash, handoff and conditional write cases over both PostgreSQL stores."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from urllib.parse import urlsplit
from uuid import uuid4

import pg8000.legacy
import pytest

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.presentation.components import withdraw, write
from dfo_apis.presentation.components.write import Edit, PageItem
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.migrate import MIGRATIONS_DIR
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.database.migrate import apply_pending
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.test_component_retention_live import (
    _DATASET,
    _DERIVED,
    _INPUT,
    _OTHER,
    _counts,
    _holders,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

copies = dataset_fixtures.copies
store = dataset_fixtures.store

_PRESENTATION_DSN = os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN")
_RUNTIME = os.environ.get(
    "PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime-placeholder@ci.dev"
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN or not _PRESENTATION_DSN, reason="set both live store DSNs"),
]

_OWNER = Owner(kind="user", subject="account")
_NOTE = Edit(
    actor_key="user:account", dedup_key="note", owner=_OWNER, editing_state={"kind": "note"}
)
_SOURCE = Edit(
    actor_key="user:account",
    dedup_key="source",
    owner=_OWNER,
    editing_state={"kind": "citation", "published": True},
    source_dataset=_DATASET,
    source_version=_DERIVED,
    cite=_DERIVED,
    counts=(("account", "cite", 50),),
)


class WriterStopped(BaseException):
    """Stop after the transaction at the selected crash point."""


@pytest.fixture
def presentation() -> Iterator[LiveDatasetStore]:
    assert _PRESENTATION_DSN
    parts = urlsplit(_PRESENTATION_DSN)
    name = f"component_write_t{uuid4().hex[:12]}"

    def connect(database: str):
        return pg8000.legacy.connect(
            database=database,
            host=parts.hostname,
            port=parts.port or 5432,
            user=parts.username,
            password=parts.password,
            timeout=5,
        )

    admin = connect("postgres")
    admin.autocommit = True
    admin.run(f'CREATE DATABASE "{name}"')

    def runtime():
        conn = connect(name)
        conn.autocommit = True
        conn.run(f'SET ROLE "{_RUNTIME}"')
        conn.autocommit = False
        return conn

    pool = ConnectionPool(connect=runtime, size=4)
    try:
        apply_pending(
            connect=lambda: connect(name),
            migrations_dir=MIGRATIONS_DIR,
            substitutions={"RUNTIME_DB_USER": _RUNTIME},
            bookkeeping_schema="presentation",
            bookkeeping_table="presentation.presentation_store_schema_migrations",
        )
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()
        admin.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.close()


def _write(presentation, store, copies, edit=_NOTE):
    return write.write_component(
        presentation=presentation, datasets=store, copies=copies, edit=edit
    )


def _patch(first, **updates):
    return _NOTE.model_copy(
        update={
            "component_id": first.component_id,
            "base_seq": first.state_seq,
            "expected_owner": _OWNER,
            "dedup_key": f"edit-{first.component_id}-{first.state_seq}",
            **updates,
        }
    )


def _expire(presentation):
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.component_write SET lease_until = now() - interval '1 minute' "
            "WHERE state = 'pending'"
        )


def _states(presentation):
    with presentation.transaction() as tx:
        return [
            row["state"]
            for row in tx.fetch_all(
                "SELECT state FROM presentation.component_write ORDER BY created_at, ordinal"
            )
        ]


def _component(presentation, component_id):
    with presentation.transaction() as tx:
        return tx.fetch_one(
            "SELECT * FROM presentation.v2_component WHERE id = %s", (component_id,)
        )


def test_concurrent_replays_share_the_original_commit_but_are_scoped_to_the_actor(
    presentation, store, copies, monkeypatch
):
    rendezvous = Barrier(2)
    reserve = component_retention.reserve

    def wait_for_peer(*args, **kwargs):
        rendezvous.wait(5)
        return reserve(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(component_retention, "reserve", wait_for_peer)
        with ThreadPoolExecutor(max_workers=2) as threads:
            results = [threads.submit(_write, presentation, store, copies) for _ in range(2)]
            first, replay = [future.result(10) for future in results]
    assert first.component_id == replay.component_id
    assert first.revision == replay.revision == 1
    assert sorted([first.replayed, replay.replayed]) == [False, True]
    other = _write(
        presentation,
        store,
        copies,
        _NOTE.model_copy(
            update={
                "actor_key": "user:other",
                "owner": Owner(kind="user", subject="other"),
            }
        ),
    )
    assert other.component_id != first.component_id


@pytest.mark.parametrize("crash", ["between_keeps", "before_commit", "after_commit"])
def test_crash_recovery_finishes_the_recorded_outcome(
    presentation, store, copies, monkeypatch, crash
):
    commit = write._commit_batch
    keep = keeping.keep

    def interrupted_commit(*args, **kwargs):
        if crash == "after_commit":
            commit(*args, **kwargs)
        raise WriterStopped

    def interrupted_keep(*args, **kwargs):
        if kwargs["version_id"] == _DERIVED:
            raise WriterStopped
        return keep(*args, **kwargs)

    with monkeypatch.context() as patch:
        if crash == "between_keeps":
            patch.setattr(keeping, "keep", interrupted_keep)
        else:
            patch.setattr(write, "_commit_batch", interrupted_commit)
        with pytest.raises(WriterStopped):
            _write(presentation, store, copies, _SOURCE)

    _expire(presentation)
    assert write.recover_component_writes(presentation=presentation, datasets=store).settled == 1
    committed = crash == "after_commit"
    assert _states(presentation) == ["settled" if committed else "refunded"]
    assert _counts(store)[("account", "cite")] == int(committed)
    if not committed:
        assert _holders(store, _INPUT) == _holders(store, _DERIVED) == set()
    retry = _write(presentation, store, copies, _SOURCE)
    assert retry.replayed is committed
    assert _counts(store)[("account", "cite")] == 1
    assert _holders(store, _DERIVED) == {("component", retry.component_id)}
    assert write.recover_component_writes(presentation=presentation, datasets=store).settled == 0


@pytest.mark.parametrize("crash", ["before_commit", "after_commit"])
def test_a_key_keeps_its_body_through_a_crash_before_settlement(
    presentation, store, copies, monkeypatch, crash
):
    commit = write._commit_batch
    mine = _SOURCE.model_copy(update={"body_hash": "mine"})
    other = _NOTE.model_copy(update={"dedup_key": _SOURCE.dedup_key, "body_hash": "other"})

    def interrupted_commit(*args):
        if crash == "after_commit":
            commit(*args)
        raise WriterStopped

    with monkeypatch.context() as patch:
        patch.setattr(write, "_commit_batch", interrupted_commit)
        with pytest.raises(WriterStopped):
            _write(presentation, store, copies, mine)
    interrupted = _states(presentation)
    assert interrupted == ["committed" if crash == "after_commit" else "pending"]
    # A key outlives its 24 hours while its create has not settled.
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.component_write SET created_at = now() - interval '25 hours'"
        )
    with pytest.raises(write.KeyReused):
        _write(presentation, store, copies, other)
    with pytest.raises(write.KeyReused):
        write.replay_component_write(
            presentation=presentation,
            datasets=store,
            copies=copies,
            actor_key=other.actor_key,
            dedup_key=other.dedup_key,
            body_hash=other.body_hash,
        )
    assert _states(presentation) == interrupted
    finished = _write(presentation, store, copies, mine)
    assert finished.replayed is (crash == "after_commit")
    assert _states(presentation) == ["settled"]
    assert _counts(store)[("account", "cite")] == 1
    assert _holders(store, _DERIVED) == {("component", finished.component_id)}


@pytest.mark.parametrize("crash", ["before_commit", "after_commit"])
def test_a_crash_leaves_a_page_and_the_item_created_with_it_whole_or_absent(
    presentation, store, copies, monkeypatch, crash
):
    commit, counts = write._commit_batch, (("account", "component", 500),)
    item = _NOTE.model_copy(
        update={"component_id": "comp_" + "1" * 26, "dedup_key": "item", "counts": counts}
    )
    page = _NOTE.model_copy(
        update={
            "component_id": "comp_" + "2" * 26,
            "dedup_key": "page",
            "counts": counts,
            "editing_state": {"kind": "page", "published": True, "items": [item.component_id]},
            "items": (PageItem(id=item.component_id),),
        }
    )

    def interrupted_commit(*args):
        if crash == "after_commit":
            commit(*args)
        raise WriterStopped

    with monkeypatch.context() as patch:
        patch.setattr(write, "_commit_batch", interrupted_commit)
        with pytest.raises(WriterStopped):
            write.write_components(
                presentation=presentation, datasets=store, copies=copies, edits=[item, page]
            )
    _expire(presentation)
    write.recover_component_writes(presentation=presentation, datasets=store)
    committed = crash == "after_commit"
    assert _states(presentation) == ["settled" if committed else "refunded"] * 2
    assert _counts(store)[("account", "component")] == 2 * committed
    with presentation.transaction() as tx:
        ids = {row["id"] for row in tx.fetch_all("SELECT id FROM presentation.v2_component")}
    assert ids == ({item.component_id, page.component_id} if committed else set())


def test_a_refused_create_leaves_its_key_free_for_another_body(presentation, store, copies):
    refused = _NOTE.model_copy(
        update={"body_hash": "refused", "counts": (("account", "component", 0),)}
    )
    with pytest.raises(component_retention.CountRefused):
        _write(presentation, store, copies, refused)
    corrected = _NOTE.model_copy(update={"body_hash": "corrected"})
    assert _write(presentation, store, copies, corrected).replayed is False
    assert _states(presentation) == ["refunded", "settled"]


def test_recovery_withdraws_a_card_with_a_taken_down_historical_drawing(
    presentation, store, copies, monkeypatch
):
    from dfo_apis.stores.database import v2_versions

    commit = write._commit_batch

    def lose_response(*args):
        commit(*args)
        raise WriterStopped

    with monkeypatch.context() as patch:
        patch.setattr(write, "_commit_batch", lose_response)
        with pytest.raises(WriterStopped):
            _write(presentation, store, copies, _SOURCE)
    with presentation.transaction() as tx:
        original = tx.fetch_one("SELECT id, state_seq FROM presentation.v2_component")
        historic_index = tx.fetch_one(
            "SELECT version_id FROM presentation.v2_component_version "
            "WHERE comp_id = %s AND revision = 1 AND role = 'drawn_on'",
            (original["id"],),
        )
    assert historic_index == {"version_id": _DERIVED}
    replaced = _SOURCE.model_copy(
        update={
            "component_id": original["id"],
            "base_seq": original["state_seq"],
            "expected_owner": _OWNER,
            "source_version": _OTHER,
            "cite": None,
            "counts": (),
            "dedup_key": "clean-edit",
        }
    )
    _write(presentation, store, copies, replaced)
    assert _component(presentation, original["id"])["drawn_on"] == _OTHER
    with store.transaction() as tx:
        v2_versions.insert_withdrawal(
            tx, version_id=_DERIVED, withdrawn_by="operator", reason="historical_draw"
        )
    assert write.recover_component_writes(presentation=presentation, datasets=store).settled == 1
    assert _component(presentation, original["id"])["withdrawn_at"] is not None
    assert _holders(store, _OTHER) == set()


def test_repair_abandons_a_parked_writer_before_it_reserves(
    presentation, store, copies, monkeypatch
):
    entered = Event()
    resume = Event()
    reserve = component_retention.reserve

    def park(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        return reserve(*args, **kwargs)

    monkeypatch.setattr(component_retention, "reserve", park)
    with ThreadPoolExecutor(max_workers=1) as threads:
        future = threads.submit(_write, presentation, store, copies, _SOURCE)
        try:
            assert entered.wait(5)
            _expire(presentation)
            assert (
                write.recover_component_writes(presentation=presentation, datasets=store).settled
                == 1
            )
        finally:
            resume.set()
        with pytest.raises(component_retention.ReservationCancelled):
            future.result(10)
    assert _states(presentation) == ["refunded"]
    assert _counts(store) == {}
    assert _holders(store, _DERIVED) == set()


@pytest.mark.parametrize("replay", [False, True])
def test_a_resumed_pending_intent_renews_its_expired_lease_before_reserving(
    presentation, store, copies, monkeypatch, replay
):
    reserve = component_retention.reserve

    def stop_before_reserve(*args, **kwargs):
        raise WriterStopped

    with monkeypatch.context() as patch:
        patch.setattr(component_retention, "reserve", stop_before_reserve)
        with pytest.raises(WriterStopped):
            _write(presentation, store, copies, _SOURCE)
    _expire(presentation)

    def recovery_at_reserve(*args, **kwargs):
        assert (
            write.recover_component_writes(presentation=presentation, datasets=store).settled == 0
        )
        return reserve(*args, **kwargs)

    monkeypatch.setattr(component_retention, "reserve", recovery_at_reserve)
    if replay:
        result = write.replay_component_write(
            presentation=presentation,
            datasets=store,
            copies=copies,
            actor_key=_SOURCE.actor_key,
            dedup_key=_SOURCE.dedup_key,
        )
        assert result is not None and result[0].revision == 1
    else:
        assert _write(presentation, store, copies, _SOURCE).revision == 1
    assert _states(presentation) == ["settled"]


def test_concurrent_duplicate_returns_the_original_allowance_refusal(
    presentation, store, copies, monkeypatch
):
    reserve = component_retention.reserve
    participants = Barrier(2)
    first_done = Event()
    position = Lock()
    arrivals = []
    metered = _NOTE.model_copy(update={"counts": (("account", "component", 0),)})

    def aligned_reserve(*args, **kwargs):
        with position:
            first = not arrivals
            arrivals.append(first)
        participants.wait(5)
        if not first:
            assert first_done.wait(5)
        return reserve(*args, **kwargs)

    def attempt():
        try:
            return _write(presentation, store, copies, metered)
        finally:
            first_done.set()

    monkeypatch.setattr(component_retention, "reserve", aligned_reserve)
    refusals = []
    with ThreadPoolExecutor(max_workers=2) as threads:
        futures = [threads.submit(attempt) for _ in range(2)]
        for future in futures:
            with pytest.raises(component_retention.CountRefused) as refused:
                future.result(10)
            refusal = refused.value
            assert (refusal.caller_key, refusal.metered_class, refusal.limit, refusal.used) == (
                "account",
                "component",
                0,
                0,
            )
            refusals.append((refusal.day, refusal.now))
    assert refusals[0] == refusals[1]
    assert _states(presentation) == ["refunded"]


def test_account_fence_wins_against_a_create_parked_before_commit(
    presentation, store, copies, monkeypatch
):
    entered = Event()
    resume = Event()
    commit = write._commit_batch

    def park(*args):
        entered.set()
        assert resume.wait(5)
        return commit(*args)

    monkeypatch.setattr(write, "_commit_batch", park)
    with ThreadPoolExecutor(max_workers=1) as threads:
        future = threads.submit(_write, presentation, store, copies, _SOURCE)
        try:
            assert entered.wait(5)
            with presentation.transaction() as tx:
                v2_components.fence_subject(tx, _OWNER)
                assert tx.fetch_all("SELECT id FROM presentation.v2_component") == []
        finally:
            resume.set()
        with pytest.raises(v2_components.SubjectInactive):
            future.result(10)
    assert _states(presentation) == ["refunded"]
    assert not any(_counts(store).values())
    assert _holders(store, _INPUT) == _holders(store, _DERIVED) == set()


def test_owner_delete_releases_pending_draws_and_leaves_a_durable_marker(
    presentation, store, copies, monkeypatch
):
    first = _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(
            update={
                "cite": None,
                "counts": (),
            }
        ),
    )
    second = _patch(
        first,
        editing_state={"kind": "source"},
        source_dataset=_DATASET,
        source_version=_OTHER,
        counts=(("account", "component", 1),),
    )
    with monkeypatch.context() as patch:

        def stop(*args, **kwargs):
            raise WriterStopped

        patch.setattr(write, "_commit_batch", stop)
        with pytest.raises(WriterStopped):
            _write(presentation, store, copies, second)

    delete = _patch(first, dedup_key="delete", operation="withdraw")
    removed = _write(presentation, store, copies, delete)
    assert removed.state_seq == first.state_seq + 1
    assert _component(presentation, first.component_id)["withdrawn_at"] is not None
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT released_at FROM presentation.component_withdrawal")
        assert row["released_at"] is not None
    with pytest.raises(component_retention.ComponentWithdrawn):
        _write(presentation, store, copies, second)
    assert _holders(store, _OTHER) == _holders(store, _DERIVED) == set()
    assert not any(_counts(store).values())


@pytest.mark.parametrize("first", ["user:account", "user:b"])
def test_a_page_delete_and_a_page_taking_its_item_go_one_after_the_other(
    presentation, store, copies, monkeypatch, first
):
    def page(number, **updates):
        return _NOTE.model_copy(
            update={
                "component_id": f"comp_{number}".ljust(31, str(number)),
                "dedup_key": f"page-{number}",
                "editing_state": {"kind": "page", "published": True, "items": [item.component_id]},
                "items": (PageItem(id=item.component_id),),
                **updates,
            }
        )

    item = _NOTE.model_copy(update={"component_id": "comp_" + "1" * 26, "dedup_key": "item"})
    made = write.write_components(
        presentation=presentation, datasets=store, copies=copies, edits=[item, page(2)]
    )
    applied, commit = Event(), Event()
    apply = write._apply_edit

    def parked(tx, intent, current):
        revision = apply(tx, intent, current)
        if intent.edit.actor_key == first:
            applied.set()
            assert commit.wait(10)
        return revision

    monkeypatch.setattr(write, "_apply_edit", parked)
    edits = {
        "user:account": _patch(made[1], dedup_key="delete", operation="withdraw"),
        "user:b": page(3, actor_key="user:b", owner=Owner(kind="user", subject="b")),
    }
    with ThreadPoolExecutor(2) as pool:
        ahead = pool.submit(_write, presentation, store, copies, edits.pop(first))
        assert applied.wait(10)
        [edit] = edits.values()
        behind = pool.submit(_write, presentation, store, copies, edit)
        with pytest.raises(TimeoutError):
            behind.result(1)
        commit.set()
        ahead.result(10)
        if first == "user:account":
            with pytest.raises(
                component_retention.ComponentWithdrawn,
                check=lambda exc: exc.component_id == item.component_id,
            ):
                behind.result(10)
        else:
            behind.result(10)

    assert _component(presentation, made[1].component_id)["withdrawn_at"] is not None
    gone = _component(presentation, item.component_id)["withdrawn_at"] is not None
    assert gone == (first == "user:account")


def test_snapshot_items_keep_their_own_revision_and_frame(presentation, store, copies):
    plain = {"cite": None, "counts": (), "editing_state": {"kind": "source", "published": True}}
    first = _write(presentation, store, copies, _SOURCE.model_copy(update=plain))
    snapshots = []
    for index, version in enumerate((_DERIVED, _OTHER)):
        if index:
            first = _write(
                presentation,
                store,
                copies,
                _patch(
                    first,
                    editing_state={"kind": "source"},
                    source_dataset=_DATASET,
                    source_version=version,
                ),
            )
        snapshots.append(
            _write(
                presentation,
                store,
                copies,
                _NOTE.model_copy(
                    update={
                        "dedup_key": f"snapshot-{index}",
                        "editing_state": {"kind": "page", "items": [first.component_id]},
                        "items": (
                            PageItem(
                                id=first.component_id,
                                revision=first.revision,
                                frame_spec_id=_DATASET,
                                frame_content_version=version,
                            ),
                        ),
                        "versions": (version,),
                    }
                ),
            )
        )

    withdraw.withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=first.component_id,
        cause="test",
        by="operator",
    )
    with presentation.transaction() as tx:
        items = tx.fetch_all(
            "SELECT page_id, item_revision, frame_content_version FROM presentation.v2_page_item "
            "ORDER BY item_revision"
        )
    assert items == [
        {
            "page_id": snapshot.component_id,
            "item_revision": revision,
            "frame_content_version": version,
        }
        for revision, (snapshot, version) in enumerate(
            zip(snapshots, (_DERIVED, _OTHER), strict=True), 1
        )
    ]
    assert _holders(store, _DERIVED) == {("component", snapshots[0].component_id)}
    assert _holders(store, _OTHER) == {("component", snapshots[1].component_id)}


def test_the_first_v2_edit_requires_the_legacy_revision_current_at_handoff(
    presentation, store, copies
):
    current = _write(presentation, store, copies)
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, owner) "
            "VALUES ('oldShare', 'canvas', 'snapshot', 'account')"
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES ('oldShare', 1), ('oldShare', 2)"
        )
        tx.execute(
            "INSERT INTO presentation.v2_component_map (old_id, comp_id, kind, legacy_revision, legacy_owner) "
            "VALUES ('oldShare', %s, 'share', 1, 'account')",
            (current.component_id,),
        )
    with pytest.raises(v2_components.LegacyOutOfDate):
        _write(presentation, store, copies, _patch(current))
    with presentation.transaction() as tx:
        v2_components.lock_legacy(tx, ["oldShare"])
        tx.execute("UPDATE presentation.v2_component_map SET legacy_revision = 2")
    _write(presentation, store, copies, _patch(current))
    with presentation.transaction() as tx:
        assert tx.fetch_one("SELECT authority FROM presentation.v2_component_map") == {
            "authority": "v2"
        }


def test_page_fix_rolls_back_every_edit_when_one_item_has_moved(presentation, store, copies):
    first = _write(presentation, store, copies)
    second = _write(presentation, store, copies, _NOTE.model_copy(update={"dedup_key": "second"}))
    _write(presentation, store, copies, _patch(second))
    edits = [
        _patch(first, counts=(("account", "component", 500),)),
        _patch(second, dedup_key="page-second", counts=(("account", "component", 500),)),
    ]
    with pytest.raises(write.EditConflict) as conflict:
        write.write_components(
            presentation=presentation, datasets=store, copies=copies, edits=edits
        )
    assert conflict.value.component_id == second.component_id
    assert _component(presentation, first.component_id)["current_revision"] == 1
    assert _states(presentation)[-2:] == ["refunded", "refunded"]
    assert not any(_counts(store).values())


@pytest.mark.parametrize(
    ("caller", "metered_class", "limit"),
    [("account", "component", 500), ("account", "cite", 50), ("mcp:ip", "component", 500)],
)
def test_daily_bound_refuses_the_next_distinct_write_without_a_component(
    presentation, store, copies, caller, metered_class, limit
):
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.daily_count (caller_key, class, count, day) "
            "VALUES (%s, %s, %s, (now() AT TIME ZONE 'UTC')::date)",
            (caller, metered_class, limit - 1),
        )
    base = _SOURCE if metered_class == "cite" else _NOTE
    admitted = base.model_copy(update={"counts": ((caller, metered_class, limit),)})
    if caller == "mcp:ip":
        admitted = admitted.model_copy(
            update={"owner": None, "actor_key": "mcp:ip", "address_key": "ip"}
        )
    _write(presentation, store, copies, admitted)
    with pytest.raises(component_retention.CountRefused):
        _write(presentation, store, copies, admitted.model_copy(update={"dedup_key": "refused"}))
    assert _counts(store) == {(caller, metered_class): limit}
    with presentation.transaction() as tx:
        assert len(tx.fetch_all("SELECT id FROM presentation.v2_component")) == 1


def test_first_party_citation_succeeds_after_its_legacy_daily_row_reaches_fifty(
    presentation, store, copies
):
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.daily_count (caller_key, class, count, day) "
            "VALUES ('website', 'cite', 50, (now() AT TIME ZONE 'UTC')::date)"
        )
    _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(
            update={
                "actor_key": "first_party:website",
                "owner": Owner(kind="first_party", subject="website"),
                "counts": (),
            }
        ),
    )
    assert _counts(store) == {("website", "cite"): 50}


def test_a_previous_edit_replays_before_comparing_a_now_stale_validator(
    presentation, store, copies
):
    component = _write(presentation, store, copies)
    edit = _patch(component)
    previous = _write(presentation, store, copies, edit)
    _write(presentation, store, copies, _patch(previous))
    assert write.replay_component_write(
        presentation=presentation,
        datasets=store,
        copies=copies,
        actor_key=edit.actor_key,
        dedup_key=edit.dedup_key,
        component_id=component.component_id,
    ) == (write.WriteResult(component.component_id, previous.state_seq, previous.revision, True),)
    assert (
        write.replay_component_write(
            presentation=presentation,
            datasets=store,
            copies=copies,
            actor_key="user:other",
            dedup_key=edit.dedup_key,
            component_id=component.component_id,
        )
        is None
    )
