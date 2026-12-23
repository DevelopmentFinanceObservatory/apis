"""Live migration and store tests; set `DFO_PRESENTATION_STORE_LIVE_DSN` to run them."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import pytest

from dfo_apis.presentation.store import shares as shares_module
from dfo_apis.presentation.store.migrate import MIGRATIONS_DIR
from dfo_apis.presentation.store.revisions import (
    DrawnCards,
    LivePresentationStore,
    count_drawing_cards,
    described_heads,
    frame_heads,
    read_snapshot,
)
from dfo_apis.presentation.store.shares import (
    ImportedShare,
    LiveShareFrame,
    LiveShareStore,
    ShareCard,
    ShareIdTaken,
    ShareKind,
    ShareMode,
    ShareNotFound,
    SlotCheck,
    live_share_frames,
    payload_refusal,
)
from dfo_apis.presentation.store.store_errors import GeneratedIdCollision
from dfo_apis.stores.database.connection import connect
from dfo_apis.stores.database.migrate import apply_pending
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import (
    DraftNotFound,
    EditConflict,
    FrameRef,
    PriorCreate,
    RevisionRecord,
    WriteTokenInUse,
)
from dfo_data_tools.assembler.core.write_token import write_token_digest
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.assembler.testing.frames import malaria_ethiopia_resolved_frame
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate
from tests.apis.presentation.store.conftest import none_withdrawn

_DSN = os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN")
_BOOKKEEPING_SCHEMA = "presentation"
_BOOKKEEPING_TABLE = "presentation.presentation_store_schema_migrations"

# The bootstrap migration grants this role, which must exist before the migration runs.
_RUNTIME_USER_PLACEHOLDER = "presentation-runtime-placeholder@ci.dev"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not _DSN, reason="set DFO_PRESENTATION_STORE_LIVE_DSN to run live presentation_store tests"
    ),
]


def _connect():
    parts = urlsplit(_DSN)
    return connect(
        connector=None,
        instance_connection_name=None,
        host=parts.hostname,
        port=parts.port or 5432,
        database=parts.path.lstrip("/"),
        user=parts.username,
        password=parts.password,
    )


def _pool(*, size: int = 2) -> ConnectionPool:
    return ConnectionPool(connect=_connect, size=size)


@pytest.fixture
def live_store():
    pool = _pool()
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _apply(migrations_dir=MIGRATIONS_DIR) -> list[str]:
    return apply_pending(
        connect=_connect,
        migrations_dir=migrations_dir,
        substitutions={"RUNTIME_DB_USER": _RUNTIME_USER_PLACEHOLDER},
        bookkeeping_schema=_BOOKKEEPING_SCHEMA,
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )


def test_apply_pending_applies_every_migration_and_a_second_run_is_a_no_op(live_store):
    # Migrations may already be applied; the second call must always be a no-op.
    _apply()
    second = _apply()
    assert second == []

    on_disk = {path.name for path in MIGRATIONS_DIR.glob("*.sql")}
    with live_store.transaction() as tx:
        rows = tx.fetch_all(f"SELECT version FROM {_BOOKKEEPING_TABLE}")
    assert {row["version"] for row in rows} == on_disk

    with live_store.transaction() as tx:
        reg = tx.fetch_one("SELECT to_regclass('presentation.component_revision') AS reg")
    assert reg == {"reg": "presentation.component_revision"}


def _seed_component(tx, component_id: str) -> None:
    tx.execute(
        "INSERT INTO presentation.component (component_id) VALUES (%s) "
        "ON CONFLICT (component_id) DO NOTHING",
        (component_id,),
    )


def _seed_revision(tx, *, component_id: str, resolved_payload: dict) -> None:
    tx.execute(
        "INSERT INTO presentation.component_revision "
        "(component_id, revision, stored_intent, resolved_payload, catalog_version, "
        "schema_version) VALUES (%s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (component_id, revision) DO UPDATE SET "
        "resolved_payload = EXCLUDED.resolved_payload",
        (component_id, 1, {}, resolved_payload, "test", 1),
    )


def test_bar_chart_axes_migration_rewrites_only_legacy_bar_chart_rows(live_store):
    _apply()

    legacy_bar_chart_id = "comp:test-live-bar-chart-legacy"
    line_chart_id = "comp:test-live-line-chart"
    migrated_bar_chart_id = "comp:test-live-bar-chart-migrated"

    legacy_payload = {
        "component_id": legacy_bar_chart_id,
        "revision": 1,
        "provenance": {"source": "test"},
        "component": {
            "type": "bar_chart",
            "title": "Legacy bar chart",
            "x_axis": {"field": "year"},
            "y_axis": {"field": "value"},
        },
    }
    line_chart_payload = {
        "component_id": line_chart_id,
        "revision": 1,
        "provenance": {"source": "test"},
        "component": {
            "type": "line_chart",
            "title": "Line chart",
            "x_axis": {"field": "year"},
            "y_axis": {"field": "value"},
        },
    }
    migrated_payload = {
        "component_id": migrated_bar_chart_id,
        "revision": 1,
        "provenance": {"source": "test"},
        "component": {
            "type": "bar_chart",
            "title": "Already migrated bar chart",
            "category_axis": {"field": "year"},
            "value_axis": {"field": "value"},
        },
    }

    # Seed rows before reapplying the 0006 data rewrite.
    with live_store.transaction() as tx:
        for component_id in (legacy_bar_chart_id, line_chart_id, migrated_bar_chart_id):
            _seed_component(tx, component_id)
        _seed_revision(tx, component_id=legacy_bar_chart_id, resolved_payload=legacy_payload)
        _seed_revision(tx, component_id=line_chart_id, resolved_payload=line_chart_payload)
        _seed_revision(tx, component_id=migrated_bar_chart_id, resolved_payload=migrated_payload)

    # Remove the bookkeeping row so `apply_pending` reruns migration 0006.
    with live_store.transaction() as tx:
        tx.execute(
            f"DELETE FROM {_BOOKKEEPING_TABLE} WHERE version = %s", ("0006_bar_chart_axes.sql",)
        )
    applied = _apply()
    assert applied == ["0006_bar_chart_axes.sql"]

    with live_store.transaction() as tx:
        legacy_row = tx.fetch_one(
            "SELECT resolved_payload FROM presentation.component_revision "
            "WHERE component_id = %s AND revision = %s",
            (legacy_bar_chart_id, 1),
        )
        line_chart_row = tx.fetch_one(
            "SELECT resolved_payload FROM presentation.component_revision "
            "WHERE component_id = %s AND revision = %s",
            (line_chart_id, 1),
        )
        migrated_row = tx.fetch_one(
            "SELECT resolved_payload FROM presentation.component_revision "
            "WHERE component_id = %s AND revision = %s",
            (migrated_bar_chart_id, 1),
        )

    legacy_component = legacy_row["resolved_payload"]["component"]
    assert legacy_component["category_axis"] == {"field": "year"}
    assert legacy_component["value_axis"] == {"field": "value"}
    assert "x_axis" not in legacy_component
    assert "y_axis" not in legacy_component
    assert legacy_component["type"] == "bar_chart"
    assert legacy_component["title"] == "Legacy bar chart"
    assert legacy_row["resolved_payload"]["provenance"] == {"source": "test"}

    assert line_chart_row["resolved_payload"] == line_chart_payload
    assert migrated_row["resolved_payload"] == migrated_payload

    # The second run leaves legacy bar-chart rows unchanged; line-chart axes remain untouched.
    second = _apply()
    assert second == []
    with live_store.transaction() as tx:
        remaining = tx.fetch_all(
            "SELECT component_id FROM presentation.component_revision "
            "WHERE resolved_payload -> 'component' ->> 'type' = 'bar_chart' "
            "AND (resolved_payload -> 'component' ? 'x_axis' "
            "OR resolved_payload -> 'component' ? 'y_axis')"
        )
    assert remaining == []


class _RollBack(Exception):
    """Raised to roll back a transaction that replays a migration."""


@pytest.mark.parametrize(("catalog_version", "refuses"), [("2026.8.0", False), ("2026.7.0", True)])
def test_formatter_profile_migration_fills_2026_8_0_rows_and_refuses_any_other(
    live_store, catalog_version, refuses
):
    """0010 replays inside one transaction on a table returned to its 0009 shape, then rolls
    back. A 2026.8.0 row takes the 2026.8.0 profile, as does an insert that omits the column;
    a row stamped with any other release fails the migration."""
    _apply()
    component_id = f"comp:test-live-formatter-profile-{catalog_version}"
    sql_text = (MIGRATIONS_DIR / "0010_revision_formatter_profile.sql").read_text()
    profiles: list[object] = []

    with pytest.raises(_RollBack), live_store.transaction() as tx:
        tx.execute(
            "DELETE FROM presentation.component_revision WHERE catalog_version <> '2026.8.0'"
        )
        tx.execute("ALTER TABLE presentation.component_revision DROP COLUMN formatter_profile")
        _seed_component(tx, component_id)
        tx.execute(
            "INSERT INTO presentation.component_revision (component_id, revision, "
            "stored_intent, resolved_payload, catalog_version, schema_version) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (component_id, 1, {}, {}, catalog_version, 1),
        )
        try:
            tx.execute(sql_text)
        except Exception as exc:
            assert refuses, exc
            assert extract_sqlstate(exc) == "23502"
            raise _RollBack from exc
        tx.execute(
            "INSERT INTO presentation.component_revision (component_id, revision, "
            "stored_intent, resolved_payload, catalog_version, schema_version) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (component_id, 2, {}, {}, catalog_version, 1),
        )
        rows = tx.fetch_all(
            "SELECT formatter_profile FROM presentation.component_revision "
            "WHERE component_id = %s ORDER BY revision",
            (component_id,),
        )
        profiles = [row["formatter_profile"] for row in rows]
        raise _RollBack

    if not refuses:
        assert len(profiles) == 2
        assert profiles[0] == profiles[1]
        assert profiles[0]["significant_digits"] == 3


_CANVAS_MIGRATION = "0020_multi_card_share_to_canvas.sql"
_CANVAS_TRIGGER = "share_slot_card_to_canvas"


def _seed_share(tx, *, kind: str, revisions: list[int], deleted: bool = False) -> str:
    """Inserts a share whose revision `n` (from 1) fills the first `revisions[n - 1]` of
    `max(revisions)` slots, as each revision writes every slot the share has had. The caller
    disables 0020's trigger to seed a share as it was stored before the migration."""
    share_id = "Zc" + secrets.token_hex(3)
    tx.execute(
        "INSERT INTO presentation.share (id, kind, mode, deleted_at) VALUES (%s, %s, 'live', "
        + ("now()" if deleted else "NULL")
        + ")",
        (share_id, kind),
    )
    for revision, filled in enumerate(revisions, start=1):
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, %s)",
            (share_id, revision),
        )
        for slot in range(1, max(revisions) + 1):
            card = (f"cmp_{share_id}_{slot}", 1) if slot <= filled else (None, None)
            tx.execute(
                "INSERT INTO presentation.share_slot "
                "(share_id, revision, slot, component_id, component_revision) "
                "VALUES (%s, %s, %s, %s, %s)",
                (share_id, revision, slot, *card),
            )
    return share_id


def _share_rows(tx, share_ids: list[str]) -> tuple[dict[str, str], list[dict]]:
    kinds = tx.fetch_all("SELECT id, kind FROM presentation.share WHERE id = ANY(%s)", (share_ids,))
    slots = tx.fetch_all(
        "SELECT share_id, revision, slot, component_id, component_revision "
        "FROM presentation.share_slot WHERE share_id = ANY(%s) "
        "ORDER BY share_id, revision, slot",
        (share_ids,),
    )
    return {row["id"]: row["kind"] for row in kinds}, slots


def test_canvas_migration_makes_only_multi_card_card_shares_canvas(live_store):
    """0020 rerun on shares seeded past its trigger: a card share with a revision filling two
    slots becomes a canvas, taken down or not, and every other share, every revision and every
    slot stays as it was."""
    _apply()
    with live_store.transaction() as tx:
        # ALTER TABLE is transactional, so no other session sees the trigger disabled.
        tx.execute(f"ALTER TABLE presentation.share_slot DISABLE TRIGGER {_CANVAS_TRIGGER}")
        two_cards = _seed_share(tx, kind="card", revisions=[2])
        one_card = _seed_share(tx, kind="card", revisions=[1])
        one_each_time = _seed_share(tx, kind="card", revisions=[1, 1])
        down_to_one = _seed_share(tx, kind="card", revisions=[2, 1])
        taken_down = _seed_share(tx, kind="card", revisions=[2], deleted=True)
        canvas = _seed_share(tx, kind="canvas", revisions=[3])
        conversation = _seed_share(tx, kind="conversation", revisions=[2])
        tx.execute(f"ALTER TABLE presentation.share_slot ENABLE TRIGGER {_CANVAS_TRIGGER}")
    seeded = [two_cards, one_card, one_each_time, down_to_one, taken_down, canvas, conversation]
    with live_store.transaction() as tx:
        _kinds, slots_before = _share_rows(tx, seeded)

    with live_store.transaction() as tx:
        tx.execute(f"DELETE FROM {_BOOKKEEPING_TABLE} WHERE version = %s", (_CANVAS_MIGRATION,))
    assert _apply() == [_CANVAS_MIGRATION]

    with live_store.transaction() as tx:
        kinds, slots_after = _share_rows(tx, seeded)
        every_kind = tx.fetch_all("SELECT id, kind FROM presentation.share ORDER BY id")
    assert kinds == {
        two_cards: "canvas",
        one_card: "card",
        one_each_time: "card",
        down_to_one: "canvas",
        taken_down: "canvas",
        canvas: "canvas",
        conversation: "conversation",
    }
    assert slots_after == slots_before

    with live_store.transaction() as tx:
        tx.execute(f"DELETE FROM {_BOOKKEEPING_TABLE} WHERE version = %s", (_CANVAS_MIGRATION,))
    assert _apply() == [_CANVAS_MIGRATION]
    with live_store.transaction() as tx:
        assert tx.fetch_all("SELECT id, kind FROM presentation.share ORDER BY id") == every_kind


def _connect_as_runtime():
    """A connection acting as the runtime role the bootstrap migration grants."""
    conn = _connect()
    conn.cursor().execute(f'SET ROLE "{_RUNTIME_USER_PLACEHOLDER}"')
    conn.commit()
    return conn


def test_the_runtime_roles_write_of_several_cards_in_a_card_share_makes_it_a_canvas(live_store):
    """Under the runtime role, a create, a replace and an import that write a card share with
    several cards make it a canvas: 0020's trigger converts the create and the import, and the
    replace sets the kind itself. A card share of one card per revision stays a card, and a
    canvas or conversation keeps its kind."""
    _apply()
    pool = ConnectionPool(connect=_connect_as_runtime, size=2)
    try:
        runtime = LiveDatasetStore(connections=pool)
        with runtime.transaction() as tx:
            role = tx.fetch_one("SELECT current_user AS role")
        shares = LiveShareStore(store=runtime)

        def create(kind: ShareKind, names: list[str], *, mode: ShareMode = "live") -> str:
            return shares.create_share(
                kind=kind,
                mode=mode,
                title=None,
                write_token_sha256=None,
                cards=[_share_card(name) for name in names],
                renderings={},
            ).id

        created = create("card", ["cmp_a", "cmp_b"])
        one = create("card", ["cmp_a"])
        grown = create("card", ["cmp_a"])
        shares.replace_share(
            share_id=grown,
            revision=1,
            cards=[_share_card("cmp_b"), _share_card("cmp_c")],
            renderings={},
        )
        replaced_with_one = create("card", ["cmp_a"])
        shares.replace_share(
            share_id=replaced_with_one, revision=1, cards=[_share_card("cmp_b")], renderings={}
        )
        canvas = create("canvas", ["cmp_a", "cmp_b"])
        conversation = create("conversation", ["cmp_a", "cmp_b"], mode="snapshot")
        imported = ImportedShare(
            id="Ic" + secrets.token_hex(3),
            kind="card",
            mode="live",
            title=None,
            owner=None,
            payload=None,
            created_at=datetime(2026, 9, 1, tzinfo=UTC),
            write_token_sha256=None,
            cards=(_share_card("cmp_a"), _share_card("cmp_b")),
            renderings={},
        )
        assert shares.import_share(imported) is True
        ids = [created, one, grown, replaced_with_one, canvas, conversation, imported.id]
        kinds = {share_id: shares.read_share(share_id=share_id).kind for share_id in ids}
    finally:
        pool.close_all()

    assert role == {"role": _RUNTIME_USER_PLACEHOLDER}
    assert kinds == {
        created: "canvas",
        one: "card",
        grown: "canvas",
        replaced_with_one: "card",
        canvas: "canvas",
        conversation: "conversation",
        imported.id: "canvas",
    }


# -- idempotent create against Postgres: the write-token index and the race it settles


@pytest.fixture
def presentation_store():
    _apply()
    pool = _pool(size=4)
    try:
        yield LivePresentationStore(store=LiveDatasetStore(connections=pool), check=none_withdrawn)
    finally:
        pool.close_all()


def _record(component_id: str) -> RevisionRecord:
    return RevisionRecord(
        component_id=component_id,
        revision=1,
        stored_intent={"type": "stat_card"},
        resolved_payload={"type": "stat_card"},
        catalog_version="test",
        schema_version=1,
        formatter_profile={"significant_digits": 3},
    )


def _create(
    store: LivePresentationStore, *, write_token_sha256: bytes, create_request_sha256: bytes
) -> str:
    with store.begin_write(
        component_id=store.allocate_component_id(),
        is_create=True,
        composition_id=None,
        write_token_sha256=write_token_sha256,
        create_request_sha256=create_request_sha256,
    ) as ctx:
        ctx.append(record=_record(ctx.component_id), composition_entry=None)
    return ctx.component_id


def test_prior_create_reads_back_the_component_its_digest_names(presentation_store):
    digest = secrets.token_bytes(32)
    request_digest = secrets.token_bytes(32)
    component_id = _create(
        presentation_store, write_token_sha256=digest, create_request_sha256=request_digest
    )

    assert presentation_store.prior_create(write_token_sha256=digest) == PriorCreate(
        component_id=component_id, composition_id=None, create_request_sha256=request_digest
    )
    assert presentation_store.prior_create(write_token_sha256=secrets.token_bytes(32)) is None


def test_a_read_revision_carries_the_column_default_s_creation_instant(presentation_store):
    component_id = _create(
        presentation_store,
        write_token_sha256=secrets.token_bytes(32),
        create_request_sha256=secrets.token_bytes(32),
    )

    current = presentation_store.read_current(component_id=component_id)
    revision = presentation_store.read_revision(component_id=component_id, revision=1)

    assert current is not None and revision is not None
    assert current.created_at is not None and current.created_at.utcoffset() is not None
    assert revision.created_at == current.created_at


def test_a_committed_digest_refuses_a_second_create_as_write_token_in_use(presentation_store):
    digest = secrets.token_bytes(32)
    _create(presentation_store, write_token_sha256=digest, create_request_sha256=b"\x01" * 32)
    loser_id = presentation_store.allocate_component_id()

    with (
        pytest.raises(WriteTokenInUse),
        presentation_store.begin_write(
            component_id=loser_id,
            is_create=True,
            composition_id=None,
            write_token_sha256=digest,
        ),
    ):
        pass

    with pytest.raises(DraftNotFound):
        presentation_store.read_current(component_id=loser_id)


def test_a_component_id_collision_stays_a_generated_id_collision(presentation_store):
    component_id = _create(
        presentation_store,
        write_token_sha256=secrets.token_bytes(32),
        create_request_sha256=b"\x01" * 32,
    )

    with (
        pytest.raises(GeneratedIdCollision),
        presentation_store.begin_write(
            component_id=component_id,
            is_create=True,
            composition_id=None,
            write_token_sha256=secrets.token_bytes(32),
        ),
    ):
        pass


def _race(presentation_store, *, digest: bytes, winner_commits: bool):
    """Hold the winner's create open on one connection while the loser inserts the same digest
    on another, check the loser is still waiting, then let the winner commit or roll back.
    Return the winner's component id, the loser's exception, and the loser's component id."""
    winner_inserted = threading.Event()
    release_winner = threading.Event()

    class _Abort(Exception):
        pass

    def winner() -> str:
        with (
            contextlib.suppress(_Abort),
            presentation_store.begin_write(
                component_id=presentation_store.allocate_component_id(),
                is_create=True,
                composition_id=None,
                write_token_sha256=digest,
                create_request_sha256=b"\x01" * 32,
            ) as ctx,
        ):
            ctx.append(record=_record(ctx.component_id), composition_entry=None)
            winner_inserted.set()
            assert release_winner.wait(timeout=30)
            if not winner_commits:
                raise _Abort
        return ctx.component_id

    def loser() -> str:
        with presentation_store.begin_write(
            component_id=presentation_store.allocate_component_id(),
            is_create=True,
            composition_id=None,
            write_token_sha256=digest,
            create_request_sha256=b"\x02" * 32,
        ) as ctx:
            ctx.append(record=_record(ctx.component_id), composition_entry=None)
        return ctx.component_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        winner_future = pool.submit(winner)
        assert winner_inserted.wait(timeout=30)
        loser_future = pool.submit(loser)
        try:
            # The loser's insert waits on the winner's uncommitted index entry.
            with pytest.raises(FuturesTimeout):
                loser_future.result(timeout=1.0)
        finally:
            release_winner.set()
        winner_id = winner_future.result(timeout=30)
        loser_error = loser_future.exception(timeout=30)
    loser_id = loser_future.result() if loser_error is None else None
    return winner_id, loser_error, loser_id


def test_the_loser_of_a_create_race_raises_write_token_in_use_after_the_winner_commits(
    presentation_store,
):
    digest = secrets.token_bytes(32)

    winner_id, loser_error, _loser_id = _race(
        presentation_store, digest=digest, winner_commits=True
    )

    assert isinstance(loser_error, WriteTokenInUse)
    prior = presentation_store.prior_create(write_token_sha256=digest)
    assert prior is not None
    assert prior.component_id == winner_id
    assert prior.create_request_sha256 == b"\x01" * 32


def test_the_loser_of_a_create_race_proceeds_when_the_winner_rolls_back(presentation_store):
    digest = secrets.token_bytes(32)

    _winner_id, loser_error, loser_id = _race(
        presentation_store, digest=digest, winner_commits=False
    )

    assert loser_error is None
    prior = presentation_store.prior_create(write_token_sha256=digest)
    assert prior is not None
    assert prior.component_id == loser_id
    assert prior.create_request_sha256 == b"\x02" * 32


# -- idempotent create through `write_component`: a retried create keyed by a client token


def _create_with_client_token(revision_store, *, token: str, frame_store: FakeFrameStore):
    frame_ref = malaria_ethiopia_resolved_frame().frame_ref
    return write_component(
        intent={
            "type": "line_chart",
            "frame_ref": {
                "spec_id": frame_ref.spec_id,
                "content_version": frame_ref.content_version,
            },
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            "window": {"start": "2015", "end": "2024"},
            "title": "Malaria grant disbursements to Ethiopia",
        },
        create_write_token=token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=BakedReleaseRegistry(),
    )


def _components_holding(live_store, *, token: str) -> list[str]:
    with live_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT component_id FROM presentation.component WHERE write_token_sha256 = %s",
            (write_token_digest(token),),
        )
    return [row["component_id"] for row in rows]


@pytest.fixture
def malaria_frame_store() -> FakeFrameStore:
    frame_store = FakeFrameStore()
    frame_store.put(resolved_frame=malaria_ethiopia_resolved_frame())
    return frame_store


class _HeldOpenRevisionStore:
    """Wraps a `LivePresentationStore`. `begin_write` signals `inserted` once the caller's body
    has run and holds the transaction open until `release` is set."""

    def __init__(self, *, inner, inserted: threading.Event, release: threading.Event):
        self._inner = inner
        self._inserted = inserted
        self._release = release

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @contextlib.contextmanager
    def begin_write(self, **kwargs):
        with self._inner.begin_write(**kwargs) as ctx:
            yield ctx
            self._inserted.set()
            assert self._release.wait(timeout=30)


def test_a_retried_create_with_one_client_token_returns_the_first_component(
    presentation_store, live_store, malaria_frame_store
):
    token = f"cmw_{secrets.token_urlsafe(16)}"

    first = _create_with_client_token(
        presentation_store, token=token, frame_store=malaria_frame_store
    )
    again = _create_with_client_token(
        presentation_store, token=token, frame_store=malaria_frame_store
    )

    assert again.component_id == first.component_id
    assert again.write_token == token
    assert _components_holding(live_store, token=token) == [first.component_id]


def test_two_racing_creates_with_one_client_token_leave_one_component(
    presentation_store, live_store, malaria_frame_store
):
    token = f"cmw_{secrets.token_urlsafe(16)}"
    inserted = threading.Event()
    release = threading.Event()
    held_open = _HeldOpenRevisionStore(inner=presentation_store, inserted=inserted, release=release)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            _create_with_client_token, held_open, token=token, frame_store=malaria_frame_store
        )
        assert inserted.wait(timeout=30)
        # The second create passes the digest lookup, since the first has not committed, and
        # its insert waits on the first's uncommitted index entry.
        second = pool.submit(
            _create_with_client_token,
            presentation_store,
            token=token,
            frame_store=malaria_frame_store,
        )
        try:
            with pytest.raises(FuturesTimeout):
                second.result(timeout=1.0)
        finally:
            release.set()
        first_reply = first.result(timeout=30)
        second_reply = second.result(timeout=30)

    assert second_reply.component_id == first_reply.component_id
    assert (second_reply.revision, second_reply.write_token) == (1, token)
    assert _components_holding(live_store, token=token) == [first_reply.component_id]


def _share_card(component_id: str) -> ShareCard:
    return ShareCard(
        component_id=component_id,
        revision=1,
        frame=FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32),
    )


def test_a_share_keeps_its_slots_across_replacements_and_reads_absent_once_deleted(live_store):
    _apply()
    shares = LiveShareStore(store=live_store)
    digest = secrets.token_bytes(32)

    created = shares.create_share(
        kind="card",
        mode="live",
        title="Live share",
        write_token_sha256=digest,
        cards=[_share_card("cmp_a"), ShareCard(component_id="cmp_n", revision=2, frame=None)],
        renderings={},
    )
    replaced = shares.replace_share(
        share_id=created.id, revision=1, cards=[_share_card("cmp_c")], renderings={}
    )

    assert shares.read_share(share_id=created.id) == replaced
    assert replaced.revision == 2
    assert replaced.write_token_sha256 == digest
    assert [(slot.slot, slot.card) for slot in replaced.slots] == [
        (1, _share_card("cmp_c")),
        (2, None),
    ]
    assert created.slots[1].card == ShareCard(component_id="cmp_n", revision=2, frame=None)

    shares.delete_share(share_id=created.id)
    with pytest.raises(ShareNotFound):
        shares.read_share(share_id=created.id)


def test_the_payload_bound_counts_numbers_at_the_length_postgres_writes(live_store, monkeypatch):
    numbers = [0, -7, 12.5, 0.0001, 0.00001, -0.0000123, 2.5e-10, 1e15, 1e16, -1.25e17, 10**20]
    with live_store.transaction() as tx:
        for number in numbers:
            row = tx.fetch_one(
                "SELECT octet_length(%s::jsonb::text) AS size", (json.dumps([number]),)
            )
            assert row is not None
            monkeypatch.setattr(shares_module, "MAX_SHARE_PAYLOAD_BYTES", row["size"])
            assert payload_refusal([number]) is None, number
            monkeypatch.setattr(shares_module, "MAX_SHARE_PAYLOAD_BYTES", row["size"] - 1)
            assert payload_refusal([number]) is not None, number


def test_a_share_mint_moves_past_an_id_already_stored(live_store):
    _apply()
    taken = LiveShareStore(store=live_store).create_share(
        kind="card", mode="snapshot", title=None, write_token_sha256=None, cards=[], renderings={}
    )
    minted = iter([taken.id, "Zq" + secrets.token_hex(3)])
    shares = LiveShareStore(store=live_store, mint_id=lambda: next(minted))

    created = shares.create_share(
        kind="card", mode="snapshot", title=None, write_token_sha256=None, cards=[], renderings={}
    )

    assert created.id != taken.id
    assert shares.read_share(share_id=taken.id).write_token_sha256 is None


def test_a_live_share_converts_to_a_snapshot_keeping_the_frames_its_slots_serve(live_store):
    _apply()
    shares = LiveShareStore(store=live_store)
    created = shares.create_share(
        kind="canvas",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[_share_card("cmp_a"), _share_card("cmp_b")],
        payload=[{"slot": 0}],
        renderings={},
    )
    newer = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "c" * 32)

    snapshot = shares.snapshot_share(
        share_id=created.id, revision=1, frames={1: newer}, renderings={}
    )

    assert (snapshot.mode, snapshot.revision, snapshot.payload) == ("snapshot", 2, [{"slot": 0}])
    assert [slot.card.frame for slot in snapshot.slots if slot.card] == [
        newer,
        _share_card("cmp_b").frame,
    ]
    assert (
        shares.snapshot_share(share_id=created.id, revision=2, frames={}, renderings={}) == snapshot
    )
    with pytest.raises(EditConflict):
        other = shares.create_share(
            kind="card", mode="live", title=None, write_token_sha256=None, cards=[], renderings={}
        )
        shares.replace_share(
            share_id=other.id, revision=1, cards=[_share_card("cmp_c")], renderings={}
        )
        shares.snapshot_share(share_id=other.id, revision=1, frames={}, renderings={})


def test_an_import_keeps_its_id_time_and_history_once_and_refuses_an_id_holding_another_share(
    live_store,
):
    _apply()
    shares = LiveShareStore(store=live_store)
    at = datetime(2026, 9, 1, 10, 0, 0, 1, tzinfo=UTC)
    imported = ImportedShare(
        id="Im" + secrets.token_hex(3),
        kind="card",
        mode="live",
        title="Aid",
        owner="user_1",
        payload={"held": True},
        created_at=at,
        write_token_sha256=secrets.token_bytes(32),
        cards=(_share_card("cmp_a"),),
        renderings={("cmp_a", 1): {"without_party_totals": True}},
    )

    assert shares.import_share(imported) is True
    assert shares.import_share(dataclasses.replace(imported, title="Other")) is False
    with pytest.raises(ShareIdTaken):
        shares.import_share(dataclasses.replace(imported, created_at=at + timedelta(seconds=1)))
    with pytest.raises(ShareIdTaken):
        shares.import_share(dataclasses.replace(imported, write_token_sha256=None))
    stored = shares.read_share(share_id=imported.id)
    assert (stored.title, stored.owner, stored.created_at, stored.revised_at) == (
        "Aid",
        "user_1",
        at,
        at,
    )
    assert [
        (entry.slot, entry.component_id, entry.rendering, entry.first_served_at)
        for entry in shares.served_frames(share_id=imported.id, limit=10).entries
    ] == [(1, "cmp_a", {"without_party_totals": True}, at)]


def test_a_share_sample_draws_live_shares_within_its_window_with_their_shown_slots(live_store):
    _apply()
    shares = LiveShareStore(store=live_store)
    # A window of its own, since the live database keeps every test's shares.
    start = datetime(2001, 1, 1, tzinfo=UTC) + timedelta(days=secrets.randbelow(3000))

    def imported(offset: int, cards: int) -> ImportedShare:
        return ImportedShare(
            id="Sa" + secrets.token_hex(3),
            kind="canvas",
            mode="snapshot",
            title="Sampled",
            owner=None,
            payload=None,
            created_at=start + timedelta(hours=offset),
            write_token_sha256=None,
            cards=tuple(_share_card(f"cmp_{n}") for n in range(cards)),
            renderings={},
        )

    first, second, gone = imported(0, 2), imported(1, 0), imported(2, 1)
    for share in (first, second, gone):
        assert shares.import_share(share) is True
    shares.delete_share(share_id=gone.id)

    window = shares.sample_shares(
        limit=10, created_after=start, created_before=start + timedelta(days=1)
    )
    capped = shares.sample_shares(
        limit=1, created_after=start, created_before=start + timedelta(days=1)
    )
    after = shares.sample_shares(
        limit=10, created_after=start + timedelta(hours=1), created_before=start + timedelta(days=1)
    )

    assert sorted((share.id, share.mode, share.created_at, share.slots) for share in window) == (
        sorted(
            [
                (first.id, "snapshot", first.created_at, 2),
                (second.id, "snapshot", second.created_at, 0),
            ]
        )
    )
    assert len(capped) == 1
    assert [share.id for share in after] == [second.id]


def test_a_slot_check_claim_and_served_frames_round_trip(live_store):
    _apply()
    shares = LiveShareStore(store=live_store)
    card = _share_card("cmp_a")
    share = shares.create_share(
        kind="card", mode="live", title=None, write_token_sha256=None, cards=[card], renderings={}
    )
    at = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)
    newer = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "c" * 32)
    stored = card.frame
    assert stored is not None

    assert shares.set_slot_check(
        share_id=share.id,
        slot=1,
        card=card,
        check=SlotCheck(frame=stored, freshness="pending", checked_at=at, next_check_at=at),
        read=None,
    )
    assert shares.record_slot_check(
        share_id=share.id,
        slot=1,
        card=card,
        check=SlotCheck(
            frame=newer,
            freshness="current",
            checked_at=at,
            next_check_at=at + timedelta(seconds=30),
        ),
        read=stored,
    )
    # A read whose check started from a frame the slot no longer has writes nothing.
    assert not shares.record_slot_check(
        share_id=share.id,
        slot=1,
        card=card,
        check=SlotCheck(frame=stored, freshness="stale", checked_at=at, next_check_at=at),
        read=stored,
    )
    later = at + timedelta(seconds=30)
    until = later + timedelta(minutes=15)
    claims = [
        shares.claim_slot_check(share_id=share.id, slot=1, card=card, now=now, claim_until=until)
        for now in (at + timedelta(seconds=29), later, later)
    ]
    for frame in (newer, newer, stored):
        shares.record_served(
            share_id=share.id,
            revision=1,
            slot=1,
            card=card,
            frame=frame,
            rendering={"columns": ["a"]},
        )
    shares.replace_share(share_id=share.id, revision=1, cards=[], renderings={})
    # A read that loaded revision 1 before the replace records nothing after it.
    shares.record_served(
        share_id=share.id, revision=1, slot=1, card=card, frame=newer, rendering=None
    )

    first_claims = [
        shares.claim_slot_check(share_id=share.id, slot=2, card=card, now=at, claim_until=until)
        for _ in range(2)
    ]

    assert claims == [False, True, False]
    assert first_claims == [True, False]
    assert shares.slot_check(share_id=share.id, slot=1, card=card) == SlotCheck(
        frame=newer, freshness="current", checked_at=at, next_check_at=until
    )
    assert shares.slot_check(share_id=share.id, slot=2, card=card) == SlotCheck(
        frame=stored, freshness="pending", checked_at=None, next_check_at=until
    )
    served = shares.served_frames(share_id=share.id, limit=10).entries
    assert [(entry.component_id, entry.frame, entry.rendering) for entry in served] == [
        (None, None, None),
        (card.component_id, stored, {"columns": ["a"]}),
        (card.component_id, newer, {"columns": ["a"]}),
        (card.component_id, stored, None),
    ]


def test_a_timeline_pages_by_keyset_once_each_in_order_through_one_instant(live_store):
    """Entries one write recorded at its revision's instant, across slots, page by `id` with
    none repeated or skipped, and an older write's entries follow them."""
    _apply()
    shares = LiveShareStore(store=live_store)
    cards = [_share_card(f"cmp_{name}") for name in "abc"]
    share = shares.create_share(
        kind="card", mode="live", title=None, write_token_sha256=None, cards=cards, renderings={}
    )
    shares.replace_share(share_id=share.id, revision=1, cards=[], renderings={})

    whole = shares.served_frames(share_id=share.id, limit=10)
    pages = [shares.served_frames(share_id=share.id, limit=2)]
    while (position := pages[-1].next) is not None:
        pages.append(shares.served_frames(share_id=share.id, limit=2, before=position))

    assert whole.next is None
    assert [(entry.slot, entry.component_id) for entry in whole.entries] == [
        (3, None),
        (2, None),
        (1, None),
        (3, "cmp_c"),
        (2, "cmp_b"),
        (1, "cmp_a"),
    ]
    assert [len(page.entries) for page in pages] == [2, 2, 2]
    assert [entry for page in pages for entry in page.entries] == list(whole.entries)


def test_a_replace_waiting_on_the_share_lock_dates_its_revision_and_history_after_the_wait(
    live_store,
):
    """A replace that began while another transaction held the share row commits after it, so
    its revision and history entries are dated after that transaction's last instant, and two
    replaces list in the order they committed."""
    _apply()
    shares = LiveShareStore(store=live_store)
    share = shares.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[_share_card("cmp_a")],
        renderings={},
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        with live_store.transaction() as tx:
            tx.execute("SELECT 1 FROM presentation.share WHERE id = %s FOR UPDATE", (share.id,))
            waiting = pool.submit(
                shares.replace_share,
                share_id=share.id,
                revision=1,
                cards=[_share_card("cmp_b")],
                renderings={},
            )
            with pytest.raises(FuturesTimeout):
                waiting.result(timeout=0.5)
            released = tx.fetch_one("SELECT clock_timestamp() AS at")["at"]
        first = waiting.result(timeout=10)
    second = shares.replace_share(
        share_id=share.id, revision=2, cards=[_share_card("cmp_c")], renderings={}
    )

    entries = shares.served_frames(share_id=share.id, limit=10).entries
    assert [(entry.component_id, entry.first_served_at) for entry in entries] == [
        ("cmp_c", second.revised_at),
        ("cmp_b", first.revised_at),
        ("cmp_a", share.revised_at),
    ]
    assert released < first.revised_at < second.revised_at
    between = second.revised_at - timedelta(microseconds=1)
    assert next(e.component_id for e in entries if e.first_served_at <= between) == "cmp_b"


def test_count_drawing_cards_counts_a_frames_heads_and_revisions_by_its_pair(live_store):
    """`datasets-maintenance normalise-recipes` counts the cards a frozen recipe reaches, each
    component's head alone, read through `DISTINCT ON` among the pair's components, and every
    revision drawing the pair, whatever rendering each recorded."""
    _apply()
    suffix = secrets.token_hex(4)
    frame = {"spec_id": f"ops_{suffix}", "content_version": f"ocv_{suffix}"}
    other = {**frame, "content_version": f"ocv_x_{suffix}"}
    revisions = {
        # Both revisions draw the frame, under two recorded renderings: one head.
        f"cmp_drawn_{suffix}": [(frame, {"normal_form_hash": "rnf_a"}), (frame, None)],
        # The head moved to another frame.
        f"cmp_moved_{suffix}": [(frame, None), (other, None)],
        # Another frame alone.
        f"cmp_other_{suffix}": [(other, None)],
    }
    with live_store.transaction() as tx:
        for component_id, drawn in revisions.items():
            _seed_component(tx, component_id)
            for revision, (frame_ref, rendering) in enumerate(drawn, start=1):
                tx.execute(
                    "INSERT INTO presentation.component_revision (component_id, revision, "
                    "stored_intent, resolved_payload, catalog_version, schema_version, "
                    "frame_rendering) VALUES (%s, %s, %s, %s, 'test', 1, %s)",
                    (
                        component_id,
                        revision,
                        {"type": "line_chart", "frame_ref": frame_ref},
                        {},
                        rendering,
                    ),
                )

    drawn = count_drawing_cards(
        live_store, spec_id=frame["spec_id"], content_version=frame["content_version"]
    )

    assert drawn == DrawnCards(heads=1, revisions=3)


def test_described_heads_lists_each_head_carrying_a_description_and_a_frame(live_store):
    """`datasets-maintenance remint-card-descriptions` reads each component's head once,
    through `DISTINCT ON` and `jsonb_typeof`, paging by component id: an earlier described
    revision does not stand in for an undescribed head, and a head with a `null` description or
    no frame is left out."""
    _apply()
    suffix = secrets.token_hex(4)
    frame = {"spec_id": f"spec_{suffix}", "content_version": f"cv_{suffix}"}
    described = {"description": {"title": "Aid"}}
    revisions = {
        f"cmp_{suffix}_a": [(frame, {}), (frame, described)],
        f"cmp_{suffix}_b": [(frame, described), (frame, {})],
        f"cmp_{suffix}_c": [(frame, {"description": None})],
        f"cmp_{suffix}_d": [(None, described)],
        f"cmp_{suffix}_e": [(frame, described)],
    }
    with live_store.transaction() as tx:
        for component_id, rows in revisions.items():
            _seed_component(tx, component_id)
            for revision, (frame_ref, payload) in enumerate(rows, start=1):
                intent = {"type": "line_chart"} | ({"frame_ref": frame_ref} if frame_ref else {})
                tx.execute(
                    "INSERT INTO presentation.component_revision (component_id, revision, "
                    "stored_intent, resolved_payload, catalog_version, schema_version) "
                    "VALUES (%s, %s, %s, %s, 'test', 1)",
                    (component_id, revision, intent, payload),
                )

    heads = [
        head
        for head in described_heads(live_store, page_size=2)
        if head.component_id.startswith(f"cmp_{suffix}_")
    ]

    assert [(head.component_id, head.revision) for head in heads] == [
        (f"cmp_{suffix}_a", 2),
        (f"cmp_{suffix}_e", 1),
    ]
    assert {(head.spec_id, head.content_version) for head in heads} == {
        (frame["spec_id"], frame["content_version"])
    }
    assert all(isinstance(head.created_at, datetime) for head in heads)


def test_frame_heads_lists_each_head_drawing_a_frame_and_no_earlier_revision(live_store):
    """`datasets-maintenance list-frame-references` reads each component's head once, paging
    by component id: an earlier revision's frame is left out, and so is a head drawing none."""
    _apply()
    suffix = secrets.token_hex(4)
    old = {"spec_id": f"ops_{suffix}_old", "content_version": f"ocv_{suffix}"}
    new = {"spec_id": f"spec_{suffix}_new", "content_version": f"cv_{suffix}"}
    revisions = {
        f"cmp_{suffix}_a": [old, new],
        f"cmp_{suffix}_b": [old],
        f"cmp_{suffix}_c": [new, None],
        f"cmp_{suffix}_d": [new],
    }
    with live_store.transaction() as tx:
        for component_id, frames in revisions.items():
            _seed_component(tx, component_id)
            for revision, frame_ref in enumerate(frames, start=1):
                intent = {"type": "line_chart"} | ({"frame_ref": frame_ref} if frame_ref else {})
                tx.execute(
                    "INSERT INTO presentation.component_revision (component_id, revision, "
                    "stored_intent, resolved_payload, catalog_version, schema_version) "
                    "VALUES (%s, %s, %s, '{}', 'test', 1)",
                    (component_id, revision, intent),
                )

    with read_snapshot(live_store) as tx:
        heads = [
            (head.component_id, head.revision, head.spec_id, head.content_version)
            for head in frame_heads(tx, page_size=2)
            if head.component_id.startswith(f"cmp_{suffix}_")
        ]

    assert heads == [
        (f"cmp_{suffix}_a", 2, new["spec_id"], new["content_version"]),
        (f"cmp_{suffix}_b", 1, old["spec_id"], old["content_version"]),
        (f"cmp_{suffix}_d", 1, new["spec_id"], new["content_version"]),
    ]


def test_read_snapshot_opens_on_a_connection_the_pool_pinged():
    """The pool pings a connection idle past `validate_after_idle_seconds` before lending it,
    and the borrower's first statement still opens its transaction, as `SET TRANSACTION`
    needs."""
    _apply()
    pool = ConnectionPool(connect=_connect, size=1, validate_after_idle_seconds=0.0)
    store = LiveDatasetStore(connections=pool)
    try:
        with store.transaction() as tx:
            tx.fetch_all("SELECT 1")
        with read_snapshot(store) as tx:
            row = tx.fetch_one("SELECT current_setting('transaction_isolation') AS level")
    finally:
        pool.close_all()

    assert row == {"level": "repeatable read"}


def _insert_revision(tx, component_id: str, revision: int, spec_id: str) -> None:
    intent = {"type": "line_chart", "frame_ref": {"spec_id": spec_id, "content_version": "cv"}}
    tx.execute(
        "INSERT INTO presentation.component_revision (component_id, revision, "
        "stored_intent, resolved_payload, catalog_version, schema_version) "
        "VALUES (%s, %s, %s, '{}', 'test', 1)",
        (component_id, revision, intent),
    )


@pytest.mark.parametrize("snapshot", [True, False], ids=["read-snapshot", "plain-transaction"])
def test_frame_heads_in_a_read_snapshot_miss_every_write_committed_between_pages(
    live_store, snapshot: bool
):
    """A write committed after the first page, adding a card behind the cursor's next page and
    a revision to a card a later page reads, reaches no page read in `read_snapshot`. In a
    plain transaction each page reads the writes committed before it."""
    _apply()
    suffix = secrets.token_hex(4)
    first, added, later = (f"cmp_{suffix}_{letter}" for letter in "ace")
    with live_store.transaction() as tx:
        for component_id in (first, later):
            _seed_component(tx, component_id)
            _insert_revision(tx, component_id, 1, f"spec_{suffix}_old")
    writer = LiveDatasetStore(connections=_pool(size=1))
    opened = read_snapshot(live_store) if snapshot else live_store.transaction()

    with opened as tx:
        heads = []
        for head in frame_heads(tx, page_size=1):
            if not head.component_id.startswith(f"cmp_{suffix}_"):
                continue
            heads.append((head.component_id, head.revision, head.spec_id))
            if head.component_id == first:
                with writer.transaction() as write:
                    _seed_component(write, added)
                    _insert_revision(write, added, 1, f"spec_{suffix}_new")
                    _insert_revision(write, later, 2, f"spec_{suffix}_new")

    read_once = [(first, 1, f"spec_{suffix}_old"), (later, 1, f"spec_{suffix}_old")]
    read_moving = [
        (first, 1, f"spec_{suffix}_old"),
        (added, 1, f"spec_{suffix}_new"),
        (later, 2, f"spec_{suffix}_new"),
    ]
    assert heads == (read_once if snapshot else read_moving)


def _share_id(suffix: str, letter: str) -> str:
    return f"Lf{suffix[:5]}{letter}"


def test_live_share_frames_lists_the_frame_slots_of_each_live_shares_latest_revision(
    live_store,
):
    """`datasets-maintenance list-frame-references` reads the slots naming a frame in each live
    share's latest revision, a page of shares at a time: a snapshot share, one taken down, an
    earlier revision and an empty slot are left out, and a share with no frame slot still ends
    its page."""
    _apply()
    suffix = "".join(secrets.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5))
    frame = (f"ops_{suffix}", f"ocv_{suffix}")
    component = f"cmp_{suffix}"
    shares = {
        # Revision 1 names a frame in slot 1; revision 2 empties slot 1 and fills slot 2.
        "a": ("live", False, [[frame], [None, frame]]),
        "b": ("live", False, [[None]]),
        "c": ("snapshot", False, [[frame]]),
        "d": ("live", True, [[frame]]),
        "e": ("live", False, [[frame, frame]]),
    }
    with live_store.transaction() as tx:
        _seed_component(tx, component)
        tx.execute(
            "INSERT INTO presentation.component_revision (component_id, revision, "
            "stored_intent, resolved_payload, catalog_version, schema_version) "
            "VALUES (%s, 1, '{}', '{}', 'test', 1)",
            (component,),
        )
        for letter, (mode, deleted, revisions) in shares.items():
            share_id = _share_id(suffix, letter)
            tx.execute(
                "INSERT INTO presentation.share (id, kind, mode, deleted_at) "
                "VALUES (%s, 'canvas', %s, CASE WHEN %s THEN now() END)",
                (share_id, mode, deleted),
            )
            for revision, slots in enumerate(revisions, start=1):
                tx.execute(
                    "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, %s)",
                    (share_id, revision),
                )
                for slot, pair in enumerate(slots, start=1):
                    card = (component, 1, *pair) if pair else (None, None, None, None)
                    tx.execute(
                        "INSERT INTO presentation.share_slot (share_id, revision, slot, "
                        "component_id, component_revision, frame_spec_id, "
                        "frame_content_version) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        (share_id, revision, slot, *card),
                    )

    with read_snapshot(live_store) as tx:
        listed = [
            slot
            for slot in live_share_frames(tx, page_size=1)
            if slot.share_id.startswith(f"Lf{suffix}")
        ]

    def at(letter: str, revision: int, slot: int) -> LiveShareFrame:
        return LiveShareFrame(
            share_id=_share_id(suffix, letter),
            revision=revision,
            slot=slot,
            component_id=component,
            component_revision=1,
            spec_id=frame[0],
            content_version=frame[1],
        )

    assert listed == [at("a", 2, 2), at("e", 1, 1), at("e", 1, 2)]


def test_live_share_frames_names_the_frame_each_slots_check_holds_for_its_card(live_store):
    """A live slot serves the frame its check for the slot's card revision holds, which live
    refresh moves to newer pairs, so `live_share_frames` names it beside the recorded frame. A
    check held for another card revision is no check."""
    _apply()
    suffix = "".join(secrets.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5))
    recorded = (f"ops_{suffix}", f"ocv_{suffix}")
    refreshed = (f"ops_{suffix}_new", f"ocv_{suffix}_new")
    component = f"cmp_{suffix}"
    share_id = _share_id(suffix, "a")
    with live_store.transaction() as tx:
        _seed_component(tx, component)
        for revision in (1, 2):
            tx.execute(
                "INSERT INTO presentation.component_revision (component_id, revision, "
                "stored_intent, resolved_payload, catalog_version, schema_version) "
                "VALUES (%s, %s, '{}', '{}', 'test', 1)",
                (component, revision),
            )
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode) VALUES (%s, 'canvas', 'live')",
            (share_id,),
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, 1)",
            (share_id,),
        )
        for slot, revision in ((1, 2), (2, 2)):
            tx.execute(
                "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version) "
                "VALUES (%s, 1, %s, %s, %s, %s, %s)",
                (share_id, slot, component, revision, *recorded),
            )
        # Slot 1 checked for its card revision; slot 2 only for an earlier one.
        for slot, revision in ((1, 2), (2, 1)):
            tx.execute(
                "INSERT INTO presentation.share_slot_check (share_id, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version, freshness, "
                "checked_at, next_check_at) VALUES (%s, %s, %s, %s, %s, %s, 'current', now(), "
                "now() + interval '15 minutes')",
                (share_id, slot, component, revision, *refreshed),
            )

    with read_snapshot(live_store) as tx:
        listed = [slot for slot in live_share_frames(tx) if slot.share_id == share_id]

    assert [(slot.slot, slot.checked) for slot in listed] == [
        (1, FrameRef(spec_id=refreshed[0], content_version=refreshed[1])),
        (2, None),
    ]
    assert {(slot.spec_id, slot.content_version) for slot in listed} == {recorded}
