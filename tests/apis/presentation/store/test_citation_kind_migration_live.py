"""`1005_citation_kind.sql` over a real Presentation database with rows in the old form."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import uuid4

import pg8000.legacy
import pytest

from dfo_apis.presentation.components.write import Edit
from dfo_apis.presentation.store.migrate import MIGRATIONS_DIR
from dfo_apis.presentation.store.v2_component_reads import component_revision
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.database.migrate import apply_pending
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore

_DSN = os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN")
_RUNTIME = os.environ.get(
    "PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime-placeholder@ci.dev"
)
_FILE = "1005_citation_kind.sql"
_DATASET = "spec_" + "a" * 32
_VERSION = "cv_" + "1" * 32
_CITED, _CLEARED, _NEW, _NOTE, _UNSETTLED = (f"comp_{letter * 26}" for letter in "ABCDE")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not _DSN, reason="set DFO_PRESENTATION_STORE_LIVE_DSN to run"),
]


def _connect(database: str):
    assert _DSN
    parts = urlsplit(_DSN)
    return pg8000.legacy.connect(
        database=database,
        host=parts.hostname,
        port=parts.port or 5432,
        user=parts.username,
        password=parts.password,
        timeout=5,
    )


def _migrate(name: str, directory: Path) -> None:
    apply_pending(
        connect=lambda: _connect(name),
        migrations_dir=directory,
        substitutions={"RUNTIME_DB_USER": _RUNTIME},
        bookkeeping_schema="presentation",
        bookkeeping_table="presentation.presentation_store_schema_migrations",
    )


def _citation_request(component_id: str) -> dict[str, object]:
    source = {"dataset": _DATASET, "version": _VERSION}
    return Edit(
        actor_key="user:account",
        dedup_key=component_id,
        owner=Owner(kind="user", subject="account"),
        editing_state={"kind": "citation", "published": True, "source": source},
        source_dataset=_DATASET,
        source_version=_VERSION,
        drawn_on=_VERSION,
        cite=_VERSION,
    ).model_dump(mode="json")


def _revise_request(component_id: str, dedup_key: str) -> dict[str, object]:
    """A revise of a citation on its own version, which asks for no new citation."""
    owner = Owner(kind="user", subject="account")
    source = {"dataset": _DATASET, "version": _VERSION}
    return Edit(
        actor_key="user:account",
        dedup_key=dedup_key,
        component_id=component_id,
        base_seq=2,
        expected_owner=owner,
        owner=owner,
        editing_state={"kind": "citation", "published": True, "source": source},
        source_dataset=_DATASET,
        source_version=_VERSION,
        drawn_on=_VERSION,
    ).model_dump(mode="json")


def _old_form(request: dict[str, object], *, cite: bool) -> dict[str, object]:
    state = dict(cast(dict[str, object], request["editing_state"]))
    return {**request, "editing_state": {**state, "kind": "source", "cite": cite}}


def _component(cur, component_id: str, kind: str, revisions: list[dict[str, object]]) -> None:
    cur.execute(
        "INSERT INTO presentation.v2_component (id, kind, owner_kind, owner, published, "
        "current_revision, state_seq) VALUES (%s, %s, 'user', 'account', true, %s, %s)",
        (component_id, kind, len(revisions), len(revisions)),
    )
    for revision, state in enumerate(revisions, start=1):
        cur.execute(
            "INSERT INTO presentation.v2_component_revision "
            "(component_id, revision, editing_state) VALUES (%s, %s, %s)",
            (component_id, revision, json.dumps(state)),
        )


def _intent(cur, component_id: str, request: dict[str, object], *, settled: bool = True) -> None:
    dedup_key = cast(str, request["dedup_key"])
    cur.execute(
        "INSERT INTO presentation.component_write (intent_key, actor_key, dedup_key, batch_id, "
        "ordinal, attempt, component_id, base_seq, request, state, lease_until, "
        "result_revision) VALUES (%s, 'user:account', %s, %s, 0, 1, %s, 0, %s, %s, now(), %s)",
        (
            uuid4().hex * 2,
            dedup_key,
            str(uuid4()),
            component_id,
            json.dumps(request),
            "settled" if settled else "pending",
            1 if settled else None,
        ),
    )


def _rows(conn) -> dict[str, Any]:
    cur = conn.cursor()
    cur.execute("SELECT id, kind FROM presentation.v2_component ORDER BY id")
    kinds = dict(cur.fetchall())
    cur.execute(
        "SELECT component_id, revision, editing_state::text "
        "FROM presentation.v2_component_revision ORDER BY component_id, revision"
    )
    revisions = [(c, r, json.loads(s)) for c, r, s in cur.fetchall()]
    cur.execute(
        "SELECT dedup_key, component_id, request::text, state, failure "
        "FROM presentation.component_write ORDER BY dedup_key"
    )
    rows = cur.fetchall()
    intents = {d: json.loads(r) for d, _, r, _, _ in rows}
    components = {d: c for d, c, _, _, _ in rows}
    states = {d: (state, failure) for d, _, _, state, failure in rows}
    return {
        "kinds": kinds,
        "revisions": revisions,
        "intents": intents,
        "components": components,
        "states": states,
    }


def test_the_citation_kind_migration_rewrites_cited_sources_once(tmp_path):
    before = tmp_path / "before"
    before.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < _FILE:
            shutil.copy(path, before / path.name)
    name = f"citation_kind_t{uuid4().hex[:12]}"
    admin = _connect("postgres")
    admin.autocommit = True
    admin.run(f'CREATE DATABASE "{name}"')
    try:
        _migrate(name, before)
        cited, new = _citation_request(_CITED), _citation_request(_NEW)
        state = dict(cast(dict[str, object], cited["editing_state"]))
        plain = {**state, "kind": "source"}
        conn = _connect(name)
        cur = conn.cursor()
        _component(cur, _CITED, "source", [plain, {**plain, "cite": True}])
        _intent(cur, _CITED, _old_form(cited, cite=True))
        _component(cur, _CLEARED, "source", [{**plain, "cite": True}, {**plain, "cite": False}])
        _intent(cur, _CLEARED, _old_form(_citation_request(_CLEARED), cite=True))
        _component(cur, _NEW, "citation", [state])
        _intent(cur, _NEW, new)
        _component(cur, _NOTE, "note", [{"kind": "note", "text": "Read me"}])
        unsettled = _citation_request(_UNSETTLED)
        _intent(cur, _UNSETTLED, _old_form(unsettled, cite=True), settled=False)
        revises = {
            key: _revise_request(_CITED, key) for key in ("revise-settled", "revise-unsettled")
        }
        for key, request in revises.items():
            _intent(cur, _CITED, _old_form(request, cite=True), settled=key == "revise-settled")
        # An uncite of a cited source, which no request of the citation kind can make.
        uncite = _old_form(_revise_request(_CITED, "uncite-unsettled"), cite=False)
        _intent(cur, _CITED, uncite, settled=False)
        conn.commit()
        untouched = _rows(conn)
        conn.close()

        _migrate(name, MIGRATIONS_DIR)
        conn = _connect(name)
        after = _rows(conn)
        assert after["kinds"] == {
            _CITED: "citation",
            _CLEARED: "source",
            _NEW: "citation",
            _NOTE: "note",
        }
        assert after["revisions"] == [
            (_CITED, 1, plain),
            (_CITED, 2, state),
            (_CLEARED, 1, plain),
            (_CLEARED, 2, plain),
            *[row for row in untouched["revisions"] if row[0] in {_NEW, _NOTE}],
        ]
        assert after["intents"][_CITED] == cited
        assert after["intents"][_UNSETTLED] == unsettled
        assert after["intents"][_NEW] == untouched["intents"][_NEW] == new
        for key, request in revises.items():
            assert after["intents"][key] == request
        assert after["states"]["uncite-unsettled"] == ("abandoned", "citation_kind")
        assert {
            key: state for key, (state, _) in after["states"].items() if state == "pending"
        } == {_UNSETTLED: "pending", "revise-unsettled": "pending"}
        cleared = after["intents"][_CLEARED]
        assert cleared["cite"] is None and cleared["editing_state"] == plain
        for key, request in after["intents"].items():
            Edit.model_validate(request)
            component = after["components"][key]
            if component in after["kinds"] and after["states"][key][0] != "abandoned":
                assert request["editing_state"]["kind"] == after["kinds"][component], key

        cur = conn.cursor()
        cur.execute((MIGRATIONS_DIR / _FILE).read_text())
        conn.commit()
        assert _rows(conn) == after
        conn.close()
    finally:
        admin.run(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.close()


def test_citations_the_image_without_the_kind_writes_after_1005_are_rewritten_by_a_later_file(
    tmp_path,
):
    """The image without the citation kind keeps writing cite flags while it serves beside
    1005. The migrations after 1005 bring its citation, its create and its uncite of a
    citation to the citation kind, and leave rows of the citation kind untouched, row
    versions included."""
    through = tmp_path / "through"
    through.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name <= _FILE:
            shutil.copy(path, through / path.name)
    name = f"citation_kind_t{uuid4().hex[:12]}"
    admin = _connect("postgres")
    admin.autocommit = True
    admin.run(f'CREATE DATABASE "{name}"')
    pool = ConnectionPool(connect=lambda: _connect(name), size=1)
    try:
        _migrate(name, through)
        cited, new = _citation_request(_CITED), _citation_request(_NEW)
        state = dict(cast(dict[str, object], cited["editing_state"]))
        plain = {**state, "kind": "source"}
        conn = _connect(name)
        cur = conn.cursor()
        _component(cur, _CITED, "source", [plain, {**plain, "cite": True}])
        _intent(cur, _CITED, _old_form(cited, cite=True))
        unsettled = _citation_request(_UNSETTLED)
        _intent(cur, _UNSETTLED, _old_form(unsettled, cite=True), settled=False)
        _component(cur, _NEW, "citation", [state])
        _intent(cur, _NEW, new)
        uncite = _old_form(_revise_request(_NEW, "uncite-unsettled"), cite=False)
        _intent(cur, _NEW, uncite, settled=False)
        conn.commit()
        current = (
            "SELECT c.kind, c.xmin::text, r.editing_state::text, r.xmin::text, "
            "w.request::text, w.state, w.xmin::text "
            "FROM presentation.v2_component AS c "
            "JOIN presentation.v2_component_revision AS r ON r.component_id = c.id "
            "JOIN presentation.component_write AS w ON w.component_id = c.id "
            "WHERE c.id = %s AND w.dedup_key = %s"
        )
        cur.execute(current, (_NEW, _NEW))
        untouched = cur.fetchall()
        conn.close()

        _migrate(name, MIGRATIONS_DIR)

        with LiveDatasetStore(connections=pool).transaction() as tx:
            read = component_revision(tx, _CITED)
            first = component_revision(tx, _CITED, revision=1)
        assert read is not None and first is not None
        assert (read.kind, read.editing_state) == ("citation", state)
        assert first.editing_state == plain
        conn = _connect(name)
        after = _rows(conn)
        assert after["intents"][_CITED] == cited
        assert after["intents"][_UNSETTLED] == unsettled
        assert after["states"][_UNSETTLED] == ("pending", None)
        assert after["states"]["uncite-unsettled"] == ("abandoned", "citation_kind")
        for request in after["intents"].values():
            Edit.model_validate(request)
        cur = conn.cursor()
        cur.execute(current, (_NEW, _NEW))
        assert cur.fetchall() == untouched
        conn.close()
    finally:
        pool.close_all()
        admin.run(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.close()
