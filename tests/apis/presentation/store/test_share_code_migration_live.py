"""`1010_v2_share_code.sql` over a Presentation database that has pages."""

from __future__ import annotations

import shutil
from uuid import uuid4

from dfo_apis.presentation.store.migrate import MIGRATIONS_DIR
from tests.apis.presentation.store import test_citation_kind_migration_live as citation

_FILE = "1010_v2_share_code.sql"
_FROM_SHARE, _FROM_OTHER_ID, _NATIVE, _SLOT = (f"comp_{letter * 26}" for letter in "ABCD")

pytestmark = citation.pytestmark


def test_a_stored_page_made_from_a_v1_share_gets_the_share_id_as_its_code(tmp_path):
    before = tmp_path / "before"
    before.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < _FILE:
            shutil.copy(path, before / path.name)
    name = f"share_code_t{uuid4().hex[:12]}"
    admin = citation._connect("postgres")
    admin.autocommit = True
    admin.run(f'CREATE DATABASE "{name}"')
    try:
        citation._migrate(name, before)
        conn = citation._connect(name)
        cur = conn.cursor()
        for page in (_FROM_SHARE, _FROM_OTHER_ID, _NATIVE):
            citation._component(cur, page, "page", [{"kind": "page"}])
        citation._component(cur, _SLOT, "note", [{"kind": "note", "text": "Read me"}])
        for old_id, component, kind in (
            ("oldOneAb", _FROM_SHARE, "share"),
            ("longer-than-a-code", _FROM_OTHER_ID, "share"),
            ("oldOneAb:1", _SLOT, "slot"),
        ):
            cur.execute(
                "INSERT INTO presentation.v2_component_map "
                "(old_id, comp_id, kind, legacy_revision) VALUES (%s, %s, %s, 1)",
                (old_id, component, kind),
            )
        conn.commit()
        citation._migrate(name, MIGRATIONS_DIR)
        cur.execute("SELECT id, share_code FROM presentation.v2_component ORDER BY id")
        assert dict(cur.fetchall()) == {
            _FROM_SHARE: "oldOneAb",
            _FROM_OTHER_ID: None,
            _NATIVE: None,
            _SLOT: None,
        }
        conn.close()
    finally:
        admin.run(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.close()
