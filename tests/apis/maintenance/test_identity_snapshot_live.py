"""The apis part of an identity snapshot, collected from migrated Postgres databases."""

from __future__ import annotations

import io
import json
import os
import re
from collections import Counter
from collections.abc import Iterator

import pytest
from dfo_spec_kit import identity

from dfo_apis.maintenance import identity_snapshot
from dfo_apis.maintenance.identity_parts import SOURCES, read_part
from dfo_apis.maintenance.identity_snapshot import (
    DATASETS_SOURCES,
    DATASETS_TEXT,
    PRESENTATION_SOURCES,
    PRESENTATION_TEXT,
    UNREAD,
    collect_part,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.presentation.components.test_component_write_crash_live import (
    presentation,  # noqa: F401 (fixture)
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both live store DSNs",
    ),
]

_PRIVATE = "Private words"
_DOCUMENT = {
    "identity_version": "spec1",
    "shape": {"kind": "statvar_schema", "measured_property": "amount"},
    "slots": [],
    "entities": {},
    "requested_window": {"kind": "all"},
}
_OLD = identity.spec_id_from_value(_DOCUMENT)
_ANSWERED = "spec_" + "3" * 32
_V2 = "spec_" + "2" * 32
_ONLY_IN_TEXT = "spec_" + "4" * 32
_OPS = "ops_" + "5" * 12
_CV, _FRAME, _OCV = "cv_" + "a" * 32, "cv_" + "b" * 32, "ocv_" + "c" * 12
_GROUPBY = {"by": ["time_period"]}
_PAIR = {"spec_id": _OLD, "content_version": _CV}


class _NoObjects:
    def names(self, prefix: str) -> list[str]:
        return []

    def read(self, object_name: str) -> bytes:
        raise AssertionError(object_name)


@pytest.fixture
def datasets() -> Iterator[LiveDatasetStore]:
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _fill_datasets(store: LiveDatasetStore) -> None:
    with store.transaction() as tx:
        for spec_id, version in ((_OLD, "spec1"), (_V2, "2")):
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest, trace_id) VALUES (%s, %s, %s, 'd', %s)",
                (spec_id, version, b"{}", _PRIVATE),
            )
            for schema_version in (1, 2):
                tx.execute(
                    "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) "
                    "VALUES (%s, %s, %s)",
                    (spec_id, schema_version, {"identity": _DOCUMENT}),
                )
        for spec_id, version in ((_ANSWERED, "spec1"), ("spec_" + "6" * 32, 2)):
            tx.execute(
                "INSERT INTO datasets.memo (key_hash, kind, versions_hash, payload, datasets) "
                "VALUES (%s, 'definition', '', %s, '{}')",
                (
                    spec_id,
                    json.dumps({"identity_version": version, "definition": _DOCUMENT}).encode(),
                ),
            )
        tx.execute(
            "INSERT INTO datasets.memo (key_hash, kind, versions_hash, payload, question_hash, "
            "datasets) VALUES ('k', 'answer', '', %s, 'q', '{}')",
            (b"\xff\x00 no text",),
        )
        for subject, version, body in (
            (_OLD, _CV, {"other": _ONLY_IN_TEXT}),
            (_V2, _CV, {}),
            (_OPS, _OCV, {}),
        ):
            tx.execute(
                "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
                "schema_version, immutable_body, trace_id, recorded_at) "
                "VALUES (%s, 'spec', %s, 1, %s, %s, now())",
                (subject, version, body, _PRIVATE),
            )
        tx.execute(
            "INSERT INTO datasets.rendering_name (spec_id, frame_version, content_version, "
            "rendering, created_at) VALUES (%s, %s, %s, %s, now())",
            (_OLD, _FRAME, _CV, {"groupby": _GROUPBY}),
        )
        tx.execute("INSERT INTO datasets.spec_alias VALUES (%s, %s)", (_OLD, _OLD))
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at) VALUES (%s, %s, 'n', 'r', %s, now())",
            (
                _OPS,
                _OCV,
                {
                    "tree": {"frame": {"spec_id": _OPS, "content_version": _OCV}},
                    "roots": [
                        {
                            "frame": {"spec_id": _OLD, "content_version": _FRAME},
                            "dataset": _PAIR,
                            "options": {"format": "parquet", "groupby": _GROUPBY},
                        }
                    ],
                },
            ),
        )
        for kind, subject in (("spec", _OLD), ("collection", "col_1")):
            tx.execute(
                "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes, "
                "trace_id) VALUES (%s, %s, %s, %s)",
                (kind, subject, _PRIVATE.encode(), _PRIVATE),
            )


def _fill_presentation(store: LiveDatasetStore) -> None:
    rendering = {
        "base_content_version": _CV,
        "minting": {"groupby": _GROUPBY, "without_party_totals": False},
        "mintings": [{"groupby": _GROUPBY, "without_party_totals": False}],
        "ambiguous": False,
        "collapsed": True,
        "plain": False,
    }
    with store.transaction() as tx:
        tx.execute("INSERT INTO presentation.component (component_id) VALUES ('c1')")
        tx.execute(
            "INSERT INTO presentation.component_revision (component_id, revision, stored_intent, "
            "resolved_payload, catalog_version, schema_version, frame_rendering) "
            "VALUES ('c1', 1, %s, %s, 'v', 1, %s)",
            (
                {"frame_ref": _PAIR, "title": _PRIVATE},
                # A quoted member inside a string is text, and is no reference.
                {"sources": [{"deep": _PAIR}], "note": json.dumps(_PAIR)},
                rendering,
            ),
        )
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, title, owner, payload, "
            "write_token_sha256) VALUES ('abcd1234', 'conversation', 'live', %s, %s, %s, %s)",
            (
                _PRIVATE,
                _PRIVATE,
                {"messages": [{"text": _PRIVATE, "spec_id": _PRIVATE}, {"spec_id": _OPS}, None]},
                _PRIVATE.encode(),
            ),
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES ('abcd1234', 1)"
        )
        tx.execute(
            "INSERT INTO presentation.share_slot VALUES ('abcd1234', 1, 1, 'c1', 1, %s, %s), "
            "('abcd1234', 1, 2, NULL, NULL, NULL, NULL)",
            (_OLD, _CV),
        )
        tx.execute(
            "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version, rendering) "
            "VALUES ('abcd1234', 1, 'c1', 1, %s, %s, %s)",
            (_OLD, _CV, rendering),
        )


def test_the_part_lists_every_reference_and_no_private_text(
    datasets,
    presentation,  # noqa: F811
    monkeypatch,
):
    _fill_datasets(datasets)
    _fill_presentation(presentation)
    monkeypatch.setattr(identity_snapshot, "FETCH_ROWS", 1)
    out = io.StringIO()

    collect_part(
        out,
        release="rel-1",
        datasets=datasets,
        presentation=presentation,
        objects=_NoObjects(),
    )

    text = out.getvalue()
    for private in (_PRIVATE, "abcd1234", "col_1", "c1"):
        assert f'"{private}' not in text
    part = read_part(text.splitlines(), name="apis")
    listed = Counter(
        (line.source, line.spec_id, line.content_version, "groupby" in (line.options or {}))
        for line in part.references
    )
    assert listed == {
        ("spec_registry", _OLD, None, False): 1,
        ("spec_definition", _OLD, None, False): 1,
        ("definition_row", _ANSWERED, None, False): 1,
        ("version_records", _OLD, _CV, False): 1,
        ("version_records", _V2, _CV, False): 1,
        ("version_records", _OPS, _OCV, False): 1,
        ("rendering_name", _OLD, _FRAME, True): 1,
        ("spec_alias", _OLD, None, False): 2,
        ("frame_recipe", _OLD, _CV, True): 1,
        ("frame_recipe", _OLD, _FRAME, False): 1,
        ("frame_recipe", _OPS, _OCV, False): 1,
        ("identity_quarantine", _OLD, None, False): 1,
        ("component_revision", _OLD, _CV, True): 1,
        ("component_revision", _OLD, _CV, False): 1,
        ("presentation_share.payload", _OPS, None, False): 1,
        ("frame_spec_id", _OLD, _CV, False): 1,
        ("frame_spec_id", _OLD, _CV, True): 1,
    }
    assert part.trailer.other_ids == {"identity_quarantine": 1, "presentation_share.payload": 1}
    assert part.trailer.counts["presentation_share.payload"] == 2
    assert part.trailer.counts.keys() == set(SOURCES["apis"])
    assert part.identity_v2 == {_V2, "spec_" + "6" * 32}
    definition = next(line for line in part.references if line.source == "spec_definition")
    assert definition.definition == _DOCUMENT
    unextracted = {
        column: ids.unextracted for column, ids in part.trailer.text_ids.items() if ids.unextracted
    }
    assert unextracted == {"datasets.version_record.immutable_body": (_ONLY_IN_TEXT,)}


def test_every_table_is_read_or_has_a_reason(datasets, presentation):  # noqa: F811
    tables: set[str] = set()
    for store, schema in ((datasets, "datasets"), (presentation, "presentation")):
        with store.transaction() as tx:
            tables |= {
                f"{schema}.{row['name']}"
                for row in tx.fetch_all(
                    "SELECT tablename AS name FROM pg_tables WHERE schemaname = %s", (schema,)
                )
            }
    statements = " ".join(source.rows for source in (*DATASETS_SOURCES, *PRESENTATION_SOURCES))
    read = set(re.findall(r"(?:datasets|presentation)\.\w+", statements)) | {
        column.table for column in (*DATASETS_TEXT, *PRESENTATION_TEXT)
    }

    assert tables - read == UNREAD.keys()
