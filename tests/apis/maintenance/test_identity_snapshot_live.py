"""The apis part of an identity snapshot, collected from migrated Postgres databases."""

from __future__ import annotations

import io
import json
import os
from collections import Counter
from collections.abc import Iterator

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.frames.frame_name import frame_version_for
from dfo_apis.maintenance import identity_snapshot
from dfo_apis.maintenance.identity_parts import SOURCES, read_part
from dfo_apis.maintenance.identity_snapshot import (
    DATASETS_SOURCES,
    PRESENTATION_SOURCES,
    SECRET,
    UNGRANTED,
    UNREAD,
    CollectionRefused,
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
_DERIVED, _UNRECORDED = "cv_" + "d" * 32, "cv_" + "e" * 32
_DIGEST = "sha256:" + "f" * 64
_GROUPBY = {"by": ["time_period"], "op": "sum"}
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
        for subject, version, base, body in (
            (_OLD, _CV, None, {"other": f"source_{_ONLY_IN_TEXT}"}),
            (_OLD, _DERIVED, _CV, {}),
            (_OLD, _UNRECORDED, _CV, {}),
            (_V2, _CV, None, {}),
            (_OPS, _OCV, None, {}),
        ):
            tx.execute(
                "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
                "schema_version, immutable_body, trace_id, recorded_at, base_content_version) "
                "VALUES (%s, 'spec', %s, 1, %s, %s, now(), %s)",
                (subject, version, body, _PRIVATE, base),
            )
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes, created_at) "
            "VALUES (%s, 1, now())",
            (_DIGEST,),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, "
            "artifact_digest, rendering_key, rendering, media_type) "
            "VALUES (%s, %s, %s, 'k', %s, 'text/csv')",
            (_OLD, _DERIVED, _DIGEST, {"format": "csv", "groupby": _GROUPBY}),
        )
        tx.execute(
            "INSERT INTO datasets.rendering_name (spec_id, frame_version, content_version, "
            "rendering, created_at) VALUES (%s, %s, %s, %s, now())",
            (_OLD, _FRAME, _CV, {"groupby": _GROUPBY}),
        )
        # The stored frame of a derived version records no option, and has the version's pair.
        tx.execute(
            "INSERT INTO datasets.rendering_name (spec_id, frame_version, content_version, "
            "rendering, created_at) VALUES (%s, %s, %s, '{}', now())",
            (_OLD, _DERIVED, _DERIVED),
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
        for kind, subject in (("spec", _OLD), ("collection", "col_1"), ("spec", "spec_damaged")):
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


def _kind(options: dict | None) -> str:
    return "unknown" if options is None else "groupby" if "groupby" in options else "plain"


def test_the_part_lists_every_reference_and_no_private_text(
    datasets,
    presentation,  # noqa: F811
    monkeypatch,
):
    _fill_datasets(datasets)
    _fill_presentation(presentation)
    monkeypatch.setattr(identity_snapshot, "FETCH_ROWS", 1)
    monkeypatch.setattr(identity_snapshot, "SEARCH_ROWS", 1)
    out = io.StringIO()

    collect_part(
        out,
        release="rel-1",
        datasets=datasets,
        presentation=presentation,
        objects=_NoObjects(),
    )

    text = out.getvalue()
    for private in (_PRIVATE, "abcd1234", "col_1", "spec_damaged", "c1"):
        assert f'"{private}' not in text
    part = read_part(text.splitlines(), name="apis")
    listed = Counter(
        (line.source, line.spec_id, line.content_version, _kind(line.options))
        for line in part.references
    )
    assert listed == {
        ("spec_registry", _OLD, None, "unknown"): 1,
        ("spec_definition", _OLD, None, "unknown"): 1,
        ("definition_row", _ANSWERED, None, "unknown"): 1,
        ("version_records", _OLD, _CV, "plain"): 1,
        ("version_records", _OLD, _DERIVED, "groupby"): 1,
        ("version_records", _OLD, _UNRECORDED, "unknown"): 1,
        ("version_records", _V2, _CV, "plain"): 1,
        ("version_records", _OPS, _OCV, "plain"): 1,
        ("rendering_name", _OLD, _FRAME, "groupby"): 1,
        ("rendering_name", _OLD, _DERIVED, "groupby"): 1,
        ("spec_alias", _OLD, None, "unknown"): 2,
        ("frame_recipe", _OLD, _CV, "groupby"): 1,
        ("frame_recipe", _OLD, _FRAME, "unknown"): 1,
        ("frame_recipe", _OPS, _OCV, "unknown"): 1,
        ("identity_quarantine", _OLD, None, "unknown"): 1,
        ("component_revision", _OLD, _CV, "groupby"): 1,
        ("component_revision", _OLD, _CV, "unknown"): 1,
        ("presentation_share.payload", _OPS, None, "unknown"): 1,
        ("frame_spec_id", _OLD, _CV, "unknown"): 1,
        ("frame_spec_id", _OLD, _CV, "groupby"): 1,
    }
    assert part.trailer.collections == {"identity_quarantine": 1}
    named = next(line for line in part.references if line.content_version == _FRAME)
    assert (named.source, named.dataset_version) == ("rendering_name", _CV)
    assert part.trailer.other_ids == {"identity_quarantine": 1, "presentation_share.payload": 1}
    assert part.trailer.counts["presentation_share.payload"] == 2
    assert part.trailer.counts.keys() == set(SOURCES["apis"])
    assert part.identity_v2 == {_V2, "spec_" + "6" * 32}
    # The derived version's file has no `rendering_name` row for the name `ai` gives its frame.
    assert frame_version_for(
        content_version=_DERIVED,
        columns=[],
        groupby=_GROUPBY,
        without_party_totals=False,
        enrichment_stamp=None,
        artifact_digest=_DIGEST,
    ) in {pair.content_version for pair in part.rendered}
    definition = next(line for line in part.references if line.source == "spec_definition")
    assert definition.definition == _DOCUMENT
    unextracted = {
        column: ids.unextracted for column, ids in part.trailer.text_ids.items() if ids.unextracted
    }
    assert unextracted == {"datasets.version_record.immutable_body": (_ONLY_IN_TEXT,)}


def test_every_declared_column_exists_and_an_undeclared_one_stops_the_run(
    datasets,
    presentation,  # noqa: F811
):
    out = io.StringIO()
    stores = {"datasets": datasets, "presentation": presentation}
    collect_part(out, release="rel-1", objects=_NoObjects(), **stores)
    columns = read_part(out.getvalue().splitlines(), name="apis").trailer.columns
    declared = {*UNREAD, *SECRET, *UNGRANTED} | {
        f"{schema}.{column}"
        for schema, sources in (
            ("datasets", DATASETS_SOURCES),
            ("presentation", PRESENTATION_SOURCES),
        )
        for source in sources
        for column in source.columns
    }
    assert declared <= columns.keys()

    conn = connect_live()
    conn.run("ALTER TABLE datasets.version_record ADD COLUMN snapcol_new jsonb")
    conn.commit()
    conn.close()
    with pytest.raises(CollectionRefused, match=r"\['datasets\.version_record\.snapcol_new'\]"):
        collect_part(io.StringIO(), release="rel-1", objects=_NoObjects(), **stores)
