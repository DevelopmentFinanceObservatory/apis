"""The apis part of an identity snapshot, collected from migrated Postgres databases."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import cast

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.frames.frame_name import frame_version_for
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.maintenance import identity_snapshot
from dfo_apis.maintenance.identity_parts import (
    CREATED_BY,
    DROPPED_BY,
    EXPECTED_TABLES,
    SOURCES,
    UNGRANTED,
    Part,
    PartRefused,
    read_part,
)
from dfo_apis.maintenance.identity_snapshot import (
    DATASETS_SOURCES,
    PRESENTATION_SOURCES,
    UNREAD,
    CollectionRefused,
    collect_part,
)
from dfo_apis.presentation.store.migrate import MIGRATIONS_DIR as PRESENTATION_MIGRATIONS_DIR
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.database.migrate import (
    MIGRATIONS_DIR,
    apply_pending,
    discover_migrations,
    render,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import Version, insert_dataset, insert_version
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts, manifest_facts_document
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate
from tests.apis.datasets._composite_doubles import (
    _PROVIDER,
    _RECIPIENT,
    _coverage,
    _identity,
    _populated,
    _sdmx_transport,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.maintenance.recorded_versions import mint_record, recording_dependencies
from tests.apis.presentation.components.test_component_write_crash_live import (
    presentation,  # noqa: F401 (fixture)
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    connect_to,
    database_name,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of
from tests.scripts.test_identity_assemble import joined
from tests.scripts.test_identity_assemble import part as part_text

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both live store DSNs",
    ),
]

_RUNTIME = {
    "datasets": os.environ.get("DATASET_STORE_RUNTIME_DB_USER", "runtime-placeholder@ci.dev"),
    "presentation": os.environ.get(
        "PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime-placeholder@ci.dev"
    ),
}
_SUBSTITUTIONS = {
    schema: {
        "RUNTIME_DB_USER": role,
        "WORKER_DB_USER": os.environ.get(
            "DATASET_STORE_WORKER_DB_USER", "worker-placeholder@ci.dev"
        ),
    }
    for schema, role in _RUNTIME.items()
}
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
_ONLY_CACHED, _IN_DEFINITION = "spec_" + "7" * 32, "spec_" + "8" * 32
_OPS = "ops_" + "5" * 12
_CV, _FRAME, _OCV = "cv_" + "a" * 32, "cv_" + "b" * 32, "ocv_" + "c" * 12
_DERIVED, _UNRECORDED = "cv_" + "d" * 32, "cv_" + "e" * 32
_LINKED, _ALONE = "cv_" + "1" * 32, "ocv_" + "2" * 12
_CV_V2, _CV_CACHED = "cv_" + "3" * 32, "cv_" + "4" * 32
_COMPUTED, _IN_ANSWER, _MISPLACED = "cv_" + "8" * 32, "cv_" + "9" * 32, "ocv_" + "7" * 12
_DIGEST = "sha256:" + "f" * 64
_GROUPBY = {"by": ["time_period"], "op": "sum"}
_BY_RECIPIENT = {"by": ["recipient"], "op": "sum"}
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
        for subject, version, base, body in (
            (
                _OLD,
                _CV,
                None,
                {
                    "other": f"source_{_ONLY_IN_TEXT}",
                    # A line names the first pair, and the id of the second with other versions.
                    "links": f"/{_OLD}/{_CV} /{_OLD}/{_LINKED} {_ALONE} {_CV_V2} "
                    f"/{_V2}/{_CV_V2} /{_OLD}/{_CV_V2}",
                    "pair": {"spec_id": _OPS, "content_version": _FRAME},
                },
            ),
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
                    "tree": {
                        "frame": {"spec_id": _OPS, "content_version": _OCV},
                        "inputs": {
                            "data": {
                                "root": 0,
                                "frame": {"spec_id": _OLD, "content_version": _FRAME},
                            }
                        },
                    },
                    "roots": [
                        {
                            "frame": {"spec_id": _OLD, "content_version": _FRAME},
                            "dataset": _PAIR,
                            "options": {"groupby": _GROUPBY, "columns": ["party_kind"]},
                            "read_options": {"format": "parquet", "groupby": _GROUPBY},
                        }
                    ],
                },
            ),
        )
        for key, body in (
            (
                "stated",
                {
                    "frame_content_version": _COMPUTED,
                    "summary": {
                        "frame_content_version": _COMPUTED,
                        "parameters": {"frame_ref": {"content_version": _IN_ANSWER}},
                    },
                },
            ),
            # What is no digest of a frame is searched at that path too.
            ("other", {"frame_content_version": _MISPLACED}),
        ):
            tx.execute(
                "INSERT INTO datasets.analysis_answer (request_key, subject_id, content_version, "
                "body, recorded_at) VALUES (%s, %s, %s, %s, now())",
                (key, _OPS, _OCV, body),
            )
        for kind, subject in (("spec", _OLD), ("collection", "col_1"), ("spec", "spec_damaged")):
            tx.execute(
                "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes, "
                "trace_id) VALUES (%s, %s, %s, %s)",
                (kind, subject, _PRIVATE.encode(), _PRIVATE),
            )


def _fill_v2(store: LiveDatasetStore) -> None:
    """Rows of the tables that a database serving version 1 alone does not have."""
    with store.transaction() as tx:
        for spec_id, version in ((_ANSWERED, "spec1"), ("spec_" + "6" * 32, 2)):
            tx.execute(
                "INSERT INTO datasets.memo (key_hash, kind, versions_hash, payload, datasets) "
                "VALUES (%s, 'definition', '', %s, '{}')",
                (
                    spec_id,
                    json.dumps(
                        {
                            "identity_version": version,
                            "definition": _DOCUMENT,
                            "note": _IN_DEFINITION,
                        }
                    ).encode(),
                ),
            )
        tx.execute(
            "INSERT INTO datasets.memo (key_hash, kind, versions_hash, payload, question_hash, "
            "datasets, expires_at) VALUES ('k', 'answer', '', %s, 'q', %s, '2026-01-02Z'), "
            "('l', 'answer', '', %s, 'q', '{}', '2026-01-01Z')",
            (
                b"\xff\x00" + _ONLY_CACHED.encode(),
                [_ONLY_CACHED, _OLD],
                f"{_ONLY_CACHED}/{_CV_CACHED}".encode(),
            ),
        )
        tx.execute(
            "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, '2')",
            (_V2,),
        )
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files) VALUES (%s, %s, now(), now(), 'r', now(), %s, '{}')",
            (_CV_V2, _V2, facts_of()),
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
    _fill_v2(datasets)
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
    for private in (_PRIVATE, "abcd1234", "col_1", "spec_damaged", 'c1"'):
        # A random key can start with `c1`, so that one is matched whole.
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
        ("v2_version", _V2, _CV_V2, "plain"): 1,
        ("rendering_name", _OLD, _FRAME, "groupby"): 1,
        ("rendering_name", _OLD, _DERIVED, "groupby"): 1,
        ("spec_alias", _OLD, None, "unknown"): 2,
        ("frame_recipe", _OLD, _CV, "groupby"): 1,
        ("frame_recipe", _OLD, _FRAME, "groupby"): 2,
        ("frame_recipe", _OPS, _OCV, "unknown"): 1,
        ("identity_quarantine", _OLD, None, "unknown"): 1,
        ("component_revision", _OLD, _CV, "groupby"): 1,
        ("component_revision", _OLD, _CV, "unknown"): 1,
        ("presentation_share.payload", _OPS, None, "unknown"): 1,
        ("frame_spec_id", _OLD, _CV, "unknown"): 1,
        ("frame_spec_id", _OLD, _CV, "groupby"): 1,
    }
    # A root's frame and dataset have the options of the read, and not of a later request.
    assert all(
        line.options == {"groupby": _GROUPBY}
        for line in part.references
        if line.source == "frame_recipe" and line.spec_id == _OLD
    )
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
    # A definition row's payload stops the assembler, and a cached answer's does not.
    assert unextracted == {
        "datasets.memo.payload": (_IN_DEFINITION,),
        "datasets.version_record.immutable_body": (_ONLY_IN_TEXT,),
    }
    cached = part.trailer.cached_ids
    assert {column: ids.unextracted for column, ids in cached.items()} == {
        "datasets.memo.payload": (_ONLY_CACHED,),
        "datasets.memo.datasets": (_ONLY_CACHED,),
    }
    # A line names the version of the second under another id.
    record, answer = "datasets.version_record.immutable_body", "datasets.analysis_answer.body"
    assert part.trailer.version_columns == {
        _ALONE: (record,),
        f"{_OPS}@{_FRAME}": (record,),
        f"{_OLD}@{_LINKED}": (record,),
        _IN_ANSWER: (answer,),
        _MISPLACED: (answer,),
    }
    assert part.trailer.computed_frames == {answer: 2}
    assert part.trailer.identity_v2_versions == (f"{_OLD}@{_CV_V2}",)
    assert part.trailer.definitions_withheld == ()
    assert cached["datasets.memo.payload"].unextracted_versions == (f"{_ONLY_CACHED}@{_CV_CACHED}",)
    assert cached["datasets.memo.payload"].occurrences == 2
    assert cached["datasets.memo.payload"].latest_expiry == datetime(2026, 1, 2, tzinfo=UTC)


class _Mints:
    """A bucket of one mint record per root."""

    def __init__(self, roots: Iterable[Mapping[str, object]]) -> None:
        self._records = {f"mints/v5/{at}.json": root for at, root in enumerate(roots)}

    def names(self, prefix: str) -> list[str]:
        return [name for name in self._records if name.startswith(prefix)]

    def read(self, object_name: str) -> bytes:
        return json.dumps(self._records[object_name]).encode()


def test_a_read_states_its_options_only_over_those_of_a_known_version(
    datasets,
    presentation,  # noqa: F811
):
    columns, grouped = {"columns": ["party_kind"]}, {"groupby": _GROUPBY}
    summed = {"groupby": {**_GROUPBY, "levels": None}}
    # What each version's files record (a raw version has none, and None is no record of the
    # version), the root's members, and the options its pairs then have.
    cases = {
        "raw": ([], {"options": columns}, columns),
        "judged": ([], {"options": columns, "rendering_shared": False}, columns),
        "shared": ([], {"options": columns, "rendering_shared": True}, None),
        "grouped": ([grouped], {"options": columns}, columns | summed),
        "cut": (
            [{"without_party_totals": True}],
            {"options": columns},
            columns | {"without_party_totals": True},
        ),
        # A version two mintings gave. The second file records no cut.
        "two_files": (
            [{"without_party_totals": True, "groupby": _BY_RECIPIENT}, grouped],
            {"options": columns},
            columns | {"without_party_totals": True, "groupby": {**_BY_RECIPIENT, "levels": None}},
        ),
        "files_silent": ([{"format": "csv"}], {"options": columns}, None),
        "no_record": (None, {"options": columns}, None),
        "no_record_grouped": (None, {"options": columns | grouped}, columns | grouped),
    }
    specs = {name: f"spec_{at:032x}" for at, name in enumerate(cases, start=1)}
    roots = {
        name: {
            "dataset": {"spec_id": specs[name], "content_version": _DERIVED},
            "frame": {"spec_id": specs[name], "content_version": _FRAME},
            **members,
        }
        for name, (_, members, _) in cases.items()
    }
    with datasets.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes, created_at) "
            "VALUES (%s, 1, now())",
            (_DIGEST,),
        )
        for at, (name, (files, _, _)) in enumerate(cases.items()):
            versions = [(f"ops_{at:012x}", _OCV, None)]
            if files is not None:
                versions.append((specs[name], _DERIVED, _CV if files else None))
            for row in versions:
                tx.execute(
                    "INSERT INTO datasets.version_record (subject_id, subject_kind, "
                    "content_version, schema_version, immutable_body, trace_id, recorded_at, "
                    "base_content_version) VALUES (%s, 'spec', %s, 1, '{}', 't', now(), %s)",
                    row,
                )
            if files is not None:
                # A later read of the version for its kinds links a file of `columns` alone.
                for key, rendering in enumerate((*files, columns)):
                    tx.execute(
                        "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                        "artifact_digest, rendering_key, rendering, media_type) "
                        "VALUES (%s, %s, %s, %s, %s, 'text/csv')",
                        (specs[name], _DERIVED, _DIGEST, str(key), rendering),
                    )
            tx.execute(
                "INSERT INTO datasets.frame_recipe (subject_id, content_version, "
                "normal_form_hash, replay_key, recipe, recorded_at) "
                "VALUES (%s, %s, %s, %s, %s, now())",
                (
                    f"ops_{at:012x}",
                    _OCV,
                    name,
                    name,
                    {
                        "tree": {"inputs": {"data": {"root": 0, "frame": roots[name]["frame"]}}},
                        "roots": [roots[name]],
                    },
                ),
            )
    out = io.StringIO()

    collect_part(
        out,
        release="rel-1",
        datasets=datasets,
        presentation=presentation,
        # A mint record has no mark.
        objects=_Mints(root for name, root in roots.items() if name != "shared"),
    )

    part = read_part(out.getvalue().splitlines(), name="apis")
    for source, pairs in (("frame_recipe", 3), ("mint_records", 2)):
        stated = {
            name: [
                line.options
                for line in part.references
                if line.source == source and line.spec_id == spec_id
            ]
            for name, spec_id in specs.items()
            if (source, name) != ("mint_records", "shared")
        }
        assert stated == {name: [cases[name][2]] * pairs for name in stated}, source
    kinds = frame_version_for(
        content_version=_DERIVED,
        columns=columns["columns"],
        groupby=None,
        without_party_totals=False,
        enrichment_stamp=None,
        artifact_digest=_DIGEST,
    )
    assert {
        name: pair.options
        for pair in part.rendered
        for name, spec_id in specs.items()
        if (pair.spec_id, pair.content_version) == (spec_id, kinds)
    } == {
        "raw": columns,
        "judged": columns,
        "shared": columns,
        "grouped": columns | summed,
        "cut": columns | {"without_party_totals": True},
        "two_files": cases["two_files"][2],
    }
    # A file that states a grouping has its own options alone.
    regrouped = frame_version_for(
        content_version=_DERIVED,
        columns=[],
        groupby=_GROUPBY,
        without_party_totals=False,
        enrichment_stamp=None,
        artifact_digest=_DIGEST,
    )
    assert [
        pair.options
        for pair in part.rendered
        if (pair.spec_id, pair.content_version) == (specs["two_files"], regrouped)
    ] == [grouped]


def _migrate(database: str, schema: str, directory: Path) -> None:
    package = {
        "datasets": "dataset_store_schema_migrations",
        "presentation": "presentation_store_schema_migrations",
    }
    apply_pending(
        connect=connect_to(database),
        migrations_dir=directory,
        substitutions=_SUBSTITUTIONS[schema],
        bookkeeping_schema=schema,
        bookkeeping_table=f"{schema}.{package[schema]}",
    )


def _collected(datasets: LiveDatasetStore, cards: LiveDatasetStore) -> Part:
    out = io.StringIO()
    collect_part(out, release="rel-1", datasets=datasets, presentation=cards, objects=_NoObjects())
    return read_part(out.getvalue().splitlines(), name="apis")


def test_a_database_of_version_1_alone_states_the_tables_it_lacks_and_reads_the_rest_alike(
    datasets,
    presentation,  # noqa: F811
    tmp_path,
):
    directories = {"datasets": MIGRATIONS_DIR, "presentation": PRESENTATION_MIGRATIONS_DIR}
    databases = {}
    for schema, store in (("datasets", datasets), ("presentation", presentation)):
        with store.transaction() as tx:
            row = tx.fetch_one("SELECT current_database()::text AS name")
        assert row is not None
        databases[schema] = cast(str, row["name"])
        staged = tmp_path / schema
        staged.mkdir()
        # Files numbered from 1000 are those a database serving version 1 alone does not have.
        for file in directories[schema].glob("0*.sql"):
            shutil.copy(file, staged)
        connection = connect_to(databases[schema])()
        connection.run(f"DROP SCHEMA {schema} CASCADE")
        connection.commit()
        connection.close()
        _migrate(databases[schema], schema, staged)
    _fill_datasets(datasets)
    _fill_presentation(presentation)

    # The runtime roles cannot read the record of applied migrations.
    with pytest.raises(CollectionRefused, match="presentation_store_schema_migrations"):
        _collected(datasets, presentation)

    pools = [ConnectionPool(connect=connect_to(name), size=1) for name in databases.values()]
    owned = [LiveDatasetStore(connections=pool) for pool in pools]
    try:
        before = _collected(*owned)
        with owned[0].transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.dataset_store_schema_migrations (version) "
                "VALUES ('1002_v2_versions.sql')"
            )
        with pytest.raises(
            CollectionRefused, match=r"migration is recorded: .*'datasets\.v2_dataset', "
        ):
            _collected(*owned)
        with owned[0].transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.dataset_store_schema_migrations "
                "WHERE version = '1002_v2_versions.sql'"
            )
        for schema, database in databases.items():
            _migrate(database, schema, directories[schema])
        after = _collected(*owned)
    finally:
        for pool in pools:
            pool.close_all()

    assert before.trailer.uncreated == {
        table: file for table, file in CREATED_BY.items() if file.startswith("1")
    }
    assert before.trailer.unlisted == after.trailer.unlisted == ()
    assert after.trailer.uncreated == {}
    lacked = {"definition_row", "v2_version", "v2_component"}
    assert before.trailer.absent.keys() - after.trailer.absent.keys() == lacked
    assert before.trailer.counts == after.trailer.counts
    assert before.trailer.counts["frame_spec_id"] == 2

    def lines(part: Part) -> list[str]:
        return sorted(line.model_dump_json(exclude={"key"}) for line in part.references)

    assert lines(before) == lines(after)
    assert before.identity_v2 == after.identity_v2 == {_V2}
    assert before.rendered == after.rendered
    kept = {"collections", "other_ids", "unextracted_versions", "version_columns"}
    assert before.trailer.model_dump(include=kept) == after.trailer.model_dump(include=kept)
    assert before.trailer.text_ids.items() <= after.trailer.text_ids.items()


def test_the_listed_tables_are_those_each_migration_creates_and_drops(
    datasets,
    presentation,  # noqa: F811
    tmp_path,
):
    created: dict[str, str] = {}
    dropped: dict[str, str] = {}
    for schema, store, directory in (
        ("datasets", datasets, MIGRATIONS_DIR),
        ("presentation", presentation, PRESENTATION_MIGRATIONS_DIR),
    ):
        with store.transaction() as tx:
            database = cast(str, tx.fetch_one("SELECT current_database()::text AS name")["name"])
        connection = connect_to(database)()
        connection.run(f"DROP SCHEMA {schema} CASCADE")
        connection.commit()
        # A directory with no file makes the schema and its record of migrations alone.
        _migrate(database, schema, tmp_path)
        had: set[str] | None = None
        for file in (None, *discover_migrations(directory)):
            if file is not None:
                connection.run(render(file.read_text(), substitutions=_SUBSTITUTIONS[schema]))
                connection.commit()
            has = {
                f"{schema}.{name}"
                for (name,) in connection.run(
                    "SELECT tablename::text FROM pg_tables WHERE schemaname = :schema",
                    schema=schema,
                )
            }
            if file is not None and had is not None:
                created |= dict.fromkeys(has - had, file.name)
                dropped |= dict.fromkeys(had - has, file.name)
            had = has
        connection.close()

    assert created == dict(CREATED_BY)
    assert dropped == dict(DROPPED_BY)


class _Undo(Exception):
    pass


def test_every_table_missing_from_a_migrated_store_stops_the_run_by_name(
    datasets,
    presentation,  # noqa: F811
):
    with presentation.transaction() as tx:
        cards = cast(str, tx.fetch_one("SELECT current_database()::text AS name")["name"])
    record = {
        "datasets": "datasets.dataset_store_schema_migrations",
        "presentation": "presentation.presentation_store_schema_migrations",
    }
    memo, version = "1000_memo.sql", "1002_v2_versions.sql"
    for schema, database, sources in (
        ("datasets", database_name(), DATASETS_SOURCES),
        ("presentation", cards, PRESENTATION_SOURCES),
    ):
        tables = [t for t in (*EXPECTED_TABLES, record[schema]) if t.startswith(f"{schema}.")]
        # The table dropped, the rows deleted from the record, and the refusal.
        lost = "every migrated store has", "their migration is recorded"
        cases = [
            (table, "false", rf"{lost[table != record[schema]]}: \['{table}'\]") for table in tables
        ]
        if schema == "datasets":
            cases += [
                (
                    "datasets.v2_version",
                    f"version = '{version}'",
                    "v2_dataset'.*missing: .*v2_version'",
                ),
                # A file numbered below one already applied, and still to apply.
                (
                    "datasets.memo",
                    f"version = '{memo}'",
                    rf"not \['{memo}'\], which create \['datasets\.memo'\]\. If they were never",
                ),
                ("datasets.memo", f"version >= '{memo}'", "is not recorded: .*v2_version'"),
                (
                    "datasets.memo",
                    "version > '0001_bootstrap.sql'",
                    "is not recorded: .*version_record'",
                ),
            ]
        pool = ConnectionPool(connect=connect_to(database), size=1)
        try:
            for dropped, unrecorded, refusal in cases:
                out = io.StringIO()
                with (
                    contextlib.suppress(_Undo),
                    LiveDatasetStore(connections=pool).transaction() as tx,
                ):
                    tx.execute(f"DELETE FROM {record[schema]} WHERE {unrecorded}")
                    tx.execute(f"DROP TABLE {dropped} CASCADE")
                    with pytest.raises(CollectionRefused, match=refusal):
                        identity_snapshot._collect_schema(
                            tx, identity_snapshot._Collected(out), schema, sources
                        )
                    raise _Undo
                assert out.getvalue() == ""
        finally:
            pool.close_all()


def test_a_version_of_a_v1_dataset_that_only_the_v2_tables_hold_is_a_reference(
    datasets,
    presentation,  # noqa: F811
):
    held, drawn, stray = ("cv_" + digit * 32 for digit in "567")
    with datasets.transaction() as tx:
        for spec_id, version in ((_OLD, "spec1"), (_V2, "2")):
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest, trace_id) VALUES (%s, %s, %s, 'd', 't')",
                (spec_id, version, b"{}"),
            )
            tx.execute("INSERT INTO datasets.v2_dataset VALUES (%s, %s)", (spec_id, version))
        for version, dataset in ((held, _OLD), (_CV_V2, _V2)):
            tx.execute(
                "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
                "release_read_at, facts, files) VALUES (%s, %s, now(), now(), 'r', now(), %s, '{}')",
                # The text puts the version after an id that is not its own.
                (version, dataset, facts_of(links=f"/{_V2}/{held} /{_OLD}/{_CV_V2}")),
            )
    pinned, live = "comp_" + "0" * 26, "comp_" + "1" * 26
    with presentation.transaction() as tx:
        for component, version, drawing, history in (
            (pinned, held, held, []),
            # The dataset's row of the drawn version is gone, and so is that of an earlier one.
            (live, None, drawn, [{"version": stray}]),
        ):
            source = {"dataset": _OLD} | ({"version": version} if version else {})
            tx.execute(
                "INSERT INTO presentation.v2_component (id, kind, published, current_revision, "
                "state_seq, source_dataset, source_version, drawn_on, drawn_since, history) "
                "VALUES (%s, 'line', true, 1, 1, %s, %s, %s, now(), %s::jsonb)",
                (component, _OLD, version, drawing, json.dumps(history)),
            )
            tx.execute(
                "INSERT INTO presentation.v2_component_revision (component_id, revision, "
                "editing_state, drawn_version) VALUES (%s, 1, %s, %s)",
                (component, {"kind": "line", "title": _PRIVATE, "source": source}, drawing),
            )
    out = io.StringIO()
    collect_part(
        out, release="rel-1", datasets=datasets, presentation=presentation, objects=_NoObjects()
    )

    assert _PRIVATE not in out.getvalue()
    part = read_part(out.getvalue().splitlines(), name="apis")
    listed = Counter(
        (line.source, line.spec_id, line.content_version, _kind(line.options))
        for line in part.references
        if line.source.startswith("v2_")
    )
    assert listed == {
        ("v2_version", _OLD, held, "plain"): 1,
        ("v2_version", _V2, _CV_V2, "plain"): 1,
        ("v2_component", _OLD, held, "unknown"): 2,
        ("v2_component", _OLD, drawn, "unknown"): 2,
    }
    # A version of a version 1 dataset stops the assembler where nothing names it as stored.
    assert part.trailer.version_columns == {
        stray: ("presentation.v2_component.history",),
        f"{_V2}@{held}": ("datasets.v2_version.facts",),
    }
    assert part.trailer.identity_v2_versions == (f"{_OLD}@{_CV_V2}",)


def _alter(*statements: str) -> None:
    conn = connect_live()
    for statement in statements:
        conn.run(statement)
    conn.commit()
    conn.close()


def test_the_component_digests_of_a_composite_are_left_out_and_any_other_key_stops_the_assembler(
    datasets,
    presentation,  # noqa: F811
):
    """The mint operation and the v2 version writer store the rows. A composite's trace states the
    digest of each component's frame, which no store holds."""
    populated = _populated()
    deps = recording_dependencies(
        store=datasets,
        artifacts=_InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=datasets)),
        graph=FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}),
        transport=_sdmx_transport(populated),
        coverage=_coverage(populated),
    )
    identity = _identity()
    spec_id = recompute_identity(identity).spec_id
    minted = mint_record(
        replace(deps, head_store=LiveHeadStore(store=datasets)),
        spec_id=spec_id,
        sidecar={"schema_version": 1, "spec_id": spec_id, "identity": identity},
        options={"bundle": False},
    )
    version = minted["content_version"]
    components = [entry["content_version"] for entry in minted["trace"]["components"]]
    assert len({version, *components}) == 3
    stored = LiveSnapshotReader(store=datasets, facts_stamp=EVERY_FACTS_ROW).read_version(
        subject_id=spec_id, content_version=version
    )
    assert stored is not None
    assert isinstance(stored.facts, ManifestFacts)
    now = datetime.now(UTC)
    with datasets.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
            "identity_digest, trace_id) VALUES (%s, 'spec1', %s, 'd', 't')",
            (spec_id, b"{}"),
        )
        insert_dataset(tx, dataset_id=spec_id, identity_version="spec1")
        assert insert_version(
            tx,
            Version(
                version_id=version,
                dataset_id=spec_id,
                built_at=now,
                read_at=now,
                release="r",
                release_read_at=now,
                facts=facts_of(),
                files={},
                manifest=manifest_facts_document(stored.facts),
            ),
        )

    def _part() -> str:
        out = io.StringIO()
        collect_part(
            out, release="rel-1", datasets=datasets, presentation=presentation, objects=_NoObjects()
        )
        return out.getvalue()

    text = _part()
    trailer = read_part(text.splitlines(), name="apis").trailer
    record = "datasets.version_record"
    columns = (f"{record}.immutable_body", f"{record}.trace", "datasets.v2_version.manifest")
    assert trailer.unextracted_versions == ()
    assert {name: trailer.computed_frames[name] for name in columns} == dict.fromkeys(columns, 2)
    others = (part_text("ai"), part_text("website"))
    joined(text, *others)

    # A key beside the digest, a digest under the known key elsewhere, and a longer value at the
    # known key.
    strays = {
        "{components,0,base_version}": "cv_" + "5" * 32,
        "{content_version}": "cv_" + "6" * 32,
        "{components,1,content_version}": f"{spec_id}@cv_{'7' * 32}",
    }
    for path, stray in strays.items():
        _alter(
            f"UPDATE {record} SET trace = jsonb_set(trace, '{path}', '\"{stray}\"')",
        )
    text = _part()
    assert read_part(text.splitlines(), name="apis").trailer.version_columns == dict.fromkeys(
        strays.values(), (f"{record}.trace",)
    )
    with pytest.raises(PartRefused, match="versions no reference names"):
        joined(text, *others)


def test_every_declared_column_exists_and_anything_undeclared_stops_the_run(
    datasets,
    presentation,  # noqa: F811
):
    stores = {"datasets": datasets, "presentation": presentation}

    def collect():
        out = io.StringIO()
        collect_part(out, release="rel-1", objects=_NoObjects(), **stores)
        return read_part(out.getvalue().splitlines(), name="apis").trailer

    trailer = collect()
    declared = set(UNREAD) | {
        f"{schema}.{column}"
        for schema, sources in (
            ("datasets", DATASETS_SOURCES),
            ("presentation", PRESENTATION_SOURCES),
        )
        for source in sources
        for column in source.columns
    }
    assert declared <= trailer.columns.keys()
    assert trailer.schemas == ("datasets", "presentation")
    if os.environ.get("DATASET_STORE_RUNTIME_DB_USER"):
        treated = trailer.columns["datasets.dataset_store_schema_migrations.version"].treatment
        assert treated == "ungranted"
        # With a grant, the column is searched as any other.
        _alter("GRANT SELECT ON datasets.dataset_store_schema_migrations TO PUBLIC")
        assert not {name for name in _ungranted(collect()) if name.startswith("datasets.")}
    assert _ungranted(trailer) <= UNGRANTED["apis"]

    _alter("ALTER TABLE datasets.version_record ADD COLUMN snapcol_new jsonb")
    with pytest.raises(CollectionRefused, match=r"\['datasets\.version_record\.snapcol_new'\]"):
        collect()
    _alter(
        "ALTER TABLE datasets.version_record DROP COLUMN snapcol_new",
        "CREATE TABLE datasets.snapcol_kept (n integer)",
    )
    assert collect().unlisted == ("datasets.snapcol_kept",)
    _alter(
        # A table whose every column has a type that holds no id is named too.
        "CREATE TABLE public.snapcol_archive (n integer)",
    )
    with pytest.raises(CollectionRefused, match=r"\['public\.snapcol_archive'\]"):
        collect()


def _ungranted(trailer) -> set[str]:
    return {name for name, column in trailer.columns.items() if column.treatment == "ungranted"}


def test_a_column_the_role_cannot_read_stops_the_run_unless_it_is_known(
    datasets,
    presentation,  # noqa: F811
):
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    if not role:
        pytest.skip("the owner of a table reads every column")
    _alter(
        "CREATE TABLE datasets.snapcol_closed (body text)",
        f'REVOKE ALL ON datasets.snapcol_closed FROM PUBLIC, "{role}"',
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            identity_snapshot,
            "UNREAD",
            MappingProxyType({**UNREAD, "datasets.snapcol_closed.body": "a body"}),
        )
        with pytest.raises(CollectionRefused, match=r"no grant on: \['datasets\.snapcol_closed"):
            collect_part(
                io.StringIO(),
                release="rel-1",
                objects=_NoObjects(),
                datasets=datasets,
                presentation=presentation,
            )


def test_a_schema_the_role_cannot_use_stops_the_run_by_name(
    datasets,
    presentation,  # noqa: F811
):
    # The role keeps its grants on the tables.
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT current_user::text AS role")
        assert row is not None
        tx.execute("RESET ROLE")
        tx.execute(f'REVOKE USAGE ON SCHEMA presentation FROM PUBLIC, "{row["role"]}"')
        tx.execute(f'SET ROLE "{row["role"]}"')
    with pytest.raises(CollectionRefused, match=r"no grant on: \['presentation\."):
        collect_part(
            io.StringIO(),
            release="rel-1",
            objects=_NoObjects(),
            datasets=datasets,
            presentation=presentation,
        )


def test_a_row_policy_fails_the_read_and_hides_no_row(
    datasets,
    presentation,  # noqa: F811
):
    if not os.environ.get("DATASET_STORE_RUNTIME_DB_USER"):
        pytest.skip("a row policy does not bind the owner of its table")
    _alter("ALTER TABLE datasets.spec_alias ENABLE ROW LEVEL SECURITY")
    with pytest.raises(Exception) as failed:
        collect_part(
            io.StringIO(),
            release="rel-1",
            objects=_NoObjects(),
            datasets=datasets,
            presentation=presentation,
        )
    assert extract_sqlstate(failed.value) == "42501"


def test_bytes_are_searched_in_an_array_and_in_a_domain(
    datasets,
    presentation,  # noqa: F811
    monkeypatch,
):
    names = ("listed", "named", "named_list")
    _alter(
        "CREATE DOMAIN datasets.snapcol_bytes AS bytea",
        "CREATE TABLE datasets.snapcol_packed (listed bytea[], named datasets.snapcol_bytes, "
        "named_list datasets.snapcol_bytes[])",
        "INSERT INTO datasets.snapcol_packed SELECT ARRAY[b], b, ARRAY[b]::datasets.snapcol_bytes[]"
        f" FROM (SELECT '\\x00ff'::bytea || convert_to('{_ONLY_IN_TEXT}', 'UTF8') AS b) q",
        "GRANT SELECT ON datasets.snapcol_packed TO PUBLIC",
    )
    extra = {f"datasets.snapcol_packed.{name}": "bytes" for name in names}
    monkeypatch.setattr(identity_snapshot, "UNREAD", MappingProxyType({**UNREAD, **extra}))
    out = io.StringIO()
    trailer = collect_part(
        out, release="rel-1", objects=_NoObjects(), datasets=datasets, presentation=presentation
    )
    assert {name: trailer.text_ids[name].unextracted for name in extra} == dict.fromkeys(
        extra, (_ONLY_IN_TEXT,)
    )
