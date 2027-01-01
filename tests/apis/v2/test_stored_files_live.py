"""Exact historical artefacts are authorised before they are signed."""

from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Grant
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads import stored_exports
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.v2.mount import RequestLine
from dfo_apis.v2.problems import install_problem_handlers
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.stored_files import STORED_EXPORT_PATH, STORED_FILE_PATH, stored_files_router
from tests.apis.datasets._snapshot_doubles import version_body
from tests.apis.stores.database.live_database import live_database  # noqa: F401
from tests.apis.stores.database.test_saved_frames_live import _put
from tests.apis.stores.database.test_v2_versions_live import (
    _DATASET,
    _OTHER,
    _cv,
    _dataset,
    pytestmark,  # noqa: F401
    store,  # noqa: F401
)
from tests.service_accounts import granting, service_headers

_VERSION = _cv(1)
_DIGEST = "sha256:" + "a" * 64
_OTHER_DIGEST = "sha256:" + "b" * 64
_URL = "https://storage.googleapis.com/example/exact.csv?signature=test"


class _Signer:
    def __init__(self):
        self.calls = []

    def signed_location_url(self, digest, **kwargs):
        self.calls.append((digest, kwargs))
        return _URL


def _client(store, signer):  # noqa: F811
    deps = SimpleNamespace(
        spec_reader=LiveSpecReader(store=store),
        artifact_store=signer,
        now=lambda: datetime.now(UTC),
        settings=DatasetsBuildSettings(),
        code_index=SimpleNamespace(enrichment_digest=None),
    )
    runtime = cast(
        DatasetsRuntime,
        SimpleNamespace(store=store, definition_deps=lambda: deps, request_scope=nullcontext),
    )
    principals = granting({"refresh": Grant.refresh, "publish": Grant.publish})
    app = FastAPI()
    install_problem_handlers(app)
    cell = RuntimeCell(runtime)
    app.add_middleware(RequestLine, runtime=cell)
    app.include_router(stored_files_router(cell, principals=lambda: principals))
    return TestClient(app, follow_redirects=False)


def _seed(tx):
    _dataset(tx)
    _dataset(tx, _OTHER)
    for subject in (_DATASET, _OTHER):
        tx.execute(
            "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) VALUES (%s, 1, %s)",
            (subject, {}),
        )
    for value in (_DIGEST, _OTHER_DIGEST):
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 7)",
            (value,),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name, stored_at) VALUES (%s, 'pinned', 'example', %s, now())",
            (value, value),
        )
    for subject, version, digest in [(_DATASET, _cv(1), _DIGEST), (_OTHER, _cv(2), _OTHER_DIGEST)]:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (subject, version, version_body(version)),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (subject, version, digest, {"format": "csv"}),
        )


def _path(dataset=_DATASET, version=_VERSION, digest=_DIGEST):
    return STORED_FILE_PATH.format(dataset_id=dataset, version_id=version, digest=digest)


def test_exact_file_auth_ownership_and_withdrawal(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
    client = _client(store, signer)
    assert client.get(_path()).status_code == 401
    assert client.get(_path(digest="bad")).status_code == 401
    assert client.get(_path(), headers=service_headers("publish")).status_code == 403
    assert client.get(_path(digest="bad"), headers=service_headers("publish")).status_code == 403
    headers = service_headers("refresh")
    result = client.get(_path(), headers=headers)
    assert result.status_code == 200, result.text
    assert result.json() == {"url": _URL}
    assert result.headers["cache-control"] == "no-store"
    assert "location" not in result.headers
    assert [call[0] for call in signer.calls] == [_DIGEST]
    assert signer.calls[0][1]["response_type"] == "text/csv"
    assert signer.calls[0][1]["response_disposition"].startswith("attachment;")
    for path in (
        _path(digest=_OTHER_DIGEST),
        _path(dataset=_OTHER),
        _path(version=_cv(2)),
        _path(digest="bad"),
    ):
        response = client.get(path, headers=headers)
        assert response.status_code == 404
        assert response.json()["code"] == "version_unknown"
    assert len(signer.calls) == 1
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_DATASET, _cv(1)),
        )
    revoked = client.get(_path(), headers=headers)
    assert (revoked.status_code, revoked.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1


def test_stored_download_prefers_the_bundle_and_checks_standing(store):  # noqa: F811
    signer = _Signer()
    bundle = "sha256:" + "c" * 64
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 7)",
            (bundle,),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) "
            "VALUES (%s, 'pinned', 'example', %s, now())",
            (bundle, bundle),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact "
            "(subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) "
            "VALUES (%s, %s, %s, 'bundle', %s, 'application/zip')",
            (_DATASET, _VERSION, bundle, {"format": "csv", "bundle": True}),
        )
    client = _client(store, signer)
    path = f"/internal/presentation/datasets/{_DATASET}/versions/{_VERSION}/download"
    assert client.get(path).status_code == 401
    assert client.get(path, headers=service_headers("publish")).status_code == 403
    headers = service_headers("refresh")
    response = client.get(path, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"url": _URL}
    assert response.headers["cache-control"] == "no-store"
    assert "location" not in response.headers
    assert [call[0] for call in signer.calls] == [bundle]
    unknown = client.get(path.replace(_VERSION, _cv(9)), headers=headers)
    assert (unknown.status_code, unknown.json()["code"]) == (404, "version_unknown")
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.identity_quarantine "
            "(id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (_DATASET, b"collision"),
        )
    quarantined = client.get(path, headers=headers)
    assert (quarantined.status_code, quarantined.json()["code"]) == (409, "identity_quarantined")
    assert [call[0] for call in signer.calls] == [bundle]
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.identity_quarantine WHERE subject_id = %s", (_DATASET,))
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_DATASET, _VERSION),
        )
    refused = client.get(path, headers=headers)
    assert (refused.status_code, refused.json()["code"]) == (410, "version_withdrawn")
    assert [call[0] for call in signer.calls] == [bundle]


def test_stored_download_uses_first_data_file_and_never_frame_or_statistics(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        for digest, key, rendering in [
            ("sha256:" + "0" * 64, "frame", {"format": "frame"}),
            ("sha256:" + "1" * 64, "stats", {"statistics": "series"}),
        ]:
            tx.execute(
                "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 7)",
                (digest,),
            )
            tx.execute(
                "INSERT INTO datasets.artifact_location "
                "(artifact_digest, tier, bucket, object_name, stored_at) "
                "VALUES (%s, 'pinned', 'example', %s, now())",
                (digest, digest),
            )
            tx.execute(
                "INSERT INTO datasets.version_artifact "
                "(subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) "
                "VALUES (%s, %s, %s, %s, %s, 'application/vnd.apache.parquet')",
                (_DATASET, _VERSION, digest, key, rendering),
            )
    client = _client(store, signer)
    path = f"/internal/presentation/datasets/{_DATASET}/versions/{_VERSION}/download"
    headers = service_headers("refresh")
    response = client.get(path, headers=headers)
    assert response.status_code == 200, response.text
    assert [call[0] for call in signer.calls] == [_DIGEST]
    with store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.version_artifact WHERE subject_id = %s "
            "AND content_version = %s AND artifact_digest = %s",
            (_DATASET, _VERSION, _DIGEST),
        )
    missing = client.get(path, headers=headers)
    assert (missing.status_code, missing.json()["code"]) == (404, "version_unknown")
    assert [call[0] for call in signer.calls] == [_DIGEST]


def test_mapped_v2_withdrawal_and_quarantine_never_sign(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(1), _DATASET, _cv(3), "rows_equal")
        )
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
            (_cv(3),),
        )
    client = _client(store, signer)
    result = client.get(_path(), headers=service_headers("refresh"))
    assert (result.status_code, result.json()["code"]) == (410, "version_withdrawn")
    assert signer.calls == []


def test_quarantine_and_expired_location_do_not_sign(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (_DATASET, b"bad"),
        )
    client = _client(store, signer)
    headers = service_headers("refresh")
    response = client.get(_path(), headers=headers)
    assert (response.status_code, response.json()["code"]) == (409, "identity_quarantined")
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.identity_quarantine WHERE subject_id = %s", (_DATASET,))
        tx.execute(
            "UPDATE datasets.artifact_location SET tier = 'working', stored_at = now() - interval '40 days' WHERE artifact_digest = %s",
            (_DIGEST,),
        )
    response = client.get(_path(), headers=headers)
    assert (response.status_code, response.json()["code"]) == (404, "version_unknown")
    assert signer.calls == []


def test_withdrawal_of_same_data_closes_the_legacy_artifact(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3)
        _put(tx, 4)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(1), _DATASET, _cv(3), "rows_equal")
        )
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
            (_cv(4),),
        )
    response = _client(store, signer).get(_path(), headers=service_headers("refresh"))
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert signer.calls == []


@pytest.mark.parametrize("withdrawn", [3, 4], ids=["direct", "same-data"])
def test_derived_file_respects_the_stored_recipe_and_withdrawn_inputs(store, withdrawn):  # noqa: F811
    signer = _Signer()
    ops = "ops_" + "c" * 32
    version = "ocv_" + "d" * 32
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, dataset=_OTHER)
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(3)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        recipe = {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(3)}}]}
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (ops, version, "rnf_" + "e" * 32, recipe),
        )
    client = _client(store, signer)
    headers = service_headers("refresh")
    path = _path(dataset=ops, version=version)
    response = client.get(path, headers=headers)
    assert response.status_code == 200, response.text
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (_OTHER, b"bad"),
        )
    quarantined = client.get(path, headers=headers)
    assert (quarantined.status_code, quarantined.json()["code"]) == (409, "identity_quarantined")
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.identity_quarantine WHERE subject_id = %s", (_OTHER,))
        if withdrawn == 4:
            _put(tx, 4)
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
            (_cv(withdrawn),),
        )
    response = client.get(path, headers=headers)
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1


def test_same_data_withdrawal_without_a_pinned_mapping_blocks_old_artifact(store):  # noqa: F811
    signer = _Signer()
    same = "sha256:" + "e" * 64
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "UPDATE datasets.version_record SET frame_sha256 = %s WHERE subject_id = %s AND content_version = %s",
            (same, _DATASET, _cv(1)),
        )
        _put(tx, 3, dataset=_OTHER, digest=same)
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
            (_cv(3),),
        )
    response = _client(store, signer).get(_path(), headers=service_headers("refresh"))
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert signer.calls == []


def test_read_runs_under_the_configured_runtime_role(store):  # noqa: F811
    import os

    from dfo_apis.stores.database.pool import ConnectionPool
    from dfo_apis.stores.database.store import LiveDatasetStore
    from tests.apis.stores.database.live_database import connect_live, connect_live_as

    with store.transaction() as tx:
        _seed(tx)
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=1)
    try:
        signer = _Signer()
        client = _client(LiveDatasetStore(connections=pool), signer)
        response = client.get(_path(), headers=service_headers("refresh"))
        assert response.status_code == 200, response.text
        assert response.json() == {"url": _URL}
    finally:
        pool.close_all()


def test_quarantined_mapped_identity_never_signs_the_original_file(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, dataset=_OTHER)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(1), _OTHER, _cv(3), "rows_equal")
        )
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (_OTHER, b"bad"),
        )
    response = _client(store, signer).get(_path(), headers=service_headers("refresh"))
    assert (response.status_code, response.json()["code"]) == (409, "identity_quarantined")
    assert signer.calls == []


def test_a_blocked_sibling_does_not_hide_a_sound_old_file(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 9, digest="sha256:" + "e" * 64)
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'test')",
            (_cv(9),),
        )
        tx.execute(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) VALUES (%s, %s, 'version_withdrawn', 'test')",
            (_DATASET, _cv(9)),
        )
    response = _client(store, signer).get(_path(), headers=service_headers("refresh"))
    assert response.status_code == 200, response.text
    assert response.json() == {"url": _URL}
    assert [call[0] for call in signer.calls] == [_DIGEST]


@pytest.mark.parametrize(
    "unsafe",
    [
        "https://storage.googleapis.com.attacker.test/file",
        "http://storage.googleapis.com/file",
        "https://user@storage.googleapis.com/file",
        "https://storage.googleapis.com/file#fragment",
        "https://storage.googleapis.com:bad/file",
        "https://storage.googleapis.com/file\nignored",
    ],
)
def test_untrusted_signed_location_is_never_returned(store, unsafe):  # noqa: F811
    with store.transaction() as tx:
        _seed(tx)

    class UnsafeSigner(_Signer):
        def signed_location_url(self, digest, **kwargs):
            super().signed_location_url(digest, **kwargs)
            return unsafe

    response = _client(store, UnsafeSigner()).get(_path(), headers=service_headers("refresh"))
    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")
    assert "url" not in response.json()


def test_bound_alias_serves_only_its_linked_artifact_and_honours_revocation(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            (_OTHER, _DATASET),
        )
    client = _client(store, signer)
    headers = service_headers("refresh")
    path = _path(dataset=_OTHER, version=_cv(1))
    response = client.get(path, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"url": _URL}
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_DATASET, _cv(1)),
        )
    response = client.get(path, headers=headers)
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1


def test_quarantined_known_ancestor_blocks_an_unmapped_old_file(store):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "UPDATE datasets.spec_definition SET definition = %s WHERE spec_id = %s",
            ({"identity": {"inputs": {"root": _OTHER}}}, _DATASET),
        )
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (_OTHER, b"bad"),
        )
    response = _client(store, signer).get(_path(), headers=service_headers("refresh"))
    assert (response.status_code, response.json()["code"]) == (409, "identity_quarantined")
    assert signer.calls == []


def test_derived_file_respects_transitive_v2_input_same_data_withdrawal(store):  # noqa: F811
    signer = _Signer()
    ops = "ops_" + "e" * 32
    version = "ocv_" + "f" * 32
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, dataset=_OTHER, digest="sha256:" + "1" * 64, inputs={"root": _cv(4)})
        _put(tx, 4, digest="sha256:" + "2" * 64)
        _put(tx, 5, dataset=_OTHER, digest="sha256:" + "2" * 64)
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(3)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        recipe = {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(3)}}]}
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (ops, version, "rnf_" + "b" * 32, recipe),
        )
    client = _client(store, signer)
    headers = service_headers("refresh")
    path = _path(dataset=ops, version=version)
    assert client.get(path, headers=headers).status_code == 200
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
            (_cv(5),),
        )
    response = client.get(path, headers=headers)
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1


def test_derived_file_with_unverifiable_v2_input_fails_closed(store):  # noqa: F811
    signer = _Signer()
    ops = "ops_" + "e" * 32
    version = "ocv_" + "f" * 32
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, dataset=_OTHER, inputs={"root": _cv(999)})
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(3)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        recipe = {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(3)}}]}
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (ops, version, "rnf_" + "b" * 32, recipe),
        )
    response = _client(store, signer).get(
        _path(dataset=ops, version=version), headers=service_headers("refresh")
    )
    assert (response.status_code, response.json()["code"]) == (404, "version_unknown")
    assert signer.calls == []


def test_derived_file_with_unknown_direct_root_is_not_signed(store):  # noqa: F811
    signer = _Signer()
    ops = "ops_" + "1" * 32
    version = "ocv_" + "2" * 32
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(999)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (
                ops,
                version,
                "rnf_" + "a" * 32,
                {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(999)}}]},
            ),
        )
    response = _client(store, signer).get(
        _path(dataset=ops, version=version), headers=service_headers("refresh")
    )
    assert (response.status_code, response.json()["code"]) == (404, "version_unknown")
    assert signer.calls == []


def test_derived_file_follows_pinned_root_to_its_v2_input_chain(store):  # noqa: F811
    signer = _Signer()
    ops = "ops_" + "3" * 32
    version = "ocv_" + "4" * 32
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, digest="sha256:" + "3" * 64, inputs={"root": _cv(4)})
        _put(tx, 4, dataset=_OTHER, digest="sha256:" + "4" * 64)
        _put(tx, 5, digest="sha256:" + "4" * 64)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OTHER, _cv(2), _DATASET, _cv(3), "rows_equal")
        )
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(2)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (
                ops,
                version,
                "rnf_" + "b" * 32,
                {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(2)}}]},
            ),
        )
    client = _client(store, signer)
    path = _path(dataset=ops, version=version)
    headers = service_headers("refresh")
    assert client.get(path, headers=headers).status_code == 200
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
            (_cv(5),),
        )
    response = client.get(path, headers=headers)
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1


def test_derived_file_resolves_rendering_alias_and_checks_its_base(store):  # noqa: F811
    from tests.apis.stores.database.test_saved_frames_live import _name_rendering

    signer = _Signer()
    ops = "ops_" + "7" * 32
    version = "ocv_" + "8" * 32
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, dataset=_OTHER)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(1), _OTHER, _cv(3), "rows_equal")
        )
        _name_rendering(tx, spec=_DATASET, name=9, base=1)
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(9)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (
                ops,
                version,
                "rnf_" + "c" * 32,
                {"roots": [{"dataset": {"spec_id": _DATASET, "content_version": _cv(9)}}]},
            ),
        )
    client = _client(store, signer)
    path = _path(dataset=ops, version=version)
    headers = service_headers("refresh")
    response = client.get(path, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"url": _URL}
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_DATASET, _cv(1)),
        )
    response = client.get(path, headers=headers)
    assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        ("wrong_origin", 404, "version_unknown"),
        ("changes_rows", 404, "version_unknown"),
        ("ambiguous", 404, "version_unknown"),
        ("alias_revoked", 410, "version_withdrawn"),
        ("mapped_withdrawn", 410, "version_withdrawn"),
    ],
)
def test_rendering_alias_roots_fail_closed_on_invalid_or_withdrawn_inputs(
    store,  # noqa: F811
    fault,
    status,
    code,
):
    from tests.apis.stores.database.test_saved_frames_live import _name_rendering

    signer = _Signer()
    ops = "ops_" + "7" * 32
    version = "ocv_" + "8" * 32
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, dataset=_OTHER)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(1), _OTHER, _cv(3), "rows_equal")
        )
        _name_rendering(
            tx,
            spec=_DATASET,
            name=9,
            base=1,
            rendering={"without_party_totals": True} if fault == "changes_rows" else None,
        )
        if fault == "ambiguous":
            _put(tx, 4)
            assert pinned_map.insert_pinned_mapping(
                tx, pinned_map.PinnedMapping(_DATASET, _cv(9), _DATASET, _cv(4), "rows_equal")
            )
        if fault == "alias_revoked":
            tx.execute(
                "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
                (_DATASET, _cv(9), version_body(_cv(9))),
            )
            tx.execute(
                "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
                (_DATASET, _cv(9)),
            )
        if fault == "mapped_withdrawn":
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
                (_cv(3),),
            )
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (ops, version, {"input_content_versions": [_cv(9)]}),
        )
        tx.execute(
            "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'csv', %s, 'text/csv')",
            (ops, version, _DIGEST, {"format": "csv"}),
        )
        root = _OTHER if fault == "wrong_origin" else _DATASET
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (
                ops,
                version,
                "rnf_" + "c" * 32,
                {"roots": [{"dataset": {"spec_id": root, "content_version": _cv(9)}}]},
            ),
        )
    response = _client(store, signer).get(
        _path(dataset=ops, version=version), headers=service_headers("refresh")
    )
    assert (response.status_code, response.json()["code"]) == (status, code)
    assert signer.calls == []


def test_local_media_links_need_the_configured_emulator(store, monkeypatch):  # noqa: F811
    with store.transaction() as tx:
        _seed(tx)
    base = "http://127.0.0.1:58083"
    from dfo_apis.stores.artifacts.signing import emulator_media_path

    url = base + emulator_media_path(bucket="example", object_name=_DIGEST)
    client = _client(store, _Signer())
    headers = service_headers("refresh")
    monkeypatch.setattr(__name__ + "._URL", url)
    assert client.get(_path(), headers=headers).status_code == 503
    monkeypatch.setenv("DFO_LOCAL_STACK", "1")
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", "http://localhost:58084")
    monkeypatch.setenv("STORAGE_EMULATOR_LINK_BASE", base)
    local = client.get(_path(), headers=headers)
    assert local.status_code == 200 and local.json() == {"url": url}
    monkeypatch.setattr(__name__ + "._URL", base + "/api/search")
    assert client.get(_path(), headers=headers).status_code == 503


@pytest.mark.parametrize("cause", ["direct", "mapped", "independent", "prior"])
def test_a_replaced_saved_file_names_the_readable_successor(store, cause):  # noqa: F811
    signer = _Signer()
    with store.transaction() as tx:
        _seed(tx)
        _put(tx, 3, digest="sha256:" + "c" * 64)
        _put(tx, 4, digest="sha256:" + "d" * 64)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _VERSION, _DATASET, _cv(3), "rows_equal")
        )
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
            "VALUES (%s, 'test', 'replaced', %s)",
            (_cv(3), _cv(4)),
        )
        if cause != "direct":
            # A replacement closes its pinned legacy pair in the same transaction.
            assert pinned_map.revoke_pairs(tx, [(_DATASET, _VERSION, "replaced")])
            tx.execute(
                "INSERT INTO datasets.takedown_cause (closed, root, why, set_by, set_at) "
                "VALUES (%s, %s, 'rows', 'test', now() - %s * interval '1 day')",
                (f"{_DATASET}@{_VERSION}", _cv(3), int(cause == "prior")),
            )
            if cause == "independent":
                tx.execute(
                    "INSERT INTO datasets.takedown_cause (closed, root, why, set_by) "
                    "VALUES (%s, %s, 'made_from', 'test')",
                    (f"{_DATASET}@{_VERSION}", _cv(8)),
                )
    response = _client(store, signer).get(_path(), headers=service_headers("refresh"))
    if cause in {"independent", "prior"}:
        assert (response.status_code, response.json()["code"]) == (410, "version_withdrawn")
        assert "next" not in response.json()
        assert signer.calls == []
        return
    assert (response.status_code, response.json()["code"]) == (410, "version_replaced")
    assert response.json()["next"] == [
        {"method": "GET", "href": f"/v2/datasets/{_DATASET}/versions/{_cv(4)}"}
    ]
    assert signer.calls == []


def _link(tx, digit, key, rendering, *, tier="pinned", subject=_DATASET, version=_VERSION):
    digest = "sha256:" + digit * 64
    tx.execute(
        "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 7)",
        (digest,),
    )
    tx.execute(
        "INSERT INTO datasets.artifact_location "
        "(artifact_digest, tier, bucket, object_name, stored_at) "
        "VALUES (%s, %s, 'example', %s, now())",
        (digest, tier, digest),
    )
    tx.execute(
        "INSERT INTO datasets.version_artifact "
        "(subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) "
        "VALUES (%s, %s, %s, %s, %s, 'application/vnd.apache.parquet')",
        (subject, version, digest, key, rendering),
    )
    return digest


def test_a_file_address_gets_the_stored_file_of_its_format(store):  # noqa: F811
    signer = _Signer()
    bare = {"format": "parquet", "bundle": False, "layout": 5}
    with store.transaction() as tx:
        _seed(tx)
        _link(tx, "1", "columns", {**bare, "columns": ["value"]})
        _link(tx, "2", "working", bare, tier="working")
        pinned = _link(tx, "3", "pinned", bare)
        frame = _link(tx, "4", "layout", {**bare, "layout": "frame"})
    client = _client(store, signer)
    path = f"/internal/presentation/datasets/{_DATASET}/versions/{_VERSION}/download"
    headers = service_headers("refresh")
    for query, expected in [
        ("format=parquet&bundle=false", pinned),
        ("format=parquet&bundle=false&layout=frame", frame),
        ("format=csv&bundle=false", _DIGEST),
    ]:
        response = client.get(f"{path}?{query}", headers=headers)
        assert response.status_code == 200, response.text
        assert signer.calls[-1][0] == expected
    for query in ["format=parquet", "format=xlsx&bundle=false"]:
        missing = client.get(f"{path}?{query}", headers=headers)
        assert (missing.status_code, missing.json()["code"]) == (404, "version_unknown")


def test_an_export_answers_its_file_until_its_version_is_withdrawn(store, monkeypatch):  # noqa: F811
    signer = _Signer()
    export = "exp_" + "e" * 32
    body = {
        "frame": {"spec_id": _DATASET, "content_version": _VERSION},
        "licences": [{"source": "open", "label": "Open"}],
        "media_type": "text/csv",
        "file_name": "aid.csv",
    }
    with store.transaction() as tx:
        _seed(tx)
        tx.execute(
            "INSERT INTO datasets.export (export_id, subject_id, content_version, "
            "artifact_digest, bucket, object_name, body, recorded_at) "
            "VALUES (%s, %s, %s, %s, 'example', 'exports/aid', %s, now())",
            (export, _DATASET, _VERSION, _DIGEST, body),
        )
    client = _client(store, signer)
    path = STORED_EXPORT_PATH.format(export_id=export)
    headers = service_headers("refresh")
    assert client.get(path).status_code == 401
    response = client.get(path, headers=headers)
    assert (response.status_code, response.json()) == (200, {"url": _URL})
    assert signer.calls[0][1]["object_name"] == "exports/aid"
    assert "aid.csv" in signer.calls[0][1]["response_disposition"]
    unknown = client.get(path.replace("e" * 32, "f" * 32), headers=headers)
    assert (unknown.status_code, unknown.json()["code"]) == (404, "version_unknown")
    with monkeypatch.context() as patched:
        patched.setattr(stored_exports, "restricted_sources", lambda: {"open": "closed since"})
        refused = client.get(path, headers=headers)
    assert (refused.status_code, refused.json()["code"]) == (403, "licence_not_redistributable")
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_DATASET, _VERSION),
        )
    gone = client.get(path, headers=headers)
    assert (gone.status_code, gone.json()["code"]) == (410, "version_withdrawn")
    assert len(signer.calls) == 1
