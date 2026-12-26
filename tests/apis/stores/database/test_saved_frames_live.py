"""Exact saved-frame resolution against the migrated database."""

from datetime import UTC, datetime

import pytest

from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.saved_frames import resolve_saved_frame
from tests.apis.stores.database.live_database import live_database  # noqa: F401
from tests.apis.stores.database.test_v2_versions_live import (
    _DATASET,
    _OTHER,
    _cv,
    _dataset,
    _version,
    pytestmark,  # noqa: F401
    store,  # noqa: F401
)
from tests.apis.v2.support import facts_of

_NOW = datetime(2026, 12, 1, tzinfo=UTC)
_OLD = "spec_" + "a" * 32
_OPS = "ops_" + "a" * 32
_OCV = "ocv_" + "a" * 32
_DIGEST = "sha256:" + "a" * 64


def _put(tx, n, *, dataset=_DATASET, digest=_DIGEST, **kwargs):
    value = _version(n, read_at=_NOW, dataset_id=dataset, expires_at=None, **kwargs)
    from dataclasses import replace

    assert v2.insert_version(tx, replace(value, facts=facts_of(rows_sha256=digest)))


def _resolve(tx, dataset, version):
    saved = resolve_saved_frame(tx, dataset_id=dataset, version_id=version)
    return (saved.dataset, saved.version) if saved else None


def test_exact_and_pinned_pairs_never_follow_latest(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1)
        _put(tx, 2, digest="sha256:" + "b" * 64)
        assert _resolve(tx, _DATASET, _cv(1)) == (_DATASET, _cv(1))
        assert _resolve(tx, _DATASET, _cv(9)) is None
        assert _resolve(tx, _DATASET, "latest") is None
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD, _cv(3), _DATASET, _cv(1), "rows_equal")
        )
        assert _resolve(tx, _OLD, _cv(3)) == (_DATASET, _cv(1))


@pytest.mark.parametrize("reason", ["withdrawn", "quarantined", "blocked", "equal_withdrawn"])
def test_unsafe_versions_are_not_returned(store, reason):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1)
        if reason == "withdrawn":
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'test')",
                (_cv(1),),
            )
        elif reason == "quarantined":
            tx.execute(
                "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
                (_DATASET, b"bad"),
            )
        elif reason == "blocked":
            tx.execute(
                "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) VALUES (%s, %s, 'version_withdrawn', 'test')",
                (_DATASET, _cv(1)),
            )
        else:
            _dataset(tx, _OTHER)
            _put(tx, 2, dataset=_OTHER)
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'test')",
                (_cv(2),),
            )
        assert _resolve(tx, _DATASET, _cv(1)) is None


def test_ops_requires_recipe_proof_mapping_and_exact_rows(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1, dataset=_OTHER, digest="sha256:" + "b" * 64)
        _put(tx, 2, inputs={"root": _cv(1)})
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at, frame_sha256) VALUES (%s, 'spec', %s, 1, '{}', now(), %s)",
            (_OPS, _OCV, _DIGEST),
        )
        assert _resolve(tx, _OPS, _OCV) is None
        recipe = {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(1)}}]}
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (_OPS, _OCV, "rnf_" + "a" * 32, recipe),
        )
        tx.execute(
            "INSERT INTO datasets.ops_proof (normal_form_hash, dataset_id, release, out_digest, input_versions) VALUES (%s, %s, %s, %s, %s)",
            ("rnf_" + "a" * 32, _DATASET, "rel-20261201-001", "out_" + "a" * 32, {"root": _cv(1)}),
        )
        assert _resolve(tx, _OPS, _OCV) is None
        tx.execute(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) VALUES (%s, %s, 'ops', 'rows_equal')",
            (_OPS, _DATASET),
        )
        assert _resolve(tx, _OPS, _OCV) == (_DATASET, _cv(2))
        _put(tx, 3, inputs={"root": _cv(1)})
        assert _resolve(tx, _OPS, _OCV) is None


@pytest.mark.parametrize("fault", ["digest", "inputs", "release", "withdrawn_root", "revoked_old"])
def test_ops_refuses_unmatched_proof_or_withdrawal(store, fault):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1, dataset=_OTHER, digest="sha256:" + "b" * 64)
        _put(tx, 2, inputs={"root": _cv(1)})
        digest = "sha256:" + "c" * 64 if fault == "digest" else _DIGEST
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, frame_sha256) "
            "VALUES (%s, 'spec', %s, 1, '{}', now(), %s)",
            (_OPS, _OCV, digest),
        )
        recipe = {"roots": [{"dataset": {"spec_id": _OTHER, "content_version": _cv(1)}}]}
        normal = "rnf_" + "a" * 32
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, 'replay', %s, now())",
            (_OPS, _OCV, normal, recipe),
        )
        tx.execute(
            "INSERT INTO datasets.ops_proof (normal_form_hash, dataset_id, release, out_digest, "
            "input_versions) VALUES (%s, %s, %s, %s, %s)",
            (
                normal,
                _DATASET,
                "other" if fault == "release" else "rel-20261201-001",
                "out_" + "a" * 32,
                {"root": _cv(9 if fault == "inputs" else 1)},
            ),
        )
        tx.execute(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'ops', 'rows_equal')",
            (_OPS, _DATASET),
        )
        if fault == "withdrawn_root":
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
                "VALUES (%s, 'test', 'test')",
                (_cv(1),),
            )
        if fault == "revoked_old":
            tx.execute(
                "INSERT INTO datasets.version_revocation "
                "(subject_id, content_version, reason, revoked_at) "
                "VALUES (%s, %s, 'test', now())",
                (_OPS, _OCV),
            )
        assert _resolve(tx, _OPS, _OCV) is None


def test_withdrawn_input_is_not_returned(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1, dataset=_OTHER, digest="sha256:" + "b" * 64)
        _put(tx, 2, inputs={"root": _cv(1)})
        assert _resolve(tx, _DATASET, _cv(2)) == (_DATASET, _cv(2))
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'test')",
            (_cv(1),),
        )
        assert _resolve(tx, _DATASET, _cv(2)) is None


def test_conflicting_pinned_and_canonical_pair_is_ambiguous(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1)
        _put(tx, 2, dataset=_OTHER)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(1), _OTHER, _cv(2), "rows_equal")
        )
        assert _resolve(tx, _DATASET, _cv(1)) is None


def test_missing_input_cannot_establish_safe_closure(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 2, inputs={"root": _cv(9)})
        assert _resolve(tx, _DATASET, _cv(2)) is None
