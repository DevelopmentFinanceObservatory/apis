"""Exact saved-frame resolution against the migrated database."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.saved_frames import SavedFrame, SavedFrameRefusal, resolve_saved_frame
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
    value = _version(n, read_at=_NOW, dataset_id=dataset, **{"expires_at": None, **kwargs})

    assert v2.insert_version(tx, replace(value, facts=facts_of(rows_sha256=digest)))


def _resolve(tx, dataset, version):
    saved = resolve_saved_frame(tx, dataset_id=dataset, version_id=version)
    if isinstance(saved, SavedFrame):
        return saved.dataset, saved.version
    return saved.code if isinstance(saved, SavedFrameRefusal) else None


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


def _name_rendering(tx, *, spec=_OLD, name=9, base=3, rendering=None):
    tx.execute(
        "INSERT INTO datasets.rendering_name "
        "(spec_id, frame_version, content_version, rendering, created_at) "
        "VALUES (%s, %s, %s, %s, now())",
        (
            spec,
            _cv(name),
            _cv(base),
            {"columns": ["observationAbout_type"]} if rendering is None else rendering,
        ),
    )


def test_a_rendered_frame_resolves_only_through_its_exact_saved_name(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1)
        _put(tx, 2, digest="sha256:" + "b" * 64)
        _put(tx, 4, dataset=_OTHER)
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_cv(2), _DATASET),
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD, _cv(3), _DATASET, _cv(1), "rows_equal")
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OTHER, _cv(3), _OTHER, _cv(4), "rows_equal")
        )
        _name_rendering(tx)
        assert _resolve(tx, _OLD, _cv(9)) == (_DATASET, _cv(1))
        assert _resolve(tx, _OTHER, _cv(9)) is None
        assert _resolve(tx, _OLD, _cv(8)) is None


@pytest.mark.parametrize("collision", ["canonical", "pinned", "unmapped", "changes_rows"])
def test_rendering_collision_does_not_choose_a_version(store, collision):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1)
        _put(tx, 2, dataset=_OTHER)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_DATASET, _cv(3), _OTHER, _cv(2), "rows_equal")
        )
        if collision == "pinned":
            assert pinned_map.insert_pinned_mapping(
                tx, pinned_map.PinnedMapping(_DATASET, _cv(9), _DATASET, _cv(1), "rows_equal")
            )
        _name_rendering(
            tx,
            spec=_DATASET,
            name=1 if collision in {"canonical", "unmapped"} else 9,
            base=5 if collision == "unmapped" else 3,
            rendering={"without_party_totals": True} if collision == "changes_rows" else None,
        )
        assert (
            _resolve(tx, _DATASET, _cv(1 if collision in {"canonical", "unmapped"} else 9)) is None
        )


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
            _put(tx, 2, digest="sha256:" + "b" * 64)
            tx.execute(
                "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) VALUES (%s, %s, 'version_withdrawn', 'test')",
                (_DATASET, _cv(2)),
            )
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'test')",
                (_cv(2),),
            )
        else:
            _dataset(tx, _OTHER)
            _put(tx, 2, dataset=_OTHER)
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'test')",
                (_cv(2),),
            )
        assert _resolve(tx, _DATASET, _cv(1)) == (
            (_DATASET, _cv(1))
            if reason == "blocked"
            else "identity_quarantined"
            if reason == "quarantined"
            else "version_withdrawn"
        )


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
        _put(tx, 4, digest="sha256:" + "e" * 64)
        tx.execute("SAVEPOINT replacement_control")
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
            "VALUES (%s, 'test', 'replaced', %s)",
            (_cv(2), _cv(4)),
        )
        assert _resolve(tx, _OPS, _OCV) == "version_replaced"
        tx.execute("ROLLBACK TO SAVEPOINT replacement_control")
        # Versions of the same rows and inputs: one that lasts is taken before one that expires.
        _put(tx, 3, inputs={"root": _cv(1)}, expires_at=datetime.now(UTC) + timedelta(days=1))
        assert _resolve(tx, _OPS, _OCV) == (_DATASET, _cv(2))
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = CASE id WHEN %s THEN NULL "
            "ELSE now() + interval '1 day' END WHERE id = ANY(%s)",
            (_cv(3), [_cv(2), _cv(3)]),
        )
        assert _resolve(tx, _OPS, _OCV) == (_DATASET, _cv(3))


@pytest.mark.parametrize(
    "fault", ["digest", "inputs", "withdrawn_root", "revoked_old", "quarantined_root"]
)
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
        source = _OLD if fault == "quarantined_root" else _OTHER
        recipe = {"roots": [{"dataset": {"spec_id": source, "content_version": _cv(1)}}]}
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
                # The version was first built under an earlier release than the proof.
                "rel-20261202-001",
                "out_" + "a" * 32,
                {"root": _cv(9 if fault == "inputs" else 1)},
            ),
        )
        tx.execute(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'ops', 'rows_equal')",
            (_OPS, _DATASET),
        )
        if fault == "quarantined_root":
            assert _resolve(tx, _OPS, _OCV) == (_DATASET, _cv(2))
            tx.execute(
                "INSERT INTO datasets.identity_quarantine "
                "(id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
                (source, b"collision"),
            )
            assert _resolve(tx, _OPS, _OCV) == "identity_quarantined"
            return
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
        assert _resolve(tx, _OPS, _OCV) == (
            "version_withdrawn" if fault in {"withdrawn_root", "revoked_old"} else None
        )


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
        assert _resolve(tx, _DATASET, _cv(2)) == "version_withdrawn"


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


@pytest.mark.parametrize("revoked", [3, 9], ids=["underlying-version", "rendered-pair"])
def test_rendering_honours_the_revocation_of_either_original_pair(store, revoked):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1)
        _name_rendering(tx)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD, _cv(3), _DATASET, _cv(1), "rows_equal")
        )
        assert _resolve(tx, _OLD, _cv(9)) == (_DATASET, _cv(1))
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) "
            "VALUES (%s, 'spec', %s, 1, '{}', now())",
            (_OLD, _cv(revoked)),
        )
        assert pinned_map.revoke_pairs(tx, [(_OLD, _cv(revoked), "test")])
        assert _resolve(tx, _OLD, _cv(9)) == "version_withdrawn"
        assert _resolve(tx, _DATASET, _cv(1)) == (
            "version_withdrawn" if revoked == 3 else (_DATASET, _cv(1))
        )


@pytest.mark.parametrize("ancestor", [False, True], ids=["root", "ancestor"])
def test_expiry_only_refuses_the_saved_root(store, ancestor):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1, dataset=_OTHER, expires_at=v2.database_now(tx) - timedelta(seconds=1))
        _put(tx, 2, inputs={"root": _cv(1)})
        assert _resolve(tx, _OTHER, _cv(1)) == "version_expired"
        saved = resolve_saved_frame(
            tx, dataset_id=_DATASET if ancestor else _OTHER, version_id=_cv(2 if ancestor else 1)
        )
        if ancestor:
            assert saved == SavedFrame(_DATASET, _cv(2), frozenset({_cv(1), _cv(2)}))
        else:
            assert saved == SavedFrameRefusal("version_expired", (_OTHER, _cv(1)))


@pytest.mark.parametrize("rendered", [False, True])
@pytest.mark.parametrize("fault", ["none", "missing", "ambiguous", "revoked", "quarantined"])
def test_posted_spec_resolves_exact_served_alias(store, rendered, fault):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx, _OLD)
        _dataset(tx, _OTHER)
        _dataset(tx, _DATASET)
        _put(tx, 1)
        tx.execute(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            (_OLD, _OTHER),
        )
        if fault != "missing":
            assert pinned_map.insert_pinned_mapping(
                tx, pinned_map.PinnedMapping(_OTHER, _cv(3), _DATASET, _cv(1), "rows_equal")
            )
        if rendered:
            _name_rendering(tx, spec=_OTHER, name=9, base=3)
        if fault == "ambiguous":
            _put(tx, 2, dataset=_OTHER)
            assert pinned_map.insert_pinned_mapping(
                tx,
                pinned_map.PinnedMapping(
                    _OLD, _cv(9 if rendered else 3), _OTHER, _cv(2), "rows_equal"
                ),
            )
        if fault == "revoked":
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'removed')",
                (_cv(1),),
            )
        if fault == "quarantined":
            tx.execute(
                "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
                (_OTHER, b"bad"),
            )
        expected = {
            "none": (_DATASET, _cv(1)),
            "missing": None,
            "ambiguous": None,
            "revoked": "version_withdrawn",
            "quarantined": "identity_quarantined",
        }[fault]
        assert _resolve(tx, _OLD, _cv(9 if rendered else 3)) == expected


@pytest.mark.parametrize("revoked", [3, 9], ids=["served-base", "served-rendering"])
def test_posted_alias_honours_revocation_under_served_id(store, revoked):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx, _OLD)
        _dataset(tx, _OTHER)
        _dataset(tx, _DATASET)
        _put(tx, 1)
        tx.execute(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            (_OLD, _OTHER),
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OTHER, _cv(3), _DATASET, _cv(1), "rows_equal")
        )
        _name_rendering(tx, spec=_OTHER, name=9, base=3)
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, '{}', now())",
            (_OTHER, _cv(revoked)),
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_OTHER, _cv(revoked)),
        )
        assert _resolve(tx, _OLD, _cv(9)) == "version_withdrawn"


@pytest.mark.parametrize("revoked", [3, 9], ids=["served-base", "served-rendering"])
def test_replacement_does_not_hide_an_alias_revocation(store, revoked):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx, _OLD)
        _dataset(tx, _OTHER)
        _dataset(tx, _DATASET)
        _put(tx, 1)
        _put(tx, 2, digest="sha256:" + "b" * 64)
        tx.execute(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            (_OLD, _OTHER),
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OTHER, _cv(3), _DATASET, _cv(1), "rows_equal")
        )
        _name_rendering(tx, spec=_OTHER, name=9, base=3)
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
            "VALUES (%s, 'test', 'replaced', %s)",
            (_cv(1), _cv(2)),
        )
        assert _resolve(tx, _OLD, _cv(9)) == "version_replaced"
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) "
            "VALUES (%s, 'spec', %s, 1, '{}', now())",
            (_OTHER, _cv(revoked)),
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'removed', now())",
            (_OTHER, _cv(revoked)),
        )
        assert _resolve(tx, _OLD, _cv(9)) == "version_withdrawn"
