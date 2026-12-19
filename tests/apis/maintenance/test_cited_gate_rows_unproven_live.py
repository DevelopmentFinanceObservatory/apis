"""A pin whose pinned canonical frame has the bytes of its digest but rows that mint another
`cv_` than the pin's, over a migrated Postgres clone: the cited-frame gate fails it as
`rows_unproven`, the backfill finds no copy that proves it whether a pin or a live reference cites
it, and `migrate-pins` skips the pin the same way. Pins are made as `test_pin_migration_live` makes them."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.maintenance.cited_gate import GateClass
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.maintenance.test_cited_frames_live import _backfill, _done
from tests.apis.maintenance.test_cited_gate_live import _classes, _gate
from tests.apis.maintenance.test_pin_migration_live import (  # noqa: F401 (pytestmark)
    _COMPONENT,
    _OLD,
    _counts,
    _migrate,
    _other_dataset,
    _record_v1,
    pytestmark,
)
from tests.apis.stores.database.live_database import (
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _Rig, _rig, _sql

_UNMINTED = "cv_" + "8" * 32
"""A pin's `cv_` that the rows of the rig's build do not mint."""


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    runtime = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(runtime) if runtime else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _pin_unproven(store: LiveDatasetStore, rig: _Rig, *, pin: bool = True) -> None:
    """Record, as v1 does, `_OLD@_UNMINTED` over the canonical frame of the rig's first build,
    with its object in the pinned bucket under its digest and `_OLD` mapped, and with `pin` a
    component's `presentation_draft` reference to it."""
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    with store.transaction() as tx:
        version = v2.get_version(tx, response.json()["id"])
    assert version is not None
    digest = _record_v1(store, rig, version, subject_id=_OLD, content_version=_UNMINTED)
    if pin:
        _sql(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) VALUES (%s, %s, %s, %s, %s, now())",
            f"presentation:{_COMPONENT}",
            digest,
            _OLD,
            _UNMINTED,
            "presentation_draft",
        )
    target = _other_dataset(rig)
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=_OLD, new_id=target, kind="spec_v1", support="single")
        )


@pytest.mark.parametrize("cited_by", ["pin", "reference"])
def test_a_pinned_frame_whose_rows_mint_another_cv_fails_as_rows_unproven(
    store, tmp_path: Path, cited_by
):
    """A pin's pair goes to the keep from `ai`'s copy, which `ai` lacks (`objects_missing`), and
    a pair only a live reference cites goes to the import, which refuses the pinned frame
    (`rows_unproven`)."""
    rig = _rig(store, tmp_path)
    _pin_unproven(store, rig, pin=cited_by == "pin")
    references = [(_OLD, _UNMINTED)] if cited_by == "reference" else []

    gate = _gate(store, rig, references=references)

    assert _classes(gate) == {"rows_unproven": 1}
    ((failing,),) = [gate.failing]
    assert failing.gate_class is GateClass.ROWS_UNPROVEN
    assert "mints" in failing.detail and _UNMINTED not in failing.detail.split("mints")[1]
    assert gate.passes is False
    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"), inventory=references)
    refused = "objects_missing" if cited_by == "pin" else "rows_unproven"
    assert _done(backfill) == [(refused, "rows_unproven")]
    if cited_by == "pin":
        assert _counts(_migrate(store, rig)) == {"rows_unproven": 1}
