"""`admin check-cited-files` counts each file a version 1 link names by what the link gives."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.serving.reads import stored_exports
from dfo_apis.maintenance.cited_files import check_cited_files
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import ArtifactLocation
from dfo_apis.stores.artifacts.store import Tier
from tests.apis.datasets._snapshot_doubles import version_body
from tests.apis.stores.database.live_database import live_database  # noqa: F401
from tests.apis.stores.database.test_v2_versions_live import (
    _DATASET,
    _cv,
    _dataset,
    pytestmark,  # noqa: F401
    store,  # noqa: F401
)


class _Artifacts:
    def __init__(self, failures: Mapping[str, Exception]) -> None:
        self.failures = failures

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        assert tier is Tier.pinned
        if artifact_digest in self.failures:
            raise self.failures[artifact_digest]
        return b""

    def location(self, digest: str, *, tier: Tier) -> ArtifactLocation:
        return ArtifactLocation(
            bucket="example",
            object_name=digest,
            stored_at=datetime(2026, 1, 1, tzinfo=UTC),
            renewal=0,
        )


def _export(tx, name: str, *, object_name: str, body: Mapping[str, object]) -> None:
    tx.execute(
        "INSERT INTO datasets.export (export_id, subject_id, content_version, artifact_digest, "
        "bucket, object_name, body, recorded_at) "
        "VALUES (%s, %s, %s, %s, 'example', %s, %s, now())",
        (name, _DATASET, _cv(1), _digest("1"), object_name, body),
    )


def _digest(digit: str) -> str:
    return "sha256:" + digit * 64


def _seed(tx, files: Mapping[int, str]) -> None:
    _dataset(tx)
    for version, digit in files.items():
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 7)",
            (_digest(digit),),
        )
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, now())",
            (_DATASET, _cv(version), version_body(_cv(version))),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) VALUES ('reader', %s, %s, %s, 'pin', now())",
            (_digest(digit), _DATASET, _cv(version)),
        )


@pytest.mark.parametrize("broken", [True, False])
def test_each_cited_file_is_counted_by_what_its_link_gives(store, capsys, monkeypatch, broken):  # noqa: F811
    with store.transaction() as tx:
        _seed(tx, {1: "1", 2: "2", 3: "3", 4: "4"})
        body = {
            "frame": {"spec_id": "ops_" + "1" * 32},
            "licences": [{"source": "open"}],
            "media_type": "text/csv",
            "file_name": "aid.csv",
        }
        _export(tx, "exp_open", object_name=_digest("1"), body=body)
        closed = {**body, "licences": [{"source": "closed"}]}
        _export(tx, "exp_closed", object_name=_digest("1"), body=closed)
        if broken:
            _export(tx, "exp_moved", object_name="elsewhere", body=body)
            _export(tx, "exp_unreadable", object_name=_digest("1"), body={})
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
            "revoked_at) VALUES (%s, %s, 'removed', now())",
            (_DATASET, _cv(2)),
        )
    named = {"digest": "", "tier": Tier.pinned}
    gone = ArtifactNotFoundError(**named)
    other = ArtifactIntegrityError(**named, computed_digest="")
    failures = {_digest("2"): gone}
    if broken:
        failures |= {_digest("3"): gone, _digest("4"): other}

    monkeypatch.setattr(stored_exports, "restricted_sources", lambda: {"closed": "its licence"})

    assert check_cited_files(store=store, artifact_store=_Artifacts(failures)) == int(broken)

    *listed, summary = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    found = {line.get("export_id") or line["artifact_digest"]: line["result"] for line in listed}
    assert found == (
        {
            _digest("3"): "missing",
            _digest("4"): "changed",
            "exp_moved": "missing",
            "exp_unreadable": "unknown",
        }
        if broken
        else {}
    )
    counted = [summary[name] for name in ("files", "served", "withdrawn", "restricted")]
    assert counted == ([8, 2, 1, 1] if broken else [6, 4, 1, 1])
