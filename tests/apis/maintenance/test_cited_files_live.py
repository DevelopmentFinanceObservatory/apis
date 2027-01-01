"""`admin check-cited-files` counts each file a version 1 link names by what the link gives."""

import json
from collections.abc import Mapping

import pytest

from dfo_apis.maintenance.cited_files import check_cited_files
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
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
def test_each_cited_file_is_counted_by_what_its_link_gives(store, capsys, broken):  # noqa: F811
    with store.transaction() as tx:
        _seed(tx, {1: "1", 2: "2", 3: "3", 4: "4"})
        tx.execute(
            "INSERT INTO datasets.export (export_id, subject_id, content_version, "
            "artifact_digest, bucket, object_name, body, recorded_at) "
            "VALUES ('exp_one', %s, %s, %s, 'example', 'one', '{}', now())",
            (_DATASET, _cv(1), _digest("1")),
        )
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

    assert check_cited_files(store=store, artifact_store=_Artifacts(failures)) == int(broken)

    *listed, summary = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {line["artifact_digest"]: line["result"] for line in listed} == (
        {_digest("3"): "missing", _digest("4"): "changed"} if broken else {}
    )
    counted = {name: summary[name] for name in ("files", "served", "withdrawn")}
    assert counted == {"files": 5, "served": 2 if broken else 4, "withdrawn": 1}
