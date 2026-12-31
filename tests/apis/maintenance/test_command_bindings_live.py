"""Every `datasets-maintenance` command starts with no graph release and no origin catalogue
bound, as the maintenance job starts it, and binds what it reads in the run given here.

The suite's other tests run under a bound release (`tests/conftest.py`), which hides a command
that binds none. Here each command of `COMMANDS` runs in an empty context, over migrated
Postgres databases holding one live pin and one version that no pin holds and a conversation
cites, with `ai`'s copy of each frame. The release and the catalogue are the process services,
reading published builds. The storage and Cloud Tasks clients are doubles, and the graph and SDMX
addresses refuse connections.

The test proves less than its table's length suggests. A command marked `idle` finds no row, so a
read it makes for each row is never tried. And only a read that raises `ReleaseNotBound` or
`CatalogueNotBound` is seen: `bound_release_or_none`, `current_build_id` and
`current_source_scope` answer a fallback when nothing is bound and raise nothing, so a command
that uses one of them unbound passes.
"""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
from google.cloud import storage, tasks_v2

from dfo_apis.datasets.analysis.builds.ops_proof import PROOF_CHECKS
from dfo_apis.maintenance import cli
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, bound_catalogue
from dfo_data_tools.indexes.binding.release import ReleaseNotBound
from dfo_data_tools.indexes.origin_catalogue.serving import service as catalogue_service
from dfo_data_tools.release.serving import service as release_service
from tests.apis.maintenance.test_cited_frames_live import _ai_copy
from tests.apis.maintenance.test_maintenance import job_env  # noqa: F401 (fixture)
from tests.apis.maintenance.test_pin_migration_live import _OLD, _PRINCIPAL, _other_dataset, _pin
from tests.apis.maintenance.test_warning_backfill import _OUT, _row, _warning
from tests.apis.maintenance.test_warning_backfill_live import _insert
from tests.apis.presentation.components.test_component_write_crash_live import (
    presentation,  # noqa: F401 (fixture)
)
from tests.apis.stores.artifacts.conftest import FakeGCSClient
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
    live_params,
)
from tests.apis.v2.test_versions_live import _rig
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

# The old id a conversation alone cites, and one that names no dataset.
_UNPINNED = "spec_" + "3" * 32
_COMMIT = "a" * 40
_OPS = "ops_" + "1" * 32
_EXPORT = "exports/conversation-frames/v1/export.jsonl"
_CITED = f"--ai-bucket ai --conversation-export {_EXPORT} --sha256 {{export_sha256}}"
_REHEARSED = "--bucket working --snapshot snapshot.json --snapshot-sha256 {snapshot_sha256}"


class Run(NamedTuple):
    """One run of a command: its flags, filled from the seeded store's names, and its exit
    status, with the reason for one that is not 0. `idle` says which row the command looks for
    and the store lacks: such a run shows only what the command reads before its first row."""

    flags: str = ""
    exits: int = 0
    because: str = ""
    idle: str = ""


# Every command of `cli.build_parser`, in the order the test runs them: the two that keep
# cited frames come first, so the rest read a store holding kept versions. A command a
# throwaway store cannot run takes a string in place of its `Run`, the reason in one line.
COMMANDS: dict[str, Run | str] = {
    "admin migrate-pins": Run(),
    "admin backfill-cited-frames": Run(_CITED),
    "admin cited-frames-gate": Run(_CITED),
    "admin load-id-map": Run(
        f"{_REHEARSED} --report report.json --report-sha256 {{report_sha256}}",
        exits=1,
        because="the rehearsal maps an ops_ id, which the load leaves unproven",
    ),
    "admin prove-ops": Run(_REHEARSED),
    "admin collect-identity-references": Run("--ai-bucket ai --out {tmp}/references.jsonl"),
    "admin repair-definition-rows": Run(),
    "admin write-names": Run(
        exits=1, because="the graph refuses the names of the kept version, which has none"
    ),
    "admin map-components": Run("--drain", idle="no card or share is saved"),
    "admin check-old-shares": Run(
        "gs://working/old-shares.json",
        exits=1,
        because="no share is saved, so the listed one is missing",
    ),
    "admin purge": Run("--question aid", idle="no answer is remembered"),
    "admin delete-expired-pinned": Run(idle="no version has expired"),
    "admin takedown": Run(
        f"{{kept}} --reason test --serving {_COMMIT} --dry-run",
        exits=4,
        because="the seeded definition has a graph role with no v2 form, so its v2 id is not known",
    ),
    "admin lift-block": Run(
        f"{_UNPINNED} --reason test --by test", exits=1, because="the dataset has no block"
    ),
    "admin withhold-rows": Run(
        f"cv_{'9' * 32} --rows variable=SV --by test --apply",
        exits=1,
        because="no block of the version stands",
    ),
    "admin list-excluded-versions": Run(),
    "admin mark-stale": Run("--all --before {now}"),
    "admin withdraw": Run(
        "comp_00000000000000000000000000 --reason test --by test",
        exits=1,
        because="the store holds no component",
    ),
    "admin erase-taken-down-shares": Run("--apply", idle="no share is saved"),
    "sweep": Run(idle="no object has expired"),
    "sweep-export-claims": Run(idle="no claim is open"),
    "recover": Run(),
    "reconcile-slot-holds": Run(idle="no share is live"),
    "age-operations": Run(idle="no row is old enough"),
    "refresh-live-components": Run(idle="component writes are off, so it returns at once"),
    "backfill-frame1": Run(idle="no version has a frame1 copy"),
    "settle": Run(),
    "rewrite-warnings": Run(idle="no warning is in the formats it rewrites"),
    "check-families": Run(),
    "backfill-descriptions": Run(),
    "backfill-within-sets": Run("--apply", idle="no definition binds a set of codes"),
    "remint-card-descriptions": Run("--apply --all", idle="no card is saved"),
    "backfill-frame-summed": Run(idle="no version is derived"),
    "backfill-party-kind-coverage": Run(),
    "backfill-reporters-combined": Run(),
    "diff-recipes": Run("--report {tmp}/diff.jsonl", idle="no version has a recipe"),
    "record-recipe-golden": Run("--out {tmp}/golden", idle="no version has a recipe"),
    "normalise-recipes": Run("--runner-since 2026-01-01T00:00:00Z", idle="no version has a recipe"),
    "rekey-left-out-recipes": Run(idle="no version has a recipe"),
    "restore-recipes": Run("--run absent", exits=1, because="no run left a pre-image"),
    "render-ahead": Run(idle="no dataset has a head an analysis read"),
    "list-frame-references": Run("--out {tmp}/frames.jsonl", idle="no card or share is saved"),
    "reference-gate": Run(idle="no card or share is saved"),
    "take-down-share": Run("abcd1234", idle="no share is saved"),
    # Last, so no other command reads the row `_old_warning` writes for it.
    "backfill-warnings": Run(exits=1, because="the graph refuses the read its row needs"),
}


def _commands(parser: argparse.ArgumentParser, prefix: str = "") -> Iterator[str]:
    """The name of each command `parser` takes, a nested one as `admin NAME`."""
    nested = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not nested:
        yield prefix.strip()
    for action in nested:
        for name, child in action.choices.items():
            yield from _commands(child, f"{prefix} {name}")


def test_every_command_is_in_the_table():
    assert sorted(_commands(cli.build_parser())) == sorted(COMMANDS)


def _rehearsal() -> tuple[bytes, bytes]:
    """A snapshot of one `ops_` reference under the identity rules the image serves, and the
    report that maps it."""
    rules = identity_runtime.runtime_rules()
    snapshot = json.dumps(
        {
            "release": "f" * 64,
            "taxonomy": rules.baseline.model_dump(mode="json"),
            "aliases": dict(rules.aliases),
            "references": [{"key": "ops", "spec_id": _OPS, "definition": None}],
        }
    ).encode()
    mapped = {"status": "publishable", "support": "single", "candidate": "spec_" + "d" * 32}
    report = json.dumps(
        {
            "release": "f" * 64,
            "snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
            "proof_checks": PROOF_CHECKS,
            "references": {"ops": mapped},
        }
    ).encode()
    return snapshot, report


def _seed(tmp_path: Path) -> tuple[FakeGCSClient, dict[str, str]]:
    """Write the pin, the unpinned version and every command's input objects, and return the storage
    client holding the buckets with the names `COMMANDS` fills its flags from."""
    pool = ConnectionPool(connect=connect_live, size=6)
    store = LiveDatasetStore(connections=pool)
    try:
        with bound_catalogue(FakeCatalogue()):
            rig = _rig(store, tmp_path / "rig")
            old, kept = _pin(store, rig, target=rig.dataset, principals=(("pin", _PRINCIPAL),))
            ai = _ai_copy(rig, old)
            unpinned, _ = _pin(
                store,
                rig,
                target=_other_dataset(rig),
                principals=(),
                pinned=False,
                subject=_UNPINNED,
            )
    finally:
        pool.close_all()

    client = FakeGCSClient()
    roots = {
        "working": rig.files.objects.root,
        "pinned": rig.files.pinned.root,
        "ai": ai.root,
    }
    for bucket, root in roots.items():
        for path in root.rglob("*"):
            if path.is_file():
                name = str(path.relative_to(root))
                client.bucket(bucket).blob(name).upload_from_string(path.read_bytes())
    frames = client.bucket("ai")
    frames.blob(f"frames/v5/{_UNPINNED}/{unpinned}.parquet").upload_from_string(
        frames.objects[f"frames/v5/{_OLD}/{old}.parquet"]
    )
    now = datetime.now(UTC).isoformat()
    cited = [
        {
            "spec_id": spec_id,
            "content_version": version,
            "roles": ["served"],
            "conversations": 1,
            "last_seen": now,
        }
        for spec_id, version in ((_OLD, old), (_UNPINNED, unpinned))
    ]
    header = {"export_version": 1, "generated_at": now, "conversations": 1, "pairs": len(cited)}
    export = "".join(json.dumps(line) + "\n" for line in (header, *cited)).encode()
    frames.blob(_EXPORT).upload_from_string(export)
    snapshot, report = _rehearsal()
    for name, data in (("snapshot.json", snapshot), ("report.json", report)):
        client.bucket("working").blob(name).upload_from_string(data)
    client.bucket("working").blob("old-shares.json").upload_from_string(
        b'{"neverWas": "2026-09-01T10:00:00Z"}'
    )
    return client, {
        "tmp": str(tmp_path),
        "now": now,
        "kept": kept,
        "export_sha256": hashlib.sha256(export).hexdigest(),
        "snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
        "report_sha256": hashlib.sha256(report).hexdigest(),
    }


def _old_warning() -> None:
    """Write one version with the warning sentence `backfill-warnings` rewrites. With no such
    row the command returns before it binds anything."""
    pool = ConnectionPool(connect=connect_live, size=1)
    try:
        row = _row(_warning([_OUT]), zero=[_OUT], subject_id="spec_" + "6" * 32)
        _insert(LiveDatasetStore(connections=pool), row)
    finally:
        pool.close_all()


@pytest.fixture
def seeded(
    live_database,  # noqa: F811
    presentation,  # noqa: F811
    job_env,  # noqa: F811
    published_catalogue_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[dict[str, str]]:
    """The job's environment over the seeded store, and the names `COMMANDS` fills its flags
    from."""
    client, names = _seed(tmp_path)
    monkeypatch.setattr(storage, "Client", lambda *args, **kwargs: client)
    monkeypatch.setattr(tasks_v2, "CloudTasksClient", MagicMock)
    datasets = live_params()
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT current_database() AS name")
    assert row is not None
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME")
    # `job_env` leaves this one, and with it the pool dials Cloud SQL.
    monkeypatch.delenv("PRESENTATION_STORE_INSTANCE_CONNECTION_NAME", raising=False)
    for prefix, database in (
        ("DATASET_STORE", datasets["DATASET_STORE_DATABASE"]),
        ("PRESENTATION_STORE", str(row["name"])),
    ):
        for name, value in {
            "HOST": datasets["DATASET_STORE_HOST"],
            "PORT": datasets["DATASET_STORE_PORT"],
            "DATABASE": database,
            "RUNTIME_DB_USER": datasets["DATASET_STORE_MIGRATOR_DB_USER"],
            "RUNTIME_DB_PASSWORD": datasets["DATASET_STORE_MIGRATOR_DB_PASSWORD"],
        }.items():
            monkeypatch.setenv(f"{prefix}_{name}", value)
    refused = "http://127.0.0.1:9"
    for name, value in {
        # The buckets the seeded location rows name.
        "DATASETS_ARTIFACT_BUCKET_WORKING": "working",
        "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned",
        "DFO_TAKEDOWN_COMPONENTS": "true",
        "DFO_BUILD_COMMIT": _COMMIT,
        "DFO_EDGE_PURGE_DATASET_FILES": "false",
        "DFO_TASKS_QUEUE": "projects/p/locations/l/queues/q",
        "DFO_WORKER_URL": refused,
        "DFO_WORKER_INVOKER_SERVICE_ACCOUNT": "invoker@p.iam.gserviceaccount.com",
        "DATASETS_GRAPH_BASE_URL": refused,
        "DATASETS_SDMX_BASE_URL": refused,
        "SEARCH_GRAPH_BASE": refused,
        "UN_GRAPH_BASE_URL": refused,
        "ORIGIN_CATALOGUE_URI": published_catalogue_uri,
        "GOOGLE_APPLICATION_CREDENTIALS": os.devnull,
    }.items():
        monkeypatch.setenv(name, value)
    identity_runtime.opens_new_definitions.cache_clear()
    with release_service.singleton.isolated(), catalogue_service.singleton.isolated():
        yield names
    identity_runtime.opens_new_definitions.cache_clear()


# Slow: it builds and seeds two databases once, then runs every command over them.
@pytest.mark.live
@pytest.mark.skipif(
    not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
    reason="set both live store DSNs",
)
def test_each_command_binds_what_it_reads(seeded, monkeypatch: pytest.MonkeyPatch):
    """Each command exits as the table says and reads no release or catalogue it has not
    bound, a read whose error it catches and counts among them."""
    unbound: list[str] = []
    for error in (ReleaseNotBound, CatalogueNotBound):
        monkeypatch.setattr(
            error, "__init__", lambda self, *args: unbound.append(type(self).__name__)
        )

    ended: dict[str, object] = {}
    for command, run in COMMANDS.items():
        if isinstance(run, str):
            continue
        if command == "backfill-warnings":
            _old_warning()
        unbound.clear()
        argv = [*command.split(), *run.flags.format(**seeded).split()]
        try:
            # An empty context binds nothing, whatever the suite's fixtures bind.
            status: object = contextvars.Context().run(cli.main, argv)
        except Exception as exc:
            status = type(exc).__name__
        ended[command] = (status, sorted(set(unbound)))

    assert ended == {
        command: (run.exits, []) for command, run in COMMANDS.items() if isinstance(run, Run)
    }
