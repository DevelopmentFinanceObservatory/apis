"""Datasets leg: v1 Datasets requests over this tree's own migrated database.

Artefacts go to the storage emulator at `V1_WIRE_GATE_GCS_HOST`, in two fixed buckets
emptied before each tree. Graph and SDMX reads replay from `v1_wire_gate_data/recordings/datasets.json.gz`,
recorded once on the base tree against the live graph. Cloud Tasks is a `NullTaskClient`,
because no worker drains a queue here: a queued build runs when a corpus step names the
`run_operation` seed, which hands the operation to this tree's own worker app.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import importlib
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

from v1_wire_gate_legs import stores, transport

SURFACES = frozenset({"DATASETS"})


# Both trees write artefacts to these buckets, emptied before each tree, so artefact URLs and
# the manifests that name them compare.
BUCKETS = {
    "DATASETS_ARTIFACT_BUCKET_WORKING": "v1-gate-working",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "v1-gate-pinned",
}


# The placeholder names the corpus sends as `x-dfo-principal` to open each first-party route.
PRINCIPALS = {
    "DATASETS_FIRST_PARTY_PRINCIPAL": "v1-wire-gate-publish-placeholder",
    "LIVE_REFRESH_PRINCIPAL": "v1-wire-gate-refresh-placeholder",
    "PRESENTATION_SHARE_IMPORT_PRINCIPAL": "v1-wire-gate-import-placeholder",
    "VERIFY_PRINCIPAL": "v1-wire-gate-verify-placeholder",
}

# Over the inline budget of 100,000 rows and under the ceiling of a queued build.
QUEUED_ROWS = 100_001


def datasets_settings() -> dict[str, str]:
    """The Datasets settings of the leg."""
    settings = {
        "DATASETS_GRAPH_BASE_URL": f"{transport.OFFLINE_GRAPH}/core/api",
        "DATASETS_SDMX_BASE_URL": f"{transport.OFFLINE_GRAPH}/core/api",
        **BUCKETS,
        "STORAGE_EMULATOR_HOST": os.environ["V1_WIRE_GATE_GCS_HOST"],
        "DFO_LOCAL_STACK": "1",
        # Task settings load even though `null_tasks` replaces the client they build.
        "DFO_TASKS_QUEUE": "projects/v1-wire-gate/locations/none/queues/none",
        "DFO_WORKER_URL": "https://worker.offline.invalid",
        "DFO_WORKER_INVOKER_SERVICE_ACCOUNT": "worker@v1-wire-gate.invalid",
        **PRINCIPALS,
    }
    # A record run keeps the project its credentials mint ID tokens under.
    settings.setdefault(
        "GOOGLE_CLOUD_PROJECT", os.environ.get("GOOGLE_CLOUD_PROJECT", "v1-wire-gate")
    )
    token = os.environ.get("SEARCH_GRAPH_TOKEN")
    if token is not None:
        settings |= {"DATASETS_GRAPH_TOKEN": token, "DATASETS_SDMX_TOKEN": token}
    return settings


def empty_buckets(settings: dict[str, str]) -> None:
    """Create each artefact bucket in the emulator, or delete every object an earlier tree,
    leg or run left in it."""
    import urllib.parse

    import httpx

    emulator = settings["STORAGE_EMULATOR_HOST"].rstrip("/") + "/storage/v1"
    for name in BUCKETS.values():
        response = httpx.post(f"{emulator}/b?project=v1-wire-gate", json={"name": name})
        if response.status_code == 409:
            listed = httpx.get(f"{emulator}/b/{name}/o")
            listed.raise_for_status()
            for item in listed.json().get("items", []):
                quoted = urllib.parse.quote(item["name"], safe="")
                httpx.delete(f"{emulator}/b/{name}/o/{quoted}").raise_for_status()
        elif response.status_code != 200:
            raise RuntimeError(f"emulator bucket {name}: {response.status_code}")


@contextlib.contextmanager
def prepared_on_the_recorded_day() -> Iterator[None]:
    """Stamp each first mint's `prepared_at` at midnight UTC of the pinned day. The CSV
    bundle's `datapackage.json` writes it as `created`, so without this the bundle's bytes,
    digest and download URL would differ by the minute each tree ran."""
    serve = importlib.import_module("dfo_apis.datasets.serving.reads.serve")
    at = dt.datetime.combine(dt.date.today(), dt.time(), dt.UTC)
    with patch.object(serve, "prepared_now", lambda: at):
        yield


@contextlib.contextmanager
def null_tasks() -> Iterator[None]:
    """Hand every module that imported `build_live_task_client` a null client."""
    from dfo_apis.datasets.serving.operations import task_client

    # Imported here, so the patch below reaches the worker app the `run_operation` seed builds.
    importlib.import_module("dfo_apis.datasets.doors.worker.app")
    original = task_client.build_live_task_client

    class ClosingNullTaskClient(task_client.NullTaskClient):
        def close(self) -> None:
            """The lifespan closes the live client it built; this one holds nothing."""

    def build(**_: object) -> task_client.NullTaskClient:
        return ClosingNullTaskClient()

    with contextlib.ExitStack() as stack:
        for module in list(sys.modules.values()):
            if getattr(module, "build_live_task_client", None) is original:
                stack.enter_context(patch.object(module, "build_live_task_client", build))
        yield


@contextlib.contextmanager
def database_inputs(
    data: Path, work: Path, leg: str, *, recording: bool, presentation: bool
) -> Iterator[None]:
    """This tree's migrated databases, emulator buckets and null task client, with the
    leg's upstream exchanges recorded or replayed from `recordings/<leg>.json.gz`."""
    settings = stores.datasets_database()
    if presentation:
        settings |= stores.presentation_database()
    settings |= datasets_settings()
    empty_buckets(settings)
    with (
        stores.environment(settings),
        prepared_on_the_recorded_day(),
        null_tasks(),
        transport.leg_recording(data, leg, recording=recording),
    ):
        yield


@contextlib.contextmanager
def two_place_builds_queued() -> Iterator[None]:
    """Price a request naming two places over the inline budget, so its mint is queued. The
    release both trees read covers no StatVar the recording holds data for, so every other
    build prices at no rows and runs inline."""
    admission = importlib.import_module("dfo_apis.datasets.admission.admission")
    importlib.import_module("dfo_apis.app")
    original = admission.sync_estimate

    def estimate(requests: Sequence[Any], **kwargs: Any) -> Any:
        priced = original(requests, **kwargs)
        named = [refs for r in requests for refs in r.role_bindings.values()]
        if all(isinstance(refs, str) or len(refs) < 2 for refs in named):
            return priced
        return dataclasses.replace(priced, rows=QUEUED_ROWS)

    with contextlib.ExitStack() as stack:
        for module in list(sys.modules.values()):
            if getattr(module, "sync_estimate", None) is original:
                stack.enter_context(patch.object(module, "sync_estimate", estimate))
        yield


@contextlib.contextmanager
def inputs(data: Path, work: Path, *, recording: bool) -> Iterator[None]:
    with (
        two_place_builds_queued(),
        database_inputs(data, work, "datasets", recording=recording, presentation=False),
    ):
        yield


class AnyToken:
    """An OIDC verifier that takes every token, since no Google key signs one here."""

    def verify(self, token: str, *, audience: str, expected_email: str) -> None:
        return None


def seed(work: Path, name: str, fields: dict[str, str]) -> None:
    """`run_operation`: deliver the queued operation `fields` names to this tree's worker app,
    as its Cloud Tasks task would. `date_version`: date the files of the derived version `fields`
    names at midnight UTC of the pinned day, since a derived bundle's `datapackage.json` states that
    time as `created` (`prepared_on_the_recorded_day` does this for a mint)."""
    if name == "date_version":
        connection = stores.connect(stores.DATASETS_DATABASE)
        try:
            connection.run(
                "UPDATE datasets.artifact_inventory SET created_at = CAST(:at AS timestamptz)"
                " WHERE artifact_digest IN (SELECT artifact_digest FROM datasets.version_artifact"
                " WHERE subject_id = :subject AND content_version = :version)",
                at=f"{dt.date.today().isoformat()}T00:00:00+00:00",
                subject=fields["subject_id"],
                version=fields["content_version"],
            )
        finally:
            connection.close()
        return
    if name != "run_operation":
        raise ValueError(f"no seed named {name!r}")
    from fastapi.testclient import TestClient

    from dfo_apis.datasets.doors.worker.app import build_worker_app

    with TestClient(build_worker_app(oidc_verifier=AnyToken())) as worker:
        answer = worker.post(
            f"/internal/datasets/operations/{fields['operation_id']}/run",
            headers={"authorization": "Bearer placeholder"},
            json={"submission_count": 0},
        )
    if answer.status_code != 200 or answer.json() != {"status": "done"}:
        raise RuntimeError(f"the worker answered {answer.status_code}: {answer.text}")
