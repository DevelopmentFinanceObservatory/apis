"""Datasets leg: v1 Datasets requests over this tree's own migrated database.

Artefacts go to the storage emulator at `V1_WIRE_GATE_GCS_HOST`, in two fixed buckets
emptied before each tree. Graph and SDMX reads replay from `v1_wire_gate_data/recordings/datasets.json.gz`,
recorded once on the base tree against the live graph. Cloud Tasks is a `NullTaskClient`,
because no worker drains a queue here.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

from v1_wire_gate_legs import stores, transport

SURFACES = frozenset({"DATASETS"})


# Both trees write artefacts to these buckets, emptied before each tree, so artefact URLs and
# the manifests that name them compare.
BUCKETS = {
    "DATASETS_ARTIFACT_BUCKET_WORKING": "v1-gate-working",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "v1-gate-pinned",
}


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


def inputs(data: Path, work: Path, *, recording: bool) -> contextlib.AbstractContextManager[None]:
    return database_inputs(data, work, "datasets", recording=recording, presentation=False)
