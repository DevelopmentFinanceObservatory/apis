from __future__ import annotations

import functools
import logging
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.datasets.doors import routing  # noqa: F401
from dfo_apis.datasets.doors.deps import DepsCell
from dfo_apis.datasets.doors.examples import ContentVersionPath, SpecIdPath
from dfo_apis.datasets.doors.headers import no_store_headers
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.render.bundle import linked_under
from dfo_apis.datasets.render.retention import with_retention
from dfo_apis.datasets.runtime.timings import door_call, run_with_timings
from dfo_apis.datasets.serving.builds.stored_v2 import v1_or_v2, v2_retention
from dfo_apis.datasets.serving.operations.task_create_pool import joining_creates
from dfo_apis.datasets.serving.reads.move_facts_refill import deliver_manifest
from dfo_apis.datasets.serving.reads.snapshots import (
    read_snapshot_manifest,
    read_stored_version,
    read_under_served_id,
    servable_snapshot_manifest,
)
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.datasets.wire.codes.snapshot import ArtifactExpired, SpecNotFound
from dfo_apis.datasets.wire.models.manifest import FILE_FACTS_CONTEXT, DefinitionModel, Manifest
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
)
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints

logger = logging.getLogger(__name__)


class SnapshotBackpressure(Backpressure):
    """A full snapshot semaphore maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the snapshot door is at its concurrent-read capacity right now; retry"


class VersionDefinition(BaseModel):
    """The definition a stored dataset version was minted from."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    spec_id: str = Field(description="the id the request named")
    content_version: str
    definition: DefinitionModel = Field(
        description=(
            "the definition the version was minted from. Its `spec_id` is the id the version "
            "was minted under: the served id when the version was recorded under it, otherwise "
            "the requested id"
        )
    )


def read_version_definition(
    *,
    id: str,
    content_version: str,
    spec_reader: SpecReader,
    snapshot_reader: SnapshotReader,
    now: Clock,
) -> VersionDefinition:
    """The stored `definition` of the version at `content_version`, read under the served ids
    bound to `id` as the snapshot route reads it (`read_under_served_id`). It does not list an
    artefact, so a version whose working files aged out answers while it is stored.

    Raises:
        SpecNotFound: `id` is not registered.
        IdentityQuarantined: `id`, or a served id bound to it, is quarantined.
        SnapshotNotFound: No served id records the version.
        SnapshotRevoked: The version, or its base version, is revoked under `id` or a served
            id bound to it.
    """

    def _read(subject_id: str, subject_ids: tuple[str, ...]) -> DefinitionModel:
        stored = read_stored_version(
            id=subject_id,
            content_version=content_version,
            spec_reader=None,
            snapshot_reader=snapshot_reader,
            now=now(),
            revoked_under=subject_ids,
        )
        return stored_manifest(stored.version).definition

    definition = read_under_served_id(id=id, spec_reader=spec_reader, read=_read)
    return VersionDefinition(spec_id=id, content_version=content_version, definition=definition)


def build_snapshot_door(*, deps: DepsCell) -> DoorContribution:
    """Build the snapshot door over the surface's dependency cell. Reads run on the read
    executor."""
    router = APIRouter()

    @router.get("/api/datasets/{id:dfo_spec_id}/{content_version}", response_model=Manifest)
    async def get_snapshot(id: SpecIdPath, content_version: ContentVersionPath) -> JSONResponse:
        current = deps.get()

        def _read(subject_id: str, subject_ids: tuple[str, ...]) -> Manifest:
            manifest = read_snapshot_manifest(
                id=subject_id,
                content_version=content_version,
                spec_reader=None,
                snapshot_reader=current.snapshot_reader,
                now=current.now,
                settings=current.settings,
                revoked_under=subject_ids,
                enrichment_digest=current.code_index.enrichment_digest,
                move_facts_stamp=serving_facts_stamp(current.code_index),
                code_index=current.code_index,
            )
            return with_retention(
                manifest,
                subject_id=subject_id,
                reader=current.snapshot_reader,
                now=current.now(),
            )

        def _read_v2(stored: ServableVersion) -> Manifest:
            manifest = servable_snapshot_manifest(
                stored,
                id=id,
                content_version=content_version,
                now=current.now(),
                settings=current.settings,
                rendering_keys=None,
                enrichment_digest=current.code_index.enrichment_digest,
                move_facts_stamp=serving_facts_stamp(current.code_index),
                code_index=current.code_index,
            )
            return manifest.model_copy(update={"retention": v2_retention(stored)})

        def _read_version() -> Manifest:
            return v1_or_v2(
                lambda: read_under_served_id(id=id, spec_reader=current.spec_reader, read=_read),
                _read_v2,
                files=lambda: current.stored_v2_files(),
                id=id,
                content_version=content_version,
                now=current.now,
            )

        with door_call("snapshot", logger=logger, delivers=True) as call:
            # The move facts refill create the delivery offers runs before the response.
            async with joining_creates(call.timings):
                manifest = await current.read_executor.run(
                    functools.partial(run_with_timings, _read_version, call.timings),
                    refuse=SnapshotBackpressure,
                )
                deliver_manifest(manifest, deps=current)
        return call.delivered(
            JSONResponse(
                linked_under(manifest, id).model_dump(
                    mode="json", exclude_none=True, context={FILE_FACTS_CONTEXT: True}
                ),
                headers=no_store_headers(server_timing=call.server_timing),
            )
        )

    @router.get(
        "/api/datasets/{id:dfo_spec_id}/{content_version}/definition",
        response_model=VersionDefinition,
    )
    async def get_version_definition(
        id: SpecIdPath, content_version: ContentVersionPath
    ) -> JSONResponse:
        current = deps.get()
        with door_call("version_definition", logger=logger) as call:
            answer = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    read_version_definition,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    spec_reader=current.spec_reader,
                    snapshot_reader=current.snapshot_reader,
                    now=current.now,
                ),
                refuse=SnapshotBackpressure,
            )
        return JSONResponse(
            answer.model_dump(mode="json"),
            headers=no_store_headers(server_timing=call.server_timing),
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.snapshot"),
        classify=classify_datasets_refusal,
        exception_types=(
            SpecNotFound,
            # The path id resolves through the spec registry, which raises it for a quarantined
            # path id or served id bound to it.
            IdentityQuarantined,
            SnapshotNotFound,
            SnapshotRevoked,
            ArtifactExpired,
            SnapshotBackpressure,
        ),
        endpoint_exemplars={
            "datasets.snapshot": (
                SpecNotFound(id="spec_exemplar"),
                IdentityQuarantined(subject_id="spec_exemplar", id_kind="spec"),
                SnapshotNotFound(id="spec_exemplar", content_version="cv_exemplar"),
                SnapshotRevoked(id="spec_exemplar", content_version="cv_exemplar", reason=None),
                ArtifactExpired(id="spec_exemplar", content_version="cv_exemplar"),
                SnapshotBackpressure(),
            )
        },
    )
