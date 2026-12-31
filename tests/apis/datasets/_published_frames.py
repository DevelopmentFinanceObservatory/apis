"""A publisher of computed frames for tests, over `analysis.published`.

The analysis runner stores a frame it computed with `store_published_frame` and records it with
`record_published_frame`. `publish_frame` calls the two over rows a test states, so a test
reaches both with any frame, lineage, steps or recipe. `publisher_surface` mounts the same calls
behind the platform's refusal handling, holding the frame under a ledger reservation while it is
stored and nothing while it is recorded, as a run does. The application serves no such route.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from dfo_frame_grammar import FrameError
from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.published import (
    PUBLISH_MAX_ROWS,
    PublishFrameInvalid,
    PublishResult,
    StoredFrame,
    StoredFrameHash,
    comparable_frame_copies,
    published_recipe_record,
    record_published_frame,
    rows_over_ceiling,
    store_published_frame,
)
from dfo_apis.datasets.analysis.recipes.forms import form_refusal
from dfo_apis.datasets.analysis.recipes.store import RecipeStore
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.models.recipe import Recipe
from dfo_apis.datasets.render.renditions import linked_stored_frame, stored_frame_sha256
from dfo_apis.datasets.runtime.config import Frame1DecodeSettings
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable, classify_store_exception
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.records.versions import VersionRecordWriter
from dfo_apis.datasets.wire.refusals.failures import classify_failure
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.errors import (
    ArtifactInventoryError,
    ArtifactRecordConflictError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader, StoredArtifactLocation
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.web.app import Surface
from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal, classify_refusal

PUBLISH_PATH = "/api/datasets/test-published-frames"

_ARTIFACT_FAILURES = (ArtifactRecordConflictError, ArtifactInventoryError, ArtifactWriteError)
# `publisher_surface`'s own statuses, of refusals that no route of the application answers.
_REFUSAL_STATUSES = {"publish_conflict": 409, "snapshot_revoked": 410}
_REQUIRED = ("spec_id", "content_version", "role_keys", "rows", "input_content_versions")
_OPTIONAL = ("schema_version", "steps", "recipe")


def held_stored_frame_hash(
    *,
    ledger: ByteLedger | None,
    wait_seconds: float,
    artifact_store: ArtifactStore,
    now: datetime,
) -> StoredFrameHash:
    """The `StoredFrameHash` that reads a pair's stored frame under a reservation of its own on
    `ledger`, priced on the pair's links before any is read (`pricing.stored_frame_compare`)."""

    def hashed(locations: Sequence[StoredArtifactLocation]) -> str | None:
        frame1_max_bytes = Frame1DecodeSettings.from_env().frame1_decode_max_bytes
        charge = pricing.stored_frame_compare(
            comparable_frame_copies(locations, frame1_max_bytes=frame1_max_bytes),
            rows=PUBLISH_MAX_ROWS,
            ledger=ledger,
        )
        with bounded_materialise_slot(ledger, charge=charge, wait_seconds=wait_seconds):
            return stored_frame_sha256(
                lambda: linked_stored_frame(
                    locations,
                    artifact_store=artifact_store,
                    now=now,
                    frame1_max_bytes=frame1_max_bytes,
                ),
                recorded=None,
                locations=locations,
            )

    return hashed


def _store(
    *,
    spec_id: str,
    content_version: str,
    role_keys: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    recipe: Recipe | None,
    artifact_store: ArtifactStore,
    site: PublicSiteSettings,
    prepared_at: datetime,
    ceiling: int,
) -> StoredFrame:
    """Build the frame of `rows` and store it, refusing first a recipe its body alone refuses."""
    if recipe is not None:
        refused = form_refusal(
            published_recipe_record(spec_id=spec_id, content_version=content_version, recipe=recipe)
        )
        if refused is not None:
            raise refused
    if len(rows) > ceiling:
        raise rows_over_ceiling(len(rows), ceiling=ceiling)
    try:
        frame = build_frame(role_keys=role_keys, rows=rows)
    except FrameError as exc:
        raise PublishFrameInvalid(category=exc.category, message=str(exc)) from exc
    return store_published_frame(
        frame=frame,
        spec_id=spec_id,
        content_version=content_version,
        artifact_store=artifact_store,
        site=site,
        prepared_at=prepared_at,
        ceiling=ceiling,
    )


def publish_frame(
    *,
    spec_id: str,
    content_version: str,
    role_keys: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    input_content_versions: Sequence[str],
    artifact_store: ArtifactStore,
    snapshot_reader: SnapshotReader,
    version_writer: VersionRecordWriter,
    trace_id: str | None = None,
    ceiling: int = PUBLISH_MAX_ROWS,
    recipe: Recipe | None = None,
    recipe_store: RecipeStore | None = None,
    steps: Sequence[Step] | None = None,
    enrichment: EnrichmentLookup | None = None,
    site: PublicSiteSettings,
    prepared_at: datetime,
) -> PublishResult:
    """Store the frame of `rows` and record it, with no byte ledger."""
    stored = _store(
        spec_id=spec_id,
        content_version=content_version,
        role_keys=role_keys,
        rows=rows,
        recipe=recipe,
        artifact_store=artifact_store,
        site=site,
        prepared_at=prepared_at,
        ceiling=ceiling,
    )
    return record_published_frame(
        stored,
        input_content_versions=input_content_versions,
        snapshot_reader=snapshot_reader,
        version_writer=version_writer,
        stored_frame_hash=held_stored_frame_hash(
            ledger=None, wait_seconds=0.0, artifact_store=artifact_store, now=prepared_at
        ),
        trace_id=trace_id,
        recipe=recipe,
        recipe_store=recipe_store,
        steps=steps,
        enrichment=enrichment,
    )


def _classify(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, _ARTIFACT_FAILURES):
        return classify_failure(exc)
    if isinstance(exc, Refusal) and exc.code in _REFUSAL_STATUSES:
        return ProblemSpec(
            _REFUSAL_STATUSES[exc.code],
            exc.code,
            exc.retryable,
            str(exc),
            constraint_id=exc.constraint_id,
        )
    return classify_refusal(exc) or classify_store_exception(exc)


def publisher_surface(deps: DepsCell) -> Surface:
    """A Datasets surface that publishes the frame a JSON body states, through the stores of `deps`."""
    router = APIRouter()

    def publish(body: dict[str, Any]) -> dict[str, object]:
        assert set(_REQUIRED) <= set(body) <= {*_REQUIRED, *_OPTIONAL}, sorted(body)
        bundle = deps.bundle()
        ledger, wait = bundle.materialise_ledger, bundle.settings.materialise_wait_seconds
        charge = pricing.build(bundle.settings.materialise_build_charge_bytes)
        recipe = None if body.get("recipe") is None else Recipe.model_validate(body["recipe"])
        posted = body.get("steps")
        steps = None if posted is None else [Step.model_validate(step) for step in posted]
        with bounded_materialise_slot(ledger, charge=charge, wait_seconds=wait):
            stored = _store(
                spec_id=body["spec_id"],
                content_version=body["content_version"],
                role_keys=body["role_keys"],
                rows=body["rows"],
                recipe=recipe,
                artifact_store=bundle.artifact_store,
                site=bundle.settings.site,
                prepared_at=bundle.now(),
                ceiling=PUBLISH_MAX_ROWS,
            )
        result = record_published_frame(
            stored,
            input_content_versions=body["input_content_versions"],
            snapshot_reader=bundle.snapshot_reader,
            version_writer=bundle.version_writer,
            stored_frame_hash=held_stored_frame_hash(
                ledger=ledger,
                wait_seconds=wait,
                artifact_store=bundle.artifact_store,
                now=bundle.now(),
            ),
            recipe=recipe,
            recipe_store=None if recipe is None else bundle.recipe_store,
            steps=steps,
            enrichment=bundle.enrichment,
        )
        written = result.recipe
        return {
            "published": {
                "spec_id": result.spec_id,
                "content_version": result.content_version,
                "artifact_digest": result.artifact_digest,
                "created": result.created,
            },
            "recipe": None
            if written is None
            else {
                "normal_form_hash": written.normal_form_hash,
                "replay_key": written.replay_key,
            },
        }

    async def handler(request: Request) -> dict[str, object]:
        body = await request.json()
        return await run_in_threadpool(publish, body)

    router.add_api_route(PUBLISH_PATH, handler, methods=["POST"])
    return Surface(
        name="datasets",
        prefix="/api/datasets",
        router=router,
        capability_version=DATASETS_CAPABILITY_VERSION,
        codes=DATASETS_CODE_CATALOGUE,
        classify=_classify,
        exception_types=(Refusal, *_ARTIFACT_FAILURES, DatasetsStoreUnavailable),
    )
