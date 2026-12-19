"""Move live components to a published head without following v1 slot state."""

from __future__ import annotations

import io
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import cast

import pyarrow.parquet as pq
from pyarrow import ArrowInvalid

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_LEASE_SECONDS,
    Job,
    JobStore,
    advance_pass,
    complete_job,
    fence_job,
    pass_cursor,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.presentation.components.selection import (
    FallbackReason,
    SelectionRejected,
    bounded_rows,
    parquet_rows,
    read_rows,
)
from dfo_apis.presentation.components.write import Edit, EditConflict, write_component
from dfo_apis.presentation.config import PresentationSettings
from dfo_apis.presentation.reads.live import LiveFrames, build_live_frame_store
from dfo_apis.presentation.store.provider import close_shared_pool, shared_pool
from dfo_apis.presentation.store.revisions import MappedRevisionStore
from dfo_apis.presentation.store.v2_components import Row, SubjectInactive, owner_of
from dfo_apis.stores.artifacts.named import NamedCopies, NamedReads
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import component_live, v2_versions
from dfo_apis.stores.database.provider import close_shared_pool as close_dataset_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.errors import AssemblerRefusal, BindingInvalid, ResourceExhausted
from dfo_data_tools.assembler.core.ports import (
    TRANSIENT_FRAME_REASONS,
    DraftNotFound,
    FrameRef,
    FrameUnavailable,
)
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
    export_component_data,
)
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

logger = logging.getLogger(__name__)
_BATCH = 100
_MAX_COMPARE_RETRIES = 5

type LegacyDraw = Callable[[Mapping[str, object], v2_versions.Version], None]


@dataclass(frozen=True, slots=True)
class PassDeps:
    """Stores and frame reads for the component pass."""

    presentation: DatasetStore
    datasets: DatasetStore
    copies: NamedCopies
    reads: Mapping[Tier, NamedReads]
    legacy_draw: LegacyDraw | None = None


def _check_draw(row: Row, target: v2_versions.Version, deps: PassDeps) -> None:
    kind = cast(str, row["kind"])
    if kind not in {"line", "bar", "table", "key_number"}:
        return
    state = cast(dict[str, object], row["editing_state"])
    if "legacy_component_id" in state:
        if deps.legacy_draw is None:
            raise SelectionRejected(
                "version_incompatible", "The saved chart renderer is unavailable."
            )
        deps.legacy_draw(state, target)
        return
    if "parquet" not in target.files:
        raise SelectionRejected("version_incompatible", "The published version has no frame.")
    tier, name = keeping.file_location(target, "parquet")
    selection = cast(dict[str, object], state.get("select") or {})
    with deps.reads[tier].open_reader(name) as stream:
        if "intent" in selection:
            from dfo_apis.presentation.components.chart import chart_intent, draw_chart

            rows = draw_chart(
                stream,
                version=target,
                kind=kind,
                intent=chart_intent(state),
                datasets=deps.datasets,
                stored_selection=True,
            ).rows
        else:
            rows = read_rows(stream, kind=kind, select=selection)
    if not rows:
        raise SelectionRejected("value_unmatched", "The frame contains no selected observations.")


def switch_component(*, deps: PassDeps, component_id: str, dataset_id: str, target: str) -> str:
    """Change one drawing if the target is still the head for the state it read."""
    for _ in range(_MAX_COMPARE_RETRIES):
        with deps.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            current = tx.fetch_one(
                """
                SELECT c.*, r.editing_state FROM presentation.v2_component c
                JOIN presentation.v2_component_revision r
                  ON r.component_id = c.id AND r.revision = c.current_revision
                WHERE c.id = %s AND c.source_dataset = %s AND c.source_version IS NULL
                  AND c.withdrawn_at IS NULL
                """,
                (component_id, dataset_id),
            )
        if current is None or current["drawn_on"] == target:
            return "unchanged"
        if (
            current["fallback"]
            and cast(dict[str, object], current["fallback"]).get("wanted") == target
        ):
            return "fallback"
        with deps.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            dataset = v2_versions.get_dataset(tx, dataset_id)
            if dataset is None or dataset.latest_version != target:
                return "superseded"
            version = v2_versions.get_version(tx, target)
            if version is None or v2_versions.get_withdrawal(tx, target) is not None:
                return "superseded"

        reason: FallbackReason | None = None
        try:
            _check_draw(current, version, deps)
        except SelectionRejected as exc:
            reason = exc.reason
        except ArrowInvalid:
            reason = "version_incompatible"

        drawn_on = target if reason is None else cast(str | None, current["drawn_on"])
        if drawn_on is None:
            raise SelectionRejected(
                "value_unmatched", "The component has no earlier drawing to serve."
            )
        owner = owner_of(current)
        seq = cast(int, current["state_seq"])
        edit = Edit(
            actor_key="system:component-pass",
            dedup_key=f"{component_id}:{seq}:{target}",
            component_id=component_id,
            base_seq=seq,
            operation="switch",
            owner=owner,
            expected_owner=owner,
            source_dataset=dataset_id,
            drawn_on=drawn_on,
            saved_versions=(drawn_on,) if reason is not None else (),
            fallback={"wanted": target, "reason": reason} if reason is not None else None,
        )
        try:
            write_component(
                presentation=deps.presentation,
                datasets=deps.datasets,
                copies=deps.copies,
                edit=edit,
            )
        except EditConflict:
            continue
        except (component_retention.ComponentWithdrawn, keeping.VersionWithdrawn, SubjectInactive):
            return "superseded"
        except keeping.VersionExpired as exc:
            if reason is None or exc.version_id == target:
                raise
            logger.info(
                "component_pass component=%s target=%s outcome=expired version=%s",
                component_id,
                target,
                exc.version_id,
            )
            return "expired"
        return "fallback" if reason is not None else "switched"
    raise EditConflict(component_id)


def run_component_pass(*, job: Job, deps: PassDeps) -> bool:
    """Run bounded subscription batches and resume from the durable job cursor."""
    target = job.pass_version
    assert target is not None and job.kind == "component_pass"
    scan_after: int | None = None
    retry_error: Exception | None = None
    while True:
        with deps.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
                return False
            cursor = pass_cursor(tx, job.id)
            after = cursor if scan_after is None else scan_after
            dataset = v2_versions.get_dataset(tx, job.dataset)
            is_head = dataset is not None and dataset.latest_version == target
            batch = (
                component_live.batch(
                    tx, dataset_id=job.dataset, target=target, after=after, limit=_BATCH
                )
                if component_live.present(tx) and is_head
                else []
            )
            if not batch:
                if retry_error is not None and is_head:
                    raise retry_error
                complete_job(tx, job_id=job.id, attempt=job.attempt_count, version_id=target)
                return True

        # A slow draw can use much of a lease. Checkpoint between draws before
        # starting another large group of them.
        deadline = monotonic() + JOB_LEASE_SECONDS / 3
        visited: set[int] = set()
        last_visited = after
        for member in batch:
            try:
                outcome = switch_component(
                    deps=deps,
                    component_id=member.component_id,
                    dataset_id=job.dataset,
                    target=target,
                )
            except Exception as exc:
                logger.error(
                    "component_pass component=%s target=%s outcome=failed error=%s",
                    member.component_id,
                    target,
                    type(exc).__name__,
                )
                if retry_error is None:
                    retry_error = exc
            else:
                if outcome != "expired":
                    logger.info(
                        "component_pass component=%s target=%s outcome=%s",
                        member.component_id,
                        target,
                        outcome,
                    )
            visited.add(member.pass_id)
            last_visited = member.pass_id
            if monotonic() >= deadline:
                break

        with deps.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            # After a fault, renew the lease while scanning later subscribers.
            # Their successful switches will exclude them from the retry.
            advanced = advance_pass(
                tx,
                job_id=job.id,
                attempt=job.attempt_count,
                expected=cursor,
                cursor=cursor if retry_error is not None else last_visited,
            )
            if advanced is None:
                return False
            if retry_error is not None:
                scan_after = last_visited
                continue
            # A subscriber can obtain a cursor before the transaction inserting it commits.
            remaining = component_live.batch(
                tx,
                dataset_id=job.dataset,
                target=target,
                after=after,
                limit=len(visited) + 1,
            )
            missed = next(
                (
                    member.pass_id
                    for member in remaining
                    if member.pass_id < advanced and member.pass_id not in visited
                ),
                None,
            )
            if (
                missed is not None
                and advance_pass(
                    tx,
                    job_id=job.id,
                    attempt=job.attempt_count,
                    expected=advanced,
                    cursor=missed - 1,
                )
                is None
            ):
                return False


class LiveComponentPass:
    """The worker entry point, with separate Presentation and legacy frame resources."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._presentation: LiveDatasetStore | None = None
        self._legacy_frames: LiveFrames | None = None

    def __call__(
        self, *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
    ) -> None:
        assert services.copies is not None
        presentation = self._presentation_store()
        run_component_pass(
            job=job,
            deps=PassDeps(
                presentation, services.store, services.copies, services.reads, self._draw_legacy
            ),
        )

    def _presentation_store(self) -> LiveDatasetStore:
        with self._lock:
            if self._presentation is None:
                self._presentation = LiveDatasetStore(connections=shared_pool())
            return self._presentation

    def _draw_legacy(self, state: Mapping[str, object], target: v2_versions.Version) -> None:
        store = self._presentation_store()
        with self._lock:
            if self._legacy_frames is None:
                self._legacy_frames = build_live_frame_store(
                    settings=PresentationSettings.from_env(), allowances=None
                )
            frames = self._legacy_frames.frame_store
        try:
            export = export_component_data(
                component_id=cast(str, state["legacy_component_id"]),
                revision=cast(int, state["legacy_revision"]),
                format="parquet",
                bundle=False,
                revision_store=MappedRevisionStore(store=store),
                frame_store=frames,
                site_url=PublicSiteSettings().public_site_url,
                target_frame=FrameRef(spec_id=target.dataset_id, content_version=target.version_id),
                release_registry=BakedReleaseRegistry(),
            )
        except FrameUnavailable as exc:
            if exc.reason in TRANSIENT_FRAME_REASONS:
                raise
            raise SelectionRejected("version_incompatible", exc.detail) from exc
        except (BindingInvalid, ComponentExportMismatch) as exc:
            raise SelectionRejected("value_unmatched", str(exc)) from exc
        except ResourceExhausted as exc:
            raise SelectionRejected("limit_exceeded", exc.detail) from exc
        except (AssemblerRefusal, DraftNotFound, ComponentHoldsNoData) as exc:
            raise SelectionRejected("version_incompatible", str(exc)) from exc
        bounded_rows(parquet_rows(pq.ParquetFile(io.BytesIO(export.data))))

    def close(self) -> None:
        """Release worker resources, even when only native components ran."""
        with self._lock:
            if self._legacy_frames is not None:
                try:
                    self._legacy_frames.graph.close()
                finally:
                    close_dataset_pool()
                    self._legacy_frames = None
            if self._presentation is not None:
                close_shared_pool()
                self._presentation = None
