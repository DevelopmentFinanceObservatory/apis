"""Move live components to a published head without following v1 slot state."""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, cast

from pyarrow import ArrowInvalid

from dfo_apis.datasets.doors.minting.definition import sdmx_deadline
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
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
from dfo_apis.presentation.components.row_projection import (
    saved_card_rows,
    served_rows,
    stored_rows,
)
from dfo_apis.presentation.components.selection import (
    ROW_ENVELOPE_BYTES,
    FallbackReason,
    SelectionRejected,
    envelope_bytes,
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
    component_shown_rows,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

if TYPE_CHECKING:
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)
_BATCH = 100
_MAX_COMPARE_RETRIES = 5

type LegacyDraw = Callable[[Mapping[str, object], v2_versions.Version], list[dict[str, object]]]


NEAR_BOUND_BYTES = ROW_ENVELOPE_BYTES * 9 // 10
"""A switched drawing whose projected rows exceed this many bytes, 90 per cent of the row
envelope, is reported as near the bound: a label that grows can take it past the bound."""


class LabelsUnavailable(GraphReadError):
    """The pass reads no labels: it has no label reader, or an earlier label read of this run
    found the graph unavailable (`cause`), so it holds the drawing without another read."""

    def __init__(self, detail: str, *, cause: GraphReadError | None = None) -> None:
        super().__init__(detail)
        self.cause = cause


def graph_unavailable(exc: GraphReadError) -> bool:
    """Whether a failed label read is the graph's fault and not the drawing's rows': a
    deadline, a transport failure with no response, or a 429 or 5xx response. A read the
    graph pages without advancing, that omits the rows' nodes, or that another 4xx response
    refuses is the rows' own fault, as is a read past its byte cap, which raises
    `GraphCapExceededError` and not a `GraphReadError`."""
    if isinstance(exc, GraphNotAdvancingError | GraphOmittedDcidsError):
        return False
    if isinstance(exc, GraphDeadlineExceededError) or exc.upstream_status is None:
        return True
    return exc.upstream_status == 429 or exc.upstream_status >= 500


class LabelReads:
    """One pass run's label reader over `definition` (`enrichment`, `code_index`,
    `deadline`). Each read stops at `deadline`: `timeout_seconds` from the read's start, taken
    as the `/v2` read's label read takes `definition_timeout_seconds`
    (`definition.sdmx_deadline`), or `definition.deadline` without one. After a read fails as
    `graph_unavailable`, every later read raises `LabelsUnavailable` naming that cause without
    reading, so a graph that is down costs the run one read's deadline. `reads` counts the
    reads it passed to the graph's lookup."""

    def __init__(
        self, definition: DefinitionDeps | None, *, timeout_seconds: float | None = None
    ) -> None:
        self._definition = definition
        self._timeout_seconds = timeout_seconds
        self.down: GraphReadError | None = None
        self.reads = 0

    @property
    def code_index(self) -> CodeIndex | None:
        return None if self._definition is None else self._definition.code_index

    @property
    def deadline(self) -> float | None:
        """The deadline of a read that starts now."""
        if self._timeout_seconds is not None:
            return sdmx_deadline(self._timeout_seconds)
        return None if self._definition is None else self._definition.deadline

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        if self._definition is None:
            raise LabelsUnavailable("the component pass has no label reader")
        if self.down is not None:
            raise LabelsUnavailable("the graph is unavailable", cause=self.down)
        self.reads += 1
        try:
            return self._definition.enrichment.lookup(refs, deadline=deadline)
        except GraphReadError as exc:
            if graph_unavailable(exc):
                self.down = exc
            raise


@dataclass(frozen=True, slots=True)
class PassDeps:
    """Stores and frame reads for the component pass. `definition` gives the label read
    (`enrichment`, `code_index`, `deadline`) that projects a drawing's rows as the `/v2` read
    serves them; without it every drawing is held. `label_timeout_seconds` bounds each label
    read (`LabelReads`). `labels` is the run's reader over both, which `run_component_pass`
    sets for one run."""

    presentation: DatasetStore
    datasets: DatasetStore
    copies: NamedCopies
    reads: Mapping[Tier, NamedReads]
    legacy_draw: LegacyDraw | None = None
    definition: DefinitionDeps | None = None
    label_timeout_seconds: float | None = None
    labels: LabelReads | None = None


def _check_draw(row: Row, target: v2_versions.Version, deps: PassDeps) -> int | None:
    """The size (`selection.envelope_bytes`) of the drawing's rows on `target`, projected and
    bounded as the `/v2` read sends them (`row_projection.served_rows`), or `None` for a kind
    that draws no rows.

    Raises:
        SelectionRejected: the read would refuse the drawing, which falls back. A label read
            that fails for the rows' own fault (not `graph_unavailable`) falls back as
            `version_incompatible`, since every later read of the rows fails the same way.
        GraphReadError: the graph is unavailable, `LabelsUnavailable` included. The pass holds
            the drawing and retries it, so a drawing is never switched on rows it did not
            measure.
    """
    kind = cast(str, row["kind"])
    if kind not in {"line", "bar", "table", "key_number"}:
        return None
    state = cast(dict[str, object], row["editing_state"])
    if "legacy_component_id" in state:
        if deps.legacy_draw is None:
            raise SelectionRejected(
                "version_incompatible", "The saved chart renderer is unavailable."
            )
        rows = deps.legacy_draw(state, target)
    else:
        rows = _native_rows(kind, state, target, deps)
    if not rows:
        raise SelectionRejected("value_unmatched", "The frame contains no selected observations.")
    labels = deps.labels if deps.labels is not None else _label_reads(deps)
    # `LabelReads` reads as an `EnrichmentLookup` does, through its `lookup`.
    lookup = cast("EnrichmentLookup", labels)
    try:
        projected = served_rows(lookup, labels.code_index, rows, deadline=labels.deadline)
    except GraphReadError as exc:
        if isinstance(exc, LabelsUnavailable) or graph_unavailable(exc):
            raise
        # The rows' own label fault recurs on every read of them, so it falls back.
        logger.warning(
            "component_pass component=%s target=%s label_fault=%s: %s",
            row.get("id"),
            target.version_id,
            type(exc).__name__,
            exc,
        )
        raise SelectionRejected(
            "version_incompatible", "The labels of the drawing's rows cannot be read."
        ) from exc
    return envelope_bytes(projected)


def _label_reads(deps: PassDeps) -> LabelReads:
    return LabelReads(deps.definition, timeout_seconds=deps.label_timeout_seconds)


def _native_rows(
    kind: str, state: Mapping[str, object], target: v2_versions.Version, deps: PassDeps
) -> list[dict[str, object]]:
    if "parquet" not in target.files:
        raise SelectionRejected("version_incompatible", "The published version has no frame.")
    tier, name = keeping.file_location(target, "parquet")
    selection = cast(dict[str, object], state.get("select") or {})
    with deps.reads[tier].open_reader(name) as stream:
        if "intent" in selection:
            from dfo_apis.presentation.components.chart import chart_intent, draw_chart

            return stored_rows(
                draw_chart(
                    stream,
                    version=target,
                    kind=kind,
                    intent=chart_intent(state),
                    datasets=deps.datasets,
                    stored_selection=True,
                ).rows
            )
        return read_rows(stream, kind=kind, select=selection)


def switch_component(
    *,
    deps: PassDeps,
    component_id: str,
    dataset_id: str,
    target: str,
    near_bound: list[tuple[str, int]] | None = None,
) -> str:
    """Change one drawing if the target is still the head for the state it read. A switched
    drawing whose projected rows pass `NEAR_BOUND_BYTES` is logged, and added to
    `near_bound` with its size when given."""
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
        size: int | None = None
        try:
            size = _check_draw(current, version, deps)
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
        if reason is not None:
            return "fallback"
        if size is not None and size > NEAR_BOUND_BYTES:
            if near_bound is not None:
                near_bound.append((component_id, size))
            logger.warning(
                "component_pass component=%s target=%s near_bound bytes=%d bound=%d",
                component_id,
                target,
                size,
                ROW_ENVELOPE_BYTES,
            )
        return "switched"
    raise EditConflict(component_id)


def run_component_pass(*, job: Job, deps: PassDeps) -> bool:
    """Run bounded subscription batches and resume from the durable job cursor.

    A drawing whose label read fails for its rows' own fault falls back as any refused drawing
    does, and the log names the fault (`label_fault=`). A drawing whose label read finds the
    graph unavailable (`graph_unavailable`) is held: it keeps its drawing, the log names it
    (`outcome=held`), and the scan goes on. The run logs that cause once and holds every
    later drawing that needs labels without reading again (`LabelReads`). A held or failed drawing
    keeps the cursor, so the job ends retryable and its next attempt draws only the
    drawings not yet on the target. The run ends with one `component_pass_report` line
    counting each outcome."""
    target = job.pass_version
    assert target is not None and job.kind == "component_pass"
    scan_after: int | None = None
    retry_error: Exception | None = None
    labels = deps.labels if deps.labels is not None else _label_reads(deps)
    deps = dataclasses.replace(deps, labels=labels)
    outcomes: Counter[str] = Counter()
    near_bound: list[tuple[str, int]] = []

    def report() -> None:
        logger.info(
            "component_pass_report dataset=%s target=%s %s near_bound=%d label_reads=%d graph=%s",
            job.dataset,
            target,
            " ".join(f"{outcome}={count}" for outcome, count in sorted(outcomes.items())),
            len(near_bound),
            labels.reads,
            "unavailable" if labels.down is not None else "ok",
        )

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
                report()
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
                    near_bound=near_bound,
                )
            except GraphReadError as exc:
                outcomes["held"] += 1
                first_outage = labels.down is exc
                if first_outage:
                    logger.error(
                        "component_pass target=%s graph=unavailable cause=%s: %s; holding "
                        "every later drawing that needs labels",
                        target,
                        type(exc).__name__,
                        exc,
                    )
                logger.warning(
                    "component_pass component=%s target=%s outcome=held reason=%s",
                    member.component_id,
                    target,
                    "no_label_reader"
                    if isinstance(exc, LabelsUnavailable) and exc.cause is None
                    else "graph_unavailable",
                )
                if retry_error is None:
                    retry_error = exc
            except Exception as exc:
                outcomes["failed"] += 1
                logger.error(
                    "component_pass component=%s target=%s outcome=failed error=%s",
                    member.component_id,
                    target,
                    type(exc).__name__,
                )
                if retry_error is None:
                    retry_error = exc
            else:
                outcomes[outcome] += 1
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
        self._label_timeout: float | None = None

    def __call__(
        self, *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
    ) -> None:
        assert services.copies is not None
        presentation = self._presentation_store()
        run_component_pass(
            job=job,
            deps=PassDeps(
                presentation,
                services.store,
                services.copies,
                services.reads,
                self._draw_legacy,
                definition=deps,
                label_timeout_seconds=self._label_timeout_seconds(),
            ),
        )

    def _label_timeout_seconds(self) -> float:
        """The budget of the `/v2` read's label read, `definition_timeout_seconds`."""
        with self._lock:
            if self._label_timeout is None:
                self._label_timeout = DatasetsBuildSettings.from_env().definition_timeout_seconds
            return self._label_timeout

    def _presentation_store(self) -> LiveDatasetStore:
        with self._lock:
            if self._presentation is None:
                self._presentation = LiveDatasetStore(connections=shared_pool())
            return self._presentation

    def _draw_legacy(
        self, state: Mapping[str, object], target: v2_versions.Version
    ) -> list[dict[str, object]]:
        """The rows the saved card shows on `target` (`row_projection.saved_card_rows`)."""
        store = self._presentation_store()
        with self._lock:
            if self._legacy_frames is None:
                self._legacy_frames = build_live_frame_store(
                    settings=PresentationSettings.from_env(), allowances=None
                )
            frames = self._legacy_frames.frame_store
        try:
            shown = component_shown_rows(
                component_id=cast(str, state["legacy_component_id"]),
                revision=cast(int, state["legacy_revision"]),
                revision_store=MappedRevisionStore(store=store),
                frame_store=frames,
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
        return saved_card_rows(shown)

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
