"""Runs claimed operations through the shared definition materialisation path.

The worker admits the operation itself, then calls `current.serve_current` with that estimate,
so the sync budget is not checked again and no `OperationSubmitted` is raised. The head rule is
the doors': a current head that has the request's rendering answers with no fetch, and a
rebuild records the version and advances the head, so the next GET of the dataset is a head
hit. It reuses the request resolver from `dfo_apis.datasets.execution.definition`, which resolves the
operation's subject to its served definition. A definition resolves its members as the door
does, from the identity alone. When they differ from the `member_dcids` its
operation stored, the graph changed after submission: the row fails retryable with
`upstream_version_changed`, and a resubmission resolves the new members under a new operation id.

Every write is fenced on the claim's attempt token. The materialiser's progress calls only update
the running total (`FencedProgress`), so a build with a ledger reservation writes no record. A
writer thread, started before the build and stopped after it, writes `rows_written` at once after a
change and then at most every `PROGRESS_WRITE_SECONDS`, and a write the fence refuses cancels the
run at the next chunk boundary. The head advance includes the claim as a `HeadFence`
(`DefinitionDeps.head_fence`), checked under a lock on the operation row in the head's
transaction, so a run that lost the row to another attempt raises `HeadFenceLost`, leaves the head
and the materialisation table unchanged, and ends as `OperationSuperseded`. The run's work
deadline, which the worker route sets `RUN_DEADLINE_SECONDS` after the claim time, replaces
`deps.deadline` and bounds the whole run: `serve_definition` checks it before it stores the
canonical frame and before the version record, and a run past it takes the transient path
(`WorkDeadlinePassed`). The claim's lease, `LEASE_SECONDS`, outlasts the work deadline by the time
the final writes need, and a head advance after the deadline and inside the lease is safe because
the fence refuses it once another attempt claims the row. Deterministic failures are terminal.
Transient failures release the row to `pending`, so the next delivery, the retry task the worker
route schedules or else Cloud Tasks' retry, can claim it at once. A release that finds the row
moved on ends the run as `OperationSuperseded`, so no retry is scheduled. The final attempt records
a retryable failure instead, so an identical resubmit can reset the row. Errors from parsing the
stored request or `raw_fetch_guard` take the same failure path.

A row completes only when a snapshot read of its version narrowed to the request's rendering
keys (`artifact_rendering_keys` under `settings.site`) lists an artefact other than statistics
(`rendering_servable`), the read the operations poll answers with. A render that links its
bundle as incomplete, after a failed graph label or documentation read, takes the transient
path. The completed row records the `trace.confirmed_at` the run served, the instant it
confirmed the subject head, which the poll stamps on the done manifest.

Once the row completes, a run that materialised a raw version renders from it, under the
worker's one-build ledger reservation and the run's work deadline, the groupby sums and
party-totals cuts analysis roots read within `DATASETS_RENDER_AHEAD_READ_WINDOW_SECONDS`, at most
`DATASETS_RENDER_AHEAD_PER_HEAD` of them (`render_ahead.render_ahead`), so the first reader of
the new version reads them stored. The caller polling the row can continue, and a render
that fails changes nothing the row answers. A render-ahead operation, which a rebuild on a request
thread queues (`operations.render_ahead_queue`), runs that render ahead from the head it names
and completes naming that head, with no family; it serves nothing. A renewal operation, which a
read of a working-tier file near the end of its retention queues (`operations.renewal`), renews
that file and completes naming the version that links it. A move facts refill, which a render
that left a file's move facts unread or an analysis root read that found them unread queues
(`operations.move_facts_refill`), reads and stores those facts with no render and completes
naming the version that links the file. A move facts sweep, which a process that opens a
release ensures for the stamp it serves (`operations.move_facts_sweep`), reads the facts of
the files callers read in the last week, one after another as a refill reads one
(`sweep_move_facts`), records after each where its next run resumes
(`OperationStore.record_resume_state`), and completes naming no version
(`OperationStore.finish`). Before each file it hands its slot back when a mint, export or head
check waits, or its work deadline nears, by moving its row to a new submission
(`OperationStore.resubmit`) and raising `OperationRequeued`, which the worker route schedules.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime, timedelta
from enum import StrEnum
from typing import NoReturn

from dfo_apis.datasets.admission.admission import (
    refuse_async_over_ceiling,
    sync_estimate,
)
from dfo_apis.datasets.execution.definition import (
    classify_definition_exception,
    resolve_spec_requests,
)
from dfo_apis.datasets.frames.default_enrichment import resolve_enrichment
from dfo_apis.datasets.identities.adapter import family_basis, identity_composite
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import artifact_rendering_keys
from dfo_apis.datasets.runtime.timings import collecting, door_call
from dfo_apis.datasets.serving.heads.current import (
    serve_current,
)
from dfo_apis.datasets.serving.heads.render_ahead import render_ahead
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS, RUN_DEADLINE_SECONDS
from dfo_apis.datasets.serving.operations.move_facts_sweep import (
    SWEEP_DEFERRED_MAX,
    SWEEP_HELD_TRIES,
    SWEEP_INDEX_WAIT,
    SWEEP_MARKER,
    SWEEP_MAX_FILES,
    SWEEP_MAX_RESTARTS,
    SWEEP_PAGE_FILES,
    SWEEP_RETRY_SECONDS,
    SWEEP_WINDOW,
    SWEEP_YIELD_BUDGET,
    SweepEnding,
    SweepProgress,
    SweptFile,
    SweptFiles,
    sweep_stamp,
)
from dfo_apis.datasets.serving.operations.render_ahead_queue import (
    RENDER_AHEAD_MARKER,
    render_ahead_head,
)
from dfo_apis.datasets.serving.operations.renewal import (
    RENEW_MARKER,
    renew_location,
    renewal_target,
)
from dfo_apis.datasets.serving.operations.store import Operation, OperationStore
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_SUBMIT_RETRY_AFTER_MS,
    member_dcids,
    request_identity_member_dcids,
    request_identity_subject_id,
)
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
    trace_confirmed_at,
)
from dfo_apis.datasets.serving.reads.move_facts_refill import (
    REFILL_BUDGET_S,
    REFILL_MARKER,
    FactsNamesUnread,
    FactsUnread,
    FactsUnreadable,
    RefillOutcome,
    RefillTarget,
    refill_move_facts,
    refill_target,
)
from dfo_apis.datasets.serving.reads.snapshots import rendering_servable
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.wire.records.versions import HeadFence, HeadFenceLost
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.artifacts.errors import ArtifactInventoryError, ArtifactWriteError
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.vocabulary.errors import UpstreamVersionChangedError
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled, RowProgress
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY, trace_family
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import log_problem

logger = logging.getLogger(__name__)


class _MembersChanged(UpstreamVersionChangedError):
    """The definition resolves to members other than the ones its operation stored. It is a
    retryable failure the worker records at once, since another attempt reads the same graph."""

    def __init__(self, *, subject_id: str, stored: tuple[str, ...], resolved: tuple[str, ...]):
        super().__init__(
            f"{subject_id!r} resolves {len(resolved)} member(s) now, not the {len(stored)} its "
            "operation was submitted with; the graph changed after submission, so submit the "
            "request again"
        )


class OperationSuperseded(Exception):
    """Raised when this attempt loses its fence before finishing.

    A newer attempt owns the row, or the row is terminal. The worker app answers 2xx and writes
    nothing further for this attempt.
    """


class _RenderingNotServable(RuntimeError):
    """The completed render did not leave any servable artefact under the request's rendering key.
    It is unclassified, so it takes the transient path."""


class OperationRequeued(Exception):
    """Raised when a run handed its row to a later delivery under a new submission
    (`OperationStore.resubmit`), as a move facts sweep that yields does. The worker app
    schedules that submission's task `delay_seconds` ahead and answers 2xx."""

    def __init__(self, *, submission_count: int, delay_seconds: int) -> None:
        super().__init__(f"requeued as submission {submission_count}, {delay_seconds} s ahead")
        self.submission_count = submission_count
        self.delay_seconds = delay_seconds


class OperationTransientFailure(Exception):
    """Raised for unclassified or retryable failures before the final attempt, prompting a
    Cloud Tasks retry. The original exception is `__cause__`.
    """


# The most often the progress writer writes (`FencedProgress`): the shortest interval a caller
# polls a running operation (`OPERATION_SUBMIT_RETRY_AFTER_MS`, 1.5 s), so no poll sees a total
# staler than the one it could have read, and a lost fence stops the build within this and one
# chunk.
PROGRESS_WRITE_SECONDS = OPERATION_SUBMIT_RETRY_AFTER_MS / 1000


class FencedProgress(RowProgress):
    """The progress of one operation run. `add` updates the running total in memory and stops
    the build once the fence flag is set (`RowProgress.raise_if_cancelled`). It writes nothing,
    so a build with a ledger reservation waits on no record.

    While `writing` runs, one writer thread writes the latest total, fenced on the claim's
    attempt token: at once after a change, then at most every `interval` seconds, the totals
    added in between written as one. A write the fence refuses sets the flag, so the build stops
    at the first chunk after it, within `interval` and one chunk of the attempt losing the row.
    A store failure is logged and the next write tries again. One writer orders the writes, so
    the stored total never moves backwards. The writer's last write, of the final total, runs as
    `writing` ends, after the build has given its reservation back."""

    def __init__(
        self,
        *,
        operation: Operation,
        operation_store: OperationStore,
        subject_id: str | None,
        interval: float,
    ) -> None:
        super().__init__()
        self._operation = operation
        self._operation_store = operation_store
        self._subject_id = subject_id
        self._interval = interval
        self._changed = threading.Event()
        self._stopping = threading.Event()
        self._written = 0

    def add(self, rows: int) -> None:
        super().add(rows)
        self._changed.set()

    @contextmanager
    def writing(self) -> Generator[None]:
        """Run the writer thread for the block, and write the final total as it ends."""
        writer = threading.Thread(
            target=self._write_changes, name=f"progress-{self._operation.id}", daemon=True
        )
        writer.start()
        try:
            yield
        finally:
            self._stopping.set()
            self._changed.set()
            writer.join()

    def _write_changes(self) -> None:
        """Write the latest total after each change, at most every `interval` seconds, until
        `writing` ends or the fence refuses a write. A thread starts with an empty context, so
        it has no ledger reservation, regardless of the build reservation."""
        while True:
            self._changed.wait()
            self._changed.clear()
            stopping = self._stopping.is_set()
            self._write_latest()
            if stopping or self.cancelled:
                return
            self._stopping.wait(self._interval)

    def _write_latest(self) -> None:
        rows_written = self.value
        if rows_written == self._written:
            return
        try:
            written = self._operation_store.progress(
                self._operation.id,
                attempt=self._operation.attempt_count,
                rows_written=rows_written,
            )
        except Exception:
            logger.warning(
                "Datasets operation %r: progress write failed; the next write tries again",
                self._operation.id,
                exc_info=True,
            )
            return
        self._written = rows_written
        if written is None:
            logger.warning(
                "Datasets operation %r (subject_id=%r): attempt %d no longer owns the row; "
                "cancelling the run",
                self._operation.id,
                self._subject_id,
                self._operation.attempt_count,
            )
            self.cancel()


def run_operation(
    *,
    operation: Operation,
    deps: DefinitionDeps,
    operation_store: OperationStore,
    deadline: float | None = None,
    is_final_attempt: bool = False,
) -> None:
    """Runs a caller-claimed operation in `running` state.

    `deadline` is the run's absolute monotonic work deadline. It replaces `deps.deadline`, which
    bounds SDMX and member reads and the ledger reservation wait, and becomes the serve
    dependencies' `work_deadline`, checked before every write.

    Completes or fails the row, or releases it and raises `OperationTransientFailure` for a
    transient error before the final attempt. Each run takes its bound release's coverage
    snapshot before resolving requests. It re-estimates against that snapshot and records the
    estimate. The fresh estimate sizes `raw_fetch_guard` and checks async row and request limits
    before fetching. `over_ceiling` is terminal.

    The row completes only when the request's rendering is servable (`rendering_servable`).
    Otherwise the run is a transient failure, so a final attempt fails it with `internal_error`.

    Deterministic failures set `retryable=False`. A run that meets a takedown's block or a
    withdrawn version fails at once with `snapshot_revoked` and `retryable=True`, so the same
    request can build once the block is lifted and the source corrected. A definition whose members differ from the
    operation's `member_dcids` fails at once with `upstream_version_changed` and
    `retryable=True`. A final transient or unclassified failure sets
    `retryable=True`, using the classified code or `internal_error`. A failure whose
    classification raises fails the row at once with `internal_error` and `retryable=True`, so
    an identical resubmit can reset it. Raises `OperationSuperseded`
    if the estimate record, a progress write, or the head advance loses its fencing token. Cancellation stops work
    at the next chunk boundary.
    """
    if (target := renewal_target(operation.request_identity)) is not None:
        if deadline is not None:
            deps = dataclasses.replace(deps, deadline=deadline, work_deadline=deadline)
        _run_renewal(
            operation,
            digest=target[0],
            queued_stored_at=target[1],
            deps=deps,
            store=operation_store,
            is_final_attempt=is_final_attempt,
        )
        return
    if (refill := refill_target(operation.request_identity)) is not None:
        if deadline is not None:
            deps = dataclasses.replace(deps, deadline=deadline, work_deadline=deadline)
        _run_move_facts_refill(
            operation,
            target=refill,
            deps=deps,
            store=operation_store,
            is_final_attempt=is_final_attempt,
        )
        return
    if (stamp := sweep_stamp(operation.request_identity)) is not None:
        if deadline is not None:
            deps = dataclasses.replace(deps, deadline=deadline, work_deadline=deadline)
        _run_move_facts_sweep(
            operation,
            stamp=stamp,
            deps=deps,
            store=operation_store,
            is_final_attempt=is_final_attempt,
        )
        return
    if (head := render_ahead_head(operation.request_identity)) is not None:
        if deadline is not None:
            deps = dataclasses.replace(deps, deadline=deadline, work_deadline=deadline)
        _run_render_ahead(
            operation,
            head_content_version=head,
            deps=deps,
            store=operation_store,
            is_final_attempt=is_final_attempt,
        )
        return
    deps = dataclasses.replace(
        deps, head_fence=HeadFence(operation_id=operation.id, attempt=operation.attempt_count)
    )
    if deadline is not None:
        deps = dataclasses.replace(deps, deadline=deadline, work_deadline=deadline)
    # For log lines only. The run reads the subject again inside its failure classification.
    logged_subject_id = logged_subject(operation)
    row_progress = FencedProgress(
        operation=operation,
        operation_store=operation_store,
        subject_id=logged_subject_id,
        interval=PROGRESS_WRITE_SECONDS,
    )
    # The raw version a rebuild in the run materialised, which the render ahead renders from.
    materialised: list[str] = []
    try:
        # Keep request parsing and guard checks inside the failure-classification path.
        subject_id = request_identity_subject_id(operation.request_identity)
        options = MintOptions.model_validate(operation.options)

        def _run(coverage_snapshot: CoverageSnapshot) -> Manifest:
            # Use one index/stamp snapshot for estimation, recording, and materialisation.
            if not subject_id.startswith("spec_"):
                raise ValueError(
                    f"operation {operation.id!r} names subject_id {subject_id!r}, which is "
                    "not spec_-prefixed"
                )
            metrics = current_metrics.get()
            started = time.perf_counter()
            stored, requests = resolve_spec_requests(spec_id=subject_id, deps=deps)
            if metrics is not None:
                metrics.fields["input_resolution_ms"] = round(
                    (time.perf_counter() - started) * 1000
                )
            _check_members_unchanged(
                subject_id,
                stored=request_identity_member_dcids(operation.request_identity),
                resolved=member_dcids([request.stat_var for request in requests]),
            )
            estimate = sync_estimate(
                requests,
                index=coverage_snapshot.index,
                member_concurrency=deps.member_concurrency,
                composite=identity_composite(
                    MemberQuery(stored.identity), code_index=deps.code_index
                ),
            )
            recorded = operation_store.record_estimate(
                operation.id, attempt=operation.attempt_count, estimate=estimate
            )
            if recorded is None:
                row_progress.cancel()
            row_progress.raise_if_cancelled()
            refuse_async_over_ceiling(
                estimate,
                async_max_rows=deps.settings.async_max_rows,
                async_max_requests=deps.settings.async_max_requests,
            )
            with (
                row_progress.writing(),
                door_call("worker", logger=logger) as call,
                collecting(call.timings),
            ):
                return serve_current(
                    stored,
                    resolve_requests=lambda: requests,
                    options=options,
                    trigger="worker",
                    deps=deps,
                    trace_id=None,
                    admitted=estimate,
                    coverage_snapshot=coverage_snapshot,
                    progress=row_progress,
                    on_materialised=materialised.append,
                )

        manifest = _run(deps.coverage.snapshot())
        completed_subject_id = manifest.definition.spec_id
        if options.enrichment is not None:
            # The serve resolved the default enrichment against the version it built.
            options = resolve_enrichment(options, coverage=manifest.coverage)
        keys = artifact_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        )
        if not rendering_servable(
            subject_id=completed_subject_id,
            content_version=manifest.content_version,
            rendering_keys=keys,
            snapshot_reader=deps.snapshot_reader,
            now=deps.now,
            settings=deps.settings,
        ):
            raise _RenderingNotServable(
                f"subject_id={completed_subject_id!r} content_version="
                f"{manifest.content_version!r} has no servable artifact under rendering "
                f"keys {keys!r}"
            )
        # The member-resolution inputs the run's family was resolved under, the ones its head
        # advance recorded, read here so the completion below has nothing left to raise.
        basis = family_basis(deps)
    except (MaterialisationCancelled, HeadFenceLost) as exc:
        logger.warning(
            "Datasets operation %r (subject_id=%r): attempt %d stopped writing; the row "
            "belongs to another attempt or is no longer running",
            operation.id,
            logged_subject_id,
            operation.attempt_count,
        )
        raise OperationSuperseded(str(exc)) from exc
    except Exception as exc:
        # The run classifies outside any request, so it binds the endpoint its refusals map under.
        try:
            with bound_registry_endpoint("datasets.mint"):
                spec = classify_definition_exception(exc)
        except Exception:
            # A failure the classifier cannot render, as one whose code the registry maps on no
            # status under `datasets.mint`, would otherwise leave the row running.
            logger.exception(
                "Datasets operation %r (subject_id=%r): classifying its failure %r raised; "
                "marking it failed (internal_error)",
                operation.id,
                logged_subject_id,
                exc,
            )
            operation_store.fail(
                operation.id,
                attempt=operation.attempt_count,
                refusal_code="internal_error",
                retryable=True,
            )
            return
        if spec is not None:
            # Classifiers log nothing, so the run logs the line the problem names.
            log_problem(spec, exc, logger=logger, context="datasets")
        # A retry of the task would meet the same graph or the same takedown, and a later
        # submission may not, once the graph is corrected or the block lifted. So the row ends now
        # and stays retryable. The poll answers the refusal's own flag (`meta.OperationFailed`).
        ends_retryable = isinstance(exc, (_MembersChanged, SnapshotRevoked))
        if spec is not None and (not spec.retryable or ends_retryable):
            logger.info(
                "Datasets operation %r (subject_id=%r) failed without a retry (%s): %s",
                operation.id,
                logged_subject_id,
                spec.code,
                exc,
            )
            operation_store.fail(
                operation.id,
                attempt=operation.attempt_count,
                refusal_code=spec.code,
                retryable=ends_retryable or spec.retryable,
                refusal=spec,
            )
            return
        if is_final_attempt:
            code = spec.code if spec is not None else "internal_error"
            logger.warning(
                "Datasets operation %r (subject_id=%r) failed transiently on its last "
                "attempt; marking it failed (%s) rather than leaving it for a retry that "
                "will never come: %r",
                operation.id,
                logged_subject_id,
                code,
                exc,
            )
            operation_store.fail(
                operation.id,
                attempt=operation.attempt_count,
                refusal_code=code,
                retryable=True,
            )
            return
        logger.warning(
            "Datasets operation %r (subject_id=%r) failed transiently, releasing it for the "
            "next retry to claim immediately: %r",
            operation.id,
            logged_subject_id,
            exc,
        )
        _release_for_retry(operation, store=operation_store, exc=exc)

    completed = operation_store.complete(
        operation.id,
        attempt=operation.attempt_count,
        subject_id=completed_subject_id,
        content_version=manifest.content_version,
        confirmed_at=trace_confirmed_at(manifest.trace),
        family=trace_family(manifest.trace),
        basis=basis,
    )
    if completed is None:
        # The operation row has moved on. Its durable artefact has no operation reference.
        logger.error(
            "Datasets operation %r: materialisation for subject_id=%r "
            "content_version=%r completed successfully, but the operation row was no "
            "longer 'running' by the time this call tried to record it; the artifact "
            "needs no cleanup (content-addressed), but no operation row names it now",
            operation.id,
            completed_subject_id,
            manifest.content_version,
        )
        return
    if materialised:
        _render_ahead(completed_subject_id, head_content_version=materialised[-1], deps=deps)


def _run_renewal(
    operation: Operation,
    *,
    digest: str,
    queued_stored_at: datetime,
    deps: DefinitionDeps,
    store: OperationStore,
    is_final_attempt: bool,
) -> None:
    """Run a renewal operation a read queued (`operations.renewal`): renew the location it
    names (`renewal.renew_location`), then complete the row naming the version that links it,
    with no family. A store or write failure, or a full ledger reservation (`MintBackpressure`,
    `MintBackgroundDeclined` included), before the operation's last attempt releases the row
    and raises `OperationTransientFailure`, so Cloud Tasks delivers it again; on the last
    attempt, and for any other failure, it fails the row retryable, which a later read within
    the margin queues again."""
    identity = operation.request_identity
    subject_id = request_identity_subject_id(identity)
    content_version = str(identity["content_version"])
    try:
        renewed = renew_location(
            subject_id=subject_id,
            content_version=content_version,
            digest=digest,
            queued_stored_at=queued_stored_at,
            deps=deps,
        )
        basis = family_basis(deps)
    except Exception as exc:
        logger.warning(
            "Datasets operation %r (subject_id=%r): renewing %r failed",
            operation.id,
            subject_id,
            digest,
            exc_info=True,
        )
        transient = isinstance(
            exc,
            (
                DatasetsStoreUnavailable,
                MintBackpressure,
                ArtifactWriteError,
                ArtifactInventoryError,
            ),
        )
        if transient and not is_final_attempt:
            _release_for_retry(operation, store=store, exc=exc)
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    logger.info(
        "Datasets operation %r: %s %r",
        operation.id,
        "copied a renewal of" if renewed else "copied nothing for",
        digest,
    )
    store.complete(
        operation.id,
        attempt=operation.attempt_count,
        subject_id=subject_id,
        content_version=content_version,
        confirmed_at=deps.now(),
        family=UNKNOWN_FAMILY,
        basis=basis,
    )


def _run_move_facts_refill(
    operation: Operation,
    *,
    target: RefillTarget,
    deps: DefinitionDeps,
    store: OperationStore,
    is_final_attempt: bool,
) -> None:
    """Run a move facts refill (`operations.move_facts_refill`): read and store the facts of
    the link it names, then complete the row naming the version that links it, with no
    family. A read that no later delivery makes (`FactsUnreadable`) is logged with its reason
    and completes the row with nothing stored. Any other failure, a read that ended unread
    (`FactsUnread`), a store failure and a ledger reservation declined for contention
    (`MintBackgroundDeclined`) among them, hands the row back to Cloud Tasks
    (`_release_for_retry`), which delivers it after its backoff; on the last delivery the row
    completes with nothing stored. A completed row is terminal for its id, which the next
    catalogue build moves, so the next analysis root read under that build queues the refill
    once more. A worker serving another code index than the row's stamp names
    (`RefillOutcome.OTHER_INDEX`) fails it retryable, which the next analysis root read that
    lists the file unread resets (`move_facts_refill.ensure_refill`)."""
    identity = operation.request_identity
    subject_id = request_identity_subject_id(identity)
    content_version = str(identity["content_version"])
    try:
        outcome = refill_move_facts(
            subject_id=subject_id,
            content_version=content_version,
            target=target,
            deps=deps,
        )
    except FactsUnreadable as unreadable:
        logger.warning(
            "Datasets operation %r (subject_id=%r): move facts unreadable (%s): %s",
            operation.id,
            subject_id,
            unreadable.reason,
            unreadable,
        )
        outcome = None
    except Exception as exc:
        logger.warning(
            "Datasets operation %r (subject_id=%r): refilling move facts failed",
            operation.id,
            subject_id,
            exc_info=True,
        )
        if not is_final_attempt:
            _release_for_retry(operation, store=store, exc=exc)
        outcome = None
    if outcome is not None:
        logger.info("Datasets operation %r: move facts refill %s", operation.id, outcome.value)
    if outcome is RefillOutcome.OTHER_INDEX:
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    store.complete(
        operation.id,
        attempt=operation.attempt_count,
        subject_id=subject_id,
        content_version=content_version,
        confirmed_at=deps.now(),
        family=UNKNOWN_FAMILY,
        basis=family_basis(deps),
    )


SWEEP_FILE_RESERVE_S = REFILL_BUDGET_S + 15.0
"""The least of a run's work deadline a move facts sweep keeps before it starts another file:
one refill's budget and the writes after it."""

BACKGROUND_MARKERS = (REFILL_MARKER, SWEEP_MARKER, RENEW_MARKER, RENDER_AHEAD_MARKER)
"""The markers of the operations a move facts sweep does not hand its slot back to. Every other
operation is a mint, an export or a head check (`operation_kind`)."""


class SweptFileClass(StrEnum):
    """How a sweep's read of one file ended, which decides what the sweep does next
    (`swept_file_class`). `STORED`: it stored the file's facts, or that it has none. `OWN`: an
    outcome that proves the file itself is at fault, so the sweep passes the file and leaves it
    to the lazy refill. `ENVIRONMENT`: a store, graph or ledger failed or declined, which says
    nothing of the file, so the sweep backs off with the file still ahead of it. `HELD`: any
    other end, a read past its budget and every exception the taxonomy does not name among
    them, which a large file and a store failing in a way nobody listed both cause, so the sweep
    defers the file for another try (`SweepProgress.deferred`)."""

    STORED = "stored"
    OWN = "own"
    ENVIRONMENT = "environment"
    HELD = "held"


_OWN_REASONS = frozenset({"gone", "over_ledger", "fold_ceiling"})
"""The `FactsUnreadable` reasons that prove the file itself is at fault."""


def swept_file_class(failure: Exception | None, *, stored: bool = True) -> SweptFileClass:
    """The class of a sweep's read of one file that raised `failure`, or that raised nothing
    and `stored` its facts or found nothing to read (`RefillOutcome.NOTHING`). The one
    taxonomy of a swept file's outcome:

    - `OWN`, a closed list: the file is gone, prices past the ledger or folds past the
      ceiling (`FactsUnreadable`), or there is nothing to read.
    - `ENVIRONMENT`: a store failure (`DatasetsStoreUnavailable`), a failed read of the names
      the facts ask (`FactsNamesUnread`), as when the graph is out, and a declined ledger
      reservation (`MintBackpressure`).
    - `HELD`: everything else, a read past its budget (`FactsPastBudget`) and any exception
      not named above, as a storage 403 or 503, a transport error or a pool timeout.
    """
    if failure is None:
        return SweptFileClass.STORED if stored else SweptFileClass.OWN
    if isinstance(failure, FactsUnreadable) and failure.reason in _OWN_REASONS:
        return SweptFileClass.OWN
    if isinstance(failure, DatasetsStoreUnavailable | FactsNamesUnread | MintBackpressure):
        return SweptFileClass.ENVIRONMENT
    return SweptFileClass.HELD


class SweepOutcome(StrEnum):
    """How a sweep run ended. `FINISHED`: it passed every selected file and settled every deferred
    one, having stored a file or deferred none it passed. `UNPROVEN`: it reached the end that way
    having stored nothing while it passed deferred files, so nothing shows the files were at
    fault. `YIELDED`: a mint, export or head check waited, so it handed its slot back.
    `BACKOFF`: a store, graph or ledger failed, or a deferred file failed again with nothing
    stored since, so it handed its slot back with the file still ahead of it or deferred.
    `DEADLINE`: too little of its work deadline remained for another file. `OTHER_INDEX`: the
    worker serves another stamp, so it read nothing."""

    FINISHED = "finished"
    UNPROVEN = "unproven"
    YIELDED = "yielded"
    BACKOFF = "backoff"
    DEADLINE = "deadline"
    OTHER_INDEX = "other_index"


@dataclasses.dataclass(frozen=True)
class SweepResult:
    """A sweep run's outcome, the progress it stopped at, what it did to the files it reached
    (stored their facts, left them to the lazy refill, deferred them for another try), for a
    backoff the name of what failed (`cause`), and whether the pass stopped at
    `SWEEP_MAX_FILES` with files still to select (`capped`)."""

    outcome: SweepOutcome
    progress: SweepProgress
    refilled: int = 0
    unread: int = 0
    deferred: int = 0
    cause: str = ""
    capped: bool = False


def sweep_move_facts(
    *,
    stamp: str,
    deps: DefinitionDeps,
    swept_files: SweptFiles | None,
    progress: SweepProgress,
    waiting: Callable[[], bool],
    record: Callable[[SweepProgress], None],
    deadline: float | None,
    monotonic: Callable[[], float] = time.monotonic,
) -> SweepResult:
    """Read and store the move facts of the files `swept_files` selects for `stamp` after
    `progress`'s cursor, a page of `SWEEP_PAGE_FILES` at a time and none when it is `None`, in
    this process (`refill_move_facts`), until every one is read, `waiting` says a mint, export
    or head check waits, or less than `SWEEP_FILE_RESERVE_S` remains before `deadline` on
    `monotonic`. `record` stores the progress after each file the sweep passes or settles.
    `OTHER_INDEX`, reading nothing, when `stamp` is not the facts stamp of the code index and
    release `deps` serve. See `operations.move_facts_sweep`.

    What each file's read does next follows its class (`swept_file_class`). A `STORED` or
    `OWN` file is passed, an `OWN` one logged with what ended it. A `HELD` file is passed and
    deferred for another try (`SweepProgress.deferred`). The deferred files are tried again
    once the selection ends, and before a new file is read while `SWEEP_DEFERRED_MAX` are
    deferred. A deferred file whose read is deferred again is passed when the sweep has stored
    a file since it was deferred, which shows the stores answer, or once it has been tried
    `SWEEP_HELD_TRIES` times; else the run backs off, its tries counted. An `ENVIRONMENT` read,
    or a store failure of the selection, of `waiting` or of `record`, ends the run with
    `BACKOFF`, the cursor still before the file. A run that reaches the end having stored
    nothing in the whole sweep while it passed deferred files ends `UNPROVEN`. A pass that
    reaches `SWEEP_MAX_FILES` selects one more file to learn whether any is left
    (`SweepResult.capped`)."""
    if stamp != deps.facts_stamp:
        return SweepResult(outcome=SweepOutcome.OTHER_INDEX, progress=progress)
    refilled = unread = deferred = 0
    capped = False

    def result(outcome: SweepOutcome, cause: str = "") -> SweepResult:
        return SweepResult(
            outcome=outcome,
            progress=progress,
            refilled=refilled,
            unread=unread,
            deferred=deferred,
            cause=cause,
            capped=capped,
        )

    def stopping() -> SweepOutcome | None:
        if deadline is not None and monotonic() > deadline - SWEEP_FILE_RESERVE_S:
            return SweepOutcome.DEADLINE
        if waiting():
            return SweepOutcome.YIELDED
        return None

    def settle_held() -> SweepResult | None:
        """Try each deferred file again, and return the result the run ends with, if any."""
        nonlocal progress, refilled, unread
        for held in progress.deferred:
            if (stop := stopping()) is not None:
                return result(stop)
            verdict, reason = _read_swept_file(held.file, stamp=stamp, deps=deps)
            if verdict is SweptFileClass.ENVIRONMENT:
                return result(SweepOutcome.BACKOFF, reason)
            if verdict is SweptFileClass.HELD:
                again = progress.retried(held)
                if progress.stored == held.stored and again.tries < SWEEP_HELD_TRIES:
                    # Nothing stored since it was deferred, so nothing shows the stores answer.
                    progress = progress.holding(held, again)
                    record(progress)
                    return result(SweepOutcome.BACKOFF, reason)
                unread += 1
                _log_swept_file(
                    held.file, f"left to the lazy refill after {again.tries} tries ({reason})"
                )
                progress = progress.settled(held, stored=False, held_passed=True)
            elif verdict is SweptFileClass.STORED:
                refilled += 1
                progress = progress.settled(held, stored=True)
            else:
                unread += 1
                _log_swept_file(held.file, f"left to the lazy refill ({reason})")
                progress = progress.settled(held, stored=False)
            record(progress)
        return None

    def sweep() -> SweepResult:
        nonlocal progress, refilled, unread, deferred, capped
        selected_all = swept_files is None
        while not selected_all:
            assert swept_files is not None
            limit = min(SWEEP_PAGE_FILES, SWEEP_MAX_FILES - progress.files)
            if limit <= 0:
                # Selecting one more file shows whether a pass stopped at the cap or ran out.
                capped = bool(
                    swept_files.select(
                        stamp=stamp,
                        since=deps.now() - SWEEP_WINDOW,
                        after=progress.cursor,
                        limit=1,
                    )
                )
                break
            files = swept_files.select(
                stamp=stamp,
                since=deps.now() - SWEEP_WINDOW,
                after=progress.cursor,
                limit=limit,
            )
            selected_all = len(files) < limit
            for file in files:
                if len(progress.deferred) >= SWEEP_DEFERRED_MAX and (ended := settle_held()):
                    return ended
                if (stop := stopping()) is not None:
                    return result(stop)
                verdict, reason = _read_swept_file(file, stamp=stamp, deps=deps)
                if verdict is SweptFileClass.ENVIRONMENT:
                    return result(SweepOutcome.BACKOFF, reason)
                if verdict is SweptFileClass.HELD:
                    deferred += 1
                    _log_swept_file(file, f"held for another try ({reason})")
                elif verdict is SweptFileClass.STORED:
                    refilled += 1
                else:
                    unread += 1
                    _log_swept_file(file, f"left to the lazy refill ({reason})")
                progress = progress.passed(
                    file,
                    stored=verdict is SweptFileClass.STORED,
                    held=verdict is SweptFileClass.HELD,
                )
                record(progress)
        if (ended := settle_held()) is not None:
            return ended
        if progress.stored == 0 and progress.held_passed > 0:
            return result(SweepOutcome.UNPROVEN)
        return result(SweepOutcome.FINISHED)

    try:
        return sweep()
    except DatasetsStoreUnavailable as exc:
        # The selection, the check for waiting work or a write of the progress failed.
        return result(SweepOutcome.BACKOFF, type(exc).__name__)


def _read_swept_file(
    file: SweptFile, *, stamp: str, deps: DefinitionDeps
) -> tuple[SweptFileClass, str]:
    """Read and store the facts of `file` (`_refill_file`), and return the read's class
    (`swept_file_class`) and what ended it, for the log: the reason of a `FactsUnreadable`,
    else the name of the exception, or `nothing to read`. An exception the taxonomy does not
    name is logged with its traceback."""
    try:
        stored = _refill_file(file, stamp=stamp, deps=deps)
    except Exception as exc:
        verdict = swept_file_class(exc)
        if not isinstance(exc, FactsUnreadable | FactsUnread | DatasetsStoreUnavailable):
            logger.warning(
                "Datasets move facts sweep: %r %r file %r failed",
                file.subject_id,
                file.content_version,
                file.artifact_digest,
                exc_info=True,
            )
        reason = exc.reason if isinstance(exc, FactsUnreadable) else type(exc).__name__
        return verdict, reason
    verdict = swept_file_class(None, stored=stored)
    return verdict, "stored" if stored else "nothing to read"


def _log_swept_file(file: SweptFile, what: str) -> None:
    logger.warning(
        "Datasets move facts sweep: %r %r file %r %s",
        file.subject_id,
        file.content_version,
        file.artifact_digest,
        what,
    )


def _refill_file(file: SweptFile, *, stamp: str, deps: DefinitionDeps) -> bool:
    """Read the facts of `file` under `stamp` through each link of its version that links it
    (`refill_move_facts`), and whether one stored them. A link that keeps other bytes, states
    no move facts or is keyed under another enrichment refills nothing."""
    stored = False
    for location in deps.snapshot_reader.read_artifact_locations(
        file.subject_id, file.content_version
    ):
        if location.artifact_digest != file.artifact_digest:
            continue
        outcome = refill_move_facts(
            subject_id=file.subject_id,
            content_version=file.content_version,
            target=RefillTarget(
                rendering_key=location.rendering_key,
                artifact_digest=file.artifact_digest,
                stamp=stamp,
            ),
            deps=deps,
        )
        stored = stored or outcome is RefillOutcome.STORED
    return stored


def _run_move_facts_sweep(
    operation: Operation,
    *,
    stamp: str,
    deps: DefinitionDeps,
    store: OperationStore,
    is_final_attempt: bool,
) -> None:
    """Run a move facts sweep (`operations.move_facts_sweep`) under the run's work deadline from
    the progress its row records (`SweepProgress`), recording it after each file it passes and
    handing its slot back before each file when a mint, export or head check waits
    (`OperationStore.foreground_waiting`), until it has spent `SWEEP_YIELD_BUDGET` handed back.

    A sweep that reaches the end of its files, or `SWEEP_MAX_FILES` of them, finishes its row
    naming no version and records how it ended (`SweepEnding`) in the same statement
    (`_finish_sweep`). One that yielded, backed off a store, graph or ledger
    (`SweepOutcome.BACKOFF`), ran short of its deadline, or that this worker read nothing of
    because it serves another stamp moves its row to a new submission with its progress in the
    same statement (`OperationStore.resubmit`), so none spends an attempt, and raises
    `OperationRequeued`: the worker app schedules it `SWEEP_RETRY_SECONDS` ahead, or at once
    after a deadline. The time a yield or a backoff waits counts against `SWEEP_YIELD_BUDGET`. A
    backoff once it is spent, and a sweep of another stamp than the worker's older than
    `SWEEP_INDEX_WAIT`, fail the row retryable, which the next listing of a due file resets
    (`move_facts_sweep.recover_sweep`). A sweep that ends `UNPROVEN`, having stored nothing
    while it passed deferred files, records a new sweep's progress and fails the row retryable, so
    the next reset sweeps every file again, at most `SWEEP_MAX_RESTARTS` times; the pass after
    them finishes the row and logs the deferred files it passed. A failure the sweep does not
    classify, as a resubmit the store refuses, takes the transient path, and on the last attempt
    fails the row retryable the same way.

    A foreground row that counts as waiting but whose task is gone, until the operation
    deadline stops counting it, makes each run yield at once, so it can spend the whole yield
    budget with no file read. The budget bounds that to an hour. Past it the sweep reads on
    and only stops yielding."""

    def record(progress: SweepProgress) -> None:
        if (
            store.record_resume_state(
                operation.id, attempt=operation.attempt_count, resume_state=progress.to_json()
            )
            is None
        ):
            raise OperationSuperseded(f"operation {operation.id!r} moved on while it swept")

    progress = SweepProgress.of(operation.resume_state)
    may_yield = True
    try:
        if progress.yielding:
            # The row was resubmitted when it yielded, so the time since is its wait.
            waited = (operation.read_at - operation.submitted_at).total_seconds()
            progress = dataclasses.replace(
                progress,
                yielded_seconds=progress.yielded_seconds + max(0.0, waited),
                yielding=False,
            )
            record(progress)
        may_yield = progress.yielded_seconds < SWEEP_YIELD_BUDGET.total_seconds()
        result = sweep_move_facts(
            stamp=stamp,
            deps=deps,
            swept_files=deps.swept_files,
            progress=progress,
            waiting=(
                (lambda: store.foreground_waiting(background_markers=BACKGROUND_MARKERS))
                if may_yield
                else (lambda: False)
            ),
            record=record,
            deadline=deps.work_deadline,
        )
    except OperationSuperseded:
        raise
    except Exception as exc:
        logger.warning(
            "Datasets operation %r: the move facts sweep of stamp %r failed",
            operation.id,
            stamp,
            exc_info=True,
        )
        if not is_final_attempt:
            _release_for_retry(operation, store=store, exc=exc)
        _fail_sweep(operation, store=store)
        return
    outcome = result.outcome
    logger.info(
        "datasets_move_facts_sweep operation=%s stamp=%s outcome=%s cause=%s refilled=%d "
        "unread=%d deferred=%d held=%d passed=%d stored=%d yielded_s=%.0f yields=%s",
        operation.id,
        stamp,
        outcome.value,
        result.cause or "-",
        result.refilled,
        result.unread,
        result.deferred,
        len(result.progress.deferred),
        result.progress.files,
        result.progress.stored,
        result.progress.yielded_seconds,
        "on" if may_yield else "spent",
    )
    if outcome is SweepOutcome.FINISHED:
        ending = SweepEnding.FILE_CAP if result.capped else SweepEnding.COMPLETE
        _finish_sweep(operation, stamp=stamp, store=store, progress=result.progress, ending=ending)
        return
    if outcome is SweepOutcome.UNPROVEN and result.progress.restarts >= SWEEP_MAX_RESTARTS:
        logger.warning(
            "Datasets move facts sweep of stamp %r stored nothing on its pass %d, so it "
            "finishes and leaves its %d held files to the lazy refill: %s",
            stamp,
            result.progress.restarts + 1,
            result.progress.held_passed,
            ", ".join(result.progress.held_names),
        )
        _finish_sweep(
            operation,
            stamp=stamp,
            store=store,
            progress=result.progress,
            ending=SweepEnding.RESTARTS_EXHAUSTED,
        )
        return
    if outcome is SweepOutcome.UNPROVEN:
        # Nothing shows the deferred files were at fault, so the next reset sweeps them all again.
        record(result.progress.restarted())
        _fail_sweep(operation, store=store)
        return
    if (outcome is SweepOutcome.BACKOFF and not may_yield) or (
        outcome is SweepOutcome.OTHER_INDEX
        and operation.read_at - operation.created_at > SWEEP_INDEX_WAIT
    ):
        _fail_sweep(operation, store=store)
        return
    waits = outcome in (SweepOutcome.YIELDED, SweepOutcome.BACKOFF)
    requeued = store.resubmit(
        operation.id,
        attempt=operation.attempt_count,
        resume_state=dataclasses.replace(result.progress, yielding=waits).to_json(),
    )
    if requeued is None:
        raise OperationSuperseded(f"operation {operation.id!r} moved on before it was requeued")
    raise OperationRequeued(
        submission_count=requeued.submission_count,
        delay_seconds=0 if outcome is SweepOutcome.DEADLINE else SWEEP_RETRY_SECONDS,
    )


def _finish_sweep(
    operation: Operation,
    *,
    stamp: str,
    store: OperationStore,
    progress: SweepProgress,
    ending: SweepEnding,
) -> None:
    """Finish the sweep's row `done` with `progress` and how it ended, `ending`, written in the
    statement that marks it `done`, and log both, as a warning when it left files to the lazy
    refill (`FILE_CAP`, `RESTARTS_EXHAUSTED`).

    Raises:
        OperationSuperseded: The row moved on before it finished.
    """
    ended = dataclasses.replace(progress, ending=ending, yielding=False)
    if (
        store.finish(operation.id, attempt=operation.attempt_count, resume_state=ended.to_json())
        is None
    ):
        raise OperationSuperseded(f"operation {operation.id!r} moved on before it finished")
    logger.log(
        logging.INFO if ending is SweepEnding.COMPLETE else logging.WARNING,
        "datasets_move_facts_sweep_finished operation=%s stamp=%s ending=%s passed=%d "
        "stored=%d held_passed=%d restarts=%d",
        operation.id,
        stamp,
        ending.value,
        ended.files,
        ended.stored,
        ended.held_passed,
        ended.restarts,
    )


def _fail_sweep(operation: Operation, *, store: OperationStore) -> None:
    store.fail(
        operation.id,
        attempt=operation.attempt_count,
        refusal_code="internal_error",
        retryable=True,
    )


def _run_render_ahead(
    operation: Operation,
    *,
    head_content_version: str,
    deps: DefinitionDeps,
    store: OperationStore,
    is_final_attempt: bool,
) -> None:
    """Run a render-ahead operation a request thread queued (`operations.render_ahead_queue`):
    render ahead from its head under the run's work deadline, then complete the row naming that
    head, with no family. A head that moved since renders nothing and completes the row.

    A store failure before the operation's last attempt releases the row and raises
    `OperationTransientFailure`, so Cloud Tasks delivers it again; on the last attempt, and for
    any other failure, it fails the row retryable, which a later store of the same head resets
    (`render_ahead_queue.queue_render_ahead`)."""
    subject_id = request_identity_subject_id(operation.request_identity)
    settings = deps.settings
    try:
        render_ahead(
            subject_id,
            head_content_version=head_content_version,
            deps=deps,
            read_since=deps.now() - timedelta(seconds=settings.render_ahead_read_window_seconds),
            limit=settings.render_ahead_per_head,
            deadline=deps.work_deadline,
        )
        basis = family_basis(deps)
    except Exception as exc:
        logger.warning(
            "Datasets operation %r: rendering ahead from %r of %r failed",
            operation.id,
            head_content_version,
            subject_id,
            exc_info=True,
        )
        if isinstance(exc, DatasetsStoreUnavailable) and not is_final_attempt:
            _release_for_retry(operation, store=store, exc=exc)
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    store.complete(
        operation.id,
        attempt=operation.attempt_count,
        subject_id=subject_id,
        content_version=head_content_version,
        confirmed_at=deps.now(),
        family=UNKNOWN_FAMILY,
        basis=basis,
    )


def _render_ahead(subject_id: str, *, head_content_version: str, deps: DefinitionDeps) -> None:
    """Render from the raw version the run materialised the renderings analysis roots read
    recently (`render_ahead.render_ahead`), after the operation completed, under the run's work
    deadline. A failure is logged and changes nothing the operation answers."""
    settings = deps.settings
    since = deps.now() - timedelta(seconds=settings.render_ahead_read_window_seconds)
    try:
        render_ahead(
            subject_id,
            head_content_version=head_content_version,
            deps=dataclasses.replace(deps, head_fence=None),
            read_since=since,
            limit=settings.render_ahead_per_head,
            deadline=deps.work_deadline,
        )
    except Exception:
        logger.warning(
            "Datasets worker: rendering ahead from %r of %r failed; the operation stands",
            head_content_version,
            subject_id,
            exc_info=True,
        )


def _release_for_retry(operation: Operation, *, store: OperationStore, exc: Exception) -> NoReturn:
    """Release the row for its next delivery and raise `OperationTransientFailure`, or raise
    `OperationSuperseded` when the release finds the row moved on, so no retry is due."""
    if store.release(operation.id, attempt=operation.attempt_count) is None:
        raise OperationSuperseded(str(exc)) from exc
    raise OperationTransientFailure() from exc


def operation_kind(operation: Operation) -> str:
    """`renewal`, `render_ahead`, `move_facts_refill`, `move_facts_sweep`, or `definition` for every other operation (mints, exports and
    head checks), read from the request identity's marker without parsing it, for log lines."""
    identity = operation.request_identity
    if RENEW_MARKER in identity:
        return "renewal"
    if RENDER_AHEAD_MARKER in identity:
        return "render_ahead"
    if REFILL_MARKER in identity:
        return "move_facts_refill"
    if SWEEP_MARKER in identity:
        return "move_facts_sweep"
    return "definition"


def logged_subject(operation: Operation) -> str | None:
    """The operation's subject id for log lines, or `None` when its request identity names
    none it can parse."""
    try:
        return request_identity_subject_id(operation.request_identity)
    except (KeyError, TypeError):
        return None


def _check_members_unchanged(
    subject_id: str, *, stored: tuple[str, ...] | None, resolved: tuple[str, ...]
) -> None:
    """Raise `_MembersChanged` when the operation stored members and `resolved` differs.
    An operation recorded before definitions stored members has none to compare."""
    if stored is not None and tuple(sorted(stored)) != resolved:
        raise _MembersChanged(subject_id=subject_id, stored=stored, resolved=resolved)


__all__ = [
    "LEASE_SECONDS",
    "RUN_DEADLINE_SECONDS",
    "OperationRequeued",
    "OperationSuperseded",
    "OperationTransientFailure",
    "logged_subject",
    "operation_kind",
    "run_operation",
]
