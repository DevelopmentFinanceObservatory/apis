"""Runs claimed operations through the shared definition materialisation path.

The worker admits the operation itself, then calls `current.serve_current` with that estimate,
so the sync budget is not checked again and no `OperationSubmitted` is raised. The head rule is
the doors': a current head that holds the request's rendering answers with no fetch, and a
rebuild records the version and advances the head, so the next GET of the dataset is a head
hit. It reuses the request resolver from `datasets_api.doors.definition`, which resolves the
operation's subject to its served definition. A definition resolves its members as the door
does, from the identity alone. When they differ from the `member_dcids` its
operation stored, the graph changed after submission: the row fails retryable with
`upstream_version_changed`, and a resubmission resolves the new members under a new operation id.

Every write is fenced on the claim's attempt token. Progress is written from the materialiser's own
progress calls (`_FencedProgress`), with no thread: each completed chunk writes `rows_written`, and
a write the fence refuses cancels the run at the next chunk boundary. The head advance carries the
claim as a `HeadFence` (`DefinitionDeps.head_fence`), checked under a lock on the operation row in
the head's own transaction, so a run that lost the row to another attempt raises `HeadFenceLost`,
leaves the head and the materialisation table unchanged, and ends as `OperationSuperseded`. The
run's work deadline, which the worker route sets `RUN_DEADLINE_SECONDS` after the claim time,
replaces `deps.deadline` and bounds the whole run: the write half of `serve_definition` checks it
before the version record and before each artifact render and upload, and a run past it takes the
transient path (`WorkDeadlinePassed`). The claim's lease, `LEASE_SECONDS`, outlasts the work
deadline by the time the final writes need, and a head advance after the deadline and inside the
lease is safe because the fence refuses it once another attempt claims the row. Deterministic
failures are terminal. Transient failures release the row to `pending`, so the next delivery,
the retry task the worker route schedules or else Cloud Tasks' own retry, can claim it at once.
A release that finds the row moved on ends the run as `OperationSuperseded`, so no retry is
scheduled. The final attempt records a retryable failure instead, so an identical resubmit can
reset the row. Errors from parsing the stored request or `raw_fetch_guard` take the
same failure path.

A row completes only when a snapshot read of its version narrowed to the request's rendering
keys (`artifact_rendering_keys` under `settings.site`) lists an artifact other than statistics
(`rendering_servable`), the read the operations poll answers with. A render that links its
bundle as incomplete, after a failed graph label or documentation read, takes the transient
path. The completed row records the `trace.confirmed_at` the run served, the instant it
confirmed the subject head, which the poll stamps on the done manifest.

Once the row completes, a run that materialised a raw version renders from it, under the
worker's one-build ledger reservation and the run's work deadline, the groupby sums and
party-totals cuts analysis roots read within `DATASETS_RENDER_AHEAD_READ_WINDOW_SECONDS`, at most
`DATASETS_RENDER_AHEAD_PER_HEAD` of them (`render_ahead.render_ahead`), so the first reader of
the new version reads them stored. The caller polling the row is not held by them, and a render
that fails changes nothing the row answers. A render-ahead operation, which a rebuild on a request
thread queues (`operations.render_ahead_queue`), runs that render ahead from the head it names
and completes naming that head, with no family; it serves nothing. A renewal operation, which a
read of a working-tier file near the end of its retention queues (`operations.renewal`), renews
that file and completes naming the version that links it. A move facts refill, which a render
that deferred a file's move facts queues (`operations.move_facts_refill`), reads and stores
those facts with no render and completes naming the version that links the file. A derived
facts reconcile, which a refill or a render that gives a version's link facts queues for that
version (`operations.derived_facts_reconcile`), queues one for each derived frame read from it
whose record is behind, which computes the frame again under a background reservation and
writes the record of its move facts; each completes naming its version.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from datetime import datetime, timedelta
from typing import NoReturn

from artifact_store import ArtifactInventoryError, ArtifactWriteError
from datasets_api.adapter import family_basis, identity_composite
from datasets_api.admission import (
    refuse_async_over_ceiling,
    sync_estimate,
)
from datasets_api.current import DefinitionDeps, serve_current, trace_confirmed_at
from datasets_api.default_enrichment import resolve_enrichment
from datasets_api.doors.definition import _resolve_spec_requests, classify_definition_exception
from datasets_api.doors.mint_errors import MintBackpressure
from datasets_api.doors.snapshot import rendering_servable
from datasets_api.manifest_models import Manifest
from datasets_api.mint_models import MintOptions
from datasets_api.operation_store import Operation, OperationBacklogFull, OperationStore
from datasets_api.operations.derived_facts_reconcile import (
    PAIR_MARKER,
    READERS_MARKER,
    Held,
    PairOutcome,
    ReadersOutcome,
    reconcile_pair,
    reconcile_readers,
    reconcile_target,
    requeue_if_moved,
)
from datasets_api.operations.lease import LEASE_SECONDS, RUN_DEADLINE_SECONDS
from datasets_api.operations.move_facts_refill import (
    REFILL_MARKER,
    RefillOutcome,
    RefillTarget,
    refill_move_facts,
    refill_target,
)
from datasets_api.operations.render_ahead_queue import RENDER_AHEAD_MARKER, render_ahead_head
from datasets_api.operations.renewal import RENEW_MARKER, renew_location, renewal_target
from datasets_api.operations.submit import (
    member_dcids,
    request_identity_member_dcids,
    request_identity_subject_id,
)
from datasets_api.render import artifact_rendering_keys
from datasets_api.render_ahead import render_ahead
from datasets_api.store_errors import DatasetsStoreUnavailable
from datasets_api.timings import collecting, door_call
from datasets_api.versions import HeadFence, HeadFenceLost
from dfo_platform.codes import bound_registry_endpoint
from dfo_platform.problem import log_problem
from materialise import MaterialisationCancelled, RowProgress
from materialise.errors import UpstreamVersionChangedError
from materialise.trace import UNKNOWN_FAMILY, trace_family
from series_coverage.shared import CoverageSnapshot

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
    """The completed render left no servable artifact under the request's rendering key.
    It is unclassified, so it takes the transient path."""


class OperationTransientFailure(Exception):
    """Raised for unclassified or retryable failures before the final attempt, prompting a
    Cloud Tasks retry. The original exception is `__cause__`.
    """


class _FencedProgress(RowProgress):
    """Writes the running total on every `add`, fenced on the claim's attempt token. A write
    the fence refuses cancels the run; a store failure is logged and the next chunk writes
    again. One lock orders the writes, so the stored total never moves backwards."""

    def __init__(
        self,
        *,
        operation: Operation,
        operation_store: OperationStore,
        subject_id: str | None = None,
    ) -> None:
        super().__init__()
        self._operation = operation
        self._operation_store = operation_store
        self._subject_id = subject_id
        self._write_lock = threading.Lock()

    def add(self, rows: int) -> None:
        super().add(rows)
        with self._write_lock:
            try:
                written = self._operation_store.progress(
                    self._operation.id,
                    attempt=self._operation.attempt_count,
                    rows_written=self.value,
                )
            except Exception:
                logger.warning(
                    "Datasets operation %r: progress write failed; the next chunk writes again",
                    self._operation.id,
                    exc_info=True,
                )
                return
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

    Deterministic failures set `retryable=False`. A definition whose members differ from the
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
    if (reconcile := reconcile_target(operation.request_identity)) is not None:
        if deadline is not None:
            deps = dataclasses.replace(deps, deadline=deadline, work_deadline=deadline)
        _run_derived_reconcile(
            operation,
            marker=reconcile[0],
            stamp=reconcile[1],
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
    # For log lines only; the run reads the subject again inside its failure classification.
    logged_subject_id = logged_subject(operation)
    row_progress = _FencedProgress(
        operation=operation, operation_store=operation_store, subject_id=logged_subject_id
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
            stored, requests = _resolve_spec_requests(spec_id=subject_id, deps=deps)
            _check_members_unchanged(
                subject_id,
                stored=request_identity_member_dcids(operation.request_identity),
                resolved=member_dcids([request.stat_var for request in requests]),
            )
            estimate = sync_estimate(
                requests,
                index=coverage_snapshot.index,
                member_concurrency=deps.member_concurrency,
                composite=identity_composite(stored.identity, code_index=deps.code_index),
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
            with door_call("worker", logger=logger) as call, collecting(call.timings):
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
        if spec is not None and (not spec.retryable or isinstance(exc, _MembersChanged)):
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
                retryable=spec.retryable,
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
        # The operation row has moved on. Its durable artifact has no operation reference.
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
        "uploaded a renewal of" if renewed else "uploaded nothing for",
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
    """Run a move facts refill a render queued (`operations.move_facts_refill`): read and
    store the facts of the link it names, then complete the row naming the version that links
    it, with no family. A read deferred again hands the row back to Cloud Tasks
    (`_release_for_retry`), which delivers it after its backoff; on the last delivery the read
    settles a stamped null and the row completes. A store failure, a full materialise slot or
    a full backlog, as when the reconcile of the version's readers finds no room
    (`derived_facts_reconcile.queue_reconcile_readers`), before the last delivery releases the
    row the same way; on the last delivery, and for any
    other failure, it fails the row retryable, which a later deferred render queues again. A
    worker serving another code index than the row's stamp names (`RefillOutcome.OTHER_INDEX`)
    fails it retryable too, leaving the link's deferred read in place: a completed row would
    keep a later read from queueing the refill, while a failed one is reset by the next
    analysis root read that lists the file unread (`move_facts_refill.queue_served_refills`).
    No other serve of the file queues it."""
    identity = operation.request_identity
    subject_id = request_identity_subject_id(identity)
    content_version = str(identity["content_version"])
    try:
        outcome = refill_move_facts(
            subject_id=subject_id,
            content_version=content_version,
            target=target,
            deps=deps,
            final=is_final_attempt,
        )
        basis = family_basis(deps)
    except Exception as exc:
        logger.warning(
            "Datasets operation %r (subject_id=%r): refilling move facts failed",
            operation.id,
            subject_id,
            exc_info=True,
        )
        if (
            isinstance(exc, (DatasetsStoreUnavailable, MintBackpressure, OperationBacklogFull))
            and not is_final_attempt
        ):
            _release_for_retry(operation, store=store, exc=exc)
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    logger.info("Datasets operation %r: move facts refill %s", operation.id, outcome.value)
    if outcome is RefillOutcome.OTHER_INDEX:
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    if outcome is RefillOutcome.DEFERRED:
        _release_for_retry(
            operation, store=store, exc=RuntimeError("the move facts were deferred again")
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


def _run_derived_reconcile(
    operation: Operation,
    *,
    marker: str,
    stamp: str,
    deps: DefinitionDeps,
    store: OperationStore,
    is_final_attempt: bool,
) -> None:
    """Run a derived facts reconcile (`operations.derived_facts_reconcile`): a root version's,
    which queues the reconcile of each derived frame read from it whose record is behind, or a
    pair's, which brings that record up to what its roots' links hold. It completes the row
    naming the version, with no family, and then queues again what it found or wrote whose
    reads fell behind since (`derived_facts_reconcile.requeue_if_moved`). Before the last
    delivery any failure, a reservation the ledger declined, and a worker serving another
    stamp than the row names, as during a deploy, hand the row back to Cloud Tasks, which
    delivers it again after its backoff. On the last delivery a decline completes the row,
    leaving the record for the pair's next analysis request, and a failure or another stamp
    fails it retryable, which a later write to a root the pair read resets."""
    identity = operation.request_identity
    subject_id = request_identity_subject_id(identity)
    content_version = str(identity["content_version"])
    held: Held
    try:
        if marker == READERS_MARKER:
            readers, held = reconcile_readers(
                spec_id=subject_id, content_version=content_version, stamp=stamp, deps=deps
            )
            declined = False
            other_stamp = readers is ReadersOutcome.OTHER_STAMP
        else:
            outcome, held = reconcile_pair(
                subject_id=subject_id, content_version=content_version, stamp=stamp, deps=deps
            )
            declined = outcome is PairOutcome.DECLINED
            other_stamp = outcome is PairOutcome.OTHER_STAMP
        basis = family_basis(deps)
    except Exception as exc:
        logger.warning(
            "Datasets operation %r (subject_id=%r): reconciling derived move facts failed",
            operation.id,
            subject_id,
            exc_info=True,
        )
        if not is_final_attempt:
            _release_for_retry(operation, store=store, exc=exc)
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    if other_stamp:
        if not is_final_attempt:
            _release_for_retry(
                operation,
                store=store,
                exc=RuntimeError("the worker serves another derived stamp than the row names"),
            )
        store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    if declined and not is_final_attempt:
        _release_for_retry(
            operation, store=store, exc=RuntimeError("the ledger declined the reconcile")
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
    requeue_if_moved(deps, held=held)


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
    """`renewal`, `render_ahead`, `move_facts_refill`, `reconcile_readers`, `reconcile_pair`, or
    `definition` for every other operation (mints, exports and head checks), read from the
    request identity's marker without parsing it, for log lines."""
    identity = operation.request_identity
    if RENEW_MARKER in identity:
        return "renewal"
    if RENDER_AHEAD_MARKER in identity:
        return "render_ahead"
    if REFILL_MARKER in identity:
        return "move_facts_refill"
    if READERS_MARKER in identity:
        return "reconcile_readers"
    if PAIR_MARKER in identity:
        return "reconcile_pair"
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
    "OperationSuperseded",
    "OperationTransientFailure",
    "logged_subject",
    "operation_kind",
    "run_operation",
]
