from __future__ import annotations

import functools
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.datasets.admission.admission import (
    RebuildRunning,
    elected_provenances,
    identity_role_keys,
    refuse_excel_over_estimate,
    refuse_inline_over_ceiling,
    sync_estimate,
    within_sync_budget,
    xlsx_splits_totals,
)
from dfo_apis.datasets.identities.adapter import identity_composite
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import servable_frame_location, stored_frame_location
from dfo_apis.datasets.runtime.timings import label, phase
from dfo_apis.datasets.serving.heads.head_freshness import (
    REVOKED,
    SCOPE_UNSETTLED,
    Freshness,
    HeadRead,
    blocked_source_changed,
    build_blocked,
    confirm_kept_head,
    head_serves_fresh,
    judge_head,
    keeps_place_over_fallback,
    labelled,
    rebuild_mark,
    serve_head,
    serve_judged_head,
    year_coverage_uncounted,
)
from dfo_apis.datasets.serving.operations.render_ahead_queue import queue_render_ahead
from dfo_apis.datasets.serving.operations.renewal import renew_location
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted, submit_over_budget
from dfo_apis.datasets.serving.reads.definition_deps import (
    BODY_POINTING_REFUSALS,
    MINTED_VERSION_UNREADABLE_MARKER,
    DefinitionDeps,
    HeadLoader,
    logger,
    serve_deps,
    stamp_trace,
    without_pointers,
)
from dfo_apis.datasets.serving.reads.frame_rendering import head_rendering
from dfo_apis.datasets.serving.reads.other_amounts import refuse_relabelled
from dfo_apis.datasets.serving.reads.persisted_responses import (
    raw_fetch_guard,
)
from dfo_apis.datasets.serving.reads.serve import (
    RowsWithheld,
    ScopeFellBack,
    ServedDefinition,
    serve_definition,
)
from dfo_apis.datasets.serving.reads.stored_reads import load_stored
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable, store_answering
from dfo_apis.datasets.wire.records.versions import HeadFenceLost, SubjectHead, Trigger
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.snapshot import (
    NamedRowsRead,
    SnapshotRevoked,
    select_servable_locations,
)
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.candidates import bound_variable_breadth
from dfo_data_tools.materialise.output.formats import ExcelLimitError
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled, RowProgress

__all__ = [
    "fresh_head_version",
    "judge_settled_head",
    "serve_current",
    "serve_current_head",
    "settled_version",
]


def settled_version(
    subject_id: str, content_version: str, *, deps: DefinitionDeps, unusable: str | None = None
) -> Manifest | None:
    """The record of the version `content_version` of the served definition `subject_id`
    when a newest analysis root can read it from its stored frame: the frame servable now, or
    aged out of the working tier with its object still present, which renews in place
    (`operations.renewal.renew_location`, a server-side copy) so the root reads it
    servable. An aged frame of a head whose year coverage was never counted
    (`year_coverage_uncounted`) stays aged, since the serve rebuilds that head. `None` when no
    linked frame survives, for which a serve rebuilds the head (`doors.definition.settle_head`).
    `None` too when the version links `unusable`, the digest of a servable stored frame whose
    bytes a read found missing or corrupt (`analysis.HeadFrameUnreadable`), since every read
    of the version locates that frame first and only a rebuild stores its bytes again. It
    renders nothing.

    Raises:
        SnapshotRevoked: The version is taken down under `subject_id`.
        As `renew_location`.
    """
    manifest = load_stored(
        subject_id=subject_id, content_version=content_version, deps=deps, include_artifacts=False
    )
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    if any(link.artifact_digest == unusable for link in locations):
        return None
    servable = select_servable_locations(locations, now=deps.now())
    if stored_frame_location(servable) is not None:
        return manifest
    aged = stored_frame_location([link for link in locations if link not in servable])
    if aged is None:
        return None
    if year_coverage_uncounted(manifest):
        # The serve rebuilds this head to count its year coverage, so its frame stays aged.
        return manifest
    renew_location(
        subject_id=subject_id,
        content_version=content_version,
        digest=aged.artifact_digest,
        queued_stored_at=aged.stored_at,
        deps=deps,
    )
    # The renewal reports whether it copied, and a concurrent renewal it adopted copies
    # nothing, so the frame is judged by its links as they stand now.
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    if servable_frame_location(locations, now=deps.now()) is None:
        return None
    return manifest


def judge_settled_head(
    stored: StoredDefinition,
    *,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: str | None = None,
) -> Manifest | HeadRead:
    """The head of the served definition `stored` judged as `serve_current` judges it for a
    newest analysis root, with no rebuild: the manifest of the version a kept head serves,
    its frame renewed when aged (`settled_version`, given `unusable`), or the head read with a
    verdict naming why it rebuilds. `serve_current` given that `HeadRead` rebuilds at once,
    reading and judging the head no more. `requests` resolves the definition's members once,
    for the fingerprint comparison here and the rebuild after.

    Raises:
        SnapshotRevoked: The head's version is taken down under the served id.
        As `settled_version` and the fingerprint comparison.
    """
    snapshot = deps.coverage.snapshot()
    rebuilds_ended = deps.rebuilds.ended
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    verdict = judge_head(
        head, stored=stored, requests=requests, now=deps.now(), deps=deps, coverage=snapshot.index
    )
    served = serve_judged_head(
        verdict,
        subject_id=stored.spec_id,
        deps=deps,
        coverage_snapshot=snapshot,
        options=None,
        trace_id=trace_id,
        load_head=lambda content_version, _snapshot: settled_version(
            stored.spec_id, content_version, deps=deps, unusable=unusable
        ),
        revoked_under=(),
    )
    if isinstance(served, str):
        return HeadRead(
            stored=stored,
            head=head,
            rebuilds_ended=rebuilds_ended,
            verdict=Freshness(head=None, rebuild_reason=served),
        )
    return labelled(served, trigger="get")


def fresh_head_version(stored: StoredDefinition, *, deps: DefinitionDeps) -> str | None:
    """The version the head of the served definition `stored` serves by its records alone,
    as `serve_current` serves a head inside its recheck window: a head confirmed inside
    `head_recheck_interval` whose import the bound release still includes, with no label or
    scope repair due (`head_serves_fresh`), whose version's stored frame is servable now and whose year
    coverage is counted. `None` for any other head, which only a settle can judge
    (`settled_version`), an aged-out frame included. It reads no graph, no frame, renders
    nothing and waits on nothing.

    Raises:
        SnapshotRevoked: The head's version is taken down under the served id.
    """
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    if head is None or not head_serves_fresh(head, now=deps.now(), deps=deps):
        return None
    manifest = load_stored(
        subject_id=stored.spec_id,
        content_version=head.content_version,
        deps=deps,
        include_artifacts=False,
    )
    locations = deps.snapshot_reader.read_artifact_locations(stored.spec_id, head.content_version)
    if servable_frame_location(locations, now=deps.now()) is None:
        return None
    if year_coverage_uncounted(manifest):
        return None
    return head.content_version


def serve_current_head(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    revoked_under: Sequence[str] = (),
) -> Manifest | HeadRead:
    """The head's answer when the head is current by `serve_current`'s rule and links the
    rendering `options` names, or the head it read with its verdict. `revoked_under` is
    `load_stored`'s.

    A mint calls this before admission, so a repeat mint of a current head answers from it
    without estimating or submitting an operation, and passes a `HeadRead` on to
    `serve_current`. It renders and materialises nothing. Past the recheck window it makes the
    one graph read the fingerprint comparison needs.
    """
    rebuilds_ended = deps.rebuilds.ended
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    verdict = judge_head(
        head,
        stored=stored,
        requests=lambda: requests,
        now=deps.now(),
        deps=deps,
        coverage=coverage_snapshot.index,
    )
    if verdict.head is None:
        return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended, verdict=verdict)
    served = serve_head(
        verdict.head,
        subject_id=stored.spec_id,
        deps=deps,
        coverage_snapshot=coverage_snapshot,
        options=options,
        trace_id=trace_id,
        load_head=None,
        render=False,
        revoked_under=revoked_under,
    )
    if isinstance(served, str):
        return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended, verdict=verdict)
    return labelled(served, trigger=trigger)


def serve_current(
    stored: StoredDefinition,
    *,
    resolve_requests: Callable[[], Sequence[MaterialisationRequest]],
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    admitted: Estimate | None = None,
    coverage_snapshot: CoverageSnapshot | None = None,
    progress: RowProgress | None = None,
    load_head: HeadLoader | None = None,
    head_read: HeadRead | None = None,
    strip_pointer: bool = False,
    revoked_under: Sequence[str] = (),
    on_materialised: Callable[[str], None] | None = None,
) -> Manifest:
    """Serve the current version of the served definition `stored`, materialising and advancing
    the head when the head cannot answer. A head answers under `load_stored`'s
    `revoked_under`.

    One coverage snapshot serves each pass's head check, admission estimate, fetch, and response
    stamp: `coverage_snapshot` when given, else the service's. A head confirmed within
    `head_recheck_interval` serves with no read and skips rehydration. A missing rendering may
    need artefact-store reads. Past that window a head older than `head_max_age` rebuilds,
    which catches corrections no fingerprint member sees. Otherwise `resolve_requests` runs
    once and one graph read compares the head's dependency fingerprint: a match confirms the
    head and serves it, or the winner when another call advanced it first. A head whose version
    is revoked is not compared: past the window it rebuilds unless a takedown blocks the
    dataset, and a rebuild that fails starts another window (`_failure_starts_window`). A head
    with no
    fingerprint, a changed fingerprint, or a head that cannot render the request rebuilds with
    the observed head as `expected_head`, so a concurrent head update is never overwritten. The
    rebuild names its `rebuild_reason` on the timings line.

    A head whose run took the countries with data because a read of the full list of places
    timed out or failed is due a repair past that window. Whether that head can answer the call
    is decided before the repair starts. When it can, the repair only tries to better that
    answer: whatever refuses or fails it (the member read, admission, the ledger, the build),
    the head answers, and it is confirmed, so the next repair is tried a window later. The head
    is read again after such a failure, so one withdrawn during the repair refuses with
    `SnapshotRevoked` and is not confirmed, and a store that cannot answer that read refuses with
    `DatasetsStoreUnavailable`. While a takedown blocks the subject
    (`head_freshness.build_blocked`) there is no repair and no confirmation, so a repair is due
    as soon as the block is lifted. The head's sources are then compared, once a recheck window
    for all callers of this process (`blocked_source_changed`): one that changed refuses with
    `BuildBlocked`, as under a head with the full list, and otherwise the head answers. A
    comparison that fails leaves the last one's result standing. A repair submitted as an operation leaves
    the head unconfirmed until the worker runs it, and a row that failed restarts no sooner
    than a recheck window after its last start. One caller at a time waits for its repair, and the others answer from the head at once. When the head
    cannot answer, the rebuild is an ordinary one, and its version is recorded and served even
    when it took the fallback again. An ordinary rebuild that takes the fallback asks whether
    a head with the full list can answer (`keeps_place_over_fallback`) before it records
    anything: that head then answers and is confirmed, and otherwise the rebuild's version
    replaces it.

    Admission runs before any fetch. A caller that admitted the request passes its estimate as
    `admitted`, which sizes the raw-fetch guard. Otherwise an `options` call refuses an estimate
    over `deps.ceiling` (`refuse_inline_over_ceiling`), and a rendering call refuses Excel over
    its row cap and submits work over the sync budget, or any work when `deps.inline_rebuilds`
    is false, as an operation (`submit_over_budget`).
    A submission the operation backlog refuses reads the head again and answers from it when it
    now serves the call, as it does when that operation's run completed in between, so the
    backlog refusal stands only on a head read that follows it.
    A rebuild that read source rows an operator named does the same, after it confirms the head it
    leaves in place, so `NamedRowsRead` reaches the caller only where no head can answer.

    Rebuilds share one run per subject in this process (`deps.rebuilds`). Every other caller
    the head cannot answer waits for that run until its request deadline, then reads the head again and is served
    from it. The run ends once the head advances, so a waiter needing no rendering, or another
    one, never waits on the rendering the rebuilding caller asked for, and callers asking for
    the same rendering share one render of it (`head_rendering`). When the run ended without
    advancing the head, each waiter re-materialises itself and answers with its result or
    refusal.

    `load_head` replaces how a head answers the call: it returns the stored manifest to serve for
    the head's content version, or `None` to re-materialise. Omitted, the head serves the rendering
    `options` names (`head_rendering`). `head_read` is the head `serve_fresh_head` or
    `serve_current_head` read, with the verdict the latter reached; the first pass starts from it
    and later passes read the head. A rebuild builds from the head it read when no rebuild has
    ended since, and stamps the confirmation of the head its run wrote. `progress` receives the
    materialiser's row progress. `strip_pointer` marks the refusals a rebuild's admission and
    materialisation raise (`without_pointers`) for a retrieval route, whose request has no body;
    refusals from a head hit keep their pointers. `on_materialised` receives the raw version a
    rebuild of this call materialised (`ServedDefinition.content_version`), the one its answer
    is or was derived from, whichever writer won the head.

    Returns a manifest stamped by `stamp_trace`.
    """
    while True:
        check = functools.partial(
            _check_currency,
            stored,
            resolve_requests=resolve_requests,
            options=options,
            trigger=trigger,
            deps=deps,
            trace_id=trace_id,
            admitted=admitted,
            progress=progress,
            load_head=load_head,
            head_read=head_read,
            strip_pointer=strip_pointer,
            revoked_under=revoked_under,
            on_materialised=on_materialised,
        )
        manifest = check(
            coverage_snapshot if coverage_snapshot is not None else deps.coverage.snapshot()
        )
        if manifest is not None:
            return labelled(manifest, trigger=trigger)
        head_read = None


def _check_currency(
    stored: StoredDefinition,
    snapshot: CoverageSnapshot,
    *,
    resolve_requests: Callable[[], Sequence[MaterialisationRequest]],
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    admitted: Estimate | None,
    progress: RowProgress | None,
    load_head: HeadLoader | None,
    head_read: HeadRead | None,
    strip_pointer: bool,
    revoked_under: Sequence[str],
    on_materialised: Callable[[str], None] | None = None,
) -> Manifest | None:
    """One pass of `serve_current` on the coverage snapshot `snapshot`. `None` means another
    caller rebuilt the subject since this one read the head, so the head is read again."""
    subject_id = stored.spec_id
    if head_read is not None:
        head, rebuilds_ended = head_read.head, head_read.rebuilds_ended
    else:
        rebuilds_ended = deps.rebuilds.ended
        with phase("head_read"):
            head = deps.head_store.read_head(subject_id)
    now = deps.now()
    requests = functools.cache(resolve_requests)

    verdict = (
        head_read.verdict
        if head_read is not None and head_read.verdict is not None
        else judge_head(
            head, stored=stored, requests=requests, now=now, deps=deps, coverage=snapshot.index
        )
    )
    answer_from_head = functools.partial(
        serve_judged_head,
        subject_id=subject_id,
        deps=deps,
        coverage_snapshot=snapshot,
        options=options,
        trace_id=trace_id,
        load_head=load_head,
        revoked_under=revoked_under,
    )
    rebuild_reason = answer_from_head(verdict)
    if not isinstance(rebuild_reason, str):
        return rebuild_reason
    held = answer_from_head(Freshness(head=head)) if rebuild_reason == SCOPE_UNSETTLED else None
    rebuild = functools.partial(
        _rebuild,
        stored,
        snapshot,
        head=head,
        rebuilds_ended=rebuilds_ended,
        rebuild_reason=rebuild_reason,
        requests=requests,
        answer_from_head=answer_from_head,
        now=now,
        options=options,
        trigger=trigger,
        deps=deps,
        trace_id=trace_id,
        admitted=admitted,
        progress=progress,
        strip_pointer=strip_pointer,
        revoked_under=revoked_under,
        on_materialised=on_materialised,
    )
    if head is None or held is None or isinstance(held, str):
        return rebuild()
    # The stored version answers, so only its withdrawal, or a block over changed sources, may
    # refuse the call below.
    try:
        blocked = build_blocked(subject_id, deps=deps)
        if blocked is None:
            return rebuild(joins=False)
    except (MaterialisationCancelled, HeadFenceLost):
        raise
    except (RebuildRunning, OperationSubmitted):
        # The caller leading the repair, or the worker, judges the head when it ends.
        return held
    except Exception:
        # A takedown may have withdrawn the version since `held` was read.
        with store_answering("the read of a stored version"):
            answer = answer_from_head(Freshness(head=head))
        confirm_kept_head(head, reason=rebuild_reason, deps=deps)
        return held if isinstance(answer, str) else answer
    if blocked_source_changed(
        head, stored=stored, requests=requests, deps=deps, coverage=snapshot.index
    ):
        raise blocked
    return held


def _rebuild(
    stored: StoredDefinition,
    snapshot: CoverageSnapshot,
    *,
    head: SubjectHead | None,
    rebuilds_ended: int,
    rebuild_reason: str,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    answer_from_head: Callable[[Freshness], Manifest | str],
    now: datetime,
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    admitted: Estimate | None,
    progress: RowProgress | None,
    strip_pointer: bool,
    revoked_under: Sequence[str],
    on_materialised: Callable[[str], None] | None,
    joins: bool = True,
) -> Manifest | None:
    """Rebuild the subject for `rebuild_reason` over the observed `head` in this process's one
    run of it, and answer from the result. `None` means another caller rebuilt or confirmed the
    subject since `head` was read. With `joins` false, a repair of a head that answers the call,
    a run already under way raises `RebuildRunning` before anything is read
    (`RebuildFlights.turn`), and a row it submits to the worker restarts at most once a recheck
    window, as a rebuild of a head on a revoked version does. A rebuild of such a head that
    fails starts a recheck window before its turn ends (`_failure_starts_window`), so the
    callers waiting for it do not try again."""
    subject_id = stored.spec_id
    spaced = functools.partial(_failure_starts_window, head, reason=rebuild_reason, deps=deps)
    if joins:
        # Read before the wait, so a caller whose members do not resolve refuses at once.
        with spaced():
            requests()
    kept: list[Manifest] = []

    def head_answers() -> bool:
        """Whether `head` stays over a run at the countries fallback, its answer in `kept`."""
        if not keeps_place_over_fallback(head):
            return False
        answer = answer_from_head(Freshness(head=head))
        if isinstance(answer, str):
            return False
        kept.append(answer)
        return True

    with deps.rebuilds.turn(
        subject_id,
        deadline=deps.deadline,
        wait_seconds=deps.settings.materialise_wait_seconds,
        joins=joins,
    ):
        # A rebuild of this subject that ended since this caller read the head advanced it,
        # whether or not the caller waited. One that failed left it, and this caller then
        # rebuilds as it would have alone.
        if deps.rebuilds.ended != rebuilds_ended:
            with phase("head_read"):
                current = deps.head_store.read_head(subject_id)
            if rebuild_mark(current) != rebuild_mark(head) or _confirmed_since(head, current):
                return None
        label("rebuild_reason", rebuild_reason)
        spaces = not joins or rebuild_reason == REVOKED
        try:
            with spaced():
                served = materialise_and_record(
                    stored,
                    requests=requests(),
                    options=options,
                    trigger=trigger,
                    deps=deps,
                    trace_id=trace_id,
                    expected_head=head,
                    coverage_snapshot=snapshot,
                    admitted=admitted,
                    progress=progress,
                    strip_pointer=strip_pointer,
                    keep_head=head_answers,
                    readable=head is not None and rebuild_reason != REVOKED,
                    reset_spacing=deps.head_recheck_interval if spaces else None,
                )
        except ScopeFellBack:
            # `head_answers` kept the head, so there is one.
            assert head is not None
            confirm_kept_head(head, reason=rebuild_reason, deps=deps)
            return kept[-1]
        except (OperationBacklogFull, NamedRowsRead):
            # The refusal stands only on a head read that follows it. A build refused for the rows
            # it read confirmed the head, which answers for a recheck window.
            with phase("head_read"):
                current = deps.head_store.read_head(subject_id)
            recheck = answer_from_head(
                judge_head(
                    current,
                    stored=stored,
                    requests=requests,
                    now=deps.now(),
                    deps=deps,
                    coverage=snapshot.index,
                )
            )
            if isinstance(recheck, str):
                raise
            return recheck
    # The turn ends once the head has advanced, so a caller that waited on it answers from the
    # head whatever rendering it asks for. The rendering this call asks for takes a render
    # separate flight (`head_rendering`), which a waiter asking for it joins.
    if on_materialised is not None:
        on_materialised(served.content_version)
    if trigger != "worker" and served.head is not None:
        # Only a store that won the head queues, since a render ahead renders from the head.
        _queue_render_ahead(subject_id, served.content_version, snapshot=snapshot, deps=deps)
    written = served.head
    if written is None:
        # A concurrent update won the head. Stamp its confirmation.
        with phase("head_read"):
            written = deps.head_store.read_head(subject_id)
    manifest = served.manifest
    if options is not None:
        manifest = minted_rendering(
            served,
            subject_id=subject_id,
            options=options,
            deps=deps,
            coverage_snapshot=snapshot,
            trace_id=trace_id,
            revoked_under=revoked_under,
            strip_pointer=strip_pointer,
        )
    return stamp_trace(
        manifest,
        served_from="materialise",
        confirmed_at=written.confirmed_at if written is not None else now,
        family=served.family,
        coverage_stamp=snapshot.stamp,
    )


@contextmanager
def _failure_starts_window(
    head: SubjectHead | None, *, reason: str, deps: DefinitionDeps
) -> Generator[None]:
    """Confirm a `head` that rebuilds because its version is revoked (`reason`) when the rebuild
    fails inside the block, so a source that does not answer is asked once a recheck window
    and the head's withdrawal refuses the calls meanwhile. A build that read source rows an
    operator named (`NamedRowsRead`) confirms a `head` that serves, which answers for the window.
    One on a revoked version is left due, so a build runs as soon as the rows are lifted; until
    then `materialise_and_record` keeps the refusal. Any other exception
    that says nothing of the sources starts no window: a withdrawal, which moved the head or
    blocks it, a cancelled run, a lost fence, work left to the worker, a full queue or ledger, and
    a format too small for the rows."""
    try:
        yield
    except NamedRowsRead:
        if head is not None and reason != REVOKED:
            confirm_kept_head(head, reason=reason, deps=deps)
        raise
    except (
        SnapshotRevoked,
        MaterialisationCancelled,
        HeadFenceLost,
        OperationSubmitted,
        OperationBacklogFull,
        MintBackpressure,
        ExcelLimitError,
    ):
        raise
    except Exception:
        if head is not None and reason == REVOKED:
            confirm_kept_head(head, reason=reason, deps=deps)
        raise


def _confirmed_since(read: SubjectHead | None, current: SubjectHead | None) -> bool:
    """Whether another call confirmed the head `read` after it was read, as one whose rebuild
    failed and left it in place does."""
    return read is not None and current is not None and current.confirmed_at > read.confirmed_at


def minted_rendering(
    served: ServedDefinition,
    *,
    subject_id: str,
    options: MintOptions,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    trace_id: str | None,
    revoked_under: Sequence[str],
    strip_pointer: bool,
) -> Manifest:
    """The answer to a call asking for `options` from the version its rebuild only recorded
    (`ServedDefinition.content_version`), made as a head answers it (`head_rendering`, under
    `load_stored`'s `revoked_under`): a linked rendering, or one rendered from the stored frame
    under a separate reservation (`render` price), its citations read before it. It includes
    the rebuild's diagnostics (`ServedDefinition.manifest`), which say how the response was
    produced, under the catalogue bound to this call, whatever the stored record's read
    states. A caller's
    `HeadLoader` is not asked, since it decides whether a head answers before any rebuild, as
    the frame refresh's does (`doors.refresh`), and the rebuild has settled that. The rebuild's
    reservation and its turn have ended, so the render waits on the ledger as any head hit does
    and may raise retryable `MintBackpressure`, after which the retry is a head hit. It shares
    one render with every caller asking the version for the same rendering
    (`head_rendering`), the callers that waited on the rebuild among them. A render that
    refuses leaves the version recorded and the head advanced, and with
    `strip_pointer` a body-pointing refusal is marked `without_pointers`, as the rebuild's
    are.

    Raises:
        DatasetsStoreUnavailable: The version answers nothing, as when its stored frame's bytes
            are missing or corrupt, logged as `MINTED_VERSION_UNREADABLE_MARKER`. It is
            retryable, and the call does not rebuild again.
    """
    content_version = served.content_version
    try:
        manifest = head_rendering(
            subject_id=subject_id,
            content_version=content_version,
            deps=deps,
            options=options,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            revoked_under=revoked_under,
        )
    except BODY_POINTING_REFUSALS as exc:
        if strip_pointer:
            without_pointers(exc)
        raise
    if manifest is None:
        logger.error(
            "%s subject_id=%s content_version=%s",
            MINTED_VERSION_UNREADABLE_MARKER,
            subject_id,
            content_version,
        )
        raise DatasetsStoreUnavailable(
            f"the version {content_version} this call recorded has no readable stored frame"
        )
    return manifest.model_copy(update={"diagnostics": list(served.manifest.diagnostics)})


def _queue_render_ahead(
    subject_id: str, content_version: str, *, snapshot: CoverageSnapshot, deps: DefinitionDeps
) -> None:
    """Queue the render ahead from `content_version`, which a rebuild on a request thread recently
    stored, for the worker (`operations.render_ahead_queue`), when an analysis root read a
    rendering of the dataset within the render-ahead window. A failure is logged and fails
    nothing."""
    settings = deps.settings
    lister = deps.version_lister
    if lister is None or settings.render_ahead_per_head <= 0:
        return
    since = deps.now() - timedelta(seconds=settings.render_ahead_read_window_seconds)
    try:
        with phase("render_ahead_queue"):
            if not lister.renderings_read_since(subject_id, read_since=since):
                return
            queue_render_ahead(
                subject_id=subject_id,
                head_content_version=content_version,
                coverage_stamp=snapshot.stamp,
                operation_store=deps.operation_store,
                task_client=deps.task_client,
                backlog_max=settings.operation_backlog_max,
            )
    except Exception:
        logger.warning(
            "Datasets: queueing the render ahead of %r from %r failed",
            subject_id,
            content_version,
            exc_info=True,
        )


def _admitted_ceiling(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions | None,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    admitted: Estimate | None,
    reset_spacing: timedelta | None,
) -> int:
    """Admit a materialisation and return its raw-fetch guard (`serve_current`)."""
    if admitted is not None:
        return raw_fetch_guard(admitted, floor=deps.ceiling)
    estimate = sync_estimate(
        requests,
        index=coverage_snapshot.index,
        member_concurrency=deps.member_concurrency,
        composite=identity_composite(MemberQuery(stored.identity), code_index=deps.code_index),
    )
    if options is None:
        refuse_inline_over_ceiling(estimate, ceiling=deps.ceiling)
        return deps.ceiling
    refuse_excel_over_estimate(
        estimate,
        format=options.format,
        splits_totals=xlsx_splits_totals(
            options,
            identity=stored.identity,
            role_columns=identity_role_keys(stored.identity),
            parties=deps.code_index.parties,
            datasets=elected_provenances(requests),
        ),
    )
    submit_over_budget(
        subject_id=stored.spec_id,
        options=options,
        estimate=estimate,
        coverage_stamp=coverage_snapshot.stamp,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
        within_budget=deps.inline_rebuilds
        and within_sync_budget(
            estimate,
            sync_budget_rows=deps.settings.sync_budget_rows,
            sync_budget_requests=deps.settings.sync_budget_requests,
        ),
        async_max_rows=deps.settings.async_max_rows,
        async_max_requests=deps.settings.async_max_requests,
        members=[request.stat_var for request in requests],
        reset_spacing=reset_spacing,
    )
    return raw_fetch_guard(estimate, floor=deps.ceiling)


def materialise_and_record(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    expected_head: SubjectHead | None,
    coverage_snapshot: CoverageSnapshot,
    admitted: Estimate | None,
    progress: RowProgress | None,
    strip_pointer: bool,
    keep_head: Callable[[], bool],
    readable: bool,
    reset_spacing: timedelta | None = None,
) -> ServedDefinition:
    """Admit, materialise, record the version and the run under `trigger`, and advance the head
    from `expected_head`. With `strip_pointer` a body-pointing refusal is marked
    `without_pointers`. A run at the countries fallback whose head `keep_head` keeps records
    nothing and raises `ScopeFellBack`. `reset_spacing` is `submit_over_budget`'s.

    The materialisation reads under `deps.variable_breadth` with `refuse_unread`, since the
    version stores its election: a single-place tie the breadth would decide refuses
    `VariableBreadthUnreadError` when the breadth cannot be read, so every trigger of one
    definition elects one facet.

    A unit that would only rename the figures refuses with `RecipeNotDeclaredError` unless the
    dataset has a version that is `readable`, which is built again as it is
    (`other_amounts.refuse_relabelled`).

    A dataset a takedown blocks refuses with `SnapshotRevoked` before a job is queued or a
    source is read (`VersionRecordWriter.refuse_blocked`). The writes check the block again, for
    a takedown that commits during the build.

    A build that read source rows an operator named refuses with `NamedRowsRead`, and this process
    refuses the next one for a recheck window without reading the source, while the same rows are
    named."""
    with phase("block_read"):
        start = deps.version_writer.refuse_blocked(stored.spec_id)
    # A lift, or other rows named, makes another key, so the next build reads the source at once.
    refused = ("named_rows", stored.spec_id, start.withheld)
    if start.withheld and (kept := deps.rebuilds.answer_kept(refused, now=deps.now())) is not None:
        raise deps.version_writer.rows_refusal(cast("WithheldRows", kept.value))
    if not readable:
        refuse_relabelled(stored, requests)
    try:
        ceiling = _admitted_ceiling(
            stored,
            requests=requests,
            options=options,
            deps=deps,
            coverage_snapshot=coverage_snapshot,
            admitted=admitted,
            reset_spacing=reset_spacing,
        )
        with bound_variable_breadth(deps.variable_breadth, refuse_unread=True):
            return serve_definition(
                stored=stored,
                requests=requests,
                deps=serve_deps(deps),
                trigger=trigger,
                start=start,
                trace_id=trace_id,
                expected_head=expected_head,
                ceiling=ceiling,
                coverage_stamp=coverage_snapshot.stamp,
                coverage_index=coverage_snapshot.index,
                progress=progress,
                keep_head=keep_head,
            )
    except RowsWithheld as exc:
        deps.rebuilds.keep(refused, exc.rows, until=deps.now() + deps.head_recheck_interval)
        raise deps.version_writer.rows_refusal(exc.rows) from None
    except BODY_POINTING_REFUSALS as exc:
        if strip_pointer:
            without_pointers(exc)
        raise
