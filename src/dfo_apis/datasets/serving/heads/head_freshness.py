from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TypeGuard, cast

from dfo_apis.datasets.identities.adapter import definition_read_scope, family_basis
from dfo_apis.datasets.models.manifest import Manifest, year_coverage_counted
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.timings import count, label, phase
from dfo_apis.datasets.serving.operations.head_check import (
    HeadFreshness,
    head_check_operation,
    request_head_check,
    submit_head_check,
)
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
    HeadLoader,
    head_family,
    logger,
    stamp_trace,
)
from dfo_apis.datasets.serving.reads.frame_rendering import head_rendering
from dfo_apis.datasets.serving.reads.snapshots import read_stored_version
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.wire.records.versions import SubjectHead, Trigger
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.dataset_records.snapshot import BuildBlocked
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.dependencies import (
    decode_dependencies,
    dependency_changes,
    refreshed_dependencies,
    run_imported_data,
    scope_unsettled,
    serves_several_latest_periods,
    unstamped_donor_membership,
)
from dfo_data_tools.materialise.run.request import MaterialisationRequest, definition_family
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled

__all__ = [
    "HeadRead",
    "StoredHeadAnswer",
    "StoredHeadVersion",
    "serve_fresh_head",
    "serve_stored_head",
    "stored_head_servable",
    "stored_head_version",
]


@dataclass(frozen=True)
class HeadRead:
    """The served definition and its head as read from the head store, `head` `None` when the
    subject has none. `verdict` is the freshness verdict a caller already reached on it
    (`serve_current_head`), so `serve_current` neither reads nor judges the head again.
    `rebuilds_ended` is `RebuildFlights.ended` from before the read."""

    stored: StoredDefinition
    head: SubjectHead | None
    rebuilds_ended: int
    verdict: Freshness | None = None


def rebuild_mark(head: SubjectHead | None) -> tuple[str, datetime] | None:
    """What a rebuild writes to a head and a confirmation leaves alone."""
    return None if head is None else (head.content_version, head.materialised_at)


def _head_import(head: SubjectHead) -> str | None:
    """The `imported_data` digest `head`'s run was keyed on (`run_imported_data`), or `None`."""
    keyed = head.dependencies.get("imported_data") if head.dependencies is not None else None
    return keyed if isinstance(keyed, str) else None


def _import_replaced(head: SubjectHead) -> bool:
    """Whether `head` is keyed on an import other than the one the bound graph release
    includes. A head keyed on none, or a call with no release bound, has none to compare."""
    keyed = _head_import(head)
    bound = bound_release_or_none()
    return keyed is not None and bound is not None and keyed != bound.imported_data


def _serves_mixed_latest_years(head: SubjectHead) -> bool:
    """Whether `head`'s version serves its `latest` members at different periods: its
    fingerprint records them served at more than one (`serves_several_latest_periods`, read
    whatever the fingerprint's schema), or, with no fingerprint, its version record stores a
    `latest` window spanning several years (`SubjectHead.mixed_latest_window`). Such a
    version was minted before a `latest` read served one period, and its next mint
    rebuilds."""
    if head.dependencies is None:
        return head.mixed_latest_window
    return serves_several_latest_periods(head.dependencies)


def _donor_membership_moved(head: SubjectHead) -> bool:
    """Whether `head`'s run read DAC2a or the CRS under a provider membership other than the one
    deployed now (`dfo_data_tools.materialise.run.dependencies.unstamped_donor_membership`): it read private
    providers' rows where an ODA provider side now lists official providers alone. Such a head does not
    serve on any head path, and its next mint rebuilds."""
    return unstamped_donor_membership(head.dependencies)


def max_age(head: SubjectHead, *, deps: DefinitionDeps) -> timedelta:
    """The age past which `head` rebuilds: `head_imported_data_max_age_seconds` for a head
    keyed on the bound release's import, `head_max_age` for any other."""
    if _head_import(head) is not None and bound_release_or_none() is not None:
        return timedelta(seconds=deps.settings.head_imported_data_max_age_seconds)
    return deps.head_max_age


def keeps_place_over_fallback(head: SubjectHead | None) -> bool:
    """Whether `head` stays in place of a rebuild that took the countries with data because a
    read of the full list of places timed out or failed, when it can answer the call: its own
    run read the full list, and its version may still be served, so it is not revoked, is keyed
    on no replaced import, serves its `latest` members at one period, was read under the current
    provider membership and has no row of a series the registry excludes."""
    return (
        head is not None
        and not head.revoked
        and not scope_unsettled(head.dependencies)
        and not _import_replaced(head)
        and not _serves_mixed_latest_years(head)
        and not _donor_membership_moved(head)
        and not head.serves_excluded_series
    )


def confirm_kept_head(head: SubjectHead, *, reason: str, deps: DefinitionDeps) -> None:
    """Confirm `head` after a rebuild of it for `reason` failed or fell short, so it serves for
    a recheck window before the next one is tried, stating the family it stated before. The
    log line gives the head's age, which the confirmation leaves out of `confirmed_at`. Called
    from the handler of the rebuild's exception, which the line includes. A head on a revoked
    version serves nothing, and its window only spaces its rebuilds. A blocked dataset
    (`build_blocked`) is not confirmed, so its next rebuild is due as soon as the block is
    lifted. A failure to write the confirmation is logged, and the next call then tries the
    rebuild."""
    logger.warning(
        "Datasets: a rebuild of %r (%s) left the head %s in place, %d s after its run",
        head.subject_id,
        reason,
        head.content_version,
        (deps.now() - head.materialised_at).total_seconds(),
        exc_info=True,
    )
    basis = family_basis(deps)
    try:
        if build_blocked(head.subject_id, deps=deps) is not None:
            return
        deps.head_store.confirm_head(
            subject_id=head.subject_id,
            content_version=head.content_version,
            family=head_family(head, basis=basis),
            basis=basis,
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets: confirming the kept head of %r failed", head.subject_id, exc_info=True
        )


def head_is_fresh(head: SubjectHead, *, now: datetime, deps: DefinitionDeps) -> bool:
    """Whether `head` was confirmed inside the recheck window and the import it is keyed
    on, if any, is still the bound release's."""
    return now - head.confirmed_at < deps.head_recheck_interval and not _import_replaced(head)


def _labels_repair_due(head: SubjectHead, *, now: datetime, deps: DefinitionDeps) -> bool:
    """Whether `head` rebuilds to read its version's labels: its version's record has a
    profile whose labels were not read (`SubjectHead.labels_incomplete`) and the head was
    materialised at least `head_recheck_interval` ago. Every rebuild moves `materialised_at`,
    one that fails the read again included, so a version whose labels keep failing rebuilds at
    most once per recheck window, and the rebuild that reads them clears the marker
    (`version_store._refresh_labelled_profile`)."""
    return bool(head.labels_incomplete) and now - head.materialised_at >= deps.head_recheck_interval


def head_serves_fresh(head: SubjectHead, *, now: datetime, deps: DefinitionDeps) -> bool:
    """Whether `head` serves by its recheck window alone (`head_is_fresh`) with no label
    repair (`_labels_repair_due`) due, its provider membership current
    (`_donor_membership_moved`) and no row of a series the origin registry excludes
    (`SubjectHead.serves_excluded_series`)."""
    return (
        head_is_fresh(head, now=now, deps=deps)
        and not _labels_repair_due(head, now=now, deps=deps)
        and not _donor_membership_moved(head)
        and not head.serves_excluded_series
    )


def stored_head_servable(
    head: SubjectHead | None,
    *,
    now: datetime,
    recheck_interval: timedelta,
    serve_stale_max_age: timedelta,
) -> TypeGuard[SubjectHead]:
    """Whether a stored read serves from `head` at `now` by its head rule alone, before its
    version's revocation is read: a head keyed on no import, or on the one the bound release
    includes, confirmed inside `recheck_interval` or materialised less than
    `serve_stale_max_age` (`head_serve_stale_max_age_seconds`) ago. No head, a replaced import,
    a version serving its `latest` members at different years (`_serves_mixed_latest_years`),
    a run read under another provider membership (`_donor_membership_moved`), a version with
    rows of a series the origin registry excludes (`SubjectHead.serves_excluded_series`) and a
    head past that ceiling do not serve.

    `serve_stored_head`, `stored_head_version` and the stored-head check
    (`stored_heads.dataset_heads`) judge a head by this one rule, so the check answers the
    version a `latest: "stored"` read serves."""
    if (
        head is None
        or _import_replaced(head)
        or _serves_mixed_latest_years(head)
        or _donor_membership_moved(head)
        or head.serves_excluded_series
    ):
        return False
    return (
        now - head.confirmed_at < recheck_interval
        or now - head.materialised_at < serve_stale_max_age
    )


def build_blocked(subject_id: str, *, deps: DefinitionDeps) -> BuildBlocked | None:
    """The refusal a build of `subject_id` meets now, `None` when no takedown blocks it."""
    try:
        with phase("block_read"):
            deps.version_writer.refuse_blocked(subject_id)
    except BuildBlocked as blocked:
        return blocked
    return None


# The rebuild reasons that name no fingerprint member (`serve_current`).
_NO_HEAD = "no_head"


_MAX_AGE = "max_age"


_IMPORTED_DATA = "imported_data"


_UNSERVABLE = "unservable"


_YEAR_COVERAGE = "year_coverage"


_LABELS_INCOMPLETE = "labels_incomplete"


# A head whose version is revoked answers nothing, so matching sources do not keep it.
REVOKED = "revoked"
SCOPE_UNSETTLED = "scope_unsettled"


# A head whose members serve at different `latest` years rebuilds under the fingerprint
# member that records those years, the reason the fingerprint check gives the same cause.
_LATEST_YEARS = "latest_years"


# A head whose run read DAC2a or the CRS under another provider membership rebuilds under the
# fingerprint member that records it.
_DONOR_MEMBERSHIP = "donor_membership"


# A head whose version has rows of a series the origin registry excludes under the provenance
# it was read from.
_EXCLUDED_SERIES = "excluded_series"


def _fingerprint_changes(
    head: SubjectHead,
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    coverage: CoverageIndex,
    code_index: CodeIndex,
) -> tuple[str, ...]:
    """The members of `head`'s dependency fingerprint that differ from the one a run over
    `requests` would record now, read in one graph call, elected from `coverage` and digested
    under `dfo_data_tools.indexes.code_index` (`refreshed_dependencies`). A head with no readable fingerprint differs
    on `schema` and reads nothing."""
    stored = decode_dependencies(head.dependencies) if head.dependencies is not None else None
    if stored is None:
        return ("schema",)
    return dependency_changes(
        head.dependencies,
        refreshed_dependencies(
            stored, requests, graph=graph, coverage=coverage, code_index=code_index
        ),
    )


def _catalogue_unkeys(head: SubjectHead, requests: Sequence[MaterialisationRequest]) -> bool:
    """Whether `head` is keyed on an import the bound origin catalogue would not key a
    run over `requests` on: `run_imported_data` over their statistical variables and the head's sources and
    rate tables differs from the head's key, as when a catalogue built since lists base Data
    Commons as with a member. Reads memory alone."""
    keyed = _head_import(head)
    stored = decode_dependencies(head.dependencies) if head.dependencies is not None else None
    if keyed is None or stored is None:
        return False
    current = run_imported_data(
        stat_vars=(request.stat_var for request in requests),
        provenances=[ref for ref, _ in (*stored.sources, *stored.conversion_sources)],
    )
    return current != keyed


@dataclass(frozen=True)
class Freshness:
    """A head freshness verdict: the head to serve, or `None` and why the call rebuilds."""

    head: SubjectHead | None
    rebuild_reason: str | None = None


def source_change(
    head: SubjectHead,
    *,
    stored: StoredDefinition,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    deps: DefinitionDeps,
    coverage: CoverageIndex,
) -> tuple[str | None, Sequence[MaterialisationRequest]]:
    """The reason a comparison of `head` with its sources asks for a rebuild, `None` when they
    match, and the resolved `requests` it compared: the bound catalogue keys the head on no
    import now (`_catalogue_unkeys`), or a member of its dependency fingerprint changed. One
    graph read, under the definition's pinned provenances (`adapter.definition_read_scope`)."""
    with (
        definition_read_scope(MemberQuery(stored.identity), code_index=deps.code_index),
        phase("fingerprint"),
    ):
        resolved = requests()
        if _catalogue_unkeys(head, resolved):
            return _IMPORTED_DATA, resolved
        changes = _fingerprint_changes(
            head, resolved, graph=deps.graph, coverage=coverage, code_index=deps.code_index
        )
    return ",".join(changes) or None, resolved


def blocked_source_changed(
    head: SubjectHead,
    *,
    stored: StoredDefinition,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    deps: DefinitionDeps,
    coverage: CoverageIndex,
) -> bool:
    """Whether the sources of `head`, whose dataset a takedown blocks, changed since its run
    (`source_change`). A blocked head is not confirmed, so the answer is kept for a recheck
    window in its place, and simultaneous callers share one comparison
    (`RebuildFlights.kept`). A comparison that fails says nothing of the sources, so it is
    logged and the last answer known for this head is kept for another window, unchanged when
    there is none. A caller whose wait for another's comparison is refused, as at its deadline,
    gets that last answer too, and keeps nothing."""
    key = ("source_change", head.subject_id, head.content_version, head.confirmed_at)
    last_known = functools.partial(deps.rebuilds.last_kept, key, False)

    def compare() -> bool:
        try:
            changed, _ = source_change(
                head, stored=stored, requests=requests, deps=deps, coverage=coverage
            )
        except MaterialisationCancelled:
            raise
        except Exception:
            logger.warning(
                "Datasets: comparing the blocked head %s of %r with its sources failed",
                head.content_version,
                head.subject_id,
                exc_info=True,
            )
            return last_known()
        return changed is not None

    try:
        return deps.rebuilds.kept(
            key,
            compare,
            now=deps.now,
            lasts=deps.head_recheck_interval,
            deadline=deps.deadline,
            wait_seconds=deps.settings.materialise_wait_seconds,
        )
    except MintBackpressure:
        return last_known()


def judge_head(
    head: SubjectHead | None,
    *,
    stored: StoredDefinition,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    now: datetime,
    deps: DefinitionDeps,
    coverage: CoverageIndex,
) -> Freshness:
    """Whether `head`, the head of the served definition `stored`, is current (`serve_current`'s
    head rule). A head whose version serves its `latest` members at different years
    (`_serves_mixed_latest_years`) rebuilds under `latest_years`, and one read under another
    provider membership (`_donor_membership_moved`) under `donor_membership`, and one with rows
    of a series the origin registry excludes (`SubjectHead.serves_excluded_series`) under
    `excluded_series`, fresh or not, as `stored_head_servable` refuses all three. A head keyed on an import the bound release does not include rebuilds, and so
    does one the bound catalogue would key on none now (`_catalogue_unkeys`). A head past the
    recheck window and younger than its maximum age (`max_age`) whose fingerprint matches is
    confirmed, and the verdict serves the head the confirmation wrote,
    or the head a concurrent update left. The confirmation writes the family the check resolved
    under the serving basis. The fingerprint read and its election from
    `coverage` run under the definition's pinned provenances
    (`adapter.definition_read_scope`), as its materialisation does. A head whose version's
    labels were not read rebuilds once it has stood a recheck window (`_labels_repair_due`),
    fresh or not, with no fingerprint read. A head past the recheck window whose run took the
    countries with data because a read of the full list of places timed out or failed
    (`dependencies.scope_unsettled`) rebuilds to read the other places. This check never
    confirms such a head, so its window counts from the run, or from the last rebuild that
    failed and left it in place (`current.serve_current`).

    A head whose version is revoked (`SubjectHead.revoked`) is never confirmed either: past the
    recheck window it rebuilds with no fingerprint read, whatever its scope, since a correction
    can leave every fingerprint member as it was. A rebuild that finds the withdrawn rows again
    moves the head's timestamps, and one that fails confirms the head (`confirm_kept_head`), so
    either is the only one in its window, and the head's withdrawal refuses the calls meanwhile.
    Neither the head's age, its labels nor its `latest` periods ask for an earlier one. A
    replaced import does, since a new import can hold the correction. While a takedown blocks
    the dataset the rebuild is refused before it reads a source
    (`current.materialise_and_record`)."""
    subject_id = stored.spec_id
    if head is None:
        return Freshness(head=None, rebuild_reason=_NO_HEAD)
    if head.revoked:
        if head_is_fresh(head, now=now, deps=deps):
            return Freshness(head=head)
        return Freshness(head=None, rebuild_reason=REVOKED)
    if _serves_mixed_latest_years(head):
        return Freshness(head=None, rebuild_reason=_LATEST_YEARS)
    if _donor_membership_moved(head):
        return Freshness(head=None, rebuild_reason=_DONOR_MEMBERSHIP)
    if head.serves_excluded_series:
        return Freshness(head=None, rebuild_reason=_EXCLUDED_SERIES)
    if head_serves_fresh(head, now=now, deps=deps):
        return Freshness(head=head)
    if _import_replaced(head):
        return Freshness(head=None, rebuild_reason=_IMPORTED_DATA)
    if now - head.materialised_at >= max_age(head, deps=deps):
        return Freshness(head=None, rebuild_reason=_MAX_AGE)
    if _labels_repair_due(head, now=now, deps=deps):
        return Freshness(head=None, rebuild_reason=_LABELS_INCOMPLETE)
    if scope_unsettled(head.dependencies):
        return Freshness(head=None, rebuild_reason=SCOPE_UNSETTLED)
    changed, resolved = source_change(
        head, stored=stored, requests=requests, deps=deps, coverage=coverage
    )
    if changed is not None:
        return Freshness(head=None, rebuild_reason=changed)
    written = deps.head_store.confirm_head(
        subject_id=subject_id,
        content_version=head.content_version,
        family=definition_family(resolved),
        basis=family_basis(deps),
    )
    # A concurrent update won. Serve its head.
    winner = written if written is not None else deps.head_store.read_head(subject_id)
    if winner is None:
        return Freshness(head=None, rebuild_reason=_NO_HEAD)
    return Freshness(head=winner)


def serve_head(
    served_head: SubjectHead,
    *,
    subject_id: str,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    options: MintOptions | None,
    trace_id: str | None,
    load_head: HeadLoader | None,
    render: bool = True,
    revoked_under: Sequence[str] = (),
) -> Manifest | str:
    """The stored manifest answering the call from `served_head`, stamped `served_from: head`,
    or the reason the call rebuilds: `_UNSERVABLE` when the head cannot answer it, and
    `_YEAR_COVERAGE` when its version is a frame of one year whose year coverage was never
    counted (`year_coverage_counted`). The rebuild counts it, on the stored version when it
    makes the same one (`VersionRecordWriter.write_version`), so a head rebuilds once for it.
    `load_head` replaces `head_rendering`, and `revoked_under` is `load_stored`'s."""
    if load_head is not None:
        manifest = load_head(served_head.content_version, coverage_snapshot)
    else:
        manifest = head_rendering(
            subject_id=subject_id,
            content_version=served_head.content_version,
            deps=deps,
            options=options,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            render=render,
            revoked_under=revoked_under,
        )
    if manifest is None:
        return _UNSERVABLE
    if year_coverage_uncounted(manifest):
        return _YEAR_COVERAGE
    return stamp_trace(
        manifest,
        served_from="head",
        confirmed_at=served_head.confirmed_at,
        family=head_family(
            served_head,
            basis=family_basis(deps),
        ),
        coverage_stamp=coverage_snapshot.stamp,
    )


def year_coverage_uncounted(manifest: Manifest) -> bool:
    """Whether `manifest` is a frame of one year whose year coverage was never counted
    (`year_coverage_counted`), which a head rebuilds once to count."""
    window = manifest.coverage.window or {}
    return (
        window.get("start_year") is not None
        and window.get("start_year") == window.get("end_year")
        and not year_coverage_counted(manifest.coverage.model_dump(mode="json"))
    )


# The counts every serve's timings line includes: upstream requests, store transactions,
# `signBlob` calls and the milliseconds spent waiting for a ledger reservation.
_SERVE_COUNTS = (
    "sdmx_requests",
    "graph_requests",
    "db_transactions",
    "sign_blob_calls",
    "permit_wait_ms",
)


def serve_judged_head(
    verdict: Freshness,
    *,
    subject_id: str,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    options: MintOptions | None,
    trace_id: str | None,
    load_head: HeadLoader | None,
    revoked_under: Sequence[str],
) -> Manifest | str:
    """`serve_head` on the head `verdict` serves, or the reason the call rebuilds."""
    if verdict.head is None:
        return cast(str, verdict.rebuild_reason)
    return serve_head(
        verdict.head,
        subject_id=subject_id,
        deps=deps,
        coverage_snapshot=coverage_snapshot,
        options=options,
        trace_id=trace_id,
        load_head=load_head,
        revoked_under=revoked_under,
    )


def labelled(manifest: Manifest, *, trigger: Trigger) -> Manifest:
    label("trigger", trigger)
    label("served_from", cast(str, manifest.trace["served_from"]))
    # Start every count, so a serve that did not send any request logs zero.
    for name in _SERVE_COUNTS:
        count(name, 0)
    return manifest


def serve_fresh_head(
    stored: StoredDefinition,
    *,
    deps: DefinitionDeps,
    options: MintOptions | None,
    trigger: Trigger,
    trace_id: str | None,
    revoked_under: Sequence[str] = (),
) -> Manifest | HeadRead:
    """The head's answer when the head is current and has the requested rendering, or the
    head it read. `revoked_under` is `load_stored`'s.

    This is `serve_current`'s recheck-window branch without rendering. It reads no graph, renders
    nothing, and materialises nothing, so it runs on the read executor. A `HeadRead` hands the call
    to the work executor, whose `serve_current` starts from that head.
    """
    with phase("coverage"):
        coverage_snapshot = deps.coverage.snapshot()
    rebuilds_ended = deps.rebuilds.ended
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    if head is None or not head_serves_fresh(head, now=deps.now(), deps=deps):
        return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended)
    served = serve_head(
        head,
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
        return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended)
    return labelled(served, trigger=trigger)


@dataclass(frozen=True)
class StoredHeadAnswer:
    """A stored head's answer to `GET /api/datasets/{id}` and the `x-dfo-freshness` it states
    (`serve_stored_head`)."""

    manifest: Manifest
    freshness: HeadFreshness


def serve_stored_head(
    stored: StoredDefinition,
    *,
    deps: DefinitionDeps,
    options: MintOptions,
    trigger: Trigger,
    trace_id: str | None,
    revoked_under: Sequence[str] = (),
) -> StoredHeadAnswer | HeadRead:
    """The head's answer when it has the requested rendering and can serve without a check,
    with its freshness, or the head it read. `revoked_under` is `load_stored`'s.

    `serve_fresh_head` with a stale branch, for the GET alone. A head confirmed inside the
    recheck window answers `current`. Past the window, a head whose import is not replaced and
    whose `materialised_at` is younger than `head_serve_stale_max_age_seconds` answers too, past
    `head_max_age` included, and its check runs on the worker as an operation
    (`submit_head_check`): `pending` while it runs or its task is created or its submission is
    younger than the time the create is given, `stale` when it could not be recorded, its task
    is still not created after that time, or its last run failed and may be tried again a
    recheck window after it was queued (`head_check_state`). The read records the check's
    row, and the door joins the create before its response leaves. No head, a replaced import, a
    head past that ceiling, a missing rendering, an uncounted year coverage (`serve_head`), or
    a check that failed for good hand the call to the work executor, as `serve_fresh_head` does,
    so the refusal that ended the check reaches the caller. So does a head past the window whose
    dataset a takedown blocks, with no check queued: the call confirms the head, or refuses with
    `BuildBlocked` when it is due for a rebuild. It reads no graph, renders nothing,
    and materialises nothing.
    """
    with phase("coverage"):
        coverage_snapshot = deps.coverage.snapshot()
    rebuilds_ended = deps.rebuilds.ended
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    now = deps.now()
    if not stored_head_servable(
        head,
        now=now,
        recheck_interval=deps.head_recheck_interval,
        serve_stale_max_age=timedelta(seconds=deps.settings.head_serve_stale_max_age_seconds),
    ):
        return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended)
    fresh = head_is_fresh(head, now=now, deps=deps)
    served = serve_head(
        head,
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
        return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended)
    freshness: HeadFreshness = "current"
    if not fresh:
        try:
            blocked = build_blocked(stored.spec_id, deps=deps)
        except DatasetsStoreUnavailable:
            logger.warning(
                "Datasets head check for %r not submitted; serving the head as stale",
                stored.spec_id,
                exc_info=True,
            )
            label("freshness", "stale")
            return StoredHeadAnswer(manifest=labelled(served, trigger=trigger), freshness="stale")
        if blocked is not None:
            return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended)
        check = submit_head_check(
            subject_id=stored.spec_id,
            coverage_stamp=coverage_snapshot.stamp,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            backlog_max=deps.settings.operation_backlog_max,
            task_creates=deps.task_creates,
            reset_spacing=deps.head_recheck_interval,
        )
        if check == "failed":
            return HeadRead(stored=stored, head=head, rebuilds_ended=rebuilds_ended)
        freshness = check
    label("freshness", freshness)
    return StoredHeadAnswer(manifest=labelled(served, trigger=trigger), freshness=freshness)


@dataclass(frozen=True)
class StoredHeadVersion:
    """The dataset version a stored head names and the freshness the head GET states for it
    (`stored_head_version`)."""

    content_version: str
    freshness: HeadFreshness


def stored_head_version(
    stored: StoredDefinition, *, deps: DefinitionDeps, revoked_under: Sequence[str] = ()
) -> StoredHeadVersion:
    """The version the stored head of `stored` names, judged by `serve_stored_head`'s rules
    from the head and version records alone, for an analysis root under `latest: "stored"`. It
    renders nothing, reads no frame and no graph, and never waits on a rebuild while a head
    exists. A head confirmed inside the recheck window is `current`. Past the window and inside
    `head_serve_stale_max_age_seconds` since its materialisation, the head's check is submitted
    as the GET submits it (`request_head_check`), its task create handed to
    `deps.task_creates`, with the freshness the GET states for it (`head_check_state`). No
    head, a head keyed on an import the bound release does not include,
    and a head past that ceiling queue the rebuild, the head check operation the worker runs
    through `serve_current` (`head_check_operation`), in place of a rebuild in the request.
    `revoked_under` is `load_stored`'s.

    While a takedown blocks the dataset nothing is queued. A head past the window and younger
    than its maximum age (`max_age`) is `stale`, and one the rules cannot serve or past that age
    refuses with `BuildBlocked`, since only a build could answer.

    One difference from the GET is deliberate: a head whose version is a frame of one year
    whose year coverage was never counted serves as it stands, where the GET rebuilds it once
    (`serve_head`'s `_YEAR_COVERAGE`). That rebuild counts the coverage on the version it
    makes, the same version, so the version a root reads and its key do not change.

    A head keyed on the bound release's import whose `head_imported_data_max_age_seconds`
    is at or past the ceiling answers 202 on every request once past the ceiling, since its
    check rebuilds it only past that max age. Only settings with that ceiling at or below the
    imported max age reach it.

    Raises:
        OperationSubmitted: The rebuild is queued, its row pending or running, or a check or
            rebuild failed for good, its row `failed`.
        SnapshotRevoked: The head's version is taken down, or a takedown blocks the build the
            dataset needs (`BuildBlocked`).
        OperationBacklogFull, DatasetsStoreUnavailable: A rebuild could not be queued.
    """
    with phase("coverage"):
        coverage_stamp = deps.coverage.snapshot().stamp
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    queue = functools.partial(
        head_check_operation,
        subject_id=stored.spec_id,
        coverage_stamp=coverage_stamp,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
        backlog_max=deps.settings.operation_backlog_max,
    )
    now = deps.now()
    if not stored_head_servable(
        head,
        now=now,
        recheck_interval=deps.head_recheck_interval,
        serve_stale_max_age=timedelta(seconds=deps.settings.head_serve_stale_max_age_seconds),
    ):
        if (blocked := build_blocked(stored.spec_id, deps=deps)) is not None:
            raise blocked
        raise OperationSubmitted(operation=queue())
    fresh = head_is_fresh(head, now=now, deps=deps)
    # The version's existence and revocation, as `load_stored` checks them, with no manifest,
    # which no caller here reads.
    with phase("snapshot_state"):
        read_stored_version(
            id=stored.spec_id,
            content_version=head.content_version,
            spec_reader=None,
            snapshot_reader=deps.snapshot_reader,
            now=deps.now(),
            revoked_under=revoked_under,
        )
    if fresh:
        return StoredHeadVersion(content_version=head.content_version, freshness="current")
    try:
        if (blocked := build_blocked(stored.spec_id, deps=deps)) is not None:
            if now - head.materialised_at >= max_age(head, deps=deps):
                raise blocked
            return StoredHeadVersion(content_version=head.content_version, freshness="stale")
        state, operation = request_head_check(
            subject_id=stored.spec_id,
            coverage_stamp=coverage_stamp,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            backlog_max=deps.settings.operation_backlog_max,
            task_creates=deps.task_creates,
            reset_spacing=deps.head_recheck_interval,
        )
    except (OperationBacklogFull, DatasetsStoreUnavailable):
        logger.warning(
            "Datasets head check for %r not submitted; resolving the head as stale",
            stored.spec_id,
            exc_info=True,
        )
        return StoredHeadVersion(content_version=head.content_version, freshness="stale")
    if state == "failed":
        raise OperationSubmitted(operation=operation)
    return StoredHeadVersion(content_version=head.content_version, freshness=state)
