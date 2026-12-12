"""The heads of the newest datasets a live root source reads (`RequestHeads`), and their
settling (`settle_heads`).

A Spec root, and a dataset root under `latest`, reads its dataset's newest version, one per
dataset in a request whatever its rendering, and is then read as a dataset root naming that
version is (`RootPlanner.at_version`), so the two key alike. A head confirmed inside the recheck window
whose stored frame is servable and whose year coverage is counted names that version from its
records (`current.fresh_head_version`). Any other head is settled (`settle_heads`): judged as
the definition door judges it and rebuilt when stale, inline within the sync budget for the
first `analysis_settle_inline_rebuilds` stale heads of a request, while any other rebuild
answers `AnalysisPending` naming its operation and one that failed and will not be retried
refuses as the refresh door refuses it (`RefreshRebuildFailed`). A source given
`settled` versions settles no head: a dataset neither names nor its records serve raises
`HeadsUnsettled`, so the door settles every such head in one job and keys the request again.
Any other source settles a head on its thread. A newest root whose version links a servable stored frame whose
bytes are gone cannot be read or rendered until the head rebuilds. A source that settles heads
settles that head once more itself, the frame named unusable, when a render meets the gone
bytes while the root resolves or is located, and reads the version again once the rebuild
stores its frame; a rebuild that names another version answers pending, so a retry keys the
request on it (`RequestHeads.settle_unreadable`). A source given `settled`, and a read
inside a run's reservation, where a rebuild would reserve inside it, refuse
`HeadFrameUnreadable` naming the frame, for a door that settles the head again.

Under `latest: "stored"` a Spec or dataset root reads the version its dataset's stored head
names, judged by the rules of the head GET from records alone (`current.stored_head_version`), and
is then read as a dataset root naming that version is (`RequestHeads.stored_head`), so both
key alike. Every root of one dataset reads that one version, and the head's check is submitted
once.
"""

from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.datasets.analysis.roots.plans import (
    RENDERED_ANEW_RETRY_AFTER_S,
    HeadSettledAgain,
    SettleNeeded,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisPending,
    DatasetRoot,
    HeadFrameUnreadable,
    HeadsUnsettled,
    RootPin,
    SpecRoot,
    StoredHead,
)
from dfo_apis.datasets.serving.heads.current import fresh_head_version
from dfo_apis.datasets.serving.heads.head_freshness import stored_head_version
from dfo_apis.datasets.serving.heads.heads import JudgedHead, judge_head, served_spec, settle_head
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_SUBMIT_RETRY_AFTER_MS,
    OperationSubmitted,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.refusals.refresh import RefreshRebuildFailed
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked, StoredArtifactLocation
from dfo_apis.stores.specs.reader import StoredDefinition

__all__ = [
    "settle_heads",
]


def settled_version(
    served: StoredDefinition,
    *,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: str | None = None,
    inline: bool = True,
    judged: JudgedHead | None = None,
) -> str:
    """The dataset version a newest root of `served` reads once its head is settled
    (`doors.definition.settle_head`, given `unusable`, `inline` and `judged`).

    Raises:
        AnalysisPending: The rebuild runs past the inline budget, or is not run inline,
            naming its operation.
        RefreshRebuildFailed: The rebuild failed and will not be retried.
    """
    try:
        return settle_head(
            stored=served,
            deps=deps,
            trace_id=trace_id,
            unusable=unusable,
            inline=inline,
            judged=judged,
        )
    except OperationSubmitted as submitted:
        operation = submitted.operation
        if operation.state == "failed":
            raise RefreshRebuildFailed(
                operation_id=operation.id,
                refusal_code=operation.refusal_code,
                refusal=operation.refusal,
            ) from None
        raise _pending(operation.id) from None


def settle_heads(
    heads: Mapping[str, str],
    *,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The dataset version each newest dataset `heads` names reads, each head settled in turn
    (`settled_version`), for a request keyed by a source given `settled` (`HeadsUnsettled`). `heads`
    maps each served id to an id a root posted it under. The posted id is resolved again here,
    and each version is filed under the served id that resolution names, the definition it
    settled, so a registry change since keying files no version under a definition it was
    not read from, and two posted ids that now name one definition settle it once. `unusable`
    maps a served id to the digest of a stored frame of its head's version a read found missing
    or corrupt, so that head rebuilds (`HeadFrameUnreadable`).

    Every head is judged first, a kept head's frame renewed when aged and nothing rebuilt
    (`doors.definition.judge_head`). The first `analysis_settle_inline_rebuilds` heads that
    need a rebuild then rebuild inline, and every other one submits its rebuild as an
    operation before they start, so one request's settle does a bounded share of inline work
    while its operations run. At 0 every rebuild is submitted. Every head is settled before a
    pending one answers, so one pending answer names every rebuild the request waits on.

    Raises:
        AnalysisPending: A rebuild runs past the inline budget or past the inline rebuilds,
            every such rebuild named.
        RefreshRebuildFailed: A rebuild failed and will not be retried.
        As `served_spec` and `settle_head`.
    """
    settled: dict[str, str] = {}
    pending: list[AnalysisPending] = []
    # Two posted ids a registry change has moved to one served definition settle it once.
    distinct: dict[str, StoredDefinition] = {}
    for posted in heads.values():
        stored = served_spec(spec_id=posted, deps=deps, trace_id=trace_id)
        distinct.setdefault(stored.spec_id, stored)
    served = list(distinct.values())
    judged = [
        judge_head(
            stored=stored,
            deps=deps,
            trace_id=trace_id,
            unusable=(unusable or {}).get(stored.spec_id),
        )
        for stored in served
    ]
    kept = [index for index, head in enumerate(judged) if head.version is not None]
    cold = [index for index, head in enumerate(judged) if head.version is None]
    inline = cold[: deps.settings.analysis_settle_inline_rebuilds]
    for index in [*kept, *cold[len(inline) :], *inline]:
        stored = served[index]
        try:
            settled[stored.spec_id] = settled_version(
                stored,
                deps=deps,
                trace_id=trace_id,
                unusable=(unusable or {}).get(stored.spec_id),
                inline=index in inline,
                judged=judged[index],
            )
        except AnalysisPending as waiting:
            pending.append(waiting)
    if pending:
        raise AnalysisPending(
            operations=list(
                dict.fromkeys(operation for waiting in pending for operation in waiting.operations)
            ),
            retry_after_s=max(waiting.retry_after_s for waiting in pending),
        )
    return settled


def _pending(operation_id: str) -> AnalysisPending:
    return AnalysisPending(
        operations=(operation_id,), retry_after_s=OPERATION_SUBMIT_RETRY_AFTER_MS / 1000
    )


class RequestHeads:
    """The heads of the newest datasets one source reads, and the version each reads, by its
    served id. Given `settled`, it settles no head and reads the versions named there
    (`settle_heads`); given none, it settles each head on the source's thread (`settle`), and
    once more when a render finds the head version's stored frame gone
    (`settle_unreadable`). Each source has its own."""

    def __init__(self, *, deps: DefinitionDeps, settled: Mapping[str, str] | None) -> None:
        self._deps = deps
        # The stored head each dataset's first root under `latest: "stored"` resolved to, by
        # its served id, or the refusal or pending answer it met, so every root of a dataset
        # reads one version and its check is submitted once.
        self._heads: dict[str, StoredHead | Exception] = {}
        # Whether a newest dataset's head is settled here, and the version each newest dataset
        # reads, by its served id, written once per dataset.
        self._settles = settled is None
        self._versions: dict[str, str] = dict(settled or {})
        # The newest datasets whose head this source settled once more, by served id, so a
        # head is settled again at most once a request.
        self._settled_again: set[str] = set()

    @property
    def versions(self) -> Mapping[str, str]:
        """The dataset version each newest dataset this source resolved reads, by its served
        id, with every version it was given as `settled`."""
        return dict(self._versions)

    def settle(self, served: StoredDefinition, *, trace_id: str | None) -> None:
        """Settle the head of `served` on this thread (`settled_version`) and keep the version it
        names for its served id."""
        self._versions[served.spec_id] = settled_version(served, deps=self._deps, trace_id=trace_id)

    def stored_head(self, root: SpecRoot | DatasetRoot, *, trace_id: str | None) -> StoredHead:
        """The head of `root`'s dataset under `latest: "stored"`
        (`current.stored_head_version`), which `root` is then read at as a dataset root naming
        that version is (`RootPlanner.at_version`), so the two resolve to one record and one version. The
        first root of a dataset reads the head and submits its check, and every later root of
        it reads that version, judged for revocation under the id it posts. A head the rules
        cannot serve answers pending on its queued rebuild, and a check or rebuild that failed
        for good refuses as a dataset root whose queued rebuild failed does
        (`RefreshRebuildFailed`).

        Raises:
            AnalysisPending: The dataset has no servable head, and its rebuild is queued.
            RefreshRebuildFailed: The head's check or rebuild failed for good.
            SnapshotRevoked: The head's version is taken down.
        """
        served = served_spec(spec_id=root.spec_id, deps=self._deps, trace_id=trace_id)
        head = self._heads.get(served.spec_id)
        if head is None:
            head = self.head_of(served, posted=root.spec_id)
            # A revocation is judged under the id each root posts (`RootPlanner.at_version` judges it for
            # a head read already), so it is never shared with a root posted under another id.
            if not isinstance(head, SnapshotRevoked):
                self._heads[served.spec_id] = head
        if isinstance(head, Exception):
            raise head
        return head

    def head_of(self, served: StoredDefinition, *, posted: str) -> StoredHead | Exception:
        """The stored head of `served`, read under revocations of `posted`, or the pending
        answer or refusal it meets in its place."""
        try:
            version = stored_head_version(served, deps=self._deps, revoked_under=(posted,))
        except OperationSubmitted as submitted:
            operation = submitted.operation
            if operation.state == "failed":
                return RefreshRebuildFailed(
                    operation_id=operation.id,
                    refusal_code=operation.refusal_code,
                    refusal=operation.refusal,
                )
            return _pending(operation.id)
        except SnapshotRevoked as revoked:
            return revoked
        return StoredHead(
            spec_id=served.spec_id,
            content_version=version.content_version,
            freshness=version.freshness,
        )

    def newest_version(self, served: StoredDefinition, *, posted: str, trace_id: str | None) -> str:
        """The dataset version every newest root of `served` in this request reads: the one
        `settled`, an earlier root or a settle here named, else the one its head's records
        serve (`current.fresh_head_version`).

        Raises:
            HeadsUnsettled: Given `settled`, the head's records cannot serve it.
            SettleNeeded: Given no `settled`, only a settle names it (`Needs`, `head`).
        """
        version = self._versions.get(served.spec_id)
        if version is None:
            version = fresh_head_version(served, deps=self._deps)
        if version is None and not self._settles:
            raise HeadsUnsettled({served.spec_id: posted})
        if version is None:
            raise SettleNeeded(served)
        self._versions[served.spec_id] = version
        return version

    def settle_unreadable(
        self,
        spec_id: str,
        content_version: str,
        location: StoredArtifactLocation,
        *,
        reason: str,
        trace_id: str | None,
        pinned: RootPin | None,
    ) -> None:
        """Settle `spec_id`'s head once more with `location`'s frame named unusable
        (`settle_head`), so the head rebuilds and stores its frame again, when
        `content_version` is the version this source read for `spec_id`'s newest roots and
        the source settles heads, the first time this request meets it. A rebuild that names
        the same version has stored its frame again, so the caller reads it again. One that
        names another version answers pending, as a render that names another frame does
        (`_rendered`), since roots resolved before may have read the earlier version and a
        request reads one version of a dataset: a retry keys it on the new one. A source given
        `settled`, or one that settled the head again already, refuses as
        `refuse_unreadable`. Any other version returns, for the caller's refusal.

        Raises:
            HeadSettledAgain: The head was settled again at the same version.
            AnalysisPending: The head settled again names another version, with no operation
                and `RENDERED_ANEW_RETRY_AFTER_S`, or as `settled_version`.
            HeadFrameUnreadable: As `refuse_unreadable`.
            RefreshRebuildFailed: As `settled_version`.
        """
        if (
            self._versions.get(spec_id) != content_version
            or not self._settles
            or spec_id in self._settled_again
        ):
            self.refuse_unreadable(spec_id, content_version, location, reason=reason, pinned=pinned)
            return
        self._settled_again.add(spec_id)
        served = served_spec(spec_id=spec_id, deps=self._deps, trace_id=trace_id)
        settled = settled_version(
            served, deps=self._deps, trace_id=trace_id, unusable=location.artifact_digest
        )
        if settled != content_version:
            raise AnalysisPending(operations=(), retry_after_s=RENDERED_ANEW_RETRY_AFTER_S)
        raise HeadSettledAgain(spec_id)

    def refuse_unreadable(
        self,
        spec_id: str,
        content_version: str,
        location: StoredArtifactLocation,
        *,
        reason: str,
        pinned: RootPin | None,
    ) -> None:
        """Refuse `HeadFrameUnreadable` naming `location`, and the file a pinned root pins
        (`pinned`), when `content_version` is the version
        this source read for `spec_id`'s newest roots, whose head a settle can rebuild. Any
        other version returns, for the caller's refusal.

        Raises:
            HeadFrameUnreadable: As above.
        """
        if self._versions.get(spec_id) != content_version:
            return
        raise HeadFrameUnreadable(
            spec_id=spec_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
            reason=reason,
            pin=pinned,
        )
