"""Move live components to a published head without following v1 slot state."""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast, runtime_checkable

import httpx
from pyarrow import ArrowInvalid

from dfo_apis.datasets.admission.allowance import (
    LiveAllowanceLedger,
    SharedAllowanceLedger,
    allowance_limits,
)
from dfo_apis.datasets.execution.definition import sdmx_deadline
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_LEASE_SECONDS,
    Job,
    JobStore,
    advance_pass,
    complete_job,
    defer_job,
    fence_job,
    pass_cursor,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.presentation.components.mapped_card import draws_saved_card
from dfo_apis.presentation.components.row_projection import (
    saved_card_rows,
    served_rows,
    stored_rows,
)
from dfo_apis.presentation.components.saved_on import OriginalUnread, saved_on
from dfo_apis.presentation.components.selection import (
    ROW_ENVELOPE_BYTES,
    FallbackReason,
    SelectionRejected,
    draw_selection,
    envelope_bytes,
    read_rows,
)
from dfo_apis.presentation.components.write import Edit, EditConflict, has_account, write_component
from dfo_apis.presentation.config import PresentationSettings
from dfo_apis.presentation.reads.live import LiveFrames, build_live_frame_store
from dfo_apis.presentation.store.provider import close_shared_pool, shared_pool
from dfo_apis.presentation.store.revisions import MappedRevisionStore, SeesWithdrawn
from dfo_apis.presentation.store.v2_component_reads import ROWS_KINDS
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
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.transport import NODE_PATH, FrontDoorRefused
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest

if TYPE_CHECKING:
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)
_BATCH = 100
_MAX_COMPARE_RETRIES = 5

type LegacyDraw = Callable[[Mapping[str, object], v2_versions.Version], list[dict[str, object]]]


NEAR_BOUND_BYTES = ROW_ENVELOPE_BYTES * 9 // 10
"""A switched drawing whose projected rows exceed this many bytes, 90 per cent of the row
envelope, is reported as near the bound: a role label that grows can take it past the bound."""


type LabelFault = Literal["card", "graph_down", "hold"]
"""What a failed label read proves (`label_fault`): `card`, a fault of the drawing's own rows
that every later read of them repeats; `graph_down`, a fault an outage of the graph gives, which
one request or one backend alone can also give, so `LabelReads` confirms it; `hold`, neither."""

type HeldReason = Literal[
    "no_label_reader", "graph_unavailable", "label_read_failed", "no_confirming_read"
]

CARD_FAULT_STATUSES = frozenset({400, 413, 422})
"""Graph statuses that refuse the request a drawing's rows make, so every resend repeats them."""

GRAPH_DOWN_STATUSES = frozenset({401, 403, 408, 429})
"""Graph statuses below 500 that refuse this caller or this moment, whatever the rows: a
refused credential, a timeout and a rate limit. Every 5xx counts as well."""


def _causes(exc: BaseException) -> list[BaseException]:
    """`exc` and each exception it was raised from (`__cause__`)."""
    links: list[BaseException] = []
    link: BaseException | None = exc
    while link is not None and link not in links:
        links.append(link)
        link = link.__cause__
    return links


def label_fault(exc: BaseException) -> LabelFault:
    """What the failed label read `exc` proves, read off `exc` and each exception it was raised
    from (`_causes`), since `GraphClient` raises its read error from the typed fault.

    - `card`: a link is a paged read that does not advance (`GraphNotAdvancingError`), dcids
      the graph omits again when asked for them alone (`GraphOmittedDcidsError`), a read past
      its byte cap (`GraphCapExceededError`), or a graph answer in `CARD_FAULT_STATUSES`.
    - `hold`: otherwise, a link is the UN front door's refusal of a dcid (`FrontDoorRefused`),
      which answers 403 for the dcid alone and not for the caller.
    - `graph_down`: otherwise, a link is a deadline (`GraphDeadlineExceededError`), a
      transport failure (`httpx.TransportError`, timeouts included), an ID token that could
      not be minted (`CloudRunAuthError`), or a graph answer in `GRAPH_DOWN_STATUSES` or 5xx.
    - `hold`: anything else, a 404, a 3xx and an unreadable 2xx body among them.
    """
    links = _causes(exc)
    statuses = {
        link.upstream_status
        for link in links
        if isinstance(link, GraphReadError) and link.upstream_status is not None
    }
    if statuses & CARD_FAULT_STATUSES or any(
        isinstance(link, GraphNotAdvancingError | GraphOmittedDcidsError | GraphCapExceededError)
        for link in links
    ):
        return "card"
    if any(isinstance(link, FrontDoorRefused) for link in links):
        return "hold"
    if (
        statuses & GRAPH_DOWN_STATUSES
        or any(status >= 500 for status in statuses)
        or any(
            isinstance(link, GraphDeadlineExceededError | httpx.TransportError | CloudRunAuthError)
            for link in links
        )
    ):
        return "graph_down"
    return "hold"


CREDENTIAL_REFUSED_STATUSES = frozenset({401, 403})
"""Graph statuses that refuse this service's credential."""


def _refused_credential(exc: BaseException) -> str | None:
    """How the graph credential failed in `exc` or an exception it was raised from: the status
    in `CREDENTIAL_REFUSED_STATUSES`, or `mint_failed` for an ID token that could not be minted
    (`CloudRunAuthError`). `None` for a failure of anything else. A deferred run whose confirming
    read failed so logs `component_pass_graph_credential_refused` at error."""
    for link in _causes(exc):
        if isinstance(link, CloudRunAuthError):
            return "mint_failed"
        if isinstance(link, GraphReadError) and link.upstream_status in CREDENTIAL_REFUSED_STATUSES:
            return str(link.upstream_status)
    return None


CONFIRMING_DCID: Final = "Class"
"""The node the confirming read names (`LabelReads`): the type of every class in the Data Commons
schema, which any mixer holds. The read decides on the answer's arrival and not on its arcs."""

CONFIRMING_READ_SECONDS: Final = 10.0
"""The confirming read's deadline, its retries included. With the label timeout and the time a
batch of draws may take before its last one starts, it ends inside the job's lease."""

CONFIRMATION_REUSE_SECONDS: Final = 30.0
"""How long an answered confirming read vouches for the graph within one run, so cards that fail
one after another share a confirming read."""

LABEL_READ_MAX_SECONDS: Final = 40.0
"""The longest one label read of the pass may take, whatever the `/v2` read's own budget. The
lease is renewed between batches of draws and not during one, so the last draw of a batch must
end inside `JOB_LEASE_SECONDS`, 120 s: 40 s of earlier draws, 29 s for a saved card's frame load,
40 s for this read and 10 s for the confirming read make 119 s."""

HUNG_READS_BEFORE_SHORT: Final = 2
"""The label reads of one run that may end at their deadline while the graph answers the
confirming read before every later one gets `SHORT_LABEL_READ_SECONDS`."""

SHORT_LABEL_READ_SECONDS: Final = 10.0
"""The longest a label read may take after `HUNG_READS_BEFORE_SHORT`, so a run with many cards
that hang reaches the cards behind them."""


@runtime_checkable
class _GraphPost(Protocol):
    """The uncached POST of `GraphClient` and `OriginGraphClient`. `OriginGraphClient` sends it
    to our mixer, whatever the payload names."""

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...


class LabelsUnreadable(Exception):
    """A label read failed for the drawing's own rows (`label_fault` is `card`), so the drawing
    falls back as `labels_unreadable`. `__cause__` is the read's error."""


class LabelsHeld(Exception):
    """A drawing's labels were not read and the drawing keeps its drawing for a later attempt:
    the pass has no label reader (`no_label_reader`), the graph is down for this run
    (`graph_unavailable`, `cause` the failed confirming read's error), or the drawing's own read
    failed in another way (`label_read_failed`, `cause` its error), or it failed as an outage
    does and the reader has no `post` to confirm one with (`no_confirming_read`, `cause` its
    error). `graph_answered` says that the read failed as an outage does while the graph
    answered the confirming read."""

    def __init__(
        self,
        reason: HeldReason,
        *,
        cause: BaseException | None = None,
        graph_answered: bool = False,
    ) -> None:
        super().__init__(reason if cause is None else f"{reason}: {type(cause).__name__}: {cause}")
        self.reason: HeldReason = reason
        self.cause = cause
        self.graph_answered = graph_answered


class LabelReads:
    """One pass run's label reader over `definition` (`enrichment`, `code_index`, `graph`,
    `deadline`). Each read stops at `deadline`: `timeout_seconds` from the read's start, taken
    as the `/v2` read's label read takes `definition_timeout_seconds`
    (`definition.sdmx_deadline`), or `definition.deadline` without one. A failed read raises
    by what it proves (`label_fault`): `LabelsUnreadable` for the rows' own fault, and
    `LabelsHeld` otherwise.

    A read that fails as an outage does (`graph_down`) is followed by one confirming read of our
    mixer (`_outage`). When that read answers, the fault belongs to the drawing's request or to
    another backend, and only that drawing is held (`label_read_failed`). When it fails as an
    outage does too, the graph is down for the run: `down` holds that error, and every later
    read raises `LabelsHeld("graph_unavailable")` naming it without reading, so a graph that is
    down costs the run one label read and one confirming read. `reads` counts the reads passed
    to the graph's lookup, and `confirming_reads` the confirming reads sent.

    `hung_reads` counts the reads that ended at their deadline while the graph answered. From
    `HUNG_READS_BEFORE_SHORT` of them on, every later read of the run takes at most
    `SHORT_LABEL_READ_SECONDS`, whatever reads succeed in between."""

    def __init__(
        self, definition: DefinitionDeps | None, *, timeout_seconds: float | None = None
    ) -> None:
        self._definition = definition
        self._timeout_seconds = timeout_seconds
        self.down: BaseException | None = None
        self.reads = 0
        self.confirming_reads = 0
        self.hung_reads = 0
        self._answered_at: float | None = None

    @property
    def code_index(self) -> CodeIndex | None:
        return None if self._definition is None else self._definition.code_index

    @property
    def deadline(self) -> float | None:
        """The deadline of a read that starts now."""
        if self._timeout_seconds is not None:
            short = self.hung_reads >= HUNG_READS_BEFORE_SHORT
            limit = SHORT_LABEL_READ_SECONDS if short else self._timeout_seconds
            return sdmx_deadline(min(limit, self._timeout_seconds))
        return None if self._definition is None else self._definition.deadline

    def require_graph(self) -> None:
        """Raises `LabelsHeld("graph_unavailable")` once the run has found the graph down."""
        if self.down is not None:
            raise LabelsHeld("graph_unavailable", cause=self.down)

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        if self._definition is None:
            raise LabelsHeld("no_label_reader")
        self.require_graph()
        self.reads += 1
        try:
            return self._definition.enrichment.lookup(refs, deadline=deadline)
        except (GraphReadError, GraphCapExceededError) as exc:
            fault = label_fault(exc)
            if fault == "card":
                raise LabelsUnreadable(f"{type(exc).__name__}: {exc}") from exc
            if fault == "graph_down":
                self.down = self._outage(self._definition, exc)
                self.require_graph()
                if any(isinstance(link, GraphDeadlineExceededError) for link in _causes(exc)):
                    self.hung_reads += 1
            raise LabelsHeld(
                "label_read_failed", cause=exc, graph_answered=fault == "graph_down"
            ) from exc

    def _outage(self, definition: DefinitionDeps, fault: Exception) -> GraphReadError | None:
        """The error of a confirming read that fails as an outage does (`label_fault`), or
        `None` when the graph answers it, a refusal of the request included. The read is one
        uncached POST for one arc of `CONFIRMING_DCID`, within `CONFIRMING_READ_SECONDS`,
        through the label read's own client and credential. An answer stands for
        `CONFIRMATION_REUSE_SECONDS`, in which no other confirming read is sent. A reader with
        no `post` holds the drawing whose read failed with `fault`."""
        if not isinstance(definition.graph, _GraphPost):
            raise LabelsHeld("no_confirming_read", cause=fault)
        now = monotonic()
        if self._answered_at is not None and now - self._answered_at < CONFIRMATION_REUSE_SECONDS:
            return None
        self.confirming_reads += 1
        try:
            definition.graph.post(
                NODE_PATH,
                {"nodes": [CONFIRMING_DCID], "property": "->typeOf"},
                deadline=now + CONFIRMING_READ_SECONDS,
            )
        except GraphReadError as exc:
            if label_fault(exc) == "graph_down":
                return exc
        self._answered_at = monotonic()
        return None


@dataclass(frozen=True, slots=True)
class PassDeps:
    """Stores and frame reads for the component pass. `definition` gives the label read
    (`enrichment`, `code_index`, `deadline`) that projects a drawing's rows as the `/v2` read
    serves them, and the `graph` its confirming read asks; without it every drawing is held.
    `label_timeout_seconds` bounds each label read (`LabelReads`). `labels` is the run's reader
    over both, which `run_component_pass` sets for one run. `allowances` has the pin budgets that
    a published drawing without an account spends when it has no `hold` row yet. Without it
    nothing is spent."""

    presentation: DatasetStore
    datasets: DatasetStore
    copies: NamedCopies
    reads: Mapping[Tier, NamedReads]
    legacy_draw: LegacyDraw | None = None
    definition: DefinitionDeps | None = None
    label_timeout_seconds: float | None = None
    labels: LabelReads | None = None
    allowances: SharedAllowanceLedger | None = None


def _check_draw(row: Row, target: v2_versions.Version, deps: PassDeps) -> int | None:
    """The size (`selection.envelope_bytes`) of the drawing's rows on `target`, projected and
    bounded as the `/v2` read sends them (`row_projection.served_rows`), or `None` for a kind
    that draws no rows.

    Raises:
        SelectionRejected: the read would refuse the drawing, which falls back. A label read
            that fails for the rows' own fault (`LabelsUnreadable`) falls back as
            `labels_unreadable`, since every later read of the rows fails the same way.
        LabelsHeld: the labels were not read for another reason. The pass holds the drawing
            and retries it, so a drawing is never switched on rows it did not measure. In a run
            that found the graph down it raises before the frame is opened.
    """
    kind = cast(str, row["kind"])
    if kind not in ROWS_KINDS:
        return None
    labels = deps.labels if deps.labels is not None else _label_reads(deps)
    labels.require_graph()
    state = cast(dict[str, object], row["editing_state"])
    if draws_saved_card(state):
        if deps.legacy_draw is None:
            raise SelectionRejected(
                "version_incompatible", "The saved chart renderer is unavailable."
            )
        rows = deps.legacy_draw(state, target)
    else:
        rows = _native_rows(kind, state, target, deps)
    if not rows:
        raise SelectionRejected("value_unmatched", "The frame contains no selected observations.")
    # `LabelReads` reads as an `EnrichmentLookup` does, through its `lookup`.
    lookup = cast("EnrichmentLookup", labels)
    try:
        projected = served_rows(
            lookup, labels.code_index, rows, version=target, deadline=labels.deadline
        )
    except LabelsUnreadable as exc:
        logger.warning(
            "component_pass component_digest=%s target=%s label_fault=%s",
            key_digest("component", str(row.get("id"))),
            target.version_id,
            exc,
        )
        raise SelectionRejected(
            "labels_unreadable", "The labels of the drawing's rows cannot be read."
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

    def draw(state: Mapping[str, object]) -> list[dict[str, object]]:
        selection = cast(dict[str, object], state["select"])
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
                    saved_on=saved_on(
                        state,
                        datasets=deps.datasets,
                        open_file=lambda tier, name, size: deps.reads[tier].open_reader(
                            name, size=size
                        ),
                        code_index=lambda: deps.definition.code_index if deps.definition else None,
                    ),
                ).rows
            )
        from dfo_apis.presentation.components.chart import version_continuation

        return read_rows(
            stream,
            kind=kind,
            select=selection,
            continuation=lambda: version_continuation(target, datasets=deps.datasets),
        )

    with deps.reads[tier].open_reader(name) as stream:
        return draw_selection(state, draw)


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
            if isinstance(exc, OriginalUnread):
                logger.warning(
                    "component_pass component_digest=%s target=%s original=%s unread: %s",
                    key_digest("component", component_id),
                    target,
                    exc.version_id,
                    exc.detail,
                )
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
            pin_key=None
            if has_account(owner)
            else cast(str | None, current["address_key"])
            or (owner.subject if owner else component_id),
            editing_state=cast(dict[str, object], current["editing_state"]),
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
                allowances=deps.allowances,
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
                "component_pass component_digest=%s target=%s outcome=expired version=%s",
                key_digest("component", component_id),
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
                "component_pass component_digest=%s target=%s near_bound bytes=%d bound=%d",
                key_digest("component", component_id),
                target,
                size,
                ROW_ENVELOPE_BYTES,
            )
        return "switched"
    raise EditConflict(component_id)


def run_component_pass(*, job: Job, deps: PassDeps) -> bool:
    """Run bounded subscription batches and resume from the durable job cursor.

    A drawing whose label read fails for its rows' own fault (`label_fault`) falls back as
    `labels_unreadable`, and the log names the fault (`label_fault=`). A drawing whose labels
    are not read for another reason is held (`LabelsHeld`): it keeps its drawing, the log names
    it with the reason (`outcome=held reason=`), and the scan goes on. A read that fails as an
    outage does holds its own drawing alone while the graph answers a confirming read. Once a
    confirming read fails, the graph is down for the run, which logs that cause once and holds
    every later drawing that needs labels without opening its frame or reading again
    (`LabelReads`). A held or failed drawing keeps the cursor, so its next attempt draws only
    the drawings not yet on the target. The run ends with one `component_pass_report` line
    counting each outcome. A run that found the graph down then returns the job to `pending`
    with no attempt counted (`jobs.defer_job`), so the `recover` task runs it again however
    long the outage lasts. Any other held or failed drawing ends the attempt with its error,
    which a later attempt retries.

    Returns whether the job completed: `False` when the run deferred it, or when another
    attempt took it."""
    target = job.pass_version
    assert target is not None and job.kind == "component_pass"
    scan_after: int | None = None
    retry_error: Exception | None = None
    outage_logged = False
    labels = deps.labels if deps.labels is not None else _label_reads(deps)
    deps = dataclasses.replace(deps, labels=labels)
    outcomes: Counter[str] = Counter()
    near_bound: list[tuple[str, int]] = []

    def report() -> None:
        logger.info(
            "component_pass_report dataset=%s target=%s %s near_bound=%d label_reads=%d graph=%s "
            "confirming_reads=%d hung_reads=%d",
            job.dataset,
            target,
            " ".join(f"{outcome}={count}" for outcome, count in sorted(outcomes.items())),
            len(near_bound),
            labels.reads,
            "unavailable" if labels.down is not None else "ok",
            labels.confirming_reads,
            labels.hung_reads,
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
                if labels.down is not None and is_head:
                    deferred = defer_job(
                        tx, job_id=job.id, attempt=job.attempt_count, waiting_on=None
                    )
                    if deferred is not None:
                        logger.warning(
                            "component_pass job=%s target=%s deferred: the graph is down; the "
                            "job waits for the recover task, deferrals=%d attempts_run=%d",
                            job.id,
                            target,
                            deferred.deferrals,
                            deferred.attempt_count - deferred.deferrals,
                        )
                        if (refusal := _refused_credential(labels.down)) is not None:
                            logger.error(
                                "component_pass_graph_credential_refused job=%s target=%s "
                                "status=%s deferrals=%d: the confirming read failed",
                                job.id,
                                target,
                                refusal,
                                deferred.deferrals,
                            )
                    return False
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
            except LabelsHeld as exc:
                outcomes["held"] += 1
                if exc.reason == "graph_unavailable" and not outage_logged:
                    outage_logged = True
                    logger.error(
                        "component_pass target=%s graph=unavailable cause=%s: %s; the "
                        "confirming read failed, holding every later drawing that needs labels",
                        target,
                        type(exc.cause).__name__,
                        exc.cause,
                    )
                logger.warning(
                    "component_pass component_digest=%s target=%s outcome=held reason=%s%s",
                    key_digest("component", member.component_id),
                    target,
                    exc.reason,
                    ""
                    if exc.reason == "graph_unavailable" or exc.cause is None
                    else f" error={type(exc.cause).__name__}: {exc.cause}"
                    + ("; the graph answered the confirming read" if exc.graph_answered else ""),
                )
                if retry_error is None:
                    retry_error = exc
            except Exception as exc:
                outcomes["failed"] += 1
                logger.error(
                    "component_pass component_digest=%s target=%s outcome=failed error=%s",
                    key_digest("component", member.component_id),
                    target,
                    type(exc).__name__,
                )
                if retry_error is None:
                    retry_error = exc
            else:
                outcomes[outcome] += 1
                if outcome != "expired":
                    logger.info(
                        "component_pass component_digest=%s target=%s outcome=%s",
                        key_digest("component", member.component_id),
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
                allowances=LiveAllowanceLedger(
                    store=services.store,
                    limits=allowance_limits(DatasetsBuildSettings.from_env()),
                ),
            ),
        )

    def _label_timeout_seconds(self) -> float:
        """The budget of the `/v2` read's label read, `definition_timeout_seconds`, up to
        `LABEL_READ_MAX_SECONDS`."""
        with self._lock:
            if self._label_timeout is None:
                self._label_timeout = min(
                    DatasetsBuildSettings.from_env().definition_timeout_seconds,
                    LABEL_READ_MAX_SECONDS,
                )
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
                revision_store=MappedRevisionStore(store=store, check=SeesWithdrawn.MAPPED),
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
