"""Recoverable component writes across Presentation and Datasets.

Presentation owns the intent and conditional revision commit. Datasets reserves
counts and writes `hold` rows before that commit, then checks for takedowns and settles it.
No transaction spans both stores.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import partial
from threading import Event, Thread
from typing import Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.admission.retention_admission import spend_keep_units
from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.presentation.components.withdraw import (
    NoLongerDrawn,
    release_withdrawal,
    withdraw_component,
)
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.ids import SHARE_ID_PATTERN, mint_v2_component_id
from dfo_apis.presentation.store.v2_component_reads import StoredComponent, stored_component
from dfo_apis.presentation.store.v2_components import Owner, Row, SubjectInactive
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database.component_counts import Count
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.wire.caller import Caller

logger = logging.getLogger(__name__)
_LEASE = timedelta(seconds=60)
_HEARTBEAT_SECONDS = 20
_DEDUP_AGE = timedelta(hours=24)
_INTENT_AGE = timedelta(days=35)
_UNSETTLED_AGE = timedelta(hours=1)
_TERMINAL = frozenset({"settled", "refunded", "withdrawn"})
# Intent states whose edit has committed in Presentation.
_COMMITTED = frozenset({"committed", "withdrawn", "settled"})


class EditConflict(Exception):
    """The component's state or owner moved after it was read."""

    def __init__(self, component_id: str) -> None:
        self.component_id = component_id
        super().__init__("the component changed since it was read")


class KeyReused(Exception):
    """The actor's dedup key already identifies a request with another body."""


class IntentAbandoned(Exception):
    """Recovery closed an expired intent before the writer could commit it."""


class PageItem(BaseModel):
    """A page item, optionally pinned to its saved revision and frame."""

    model_config = ConfigDict(frozen=True)

    id: str
    revision: int | None = Field(default=None, gt=0)
    frame_spec_id: str | None = None
    frame_content_version: str | None = None


def page_layout(items: Sequence[str], cards: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The stored form of a page's layout, `cards` beside the ids of the `items` they lay out. A
    read serves it only while the page has those items in that order."""
    return {"items": list(items), "cards": list(cards)}


class LegacyProjection(BaseModel):
    """The precise v1 revision and authority watermark being copied."""

    model_config = ConfigDict(frozen=True)

    old_id: str
    kind: Literal["component", "share", "slot"]
    revision: int = Field(gt=0)
    head_revision: int = Field(gt=0)
    created_at: datetime
    legacy_owner: str | None = None
    deleted_at: datetime | None = None
    retain_existing: bool = False
    # The drawn version was withdrawn or had expired before this revision was mapped.
    unavailable: bool = False
    history: tuple[dict[str, object], ...] = Field(default=(), max_length=50)

    @property
    def lock_id(self) -> str:
        """A live slot shares its authority lock with the old share."""
        return self.old_id.split(":", 1)[0] if self.kind == "slot" else self.old_id

    @property
    def withdraws(self) -> bool:
        """The deletion applies once the old head revision is copied."""
        return self.deleted_at is not None and self.revision == self.head_revision


class Edit(BaseModel):
    """A normalised, authorised edit and the versions it needs.

    The caller scopes its canonical request key to the actor. A key the client chose comes with
    the hash of the body it was sent with. On change, the caller supplies the owner and watermark
    it read. On a guest move the owner is the destination user.

    `base_seq` zero creates a component, under `component_id` where the caller minted one so that
    the page created in the same batch can list it.
    """

    model_config = ConfigDict(frozen=True)

    actor_key: str = Field(min_length=1)
    dedup_key: str = Field(min_length=1)
    body_hash: str | None = None
    component_id: str | None = None
    base_seq: int = Field(default=0, ge=0)
    operation: Literal["edit", "switch", "withdraw", "move"] = "edit"
    expected_owner: Owner | None = None
    owner: Owner | None = None
    address_key: str | None = None
    # The caller whose daily pin allowance a new pinned copy spends, on a component without an
    # account.
    pin_key: str | None = None
    editing_state: dict[str, object] = Field(default_factory=dict)
    listed: bool = False
    source_dataset: str | None = None
    source_version: str | None = None
    drawn_on: str | None = None
    fallback: dict[str, object] | None = None
    versions: tuple[str, ...] = ()
    # The versions among those this edit keeps that the component or page shows already. An
    # expired input does not refuse them. Every version of a legacy projection is one.
    saved_versions: tuple[str, ...] = ()
    # Saved page roots can outlive their current availability for retention.
    snapshot_versions: tuple[str, ...] | None = None
    cite: str | None = None
    counts: tuple[Count, ...] = ()
    items: tuple[PageItem, ...] = ()
    legacy: LegacyProjection | None = None
    move_excluded_versions: tuple[str, ...] = ()
    preserve_legacy_hold: bool = False
    # False when the edit leaves the source, selection and page items as they are and the result
    # is unpublished: the write then reads, keeps and refuses no version.
    retention_checked: bool = True

    @property
    def creates(self) -> bool:
        return self.base_seq == 0

    @model_validator(mode="after")
    def check_operation(self) -> Edit:
        if self.component_id is None and not self.creates:
            raise ValueError("a create starts at sequence zero")
        if self.creates and self.operation != "edit":
            raise ValueError("this operation requires an existing component")
        if self.legacy is not None and (self.operation != "edit" or self.counts or self.cite):
            raise ValueError("a legacy projection is an unmetered edit without a citation")
        if self.operation != "edit" and (self.counts or self.cite):
            raise ValueError("internal changes and withdrawals have no daily charge or citation")
        if (
            self.operation == "edit"
            and self.legacy is None
            and not self.creates
            and self.owner != self.expected_owner
        ):
            raise ValueError("edit through the owner move operation to change owners")
        if self.operation == "switch" and self.owner != self.expected_owner:
            raise ValueError("a switch preserves ownership")
        if self.operation == "move" and (
            self.expected_owner is None
            or self.expected_owner.kind != "guest"
            or self.owner is None
            or self.owner.kind != "user"
        ):
            raise ValueError("a guest move needs a guest and a destination user")
        if self.move_excluded_versions and self.operation != "move":
            raise ValueError("only a guest move may preserve unavailable sources")
        if self.source_version is not None and self.drawn_on not in (None, self.source_version):
            raise ValueError("a fixed source draws on its own version")
        if self.cite is not None and (
            self.owner is None
            or self.owner.kind == "guest"
            or self.cite != self.source_version
            or self.editing_state.get("kind") != "citation"
            or self.editing_state.get("published") is False
        ):
            raise ValueError(
                "a citation is a published citation kind on a fixed version, with an owner"
            )
        return self


@dataclass(frozen=True, slots=True)
class WriteResult:
    """The committed component and its revision as recorded by this intent."""

    component_id: str
    state_seq: int
    revision: int
    replayed: bool


type OnCommit = Callable[[WriteResult, StoredComponent], None]
"""Called once a batch is known to be committed and before it settles, with the result of its last
edit and that component as stored: as the commit left it, or as it is now for a batch an earlier
call committed."""


@dataclass(frozen=True, slots=True)
class Recovery:
    """What one recovery batch finished and what still needs retrying."""

    settled: int = 0
    released: int = 0
    failed: int = 0


@dataclass(frozen=True, slots=True)
class _Intent:
    intent_key: str
    batch_id: UUID
    component_id: str
    attempt: int
    state: str
    failure: str | None
    created_at: datetime
    lease_expired: bool
    edit: Edit
    revision: int | None

    @classmethod
    def from_row(cls, row: Row) -> _Intent:
        return cls(
            intent_key=cast(str, row["intent_key"]),
            batch_id=cast(UUID, row["batch_id"]),
            component_id=cast(str, row["component_id"]),
            attempt=cast(int, row["attempt"]),
            state=cast(str, row["state"]),
            failure=cast(str | None, row["failure"]),
            created_at=cast(datetime, row["created_at"]),
            lease_expired=cast(bool, row["lease_expired"]),
            edit=Edit.model_validate(row["request"]),
            revision=cast(int | None, row["result_revision"]),
        )


def write_component(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    edit: Edit,
    allowances: SharedAllowanceLedger | None = None,
    deadline: float | None = None,
    on_commit: OnCommit | None = None,
) -> WriteResult:
    """Reserve, commit, and settle one component edit, as `write_components` writes a batch."""
    (result,) = write_components(
        presentation=presentation,
        datasets=datasets,
        copies=copies,
        edits=[edit],
        allowances=allowances,
        deadline=deadline,
        on_commit=on_commit,
    )
    return result


def write_components(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    edits: Sequence[Edit],
    allowances: SharedAllowanceLedger | None = None,
    deadline: float | None = None,
    on_commit: OnCommit | None = None,
) -> tuple[WriteResult, ...]:
    """Commit a batch in one Presentation transaction: one edit, or a page and, before it, its
    items.

    The last edit's key identifies the batch, and a retry resumes the recorded edits, including
    the original versions and owner. Every connection borrow the batch makes, in Presentation and Datasets, ends by `deadline`, a
    `time.monotonic` instant, when one is given. A batch cut there before its commit stays
    pending until its lease lapses. A committed batch cut while it settles answers as written,
    and its intents stay committed until `recover_component_writes` settles them. `on_commit`
    is called once the batch is committed, by this call or an earlier one, so a caller knows the
    edits are stored even when the settlement then fails. The results of a batch another call
    committed are `replayed`. An exception it raises leaves the settlement to
    `recover_component_writes`. `allowances` has the pin budgets that an edit with a `pin_key`
    spends. Without it nothing is spent.
    """
    if not edits:
        return ()
    actors = {edit.actor_key for edit in edits}
    ids = [edit.component_id for edit in edits]
    if len(actors) != 1 or len(ids) != len(set(ids)) or (len(ids) > 1 and None in ids):
        raise ValueError("a batch has one actor and distinct components, each named")
    intents, replayed = _open_batch(presentation, edits, deadline=deadline)
    if any(intent.state in {"lost", "abandoned"} for intent in intents):
        _close_batch(presentation, datasets, intents, deadline=deadline)
        intents, replayed = _open_batch(presentation, edits, deadline=deadline)
    return _run_intents(
        presentation,
        datasets,
        copies,
        intents,
        replayed=replayed,
        allowances=allowances,
        deadline=deadline,
        on_commit=on_commit,
    )


def _run_intents(
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    intents: list[_Intent],
    *,
    allowances: SharedAllowanceLedger | None,
    replayed: bool,
    deadline: float | None,
    on_commit: OnCommit | None,
) -> tuple[WriteResult, ...]:
    stored: StoredComponent | None = None
    if all(intent.state == "pending" for intent in intents):
        try:
            with _heartbeat(presentation, intents[0].batch_id):
                for intent in sorted(intents, key=lambda row: row.component_id):
                    component_retention.reserve(
                        datasets,
                        copies,
                        write=_retention_write(intent),
                        spend=_pin_spend(intent.edit, allowances),
                        deadline=deadline,
                    )
            intents, committed_here, stored = _commit_batch(
                presentation, intents[0].batch_id, deadline, on_commit is not None
            )
            replayed = replayed or not committed_here
        except (
            EditConflict,
            IntentAbandoned,
            SubjectInactive,
            v2_components.LegacyOutOfDate,
            v2_components.SlotWithdrawn,
            component_retention.CountRefused,
            component_retention.ComponentWithdrawn,
            component_retention.ReservationCancelled,
            keeping.VersionUnknown,
            keeping.VersionExpired,
            keeping.VersionWithdrawn,
        ) as exc:
            batch_id = intents[0].batch_id
            try:
                intents = _lose_batch(
                    presentation, batch_id, reason=_encode_failure(exc), deadline=deadline
                )
                _close_batch(presentation, datasets, intents, deadline=deadline)
            except PoolTimeoutError:
                logger.warning(
                    "component_write_refusal_unrecorded batch=%s", batch_id, exc_info=exc
                )
                raise
            if any(intent.state in {"lost", "abandoned", "refunded"} for intent in intents):
                if isinstance(
                    exc, (IntentAbandoned, component_retention.ReservationCancelled)
                ) and (refused := _recorded_refusal(intents[0].failure)):
                    raise refused from None
                raise
            replayed = True

    if on_commit is not None and all(intent.state in _COMMITTED for intent in intents):
        root = _written(intents, replayed)[-1]
        if stored is None:
            with presentation.transaction(deadline=deadline) as tx:
                stored = stored_component(tx, root.component_id)
        on_commit(root, stored)
    try:
        results = _close_batch(presentation, datasets, intents, deadline=deadline)
    except PoolTimeoutError:
        if not all(intent.state in _COMMITTED for intent in intents):
            raise
        # The edits are committed. `recover_component_writes` settles the open intents.
        logger.warning("component_write_unsettled batch=%s", intents[0].batch_id, exc_info=True)
        return _written(intents, replayed)
    if any(result.state == "refunded" for result in results):
        raise IntentAbandoned(str(intents[0].batch_id))
    # A page stands when an item of its batch is withdrawn.
    if (row := results[-1].withdrawal) is not None:
        raise keeping.VersionWithdrawn(row.version_id, row.replaced_by, reason=row.reason)
    return _written(intents, replayed)


def _written(intents: Sequence[_Intent], replayed: bool) -> tuple[WriteResult, ...]:
    written = []
    for intent in intents:
        assert intent.revision is not None
        written.append(
            WriteResult(intent.component_id, _intent_seq(intent.edit), intent.revision, replayed)
        )
    return tuple(written)


def replay_component_write(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    actor_key: str,
    dedup_key: str,
    body_hash: str | None = None,
    owner: Owner | None = None,
    component_id: str | None = None,
    operation: Literal["edit", "switch", "withdraw", "move"] = "edit",
    allowances: SharedAllowanceLedger | None = None,
    deadline: float | None = None,
    on_commit: OnCommit | None = None,
) -> tuple[WriteResult, ...] | None:
    """Replay an accepted request before comparing its old edit validator.

    A create passes its `owner`, who must still be active for the key to be read at all.
    Its Presentation transactions run under `deadline`, as `write_components` runs them, and
    `on_commit` is called as `write_components` calls it.

    Raises:
        SubjectInactive: `owner` was deleted or its components moved to an account.
        KeyReused: the key identifies a live or pending request with another body.
    """
    key = _batch_key(component_id, operation, dedup_key)
    with presentation.transaction(deadline=deadline) as tx:
        if owner is not None and not v2_components.subject_active(tx, owner):
            raise SubjectInactive
        prior = _prior_batch(tx, actor=actor_key, key=key)
        if not prior or any(row.state in {"lost", "abandoned", "refunded"} for row in prior):
            return None
        if _withdrawn_create(tx, prior) or (
            prior[0].created_at <= _now(tx) - _DEDUP_AGE
            and all(row.state in _TERMINAL for row in prior)
        ):
            return None
        _check_same_body(prior, body_hash)
        _renew_pending_batch(tx, prior)

    replayed = any(row.state in {"committed", "settled", "withdrawn"} for row in prior)
    return _run_intents(
        presentation,
        datasets,
        copies,
        prior,
        replayed=replayed,
        allowances=allowances,
        deadline=deadline,
        on_commit=on_commit,
    )


def _batch_key(component_id: str | None, operation: str, dedup_key: str) -> str:
    return _digest([(component_id or "", operation, dedup_key)])


def _prior_batch(tx: Transaction, *, actor: str, key: str) -> list[_Intent]:
    prior = tx.fetch_one(
        "SELECT batch_id FROM presentation.component_write WHERE actor_key = %s AND dedup_key = %s",
        (actor, key),
    )
    return _batch(tx, cast(UUID, prior["batch_id"])) if prior else []


def _check_same_body(prior: Sequence[_Intent], body_hash: str | None) -> None:
    """A lost or abandoned attempt wrote nothing, so its key is free for another body."""
    if prior[-1].state not in {"lost", "abandoned"} and prior[-1].edit.body_hash != body_hash:
        raise KeyReused


def _withdrawn_create(tx: Transaction, intents: Sequence[_Intent]) -> bool:
    if not intents:
        return False
    intent = intents[-1]
    if intent.revision is None or not intent.edit.creates or intent.edit.legacy is not None:
        return False
    return (
        tx.fetch_one(
            "SELECT 1 FROM presentation.v2_component WHERE id = %s AND withdrawn_at IS NOT NULL",
            (intent.component_id,),
        )
        is not None
    )


def _open_batch(
    presentation: DatasetStore,
    edits: Sequence[Edit],
    *,
    deadline: float | None,
) -> tuple[list[_Intent], bool]:
    root = edits[-1]
    actor = root.actor_key
    key = _batch_key(None if root.creates else root.component_id, root.operation, root.dedup_key)
    with presentation.transaction(deadline=deadline) as tx:
        tx.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 84102031))",
            (_digest([actor, key]),),
        )
        old = _prior_batch(tx, actor=actor, key=key)
        now = _now(tx)
        expired = bool(old and old[0].created_at <= now - _DEDUP_AGE)
        withdrawn_create = _withdrawn_create(tx, old)
        if (
            old
            and not withdrawn_create
            and not all(row.state == "refunded" for row in old)
            and (not expired or not all(row.state in _TERMINAL for row in old))
        ):
            _check_same_body(old, root.body_hash)
            _renew_pending_batch(tx, old)
            return old, any(row.state in {"committed", "settled", "withdrawn"} for row in old)

        attempt = old[0].attempt + 1 if old else 1
        if old:
            tx.execute(
                "UPDATE presentation.component_write SET dedup_key = NULL "
                "WHERE batch_id = %s AND dedup_key IS NOT NULL",
                (old[0].batch_id,),
            )
        subjects = v2_components.lock_subjects(
            tx, [owner for edit in edits for owner in (edit.owner, edit.expected_owner)]
        )
        for edit in edits:
            _check_subjects(edit, subjects)
        batch_id = uuid4()
        for ordinal, edit in enumerate(edits):
            component_id = edit.component_id
            if component_id is None:
                component_id = (
                    old[0].component_id
                    if old and not expired and not withdrawn_create
                    else mint_v2_component_id()
                )
            tx.execute(
                """
                INSERT INTO presentation.component_write
                    (intent_key, actor_key, dedup_key, batch_id, ordinal, attempt, component_id,
                     base_seq, request, state, lease_until)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, 'pending', %s)
                """,
                (
                    _digest([str(batch_id), ordinal]),
                    actor,
                    key if ordinal == 0 else None,
                    batch_id,
                    ordinal,
                    attempt,
                    component_id,
                    edit.base_seq,
                    edit.model_dump_json(),
                    now + _LEASE,
                ),
            )
        return _batch(tx, batch_id), False


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _now(tx: Transaction) -> datetime:
    row = tx.fetch_one("SELECT now() AS now")
    assert row is not None
    return cast(datetime, row["now"])


def _batch(tx: Transaction, batch_id: UUID) -> list[_Intent]:
    rows = tx.fetch_all(
        "SELECT *, lease_until <= now() AS lease_expired FROM presentation.component_write "
        "WHERE batch_id = %s ORDER BY ordinal FOR UPDATE",
        (batch_id,),
    )
    return [_Intent.from_row(row) for row in rows]


def _renew_pending_batch(tx: Transaction, intents: Sequence[_Intent]) -> bool:
    """Refresh a pending attempt while its intent rows are locked."""
    if not intents or any(intent.state != "pending" for intent in intents):
        return False
    tx.execute(
        "UPDATE presentation.component_write SET lease_until = clock_timestamp() + %s::interval "
        "WHERE batch_id = %s",
        (_LEASE, intents[0].batch_id),
    )
    return True


@contextmanager
def _heartbeat(presentation: DatasetStore, batch_id: UUID) -> Generator[None]:
    done = Event()

    def renew() -> None:
        while not done.wait(_HEARTBEAT_SECONDS):
            try:
                # The lease lasts as long as the batch runs, which can outlast its request.
                with presentation.transaction(deadline=None) as tx:
                    if not _renew_pending_batch(tx, _batch(tx, batch_id)):
                        return
            except Exception:
                logger.warning("component intent heartbeat failed for %s", batch_id, exc_info=True)

    thread = Thread(target=renew, name="component-intent-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _intent_seq(edit: Edit) -> int:
    return max(edit.base_seq + 1, edit.legacy.revision) if edit.legacy else edit.base_seq + 1


def _withdraws(edit: Edit) -> bool:
    return edit.operation == "withdraw" or (edit.legacy is not None and edit.legacy.withdraws)


def has_account(owner: Owner | None) -> bool:
    return owner is not None and owner.kind != "guest"


def keeps_drawing(owner: Owner | None, state: Mapping[str, object]) -> bool:
    """Whether a component of `owner` with the editing `state` keeps the version it draws. A
    published one does, whoever made it, and an unpublished one does for an account."""
    return has_account(owner) or state.get("published", True) is not False


def _pin_spend(
    edit: Edit, allowances: SharedAllowanceLedger | None
) -> component_retention.Spend | None:
    if edit.pin_key is None:
        return None
    return partial(
        spend_keep_units,
        allowances,
        caller=Caller("address", edit.pin_key),
        clock=partial(datetime.now, UTC),
    )


def _retention_write(intent: _Intent) -> component_retention.Write:
    edit = intent.edit
    withdraw = _withdraws(edit)
    unavailable = edit.legacy is not None and edit.legacy.unavailable
    keep = not unavailable and (
        has_account(edit.owner) or edit.legacy.retain_existing
        if edit.legacy is not None
        else keeps_drawing(edit.owner, edit.editing_state)
    )
    drawn = edit.drawn_on or edit.source_version
    versions = tuple(sorted({*edit.versions, *([drawn] if drawn else [])}))
    return component_retention.Write(
        intent_key=intent.intent_key,
        component_id=intent.component_id,
        state_seq=_intent_seq(edit),
        versions=() if withdraw else versions,
        saved=()
        if withdraw
        else versions
        # An expired input refuses no write without an account, which keeps the inputs that remain.
        if edit.legacy is not None or not has_account(edit.owner)
        else tuple(sorted(set(edit.saved_versions).intersection(versions))),
        keep=keep,
        keep_existing=edit.operation == "switch" or edit.preserve_legacy_hold,
        checked=edit.retention_checked,
        moving=edit.operation == "move",
        unavailable=unavailable,
        move_excluded_versions=edit.move_excluded_versions,
        cite=edit.cite,
        counts=edit.counts,
        withdraw=withdraw,
        live_dataset_id=edit.source_dataset
        if not withdraw and edit.source_version is None
        else None,
        live_drawn_on=drawn,
        live_checked_on=cast(str | None, edit.fallback.get("wanted")) if edit.fallback else None,
    )


def _commit_batch(
    presentation: DatasetStore, batch_id: UUID, deadline: float | None, read_back: bool
) -> tuple[list[_Intent], bool, StoredComponent | None]:
    """The batch's intents, whether this call committed them, and with `read_back` the last one's
    component as this commit leaves it."""
    with presentation.transaction(deadline=deadline) as tx:
        intents = _batch(tx, batch_id)
        if any(intent.state in {"abandoned", "refunded"} for intent in intents):
            raise IntentAbandoned(str(batch_id))
        if any(intent.state != "pending" for intent in intents):
            return intents, False, None
        subjects = v2_components.lock_subjects(
            tx,
            [
                owner
                for intent in intents
                for owner in (intent.edit.owner, intent.edit.expected_owner)
            ],
        )
        legacy_roots = [row.edit.legacy.lock_id for row in intents if row.edit.legacy is not None]
        if legacy_roots and len(intents) > 1:
            raise ValueError("legacy projections commit one old id at a time")
        v2_components.lock_legacy(tx, legacy_roots)
        v2_components.claim_legacy_authority(
            tx,
            [
                row.component_id
                for row in intents
                if not row.edit.creates
                and row.edit.legacy is None
                and row.edit.operation in {"edit", "withdraw"}
            ],
        )
        # The items that go with a withdrawn page are locked with it, in the id order of every batch.
        withdrawn = [row.component_id for row in intents if row.edit.operation == "withdraw"]
        components = v2_components.lock_components(
            tx,
            [
                *(intent.component_id for intent in intents),
                *v2_components.items_made_with(tx, withdrawn),
            ],
            withdraws=bool(withdrawn),
        )
        for intent in intents:
            _check_commit(intent, components.get(intent.component_id), subjects)
            if intent.edit.legacy is not None:
                _check_legacy_projection(tx, intent, intent.edit.legacy)
        for intent in intents:
            revision = _apply_edit(tx, intent, components.get(intent.component_id))
            if intent.edit.legacy is not None:
                _record_legacy_projection(tx, intent, intent.edit.legacy)
            tx.execute(
                "UPDATE presentation.component_write SET state = 'committed', result_revision = %s "
                "WHERE intent_key = %s",
                (revision, intent.intent_key),
            )
        stored = stored_component(tx, intents[-1].component_id) if read_back else None
        return _batch(tx, batch_id), True, stored


def _check_subjects(edit: Edit, subjects: dict[tuple[v2_components.OwnerKind, str], Row]) -> None:
    for owner in (edit.expected_owner, edit.owner):
        if owner is None:
            continue
        subject = subjects[(owner.kind, owner.subject)]
        if subject["state"] == "active" and not (
            edit.operation == "move" and owner == edit.expected_owner
        ):
            continue
        if (
            edit.operation == "move"
            and owner == edit.expected_owner
            and edit.owner is not None
            and subject["state"] == "moved"
            and subject["moved_to"] == edit.owner.subject
        ):
            continue
        raise SubjectInactive


def _check_commit(
    intent: _Intent, current: Row | None, subjects: dict[tuple[v2_components.OwnerKind, str], Row]
) -> None:
    edit = intent.edit
    _check_subjects(edit, subjects)
    if edit.base_seq == 0 and current is None:
        return
    if (
        current is None
        or current["withdrawn_at"] is not None
        or current["state_seq"] != edit.base_seq
        or v2_components.owner_of(current) != edit.expected_owner
    ):
        raise EditConflict(intent.component_id)
    if (
        edit.operation == "edit"
        and edit.legacy is None
        and edit.editing_state.get("kind") != current["kind"]
    ):
        raise ValueError("a component edit must preserve its kind")
    if edit.operation == "move" and (edit.drawn_on or edit.source_version) != current["drawn_on"]:
        raise EditConflict(intent.component_id)
    if edit.operation == "switch" and (
        current["source_dataset"] != edit.source_dataset or current["source_version"] is not None
    ):
        raise EditConflict(intent.component_id)


def _check_legacy_projection(tx: Transaction, intent: _Intent, legacy: LegacyProjection) -> None:
    mapped = tx.fetch_one(
        "SELECT m.comp_id, m.authority, m.legacy_revision, w.cause "
        "FROM presentation.v2_component_map m LEFT JOIN presentation.component_withdrawal w "
        "ON w.component_id = m.comp_id WHERE m.old_id = %s FOR UPDATE OF m",
        (legacy.old_id,),
    )
    if mapped is not None:
        prior_revision = cast(int, mapped["legacy_revision"])
        refilled_slot = (
            legacy.kind == "slot"
            and v2_components.can_replace_withdrawn_slot(mapped["cause"])
            and (
                prior_revision < legacy.revision
                or (
                    prior_revision == legacy.revision
                    and not v2_components.page_has_revision(tx, legacy.old_id, legacy.revision)
                )
            )
        )
        if (
            mapped["authority"] != "v1"
            or prior_revision > legacy.revision
            or (mapped["comp_id"] != intent.component_id and not refilled_slot)
        ):
            raise v2_components.LegacyOutOfDate
    latest = v2_components.legacy_stamp(tx, legacy.old_id, kind=legacy.kind)
    if latest != (legacy.head_revision, legacy.legacy_owner, legacy.deleted_at):
        raise v2_components.LegacyOutOfDate
    # A stored page revision never changes, so the slot would stay closed on it for good.
    if (
        legacy.kind == "share"
        and (mapped is None or cast(int, mapped["legacy_revision"]) < legacy.revision)
        and (
            closed := v2_components.withdrawn_live_item(
                tx, [item.id for item in intent.edit.items if item.revision is None]
            )
        )
    ):
        raise v2_components.SlotWithdrawn(closed)


def _record_legacy_projection(tx: Transaction, intent: _Intent, legacy: LegacyProjection) -> None:
    tx.execute(
        """
        INSERT INTO presentation.v2_component_map
            (old_id, comp_id, kind, legacy_revision, legacy_owner, legacy_deleted_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (old_id) DO UPDATE SET comp_id = EXCLUDED.comp_id, legacy_revision = EXCLUDED.legacy_revision,
            legacy_owner = EXCLUDED.legacy_owner, legacy_deleted_at = EXCLUDED.legacy_deleted_at
        """,
        (
            legacy.old_id,
            intent.component_id,
            legacy.kind,
            legacy.revision,
            legacy.legacy_owner,
            legacy.deleted_at,
        ),
    )


def _apply_edit(tx: Transaction, intent: _Intent, current: Row | None) -> int:
    edit = intent.edit
    component_id = intent.component_id
    seq = _intent_seq(edit)
    old_revision = cast(int, current["current_revision"]) if current else 0
    if edit.operation == "withdraw":
        v2_components.record_withdrawal(
            tx, component_id=component_id, state_seq=seq, cause="owner_withdrawn", by=edit.actor_key
        )
        # Read again under the locks: another page can have taken an item since.
        made = v2_components.items_made_with(tx, [component_id])
        for item_id, item in v2_components.lock_components(tx, made).items():
            v2_components.record_withdrawal(
                tx,
                component_id=item_id,
                state_seq=cast(int, item["state_seq"]) + 1,
                cause=v2_components.PAGE_CAUSE,
                by=edit.actor_key,
            )
        return old_revision

    owner_kind = edit.owner.kind if edit.owner else None
    owner = edit.owner.subject if edit.owner else None
    if edit.operation == "move":
        tx.execute(
            "UPDATE presentation.v2_component SET owner_kind = %s, owner = %s, address_key = NULL, "
            "state_seq = %s, updated_at = now() WHERE id = %s AND state_seq = %s",
            (owner_kind, owner, seq, component_id, edit.base_seq),
        )
        return old_revision

    drawn = edit.drawn_on or edit.source_version
    revision = edit.legacy.revision if edit.legacy else old_revision + int(edit.operation == "edit")
    new_revision = revision > old_revision
    history, since = _drawing(tx, current, version=drawn, revision=revision)
    if edit.legacy is not None and current is None and edit.legacy.history:
        history = list(edit.legacy.history)
        first = edit.legacy.history[0]
        if drawn is not None and first["version"] == drawn:
            since = datetime.fromisoformat(cast(str, first["since"]))
    if current is None:
        tx.execute(
            """
            INSERT INTO presentation.v2_component
                (id, kind, owner_kind, owner, address_key, published, listed, current_revision,
                 state_seq, source_dataset, source_version, drawn_on, drawn_since, fallback, history, created_at,
                 share_code)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, COALESCE(%s, now()), %s)
            """,
            (
                component_id,
                edit.editing_state["kind"],
                owner_kind,
                owner,
                edit.address_key,
                edit.editing_state.get("published", True),
                edit.listed,
                revision,
                seq,
                edit.source_dataset,
                edit.source_version,
                drawn,
                since,
                _json_or_null(edit.fallback),
                json.dumps(history),
                edit.legacy.created_at if edit.legacy else None,
                _share_code(tx, edit) if edit.editing_state["kind"] == "page" else None,
            ),
        )
    else:
        _update_component(tx, intent, revision=revision, drawn=drawn, since=since, history=history)
    if new_revision:
        _insert_revision(tx, intent, revision=revision, drawn=drawn)
    _index_versions(tx, intent, revision=revision, drawn=drawn, initial=current is None)
    if edit.legacy is not None and edit.legacy.withdraws:
        v2_components.record_withdrawal(
            tx,
            component_id=component_id,
            state_seq=seq,
            cause="legacy_deleted",
            by="v1",
        )
    return revision


def _share_code(tx: Transaction, edit: Edit) -> str:
    """The id of the v1 share a page is made from, or a new code for any other page."""
    if (
        edit.legacy is not None
        and edit.legacy.kind == "share"
        and SHARE_ID_PATTERN.fullmatch(edit.legacy.old_id)
    ):
        return edit.legacy.old_id
    return v2_components.mint_share_code(tx)


def _drawing(
    tx: Transaction, current: Row | None, *, version: str | None, revision: int
) -> tuple[list[object], datetime | None]:
    history = cast(list[object], current["history"]) if current else []
    if current and current["drawn_on"] == version:
        return history, cast(datetime | None, current["drawn_since"])
    if version is None:
        return history, None
    now = _now(tx)
    entry = {"version": version, "since": now.astimezone(UTC).isoformat(), "revision": revision}
    return [entry, *history[:49]], now


def _json_or_null(value: dict[str, object] | None) -> str | None:
    return json.dumps(value) if value is not None else None


def _update_component(
    tx: Transaction,
    intent: _Intent,
    *,
    revision: int,
    drawn: str | None,
    since: datetime | None,
    history: Sequence[object],
) -> None:
    edit = intent.edit
    if edit.operation == "switch":
        tx.execute(
            """
            UPDATE presentation.v2_component
            SET state_seq = %s, drawn_on = %s, drawn_since = %s, updated_at = now(),
                fallback = %s::jsonb, history = %s::jsonb
            WHERE id = %s AND state_seq = %s AND withdrawn_at IS NULL
            """,
            (
                edit.base_seq + 1,
                drawn,
                since,
                _json_or_null(edit.fallback),
                json.dumps(history),
                intent.component_id,
                edit.base_seq,
            ),
        )
    else:
        tx.execute(
            """
            UPDATE presentation.v2_component
            SET current_revision = %s, state_seq = %s, source_dataset = %s, source_version = %s,
                drawn_on = %s, drawn_since = %s, fallback = %s::jsonb, history = %s::jsonb,
                published = %s, listed = %s, updated_at = now(), kind = %s,
                owner_kind = %s, owner = %s,
                address_key = CASE WHEN %s THEN address_key ELSE %s END
            WHERE id = %s AND state_seq = %s AND withdrawn_at IS NULL
            """,
            (
                revision,
                _intent_seq(edit),
                edit.source_dataset,
                edit.source_version,
                drawn,
                since,
                _json_or_null(edit.fallback),
                json.dumps(history),
                edit.editing_state.get("published", True),
                edit.listed,
                edit.editing_state["kind"],
                edit.owner.kind if edit.owner else None,
                edit.owner.subject if edit.owner else None,
                edit.owner is None and edit.legacy is None,
                edit.address_key,
                intent.component_id,
                edit.base_seq,
            ),
        )


def _lock_items(tx: Transaction, intent: _Intent) -> None:
    """Lock the items of a page, and refuse one that was withdrawn since the page's write read it.
    A page keeps the place of a withdrawn item that it has already."""
    items = tx.fetch_all(
        "SELECT id, withdrawn_at, EXISTS (SELECT 1 FROM presentation.v2_page_item p "
        "WHERE p.page_id = %s AND p.item_id = c.id) AS held "
        "FROM presentation.v2_component c WHERE id = ANY(%s) ORDER BY id FOR KEY SHARE OF c",
        (intent.component_id, sorted({item.id for item in intent.edit.items})),
    )
    for item in items:
        if item["withdrawn_at"] is not None and not item["held"]:
            raise component_retention.ComponentWithdrawn(cast(str, item["id"]))


def _insert_revision(tx: Transaction, intent: _Intent, *, revision: int, drawn: str | None) -> None:
    tx.execute(
        """
        INSERT INTO presentation.v2_component_revision
            (component_id, revision, editing_state, drawn_version, intent_key, created_at)
        VALUES (%s, %s, %s::jsonb, %s, %s, COALESCE(%s, now()))
        """,
        (
            intent.component_id,
            revision,
            json.dumps(intent.edit.editing_state),
            drawn,
            intent.intent_key,
            intent.edit.legacy.created_at if intent.edit.legacy else None,
        ),
    )
    if intent.edit.legacy is None:
        _lock_items(tx, intent)
    # Each row locks its item, in the id order of `lock_components`.
    for position, item in sorted(enumerate(intent.edit.items, start=1), key=lambda at: at[1].id):
        tx.execute(
            """
            INSERT INTO presentation.v2_page_item
                (page_id, page_revision, position, item_id, item_revision, frame_spec_id, frame_content_version)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                intent.component_id,
                revision,
                position,
                item.id,
                item.revision,
                item.frame_spec_id,
                item.frame_content_version,
            ),
        )


def _index_versions(
    tx: Transaction, intent: _Intent, *, revision: int, drawn: str | None, initial: bool
) -> None:
    edit = intent.edit
    snapshots = edit.versions if edit.snapshot_versions is None else edit.snapshot_versions
    indexed = {(version, "snapshot") for version in snapshots}
    if edit.source_version is not None:
        indexed.add((edit.source_version, "source"))
    if drawn is not None:
        indexed.add((drawn, "drawn_on"))
    if initial and edit.legacy is not None:
        indexed.update((cast(str, entry["version"]), "drawn_on") for entry in edit.legacy.history)
    for version_id, role in sorted(indexed):
        tx.execute(
            "INSERT INTO presentation.v2_component_version (version_id, comp_id, revision, role) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (version_id, intent.component_id, revision, role),
        )


def _encode_failure(exc: Exception) -> str:
    """Keep the typed refusal available to another worker on the same pending batch."""
    kind = type(exc).__name__
    match exc:
        case component_retention.CountRefused():
            count = (exc.caller_key, exc.metered_class, exc.limit)
            data = [count, exc.used, exc.day.isoformat(), exc.now.isoformat()]
        case (
            EditConflict()
            | component_retention.ComponentWithdrawn()
            | v2_components.SlotWithdrawn()
        ):
            data = [exc.component_id]
        case keeping.VersionUnknown():
            data = [exc.version_id]
        case keeping.VersionExpired():
            data = [exc.version_id, exc.detail]
        case keeping.VersionWithdrawn():
            data = [exc.version_id, exc.replaced_by, exc.reason]
        case SubjectInactive() | v2_components.LegacyOutOfDate():
            data = []
        case _:
            return kind
    return json.dumps([kind, data], separators=(",", ":"))


def _recorded_refusal(failure: str | None) -> Exception | None:
    # Earlier writers stored only the exception name and recovery stores a separate reason.
    if failure is None or not failure.startswith("["):
        return None
    match json.loads(failure):
        case ["CountRefused", [[caller, metered_class, limit], used, day, now]]:
            return component_retention.CountRefused(
                (caller, metered_class, limit),
                used=used,
                day=date.fromisoformat(day),
                now=datetime.fromisoformat(now),
            )
        case ["EditConflict", [component_id]]:
            return EditConflict(component_id)
        case ["ComponentWithdrawn", [component_id]]:
            return component_retention.ComponentWithdrawn(component_id)
        case ["SlotWithdrawn", [component_id]]:
            return v2_components.SlotWithdrawn(component_id)
        case ["VersionUnknown", [version_id]]:
            return keeping.VersionUnknown(version_id)
        case ["VersionExpired", [version_id, detail]]:
            return keeping.VersionExpired(version_id, detail=detail)
        case ["VersionWithdrawn", [version_id, replaced_by, reason]]:
            return keeping.VersionWithdrawn(version_id, replaced_by, reason=reason)
        case ["SubjectInactive", []]:
            return SubjectInactive()
        case ["LegacyOutOfDate", []]:
            return v2_components.LegacyOutOfDate()
    return None


def _lose_batch(
    presentation: DatasetStore, batch_id: UUID, *, reason: str, deadline: float | None = None
) -> list[_Intent]:
    with presentation.transaction(deadline=deadline) as tx:
        intents = _batch(tx, batch_id)
        if intents and all(intent.state == "pending" for intent in intents):
            tx.execute(
                "UPDATE presentation.component_write SET state = 'lost', failure = %s WHERE batch_id = %s",
                (reason, batch_id),
            )
            return _batch(tx, batch_id)
        return intents


def _close_batch(
    presentation: DatasetStore,
    datasets: DatasetStore,
    intents: Sequence[_Intent],
    *,
    deadline: float | None,
) -> list[component_retention.Settlement]:
    return [_close_intent(presentation, datasets, intent, deadline=deadline) for intent in intents]


def _page_roots(
    presentation: DatasetStore, intent: _Intent, *, deadline: float | None = None
) -> tuple[str, ...] | None:
    edit = intent.edit
    if not edit.versions or any((edit.source_dataset, edit.source_version, edit.drawn_on)):
        return None
    if edit.operation != "move":
        return edit.versions if edit.editing_state.get("kind") == "page" else None
    # Guest moves preserve the revision and older intents did not store its kind.
    with presentation.transaction(deadline=deadline) as tx:
        page = tx.fetch_one(
            "SELECT 1 FROM presentation.v2_component_revision "
            "WHERE component_id = %s AND revision = %s AND editing_state->>'kind' = 'page'",
            (intent.component_id, intent.revision),
        )
    return edit.versions if page is not None else None


def _close_intent(
    presentation: DatasetStore,
    datasets: DatasetStore,
    intent: _Intent,
    *,
    deadline: float | None = None,
) -> component_retention.Settlement:
    if intent.state in {"settled", "refunded"}:
        return component_retention.Settlement(
            cast(component_retention.SettlementState, intent.state)
        )
    if intent.state == "pending":
        raise IntentAbandoned(intent.intent_key)
    committed = intent.state in {"committed", "withdrawn"}
    result = component_retention.settle(
        datasets,
        intent_key=intent.intent_key,
        component_id=intent.component_id,
        outcome="committed" if committed else "lost",
        page_roots=_page_roots(presentation, intent, deadline=deadline) if committed else None,
        checked=intent.edit.retention_checked,
        release=intent.edit.legacy is None
        and not intent.edit.preserve_legacy_hold
        and not keeps_drawing(intent.edit.owner, intent.edit.editing_state),
        deadline=deadline,
    )
    if result.withdrawal is not None:
        drawn = intent.edit.drawn_on or intent.edit.source_version
        # A live slot can draw another version by the time a stopped write is settled.
        with suppress(NoLongerDrawn):
            withdraw_component(
                presentation=presentation,
                datasets=datasets,
                component_id=intent.component_id,
                cause=f"takedown:{result.withdrawal.version_id}",
                by=result.withdrawal.withdrawn_by,
                drawing=[drawn] if drawn else None,
                deadline=deadline,
            )
    elif _withdraws(intent.edit) and committed:
        release_withdrawal(
            presentation=presentation,
            datasets=datasets,
            component_id=intent.component_id,
            deadline=deadline,
        )
    with presentation.transaction(deadline=deadline) as tx:
        tx.execute(
            "UPDATE presentation.component_write SET state = %s WHERE intent_key = %s "
            "AND state IN ('committed', 'lost', 'abandoned')",
            (result.state, intent.intent_key),
        )
    return result


def cancel_subject_writes(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    owner: Owner,
    preserve_moves: bool = False,
) -> int:
    """Cancel and refund pending writes after the subject's fence has committed."""
    cancelled = 0
    deadline = bounded_deadline(None)
    while True:
        with presentation.transaction(deadline=deadline) as tx:
            rows = tx.fetch_all(
                """
                SELECT DISTINCT batch_id FROM presentation.component_write
                WHERE state IN ('pending', 'lost', 'abandoned')
                  AND (request -> 'owner' = %s::jsonb OR request -> 'expected_owner' = %s::jsonb)
                  AND (NOT %s OR request ->> 'operation' <> 'move')
                ORDER BY batch_id LIMIT 100
                """,
                (owner.model_dump_json(), owner.model_dump_json(), preserve_moves),
            )
        if not rows:
            return cancelled
        for row in rows:
            intents = _lose_batch(
                presentation,
                cast(UUID, row["batch_id"]),
                reason="subject_inactive",
                deadline=deadline,
            )
            for intent in intents:
                if intent.state in {"lost", "abandoned"}:
                    _close_intent(presentation, datasets, intent, deadline=deadline)
                    cancelled += 1


def recover_component_writes(
    *, presentation: DatasetStore, datasets: DatasetStore, limit: int = 100
) -> Recovery:
    """Abandon stale batches and finish committed outcomes and withdrawal releases."""
    deadline = bounded_deadline(None)
    with presentation.transaction(deadline=deadline) as tx:
        if (
            tx.fetch_one(
                "SELECT 1 WHERE to_regclass('presentation.component_write') IS NOT NULL "
                "AND to_regclass('presentation.component_withdrawal') IS NOT NULL"
            )
            is None
        ):
            return Recovery()
        batches = tx.fetch_all(
            """
            SELECT batch_id, min(created_at) AS created_at FROM presentation.component_write
            WHERE state IN ('committed', 'lost', 'abandoned')
               OR (state = 'pending' AND lease_until <= now())
            GROUP BY batch_id ORDER BY created_at, batch_id LIMIT %s
            """,
            (limit,),
        )
        withdrawals = tx.fetch_all(
            "SELECT component_id FROM presentation.component_withdrawal WHERE released_at IS NULL "
            "ORDER BY withdrawn_at, component_id LIMIT %s",
            (limit,),
        )
    settled = released = failed = 0
    for batch in batches:
        batch_id = cast(UUID, batch["batch_id"])
        try:
            for intent in _abandon(presentation, batch_id, deadline=deadline):
                if intent.state != "pending" and intent.state not in _TERMINAL:
                    _close_intent(presentation, datasets, intent, deadline=deadline)
                    settled += 1
        except Exception:
            failed += 1
            old = cast(datetime, batch["created_at"]) <= datetime.now(UTC) - _UNSETTLED_AGE
            logger.log(
                logging.ERROR if old else logging.WARNING,
                "component_write_unsettled batch=%s",
                batch_id,
                exc_info=True,
            )
    for row in withdrawals:
        component_id = cast(str, row["component_id"])
        try:
            released += release_withdrawal(
                presentation=presentation,
                datasets=datasets,
                component_id=component_id,
                deadline=deadline,
            )
        except Exception:
            failed += 1
            logger.exception(
                "component withdrawal release failed for component_digest=%s",
                key_digest("component", component_id),
            )
    return Recovery(settled=settled, released=released, failed=failed)


def age_component_writes(presentation: DatasetStore) -> int:
    """Delete old, closed Presentation intents after their replay window."""
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        if (
            tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_write') IS NOT NULL")
            is None
        ):
            return 0
        deleted = tx.fetch_all(
            "DELETE FROM presentation.component_write WHERE created_at < now() - %s::interval "
            "AND state IN ('settled', 'refunded', 'withdrawn') RETURNING 1",
            (_INTENT_AGE,),
        )
    return len(deleted)


def _abandon(
    presentation: DatasetStore, batch_id: UUID, *, deadline: float | None
) -> list[_Intent]:
    with presentation.transaction(deadline=deadline) as tx:
        intents = _batch(tx, batch_id)
        if (
            intents
            and all(intent.state == "pending" for intent in intents)
            and any(intent.lease_expired for intent in intents)
        ):
            tx.execute(
                "UPDATE presentation.component_write SET state = 'abandoned', failure = 'lease_elapsed' "
                "WHERE batch_id = %s",
                (batch_id,),
            )
            return _batch(tx, batch_id)
        return intents
