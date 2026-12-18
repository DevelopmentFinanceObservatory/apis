"""Recoverable component writes across Presentation and Datasets.

Presentation owns the intent and conditional revision commit. Datasets reserves
counts and places holds before that commit, then checks for takedowns and settles it.
No transaction spans both stores.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from threading import Event, Thread
from typing import Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.presentation.components.withdraw import release_withdrawal, withdraw_component
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.ids import mint_v2_component_id
from dfo_apis.presentation.store.v2_components import Owner, Row, SubjectInactive
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database.component_counts import Count
from dfo_apis.stores.database.store import DatasetStore, Transaction

logger = logging.getLogger(__name__)
_LEASE = timedelta(seconds=60)
_HEARTBEAT_SECONDS = 20
_DEDUP_AGE = timedelta(hours=24)
_INTENT_AGE = timedelta(days=35)
_UNSETTLED_AGE = timedelta(hours=1)
_TERMINAL = frozenset({"settled", "refunded", "withdrawn"})


class EditConflict(Exception):
    """The component's state or owner moved after it was read."""

    def __init__(self, component_id: str) -> None:
        self.component_id = component_id
        super().__init__(f"component {component_id} changed since it was read")


class IntentAbandoned(Exception):
    """Recovery closed an expired intent before the writer could commit it."""


class PageItem(BaseModel):
    """A page item, optionally pinned to its saved revision and frame."""

    model_config = ConfigDict(frozen=True)

    id: str
    revision: int | None = Field(default=None, gt=0)
    frame_spec_id: str | None = None
    frame_content_version: str | None = None


class Edit(BaseModel):
    """A normalized, authorized edit and the versions it needs.

    The caller scopes its canonical request key to the actor. On change, it supplies the
    owner and watermark it read. On a guest move the owner is the destination user.
    """

    model_config = ConfigDict(frozen=True)

    actor_key: str = Field(min_length=1)
    dedup_key: str = Field(min_length=1)
    component_id: str | None = None
    base_seq: int = Field(default=0, ge=0)
    operation: Literal["edit", "switch", "withdraw", "move"] = "edit"
    expected_owner: Owner | None = None
    owner: Owner | None = None
    address_key: str | None = None
    editing_state: dict[str, object] = Field(default_factory=dict)
    listed: bool = False
    source_dataset: str | None = None
    source_version: str | None = None
    drawn_on: str | None = None
    fallback: dict[str, object] | None = None
    versions: tuple[str, ...] = ()
    cite: str | None = None
    counts: tuple[Count, ...] = ()
    items: tuple[PageItem, ...] = ()

    @model_validator(mode="after")
    def check_operation(self) -> Edit:
        if (self.component_id is None) != (self.base_seq == 0):
            raise ValueError("a create starts at sequence zero")
        if self.component_id is None and self.operation != "edit":
            raise ValueError("this operation requires an existing component")
        if self.operation != "edit" and (self.counts or self.cite):
            raise ValueError("internal changes and withdrawals have no daily charge or citation")
        if (
            self.operation == "edit"
            and self.component_id is not None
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
        if self.source_version is not None and self.drawn_on not in (None, self.source_version):
            raise ValueError("a fixed source draws on its own version")
        if self.cite is not None and (
            self.owner is None
            or self.owner.kind == "guest"
            or self.cite != self.source_version
            or self.editing_state.get("kind") != "source"
            or self.editing_state.get("published") is False
        ):
            raise ValueError("a citation needs a published, authenticated fixed source")
        return self


@dataclass(frozen=True, slots=True)
class WriteResult:
    """The committed component and its revision as recorded by this intent."""

    component_id: str
    state_seq: int
    revision: int
    replayed: bool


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
    *, presentation: DatasetStore, datasets: DatasetStore, copies: NamedCopies, edit: Edit
) -> WriteResult:
    """Reserve, commit, and settle one component edit."""
    (result,) = write_components(
        presentation=presentation, datasets=datasets, copies=copies, edits=[edit]
    )
    return result


def write_components(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    edits: Sequence[Edit],
    replay_key: str | None = None,
) -> tuple[WriteResult, ...]:
    """Commit a batch such as a page fix in one Presentation transaction.

    A retry resumes the recorded edits, including the original versions and owner.
    Supply the canonical request key when one request expands to multiple edits.
    """
    if not edits:
        return ()
    actors = {edit.actor_key for edit in edits}
    ids = [edit.component_id for edit in edits]
    if len(actors) != 1 or len(ids) != len(set(ids)) or (len(ids) > 1 and None in ids):
        raise ValueError("a batch has one actor and distinct existing components")
    intents, replayed = _open_batch(presentation, edits, replay_key=replay_key)
    if any(intent.state in {"lost", "abandoned"} for intent in intents):
        _close_batch(presentation, datasets, intents)
        intents, replayed = _open_batch(presentation, edits, replay_key=replay_key)
    return _run_intents(presentation, datasets, copies, intents, replayed=replayed)


def _run_intents(
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    intents: list[_Intent],
    *,
    replayed: bool,
) -> tuple[WriteResult, ...]:
    if all(intent.state == "pending" for intent in intents):
        try:
            with _heartbeat(presentation, intents[0].batch_id):
                for intent in sorted(intents, key=lambda row: row.component_id):
                    component_retention.reserve(datasets, copies, write=_retention_write(intent))
            intents, committed_here = _commit_batch(presentation, intents[0].batch_id)
            replayed = replayed or not committed_here
        except (
            EditConflict,
            IntentAbandoned,
            SubjectInactive,
            v2_components.LegacyOutOfDate,
            component_retention.CountRefused,
            component_retention.ComponentWithdrawn,
            component_retention.ReservationCancelled,
            keeping.VersionUnknown,
            keeping.VersionExpired,
            keeping.VersionWithdrawn,
        ) as exc:
            intents = _lose_batch(presentation, intents[0].batch_id, reason=_encode_failure(exc))
            _close_batch(presentation, datasets, intents)
            if any(intent.state in {"lost", "abandoned", "refunded"} for intent in intents):
                if isinstance(
                    exc, (IntentAbandoned, component_retention.ReservationCancelled)
                ) and (refused := _recorded_refusal(intents[0].failure)):
                    raise refused from None
                raise
            replayed = True

    results = _close_batch(presentation, datasets, intents)
    if any(result.state == "refunded" for result in results):
        raise IntentAbandoned(str(intents[0].batch_id))
    for result in results:
        if result.withdrawal is not None:
            row = result.withdrawal
            raise keeping.VersionWithdrawn(row.version_id, row.replaced_by, reason=row.reason)

    written = []
    for intent in intents:
        assert intent.revision is not None
        written.append(
            WriteResult(intent.component_id, intent.edit.base_seq + 1, intent.revision, replayed)
        )
    return tuple(written)


def replay_component_write(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    actor_key: str,
    dedup_key: str,
    component_id: str | None = None,
    operation: Literal["edit", "switch", "withdraw", "move"] = "edit",
    batch: bool = False,
) -> tuple[WriteResult, ...] | None:
    """Replay a previously accepted request before comparing its old edit validator."""
    key = (
        _digest({"request": dedup_key})
        if batch
        else _digest([(component_id or "", operation, dedup_key)])
    )
    with presentation.transaction() as tx:
        prior = _prior_batch(tx, actor=actor_key, key=key)
        if not prior or any(row.state in {"lost", "abandoned", "refunded"} for row in prior):
            return None
        if prior[0].created_at <= _now(tx) - _DEDUP_AGE and all(
            row.state in _TERMINAL for row in prior
        ):
            return None
        _renew_pending_batch(tx, prior)

    replayed = any(row.state in {"committed", "settled", "withdrawn"} for row in prior)
    return _run_intents(presentation, datasets, copies, prior, replayed=replayed)


def _prior_batch(tx: Transaction, *, actor: str, key: str) -> list[_Intent]:
    prior = tx.fetch_one(
        "SELECT batch_id FROM presentation.component_write WHERE actor_key = %s AND dedup_key = %s",
        (actor, key),
    )
    return _batch(tx, cast(UUID, prior["batch_id"])) if prior else []


def _open_batch(
    presentation: DatasetStore, edits: Sequence[Edit], *, replay_key: str | None
) -> tuple[list[_Intent], bool]:
    actor = edits[0].actor_key
    keys = sorted((edit.component_id or "", edit.operation, edit.dedup_key) for edit in edits)
    key = _digest({"request": replay_key}) if replay_key is not None else _digest(keys)
    with presentation.transaction() as tx:
        tx.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 84102031))",
            (_digest([actor, key]),),
        )
        old = _prior_batch(tx, actor=actor, key=key)
        now = _now(tx)
        expired = bool(old and old[0].created_at <= now - _DEDUP_AGE)
        if (
            old
            and not all(row.state == "refunded" for row in old)
            and (not expired or not all(row.state in _TERMINAL for row in old))
        ):
            _renew_pending_batch(tx, old)
            return old, any(row.state in {"committed", "settled", "withdrawn"} for row in old)

        attempt = old[0].attempt + 1 if old else 1
        if old:
            tx.execute(
                "UPDATE presentation.component_write SET dedup_key = NULL "
                "WHERE batch_id = %s AND dedup_key IS NOT NULL",
                (old[0].batch_id,),
            )
        batch_id = uuid4()
        for ordinal, edit in enumerate(edits):
            component_id = edit.component_id
            if component_id is None:
                component_id = (
                    old[0].component_id if old and not expired else mint_v2_component_id()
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
                with presentation.transaction() as tx:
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


def _retention_write(intent: _Intent) -> component_retention.Write:
    edit = intent.edit
    withdraw = edit.operation == "withdraw"
    keep = edit.owner is not None and edit.owner.kind != "guest"
    drawn = edit.drawn_on or edit.source_version
    versions = tuple(sorted({*edit.versions, *([drawn] if drawn else [])}))
    return component_retention.Write(
        intent_key=intent.intent_key,
        component_id=intent.component_id,
        state_seq=edit.base_seq + 1,
        versions=() if withdraw else versions,
        keep=keep,
        cite=edit.cite,
        counts=edit.counts,
        withdraw=withdraw,
    )


def _commit_batch(presentation: DatasetStore, batch_id: UUID) -> tuple[list[_Intent], bool]:
    with presentation.transaction() as tx:
        intents = _batch(tx, batch_id)
        if any(intent.state in {"abandoned", "refunded"} for intent in intents):
            raise IntentAbandoned(str(batch_id))
        if any(intent.state != "pending" for intent in intents):
            return intents, False
        subjects = v2_components.lock_subjects(
            tx,
            [
                owner
                for intent in intents
                for owner in (intent.edit.owner, intent.edit.expected_owner)
            ],
        )
        v2_components.claim_legacy_authority(
            tx,
            [
                row.component_id
                for row in intents
                if row.edit.component_id is not None and row.edit.operation in {"edit", "withdraw"}
            ],
        )
        components = v2_components.lock_components(tx, [intent.component_id for intent in intents])
        for intent in intents:
            _check_commit(intent, components.get(intent.component_id), subjects)
        for intent in intents:
            revision = _apply_edit(tx, intent, components.get(intent.component_id))
            tx.execute(
                "UPDATE presentation.component_write SET state = 'committed', result_revision = %s "
                "WHERE intent_key = %s",
                (revision, intent.intent_key),
            )
        return _batch(tx, batch_id), True


def _check_commit(
    intent: _Intent, current: Row | None, subjects: dict[tuple[v2_components.OwnerKind, str], Row]
) -> None:
    edit = intent.edit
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
        raise SubjectInactive(owner.subject)
    if edit.base_seq == 0 and current is None:
        return
    if (
        current is None
        or current["withdrawn_at"] is not None
        or current["state_seq"] != edit.base_seq
        or v2_components.owner_of(current) != edit.expected_owner
    ):
        raise EditConflict(intent.component_id)
    if edit.operation == "edit" and edit.editing_state.get("kind") != current["kind"]:
        raise ValueError("a component edit must preserve its kind")
    if edit.operation == "move" and (edit.drawn_on or edit.source_version) != current["drawn_on"]:
        raise EditConflict(intent.component_id)
    if edit.operation == "switch" and (
        current["source_dataset"] != edit.source_dataset or current["source_version"] is not None
    ):
        raise EditConflict(intent.component_id)


def _apply_edit(tx: Transaction, intent: _Intent, current: Row | None) -> int:
    edit = intent.edit
    component_id = intent.component_id
    seq = edit.base_seq + 1
    old_revision = cast(int, current["current_revision"]) if current else 0
    if edit.operation == "withdraw":
        v2_components.record_withdrawal(
            tx, component_id=component_id, state_seq=seq, cause="owner_withdrawn", by=edit.actor_key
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
    new_revision = edit.operation == "edit"
    revision = old_revision + int(new_revision)
    history, since = _drawing(tx, current, version=drawn, revision=revision)
    if current is None:
        tx.execute(
            """
            INSERT INTO presentation.v2_component
                (id, kind, owner_kind, owner, address_key, published, listed, current_revision,
                 state_seq, source_dataset, source_version, drawn_on, drawn_since, fallback, history)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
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
            ),
        )
    else:
        _update_component(tx, intent, revision=revision, drawn=drawn, since=since, history=history)
    if new_revision:
        _insert_revision(tx, intent, revision=revision, drawn=drawn)
    _index_versions(tx, intent, revision=revision, drawn=drawn)
    return revision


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
    history: list[object],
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
                published = %s, listed = %s, updated_at = now()
            WHERE id = %s AND state_seq = %s AND withdrawn_at IS NULL
            """,
            (
                revision,
                edit.base_seq + 1,
                edit.source_dataset,
                edit.source_version,
                drawn,
                since,
                _json_or_null(edit.fallback),
                json.dumps(history),
                edit.editing_state.get("published", True),
                edit.listed,
                intent.component_id,
                edit.base_seq,
            ),
        )


def _insert_revision(tx: Transaction, intent: _Intent, *, revision: int, drawn: str | None) -> None:
    tx.execute(
        """
        INSERT INTO presentation.v2_component_revision
            (component_id, revision, editing_state, drawn_version, intent_key)
        VALUES (%s, %s, %s::jsonb, %s, %s)
        """,
        (
            intent.component_id,
            revision,
            json.dumps(intent.edit.editing_state),
            drawn,
            intent.intent_key,
        ),
    )
    for position, item in enumerate(intent.edit.items, start=1):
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


def _index_versions(tx: Transaction, intent: _Intent, *, revision: int, drawn: str | None) -> None:
    edit = intent.edit
    indexed = {(version, "snapshot") for version in edit.versions}
    if edit.source_version is not None:
        indexed.add((edit.source_version, "source"))
    if drawn is not None:
        indexed.add((drawn, "drawn_on"))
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
        case EditConflict() | component_retention.ComponentWithdrawn():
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
    # Earlier writers stored only the exception name and recovery stores its own reason.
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


def _lose_batch(presentation: DatasetStore, batch_id: UUID, *, reason: str) -> list[_Intent]:
    with presentation.transaction() as tx:
        intents = _batch(tx, batch_id)
        if intents and all(intent.state == "pending" for intent in intents):
            tx.execute(
                "UPDATE presentation.component_write SET state = 'lost', failure = %s WHERE batch_id = %s",
                (reason, batch_id),
            )
            return _batch(tx, batch_id)
        return intents


def _close_batch(
    presentation: DatasetStore, datasets: DatasetStore, intents: Sequence[_Intent]
) -> list[component_retention.Settlement]:
    return [_close_intent(presentation, datasets, intent) for intent in intents]


def _close_intent(
    presentation: DatasetStore, datasets: DatasetStore, intent: _Intent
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
    )
    if result.withdrawal is not None:
        withdraw_component(
            presentation=presentation,
            datasets=datasets,
            component_id=intent.component_id,
            cause=f"takedown:{result.withdrawal.version_id}",
            by="takedown",
        )
    elif intent.edit.operation == "withdraw" and committed:
        release_withdrawal(
            presentation=presentation, datasets=datasets, component_id=intent.component_id
        )
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.component_write SET state = %s WHERE intent_key = %s "
            "AND state IN ('committed', 'lost', 'abandoned')",
            (result.state, intent.intent_key),
        )
    return result


def recover_component_writes(
    *, presentation: DatasetStore, datasets: DatasetStore, limit: int = 100
) -> Recovery:
    """Abandon stale batches and finish committed outcomes and withdrawal releases."""
    with presentation.transaction() as tx:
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
            for intent in _abandon(presentation, batch_id):
                if intent.state != "pending" and intent.state not in _TERMINAL:
                    _close_intent(presentation, datasets, intent)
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
                presentation=presentation, datasets=datasets, component_id=component_id
            )
        except Exception:
            failed += 1
            logger.exception("component withdrawal release failed for %s", component_id)
    return Recovery(settled=settled, released=released, failed=failed)


def age_component_writes(presentation: DatasetStore) -> int:
    """Delete old, closed Presentation intents after their replay window."""
    with presentation.transaction() as tx:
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


def _abandon(presentation: DatasetStore, batch_id: UUID) -> list[_Intent]:
    with presentation.transaction() as tx:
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
