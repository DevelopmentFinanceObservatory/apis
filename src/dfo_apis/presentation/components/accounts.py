"""First-party guest moves and account deletions for components."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import cast

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.presentation.components.withdraw import withdraw_component
from dfo_apis.presentation.components.write import (
    Edit,
    EditConflict,
    IntentAbandoned,
    cancel_subject_writes,
    write_component,
)
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.v2_components import Owner, Row
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.wire.caller import account_key

logger = logging.getLogger(__name__)

_BATCH = 100
_MOVE_RETRIES = 5


@dataclass(frozen=True, slots=True)
class AccountMove:
    """Acknowledged component moves and cancelled guest intents."""

    moved: int
    cancelled: int


@dataclass(frozen=True, slots=True)
class AccountDeletion:
    """Acknowledged component withdrawals and cancelled account intents."""

    withdrawn: int
    cancelled: int


@dataclass(frozen=True, slots=True)
class FinishedDeletions:
    """How many cut-off account deletions one run finished, and how many failed again."""

    finished: int = 0
    failed: int = 0


def move_guest(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    guest: str,
    user: str,
) -> AccountMove:
    """Move a guest's components to the user. Retry to resume an interrupted move."""
    source = Owner(kind="guest", subject=guest)
    target = Owner(kind="user", subject=user)
    with presentation.transaction() as tx:
        v2_components.fence_subject(tx, source, moved_to=target)
    cancelled = cancel_subject_writes(
        presentation=presentation, datasets=datasets, owner=source, preserve_moves=True
    )
    moved = 0
    after = ""
    while batch := _owned(presentation, source, after=after):
        for row in batch:
            after = cast(str, row["id"])
            moved += _move_component(
                presentation=presentation,
                datasets=datasets,
                copies=copies,
                component_id=after,
                source=source,
                target=target,
            )
    return AccountMove(moved=moved, cancelled=cancelled)


def delete_account(
    *, presentation: DatasetStore, datasets: DatasetStore, user: str
) -> AccountDeletion:
    """Fence the account, withdraw every component, and forget its daily counts and model
    spend. One component that fails leaves the others to go, and its error is raised after them,
    with the counts kept. The spend row is named by a digest that needs `DFO_CALLER_HMAC_KEY`. A
    process without the key leaves that row to the sweep of old counts."""
    hmac_key = CallerSettings.from_env().caller_hmac_key.get_secret_value()
    spend_key = account_key(user, hmac_key=hmac_key) if hmac_key else None
    owner = Owner(kind="user", subject=user)
    with presentation.transaction() as tx:
        v2_components.fence_subject(tx, owner)
    cancelled = cancel_subject_writes(presentation=presentation, datasets=datasets, owner=owner)
    withdrawn = 0
    after = ""
    failure: Exception | None = None
    while batch := _owned(
        presentation, owner, after=after, include_pending_release=True, include_moved_guests=True
    ):
        for row in batch:
            after = cast(str, row["id"])
            try:
                withdrawn += withdraw_component(
                    presentation=presentation,
                    datasets=datasets,
                    component_id=after,
                    cause="account_deleted",
                    by=user,
                )
            except Exception as error:
                failure = failure or error
    if failure is not None:
        raise failure
    component_retention.forget_caller(datasets, user, spend_key=spend_key)
    return AccountDeletion(withdrawn=withdrawn, cancelled=cancelled)


def finish_deletions(
    *, presentation: DatasetStore, datasets: DatasetStore, limit: int = 100
) -> FinishedDeletions:
    """Delete again up to `limit` deleted accounts that still have a component not withdrawn, or
    one whose withdrawal is not released, their moved guests' included. An account that fails is
    logged and counted, and the others still run."""
    finished = failed = 0
    for user in _unfinished_deletions(presentation, limit=limit):
        try:
            delete_account(presentation=presentation, datasets=datasets, user=user)
            finished += 1
        except Exception:
            failed += 1
            logger.exception(
                "account deletion failed for account_digest=%s", key_digest("account", user)
            )
    return FinishedDeletions(finished=finished, failed=failed)


def _unfinished_deletions(presentation: DatasetStore, *, limit: int) -> list[str]:
    """The deleted accounts whose components, as `delete_account` selects them, are not all
    withdrawn and released."""
    with presentation.transaction() as tx:
        if (
            tx.fetch_one(
                "SELECT 1 WHERE to_regclass('presentation.component_subject') IS NOT NULL "
                "AND to_regclass('presentation.component_withdrawal') IS NOT NULL"
            )
            is None
        ):
            return []
        # The union lets each half use the partial index made for it.
        rows = tx.fetch_all(
            """
            WITH held AS (
                SELECT s.owner_kind, s.owner, account.owner AS account
                FROM presentation.component_subject account
                JOIN presentation.component_subject s
                  ON COALESCE(s.moved_to, s.owner) = account.owner
                 AND (s.owner_kind = 'user' OR s.state = 'moved')
                WHERE account.owner_kind = 'user' AND account.state = 'deleted'
            )
            SELECT held.account FROM held
            JOIN presentation.v2_component c
              ON c.owner_kind = held.owner_kind AND c.owner = held.owner
            WHERE c.withdrawn_at IS NULL
            UNION
            SELECT held.account FROM presentation.component_withdrawal w
            JOIN presentation.v2_component c ON c.id = w.component_id
            JOIN held ON held.owner_kind = c.owner_kind AND held.owner = c.owner
            WHERE w.released_at IS NULL
            ORDER BY account LIMIT %s
            """,
            (limit,),
        )
    return [cast(str, row["account"]) for row in rows]


def _owned(
    presentation: DatasetStore,
    owner: Owner,
    *,
    after: str,
    include_pending_release: bool = False,
    include_moved_guests: bool = False,
) -> list[Row]:
    with presentation.transaction() as tx:
        return tx.fetch_all(
            """
            SELECT c.id FROM presentation.v2_component c
            WHERE c.id > %s AND (
                (c.owner_kind = %s AND c.owner = %s)
                OR (%s AND c.owner_kind = 'guest' AND EXISTS (
                    SELECT 1 FROM presentation.component_subject guest
                    WHERE guest.owner_kind = 'guest' AND guest.owner = c.owner
                      AND guest.state = 'moved' AND guest.moved_to = %s
                ))
              )
              AND (c.withdrawn_at IS NULL OR (%s AND EXISTS (
                  SELECT 1 FROM presentation.component_withdrawal w
                  WHERE w.component_id = c.id AND w.released_at IS NULL
              )))
            ORDER BY c.id LIMIT %s
            """,
            (
                after,
                owner.kind,
                owner.subject,
                include_moved_guests,
                owner.subject,
                include_pending_release,
                _BATCH,
            ),
        )


def _move_component(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    component_id: str,
    source: Owner,
    target: Owner,
) -> bool:
    abandoned: IntentAbandoned | None = None
    for _ in range(_MOVE_RETRIES):
        with presentation.transaction() as tx:
            row = tx.fetch_one(
                """
                SELECT c.*, ARRAY(
                    SELECT DISTINCT version_id FROM presentation.v2_component_version v
                    WHERE v.comp_id = c.id AND v.revision = c.current_revision AND v.role = 'snapshot'
                    ORDER BY version_id
                ) AS snapshots
                FROM presentation.v2_component c WHERE id = %s AND withdrawn_at IS NULL
                """,
                (component_id,),
            )
        if row is None or v2_components.owner_of(row) != source:
            if abandoned is not None:
                # Whatever closed the intent, such as an account deletion, took the component.
                raise abandoned
            return False
        seq = cast(int, row["state_seq"])
        edit = Edit(
            actor_key="system:guest-move",
            dedup_key=f"{source.subject}:{target.subject}:{component_id}:{seq}",
            component_id=component_id,
            base_seq=seq,
            operation="move",
            expected_owner=source,
            owner=target,
            drawn_on=cast(str | None, row["drawn_on"]),
            fallback=cast(dict[str, object] | None, row["fallback"]),
            source_version=cast(str | None, row["source_version"]),
            source_dataset=cast(str | None, row["source_dataset"]),
            versions=tuple(cast(list[str], row["snapshots"])),
        )
        try:
            return _transfer_component(
                presentation=presentation, datasets=datasets, copies=copies, edit=edit
            )
        except IntentAbandoned as exc:
            abandoned = exc
        except (EditConflict, component_retention.ReservationCancelled):
            continue
    raise EditConflict(component_id)


def _transfer_component(
    *, presentation: DatasetStore, datasets: DatasetStore, copies: NamedCopies, edit: Edit
) -> bool:
    assert edit.component_id is not None
    attempt = edit
    drawn = edit.drawn_on or edit.source_version
    retried_withdrawals: set[str] = set()
    while True:
        try:
            result = write_component(
                presentation=presentation, datasets=datasets, copies=copies, edit=attempt
            )
        except component_retention.ComponentWithdrawn:
            return False
        except keeping.VersionWithdrawn as exc:
            with datasets.transaction() as tx:
                drawn_withdrawals = v2_versions.withdrawals_of(
                    tx, v2_versions.input_closure(tx, [drawn]) if drawn is not None else []
                )
            if not drawn_withdrawals:
                # A saved page item was withdrawn during the copy. A fresh plan drops it.
                if exc.version_id in retried_withdrawals:
                    raise
                retried_withdrawals.add(exc.version_id)
                continue
            withdrawal = drawn_withdrawals[0]
            if not withdraw_component(
                presentation=presentation,
                datasets=datasets,
                component_id=edit.component_id,
                expected_state_seq=edit.base_seq,
                cause=f"takedown:{withdrawal.version_id}",
                by=withdrawal.withdrawn_by,
            ):
                raise EditConflict(edit.component_id) from exc
            return False
        except (keeping.VersionUnknown, keeping.VersionExpired) as exc:
            if exc.version_id in attempt.move_excluded_versions:
                raise
            excluded = (*attempt.move_excluded_versions, exc.version_id)
            attempt = edit.model_copy(
                update={
                    "dedup_key": f"{edit.dedup_key}:retain:{','.join(excluded)}",
                    "move_excluded_versions": excluded,
                }
            )
        else:
            return not result.replayed
