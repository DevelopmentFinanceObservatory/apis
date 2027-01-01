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
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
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
    """Acknowledged component withdrawals and cancelled account intents. `erased` is False
    while the deletion is unfinished, as after a failure, whose counts are 0, or while a v1 share of
    the account is not taken down. `finish_deletions` returns to it."""

    withdrawn: int
    cancelled: int
    erased: bool = True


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
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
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
    """Close the account (`v2_components.fence_subject`), then delete what it owns
    (`_delete_owned`). Closing it ends public access at the origin, since a component read counts a
    component of a closed account as withdrawn (`v2_component_reads.withdrawn_or_closed`). So a
    later failure is logged and left to `finish_deletions`, and the caller may forget the account. A
    failure to close it is raised."""
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        v2_components.fence_subject(tx, Owner(kind="user", subject=user))
    try:
        return _delete_owned(presentation=presentation, datasets=datasets, user=user)
    except Exception:
        logger.exception(
            "account_digest=%s is closed and its deletion is unfinished; recover finishes it",
            key_digest("account", user),
        )
        return AccountDeletion(withdrawn=0, cancelled=0, erased=False)


def _delete_owned(
    *, presentation: DatasetStore, datasets: DatasetStore, user: str
) -> AccountDeletion:
    """Withdraw every component of the closed account, forget its daily counts and model spend,
    and erase what the person wrote (`presentation.erase_account_text`). One component that fails
    leaves the others to go, and its error is raised after them, with the counts and the text
    kept. The spend row is named by a digest that needs `DFO_CALLER_HMAC_KEY`. A
    process without the key leaves that row to the sweep of old counts."""
    hmac_key = CallerSettings.from_env().caller_hmac_key.get_secret_value()
    spend_key = account_key(user, hmac_key=hmac_key) if hmac_key else None
    owner = Owner(kind="user", subject=user)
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
                    deadline=bounded_deadline(None),
                )
            except Exception as error:
                failure = failure or error
    if failure is not None:
        raise failure
    component_retention.forget_caller(datasets, user, spend_key=spend_key)
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        row = tx.fetch_one("SELECT presentation.erase_account_text(%s) AS erased", (user,))
    return AccountDeletion(
        withdrawn=withdrawn, cancelled=cancelled, erased=row is not None and bool(row["erased"])
    )


def finish_deletions(
    *, presentation: DatasetStore, datasets: DatasetStore, limit: int = 100
) -> FinishedDeletions:
    """Delete again up to `limit` deleted accounts whose deletion did not finish. An account that
    fails is logged and counted, and the others still run."""
    finished = failed = 0
    for user in _unfinished_deletions(presentation, limit=limit):
        try:
            deletion = _delete_owned(presentation=presentation, datasets=datasets, user=user)
            finished += deletion.erased
        except Exception:
            failed += 1
            logger.exception(
                "account deletion failed for account_digest=%s", key_digest("account", user)
            )
    return FinishedDeletions(finished=finished, failed=failed)


def _unfinished_deletions(presentation: DatasetStore, *, limit: int) -> list[str]:
    """The deleted accounts whose text is not erased, the last step of `_delete_owned`."""
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        if (
            tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_subject') IS NOT NULL")
            is None
        ):
            return []
        # In random order, so that accounts waiting for a share do not fill every run.
        rows = tx.fetch_all(
            "SELECT owner FROM presentation.component_subject WHERE owner_kind = 'user' "
            "AND state = 'deleted' AND text_erased_at IS NULL ORDER BY random() LIMIT %s",
            (limit,),
        )
    return [cast(str, row["owner"]) for row in rows]


def _owned(
    presentation: DatasetStore,
    owner: Owner,
    *,
    after: str,
    include_pending_release: bool = False,
    include_moved_guests: bool = False,
) -> list[Row]:
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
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
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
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
            with datasets.transaction(deadline=bounded_deadline(None)) as tx:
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
                deadline=bounded_deadline(None),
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
