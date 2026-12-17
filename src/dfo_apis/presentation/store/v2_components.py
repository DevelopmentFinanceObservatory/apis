"""Presentation records used by the component write and legacy handoff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.stores.database.store import Transaction

type Row = Mapping[str, object]
type OwnerKind = Literal["user", "guest", "first_party"]


class Owner(BaseModel):
    """The typed identity bound to a component."""

    model_config = ConfigDict(frozen=True)

    kind: OwnerKind
    subject: str = Field(min_length=1)


class SubjectInactive(Exception):
    """The subject was deleted or moved while a write was pending."""


class LegacyOutOfDate(Exception):
    """The legacy row changed since it was mapped."""


def owner_of(row: Row) -> Owner | None:
    """Return the identity on a component record."""
    if row["owner"] is None:
        return None
    return Owner(kind=cast(OwnerKind, row["owner_kind"]), subject=cast(str, row["owner"]))


def lock_subjects(
    tx: Transaction, owners: Sequence[Owner | None]
) -> dict[tuple[OwnerKind, str], Row]:
    """Lock owner fences in identity order for a component commit or account change."""
    subjects = sorted({(owner.kind, owner.subject) for owner in owners if owner is not None})
    locked = {}
    for kind, subject in subjects:
        tx.execute(
            "INSERT INTO presentation.component_subject (owner_kind, owner) "
            "VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (kind, subject),
        )
        row = tx.fetch_one(
            "SELECT state, moved_to FROM presentation.component_subject "
            "WHERE owner_kind = %s AND owner = %s FOR UPDATE",
            (kind, subject),
        )
        assert row is not None
        locked[(kind, subject)] = row
    return locked


def fence_subject(tx: Transaction, owner: Owner, *, moved_to: Owner | None = None) -> None:
    """Fence a subject before scanning for account deletion or a guest move.

    The caller commits the fence before scanning. A repeated move to the same user
    can continue work that stopped halfway through the scan.
    """
    if moved_to is not None and (owner.kind != "guest" or moved_to.kind != "user"):
        raise ValueError("a guest may move only to a user")
    locked = lock_subjects(tx, [owner, moved_to])
    row = locked[(owner.kind, owner.subject)]
    if moved_to is not None:
        target = locked[(moved_to.kind, moved_to.subject)]
        if target["state"] != "active" or (
            row["state"] != "active" and row["moved_to"] != moved_to.subject
        ):
            raise SubjectInactive(owner.subject)
    tx.execute(
        "UPDATE presentation.component_subject SET state = %s, moved_to = %s "
        "WHERE owner_kind = %s AND owner = %s",
        (
            "moved" if moved_to else "deleted",
            moved_to.subject if moved_to else None,
            owner.kind,
            owner.subject,
        ),
    )


def lock_components(tx: Transaction, component_ids: Sequence[str]) -> dict[str, Row]:
    """Lock component rows in the order used by a batch edit."""
    if not component_ids:
        return {}
    rows = tx.fetch_all(
        "SELECT * FROM presentation.v2_component WHERE id = ANY(%s) ORDER BY id FOR NO KEY UPDATE",
        (list(component_ids),),
    )
    return {cast(str, row["id"]): row for row in rows}


def lock_legacy(tx: Transaction, old_ids: Sequence[str]) -> None:
    """Take the same authority lock for a v1 mutation, mapping, or v2 handoff."""
    for old_id in sorted(set(old_ids)):
        tx.execute("SELECT presentation.lock_component_legacy(%s)", (old_id,))


def claim_legacy_authority(tx: Transaction, component_ids: Sequence[str]) -> None:
    """Fence v1 changes while verifying the mapped revision and taking edit authority."""
    if not component_ids:
        return
    matches = tx.fetch_all(
        "SELECT old_id, kind FROM presentation.v2_component_map WHERE comp_id = ANY(%s)",
        (list(component_ids),),
    )
    roots = [
        cast(str, row["old_id"]).split(":", 1)[0]
        if row["kind"] == "slot"
        else cast(str, row["old_id"])
        for row in matches
    ]
    lock_legacy(tx, roots)
    mappings = tx.fetch_all(
        "SELECT * FROM presentation.v2_component_map "
        "WHERE comp_id = ANY(%s) AND authority = 'v1' ORDER BY old_id FOR UPDATE",
        (list(component_ids),),
    )
    for mapped in mappings:
        old_id = cast(str, mapped["old_id"])
        if mapped["kind"] == "component":
            latest = tx.fetch_one(
                "SELECT max(revision) AS revision, NULL AS owner, NULL AS deleted_at "
                "FROM presentation.component_revision WHERE component_id = %s",
                (old_id,),
            )
        else:
            latest = tx.fetch_one(
                """
                SELECT (SELECT max(r.revision) FROM presentation.share_revision r
                        WHERE r.share_id = s.id) AS revision, s.owner, s.deleted_at
                FROM presentation.share s WHERE s.id = %s
                """,
                (old_id.split(":", 1)[0],),
            )
        if latest is None or latest["revision"] != mapped["legacy_revision"]:
            raise LegacyOutOfDate(old_id)
        if mapped["kind"] != "component" and (
            latest["deleted_at"] != mapped["legacy_deleted_at"]
            or latest["owner"] != mapped["legacy_owner"]
        ):
            raise LegacyOutOfDate(old_id)
        tx.execute(
            "UPDATE presentation.v2_component_map SET authority = 'v2' WHERE old_id = %s",
            (old_id,),
        )


def record_withdrawal(
    tx: Transaction, *, component_id: str, state_seq: int, cause: str, by: str
) -> None:
    """Withdraw the locked component and enqueue release in the same transaction."""
    tx.execute(
        """
        UPDATE presentation.v2_component
        SET withdrawn_at = now(), updated_at = now(), state_seq = %s, listed = false
        WHERE id = %s AND withdrawn_at IS NULL
        """,
        (state_seq, component_id),
    )
    tx.execute(
        """
        INSERT INTO presentation.component_withdrawal
            (component_id, state_seq, cause, withdrawn_by, purge_tags)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (component_id) DO NOTHING
        """,
        (component_id, state_seq, cause, by, [component_id]),
    )
