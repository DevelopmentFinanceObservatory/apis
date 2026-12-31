"""Presentation records used by the component write and legacy handoff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from datetime import datetime
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.presentation.store.ids import mint_share_id
from dfo_apis.presentation.store.store_errors import GeneratedIdCollision
from dfo_apis.stores.database.store import Transaction
from dfo_data_tools.assembler.core.ports import EditConflict as LegacyEditConflict

type Row = Mapping[str, object]
type OwnerKind = Literal["user", "guest", "first_party"]


class Owner(BaseModel):
    """The typed identity bound to a component."""

    model_config = ConfigDict(frozen=True)

    kind: OwnerKind
    subject: str = Field(min_length=1)


class SubjectInactive(Exception):
    """The subject was deleted or moved while a write was pending."""

    def __init__(self) -> None:
        super().__init__("the subject was deleted or moved while a write was pending")


class LegacyOutOfDate(Exception):
    """The legacy row changed since it was mapped."""

    def __init__(self) -> None:
        super().__init__("the legacy row changed since it was mapped")


class SlotWithdrawn(Exception):
    """A new revision of a mapped page would show a withdrawn slot."""

    def __init__(self, component_id: str) -> None:
        self.component_id = component_id
        super().__init__("a slot of the page is withdrawn")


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


def subject_active(tx: Transaction, owner: Owner) -> bool:
    """Whether the subject is neither deleted nor moved. A subject with no record is active."""
    row = tx.fetch_one(
        "SELECT state FROM presentation.component_subject WHERE owner_kind = %s AND owner = %s",
        (owner.kind, owner.subject),
    )
    return row is None or row["state"] == "active"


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
            raise SubjectInactive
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


def lock_components(
    tx: Transaction, component_ids: Sequence[str], *, withdraws: bool = False
) -> dict[str, Row]:
    """Lock component rows in the order used by a batch edit. A batch that `withdraws` also waits
    for each write that puts one of them on a page, which its foreign key locks."""
    if not component_ids:
        return {}
    rows = tx.fetch_all(
        "SELECT * FROM presentation.v2_component WHERE id = ANY(%s) ORDER BY id "
        f"FOR {'' if withdraws else 'NO KEY '}UPDATE",
        (list(component_ids),),
    )
    return {cast(str, row["id"]): row for row in rows}


def lock_legacy(tx: Transaction, old_ids: Sequence[str]) -> None:
    """Take the same authority lock for a v1 mutation, mapping, or v2 handoff."""
    for old_id in sorted(set(old_ids)):
        tx.execute("SELECT presentation.lock_component_legacy(%s)", (old_id,))


_AUTHORS = "(m.authority = 'v1' OR c.owner_kind IS NULL)"
"""The mapped components that the author of a v1 share takes down with it."""


def guard_legacy_write(tx: Transaction, old_id: str, *, deletes: bool = False) -> None:
    """Refuse a legacy mutation after the component or share's authority moved. A write that
    `deletes` goes on where no v2 owner could delete it (`_AUTHORS`): a curator's edit moves the
    authority of a page without an owner too."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL")
        is None
    ):
        return
    lock_legacy(tx, [old_id])
    moved = tx.fetch_one(
        "SELECT m.comp_id FROM presentation.v2_component_map m "
        "JOIN presentation.v2_component c ON c.id = m.comp_id "
        "WHERE m.authority = 'v2' "
        "AND (m.old_id = %s OR (m.kind = 'slot' AND starts_with(m.old_id, %s))) "
        f"{f'AND NOT {_AUTHORS} ' if deletes else ''}"
        "ORDER BY (m.old_id = %s) DESC, m.old_id LIMIT 1",
        (old_id, old_id + ":", old_id),
    )
    if moved is not None:
        raise LegacyEditConflict(f"{old_id!r} is edited at /v2/components/{moved['comp_id']}")


def lock_legacy_components(tx: Transaction, component_ids: Sequence[str]) -> None:
    """Lock mapped roots before locking any corresponding v2 components."""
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


def claim_legacy_authority(tx: Transaction, component_ids: Sequence[str]) -> None:
    """Fence v1 changes while verifying the mapped revision and taking edit authority."""
    if not component_ids:
        return
    lock_legacy_components(tx, component_ids)
    mappings = tx.fetch_all(
        "SELECT * FROM presentation.v2_component_map "
        "WHERE comp_id = ANY(%s) AND authority = 'v1' ORDER BY old_id FOR UPDATE",
        (list(component_ids),),
    )
    for mapped in mappings:
        old_id = cast(str, mapped["old_id"])
        kind = cast(Literal["component", "share", "slot"], mapped["kind"])
        latest = legacy_stamp(tx, old_id, kind=kind)
        if latest != (
            mapped["legacy_revision"],
            mapped["legacy_owner"],
            mapped["legacy_deleted_at"],
        ):
            raise LegacyOutOfDate
        tx.execute(
            "UPDATE presentation.v2_component_map SET authority = 'v2' WHERE old_id = %s",
            (old_id,),
        )


def record_withdrawal(
    tx: Transaction,
    *,
    component_id: str,
    state_seq: int,
    cause: str,
    by: str,
    tags: Sequence[str] = (),
) -> None:
    """Withdraw the locked component and its legacy share under their shared authority lock."""
    _record_withdrawal(
        tx, component_id=component_id, state_seq=state_seq, cause=cause, by=by, tags=tags
    )
    for share in tx.fetch_all(
        "SELECT old_id FROM presentation.v2_component_map WHERE comp_id = %s AND kind = 'share' ORDER BY old_id",
        (component_id,),
    ):
        old_id = cast(str, share["old_id"])
        tx.execute(
            "UPDATE presentation.share SET deleted_at = now() WHERE id = %s AND deleted_at IS NULL",
            (old_id,),
        )
        tx.execute(
            "UPDATE presentation.v2_component_map m SET legacy_deleted_at = s.deleted_at "
            "FROM presentation.share s WHERE m.old_id = s.id AND s.id = %s",
            (old_id,),
        )
        _record_legacy_slot_withdrawals(tx, old_id, cause=cause, by=by)


PAGE_CAUSE = "page_withdrawn"
"""The cause of the withdrawal of an item that went with its page (`items_made_with`)."""


def items_made_with(tx: Transaction, page_ids: Sequence[str]) -> list[str]:
    """The components that go when their owner withdraws the pages: those made in the write that
    made the page, that have its owner and that no revision of another page, itself not
    withdrawn, shows.

    One transaction stores a page and the items made with it, so their `created_at` are equal. An
    item that the page names by id was committed before that transaction began, so its
    `created_at` is earlier. A mapped component has the time of its v1 row and never counts.
    """
    if not page_ids:
        return []
    rows = tx.fetch_all(
        """
        SELECT c.id FROM presentation.v2_component c
        WHERE c.withdrawn_at IS NULL
          AND c.id IN (
              SELECT shown.item_id FROM presentation.v2_component page
              JOIN presentation.v2_page_item shown ON shown.page_id = page.id
              JOIN presentation.v2_component item ON item.id = shown.item_id
              WHERE page.id = ANY(%s) AND item.created_at = page.created_at
                AND item.owner_kind = page.owner_kind AND item.owner = page.owner
          )
          AND NOT EXISTS (
              SELECT 1 FROM presentation.v2_page_item other
              JOIN presentation.v2_component page ON page.id = other.page_id
              WHERE other.item_id = c.id AND page.id <> ALL(%s) AND page.withdrawn_at IS NULL
          )
          AND NOT EXISTS (
              SELECT 1 FROM presentation.v2_component_map m WHERE m.comp_id = c.id
          )
        ORDER BY c.id
        """,
        (list(page_ids), list(page_ids)),
    )
    return [cast(str, row["id"]) for row in rows]


def record_legacy_share_withdrawal(tx: Transaction, share_id: str) -> None:
    """Tombstone v1 projections under the root lock the legacy delete takes."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_withdrawal') IS NOT NULL")
        is None
    ):
        return
    page = tx.fetch_one(
        "SELECT c.id, c.state_seq FROM presentation.v2_component_map m "
        "JOIN presentation.v2_component c ON c.id = m.comp_id "
        f"WHERE m.old_id = %s AND m.kind = 'share' AND {_AUTHORS} "
        "AND c.withdrawn_at IS NULL FOR NO KEY UPDATE OF c",
        (share_id,),
    )
    # The mapper can commit live slots before their page is first visible.
    if page is not None:
        record_withdrawal(
            tx,
            component_id=cast(str, page["id"]),
            state_seq=cast(int, page["state_seq"]) + 1,
            cause="legacy_share_deleted",
            by="v1",
        )
    _record_legacy_slot_withdrawals(
        tx, share_id, cause="legacy_share_deleted", by="v1", which=_AUTHORS
    )


def record_legacy_snapshot_slots(tx: Transaction, share_id: str) -> None:
    """Retire the live projections of a legacy share that is now fixed."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_withdrawal') IS NOT NULL")
        is None
    ):
        return
    lock_legacy(tx, [share_id])
    if (
        tx.fetch_one(
            "SELECT 1 FROM presentation.share s WHERE s.id = %s AND s.mode = 'snapshot' "
            "AND s.deleted_at IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM presentation.v2_component_map m "
            "WHERE m.old_id = s.id AND m.kind = 'share' AND m.authority = 'v2')",
            (share_id,),
        )
        is not None
    ):
        _record_legacy_slot_withdrawals(tx, share_id, cause="legacy_share_snapshotted", by="v1")


def _record_legacy_slot_withdrawals(
    tx: Transaction, share_id: str, *, cause: str, by: str, which: str = "m.authority = 'v1'"
) -> None:
    slots = tx.fetch_all(
        "SELECT c.id, c.state_seq FROM presentation.v2_component_map m "
        "JOIN presentation.v2_component c ON c.id = m.comp_id "
        f"WHERE m.kind = 'slot' AND {which} AND starts_with(m.old_id, %s) "
        "AND c.withdrawn_at IS NULL ORDER BY c.id FOR NO KEY UPDATE OF c",
        (share_id + ":",),
    )
    for slot in slots:
        _record_withdrawal(
            tx,
            component_id=cast(str, slot["id"]),
            state_seq=cast(int, slot["state_seq"]) + 1,
            cause=cause,
            by=by,
            tags=(),
        )


def _record_withdrawal(
    tx: Transaction,
    *,
    component_id: str,
    state_seq: int,
    cause: str,
    by: str,
    tags: Sequence[str],
) -> None:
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
        (component_id, state_seq, cause, by, sorted({component_id, *tags})),
    )


def hidden_legacy_share(tx: Transaction, share_id: str) -> str | None:
    """Name the component that withdrew or took authority and unpublished a legacy share."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL")
        is None
    ):
        return None
    row = tx.fetch_one(
        "SELECT c.id FROM presentation.v2_component_map m "
        "JOIN presentation.v2_component c ON c.id = m.comp_id "
        "WHERE m.old_id = %s AND m.kind = 'share' "
        "AND (c.withdrawn_at IS NOT NULL OR (m.authority = 'v2' AND NOT c.published))",
        (share_id,),
    )
    return cast(str, row["id"]) if row else None


_MINT_ATTEMPTS = 10


def mint_share_code(tx: Transaction) -> str:
    """A code for a page's `/s/<code>` address that no page and no v1 share has.

    The two share one address space, so each is checked against the other (`share_code_taken`).
    The unique index refuses a code that a concurrent page took."""
    for _ in range(_MINT_ATTEMPTS):
        code = mint_share_id()
        if not (
            tx.fetch_one("SELECT 1 FROM presentation.share WHERE id = %s", (code,))
            or component_of_share_code(tx, code)
        ):
            return code
    raise GeneratedIdCollision(subject_kind="share")


def component_of_share_code(tx: Transaction, code: str) -> str | None:
    """The page that `code` was minted for, withdrawn or not.

    A page made from a v1 share has the share's id as its code. Such an id belongs to the
    share, which leads to the page only through the map, so this returns None for it."""
    row = tx.fetch_one(
        "SELECT c.id FROM presentation.v2_component c WHERE c.share_code = %s AND NOT EXISTS ("
        "SELECT 1 FROM presentation.v2_component_map m "
        "WHERE m.old_id = c.share_code AND m.kind = 'share')",
        (code,),
    )
    return cast(str, row["id"]) if row else None


def share_code_taken(tx: Transaction, share_id: str) -> bool:
    """Whether `share_id` was minted as a page's code, so that no v1 share may take it."""
    if (
        tx.fetch_one(
            "SELECT 1 WHERE to_regclass('presentation.v2_component_share_code') IS NOT NULL"
        )
        is None
    ):
        return False
    return component_of_share_code(tx, share_id) is not None


def _is_takedown(cause: str) -> bool:
    """Whether the withdrawal followed the takedown of a version the component drew."""
    return cause.startswith("takedown:")


def can_replace_withdrawn_slot(cause: object) -> bool:
    """A later v1 slot drawing may replace an emptied slot or a removed version."""
    return isinstance(cause, str) and (cause == "legacy_slot_empty" or _is_takedown(cause))


def page_has_revision(tx: Transaction, old_slot: str, revision: int) -> bool:
    """Whether the page of the v1 share that `old_slot` belongs to has stored the share's
    `revision`. A run that stopped between the two leaves the slot ahead of its page, and a
    drawing of that same revision can still replace the slot once it is withdrawn."""
    row = tx.fetch_one(
        "SELECT 1 FROM presentation.v2_component_map "
        "WHERE old_id = %s AND kind = 'share' AND legacy_revision >= %s",
        (old_slot.split(":", 1)[0], revision),
    )
    return row is not None


def withdrawn_live_item(tx: Transaction, component_ids: Sequence[str]) -> str | None:
    """One of the live items of a v1 share's page that is withdrawn for a cause a later drawing
    replaces (`can_replace_withdrawn_slot`), or `None`. An item counts although its slot has another
    component by now, and one that its owner edited on `/v2` does not: no v1 drawing replaces it.
    The withdrawal of a mapped slot takes the share's lock (`lock_legacy_components`), so the
    answer stays true while the caller has that lock."""
    rows = tx.fetch_all(
        "SELECT w.component_id, w.cause FROM presentation.component_withdrawal w "
        "WHERE w.component_id = ANY(%s) AND NOT EXISTS ("
        "SELECT 1 FROM presentation.v2_component_map m "
        "WHERE m.comp_id = w.component_id AND m.authority = 'v2') ORDER BY w.component_id",
        (list(component_ids),),
    )
    closed = (
        cast(str, row["component_id"]) for row in rows if can_replace_withdrawn_slot(row["cause"])
    )
    return next(closed, None)


STILL_DRAWS = """(
    c.source_version IS NOT NULL OR c.drawn_on IS NULL OR c.drawn_on = v.version_id
    OR NOT EXISTS (
        SELECT 1 FROM presentation.v2_component_map m WHERE m.comp_id = c.id AND m.kind = 'slot'
    )
)"""
"""Whether a takedown of the version of the `v2_component_version` row `v` withdraws its component
`c`. A live share slot counts by the version it shows now: one that showed `v` before and shows
another version stays up. Every other component counts by every version it ever drew."""

LEGACY_LIVE_SLOT = """(
    c.source_version IS NULL AND c.drawn_on = v.version_id AND EXISTS (
        SELECT 1 FROM presentation.v2_component_map m
        WHERE m.comp_id = c.id AND m.kind = 'slot' AND m.authority = 'v1'
    )
)"""
"""Whether the component `c` of the `v2_component_version` row `v` is a live slot of a v1 share
that shows `v` now. The component pass moves it when its dataset has a newer version, so a
takedown can leave it to that pass (`component_retention.moving_components`)."""


OPERATOR_CAUSE = "admin:"
"""What the cause of a withdrawal by an operator (`admin withdraw`) starts with."""


def raise_to_operator(tx: Transaction, component_id: str, *, reason: str, by: str) -> bool:
    """Make the withdrawal of `component_id` the operator `by`'s, and return whether it was
    another's until now. The row keeps the earlier cause and who made it
    (`1008_operator_withdrawal.sql`)."""
    row = tx.fetch_one(
        "SELECT presentation.raise_withdrawal_to_operator(%s, %s, %s) AS raised",
        (component_id, reason, by),
    )
    return row is not None and bool(row["raised"])


def removed_by_operator(tx: Transaction, component_ids: Set[str]) -> set[str]:
    """The `component_ids`, each a v2 component or a v1 card, that an operator withdrew."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_withdrawal') IS NOT NULL")
        is None
    ):
        return set()
    ids = sorted(component_ids)
    rows = tx.fetch_all(
        """
        SELECT named.id FROM unnest(%s::text[]) AS named(id)
        JOIN presentation.component_withdrawal w ON w.component_id = named.id
        WHERE starts_with(w.cause, %s)
        UNION
        SELECT m.old_id FROM presentation.v2_component_map m
        JOIN presentation.component_withdrawal w ON w.component_id = m.comp_id
        WHERE m.old_id = ANY(%s) AND m.kind = 'component' AND starts_with(w.cause, %s)
        """,
        (ids, OPERATOR_CAUSE, ids, OPERATOR_CAUSE),
    )
    return {cast(str, row["id"]) for row in rows}


def slots_removed_by_operator(tx: Transaction, share_ids: Set[str]) -> set[tuple[str, int]]:
    """The slots of the shares, by share id and number, whose own component, the one the slot maps
    to, an operator withdrew. The card such a slot shows can stand in another slot or share."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_withdrawal') IS NOT NULL")
        is None
    ):
        return set()
    rows = tx.fetch_all(
        """
        SELECT DISTINCT sl.share_id, sl.slot FROM presentation.share_slot sl
        JOIN presentation.v2_component_map m
            ON m.old_id = sl.share_id || ':' || sl.slot AND m.kind = 'slot'
        JOIN presentation.component_withdrawal w ON w.component_id = m.comp_id
        WHERE sl.share_id = ANY(%s) AND starts_with(w.cause, %s)
        """,
        (sorted(share_ids), OPERATOR_CAUSE),
    )
    return {(cast(str, row["share_id"]), cast(int, row["slot"])) for row in rows}


def hides_v1_drawing(cause: str) -> bool:
    """Whether a withdrawal of a card, or of a slot's component, closes the v1 slots showing it.

    A takedown withdraws the component for one version it drew, so a slot on another version
    keeps showing. v1 itself retires a slot's component when the slot is emptied or its share
    becomes a snapshot, and the share goes on showing what it records. Any other cause is the
    decision of an operator or owner to withdraw the component.
    """
    return not _is_takedown(cause) and cause not in {
        "legacy_slot_empty",
        "legacy_share_snapshotted",
    }


def closed_cards(tx: Transaction, card_ids: Set[str]) -> set[str]:
    """The v1 cards among `card_ids` whose component was withdrawn for a cause that closes the v1
    slots showing them (`hides_v1_drawing`)."""
    if not card_ids:
        return set()
    rows = tx.fetch_all(
        "SELECT m.old_id, w.cause FROM presentation.v2_component_map m "
        "JOIN presentation.component_withdrawal w ON w.component_id = m.comp_id "
        "WHERE m.old_id = ANY(%s) AND m.kind = 'component'",
        (sorted(card_ids),),
    )
    return {cast(str, row["old_id"]) for row in rows if hides_v1_drawing(cast(str, row["cause"]))}


def slots_given_card(tx: Transaction, component_id: str) -> list[str]:
    """The components of the v1 slots that were ever given the card `component_id` was mapped
    from."""
    rows = tx.fetch_all(
        "SELECT DISTINCT slot.comp_id FROM presentation.v2_component_map card "
        "JOIN presentation.share_slot sl ON sl.component_id = card.old_id "
        "JOIN presentation.v2_component_map slot "
        "ON slot.old_id = sl.share_id || ':' || sl.slot AND slot.kind = 'slot' "
        "WHERE card.comp_id = %s AND card.kind = 'component' ORDER BY slot.comp_id",
        (component_id,),
    )
    return [cast(str, row["comp_id"]) for row in rows]


def legacy_withdrawals(tx: Transaction, old_ids: Sequence[str]) -> tuple[str, ...]:
    """The causes of the withdrawals of the components these v1 cards and slots map to. A slot's
    old id is its share id and number, joined by a colon."""
    if (
        tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.component_withdrawal') IS NOT NULL")
        is None
    ):
        return ()
    rows = tx.fetch_all(
        "SELECT w.cause FROM presentation.v2_component_map m "
        "JOIN presentation.component_withdrawal w ON w.component_id = m.comp_id "
        "WHERE m.old_id = ANY(%s) AND m.kind IN ('component', 'slot') ORDER BY m.old_id",
        (list(old_ids),),
    )
    return tuple(cast(str, row["cause"]) for row in rows)


def legacy_stamp(
    tx: Transaction, old_id: str, *, kind: Literal["component", "share", "slot"]
) -> tuple[int, str | None, datetime | None] | None:
    """Read the v1 watermark a mapper or the first v2 edit must still match."""
    if kind == "component":
        # A v1 card has a write token but no recorded account. Share owners
        # can reference cards created by anyone.
        row = tx.fetch_one(
            "SELECT max(revision) AS revision, NULL AS owner, NULL AS deleted_at "
            "FROM presentation.component_revision WHERE component_id = %s",
            (old_id,),
        )
    else:
        row = tx.fetch_one(
            """
            SELECT (SELECT max(r.revision) FROM presentation.share_revision r
                    WHERE r.share_id = s.id) AS revision, s.owner, s.deleted_at
            FROM presentation.share s WHERE s.id = %s
            """,
            (old_id.split(":", 1)[0],),
        )
    if row is None or row["revision"] is None:
        return None
    return cast(
        tuple[int, str | None, datetime | None], (row["revision"], row["owner"], row["deleted_at"])
    )
