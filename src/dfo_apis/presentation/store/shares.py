"""Share records, the frames each slot served and each live slot's newest-data check.

Revision rows are append-only, and a slot a later revision leaves empty keeps its number, so its URL
survives. A `card` share fills at most one slot per revision (a trigger makes it a `canvas` share
otherwise). A snapshot share's slots keep their frames for good.

A slot's check is written only while the stored check is on the frame the caller read, so concurrent
passes cannot overwrite each other. `served_frame` records an entry only when it differs from the
slot's newest, under the share row lock, so entries are dated in commit order. A write that cannot
record its entries commits nothing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, cast

from dfo_apis.presentation.store.ids import mint_share_id
from dfo_apis.presentation.store.store_errors import (
    GeneratedIdCollision,
    PresentationStoreUnavailable,
    is_unique_violation,
    violated_constraint,
)
from dfo_apis.presentation.store.v2_components import (
    guard_legacy_write,
    hidden_legacy_share,
    legacy_withdrawals,
    record_legacy_share_withdrawal,
    record_legacy_snapshot_slots,
    removed_by_operator,
    share_code_taken,
    slots_removed_by_operator,
)
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import EditConflict, FrameRef
from dfo_data_tools.platform.telemetry.job_output import key_digest

__all__ = [
    "MAX_SHARE_CARDS",
    "MAX_SHARE_PAYLOAD_BYTES",
    "MINT_ATTEMPTS",
    "CardRevision",
    "Freshness",
    "HeldCard",
    "LiveShareFrame",
    "LiveShareStore",
    "PriorShareCreate",
    "Renderings",
    "ServedFrame",
    "ServedPage",
    "ServedPosition",
    "ShareCard",
    "ShareIdTaken",
    "ShareKind",
    "ShareMode",
    "ShareNotFound",
    "ShareRecord",
    "ShareSlot",
    "ShareStore",
    "ShareWriteTokenInUse",
    "SlotCards",
    "SlotCheck",
    "SlotStanding",
    "card_versions",
    "frame_references",
    "live_share_frames",
    "payload_refusal",
    "slot_cards",
    "slot_versions",
]

type ShareKind = Literal["card", "canvas", "search", "conversation"]
type ShareMode = Literal["live", "snapshot"]
type Freshness = Literal["current", "stale", "pending", "ended"]
"""`ended` is never stored: it is a live slot that nothing updates any more."""
type SlotStanding = Literal["newest", "earlier"]
type CardRevision = tuple[str, int | None]
"""A component id and one of its revisions, or `None` for every revision."""
type Renderings = Mapping[tuple[str, int], Mapping[str, object] | None]
"""The rendering each card revision recorded. A card revision absent from it records none."""

# Ids are random over 62**8, so five collisions in a row mean a broken minter.
MINT_ATTEMPTS = 5

_SHARE_COLUMNS = "id, kind, mode, title, write_token_sha256, owner, payload, created_at"

_SHARE_WRITE_TOKEN_INDEX = "share_write_token_sha256_key"

MAX_SHARE_CARDS = 24

MAX_SHARE_PAYLOAD_BYTES = 10 * 1024 * 1024
"""The website's limit (10 MiB), counted as compact UTF-8 JSON with numbers at their stored length.
"""

# The string alternative keeps number-like text inside a string from matching.
_STRING_OR_EXPONENT = re.compile(
    r'"[^"\\]*+(?:\\.[^"\\]*+)*+"|[0-9](?:\.([0-9]++))?+e([+-][0-9]++)'
)


def _written_out(text: str) -> int:
    """The characters `jsonb` adds to `text`, since it writes every number without an exponent."""
    gained = 0
    for match in _STRING_OR_EXPONENT.finditer(text):
        if match[2] is None:
            continue
        fraction, exponent = len(match[1] or ""), int(match[2])
        if exponent < 0:
            length = len("0.") + fraction - exponent
        else:
            left = max(0, fraction - exponent)
            length = 1 + exponent + (len(".") + left if left else 0)
        gained += length - len(match[0])
    return gained


def payload_refusal(payload: object) -> str | None:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    size = len(text.encode()) + _written_out(text)
    if size <= MAX_SHARE_PAYLOAD_BYTES:
        return None
    return f"the payload is {size} bytes, over the {MAX_SHARE_PAYLOAD_BYTES}-byte bound"


class ShareNotFound(Exception):
    """No share exists at this id, or it was taken down. Maps to `not_found`."""

    def __init__(self, share_id: str) -> None:
        self.share_id = share_id
        super().__init__(f"no share exists at id {share_id!r}")


class ShareWriteTokenInUse(Exception):
    """A create's write token digest already belongs to another share."""

    def __init__(self) -> None:
        super().__init__("another share holds this write token")


class ShareIdTaken(Exception):
    """The id a create was given identifies a share already."""

    def __init__(self, share_id: str) -> None:
        self.share_id = share_id
        super().__init__(f"share id {share_id!r} already holds another share")


@dataclass(frozen=True)
class ShareCard:
    """`frame` is `None` for a note, and for an imported slot whose export named no frame."""

    component_id: str
    revision: int
    frame: FrameRef | None


@dataclass(frozen=True)
class HeldCard:
    slot: int
    card: CardRevision
    recorded: Set[VersionReference] = frozenset()
    title: str | None = None


@dataclass(frozen=True)
class SlotCards:
    held: Sequence[HeldCard] = ()
    removed: Set[int] = frozenset()


@dataclass(frozen=True)
class ShareSlot:
    slot: int
    card: ShareCard | None


@dataclass(frozen=True)
class ShareRecord:
    """`write_token_sha256` is `None` for a share that no token can change."""

    id: str
    kind: ShareKind
    mode: ShareMode
    title: str | None
    write_token_sha256: bytes | None
    owner: str | None
    payload: object
    created_at: datetime
    revision: int
    revised_at: datetime
    slots: tuple[ShareSlot, ...]


@dataclass(frozen=True)
class PriorShareCreate:
    """The share a write token digest names, taken down or not."""

    share_id: str
    create_request_sha256: bytes | None


@dataclass(frozen=True)
class SlotCheck:
    """`checked_at` is `None` while the slot's first check runs."""

    frame: FrameRef
    freshness: Freshness
    checked_at: datetime | None
    next_check_at: datetime


@dataclass(frozen=True)
class ServedFrame:
    """For a slot left with no card, every field about the card is `None`."""

    slot: int
    component_id: str | None
    revision: int | None
    frame: FrameRef | None
    rendering: Mapping[str, object] | None
    first_served_at: datetime


@dataclass(frozen=True)
class ServedPosition:
    """Newest first by `first_served_at`, then `id` to order entries recorded at one instant."""

    first_served_at: datetime
    id: int


@dataclass(frozen=True)
class ServedPage:
    entries: tuple[ServedFrame, ...]
    next: ServedPosition | None


class ShareStore(Protocol):
    def create_share(
        self,
        *,
        kind: ShareKind,
        mode: ShareMode,
        title: str | None,
        write_token_sha256: bytes | None,
        cards: Sequence[ShareCard],
        renderings: Renderings,
        payload: object = None,
        create_request_sha256: bytes | None = None,
        share_id: str | None = None,
    ) -> ShareRecord:
        """Store a new share at revision 1, one slot per card, and record what each slot shows.

        Raises:
            ShareWriteTokenInUse: Another share has `write_token_sha256`, even one taken down.
            ShareIdTaken: The given `share_id` is taken; mint again.
            GeneratedIdCollision: Every minted id was taken.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def mint_share_id(self) -> str: ...

    def prior_create(self, *, write_token_sha256: bytes) -> PriorShareCreate | None: ...

    def read_share(self, *, share_id: str) -> ShareRecord:
        """Raises `ShareNotFound` when no share exists at `share_id` or it was taken down."""
        ...

    def delete_share(self, *, share_id: str) -> None:
        """Take a share down. Raises `ShareNotFound` when it does not exist or is down already."""
        ...

    def snapshot_share(
        self,
        *,
        share_id: str,
        revision: int,
        frames: Mapping[int, FrameRef],
        renderings: Renderings,
    ) -> ShareRecord:
        """Turn a live share at `revision` into a snapshot of `frames`. A snapshot is returned as
        is.

        Raises:
            ShareNotFound: No share exists at `share_id`, or it was taken down.
            EditConflict: The share's latest revision is not `revision`.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def slot_withdrawals(self, *, share_id: str, slot: int, card: ShareCard) -> tuple[str, ...]:
        """The causes for which the v2 components of `card` or `slot` were withdrawn."""
        ...

    def slot_check(self, *, share_id: str, slot: int, card: ShareCard) -> SlotCheck | None: ...

    def set_slot_check(
        self,
        *,
        share_id: str,
        slot: int,
        card: ShareCard,
        check: SlotCheck,
        read: FrameRef | None,
    ) -> bool:
        """Store `check` while the stored check is on `read` (none stored when `None`). Returns
        whether it did.
        """
        ...

    def switch_slot_check(
        self,
        *,
        share_id: str,
        slot: int,
        card: ShareCard,
        read: FrameRef | None,
        check: SlotCheck,
        rendering: Mapping[str, object] | None,
    ) -> bool:
        """`set_slot_check` plus a `served_frame` entry, in one transaction under the share row
        lock.

        Also requires a live share that is not taken down, whose latest revision shows `card` in
        `slot`. Returns whether it wrote.
        """
        ...

    def record_served(
        self,
        *,
        share_id: str,
        revision: int,
        slot: int,
        card: ShareCard,
        frame: FrameRef,
        rendering: Mapping[str, object] | None,
    ) -> None:
        """Record that the slot shows `frame`, unless its newest entry does or `revision` is not
        latest.
        """
        ...

    def slot_served(
        self, *, share_id: str, slot: int, card: ShareCard, frame: FrameRef
    ) -> SlotStanding | None:
        """`newest`, `earlier`, or `None` when the slot's timeline has no entry for `card` on
        `frame`.
        """
        ...

    def card_versions(
        self, cards: Sequence[CardRevision]
    ) -> dict[CardRevision, set[VersionReference]]: ...

    def removed_components(self, component_ids: Set[str]) -> set[str]:
        """The `component_ids` an operator withdrew."""
        ...

    def slot_cards(self, *, share_id: str) -> SlotCards:
        """The cards the share's slots were given at every revision."""
        ...

    def slot_versions(self, slots: Set[int], *, share_id: str) -> dict[int, set[VersionReference]]:
        """The versions each of `slots` has shown since the share was made."""
        ...

    def served_frames(
        self, *, share_id: str, limit: int, before: ServedPosition | None = None
    ) -> ServedPage:
        """Raises `ShareNotFound` when no share exists at `share_id` or it was taken down."""
        ...


class LiveShareStore:
    def __init__(self, *, store: DatasetStore, mint_id: Callable[[], str] = mint_share_id) -> None:
        self._store = store
        self._mint_id = mint_id

    def create_share(
        self,
        *,
        kind: ShareKind,
        mode: ShareMode,
        title: str | None,
        write_token_sha256: bytes | None,
        cards: Sequence[ShareCard],
        renderings: Renderings,
        payload: object = None,
        create_request_sha256: bytes | None = None,
        share_id: str | None = None,
    ) -> ShareRecord:
        def write(tx: Transaction) -> ShareRecord:
            inserted = self._insert_share(
                tx,
                kind=kind,
                mode=mode,
                title=title,
                write_token_sha256=write_token_sha256,
                create_request_sha256=create_request_sha256,
                payload=payload,
                share_id=share_id,
            )
            slots = tuple(ShareSlot(slot=n, card=card) for n, card in enumerate(cards, start=1))
            at = _insert_revision(tx, share_id=inserted, revision=1, slots=slots)
            _record_revision(
                tx, share_id=inserted, mode=mode, slots=slots, renderings=renderings, at=at
            )
            return _read(tx, share_id=inserted, for_update=False)

        return self._in_transaction("creating a share", write)

    def mint_share_id(self) -> str:
        return self._mint_id()

    def prior_create(self, *, write_token_sha256: bytes) -> PriorShareCreate | None:
        def read(tx: Transaction) -> PriorShareCreate | None:
            row = tx.fetch_one(
                "SELECT id, create_request_sha256 FROM presentation.share "
                "WHERE write_token_sha256 = %s",
                (write_token_sha256,),
            )
            if row is None:
                return None
            digest = row["create_request_sha256"]
            return PriorShareCreate(
                share_id=cast(str, row["id"]),
                create_request_sha256=(
                    bytes(cast("bytes | memoryview", digest)) if digest is not None else None
                ),
            )

        return self._in_transaction("reading the share by write token digest", read)

    def read_share(self, *, share_id: str) -> ShareRecord:
        return self._in_transaction(
            f"reading share {key_digest('share', share_id)}",
            lambda tx: _read(tx, share_id=share_id, for_update=False),
        )

    def delete_share(self, *, share_id: str) -> None:
        def write(tx: Transaction) -> None:
            guard_legacy_write(tx, share_id, deletes=True)
            row = tx.fetch_one(
                "UPDATE presentation.share SET deleted_at = now() "
                "WHERE id = %s AND deleted_at IS NULL RETURNING id",
                (share_id,),
            )
            if row is None:
                raise ShareNotFound(share_id)
            record_legacy_share_withdrawal(tx, share_id)

        self._in_transaction(f"deleting share {key_digest('share', share_id)}", write)

    def snapshot_share(
        self,
        *,
        share_id: str,
        revision: int,
        frames: Mapping[int, FrameRef],
        renderings: Renderings,
    ) -> ShareRecord:
        def write(tx: Transaction) -> ShareRecord:
            guard_legacy_write(tx, share_id)
            current = _read(tx, share_id=share_id, for_update=True)
            if current.mode == "snapshot":
                record_legacy_snapshot_slots(tx, share_id)
                return current
            if current.revision != revision:
                raise EditConflict(
                    f"share {share_id!r} moved to revision {current.revision} while it was "
                    f"turned into a snapshot at revision {revision}; retry"
                )
            slots = tuple(
                ShareSlot(
                    slot=slot.slot,
                    card=(
                        ShareCard(
                            component_id=slot.card.component_id,
                            revision=slot.card.revision,
                            frame=frames.get(slot.slot, slot.card.frame),
                        )
                        if slot.card is not None
                        else None
                    ),
                )
                for slot in current.slots
            )
            at = _insert_revision(tx, share_id=share_id, revision=revision + 1, slots=slots)
            _record_revision(
                tx, share_id=share_id, mode="snapshot", slots=slots, renderings=renderings, at=at
            )
            tx.execute("UPDATE presentation.share SET mode = 'snapshot' WHERE id = %s", (share_id,))
            record_legacy_snapshot_slots(tx, share_id)
            return _read(tx, share_id=share_id, for_update=False)

        return self._in_transaction(
            f"turning share {key_digest('share', share_id)} into a snapshot", write
        )

    def card_versions(
        self, cards: Sequence[CardRevision]
    ) -> dict[CardRevision, set[VersionReference]]:
        return self._in_transaction(
            "reading the versions of a share's cards", lambda tx: card_versions(tx, cards)
        )

    def removed_components(self, component_ids: Set[str]) -> set[str]:
        return self._in_transaction(
            "reading which of a share's cards an operator withdrew",
            lambda tx: removed_by_operator(tx, component_ids),
        )

    def slot_cards(self, *, share_id: str) -> SlotCards:
        return self._in_transaction(
            f"reading the cards the slots of share {share_id!r} were given",
            lambda tx: slot_cards(tx, {share_id})[share_id],
        )

    def slot_versions(self, slots: Set[int], *, share_id: str) -> dict[int, set[VersionReference]]:
        return self._in_transaction(
            f"reading the versions the slots of share {share_id!r} have shown",
            lambda tx: slot_versions(tx, {share_id: slots})[share_id],
        )

    def slot_withdrawals(self, *, share_id: str, slot: int, card: ShareCard) -> tuple[str, ...]:
        return self._in_transaction(
            f"reading the withdrawals of slot {slot} of share {key_digest('share', share_id)}",
            lambda tx: legacy_withdrawals(tx, [card.component_id, f"{share_id}:{slot}"]),
        )

    def slot_check(self, *, share_id: str, slot: int, card: ShareCard) -> SlotCheck | None:
        return self._in_transaction(
            f"reading slot {slot} of share {key_digest('share', share_id)}",
            lambda tx: _slot_check(tx, share_id=share_id, slot=slot, card=card),
        )

    def set_slot_check(
        self,
        *,
        share_id: str,
        slot: int,
        card: ShareCard,
        check: SlotCheck,
        read: FrameRef | None,
    ) -> bool:
        return self._in_transaction(
            f"writing the check of slot {slot} of share {key_digest('share', share_id)}",
            lambda tx: _set_check(
                tx, share_id=share_id, slot=slot, card=card, check=check, read=read
            ),
        )

    def switch_slot_check(
        self,
        *,
        share_id: str,
        slot: int,
        card: ShareCard,
        read: FrameRef | None,
        check: SlotCheck,
        rendering: Mapping[str, object] | None,
    ) -> bool:
        def write(tx: Transaction) -> bool:
            share = tx.fetch_one(
                "SELECT mode, deleted_at FROM presentation.share WHERE id = %s FOR NO KEY UPDATE",
                (share_id,),
            )
            if share is None or share["mode"] != "live" or share["deleted_at"] is not None:
                return False
            shown = tx.fetch_one(
                "SELECT component_id, component_revision FROM presentation.share_slot "
                "WHERE share_id = %s AND slot = %s AND revision = (SELECT max(revision) "
                "FROM presentation.share_revision WHERE share_id = %s)",
                (share_id, slot, share_id),
            )
            if shown is None or (shown["component_id"], shown["component_revision"]) != (
                card.component_id,
                card.revision,
            ):
                return False
            if not _set_check(tx, share_id=share_id, slot=slot, card=card, check=check, read=read):
                return False
            frame = check.frame
            _record_shown(
                tx,
                share_id=share_id,
                slot=slot,
                shown=(card.component_id, card.revision, frame.spec_id, frame.content_version),
                rendering=rendering,
                at=None,
            )
            return True

        return self._in_transaction(
            f"switching slot {slot} of share {key_digest('share', share_id)}", write
        )

    def record_served(
        self,
        *,
        share_id: str,
        revision: int,
        slot: int,
        card: ShareCard,
        frame: FrameRef,
        rendering: Mapping[str, object] | None,
    ) -> None:
        shown = (card.component_id, card.revision, frame.spec_id, frame.content_version)

        def write(tx: Transaction) -> None:
            newest = tx.fetch_one(
                "SELECT component_id, component_revision, frame_spec_id, frame_content_version "
                "FROM presentation.served_frame WHERE share_id = %s AND slot = %s "
                "ORDER BY first_served_at DESC, id DESC LIMIT 1",
                (share_id, slot),
            )
            if newest is not None and tuple(newest[name] for name in _SHOWN_COLUMNS) == shown:
                return
            tx.execute(
                "SELECT 1 FROM presentation.share WHERE id = %s FOR NO KEY UPDATE",
                (share_id,),
            )
            latest = tx.fetch_one(
                "SELECT revision, created_at FROM presentation.share_revision "
                "WHERE share_id = %s ORDER BY revision DESC LIMIT 1",
                (share_id,),
            )
            if latest is None or latest["revision"] != revision:
                return
            _record_shown(
                tx, share_id=share_id, slot=slot, shown=shown, rendering=rendering, at=None
            )

        self._in_transaction(
            f"recording a frame share {key_digest('share', share_id)} served", write
        )

    def slot_served(
        self, *, share_id: str, slot: int, card: ShareCard, frame: FrameRef
    ) -> SlotStanding | None:
        def read(tx: Transaction) -> SlotStanding | None:
            row = tx.fetch_one(
                "SELECT f.id = (SELECT n.id FROM presentation.served_frame n "
                "WHERE n.share_id = %s AND n.slot = %s "
                "ORDER BY n.first_served_at DESC, n.id DESC LIMIT 1) AS newest "
                "FROM presentation.served_frame f WHERE f.share_id = %s AND f.slot = %s "
                "AND f.component_id = %s AND f.component_revision = %s AND f.frame_spec_id = %s "
                "AND f.frame_content_version = %s ORDER BY f.first_served_at DESC, f.id DESC "
                "LIMIT 1",
                (
                    share_id,
                    slot,
                    share_id,
                    slot,
                    card.component_id,
                    card.revision,
                    frame.spec_id,
                    frame.content_version,
                ),
            )
            if row is None:
                return None
            return "newest" if row["newest"] else "earlier"

        return self._in_transaction(
            f"reading what share {key_digest('share', share_id)} slot {slot} served", read
        )

    def snapshot_times(self, share: ShareRecord) -> dict[int, datetime]:
        if share.mode != "snapshot" or not share.slots:
            return {}

        def read(tx: Transaction) -> dict[int, datetime]:
            rows = tx.fetch_all(
                "SELECT s.slot, served.first_served_at FROM presentation.share_slot s "
                "CROSS JOIN LATERAL ("
                "SELECT first_served_at FROM presentation.served_frame f "
                "WHERE f.share_id = s.share_id AND f.slot = s.slot "
                "AND f.frame_spec_id = s.frame_spec_id "
                "AND f.frame_content_version = s.frame_content_version "
                "ORDER BY f.first_served_at DESC, f.id DESC LIMIT 1"
                ") served WHERE s.share_id = %s AND s.revision = %s "
                "AND s.frame_spec_id IS NOT NULL",
                (share.id, share.revision),
            )
            return {cast(int, row["slot"]): cast(datetime, row["first_served_at"]) for row in rows}

        return self._in_transaction("reading snapshot slot times", read)

    def served_frames(
        self, *, share_id: str, limit: int, before: ServedPosition | None = None
    ) -> ServedPage:
        def read(tx: Transaction) -> ServedPage:
            _read(tx, share_id=share_id, for_update=False)
            if before is None:
                rows = tx.fetch_all(
                    f"{_SERVED_SELECT} ORDER BY first_served_at DESC, id DESC LIMIT %s",
                    (share_id, limit + 1),
                )
            else:
                rows = tx.fetch_all(
                    f"{_SERVED_SELECT} AND (first_served_at, id) < (%s, %s) "
                    "ORDER BY first_served_at DESC, id DESC LIMIT %s",
                    (share_id, before.first_served_at, before.id, limit + 1),
                )
            page = rows[:limit]
            last = page[-1] if len(rows) > limit else None
            return ServedPage(
                entries=tuple(_served(row) for row in page),
                next=(
                    ServedPosition(
                        first_served_at=cast(datetime, last["first_served_at"]),
                        id=cast(int, last["id"]),
                    )
                    if last is not None
                    else None
                ),
            )

        return self._in_transaction(
            f"reading what share {key_digest('share', share_id)} served", read
        )

    def _insert_share(
        self,
        tx: Transaction,
        *,
        kind: ShareKind,
        mode: ShareMode,
        title: str | None,
        write_token_sha256: bytes | None,
        create_request_sha256: bytes | None,
        payload: object,
        share_id: str | None,
    ) -> str:
        """A token index violation raises only after the transaction holding that digest has ended."""
        for _ in range(1 if share_id is not None else MINT_ATTEMPTS):
            candidate = share_id if share_id is not None else self._mint_id()
            if share_code_taken(tx, candidate):
                continue
            in_use = False
            try:
                row = tx.fetch_one(
                    "INSERT INTO presentation.share (id, kind, mode, title, write_token_sha256, "
                    "create_request_sha256, payload) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (id) DO NOTHING RETURNING id",
                    (
                        candidate,
                        kind,
                        mode,
                        title,
                        write_token_sha256,
                        create_request_sha256,
                        _json_param(payload),
                    ),
                )
            except Exception as exc:
                if not (
                    is_unique_violation(exc)
                    and violated_constraint(exc) == _SHARE_WRITE_TOKEN_INDEX
                ):
                    raise
                in_use = True
            if in_use:
                raise ShareWriteTokenInUse
            if row is not None:
                return candidate
        if share_id is not None:
            raise ShareIdTaken(share_id)
        raise GeneratedIdCollision(subject_kind="share")

    def _in_transaction[T](self, action: str, work: Callable[[Transaction], T]) -> T:
        """Domain errors pass through. Any other failure becomes `PresentationStoreUnavailable`,
        raised after leaving `except` so driver context stays off it.
        """
        failure: PresentationStoreUnavailable | None = None
        result: T | None = None
        try:
            with self._store.transaction() as tx:
                result = work(tx)
        except (
            ShareNotFound,
            ShareIdTaken,
            ShareWriteTokenInUse,
            EditConflict,
            GeneratedIdCollision,
        ):
            raise
        except Exception as exc:
            failure = PresentationStoreUnavailable.from_driver_failure(f"{action} failed", exc)
        if failure is not None:
            raise failure
        return cast("T", result)


def card_versions(
    tx: Transaction, cards: Sequence[CardRevision]
) -> dict[CardRevision, set[VersionReference]]:
    """The versions each component revision drew. A revision with none is left out."""
    if not cards:
        return {}
    ids, revisions = [card[0] for card in cards], [card[1] for card in cards]
    rows = tx.fetch_all(
        "SELECT card.id, card.revision, "
        "r.stored_intent -> 'frame_ref' ->> 'spec_id' AS dataset, "
        "r.stored_intent -> 'frame_ref' ->> 'content_version' AS version "
        "FROM unnest(%s::text[], %s::int[]) AS card(id, revision) "
        "JOIN presentation.component_revision r ON r.component_id = card.id "
        "AND (card.revision IS NULL OR r.revision = card.revision)",
        (ids, revisions),
    )
    if tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL"):
        rows += tx.fetch_all(
            "SELECT card.id, card.revision, NULL AS dataset, v.version_id AS version "
            "FROM unnest(%s::text[], %s::int[]) AS card(id, revision) "
            "JOIN presentation.v2_component_version v ON v.comp_id = card.id "
            "AND (card.revision IS NULL OR v.revision = card.revision)",
            (ids, revisions),
        )
    drawn: dict[CardRevision, set[VersionReference]] = {}
    for row in rows:
        version, dataset = cast("str | None", row["version"]), cast("str | None", row["dataset"])
        if version is None:
            continue
        named = drawn.setdefault((cast(str, row["id"]), cast("int | None", row["revision"])), set())
        # A v1 version is a reference only beside its dataset.
        named.add(version)
        if dataset is not None:
            named.add((dataset, version))
    return drawn


def frame_references(dataset: object, version: object) -> set[VersionReference]:
    if not isinstance(dataset, str) or not isinstance(version, str):
        return set()
    return {version, (dataset, version)}


def slot_cards(tx: Transaction, share_ids: Set[str]) -> dict[str, SlotCards]:
    rows = tx.fetch_all(
        "SELECT DISTINCT share_id, slot, component_id, component_revision, "
        "frame_spec_id AS dataset, "
        "frame_content_version AS version, (SELECT r.stored_intent ->> 'title' "
        "FROM presentation.component_revision r WHERE r.component_id = share_slot.component_id "
        "AND r.revision = share_slot.component_revision) AS title FROM presentation.share_slot "
        "WHERE share_id = ANY(%s) AND component_id IS NOT NULL",
        (sorted(share_ids),),
    )
    held: dict[str, list[HeldCard]] = {share_id: [] for share_id in share_ids}
    for row in rows:
        held[cast(str, row["share_id"])].append(
            HeldCard(
                slot=cast(int, row["slot"]),
                card=(cast(str, row["component_id"]), cast(int, row["component_revision"])),
                recorded=frame_references(row["dataset"], row["version"]),
                title=cast("str | None", row["title"]),
            )
        )
    removed: dict[str, set[int]] = {share_id: set() for share_id in share_ids}
    for share_id, slot in slots_removed_by_operator(tx, share_ids):
        removed[share_id].add(slot)
    return {each: SlotCards(held=held[each], removed=removed[each]) for each in share_ids}


def slot_versions(
    tx: Transaction, slots: Mapping[str, Set[int]]
) -> dict[str, dict[int, set[VersionReference]]]:
    places = sorted((share_id, slot) for share_id, numbers in slots.items() for slot in numbers)
    rows = tx.fetch_all(
        "WITH place AS (SELECT * FROM unnest(%s::text[], %s::int[]) AS place(share_id, slot)) "
        "SELECT share_id, slot, frame_spec_id AS dataset, frame_content_version AS version "
        "FROM presentation.served_frame JOIN place USING (share_id, slot) "
        "UNION SELECT share_id, slot, frame_spec_id, frame_content_version "
        "FROM presentation.share_slot JOIN place USING (share_id, slot)",
        ([share_id for share_id, _ in places], [slot for _, slot in places]),
    )
    shown: dict[str, dict[int, set[VersionReference]]] = {share_id: {} for share_id in slots}
    for row in rows:
        shown[cast(str, row["share_id"])].setdefault(cast(int, row["slot"]), set()).update(
            frame_references(row["dataset"], row["version"])
        )
    return shown


@dataclass(frozen=True)
class LiveShareFrame:
    """`checked` is `None` before the slot's first read claims a check."""

    share_id: str
    revision: int
    slot: int
    component_id: str
    component_revision: int
    spec_id: str
    content_version: str
    checked: FrameRef | None = None


# The left joins keep a share with no such slot as a row of NULLs, so paging by the last share id
# read stays correct.
_LIVE_SHARE_FRAMES_SELECT = (
    "SELECT s.id, r.revision, sl.slot, sl.component_id, sl.component_revision, "
    "sl.frame_spec_id, sl.frame_content_version, c.frame_spec_id AS check_spec_id, "
    "c.frame_content_version AS check_content_version FROM (SELECT id FROM presentation.share "
    "WHERE mode = 'live' AND deleted_at IS NULL AND id > %s ORDER BY id LIMIT %s) AS s "
    "LEFT JOIN LATERAL (SELECT max(revision) AS revision FROM presentation.share_revision "
    "WHERE share_id = s.id) AS r ON true LEFT JOIN presentation.share_slot sl "
    "ON sl.share_id = s.id AND sl.revision = r.revision AND sl.frame_spec_id IS NOT NULL "
    "LEFT JOIN presentation.share_slot_check c ON c.share_id = sl.share_id "
    "AND c.slot = sl.slot AND c.component_id = sl.component_id "
    "AND c.component_revision = sl.component_revision ORDER BY s.id, sl.slot"
)


def live_share_frames(tx: Transaction, *, page_size: int = 500) -> Iterator[LiveShareFrame]:
    """The slots of each live share's latest revision that name a frame, in share and slot order.

    Open `tx` at REPEATABLE READ to read every page from one snapshot.
    """
    after = ""
    while True:
        rows = tx.fetch_all(_LIVE_SHARE_FRAMES_SELECT, (after, page_size))
        for row in rows:
            if row["frame_spec_id"] is None:
                continue
            yield LiveShareFrame(
                share_id=cast(str, row["id"]),
                revision=cast(int, row["revision"]),
                slot=cast(int, row["slot"]),
                component_id=cast(str, row["component_id"]),
                component_revision=cast(int, row["component_revision"]),
                spec_id=cast(str, row["frame_spec_id"]),
                content_version=cast(str, row["frame_content_version"]),
                checked=(
                    None
                    if row["check_spec_id"] is None
                    else FrameRef(
                        spec_id=cast(str, row["check_spec_id"]),
                        content_version=cast(str, row["check_content_version"]),
                    )
                ),
            )
        shares = {cast(str, row["id"]) for row in rows}
        if len(shares) < page_size:
            return
        after = cast(str, rows[-1]["id"])


def _json_param(value: object) -> str | None:
    """The driver binds a bare list as an array, so JSON is passed as text."""
    return json.dumps(value) if value is not None else None


def _insert_revision(
    tx: Transaction,
    *,
    share_id: str,
    revision: int,
    slots: Sequence[ShareSlot],
) -> datetime:
    """`created_at` is `clock_timestamp()`, read after any row lock wait, where `now()` would be the
    transaction's start.
    """
    row = tx.fetch_one(
        "INSERT INTO presentation.share_revision (share_id, revision, created_at) "
        "VALUES (%s, %s, clock_timestamp()) RETURNING created_at",
        (share_id, revision),
    )
    assert row is not None
    for slot in slots:
        card = slot.card
        frame = card.frame if card is not None else None
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                share_id,
                revision,
                slot.slot,
                card.component_id if card is not None else None,
                card.revision if card is not None else None,
                frame.spec_id if frame is not None else None,
                frame.content_version if frame is not None else None,
            ),
        )
    return cast(datetime, row["created_at"])


def _read(tx: Transaction, *, share_id: str, for_update: bool) -> ShareRecord:
    """`for_update` locks the share row, so concurrent writes make consecutive revisions."""
    share = tx.fetch_one(
        f"SELECT {_SHARE_COLUMNS} FROM presentation.share "
        "WHERE id = %s AND deleted_at IS NULL" + (" FOR UPDATE" if for_update else ""),
        (share_id,),
    )
    if share is None or hidden_legacy_share(tx, share_id):
        raise ShareNotFound(share_id)
    revision = tx.fetch_one(
        "SELECT revision, created_at FROM presentation.share_revision "
        "WHERE share_id = %s ORDER BY revision DESC LIMIT 1",
        (share_id,),
    )
    if revision is None:
        raise PresentationStoreUnavailable(f"share {key_digest('share', share_id)} has no revision")
    number = cast(int, revision["revision"])
    slot_rows = tx.fetch_all(
        "SELECT slot, component_id, component_revision, frame_spec_id, frame_content_version "
        "FROM presentation.share_slot WHERE share_id = %s AND revision = %s ORDER BY slot",
        (share_id, number),
    )
    digest = share["write_token_sha256"]
    return ShareRecord(
        id=cast(str, share["id"]),
        kind=cast("ShareKind", share["kind"]),
        mode=cast("ShareMode", share["mode"]),
        title=cast("str | None", share["title"]),
        write_token_sha256=(
            bytes(cast("bytes | memoryview", digest)) if digest is not None else None
        ),
        owner=cast("str | None", share["owner"]),
        payload=share["payload"],
        created_at=cast(datetime, share["created_at"]),
        revision=number,
        revised_at=cast(datetime, revision["created_at"]),
        slots=tuple(_slot(row) for row in slot_rows),
    )


def _slot_check(tx: Transaction, *, share_id: str, slot: int, card: ShareCard) -> SlotCheck | None:
    row = tx.fetch_one(
        "SELECT frame_spec_id, frame_content_version, freshness, checked_at, "
        "next_check_at FROM presentation.share_slot_check WHERE share_id = %s AND slot = %s "
        "AND component_id = %s AND component_revision = %s",
        (share_id, slot, card.component_id, card.revision),
    )
    if row is None:
        return None
    return SlotCheck(
        frame=FrameRef(
            spec_id=cast(str, row["frame_spec_id"]),
            content_version=cast(str, row["frame_content_version"]),
        ),
        freshness=cast("Freshness", row["freshness"]),
        checked_at=cast("datetime | None", row["checked_at"]),
        next_check_at=cast(datetime, row["next_check_at"]),
    )


def _set_check(
    tx: Transaction,
    *,
    share_id: str,
    slot: int,
    card: ShareCard,
    check: SlotCheck,
    read: FrameRef | None,
) -> bool:
    values = (
        check.frame.spec_id,
        check.frame.content_version,
        check.freshness,
        check.checked_at,
        check.next_check_at,
    )
    if read is None:
        row = tx.fetch_one(
            "INSERT INTO presentation.share_slot_check (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version, freshness, "
            "checked_at, next_check_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (share_id, slot, component_id, component_revision) DO NOTHING "
            "RETURNING slot",
            (share_id, slot, card.component_id, card.revision, *values),
        )
    else:
        row = tx.fetch_one(
            "UPDATE presentation.share_slot_check SET frame_spec_id = %s, "
            "frame_content_version = %s, freshness = %s, checked_at = %s, next_check_at = %s "
            "WHERE share_id = %s AND slot = %s AND component_id = %s AND component_revision = %s "
            "AND frame_spec_id = %s AND frame_content_version = %s RETURNING slot",
            (
                *values,
                share_id,
                slot,
                card.component_id,
                card.revision,
                read.spec_id,
                read.content_version,
            ),
        )
    return row is not None


def _record_revision(
    tx: Transaction,
    *,
    share_id: str,
    mode: ShareMode,
    slots: Sequence[ShareSlot],
    renderings: Renderings,
    at: datetime,
) -> None:
    """The caller has the share row lock, or inserted the row."""
    for slot in slots:
        card = slot.card
        if card is None or card.frame is None:
            _record_shown(
                tx, share_id=share_id, slot=slot.slot, shown=_NO_CARD, rendering=None, at=at
            )
            continue
        check = (
            _slot_check(tx, share_id=share_id, slot=slot.slot, card=card)
            if mode == "live"
            else None
        )
        frame = check.frame if check is not None else card.frame
        _record_shown(
            tx,
            share_id=share_id,
            slot=slot.slot,
            shown=(card.component_id, card.revision, frame.spec_id, frame.content_version),
            rendering=renderings.get((card.component_id, card.revision)),
            at=at,
        )


def _record_shown(
    tx: Transaction,
    *,
    share_id: str,
    slot: int,
    shown: tuple[str | None, int | None, str | None, str | None],
    rendering: Mapping[str, object] | None,
    at: datetime | None,
) -> None:
    """Record `shown` unless the slot's newest entry already shows it. `at=None` is the clock time.

    The caller has the share row lock, which serialises the check and the insert.
    """
    tx.execute(
        "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
        "component_revision, frame_spec_id, frame_content_version, rendering, first_served_at) "
        "SELECT %s, %s, %s::text, %s::int, %s::text, %s::text, %s::jsonb, "
        "COALESCE(%s::timestamptz, clock_timestamp()) "
        "WHERE NOT EXISTS (SELECT 1 FROM (SELECT component_id, component_revision, "
        "frame_spec_id, frame_content_version FROM presentation.served_frame "
        "WHERE share_id = %s AND slot = %s ORDER BY first_served_at DESC, id DESC LIMIT 1) "
        "AS newest WHERE (newest.component_id, newest.component_revision, newest.frame_spec_id, "
        "newest.frame_content_version) IS NOT DISTINCT FROM (%s::text, %s::int, %s::text, "
        "%s::text))",
        (share_id, slot, *shown, _json_param(rendering), at, share_id, slot, *shown),
    )


_NO_CARD: tuple[None, None, None, None] = (None, None, None, None)

_SERVED_SELECT = (
    "SELECT id, slot, component_id, component_revision, frame_spec_id, frame_content_version, "
    "rendering, first_served_at FROM presentation.served_frame WHERE share_id = %s"
)

_SHOWN_COLUMNS = ("component_id", "component_revision", "frame_spec_id", "frame_content_version")


def _served(row: Mapping[str, object]) -> ServedFrame:
    spec_id = cast("str | None", row["frame_spec_id"])
    return ServedFrame(
        slot=cast(int, row["slot"]),
        component_id=cast("str | None", row["component_id"]),
        revision=cast("int | None", row["component_revision"]),
        frame=(
            FrameRef(spec_id=spec_id, content_version=cast(str, row["frame_content_version"]))
            if spec_id is not None
            else None
        ),
        rendering=cast("Mapping[str, object] | None", row["rendering"]),
        first_served_at=cast(datetime, row["first_served_at"]),
    )


def _slot(row: Mapping[str, object]) -> ShareSlot:
    component_id = cast("str | None", row["component_id"])
    if component_id is None:
        return ShareSlot(slot=cast(int, row["slot"]), card=None)
    spec_id = cast("str | None", row["frame_spec_id"])
    frame = (
        FrameRef(spec_id=spec_id, content_version=cast(str, row["frame_content_version"]))
        if spec_id is not None
        else None
    )
    return ShareSlot(
        slot=cast(int, row["slot"]),
        card=ShareCard(
            component_id=component_id, revision=cast(int, row["component_revision"]), frame=frame
        ),
    )
