"""Share records over `presentation.share`, `share_revision` and `share_slot` (migration 0012),
the frames each slot served (`served_frame`), and each live slot's newest-data check
(`share_slot_check`, migrations 0013 and 0014).

A share publishes cards under one `/s/<id>` id. Each revision lists the share's slots, numbered
from 1, and a slot has one card revision or none. A create writes revision 1 with one slot per
card. A replace writes the next revision with every slot the share has had, so a replacement
with fewer cards leaves the later slots empty and keeps their URLs. It locks the share row and
refuses a snapshot, or a share whose revision moved since the caller read it, so a replace
racing a snapshot conversion cannot write new cards into the snapshot. Revision rows are
append-only. A delete sets `deleted_at`, after which every read and write answers
`ShareNotFound`. A `card` share fills at most one slot in each revision. A replace that gives a
card share several cards makes it a `canvas` share, and migration 0020's trigger does the same for
any other write of such a revision, in the transaction that writes it. A canvas share stays one.

A snapshot conversion (`snapshot_share`) writes the next revision with the frame each slot
serves and sets the share's mode to `snapshot`, so its slots keep those frames for good.
`import_share` stores a website share under its id, `created_at`, owner, payload and write
token digest, and finds a share it imported before by its id, kind, `created_at` and digest.

A live slot's data read keeps one `SlotCheck` per slot and card revision: the frame the slot
serves, its freshness, when the check ran and when the next one is due. `claim_slot_check`
claims a due check in one statement, so of two reads finding it due only one runs the check. The
claim moves only the due time, to when the claim expires, and leaves the frame, freshness and
check time of the last check for the reads that lose it. A slot's first claim inserts its row as
`pending` on the card's frame with no check time. The read that ran the check stores it with
`record_slot_check`, a compare-and-set on the frame its check started from, so a check the slot
pass wrote meanwhile stands.

The slot pass (`dfo_apis.presentation.shares.slot_pass`) writes a slot's check through two
conditional writes, each of which writes only while the stored check is on the frame the caller
read, or absent when it read none. `set_slot_check` writes a check. `switch_slot_check` locks the
share row `FOR NO KEY UPDATE`, requires the share live and not taken down and the slot of its
latest revision to show the card the caller read, then writes the check `current` on the new
frame and records the frame in `served_frame`, in one transaction. A replace given a check on the frame each kept
slot's `hold` row was placed for (`held`) stores it for a slot that serves another frame, in
the transaction that writes the revision, before it records what the slot shows.

`served_frame` (migrations 0012 and 0017) is a timeline of what each slot showed. An entry is
recorded only when it differs from the slot's newest entry, so a slot that goes back to an
earlier frame records it again and repeated reads record nothing new. A create, replace or
snapshot conversion records what each slot of its revision shows in the transaction that writes
the revision, dated with the revision's `created_at`: a slot with no card, or whose card draws no
frame, records no card, and a data card records the frame the slot serves, which for a live slot
whose card kept its place is its last check's frame. The revision's `clock_timestamp()` is read
while the write has the share row lock, so entries and revisions of one share are dated in
commit order, and a write that cannot record its entries commits nothing. `record_served`
records the frame a slot read serves. It reads the slot's newest entry first and, only when it
shows something else, locks the share row, checks that the revision the read served is still the
latest, and checks the newest entry again under the lock, so concurrent reads of one slot record
one entry, a read of an unchanged slot does not take any lock, and a read that served a revision a replace
or snapshot conversion has since moved past records nothing. `slot_served` answers whether a
slot's timeline has a card on a frame and whether that entry is the slot's newest. It runs one
statement over one slot's entries through migration 0017's `served_frame_slot_newest_idx`. A slot
records an entry only when what it shows changes, so that is a few rows.
`sample_shares` draws shares that are not taken down at random, optionally within a
`created_at` window, each with its kind, mode, `created_at` and the number of slots its latest
revision shows a card in, and nothing about its owner, title, token or payload. It orders the
window by `random()`, a scan of every share row in it, which stays cheap at the table's size.
`served_frames` reads the timeline a page at a time, newest first by `first_served_at` and then
`id`, by keyset from a `ServedPosition` (migration 0018's index), reading one row past the page
to learn whether another follows.

`create_share` mints the id (`ids.mint_share_id`) and inserts it with `ON CONFLICT DO NOTHING`,
minting again while the id is taken, by a share made here or one imported from the website,
up to `MINT_ATTEMPTS` times before `GeneratedIdCollision`. A caller that needs the id before the
share commits mints it with `mint_share_id` and passes it as `share_id`. That create inserts it
once and raises `ShareIdTaken` when it is taken, for the caller to mint again. The store keeps
the write token digest it is given, and `read_share` returns it for the caller to compare. No
two shares have one token digest (migration 0015). A create given a digest another share uses,
taken down or not, raises `ShareWriteTokenInUse`, and `prior_create` finds that share with the
digest of the create request that stored it, so a create keyed by a client's token can answer
its retry with the first share. Driver failures become `PresentationStoreUnavailable` with the
failure's SQLSTATE.

`MAX_SHARE_PAYLOAD_BYTES` bounds the payload a share stores, which the shares door and the
website import both apply through `payload_refusal`. The bound counts numbers at their stored
length: `jsonb` keeps every number as a plain decimal, without an exponent.

`live_share_frames` lists the slots of each live share's latest revision that name a frame, for
`datasets-maintenance normalise-recipes --accept`, which counts the live slots drawing each
accepted frame, and for `datasets-maintenance list-frame-references`.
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
    "ImportedShare",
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
    "ShareNotReplaceable",
    "ShareRecord",
    "ShareSample",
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
type Freshness = Literal["current", "stale", "pending"]
type SlotStanding = Literal["newest", "earlier"]
"""Where a slot's entry stands in its timeline (`ShareStore.slot_served`)."""
type CardRevision = tuple[str, int | None]
"""A component id and one of its revisions, or `None` for every revision."""
type Renderings = Mapping[tuple[str, int], Mapping[str, object] | None]
"""The rendering each card revision recorded, by component id and revision. A write records
what its slots show with these; a card revision absent from it records no rendering."""

# The chance that one minted id is taken is the stored share count over 62**8, about 2.2e14, so
# five tries in a row fail only on a broken minter.
MINT_ATTEMPTS = 5

_SHARE_COLUMNS = "id, kind, mode, title, write_token_sha256, owner, payload, created_at"

_SHARE_WRITE_TOKEN_INDEX = "share_write_token_sha256_key"

# A share's sampled columns and the slots of its latest revision that show a card.
_SAMPLE_SELECT = (
    "SELECT s.id, s.kind, s.mode, s.created_at, (SELECT count(*) FROM presentation.share_slot "
    "sl WHERE sl.share_id = s.id AND sl.component_id IS NOT NULL AND sl.revision = (SELECT "
    "max(r.revision) FROM presentation.share_revision r WHERE r.share_id = s.id)) AS slots "
    "FROM presentation.share s"
)

MAX_SHARE_CARDS = 24
"""The most cards one create or replace takes, and so the most slots a write adds."""


MAX_SHARE_PAYLOAD_BYTES = 10 * 1024 * 1024
"""The largest `payload` a share stores, as compact UTF-8 JSON with its numbers at their stored
length (10 MiB, the website's limit)."""

# A string, or a number with an exponent as `json.dumps` writes one: one digit, its fraction and
# the exponent. The string alternative keeps text that looks like a number from matching.
_STRING_OR_EXPONENT = re.compile(
    r'"[^"\\]*+(?:\\.[^"\\]*+)*+"|[0-9](?:\.([0-9]++))?+e([+-][0-9]++)'
)


def _written_out(text: str) -> int:
    """How many characters the numbers of `text`, which `json.dumps` wrote, gain when each is
    written as `jsonb` returns it: a plain decimal. A number without an exponent gains none."""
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
    """Why a share cannot store `payload`, or `None` when it can. A share refuses a payload
    whose compact UTF-8 JSON, each number counted at its stored length, is over
    `MAX_SHARE_PAYLOAD_BYTES`."""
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


class ShareNotReplaceable(Exception):
    """A replace names a snapshot. Maps to 409 `share_not_replaceable`."""

    def __init__(self, share_id: str) -> None:
        self.share_id = share_id
        super().__init__(
            f"share {share_id!r} is a snapshot, whose cards are fixed for good; create a new "
            "share for new cards, or create it with latest=true to replace its cards later"
        )


class ShareWriteTokenInUse(Exception):
    """A create's write token digest already belongs to another share."""

    def __init__(self) -> None:
        super().__init__("another share holds this write token")


class ShareIdTaken(Exception):
    """An imported share's id identifies another share, either one made here or a website share of
    another kind or creation time, or the id a create was given identifies a share already. With `token_differs`, the id has this share under another
    write token digest, or another share has the digest sent."""

    def __init__(self, share_id: str, *, token_differs: bool = False) -> None:
        self.share_id = share_id
        self.token_differs = token_differs
        super().__init__(
            f"the write token digest sent for share {share_id!r} is not the one it holds, or "
            "another share holds it"
            if token_differs
            else f"share id {share_id!r} already holds another share"
        )


@dataclass(frozen=True)
class ShareCard:
    """One card revision a slot shows, and the frame it draws (`None` for a note, or for an
    imported slot whose frame the export did not name)."""

    component_id: str
    revision: int
    frame: FrameRef | None


@dataclass(frozen=True)
class HeldCard:
    """A card revision slot `slot` was given at some revision of its share, the references
    `recorded` of the frame it recorded then, none when it recorded none, and the card's `title`."""

    slot: int
    card: CardRevision
    recorded: Set[VersionReference] = frozenset()
    title: str | None = None


@dataclass(frozen=True)
class SlotCards:
    """Every card the slots of a share were ever `held`, with the slots an operator `removed`
    (`v2_components.slots_removed_by_operator`)."""

    held: Sequence[HeldCard] = ()
    removed: Set[int] = frozenset()


@dataclass(frozen=True)
class ShareSlot:
    """Slot `slot` (from 1) of a share revision, with `card` or nothing."""

    slot: int
    card: ShareCard | None


@dataclass(frozen=True)
class ShareRecord:
    """A share at its latest revision. `write_token_sha256` is `None` for a share that no token
    can change."""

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
class ShareSample:
    """One share `sample_shares` drew: its id, kind, mode, when it was made, and how many slots
    of its latest revision show a card."""

    id: str
    kind: ShareKind
    mode: ShareMode
    created_at: datetime
    slots: int


@dataclass(frozen=True)
class PriorShareCreate:
    """The share a write token digest names, taken down or not, and the digest of the create
    request that stored it (`None` for a share created without one)."""

    share_id: str
    create_request_sha256: bytes | None


@dataclass(frozen=True)
class ImportedShare:
    """A website share as `import_share` stores it, at revision 1 with one slot per card, and
    the rendering each card revision recorded."""

    id: str
    kind: ShareKind
    mode: ShareMode
    title: str | None
    owner: str | None
    payload: object
    created_at: datetime
    write_token_sha256: bytes | None
    cards: tuple[ShareCard, ...]
    renderings: Renderings


@dataclass(frozen=True)
class SlotCheck:
    """A live slot's newest-data check: the frame the slot serves until the next check, its
    freshness, when the check ran (`None` while the slot's first check runs), and when the next
    one is due."""

    frame: FrameRef
    freshness: Freshness
    checked_at: datetime | None
    next_check_at: datetime


@dataclass(frozen=True)
class ServedFrame:
    """One entry of what a share's slot showed: the card revision, the frame, the rendering the
    card revision recorded (`None` when unrecorded), and when the slot began to show it. An
    entry for a slot left with no card has `component_id`, `revision`, `frame` and `rendering`
    all `None`."""

    slot: int
    component_id: str | None
    revision: int | None
    frame: FrameRef | None
    rendering: Mapping[str, object] | None
    first_served_at: datetime


@dataclass(frozen=True)
class ServedPosition:
    """Where an entry sits in a share's timeline: newest first by `first_served_at`, then by
    the entry's `id`, which orders entries recorded at one instant."""

    first_served_at: datetime
    id: int


@dataclass(frozen=True)
class ServedPage:
    """One page of a share's timeline, newest first, and the position of its last entry when
    older entries follow (`None` on the last page)."""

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
        """Store a new share at revision 1, one slot per card in order, under a minted id, or
        under `share_id` when given, and record what each slot shows. `payload` is stored as
        given. `None` stores none. `create_request_sha256` is the digest of the create request a
        client's write token keys, which `prior_create` returns.

        Raises:
            ShareWriteTokenInUse: Another share has `write_token_sha256`.
            ShareIdTaken: `share_id` is given and identifies a share already.
            GeneratedIdCollision: `share_id` is `None` and every minted id was taken.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def mint_share_id(self) -> str:
        """A fresh share id for `create_share`'s `share_id`, which that create checks."""
        ...

    def prior_create(self, *, write_token_sha256: bytes) -> PriorShareCreate | None:
        """The share with `write_token_sha256`, taken down or not, or `None` when none does.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def read_share(self, *, share_id: str) -> ShareRecord:
        """Read a share at its latest revision.

        Raises:
            ShareNotFound: No share exists at `share_id`, or it was taken down.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def replace_share(
        self,
        *,
        share_id: str,
        revision: int,
        cards: Sequence[ShareCard],
        renderings: Renderings,
        held: Mapping[int, SlotCheck] | None = None,
    ) -> ShareRecord:
        """Write the live share's next revision after `revision`: `cards` in slots 1 to
        `len(cards)`, and every further slot the latest revision has left empty. Record what
        each slot shows. A card share given more than one card becomes a canvas share.
        `held` gives, by slot, a check on the frame the slot's `hold` row was placed for. A
        slot that serves another frame, its check's or, with none, its card's, stores that
        check before what the slot shows is recorded, so the check, the newest `served_frame`
        entry and the hold name one version.

        Raises:
            ShareNotFound: No share exists at `share_id`, or it was taken down.
            ShareNotReplaceable: The share is a snapshot.
            EditConflict: The share's latest revision is not `revision`.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def delete_share(self, *, share_id: str) -> None:
        """Take a share down.

        Raises:
            ShareNotFound: No share exists at `share_id`, or it was taken down already.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def snapshot_share(
        self,
        *,
        share_id: str,
        revision: int,
        frames: Mapping[int, FrameRef],
        renderings: Renderings,
    ) -> ShareRecord:
        """Turn a live share at `revision` into a snapshot: write its next revision with the
        same cards, each slot in `frames` drawing that frame, set its mode, and record what each
        slot shows. A snapshot is returned as it is.

        Raises:
            ShareNotFound: No share exists at `share_id`, or it was taken down.
            EditConflict: The share's latest revision is not `revision`.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def held_import(
        self,
        *,
        share_id: str,
        kind: ShareKind,
        created_at: datetime,
        write_token_sha256: bytes | None,
    ) -> bool:
        """Whether an earlier import stored this share: the id has a share of the same kind,
        `created_at` and write token digest, taken down since or not. `False` when the id is
        free and no other share has the digest, so an import may store it.

        Raises:
            ShareIdTaken: The id identifies another share, or this one under another digest, or
                another share has the digest.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def import_share(self, share: ImportedShare) -> bool:
        """Store a website share under its id at revision 1 and record what each slot
        shows from its `created_at`. Returns `False`, changing nothing, when `held_import`
        finds an earlier import stored it, whatever else the share now states.

        Raises:
            ShareIdTaken: As `held_import` raises it.
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def slot_withdrawals(self, *, share_id: str, slot: int, card: ShareCard) -> tuple[str, ...]:
        """The causes for which the v2 components of `card` and of `slot` were withdrawn
        (`v2_components.legacy_withdrawals`), empty when neither was.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def slot_check(self, *, share_id: str, slot: int, card: ShareCard) -> SlotCheck | None:
        """The latest newest-data check of `card` in `slot`, or `None` before the first.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def claim_slot_check(
        self, *, share_id: str, slot: int, card: ShareCard, now: datetime, claim_until: datetime
    ) -> bool:
        """Claim the check of `card`, which must draw a frame, in `slot` until `claim_until`
        when it is due at `now`: move its next due time to `claim_until`, or insert it `pending`
        on `card.frame` with no check time when none is stored. Returns whether it did, so the
        caller runs the check.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def record_slot_check(
        self, *, share_id: str, slot: int, card: ShareCard, check: SlotCheck, read: FrameRef
    ) -> bool:
        """Store `check`, a read-time check, as the latest check of `card` in `slot` while the
        stored check is still on `read`, the frame the read's check started from. Returns
        whether it did. A check the slot pass or another read wrote since stands.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def set_slot_check(
        self,
        *,
        share_id: str,
        slot: int,
        card: ShareCard,
        check: SlotCheck,
        read: FrameRef | None,
    ) -> bool:
        """Store `check` as the check of `card` in `slot` while the stored check is on `read`,
        or while none is stored when `read` is `None`. Returns whether it did.

        Raises:
            PresentationStoreUnavailable: The store failed.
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
        """In one transaction that locks the share row, store `check` as the check of `card`
        in `slot` and record that the slot shows `check.frame` from now, while the share is
        live and not taken down, the slot of its latest revision shows `card`, and the stored
        check is on `read`, or none is stored when `read` is `None`. Returns whether it did.

        Raises:
            PresentationStoreUnavailable: The store failed.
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
        follow_check: bool = False,
    ) -> bool:
        """Record that `slot` of the share at `revision` shows `frame` for `card` from now,
        unless the slot's newest entry already shows it or `revision` differs from the share's
        latest. With `follow_check`, which the caller sets while the slot pass may move a
        check, it also records nothing when the share is live and the slot's stored check for
        `card` names another frame. That check is read under the share row lock `switch_slot_check`
        takes, so a read that drew a frame the slot pass or another read has since moved the
        check off records nothing. Returns `False` only in that case, so the caller can answer
        on the check's frame instead.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def slot_served(
        self, *, share_id: str, slot: int, card: ShareCard, frame: FrameRef
    ) -> SlotStanding | None:
        """Where the newest entry of `slot` showing `card` on `frame` stands in the share's
        timeline: `newest` when it is the slot's newest entry, `earlier` when the slot has
        recorded another since, and `None` when the timeline has no such entry.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def sample_shares(
        self,
        *,
        limit: int,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> tuple[ShareSample, ...]:
        """Up to `limit` shares drawn at random from those not taken down, made at or after
        `created_after` and before `created_before` where given.

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def card_versions(
        self, cards: Sequence[CardRevision]
    ) -> dict[CardRevision, set[VersionReference]]:
        """The versions each component revision in `cards` drew (`card_versions`).

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def removed_components(self, component_ids: Set[str]) -> set[str]:
        """The `component_ids` an operator withdrew (`v2_components.removed_by_operator`).

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def slot_cards(self, *, share_id: str) -> SlotCards:
        """The cards the share's slots were given at every revision (`slot_cards`).

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def slot_versions(self, slots: Set[int], *, share_id: str) -> dict[int, set[VersionReference]]:
        """The versions each of `slots` has shown since the share was made (`slot_versions`).

        Raises:
            PresentationStoreUnavailable: The store failed.
        """
        ...

    def served_frames(
        self, *, share_id: str, limit: int, before: ServedPosition | None = None
    ) -> ServedPage:
        """Up to `limit` entries of what the share's slots showed, newest first, starting after
        `before` (from the newest entry when `None`).

        Raises:
            ShareNotFound: No share exists at `share_id`, or it was taken down.
            PresentationStoreUnavailable: The store failed.
        """
        ...


class LiveShareStore:
    """`ShareStore` over the `presentation` database. `mint_id` defaults to
    `ids.mint_share_id`."""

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

    def replace_share(
        self,
        *,
        share_id: str,
        revision: int,
        cards: Sequence[ShareCard],
        renderings: Renderings,
        held: Mapping[int, SlotCheck] | None = None,
    ) -> ShareRecord:
        def write(tx: Transaction) -> ShareRecord:
            guard_legacy_write(tx, share_id)
            current = _read(tx, share_id=share_id, for_update=True)
            if current.mode == "snapshot":
                raise ShareNotReplaceable(share_id)
            if current.revision != revision:
                raise EditConflict(
                    f"share {share_id!r} moved to revision {current.revision} while it was "
                    f"replaced at revision {revision}; retry"
                )
            if current.kind == "card" and len(cards) > 1:
                tx.execute(
                    "UPDATE presentation.share SET kind = 'canvas' WHERE id = %s", (share_id,)
                )
            count = max(len(current.slots), len(cards))
            slots = tuple(
                ShareSlot(slot=n, card=cards[n - 1] if n <= len(cards) else None)
                for n in range(1, count + 1)
            )
            at = _insert_revision(tx, share_id=share_id, revision=current.revision + 1, slots=slots)
            for slot, check in (held or {}).items():
                card = slots[slot - 1].card if slot <= len(slots) else None
                if card is not None:
                    _hold_check(tx, share_id=share_id, slot=slot, card=card, check=check)
            _record_revision(
                tx, share_id=share_id, mode="live", slots=slots, renderings=renderings, at=at
            )
            return _read(tx, share_id=share_id, for_update=False)

        return self._in_transaction(f"replacing share {key_digest('share', share_id)}", write)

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

    def held_import(
        self,
        *,
        share_id: str,
        kind: ShareKind,
        created_at: datetime,
        write_token_sha256: bytes | None,
    ) -> bool:
        return self._in_transaction(
            f"reading share {key_digest('share', share_id)} for an import",
            lambda tx: _held_import(
                tx,
                share_id=share_id,
                kind=kind,
                created_at=created_at,
                write_token_sha256=write_token_sha256,
            ),
        )

    def import_share(self, share: ImportedShare) -> bool:
        def write(tx: Transaction) -> bool:
            if share_code_taken(tx, share.id):
                raise ShareIdTaken(share.id)
            try:
                row = tx.fetch_one(
                    "INSERT INTO presentation.share (id, kind, mode, title, write_token_sha256, "
                    "owner, payload, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (id) DO NOTHING RETURNING id",
                    (
                        share.id,
                        share.kind,
                        share.mode,
                        share.title,
                        share.write_token_sha256,
                        share.owner,
                        _json_param(share.payload),
                        share.created_at,
                    ),
                )
            except Exception as exc:
                if not (
                    is_unique_violation(exc)
                    and violated_constraint(exc) == _SHARE_WRITE_TOKEN_INDEX
                ):
                    raise
                raise ShareIdTaken(share.id, token_differs=True) from None
            if row is None:
                # Another import stored the id between `held_import` and this write.
                if not _held_import(
                    tx,
                    share_id=share.id,
                    kind=share.kind,
                    created_at=share.created_at,
                    write_token_sha256=share.write_token_sha256,
                ):
                    raise ShareIdTaken(share.id)
                return False
            slots = tuple(
                ShareSlot(slot=n, card=card) for n, card in enumerate(share.cards, start=1)
            )
            at = _insert_revision(
                tx, share_id=share.id, revision=1, slots=slots, created_at=share.created_at
            )
            _record_revision(
                tx,
                share_id=share.id,
                mode=share.mode,
                slots=slots,
                renderings=share.renderings,
                at=at,
            )
            return True

        return self._in_transaction(f"importing share {key_digest('share', share.id)}", write)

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

    def claim_slot_check(
        self, *, share_id: str, slot: int, card: ShareCard, now: datetime, claim_until: datetime
    ) -> bool:
        frame = card.frame
        assert frame is not None

        def write(tx: Transaction) -> bool:
            row = tx.fetch_one(
                "INSERT INTO presentation.share_slot_check AS held (share_id, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version, freshness, "
                "checked_at, next_check_at) VALUES (%s, %s, %s, %s, %s, %s, 'pending', NULL, %s) "
                "ON CONFLICT (share_id, slot, component_id, component_revision) DO UPDATE SET "
                "next_check_at = EXCLUDED.next_check_at WHERE held.next_check_at <= %s "
                "RETURNING slot",
                (
                    share_id,
                    slot,
                    card.component_id,
                    card.revision,
                    frame.spec_id,
                    frame.content_version,
                    claim_until,
                    now,
                ),
            )
            return row is not None

        return self._in_transaction(
            f"claiming slot {slot} of share {key_digest('share', share_id)}", write
        )

    def record_slot_check(
        self, *, share_id: str, slot: int, card: ShareCard, check: SlotCheck, read: FrameRef
    ) -> bool:
        return self._in_transaction(
            f"recording slot {slot} of share {key_digest('share', share_id)}",
            lambda tx: _set_check(
                tx, share_id=share_id, slot=slot, card=card, check=check, read=read
            ),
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
        follow_check: bool = False,
    ) -> bool:
        shown = (card.component_id, card.revision, frame.spec_id, frame.content_version)

        def write(tx: Transaction) -> bool:
            newest = tx.fetch_one(
                "SELECT component_id, component_revision, frame_spec_id, frame_content_version "
                "FROM presentation.served_frame WHERE share_id = %s AND slot = %s "
                "ORDER BY first_served_at DESC, id DESC LIMIT 1",
                (share_id, slot),
            )
            if newest is not None and tuple(newest[name] for name in _SHOWN_COLUMNS) == shown:
                return True
            if follow_check:
                locked = tx.fetch_one(
                    "SELECT mode, deleted_at FROM presentation.share WHERE id = %s "
                    "FOR NO KEY UPDATE",
                    (share_id,),
                )
            else:
                tx.execute(
                    "SELECT 1 FROM presentation.share WHERE id = %s FOR NO KEY UPDATE",
                    (share_id,),
                )
                locked = None
            latest = tx.fetch_one(
                "SELECT revision, created_at FROM presentation.share_revision "
                "WHERE share_id = %s ORDER BY revision DESC LIMIT 1",
                (share_id,),
            )
            if latest is None or latest["revision"] != revision:
                return True
            if locked is not None and locked["mode"] == "live":
                held = _slot_check(tx, share_id=share_id, slot=slot, card=card)
                if held is not None and held.frame != frame:
                    return False
            _record_shown(
                tx, share_id=share_id, slot=slot, shown=shown, rendering=rendering, at=None
            )
            return True

        return self._in_transaction(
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

    def sample_shares(
        self,
        *,
        limit: int,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
    ) -> tuple[ShareSample, ...]:
        clauses = ["s.deleted_at IS NULL"]
        params: list[object] = []
        if created_after is not None:
            clauses.append("s.created_at >= %s")
            params.append(created_after)
        if created_before is not None:
            clauses.append("s.created_at < %s")
            params.append(created_before)

        def read(tx: Transaction) -> tuple[ShareSample, ...]:
            rows = tx.fetch_all(
                f"{_SAMPLE_SELECT} WHERE {' AND '.join(clauses)} ORDER BY random() LIMIT %s",
                (*params, limit),
            )
            return tuple(
                ShareSample(
                    id=cast(str, row["id"]),
                    kind=cast("ShareKind", row["kind"]),
                    mode=cast("ShareMode", row["mode"]),
                    created_at=cast(datetime, row["created_at"]),
                    slots=int(cast(int, row["slots"])),
                )
                for row in rows
            )

        return self._in_transaction("sampling shares", read)

    def snapshot_times(self, share: ShareRecord) -> dict[int, datetime]:
        """When each snapshot slot last began showing its frame, if recorded."""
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
        """Insert the share row under `share_id`, raising `ShareIdTaken` when it is taken, or,
        with `None`, under the first available minted id. A unique violation on the write token
        index raises `ShareWriteTokenInUse`, after Postgres had the insert until the transaction
        with the digest ended."""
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
        """Run `work` in one transaction. `ShareNotFound`, `ShareNotReplaceable`, `ShareIdTaken`,
        `ShareWriteTokenInUse`, `EditConflict` and `GeneratedIdCollision` pass through, and any other failure becomes
        `PresentationStoreUnavailable`, raised after leaving `except` so driver context stays
        off it."""
        failure: PresentationStoreUnavailable | None = None
        result: T | None = None
        try:
            with self._store.transaction() as tx:
                result = work(tx)
        except (
            ShareNotFound,
            ShareNotReplaceable,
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
    """The versions each component revision in `cards` drew: the frame a v1 revision records,
    and every version indexed for a v2 revision. A revision with none is left out."""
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
        # A v2 version is its own reference. A v1 version is one only beside its dataset.
        named.add(version)
        if dataset is not None:
            named.add((dataset, version))
    return drawn


def frame_references(dataset: object, version: object) -> set[VersionReference]:
    """The references of the frame a slot records: the version alone, as a v2 one is named, and
    the pair."""
    if not isinstance(dataset, str) or not isinstance(version, str):
        return set()
    return {version, (dataset, version)}


def slot_cards(tx: Transaction, share_ids: Set[str]) -> dict[str, SlotCards]:
    """Every card the slots of each share were given at any revision, and the slots an operator
    withdrew."""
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
    """The versions each of the `slots` of each share has recorded or served, at any revision."""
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
    """Slot `slot` of revision `revision`, the latest, of the live share `share_id`: the card
    stored revision, the frame `share_slot` records it drawing, and the frame its newest-data
    check for that card revision serves (`SlotCheck.frame`), `None` before the slot's first
    read claims a check."""

    share_id: str
    revision: int
    slot: int
    component_id: str
    component_revision: int
    spec_id: str
    content_version: str
    checked: FrameRef | None = None


# One page of live shares that are not taken down, in id order, each with the slots of its
# latest revision that name a frame and the check each slot has for its card revision, of
# which the key allows one. The left joins keep a share with no such slot as one row of NULLs,
# so a page has every share it read and the next page starts after the last.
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
    """The slots of each live share's latest revision that name a frame, each with the frame its
    check serves, in share id and then slot order, read `page_size` shares to a query, every
    page in `tx`. A snapshot share, a
    share taken down, an earlier revision, and a slot with no card or a card that draws no
    frame are left out. A caller that opens `tx` at REPEATABLE READ reads every page from one
    snapshot."""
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


def _held_import(
    tx: Transaction,
    *,
    share_id: str,
    kind: ShareKind,
    created_at: datetime,
    write_token_sha256: bytes | None,
) -> bool:
    """`ShareStore.held_import` within `tx`."""
    held = tx.fetch_one(
        "SELECT kind, created_at, write_token_sha256 FROM presentation.share WHERE id = %s",
        (share_id,),
    )
    if held is None:
        if write_token_sha256 is not None and tx.fetch_one(
            "SELECT id, create_request_sha256 FROM presentation.share "
            "WHERE write_token_sha256 = %s",
            (write_token_sha256,),
        ):
            raise ShareIdTaken(share_id, token_differs=True)
        return False
    if (held["kind"], held["created_at"]) != (kind, created_at):
        raise ShareIdTaken(share_id)
    stored = cast("bytes | memoryview | None", held["write_token_sha256"])
    if (bytes(stored) if stored is not None else None) != write_token_sha256:
        raise ShareIdTaken(share_id, token_differs=True)
    return True


def _json_param(value: object) -> str | None:
    """`value` as JSON text for a jsonb column, since the driver binds a bare list as an array.
    `None` binds SQL NULL."""
    return json.dumps(value) if value is not None else None


def _insert_revision(
    tx: Transaction,
    *,
    share_id: str,
    revision: int,
    slots: Sequence[ShareSlot],
    created_at: datetime | None = None,
) -> datetime:
    """Insert one revision and its slots, and return the revision's `created_at`. Left out, it
    is `clock_timestamp()`, read after any share row lock the caller waited on, where the
    column default `now()` would be the transaction's start."""
    row = tx.fetch_one(
        "INSERT INTO presentation.share_revision (share_id, revision, created_at) "
        "VALUES (%s, %s, COALESCE(%s::timestamptz, clock_timestamp())) RETURNING created_at",
        (share_id, revision, created_at),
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
    """Read the share, its latest revision and that revision's slots. `for_update` locks the
    share row, so concurrent replaces of one share write consecutive revisions."""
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
        # Every write inserts the share and its first revision in one transaction.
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
    """`ShareStore.set_slot_check` within `tx`."""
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


def _hold_check(
    tx: Transaction, *, share_id: str, slot: int, card: ShareCard, check: SlotCheck
) -> None:
    """Store `check`, on the frame the slot's `hold` row was placed for
    (`ShareStore.replace_share`), as the check of `card` in `slot`, unless the slot serves that
    frame already: its check names it, or it has none and its card draws it. A read-time check
    stored meanwhile (`record_slot_check`, which takes no share row lock) is read again."""
    for _ in range(_HOLD_CHECK_ATTEMPTS):
        stored = _slot_check(tx, share_id=share_id, slot=slot, card=card)
        if (stored.frame if stored is not None else card.frame) == check.frame:
            return
        read = stored.frame if stored is not None else None
        if _set_check(tx, share_id=share_id, slot=slot, card=card, check=check, read=read):
            return
    raise RuntimeError(
        f"slot {slot} of share {key_digest('share', share_id)} kept changing its check"
    )


# How many times a replace reads a slot's check again while read-time checks move it.
_HOLD_CHECK_ATTEMPTS = 3


def _record_revision(
    tx: Transaction,
    *,
    share_id: str,
    mode: ShareMode,
    slots: Sequence[ShareSlot],
    renderings: Renderings,
    at: datetime,
) -> None:
    """Record what each slot of a revision written at `at` shows, for a share in `mode` after
    the write. The caller has the share row lock, or inserted the row."""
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
    """Record that `slot` shows `shown` (component id, component revision, frame spec id, frame
    content version, all `None` for no card) from `at`, or from `clock_timestamp()` when `at` is
    `None`, unless the slot's newest entry already shows it. The caller has the share row
    lock, so the check and the insert are serialised across writers and readers of one share."""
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
