"""What a share's slot serves: its data on the right frame, and the history of frames served.

A snapshot slot serves the frame its share revision records for the card, `current`, since its
rows are the share's for good.

A live slot whose card draws a v2 version (`share_holds.slot_pass_keeps`) serves the check the slot pass stored for it
(`dfo_apis.presentation.shares.slot_pass`), or the card's frame `pending` before the pass or the
share's write stored one, and records nothing. The pass moves the slot to newer data, so no read
asks for any.

Any other live slot, one whose card still draws a v1 version among them, moves to no newer data.
It serves the frame its last check recorded, or the card's frame when none is stored, `stale`,
until the share is converted.

`serve_on_slot_frame` makes that choice for both of a slot's reads, its data and its card, so
the two serve one frame. When a live slot's frame cannot be drawn, the read serves the card's
frame `stale`.

A read may name a frame instead (`named_frame`), and with it the card it was given the frame
for, its component id and revision. It serves the slot's card on that frame when the slot's
history has an entry of that card on it, the card is the one the read names, and the frame's
retention remains valid. It does not add a history record. It states `current` while that
entry is the slot's newest and `stale` once the slot has shown something since. A frame the
slot's current card, its component id and revision, never recorded raises `FrameNotServed`, and
so does a named card the slot does not contain, even when a replacement card was served on the
same frame. A frame past the share route's retention raises `FrameExpired`, and a door that
cannot read retention `RetentionUnavailable`.

The rows are the card's data export (`dfo_data_tools.assembler.pipeline.export_component.export_component_data`,
the one the components door's data route serves), on the served frame as a target when it is
not the frame the card revision is stored on. `format=json` turns the unbundled Parquet export
into a JSON document of rows, and `csv`, `xlsx` and `parquet` serve the export's bytes, as a
bundle when asked. An `xlsx` refusal of a cell's characters is the request's, so it answers as
it is, on no other frame. The card (`serve_slot_card`) is the components door's read
of the card revision, drawn on the served frame (`dfo_data_tools.assembler.pipeline.render.render_component`) when it
is not the frame the revision is stored on, with that frame's retention and the freshness
beside it, and the frame it is drawn on as `frame`. A note draws no frame, so its card is its
stored read, `current`, with `frame` null. A read of a slot the pass does not keep records the
frame it served in `served_frame` with the card revision's recorded rendering.

The history lists those records newest first, a page at a time, each with the retention of its
frame counted from when DFO stored it (`dfo_apis.presentation.reads.retention.stated_retention`, read once per distinct
frame of the document) and whether the frame is pinned or its retention deadline is in the future. A frame with no version record states no
retention and is not fetchable. An entry for a slot a replace left empty has no card, frame,
rendering or retention, and is not fetchable. A page identifies the next by an opaque cursor
(`history_cursor`) over its last entry's `first_served_at` and id, the keyset the store reads by.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import cached_property
from typing import TYPE_CHECKING, Literal, cast

import pyarrow.parquet as pq

from dfo_apis.datasets.render.retention import RetentionUnreadable
from dfo_apis.datasets.serving.builds.frame_record import V2RecordUnreadable
from dfo_apis.datasets.serving.builds.share_holds import slot_pass_keeps
from dfo_apis.presentation.reads import retention as frame_retentions
from dfo_apis.presentation.reads.retention import frame_standing, stated_retention
from dfo_apis.presentation.store.shares import (
    Freshness,
    ServedPage,
    ServedPosition,
    ShareCard,
    ShareRecord,
    SlotCheck,
)
from dfo_apis.presentation.store.v2_components import hides_v1_drawing
from dfo_apis.presentation.wire.drawing_refusal import (
    drawing_refusal,
    drawing_refusal_fields,
    refusal_fields,
)
from dfo_apis.presentation.wire.reply import serialize_read_reply
from dfo_data_tools.assembler.core.ports import (
    FrameRef,
    FrameUnavailable,
    RevisionRecord,
)
from dfo_data_tools.assembler.pipeline.describe_component import get_component
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportFile,
    ComponentHoldsNoData,
    export_component_data,
)
from dfo_data_tools.assembler.pipeline.render import render_component
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision, without_title
from dfo_data_tools.materialise.output.formats import ExcelIllegalCharacterError
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.job_output import key_digest

if TYPE_CHECKING:
    from dfo_apis.presentation.shares.operations import SharesDeps

__all__ = [
    "HISTORY_PAGE_DEFAULT",
    "HISTORY_PAGE_MAX",
    "FrameExpired",
    "FrameNotServed",
    "NamedFrame",
    "RetentionUnavailable",
    "ShareSlotEmpty",
    "ShownRevision",
    "SlotData",
    "SlotFormat",
    "SlotServed",
    "drawing_refusal_fields",
    "history_cursor",
    "history_document",
    "history_position",
    "live_slot_check",
    "named_frame",
    "serve_on_slot_frame",
    "serve_slot",
    "serve_slot_card",
    "serving_frame",
    "shown_card",
    "slot_card",
    "withheld",
]

logger = logging.getLogger(__name__)

type SlotFormat = Literal["json", "csv", "xlsx", "parquet"]

_JSON_MEDIA_TYPE = "application/json"

HISTORY_PAGE_DEFAULT = 100
"""The entries a history page holds when the request names no `limit`."""

HISTORY_PAGE_MAX = 500
"""The most entries a history page holds."""

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_MAX_ENTRY_ID = 2**63 - 1


class ShareSlotEmpty(Exception):
    """The share has no slot at this number, or the slot has no card, or an operator or owner
    withdrew what it shows. Maps to 404 `not_found`."""

    def __init__(self, *, share_id: str, slot: int) -> None:
        self.share_id = share_id
        self.slot = slot
        super().__init__(f"share {share_id!r} shows no card in slot {slot}")


class FrameNotServed(Exception):
    """The slot's history has no entry of the card the slot has now, its component id and
    revision, on the frame a read names, which includes a frame recorded for a card a replace
    took out of the slot, or the read names a card the slot does not have now (`named_card`,
    beside the slot's `card`). Maps to 404 `frame_not_served`."""

    def __init__(
        self,
        *,
        share_id: str,
        slot: int,
        frame: FrameRef,
        named_card: tuple[str, int] | None = None,
        card: ShareCard | None = None,
    ) -> None:
        self.share_id = share_id
        self.slot = slot
        self.frame = frame
        self.named_card = named_card
        if named_card is not None and card is not None:
            super().__init__(
                f"share {share_id!r} slot {slot} holds component {card.component_id!r} at "
                f"revision {card.revision}, not component {named_card[0]!r} at revision "
                f"{named_card[1]} that the read names on frame {frame.spec_id!r} at "
                f"content_version {frame.content_version!r}"
            )
            return
        super().__init__(
            f"share {share_id!r} slot {slot} has not served its card on frame "
            f"{frame.spec_id!r} at content_version {frame.content_version!r}"
        )


class FrameExpired(Exception):
    """The slot served its card on the frame a read names, and that frame is past the share
    route's retention: its version record is gone, it links no stored frame, or its
    `held_until` has passed. A withdrawn frame is refused as `FrameUnavailable`. When only its
    `held_until` has passed, a dataset file read can renew the frame's rows while their stored
    bytes exist. Maps to 410 `frame_expired`."""

    def __init__(self, *, share_id: str, slot: int, frame: FrameRef, reason: str) -> None:
        self.share_id = share_id
        self.slot = slot
        self.frame = frame
        super().__init__(
            f"share {share_id!r} slot {slot} served frame {frame.spec_id!r} at content_version "
            f"{frame.content_version!r}, which is past the share route's retention ({reason}); "
            "read the slot without a frame for the newest version it serves"
        )


class RetentionUnavailable(Exception):
    """The door has no snapshot reader, so it cannot tell whether a frame a read names is still
    retained. Maps to retryable 503 `service_unavailable`."""

    def __init__(self) -> None:
        super().__init__("this deployment cannot read frame retention; retry")


@dataclass(frozen=True)
class NamedFrame:
    """A frame a read names that the slot served its card on (`named_frame`): the frame, its
    freshness, `current` while it is the slot's newest entry, `ended` on a slot nothing updates,
    with the time of its last check if that was on this frame, and `stale` once the slot has
    shown something since, and its retention."""

    frame: FrameRef
    freshness: Freshness
    checked_at: datetime | None
    retention: dict[str, object]


@dataclass(frozen=True)
class SlotData:
    """One read of a slot: the body, its media type and file name (`None` for JSON), the frame
    served (`None` for a note's card), its freshness, when a live slot's check ran (`None` for
    a snapshot or a note)."""

    body: bytes
    media_type: str
    file_name: str | None
    frame: FrameRef | None
    freshness: Freshness
    checked_at: datetime | None


@dataclass(frozen=True)
class SlotServed[T]:
    """What `serve_on_slot_frame` drew, the frame it drew on, that frame's freshness, and when
    a live slot's check ran (`None` for a snapshot)."""

    drawn: T
    frame: FrameRef
    freshness: Freshness
    checked_at: datetime | None


def slot_card(share: ShareRecord, slot: int) -> ShareCard:
    """The card slot `slot` of `share` shows.

    Raises:
        ShareSlotEmpty: No such slot, or it has no card.
    """
    if 1 <= slot <= len(share.slots):
        card = share.slots[slot - 1].card
        if card is not None:
            return card
    raise ShareSlotEmpty(share_id=share.id, slot=slot)


def shown_card(share: ShareRecord, slot: int, *, deps: SharesDeps) -> ShareCard:
    """The card a read of slot `slot` of `share` may show: `slot_card`, unless an operator or
    owner withdrew the card or the slot (`hides_v1_drawing`).

    Raises:
        ShareSlotEmpty: No such slot, it has no card, or its card is withdrawn.
    """
    card = slot_card(share, slot)
    causes = deps.share_store.slot_withdrawals(share_id=share.id, slot=slot, card=card)
    if any(map(hides_v1_drawing, causes)):
        raise ShareSlotEmpty(share_id=share.id, slot=slot)
    return card


def withheld(frame: FrameRef | None, *, deps: SharesDeps) -> bool:
    """Whether `frame` may not be shown (`deps.check_frame`), for a read that can serve another
    frame in its place or refuse. `named_frame` checks a frame a read names."""
    try:
        if frame is not None:
            deps.check_frame(frame)
    except FrameUnavailable:
        return True
    return False


@dataclass(frozen=True)
class ShownRevision:
    """The card revision `card` of a slot, for one request. The revision and the standing of the
    frame it was written on are each read once, so a reply and its ETag agree on the title."""

    card: ShareCard
    deps: SharesDeps

    @cached_property
    def record(self) -> RevisionRecord:
        return read_stored_revision(
            component_id=self.card.component_id,
            revision=self.card.revision,
            revision_store=self.deps.slot_revisions,
        )

    @cached_property
    def _written_on(self) -> FrameRef | None:
        """The frame the title was written on, which a snapshot made from a live share, or an
        imported one, can show another in place of."""
        body = cast("Mapping[str, str] | None", self.record.stored_intent.get("frame_ref"))
        return FrameRef(**body) if body is not None else None

    @cached_property
    def _source_withheld(self) -> bool:
        return withheld(self._written_on, deps=self.deps)

    def untitled_on(self, frame: FrameRef | None) -> bool:
        """Whether the card drawn on `frame` leaves out its stored title: the author wrote it on
        another frame, which may no longer be shown, and it can state a figure of that frame."""
        return frame is not None and frame != self._written_on and self._source_withheld


def serving_frame(*, share: ShareRecord, slot: int, card: ShareCard, deps: SharesDeps) -> FrameRef:
    """The frame slot `slot` serves now: a live slot's last check, else the
    frame its revision records. `card.frame` must be set."""
    assert card.frame is not None
    if share.mode == "live":
        check = deps.share_store.slot_check(share_id=share.id, slot=slot, card=card)
        if check is not None:
            return check.frame
    return card.frame


def serve_on_slot_frame[T](
    *,
    share: ShareRecord,
    slot: int,
    card: ShareCard,
    record: RevisionRecord,
    deps: SharesDeps,
    draw: Callable[[FrameRef], T],
) -> SlotServed[T]:
    """Draw `card`, shown in slot `slot` of `share`, with `draw` on the frame the slot serves
    now: a snapshot's recorded frame, or the frame of a live slot's check (`live_slot_check`).
    When `draw` fails on a live slot's frame other than the card's, the slot serves the card's
    frame `stale`. Records the frame served, unless the slot pass keeps the slot, whose history
    the pass writes.
    `card.frame` must be set and `record` must be the card revision.

    Raises:
        Any refusal of `draw` on the card's frame.
    """
    assert card.frame is not None
    if share.mode == "snapshot":
        kept = False
        served = SlotServed(
            drawn=draw(card.frame), frame=card.frame, freshness="current", checked_at=None
        )
    else:
        check, kept = _live_slot_check(share=share, slot=slot, card=card, deps=deps)
        served = _serve_live(check, share=share, slot=slot, card=card, draw=draw)
    if not kept:
        deps.share_store.record_served(
            share_id=share.id,
            revision=share.revision,
            slot=slot,
            card=card,
            frame=served.frame,
            rendering=record.frame_rendering,
        )
    return served


def live_slot_check(
    *, share: ShareRecord, slot: int, card: ShareCard, deps: SharesDeps
) -> SlotCheck:
    """The check a read of a live slot serves. For a slot the slot pass keeps
    (`share_holds.slot_pass_keeps`), its stored check, or `pending` on the card's frame with no
    check time before one is stored. For any other, whose data nothing moves, `ended`: the frame
    and time of its last check, or the card's frame. A check that knew of newer data (`stale` or
    `pending`) gives no time. `stale` without a slot pass to ask.
    `card.frame` must be set."""
    return _live_slot_check(share=share, slot=slot, card=card, deps=deps)[0]


def _live_slot_check(
    *, share: ShareRecord, slot: int, card: ShareCard, deps: SharesDeps
) -> tuple[SlotCheck, bool]:
    """`live_slot_check`, and whether the slot pass keeps the slot."""
    assert card.frame is not None
    slots = deps.slot_pass
    kept = slots is not None and slot_pass_keeps(
        slots.keeping.store,
        dataset_id=card.frame.spec_id,
        version_id=card.frame.content_version,
    )
    check = deps.share_store.slot_check(share_id=share.id, slot=slot, card=card)
    if check is None:
        check = SlotCheck(
            frame=card.frame, freshness="pending", checked_at=None, next_check_at=deps.now()
        )
    if kept:
        return check, True
    if slots is None:
        return replace(check, freshness="stale"), False
    ended_at = check.checked_at if check.freshness == "current" else None
    return replace(check, freshness="ended", checked_at=ended_at), False


def _serve_live[T](
    check: SlotCheck,
    *,
    share: ShareRecord,
    slot: int,
    card: ShareCard,
    draw: Callable[[FrameRef], T],
) -> SlotServed[T]:
    """Draw `card` on the frame of `check`, or on the card's frame when that fails: `stale`, or
    `ended` with no time."""
    assert card.frame is not None
    try:
        return SlotServed(
            drawn=draw(check.frame),
            frame=check.frame,
            freshness=check.freshness,
            checked_at=check.checked_at,
        )
    except ExcelIllegalCharacterError:
        raise
    except Exception as exc:
        if check.frame == card.frame:
            raise
        logger.warning(
            "Share digest %s slot %s cannot draw %s on %s; serving its own frame",
            key_digest("share", share.id),
            slot,
            key_digest("component", card.component_id),
            check.frame,
            exc_info=True,
            extra={JSON_FIELDS_ATTR: refusal_fields(drawing_refusal(exc))},
        )
    ended = check.freshness == "ended"
    return SlotServed(
        drawn=draw(card.frame),
        frame=card.frame,
        freshness="ended" if ended else "stale",
        checked_at=None if ended else check.checked_at,
    )


def named_frame(
    *,
    share: ShareRecord,
    slot: int,
    card: ShareCard,
    frame: FrameRef,
    named_card: tuple[str, int] | None = None,
    deps: SharesDeps,
) -> NamedFrame:
    """The frame a read of slot `slot` of `share` names, where `card` is the card the slot shows
    and `named_card`, when the read names one, the component id and revision it was given the
    frame for. Returns it with its freshness from the slot's history and its retention, read
    once.

    Raises:
        FrameNotServed: The slot's history has no entry of `card` on `frame`, which includes
            every frame for a note's card, or `named_card` is not `card`.
        FrameUnavailable: `frame` is withdrawn (`revoked`), or `deps.check_frame` refuses it for
            another reason.
        FrameExpired: `frame` is past the share route's retention: `frame_retention` does not find any servable
            version or stored frame (`RetentionUnreadable`), or its `held_until` has passed.
        RetentionUnavailable: The door has no snapshot reader, or the keyed v2 read after a v1
            miss failed.
        Any failure of the store or of the retention read, as its refusal.
    """
    if named_card is not None and named_card != (card.component_id, card.revision):
        raise FrameNotServed(
            share_id=share.id, slot=slot, frame=frame, named_card=named_card, card=card
        )
    standing = (
        deps.share_store.slot_served(share_id=share.id, slot=slot, card=card, frame=frame)
        if card.frame is not None
        else None
    )
    if standing is None:
        raise FrameNotServed(share_id=share.id, slot=slot, frame=frame)
    deps.check_frame(frame)
    try:
        retention = frame_retentions.frame_retention(frame, snapshot_reader=deps.snapshot_reader)
    except RetentionUnreadable as exc:
        if exc.taken_down:
            raise FrameUnavailable(reason="revoked", detail=str(exc)) from exc
        raise FrameExpired(share_id=share.id, slot=slot, frame=frame, reason=str(exc)) from exc
    except V2RecordUnreadable:
        raise RetentionUnavailable from None
    if retention is None:
        raise RetentionUnavailable
    if not _fetchable(retention, now=deps.now()):
        raise FrameExpired(
            share_id=share.id,
            slot=slot,
            frame=frame,
            reason=f"held until {retention.get('held_until')}",
        )
    freshness: Freshness = "current" if standing == "newest" else "stale"
    checked_at = None
    if share.mode == "live":
        check = live_slot_check(share=share, slot=slot, card=card, deps=deps)
        if check.freshness == "ended":
            if frame == check.frame:
                freshness, checked_at = "ended", check.checked_at
            elif standing == "newest":
                freshness = "ended"
    return NamedFrame(frame=frame, freshness=freshness, checked_at=checked_at, retention=retention)


def _serve_on_named_frame[T](named: NamedFrame, *, draw: Callable[[FrameRef], T]) -> SlotServed[T]:
    """Draw with `draw` on `named`'s frame, at its freshness. It runs no newer-data check and
    records nothing.

    Raises:
        Any refusal of `draw` on the frame.
    """
    drawn = draw(named.frame)
    return SlotServed(
        drawn=drawn, frame=named.frame, freshness=named.freshness, checked_at=named.checked_at
    )


def serve_slot(
    *,
    share: ShareRecord,
    slot: int,
    shown: ShownRevision,
    format: SlotFormat,
    bundle: bool,
    linked: bool,
    deps: SharesDeps,
    named: NamedFrame | None = None,
) -> SlotData:
    """Serve slot `slot` of `share`, which shows `shown`, in `format`, as the export's bundle when `bundle` is set,
    and record the frame served. `bundle` must be false for `json`. `linked` is whether the
    bundle links the card's `/v2` address. With `named`, which
    `named_frame` gave for the slot's card, serve the rows on its frame at its freshness and
    record nothing.

    Raises:
        ComponentHoldsNoData: The card is a note or does not show any data values.
        Any refusal of the card's export on the frame it serves.
    """
    assert not (bundle and format == "json")
    card, record = shown.card, shown.record
    if card.frame is None:
        raise ComponentHoldsNoData(
            component_id=card.component_id,
            revision=card.revision,
            detail=f"a {record.stored_intent['type']} draws no frame, so it has no rows to serve",
        )

    def draw(on: FrameRef) -> ComponentExportFile:
        deps.check_frame(on)
        return _export(
            card, frame=on, shown=shown, format=format, bundle=bundle, linked=linked, deps=deps
        )

    served = (
        serve_on_slot_frame(share=share, slot=slot, card=card, record=record, deps=deps, draw=draw)
        if named is None
        else _serve_on_named_frame(named, draw=draw)
    )
    if format == "json":
        body = _json_document(
            share=share,
            slot=slot,
            card=card,
            frame=served.frame,
            freshness=served.freshness,
            parquet=served.drawn.data,
        )
        media_type, file_name = _JSON_MEDIA_TYPE, None
    else:
        exported = served.drawn
        body, media_type, file_name = exported.data, exported.media_type, exported.file_name
    return SlotData(
        body=body,
        media_type=media_type,
        file_name=file_name,
        frame=served.frame,
        freshness=served.freshness,
        checked_at=served.checked_at,
    )


def serve_slot_card(
    *,
    share: ShareRecord,
    slot: int,
    shown: ShownRevision,
    deps: SharesDeps,
    named: NamedFrame | None = None,
) -> SlotData:
    """Serve `shown`, the card slot `slot` of `share` shows, as a component read with the `frame` it is
    drawn on and `freshness`, drawn on the frame the slot serves (`serve_on_slot_frame`), and
    record the frame served. A note's card is its stored read, `current`, on no frame. With
    `named`, which `named_frame` gave for the slot's card, draw the card on its frame at its
    freshness with the retention it read, and record nothing.

    Raises:
        FrameUnavailable: The frame it serves was taken down.
        Any other refusal of drawing the card on the frame it serves.
    """
    card, record = shown.card, shown.record

    def draw(on: FrameRef) -> dict[str, object]:
        deps.check_frame(on)
        document = _card_document(card, frame=on, shown=shown, deps=deps)
        retention = (
            named.retention
            if named is not None
            else _shown_retention(card, share=share, slot=slot, frame=on, deps=deps)
        )
        return {**document, "retention": retention}

    served_on: FrameRef | None = None
    freshness: Freshness = "current"
    checked_at: datetime | None = None
    if named is not None:
        served = _serve_on_named_frame(named, draw=draw)
        document, served_on = served.drawn, served.frame
        freshness, checked_at = served.freshness, served.checked_at
    elif card.frame is None:
        document = {
            **_card_document(card, frame=None, shown=shown, deps=deps),
            "retention": None,
        }
    else:
        served = serve_on_slot_frame(
            share=share, slot=slot, card=card, record=record, deps=deps, draw=draw
        )
        document, served_on = served.drawn, served.frame
        freshness, checked_at = served.freshness, served.checked_at
    body = json.dumps(
        {
            **document,
            "frame": _frame_body(served_on) if served_on is not None else None,
            "freshness": freshness,
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    return SlotData(
        body=body,
        media_type=_JSON_MEDIA_TYPE,
        file_name=None,
        frame=served_on,
        freshness=freshness,
        checked_at=checked_at,
    )


def _shown_retention(
    card: ShareCard, *, share: ShareRecord, slot: int, frame: FrameRef, deps: SharesDeps
) -> dict[str, object] | None:
    """The retention the slot card states for `frame`, the frame it is drawn on. The card's
    stored read loads no frame, so this read is what refuses the values of one taken down.

    Raises:
        FrameUnavailable: `frame` was taken down (`revoked`).
        RetentionUnavailable: The standing of `frame` cannot be read, and the card or its slot
            was withdrawn for a takedown, which may have been of `frame`.
    """
    standing = frame_standing(frame, snapshot_reader=deps.snapshot_reader)
    if standing.taken_down is not None:
        raise FrameUnavailable(reason="revoked", detail=standing.taken_down)
    if not standing.known and deps.share_store.slot_withdrawals(
        share_id=share.id, slot=slot, card=card
    ):
        raise RetentionUnavailable
    return standing.retention


def _card_document(
    card: ShareCard, *, frame: FrameRef | None, shown: ShownRevision, deps: SharesDeps
) -> dict[str, object]:
    """The components door's read of the card revision on `frame`: its stored read on the
    frame it is stored on, or with none, else drawn on `frame`, with the title built from it
    where the stored one is left out (`ShownRevision.untitled_on`). The caller adds the frame's
    retention."""
    record = shown.record
    if frame is None or record.stored_intent.get("frame_ref") == _frame_body(frame):
        document = dict(
            get_component(
                component_id=card.component_id,
                revision=card.revision,
                revision_store=deps.slot_revisions,
            )
        )
    else:
        untitled = shown.untitled_on(frame)
        reply = render_component(
            component_id=card.component_id,
            revision=card.revision,
            target_frame=frame,
            frame_store=deps.frame_store,
            revision_store=deps.slot_revisions,
            release_registry=deps.release_registry,
            vocabulary_source=deps.vocabulary_source,
            untitled=untitled,
        )
        stated = without_title(record) if untitled else record
        document = serialize_read_reply(reply, stored_intent=stated.stored_intent)
    return document


def history_document(*, share_id: str, page: ServedPage, deps: SharesDeps) -> dict[str, object]:
    """The history route's body: the entries of `page`, in the order given, each frame with its
    retention, read once per distinct frame however many entries name it, and the cursor of the
    next page (`None` on the last)."""
    now = deps.now()
    retentions: dict[FrameRef, dict[str, object] | None] = {}
    entries: list[dict[str, object]] = []
    for entry in page.entries:
        frame = entry.frame
        retention = None
        if frame is not None:
            if frame not in retentions:
                retentions[frame] = stated_retention(frame, snapshot_reader=deps.snapshot_reader)
            retention = retentions[frame]
        entries.append(
            {
                "slot": entry.slot,
                "component_id": entry.component_id,
                "revision": entry.revision,
                "frame": (
                    {"spec_id": frame.spec_id, "content_version": frame.content_version}
                    if frame is not None
                    else None
                ),
                "rendering": dict(entry.rendering) if entry.rendering is not None else None,
                "first_served_at": entry.first_served_at.isoformat(),
                "retention": retention,
                "fetchable": _fetchable(retention, now=now),
            }
        )
    return {
        "id": share_id,
        "served": entries,
        "next": history_cursor(page.next) if page.next is not None else None,
    }


def history_cursor(position: ServedPosition) -> str:
    """The opaque cursor a history page identifies its next page by: unpadded URL-safe base64 of
    the last entry's `first_served_at`, in microseconds since the epoch, and its id."""
    micros = (position.first_served_at - _EPOCH) // _MICROSECOND
    return base64.urlsafe_b64encode(f"{micros}.{position.id}".encode()).decode().rstrip("=")


def history_position(cursor: str) -> ServedPosition | None:
    """The position `cursor` names, or `None` when `history_cursor` does not give any such cursor."""
    try:
        decoded = base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        micros, entry_id = (int(part) for part in decoded.decode("ascii").split("."))
        position = ServedPosition(first_served_at=_EPOCH + micros * _MICROSECOND, id=entry_id)
    except (binascii.Error, UnicodeDecodeError, ValueError, OverflowError):
        return None
    if not 0 < entry_id <= _MAX_ENTRY_ID or history_cursor(position) != cursor:
        return None
    return position


def _fetchable(retention: Mapping[str, object] | None, *, now: datetime) -> bool:
    if retention is None:
        return False
    if retention.get("pinned") is True:
        return True
    held_until = retention.get("held_until")
    return isinstance(held_until, str) and datetime.fromisoformat(held_until) > now


def _export(
    card: ShareCard,
    *,
    frame: FrameRef,
    shown: ShownRevision,
    format: SlotFormat,
    bundle: bool,
    linked: bool,
    deps: SharesDeps,
) -> ComponentExportFile:
    """The card's export on `frame`, which is a target unless the card revision is stored on
    it, bundled when `bundle` is set. JSON reads the unbundled Parquet export."""
    target = None if shown.record.stored_intent.get("frame_ref") == _frame_body(frame) else frame
    return export_component_data(
        component_id=card.component_id,
        revision=card.revision,
        format="parquet" if format == "json" else format,
        bundle=bundle,
        revision_store=deps.slot_revisions,
        frame_store=deps.frame_store,
        site_url=deps.site.public_site_url,
        target_frame=target,
        release_registry=deps.release_registry if target is not None else None,
        untitled=target is not None and shown.untitled_on(target),
        linked=linked,
    )


def _frame_body(frame: FrameRef) -> dict[str, str]:
    return {"spec_id": frame.spec_id, "content_version": frame.content_version}


def _json_document(
    *,
    share: ShareRecord,
    slot: int,
    card: ShareCard,
    frame: FrameRef,
    freshness: Freshness,
    parquet: bytes,
) -> bytes:
    """The JSON body: the slot, its card and frame, the freshness, and the Parquet export's rows
    as objects, a NaN as `null` and a date as ISO 8601 text."""
    rows = pq.read_table(io.BytesIO(parquet)).to_pylist()
    document = {
        "share_id": share.id,
        "slot": slot,
        "mode": share.mode,
        "freshness": freshness,
        "component_id": card.component_id,
        "revision": card.revision,
        "frame": _frame_body(frame),
        "rows": [
            {
                column: None if isinstance(value, float) and math.isnan(value) else value
                for column, value in row.items()
            }
            for row in rows
        ],
    }
    return json.dumps(
        document, default=_json_cell, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def _json_cell(value: object) -> object:
    if isinstance(value, date | datetime):
        return value.isoformat()
    raise TypeError(f"a {type(value).__name__} cell has no JSON form")
