"""What a share's slot serves: its data on the right frame, and the history of frames served.

A snapshot serves its recorded frame. A live slot the pass keeps serves its stored check, and no
read asks for newer data. Any other live slot moves to none and serves its last frame `stale`. A
slot's data and card reads choose the frame through `serve_on_slot_frame`, so they agree. A read
naming a frame serves only a frame the slot's current card has recorded.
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

from dfo_apis.datasets.serving.builds.frame_record import V2RecordUnreadable
from dfo_apis.datasets.serving.builds.share_holds import slot_pass_keeps
from dfo_apis.presentation.reads import retention as frame_retentions
from dfo_apis.presentation.reads.retention import (
    RetentionUnreadable,
    frame_standing,
    stated_retention,
)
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
HISTORY_PAGE_MAX = 500
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_MAX_ENTRY_ID = 2**63 - 1


class ShareSlotEmpty(Exception):
    """Maps to 404 `not_found`."""

    def __init__(self, *, share_id: str, slot: int) -> None:
        self.share_id = share_id
        self.slot = slot
        super().__init__(f"share {share_id!r} shows no card in slot {slot}")


class FrameNotServed(Exception):
    """Also raised when the read names a card the slot does not have now. Maps to 404
    `frame_not_served`.
    """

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
    """A dataset file read can renew a frame past only its `held_until` while the bytes exist. Maps
    to 410 `frame_expired`.
    """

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
    """Maps to retryable 503 `service_unavailable`."""

    def __init__(self) -> None:
        super().__init__("this deployment cannot read frame retention; retry")


@dataclass(frozen=True)
class NamedFrame:
    """`current` while the slot's newest entry, `ended` on a slot nothing updates, `stale` once the
    slot has shown something since.
    """

    frame: FrameRef
    freshness: Freshness
    checked_at: datetime | None
    retention: dict[str, object]


@dataclass(frozen=True)
class SlotData:
    body: bytes
    media_type: str
    file_name: str | None
    frame: FrameRef | None
    freshness: Freshness
    checked_at: datetime | None


@dataclass(frozen=True)
class SlotServed[T]:
    drawn: T
    frame: FrameRef
    freshness: Freshness
    checked_at: datetime | None


def slot_card(share: ShareRecord, slot: int) -> ShareCard:
    """Raises:
    ShareSlotEmpty: No such slot, or it has no card.
    """
    if 1 <= slot <= len(share.slots):
        card = share.slots[slot - 1].card
        if card is not None:
            return card
    raise ShareSlotEmpty(share_id=share.id, slot=slot)


def shown_card(share: ShareRecord, slot: int, *, deps: SharesDeps) -> ShareCard:
    """Raises:
    ShareSlotEmpty: No such slot, it has no card, or its card is withdrawn.
    """
    card = slot_card(share, slot)
    causes = deps.share_store.slot_withdrawals(share_id=share.id, slot=slot, card=card)
    if any(map(hides_v1_drawing, causes)):
        raise ShareSlotEmpty(share_id=share.id, slot=slot)
    return card


def withheld(frame: FrameRef | None, *, deps: SharesDeps) -> bool:
    """For a read that can serve another frame or refuse."""
    try:
        if frame is not None:
            deps.check_frame(frame)
    except FrameUnavailable:
        return True
    return False


@dataclass(frozen=True)
class ShownRevision:
    """The revision and the written-on frame's standing are each read once, so a reply and its ETag
    agree on the title.
    """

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
        """A snapshot from a live share, or an imported one, can show another frame."""
        body = cast("Mapping[str, str] | None", self.record.stored_intent.get("frame_ref"))
        return FrameRef(**body) if body is not None else None

    @cached_property
    def _source_withheld(self) -> bool:
        return withheld(self._written_on, deps=self.deps)

    def untitled_on(self, frame: FrameRef | None) -> bool:
        """A title written on another frame, which may be withdrawn, can state a figure of it."""
        return frame is not None and frame != self._written_on and self._source_withheld


def serving_frame(*, share: ShareRecord, slot: int, card: ShareCard, deps: SharesDeps) -> FrameRef:
    """`card.frame` must be set."""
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
    """Draw `card` on the slot's current frame, falling back on a live slot to the card's frame
    `stale`, and record the frame served unless the pass keeps the slot.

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
    """The check a live slot's read serves. A check that knew of newer data gives no time."""
    return _live_slot_check(share=share, slot=slot, card=card, deps=deps)[0]


def _live_slot_check(
    *, share: ShareRecord, slot: int, card: ShareCard, deps: SharesDeps
) -> tuple[SlotCheck, bool]:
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
    """Falls back to the card's frame when drawing fails: `stale`, or `ended` with no time."""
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
    """The named frame with its freshness and retention.

    Raises:
        FrameNotServed: The slot's history has no entry of `card` on `frame`, or `named_card` is
            not `card`.
        FrameUnavailable: `frame` is withdrawn or refused.
        FrameExpired: `frame` is past retention.
        RetentionUnavailable: Retention cannot be read.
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
    """Records nothing."""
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
    """Serve the slot's rows in `format` and record the frame served, unless `named` is given.
    `bundle` must be false for `json`.

    Raises:
        ComponentHoldsNoData: The card is a note or shows no data values.
        Any refusal of the card's export.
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
    """Serve the slot's card drawn on the frame the slot serves, or on `named`'s, recording nothing
    then.

    Raises:
        FrameUnavailable: The frame it serves was taken down.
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
    """The card's stored read loads no frame, so this read is what refuses taken down values.

    Raises:
        FrameUnavailable: `frame` was taken down (`revoked`).
        RetentionUnavailable: The standing cannot be read and the card or slot was withdrawn for a
            takedown.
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
    """The caller adds the frame's retention."""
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
    """Retention is read once per distinct frame."""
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
    """Unpadded URL-safe base64 of the last entry's `first_served_at` in microseconds and its id."""
    micros = (position.first_served_at - _EPOCH) // _MICROSECOND
    return base64.urlsafe_b64encode(f"{micros}.{position.id}".encode()).decode().rstrip("=")


def history_position(cursor: str) -> ServedPosition | None:
    """`None` for a cursor `history_cursor` would not give."""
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
    """A NaN is `null` and a date ISO 8601 text."""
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
