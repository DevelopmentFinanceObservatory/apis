from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Self

from fastapi import Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response

from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.presentation.shares.slots import NamedFrame, SlotData
from dfo_apis.presentation.store.shares import Freshness, Renderings, ShareRecord
from dfo_apis.presentation.wire.openapi_examples import (
    COMPONENT_ID,
    CONTENT_VERSION,
    REVISION,
    SPEC_ID,
)
from dfo_apis.presentation.wire.path_params import (
    require_component_id,
    require_content_version,
    require_spec_id,
)
from dfo_data_tools.assembler.core.ports import FrameRef, RevisionStore
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision
from dfo_data_tools.platform.wire.problem import PROBLEM_JSON

# The create's 404 in the OpenAPI document. `cards` belongs to this route alone, so it stands
# beside the shared `ProblemDetails` schema.
SHARE_CREATE_NOT_FOUND: dict[str, object] = {
    "description": "A card the create names does not exist (not_found), or the share would show "
    "data that was withdrawn (frame_unavailable with cause revoked).",
    "content": {
        PROBLEM_JSON: {
            "schema": {
                "allOf": [
                    {"$ref": "#/components/schemas/ProblemDetails"},
                    {
                        "type": "object",
                        "properties": {
                            "cards": {
                                "type": "array",
                                "minItems": 1,
                                "description": "The stored cards in payload.widgets that show "
                                "withdrawn data, in their order there. Absent when the withdrawn "
                                "data is outside those cards, and from any other refusal.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {
                                            "type": "string",
                                            "description": "The card's id in payload.widgets.",
                                        }
                                    },
                                    "required": ["id"],
                                },
                            }
                        },
                    },
                ]
            }
        }
    },
}

_FRESHNESS_HEADER = "x-dfo-freshness"


_CHECKED_AT_HEADER = "x-dfo-checked-at"


_SLOT_DATA_EXPOSED = f"ETag, {_FRESHNESS_HEADER}, {_CHECKED_AT_HEADER}"


_LIVE_CACHE_CONTROL = "no-cache"


_SNAPSHOT_CACHE_CONTROL = "public, max-age=300"


# A read naming a frame states the share's mode, the frame's retention and its standing in the
# slot's history as they are now, so caches revalidate it as often as a snapshot's reply and a
# takedown, an expiry or a newer frame reaches them within five minutes.
_NAMED_FRAME_CACHE_CONTROL = _SNAPSHOT_CACHE_CONTROL


def renderings(share: ShareRecord, *, revision_store: RevisionStore) -> Renderings:
    """The rendering each data card revision `share` shows recorded."""
    keys = (
        (slot.card.component_id, slot.card.revision)
        for slot in share.slots
        if slot.card is not None and slot.card.frame is not None
    )
    return {
        (component_id, revision): read_stored_revision(
            component_id=component_id, revision=revision, revision_store=revision_store
        ).frame_rendering
        for component_id, revision in dict.fromkeys(keys)
    }


def locations(share: ShareRecord, *, site: str) -> dict[str, object]:
    return {
        "id": share.id,
        "url": f"{site}/s/{share.id}",
        "embed_url": f"{site}/embed/{share.id}",
        "data_urls": [
            _data_url(share.id, slot, site=site) for slot in range(1, len(share.slots) + 1)
        ],
        "revision": share.revision,
        "latest": share.mode == "live",
    }


def _data_url(share_id: str, slot: int, *, site: str) -> str:
    return f"{site}/api/v1/presentation/shares/{share_id}/slots/{slot}/data"


def read_document(share: ShareRecord, *, site: str) -> dict[str, object]:
    return {
        "id": share.id,
        "kind": share.kind,
        "mode": share.mode,
        "title": share.title,
        "revision": share.revision,
        "slots": [
            {
                "slot": slot.slot,
                "card": (
                    {
                        "component_id": slot.card.component_id,
                        "revision": slot.card.revision,
                        "frame": (
                            {
                                "spec_id": slot.card.frame.spec_id,
                                "content_version": slot.card.frame.content_version,
                            }
                            if slot.card.frame is not None
                            else None
                        ),
                    }
                    if slot.card is not None
                    else None
                ),
                "data_url": _data_url(share.id, slot.slot, site=site),
            }
            for slot in share.slots
        ],
        "payload": share.payload,
        "created_at": share.created_at.isoformat(),
    }


def matches(if_none_match: str | None, etag: str) -> bool:
    """Whether `If-None-Match` names `etag`, compared weakly as RFC 9110 says for it."""
    if if_none_match is None:
        return False
    tags = {tag.strip().removeprefix("W/") for tag in if_none_match.split(",")}
    return "*" in tags or etag in tags


@dataclass(frozen=True)
class SlotState:
    """What a slot serves: the frame (`None` for a note's card), its freshness, and when a live
    slot's check ran (`None` for a snapshot or a note)."""

    frame: FrameRef | None
    freshness: Freshness
    checked_at: datetime | None

    @classmethod
    def of(cls, data: SlotData) -> Self:
        return cls(frame=data.frame, freshness=data.freshness, checked_at=data.checked_at)


def slot_headers(
    share: ShareRecord, *, state: SlotState, etag: str, named: bool = False
) -> dict[str, str]:
    """A slot reply's headers. `named` marks a read that named its frame."""
    if named:
        cache_control = _NAMED_FRAME_CACHE_CONTROL
    elif share.mode == "live":
        cache_control = _LIVE_CACHE_CONTROL
    else:
        cache_control = _SNAPSHOT_CACHE_CONTROL
    headers = {
        "ETag": etag,
        _FRESHNESS_HEADER: state.freshness,
        "Cache-Control": cache_control,
        "Access-Control-Expose-Headers": _SLOT_DATA_EXPOSED,
    }
    if state.checked_at is not None:
        headers[_CHECKED_AT_HEADER] = state.checked_at.isoformat()
    return headers


def slot_response(
    data: SlotData,
    *,
    share: ShareRecord,
    etag: str,
    if_none_match: str | None,
    named: bool = False,
) -> Response:
    """A slot read's reply: its freshness, caching and strong ETag, 304 when `If-None-Match`
    names that ETag."""
    headers = slot_headers(share, state=SlotState.of(data), etag=etag, named=named)
    if matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    if data.file_name is not None:
        headers["Content-Disposition"] = artifact_content_disposition(data.file_name)
    return Response(content=data.body, media_type=data.media_type, headers=headers)


_FRAME_QUERY_DESCRIPTION = (
    "with spec_id and content_version both set, serve the slot on that frame, one the share's "
    "history lists for the slot's card, as the history's frame states it"
)


type SpecIdQuery = Annotated[
    str | None, Query(description=_FRAME_QUERY_DESCRIPTION, openapi_examples=SPEC_ID)
]


type ContentVersionQuery = Annotated[
    str | None, Query(description=_FRAME_QUERY_DESCRIPTION, openapi_examples=CONTENT_VERSION)
]


type CardIdQuery = Annotated[
    str | None,
    Query(
        description="with revision, spec_id and content_version, serve the frame only while "
        "the slot holds this card, as the slot's card read states its component_id",
        openapi_examples=COMPONENT_ID,
    ),
]


type RevisionQuery = Annotated[
    int | None,
    Query(
        ge=1,
        description="with component_id, spec_id and content_version, serve the frame only "
        "while the slot holds this card revision, as the slot's card read states its revision",
        openapi_examples=REVISION,
    ),
]


@dataclass(frozen=True)
class _NamedRead:
    """What a slot read names: a frame, and the card it was given the frame for, when named."""

    frame: FrameRef
    card: tuple[str, int] | None


def _missing(name: str, msg: str) -> RequestValidationError:
    return RequestValidationError(
        [{"type": "missing", "loc": ("query", name), "msg": msg, "input": None}]
    )


def named_read(
    spec_id: str | None,
    content_version: str | None,
    component_id: str | None,
    revision: int | None,
) -> _NamedRead | None:
    """The frame a slot read's `spec_id` and `content_version` name, with the card its
    `component_id` and `revision` name, or `None` when it names none.

    Raises:
        RequestValidationError: One of `spec_id` and `content_version` is given without the
            other, one of `component_id` and `revision` without the other, or a card without a
            frame.
        PathParamInvalid: An id is not well formed.
    """
    if (component_id is None) != (revision is None):
        missing = "component_id" if component_id is None else "revision"
        raise _missing(missing, "component_id and revision name a card together")
    if spec_id is None and content_version is None:
        if component_id is not None:
            raise _missing("spec_id", "a card is named with the frame it was served on")
        return None
    if spec_id is None or content_version is None:
        missing = "spec_id" if spec_id is None else "content_version"
        raise _missing(missing, "spec_id and content_version name a frame together")
    frame = FrameRef(
        spec_id=require_spec_id(spec_id), content_version=require_content_version(content_version)
    )
    if component_id is None or revision is None:
        return _NamedRead(frame=frame, card=None)
    return _NamedRead(frame=frame, card=(require_component_id(component_id), revision))


def named_state(named: NamedFrame) -> SlotState:
    """What a read naming a frame the slot served serves."""
    return SlotState(frame=named.frame, freshness=named.freshness, checked_at=None)
