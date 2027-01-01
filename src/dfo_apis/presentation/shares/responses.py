from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Self

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.presentation.shares.slots import NamedFrame, SlotData
from dfo_apis.presentation.shares.visible import share_document
from dfo_apis.presentation.store.shares import Freshness, Renderings, ShareRecord
from dfo_apis.presentation.wire.path_params import (
    require_component_id,
    require_content_version,
    require_spec_id,
)
from dfo_data_tools.assembler.core.ports import FrameRef, RevisionStore
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision
from dfo_data_tools.platform.web.static_response import etag_matches

_FRESHNESS_HEADER = "x-dfo-freshness"


_CHECKED_AT_HEADER = "x-dfo-checked-at"


_SLOT_DATA_EXPOSED = f"ETag, {_FRESHNESS_HEADER}, {_CHECKED_AT_HEADER}"


# A takedown withholds any slot's reply, so a cache revalidates before each use.
_CACHE_CONTROL = "no-cache"


def renderings(share: ShareRecord, *, revision_store: RevisionStore) -> Renderings:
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


def write_response(share: ShareRecord, *, site: str | None, token: str | None = None) -> Response:
    """Browser URLs only for the public door."""
    if site is not None:
        document = locations(share, site=site)
    elif token is not None:
        document = {"id": share.id}
    else:
        document = {"id": share.id, "revision": share.revision}
    if token is not None:
        document["write_token"] = token
    headers = {"Cache-Control": "no-store"} if token is not None or site is None else None
    return JSONResponse(document, status_code=201 if token is not None else 200, headers=headers)


def _data_url(share_id: str, slot: int, *, site: str) -> str:
    return f"{site}/api/v1/presentation/shares/{share_id}/slots/{slot}/data"


def read_document(share: ShareRecord, *, site: str) -> dict[str, object]:
    return share_document(share, data_url=lambda slot: _data_url(share.id, slot, site=site))


@dataclass(frozen=True)
class SlotState:
    """`frame` is `None` for a note, `checked_at` for a snapshot or note."""

    frame: FrameRef | None
    freshness: Freshness
    checked_at: datetime | None

    @classmethod
    def of(cls, data: SlotData) -> Self:
        return cls(frame=data.frame, freshness=data.freshness, checked_at=data.checked_at)


def slot_headers(*, state: SlotState, etag: str) -> dict[str, str]:
    headers = {
        "ETag": etag,
        _FRESHNESS_HEADER: state.freshness,
        "Cache-Control": _CACHE_CONTROL,
        "Access-Control-Expose-Headers": _SLOT_DATA_EXPOSED,
    }
    if state.checked_at is not None:
        headers[_CHECKED_AT_HEADER] = state.checked_at.isoformat()
    return headers


def slot_response(
    data: SlotData,
    *,
    etag: str,
    if_none_match: str | None,
) -> Response:
    headers = slot_headers(state=SlotState.of(data), etag=etag)
    if etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    if data.file_name is not None:
        headers["Content-Disposition"] = artifact_content_disposition(data.file_name)
    return Response(content=data.body, media_type=data.media_type, headers=headers)


@dataclass(frozen=True)
class _NamedRead:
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
    """Raises:
    RequestValidationError: Half a pair of names is given, or a card without a frame.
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
    return SlotState(frame=named.frame, freshness=named.freshness, checked_at=named.checked_at)
