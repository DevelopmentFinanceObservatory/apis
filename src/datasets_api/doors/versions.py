"""The versions door serves `GET /api/datasets/{id}/versions?limit=&cursor=`, one page of a
`spec_` dataset's stored versions, newest first. It is open to every caller.

The path id resolves to the served ids the registry binds to it, and versions recorded under
the posted id itself list too, as the snapshot door reads a version
(`doors.snapshot.read_under_served_id`). A version recorded under several of those ids lists
once. An unregistered id refuses `spec_not_found` (404), and a quarantined path id, or a
quarantined served id bound to it, refuses `identity_quarantined`. A version revoked, or whose
base version is revoked, under any of those ids is left out of the list, since a revocation
takes a version down everywhere and the snapshot and files doors refuse it.

Each version states its `rendering`: `plain` for a raw version, `groupby` with the `groupby` a
collapse was summed by, `without_party_totals` for a party-totals cut that sums nothing, and
`not_recorded` for a derived version with no linked file recording its options. A version
whose frame leaves party totals out says so in `without_party_totals`. The options are read as
the frame refresh reads them (`datasets_api.recorded_rendering`). The page's
`enrichment_stamp` is the serving code index's `enrichment_digest`, the one a current
party-kind file in a manifest carries as its own `enrichment_stamp`. Each version carries the
stamp a party-kind file of it rendered now carries: none when its frame holds no party role
(`ListedVersion.holds_party_role` is `False`), and that digest otherwise.

`limit` runs from 1 to `VERSIONS_PAGE_MAX` and defaults to `VERSIONS_PAGE_DEFAULT`. The cursor
holds the last listed version's `recorded_at` and `content_version`, the list's sort key, and
the next page starts after it, so a version recorded between two page reads lists on no later
page of that walk. A cursor is bound to the path id, and one that does not decode or was issued
for another id refuses `request_invalid` at `/cursor`. `complete` is true on the page that
reaches the end of the list, and `next_cursor` is null there.

The door also serves `GET /api/datasets/{id}/renderings/{content_version}`, the row naming the
frame `{id, content_version}`, written with the link of its file or by a mint
(`datasets_api.rendering_names`): the dataset
version it was read from, the rendering members it was named by, and the artifact digest and
enrichment stamp the name holds. A pair no mint named refuses `snapshot_not_found` (404), and a
pair whose dataset version, or its base version, is revoked under the id refuses
`snapshot_revoked` (410), as the snapshot door does. The route reads the pair as posted, with no
registry read, and is open to every caller, as the list is.

Reads run on the surface's read executor, and a full executor refuses retryable
`service_unavailable` (503). The door mounts before the snapshot door, whose
`GET /api/datasets/{id}/{content_version}` would otherwise read `versions` as a content
version (`datasets_api.app`).
"""

from __future__ import annotations

import base64
import binascii
import functools
import hashlib
import json
import logging
from datetime import datetime
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_serializer,
    model_serializer,
)

from dataset_store.snapshot import SnapshotNotFound, SnapshotReader, SnapshotRevoked

# Register the route converter before building routes.
from datasets_api import routing  # noqa: F401
from datasets_api.backpressure import Backpressure
from datasets_api.codes_snapshot import SpecNotFound
from datasets_api.deps import DepsCell
from datasets_api.headers import no_store_headers
from datasets_api.mint_models import GroupbyOptions
from datasets_api.recorded_rendering import recorded_minting
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.subject_ids import served_subject_ids
from datasets_api.timings import door_call, run_with_timings
from datasets_api.versions import ListedVersion, VersionLister, VersionsPageKey
from dfo_platform.doors import DoorContribution, route_registry_endpoints
from dfo_platform.problem import Refusal
from spec_registry import IdentityQuarantined
from spec_registry.reader import SpecReader

logger = logging.getLogger(__name__)

VERSIONS_PAGE_DEFAULT: Final = 100
VERSIONS_PAGE_MAX: Final = 500

_CURSOR_DIGEST_CHARS: Final = 16


class VersionsRequestInvalid(Refusal):
    """A `limit` out of range, or a cursor that does not decode or belongs to another id. Maps
    to `request_invalid` (400) at the parameter it names."""

    code = "request_invalid"

    def __init__(self, pointer: str, detail: str) -> None:
        self.pointer = pointer
        self.detail = detail
        super().__init__(detail)


class VersionsBackpressure(Backpressure):
    """A full read executor maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the versions door is at its concurrent-read capacity right now; retry"


class DatasetVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_version: str
    base_content_version: str | None = Field(
        description=(
            "the raw version a derived version (a full groupby collapse, a party-totals cut, "
            "or both) was rendered from. Null on every other version"
        )
    )
    rendering: Literal["plain", "groupby", "without_party_totals", "not_recorded"] = Field(
        description=(
            "plain: a raw version, which is also what a groupby sum or a party-totals cut "
            "that left the frame unchanged is stored under. groupby: a collapse, summed by "
            "`groupby`, of the frame or of its party-totals cut when `without_party_totals` "
            "is true. without_party_totals: the frame without its party totals, unsummed. "
            "not_recorded: a derived version with no linked file recording its options"
        )
    )
    groupby: GroupbyOptions | None = Field(
        description=(
            "the groupby a collapse was summed by, as its file's rendering records it. Null "
            "unless `rendering` is groupby"
        )
    )
    without_party_totals: bool = Field(
        default=False,
        description=(
            "true when the derived version's frame leaves out the group totals of its open "
            "party roles, as its file's rendering records it. Absent when false"
        ),
    )
    enrichment_stamp: str | None = Field(
        default=None,
        description=(
            "the `enrichment_stamp` a file of this version holding party-kind cells, rendered "
            "now, carries (`ArtifactEntryModel.enrichment_stamp`): the answering code index's "
            "digest, the page's `enrichment_stamp`, when the version's frame holds a party "
            "role. Absent when it holds none, since a file of it then holds no party-kind cell "
            "and carries no stamp under any code index. A version that stored neither an "
            "output profile nor a party-free link lists the digest"
        ),
    )

    @model_serializer(mode="wrap")
    def _optional_members_when_set(self, handler: SerializerFunctionWrapHandler):
        """Leave a false `without_party_totals` and a null `enrichment_stamp` out, so a version
        that keeps its party totals or holds no party role lists without the field."""
        dumped = handler(self)
        if not self.without_party_totals:
            dumped.pop("without_party_totals", None)
        if self.enrichment_stamp is None:
            dumped.pop("enrichment_stamp", None)
        return dumped

    @field_serializer("groupby")
    def _groupby_as_recorded(self, groupby: GroupbyOptions | None):
        """Leave unset members out, as the rendering a mint records does
        (`render.artifact_rendering`), so the value equals the `groupby` the mint was sent."""
        return None if groupby is None else groupby.model_dump(mode="json", exclude_none=True)


class DatasetVersionsPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    spec_id: str
    enrichment_stamp: str = Field(
        description=(
            "the digest of the party kinds, classes and whole-total markers the answering code "
            "index holds, the one a file rendered now carries "
            "(`ArtifactEntryModel.enrichment_stamp`). An analysis root frame naming a file "
            "that asks for a party-kind column adds it to its name beside the render format, "
            "so a frame named under another stamp or format does not match"
        )
    )
    versions: list[DatasetVersion] = Field(
        description="stored versions that are not revoked, newest first"
    )
    next_cursor: str | None = Field(
        description="continues the list after this page's last version; null when complete"
    )
    complete: bool = Field(description="true when this page reaches the end of the list")


class RenderingNameModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    frame_version: str = Field(
        description=(
            "the content_version a frame read from the artifact is held under: the version's own "
            "content_version for a rendering with no columns, groupby or party-totals cut, else "
            "`cv_` and 32 hex digits of the SHA-256 of its rendering, digest and stamp"
        )
    )
    content_version: str = Field(description="the dataset version the mint's manifest named")
    rendering: dict[str, object] = Field(
        description=(
            "the members of the artifact's rendering the name was computed from: `columns`, "
            "`groupby` and a true `without_party_totals`, each absent when unset"
        )
    )
    artifact_digest: str | None = Field(
        description="the digest of the file the frame is read from; null for the version's own pair"
    )
    enrichment_stamp: str | None = Field(
        description=(
            "the file's enrichment_stamp when its columns ask for a party's kind, class or whole "
            "cells and it carries one; null otherwise"
        )
    )
    created_at: datetime = Field(description="when the first mint to list the rendering named it")


class RenderingNotNamed(SnapshotNotFound):
    """No mint named the frame pair `{id, content_version}`. Maps to `snapshot_not_found`
    (404)."""

    def __init__(self, *, id: str, content_version: str) -> None:
        super().__init__(id=id, content_version=content_version)
        self.detail = f"no mint named the frame pair {id!r} at {content_version!r}"


def read_rendering_name(
    *,
    id: str,
    content_version: str,
    version_lister: VersionLister,
    snapshot_reader: SnapshotReader,
) -> RenderingNameModel:
    """The row a mint recorded naming the frame `{id, content_version}`, while the dataset
    version it names is served.

    Raises:
        RenderingNotNamed: No mint named the pair.
        SnapshotRevoked: The dataset version the row names, or its base version, is revoked
            under `id`, as the snapshot door refuses it.
    """
    name = version_lister.read_rendering_name(id, content_version)
    if name is None or name.created_at is None:
        raise RenderingNotNamed(id=id, content_version=content_version)
    state = snapshot_reader.read_version_state(id, name.content_version)
    if state is not None and state.revocation is not None:
        raise SnapshotRevoked(
            id=id, content_version=name.content_version, reason=state.revocation.reason
        )
    return RenderingNameModel(
        spec_id=name.spec_id,
        frame_version=name.frame_version,
        content_version=name.content_version,
        rendering=dict(name.rendering),
        artifact_digest=name.artifact_digest,
        enrichment_stamp=name.enrichment_stamp,
        created_at=name.created_at,
    )


def read_versions_page(
    *,
    id: str,
    limit: int,
    cursor: str | None,
    spec_reader: SpecReader,
    version_lister: VersionLister,
    enrichment_stamp: str,
) -> DatasetVersionsPage:
    """One page of the versions `id` serves, newest first, revoked versions left out, under
    the serving code index's `enrichment_stamp`.

    Raises:
        VersionsRequestInvalid: `limit` is out of range, or `cursor` does not decode or
            belongs to another id.
        SpecNotFound: `id` is not registered.
        IdentityQuarantined: `id`, or a served id bound to it, is quarantined.
    """
    if not 1 <= limit <= VERSIONS_PAGE_MAX:
        raise VersionsRequestInvalid("/limit", f"limit must be between 1 and {VERSIONS_PAGE_MAX}")
    binding = _cursor_binding(id)
    after = _decode_cursor(cursor, binding) if cursor is not None else None
    subject_ids = served_subject_ids(id, spec_reader=spec_reader)
    # One more row than the page says whether the list continues past it.
    listed = version_lister.list_servable_versions(subject_ids, after=after, limit=limit + 1)
    page, complete = listed[:limit], len(listed) <= limit
    return DatasetVersionsPage(
        spec_id=id,
        enrichment_stamp=enrichment_stamp,
        versions=[_dataset_version(version, enrichment_stamp=enrichment_stamp) for version in page],
        next_cursor=None if complete else _encode_cursor(binding, page[-1]),
        complete=complete,
    )


def _dataset_version(version: ListedVersion, *, enrichment_stamp: str) -> DatasetVersion:
    minting = (
        recorded_minting(version.renderings) if version.base_content_version is not None else None
    )
    if version.base_content_version is None:
        rendering = "plain"
    elif minting is None:
        rendering = "not_recorded"
    else:
        rendering = "groupby" if minting.groupby is not None else "without_party_totals"
    return DatasetVersion(
        content_version=version.content_version,
        base_content_version=version.base_content_version,
        rendering=rendering,
        groupby=minting.groupby if minting is not None else None,
        without_party_totals=minting is not None and minting.without_party_totals,
        enrichment_stamp=None if version.holds_party_role is False else enrichment_stamp,
    )


def _cursor_binding(id: str) -> str:
    return hashlib.sha256(id.encode()).hexdigest()[:_CURSOR_DIGEST_CHARS]


def _encode_cursor(binding: str, last: ListedVersion) -> str:
    """Unpadded base64url over `{"b": binding, "t": recorded_at, "v": content_version}`, the
    last version a page listed."""
    payload = {"b": binding, "t": last.recorded_at.isoformat(), "v": last.content_version}
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str, binding: str) -> VersionsPageKey:
    """The sort key of the last version the cursor's page listed."""
    try:
        payload = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise VersionsRequestInvalid("/cursor", "the cursor does not decode") from None
    if not isinstance(payload, dict):
        raise VersionsRequestInvalid("/cursor", "the cursor does not decode")
    recorded_at, content_version = payload.get("t"), payload.get("v")
    if not isinstance(recorded_at, str) or not isinstance(content_version, str):
        raise VersionsRequestInvalid("/cursor", "the cursor does not decode")
    try:
        at = datetime.fromisoformat(recorded_at)
    except ValueError:
        raise VersionsRequestInvalid("/cursor", "the cursor does not decode") from None
    if payload.get("b") != binding:
        raise VersionsRequestInvalid("/cursor", "the cursor belongs to another dataset")
    return VersionsPageKey(recorded_at=at, content_version=content_version)


def build_versions_door(*, deps: DepsCell) -> DoorContribution:
    """Build the versions door over the surface's dependency cell. Reads run on the read
    executor."""
    router = APIRouter()

    @router.get("/api/datasets/{id:dfo_spec_id}/versions", response_model=DatasetVersionsPage)
    async def list_versions(
        id: str,
        limit: Annotated[
            int,
            # Declared for the OpenAPI document only. `read_versions_page` enforces the range,
            # so an out-of-range value keeps its `request_invalid` refusal and `/limit` pointer.
            Query(json_schema_extra={"minimum": 1, "maximum": VERSIONS_PAGE_MAX}),
        ] = VERSIONS_PAGE_DEFAULT,
        cursor: str | None = None,
    ) -> JSONResponse:
        current = deps.get()
        with door_call("versions", logger=logger) as call:
            page = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    read_versions_page,
                    call.timings,
                    id=id,
                    limit=limit,
                    cursor=cursor,
                    spec_reader=current.spec_reader,
                    version_lister=current.version_lister,
                    enrichment_stamp=current.code_index.enrichment_digest,
                ),
                refuse=VersionsBackpressure,
            )
        return JSONResponse(
            page.model_dump(mode="json"),
            headers=no_store_headers(server_timing=call.server_timing),
        )

    @router.get(
        "/api/datasets/{id:dfo_spec_id}/renderings/{content_version}",
        response_model=RenderingNameModel,
    )
    async def get_rendering_name(id: str, content_version: str) -> JSONResponse:
        current = deps.get()
        with door_call("renderings", logger=logger) as call:
            name = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    read_rendering_name,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    version_lister=current.version_lister,
                    snapshot_reader=current.snapshot_reader,
                ),
                refuse=VersionsBackpressure,
            )
        return JSONResponse(
            name.model_dump(mode="json"),
            headers=no_store_headers(server_timing=call.server_timing),
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.snapshot"),
        classify=classify_datasets_refusal,
        exception_types=(
            VersionsRequestInvalid,
            SpecNotFound,
            # The path id resolves through the spec registry, which raises it for a quarantined
            # path id or served id bound to it.
            IdentityQuarantined,
            VersionsBackpressure,
            RenderingNotNamed,
            SnapshotRevoked,
        ),
        endpoint_exemplars={
            "datasets.snapshot": (
                VersionsRequestInvalid("/cursor", "exemplar"),
                SpecNotFound(id="spec_exemplar"),
                IdentityQuarantined(subject_id="spec_exemplar", id_kind="spec"),
                VersionsBackpressure(),
                RenderingNotNamed(id="spec_exemplar", content_version="cv_exemplar"),
                SnapshotRevoked(id="spec_exemplar", content_version="cv_exemplar", reason=None),
            )
        },
    )


__all__ = [
    "VERSIONS_PAGE_DEFAULT",
    "VERSIONS_PAGE_MAX",
    "DatasetVersion",
    "DatasetVersionsPage",
    "RenderingNameModel",
    "RenderingNotNamed",
    "VersionsBackpressure",
    "VersionsRequestInvalid",
    "build_versions_door",
    "read_rendering_name",
    "read_versions_page",
]
