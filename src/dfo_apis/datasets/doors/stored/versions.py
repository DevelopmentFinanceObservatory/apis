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
the frame refresh reads them (`dfo_apis.datasets.render.recorded_rendering`). The page's
`enrichment_stamp` is the serving code index's `enrichment_digest`, the one a current
party-kind file in a manifest includes as its `enrichment_stamp`. Each version includes the
stamp a party-kind file of it rendered includes: none when its frame has no party role
(`ListedVersion.holds_party_role` is `False`), and that digest otherwise.

`limit` runs from 1 to `VERSIONS_PAGE_MAX` and defaults to `VERSIONS_PAGE_DEFAULT`. The cursor
has the last listed version's `recorded_at` and `content_version`, the list's sort key, and
the next page starts after it, so a version recorded between two page reads lists on no later
page of that walk. A cursor is bound to the path id, and one that does not decode or was issued
for another id refuses `request_invalid` at `/cursor`. `complete` is true on the page that
reaches the end of the list, and `next_cursor` is null there.

The door also serves `GET /api/datasets/{id}/renderings/{content_version}`, the row naming the
frame `{id, content_version}`, written with the link of its file or by a mint
(`dfo_apis.datasets.versions.storage.rendering_names`): the dataset version it was read from, the rendering members it
was named by, the artefact digest and enrichment stamp the name records, and the whole rendering
the version store records for the link of that file (`artifact_rendering`), an incomplete
twin's `metadata` marker included. It answers only while the name is current: the file is
linked under the version with a pinned or unexpired working location, as a snapshot read judges
servability (`select_servable_locations`), whether or not a snapshot lists it. A file that aged
out, or whose link a later render replaced under a new digest, which happens only once the old
file aged out (`version_store.insert_artifact`), refuses `artifact_expired` (410), the code the
snapshot door answers for files that cannot be served. The route never answers another file for the
row. A version's pair names the version's frame, which no one file has, so it answers with
no file while the version is stored and not revoked, whether or not a row names it. Any other
pair no mint named refuses `snapshot_not_found` (404), as does a row whose dataset version is not
stored, and a pair whose dataset version, or its base version, is revoked under the id or a
served id bound to it refuses `snapshot_revoked` (410), as the snapshot door does. The route reads
the row and the version under the pair as posted, and reads the registry only for the served ids
whose revocations it honours, so an unregistered id refuses `spec_not_found` (404) and a
quarantined one `identity_quarantined`. It is open to every caller, as the list is. It is a lookup and logs no
`datasets.delivery` line.

Reads run on the surface's read executor, and a full executor refuses retryable
`service_unavailable` (503). The door mounts before the snapshot door, whose
`GET /api/datasets/{id}/{content_version}` would otherwise read `versions` as a content
version (`dfo_apis.datasets.doors.surface`).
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

# Register the route converter before building routes.
from dfo_apis.datasets.doors import routing  # noqa: F401
from dfo_apis.datasets.doors.examples import VERSIONS_LIMIT, ContentVersionPath, SpecIdPath
from dfo_apis.datasets.doors.headers import no_store_headers
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.frames.frame_name import METADATA_KEY, link_name
from dfo_apis.datasets.models.options import GroupbyOptions
from dfo_apis.datasets.render.recorded_rendering import recorded_minting
from dfo_apis.datasets.runtime.timings import door_call, run_with_timings
from dfo_apis.datasets.wire.codes.snapshot import ArtifactExpired, SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.datasets.wire.records.versions import (
    ListedVersion,
    RenderingName,
    VersionLister,
    VersionsPageKey,
)
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    select_servable_locations,
)
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints
from dfo_data_tools.platform.wire import json_text
from dfo_data_tools.platform.wire.problem import Refusal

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
        that keeps its party totals or has no party role lists without the field."""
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
    artifact_rendering: dict[str, object] | None = Field(
        description=(
            "the whole rendering the version store records for the link of the file "
            "`artifact_digest` names under `content_version`: `format`, `bundle`, `layout`, "
            "`columns` and every other member, an incomplete twin's `metadata` marker "
            "included. Null for the version's own pair"
        )
    )
    current: Literal[True] = Field(
        description=(
            "always true on a 200. For the version's own pair the route checked that the "
            "version is stored and not revoked under the id or a served id bound to it. For "
            "any other name it checked that, and that the file `artifact_digest` names is "
            "linked under `content_version` with a pinned or unexpired working location. A "
            "name whose file aged out or was replaced under a new digest refuses "
            "`artifact_expired` (410)"
        ),
    )
    created_at: datetime | None = Field(
        description=(
            "when the first mint to list the rendering named it; null for a version's own pair "
            "no row names"
        )
    )


class RenderingNotNamed(SnapshotNotFound):
    """No mint named the frame pair `{id, content_version}`. Maps to `snapshot_not_found`
    (404)."""

    def __init__(self, *, id: str, content_version: str) -> None:
        super().__init__(id=id, content_version=content_version)
        self.detail = f"no mint named the frame pair {id!r} at {content_version!r}"


class RenderingVersionNotStored(SnapshotNotFound):
    """A row identifies the frame pair `{id, frame_version}` under a dataset version `id` does not
    store. Maps to `snapshot_not_found` (404)."""

    def __init__(self, *, id: str, frame_version: str, content_version: str) -> None:
        super().__init__(id=id, content_version=content_version)
        self.detail = (
            f"the frame pair {id!r} at {frame_version!r} names the dataset version "
            f"{content_version!r}, which {id!r} does not store"
        )


class RenderingFileGone(ArtifactExpired):
    """The file named by a frame is not the file its dataset version links for its
    rendering: it aged out, or a later render replaced the link under a new digest.
    Maps to `artifact_expired` (410)."""

    def __init__(self, *, name: RenderingName) -> None:
        super().__init__(id=name.spec_id, content_version=name.content_version)
        self.detail = (
            f"the frame pair {name.spec_id!r} at {name.frame_version!r} names the file "
            f"{name.artifact_digest!r}, which {name.content_version!r} no longer links with a "
            "servable location; mint the rendering again"
        )


def read_rendering_name(
    *,
    id: str,
    content_version: str,
    spec_reader: SpecReader,
    version_lister: VersionLister,
    snapshot_reader: SnapshotReader,
    now: datetime,
) -> RenderingNameModel:
    """The row a mint recorded naming the frame `{id, content_version}`, with the rendering of
    the file it names, while that file is servable at `now` and the dataset version it names is
    served. A version's pair answers the version, with no file, whether or not a row names
    it. Revocations under `id` and every served id bound to it count
    (`served_subject_ids`), as the snapshot door honours them.

    Raises:
        SpecNotFound: `id` is not registered.
        IdentityQuarantined: `id`, or a served id bound to it, is quarantined.
        RenderingNotNamed: No mint named the pair, and it is no stored version's pair.
        RenderingVersionNotStored: The dataset version the row names is not stored under `id`.
        SnapshotRevoked: The dataset version the row names, or its base version, is revoked
            under `id` or a served id bound to it, as the snapshot door refuses it.
        RenderingFileGone: The file the row names is not linked under its version with
            a servable location.
    """
    subject_ids = served_subject_ids(id, spec_reader=spec_reader)
    name = version_lister.read_rendering_name(id, content_version)
    if name is not None and name.created_at is None:
        name = None
    version = name.content_version if name is not None else content_version
    state = snapshot_reader.read_version_state(id, version, revoked_under=subject_ids)
    if state is None:
        if name is None:
            raise RenderingNotNamed(id=id, content_version=content_version)
        raise RenderingVersionNotStored(
            id=id, frame_version=content_version, content_version=version
        )
    if state.revocation is not None:
        raise SnapshotRevoked(id=id, content_version=version, reason=state.revocation.reason)
    if name is None:
        return RenderingNameModel(
            spec_id=id,
            frame_version=content_version,
            content_version=content_version,
            rendering={},
            artifact_digest=None,
            enrichment_stamp=None,
            artifact_rendering=None,
            current=True,
            created_at=None,
        )
    artifact_rendering: dict[str, object] | None = None
    if name.artifact_digest is not None:
        linked = _named_file(name, select_servable_locations(state.locations, now=now))
        if linked is None:
            raise RenderingFileGone(name=name)
        artifact_rendering = dict(linked.rendering)
    return RenderingNameModel(
        spec_id=name.spec_id,
        frame_version=name.frame_version,
        content_version=name.content_version,
        rendering=dict(name.rendering),
        artifact_digest=name.artifact_digest,
        enrichment_stamp=name.enrichment_stamp,
        artifact_rendering=artifact_rendering,
        current=True,
        created_at=name.created_at,
    )


def _named_file(
    name: RenderingName, servable: list[StoredArtifactLocation]
) -> StoredArtifactLocation | None:
    """The servable location of the file named by `name` whose link's rendering gives `name`
    (`frame_name.link_name`), a complete rendering before an incomplete twin of the same bytes,
    else the first in reading order. `None` when no servable link of the file gives it."""
    named = [location for location in servable if _gives(location, name)]
    complete = [location for location in named if METADATA_KEY not in location.rendering]
    return next(iter(complete or named), None)


def _gives(location: StoredArtifactLocation, name: RenderingName) -> bool:
    """Whether the link of `location` is the file named by `name` and its rendering, read under
    `name`'s stamp, gives `name`'s frame version."""
    if location.artifact_digest != name.artifact_digest:
        return False
    given = link_name(
        spec_id=name.spec_id,
        content_version=name.content_version,
        rendering=location.rendering,
        artifact_digest=location.artifact_digest,
        enrichment_stamp=name.enrichment_stamp,
    )
    return given is not None and given.frame_version == name.frame_version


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
    # One more row than the page indicates whether the list continues past it.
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
        payload = json_text.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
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
        id: SpecIdPath,
        limit: Annotated[
            int,
            # Declared for the OpenAPI document only. `read_versions_page` enforces the range,
            # so an out-of-range value keeps its `request_invalid` refusal and `/limit` pointer.
            Query(
                json_schema_extra={"minimum": 1, "maximum": VERSIONS_PAGE_MAX},
                openapi_examples=VERSIONS_LIMIT,
            ),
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
    async def get_rendering_name(
        id: SpecIdPath, content_version: ContentVersionPath
    ) -> JSONResponse:
        current = deps.get()
        with door_call("renderings", logger=logger) as call:
            name = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    read_rendering_name,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    spec_reader=current.spec_reader,
                    version_lister=current.version_lister,
                    snapshot_reader=current.snapshot_reader,
                    now=current.now(),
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
            RenderingVersionNotStored,
            SnapshotRevoked,
            RenderingFileGone,
        ),
        endpoint_exemplars={
            "datasets.snapshot": (
                VersionsRequestInvalid("/cursor", "exemplar"),
                SpecNotFound(id="spec_exemplar"),
                IdentityQuarantined(subject_id="spec_exemplar", id_kind="spec"),
                VersionsBackpressure(),
                RenderingNotNamed(id="spec_exemplar", content_version="cv_exemplar"),
                RenderingVersionNotStored(
                    id="spec_exemplar", frame_version="cv_exemplar", content_version="cv_exemplar"
                ),
                SnapshotRevoked(id="spec_exemplar", content_version="cv_exemplar", reason=None),
                RenderingFileGone(
                    name=RenderingName(
                        spec_id="spec_exemplar",
                        frame_version="cv_exemplar",
                        content_version="cv_exemplar",
                        rendering={},
                        artifact_digest="sha256:exemplar",
                        enrichment_stamp=None,
                    )
                ),
            )
        },
    )


__all__ = [
    "VERSIONS_PAGE_DEFAULT",
    "VERSIONS_PAGE_MAX",
    "DatasetVersion",
    "DatasetVersionsPage",
    "RenderingFileGone",
    "RenderingNameModel",
    "RenderingNotNamed",
    "RenderingVersionNotStored",
    "VersionsBackpressure",
    "VersionsRequestInvalid",
    "build_versions_door",
    "read_rendering_name",
    "read_versions_page",
]
