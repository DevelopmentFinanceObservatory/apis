"""First-party access to the exact artefact linked to a historical version."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NoReturn, cast
from urllib.parse import urlsplit

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.execution.licences import restricted_sources
from dfo_apis.datasets.frames.frame_name import METADATA_KEY, is_statistics_rendering
from dfo_apis.datasets.render.renditions import (
    FRAME_LAYOUT,
    LAYOUT_KEY,
    RENDITION_KEY,
    rendition_token,
)
from dfo_apis.datasets.serving.reads.signed_location import artifact_file_name, signed_download_url
from dfo_apis.datasets.serving.reads.snapshots import servable_listable_locations
from dfo_apis.datasets.wire.codes.snapshot import SnapshotSigningFailed, SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.stores.artifacts.signing import (
    STORAGE_EMULATOR_LINK_BASE_ENV,
    emulator_host,
    emulator_media_path,
)
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import saved_frames
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.dataset_records.saved_file_inputs import (
    FileRefusal,
    SavedFile,
    read_saved_file,
    version_refusal,
)
from dfo_apis.stores.dataset_records.snapshot import ManifestFacts
from dfo_apis.stores.specs.errors import IdentityQuarantined, SpecRegistryError
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.versions import saved_frame_replacement_problem
from dfo_apis.v2.work import page_handler

STORED_DOWNLOAD_PATH = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/download"
STORED_FILE_PATH = (
    "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/files/{digest}"
)
STORED_EXPORT_PATH = "/internal/presentation/exports/{export_id}"
_EXPORT = re.compile(r"exp_[0-9a-f]{32}\Z")
_SPEC = re.compile(r"spec_[0-9a-f]{32}\Z")
_CV = re.compile(r"cv_[0-9a-f]{32}\Z")
_OPS = re.compile(r"ops_[0-9a-f]{32}\Z")
_OCV = re.compile(r"ocv_[0-9a-f]{32}\Z")
_DIGEST = re.compile(r"(?:sha256:)?([0-9a-f]{64})\Z")


class _ExportFrame(BaseModel):
    spec_id: str


class _ExportLicence(BaseModel):
    source: str


class _ExportFacts(BaseModel):
    """What a stored export's `body` states that its download needs."""

    frame: _ExportFrame
    licences: list[_ExportLicence]
    media_type: str
    file_name: str


def _unknown() -> ProblemError:
    return ProblemError("version_unknown", detail="No stored file is available.")


def _signed(deps, digest: str, **location: Any) -> str:
    """A signed storage URL, refused when it names any other host."""
    try:
        url = signed_download_url(digest, artifact_store=deps.artifact_store, **location)
    except SnapshotSigningFailed:
        raise ProblemError("service_unavailable") from None
    if host := emulator_host():
        base = os.environ.get(STORAGE_EMULATOR_LINK_BASE_ENV) or host
        path = emulator_media_path(bucket=location["bucket"], object_name=location["object_name"])
        expected = base.rstrip("/") + path
        if url == expected or url.startswith(expected + "&"):
            return url
        raise ProblemError("service_unavailable")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ProblemError("service_unavailable") from None
    if (
        parsed.scheme != "https"
        or parsed.hostname != "storage.googleapis.com"
        or parsed.username
        or parsed.password
        or parsed.fragment
        or any(ord(char) < 32 or ord(char) == 127 for char in url)
        or port not in (None, 443)
    ):
        raise ProblemError("service_unavailable")
    return url


_CHOSEN_KEYS = frozenset(
    {
        *("format", "bundle", LAYOUT_KEY, RENDITION_KEY, METADATA_KEY),
        # These two make a version of their own, and each of its files has them.
        *("groupby", "without_party_totals"),
    }
)


@dataclass(frozen=True)
class FileChoice:
    """The file of a version that a version 1 file address asked for, without its digest."""

    format: Literal["csv", "xlsx", "parquet"]
    bundle: bool
    frame_layout: bool

    def takes(self, rendering: Mapping[str, object], *, computed: bool) -> bool:
        """Whether `rendering` is the choice, with no selection of columns or other reshape that
        the address cannot ask for. A computed result has the frame layout alone, so its address
        need not ask for it."""
        in_frame_layout = rendering.get(LAYOUT_KEY) == FRAME_LAYOUT
        return (
            rendering.keys() <= _CHOSEN_KEYS
            and rendering.get("format") == self.format
            and (rendering.get("bundle") is True) == self.bundle
            and (computed or in_frame_layout == self.frame_layout)
        )


def _served_ids(deps, dataset_id: str) -> tuple[str, ...]:
    if not dataset_id.startswith("spec_"):
        return (dataset_id,)
    try:
        return served_subject_ids(dataset_id, spec_reader=deps.spec_reader)
    except IdentityQuarantined:
        raise ProblemError("identity_quarantined") from None
    except SpecNotFound:
        raise _unknown() from None
    except SpecRegistryError:
        raise ProblemError("service_unavailable") from None


def _refuse(tx: Transaction, refusal: FileRefusal | saved_frames.SavedFrameRefusal) -> NoReturn:
    if isinstance(refusal, saved_frames.SavedFrameRefusal):
        raise saved_frame_replacement_problem(tx, refusal)
    if refusal is FileRefusal.UNKNOWN:
        raise _unknown()
    raise ProblemError(refusal.value)


def _resolve(
    runtime, *, dataset_id: str, version_id: str, digest: str | None, choice: FileChoice | None
) -> str:
    matched = _DIGEST.fullmatch(digest) if digest is not None else None
    computed = dataset_id.startswith("ops_")
    if (digest is not None and matched is None) or not (
        (_SPEC.fullmatch(dataset_id) and _CV.fullmatch(version_id))
        or (_OPS.fullmatch(dataset_id) and _OCV.fullmatch(version_id))
    ):
        raise _unknown()
    digest = f"sha256:{matched.group(1)}" if matched else None
    with runtime.request_scope():
        deps = runtime.definition_deps()
        ids = _served_ids(deps, dataset_id)
        now = deps.now()

        def select_download(stored):
            listed = servable_listable_locations(
                stored.servable,
                now=now,
                rendition=rendition_token(deps.settings.site),
                enrichment_digest=deps.code_index.enrichment_digest,
            )
            files = [
                location
                for location in listed
                if isinstance(location.rendering.get("format"), str)
                and location.rendering["format"] not in ("", "frame")
                and not is_statistics_rendering(location.rendering)
            ]
            if choice is not None:
                # A pinned file is the one a citation named. An unpinned twin can have other bytes.
                files = sorted(
                    (each for each in files if choice.takes(each.rendering, computed=computed)),
                    key=lambda each: each.tier != Tier.pinned.value,
                )
                return next(iter(files), None)
            return next(
                (location for location in files if location.rendering.get("bundle") is True),
                next(iter(files), None),
            )

        with runtime.store.transaction() as tx:
            tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            result = read_saved_file(
                tx,
                dataset_id=dataset_id,
                version_id=version_id,
                digest=digest,
                ids=ids,
                now=now,
                select=select_download if digest is None else None,
            )
            if not isinstance(result, SavedFile):
                _refuse(tx, result)

        # Signing can call IAM. Release the database connection first.
        stored, location = result.stored, result.location
        suffix = {
            "text/csv": "csv",
            "application/zip": "zip",
            "application/x-parquet": "parquet",
        }.get(location.media_type, "bin")
        file_name = (
            artifact_file_name(location, stored=stored)
            if isinstance(stored.version.facts, ManifestFacts)
            else f"{version_id}.{suffix}"
        )
        return _signed(
            deps,
            location.artifact_digest,
            tier=Tier(location.tier),
            bucket=location.bucket,
            object_name=location.object_name,
            media_type=location.media_type,
            file_name=file_name,
        )


def _resolve_export(runtime, export_id: str) -> str:
    """The signed URL of the file a version 1 export made, where its version still stands."""
    if not _EXPORT.fullmatch(export_id):
        raise _unknown()
    with runtime.request_scope():
        deps = runtime.definition_deps()
        with runtime.store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT subject_id, content_version, artifact_digest, bucket, object_name, body "
                "FROM datasets.export WHERE export_id = %s",
                (export_id,),
            )
        if row is None:
            raise _unknown()
        facts = _ExportFacts.model_validate(row["body"])
        subject = cast(str, row["subject_id"])
        ids = tuple(dict.fromkeys((subject, *_served_ids(deps, facts.frame.spec_id))))
        with runtime.store.transaction() as tx:
            tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            refusal = version_refusal(
                tx, dataset_id=subject, version_id=cast(str, row["content_version"]), ids=ids
            )
            if refusal is not None:
                _refuse(tx, refusal)
        if any(licence.source in restricted_sources() for licence in facts.licences):
            raise ProblemError("licence_not_redistributable")
        return _signed(
            deps,
            cast(str, row["artifact_digest"]),
            tier=Tier.pinned,
            bucket=cast(str, row["bucket"]),
            object_name=cast(str, row["object_name"]),
            media_type=facts.media_type,
            file_name=facts.file_name,
        )


def stored_files_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(STORED_FILE_PATH, include_in_schema=False)
    @page_handler
    def get_stored_file(
        dataset_id: str, version_id: str, digest: str, request: Request
    ) -> Response:
        url = _resolve(
            cell.get(), dataset_id=dataset_id, version_id=version_id, digest=digest, choice=None
        )
        return cached_response(request, json.dumps({"url": url}).encode(), CacheClass.NO_STORE)

    @router.get(STORED_DOWNLOAD_PATH, include_in_schema=False)
    @page_handler
    def get_stored_download(
        dataset_id: str,
        version_id: str,
        request: Request,
        file_format: Annotated[
            Literal["csv", "xlsx", "parquet"] | None, Query(alias="format")
        ] = None,
        bundle: bool = True,
        layout: Literal["frame"] | None = None,
    ) -> Response:
        url = _resolve(
            cell.get(),
            dataset_id=dataset_id,
            version_id=version_id,
            digest=None,
            choice=FileChoice(file_format, bundle, layout is not None) if file_format else None,
        )
        return cached_response(request, json.dumps({"url": url}).encode(), CacheClass.NO_STORE)

    @router.get(STORED_EXPORT_PATH, include_in_schema=False)
    @page_handler
    def get_stored_export(export_id: str, request: Request) -> Response:
        url = _resolve_export(cell.get(), export_id)
        return cached_response(request, json.dumps({"url": url}).encode(), CacheClass.NO_STORE)

    return router
