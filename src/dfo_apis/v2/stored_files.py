"""First-party access to the exact artefact linked to a historical version."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from urllib.parse import urlsplit

from fastapi import APIRouter, Request, Response

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.render.renditions import rendition_token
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
from dfo_apis.stores.dataset_records.saved_file_inputs import FileRefusal, read_saved_file
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_apis.stores.specs.errors import IdentityQuarantined, SpecRegistryError
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.versions import saved_frame_replacement_problem
from dfo_apis.v2.work import page_handler
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

STORED_DOWNLOAD_PATH = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/download"
STORED_FILE_PATH = (
    "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/files/{digest}"
)
_SPEC = re.compile(r"spec_[0-9a-f]{32}\Z")
_CV = re.compile(r"cv_[0-9a-f]{32}\Z")
_OPS = re.compile(r"ops_[0-9a-f]{32}\Z")
_OCV = re.compile(r"ocv_[0-9a-f]{32}\Z")
_DIGEST = re.compile(r"(?:sha256:)?([0-9a-f]{64})\Z")


def _unknown() -> ProblemError:
    return ProblemError("version_unknown", detail="No stored file is available.")


def _resolve(runtime, *, dataset_id: str, version_id: str, digest: str | None) -> str:
    matched = _DIGEST.fullmatch(digest) if digest is not None else None
    if (digest is not None and matched is None) or not (
        (_SPEC.fullmatch(dataset_id) and _CV.fullmatch(version_id))
        or (_OPS.fullmatch(dataset_id) and _OCV.fullmatch(version_id))
    ):
        raise _unknown()
    digest = f"sha256:{matched.group(1)}" if matched else None
    with runtime.request_scope():
        deps = runtime.definition_deps()
        try:
            ids = (
                served_subject_ids(dataset_id, spec_reader=deps.spec_reader)
                if dataset_id.startswith("spec_")
                else (dataset_id,)
            )
        except IdentityQuarantined:
            raise ProblemError("identity_quarantined") from None
        except SpecNotFound:
            raise _unknown() from None
        except SpecRegistryError:
            raise ProblemError("service_unavailable") from None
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
            return next(
                (location for location in files if location.rendering.get("bundle") is True),
                next(iter(files), None),
            )

        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
            if isinstance(result, saved_frames.SavedFrameRefusal):
                raise saved_frame_replacement_problem(tx, result)

        # Signing can call IAM. Release the database connection first.
        if isinstance(result, FileRefusal):
            if result is FileRefusal.UNKNOWN:
                raise _unknown()
            raise ProblemError(result.value)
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
        try:
            url = signed_download_url(
                location.artifact_digest,
                tier=Tier(location.tier),
                bucket=location.bucket,
                object_name=location.object_name,
                media_type=location.media_type,
                file_name=file_name,
                artifact_store=deps.artifact_store,
            )
        except SnapshotSigningFailed:
            raise ProblemError("service_unavailable") from None
        if host := emulator_host():
            base = os.environ.get(STORAGE_EMULATOR_LINK_BASE_ENV) or host
            path = emulator_media_path(bucket=location.bucket, object_name=location.object_name)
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


def stored_files_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(STORED_FILE_PATH, include_in_schema=False)
    @page_handler
    def get_stored_file(
        dataset_id: str, version_id: str, digest: str, request: Request
    ) -> Response:
        url = _resolve(cell.get(), dataset_id=dataset_id, version_id=version_id, digest=digest)
        return cached_response(request, json.dumps({"url": url}).encode(), CacheClass.NO_STORE)

    @router.get(STORED_DOWNLOAD_PATH, include_in_schema=False)
    @page_handler
    def get_stored_download(dataset_id: str, version_id: str, request: Request) -> Response:
        url = _resolve(cell.get(), dataset_id=dataset_id, version_id=version_id, digest=None)
        return cached_response(request, json.dumps({"url": url}).encode(), CacheClass.NO_STORE)

    return router
