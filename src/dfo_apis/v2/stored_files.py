"""First-party access to the exact artefact linked to a historical version."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import cast
from urllib.parse import urlsplit

from fastapi import APIRouter, Request, Response

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.serving.reads.signed_location import artifact_file_name, signed_download_url
from dfo_apis.datasets.wire.codes.snapshot import SnapshotSigningFailed, SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import dataset_blocks, ops_proofs, pinned_map, saved_frames
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    ArtifactNotFound,
    ManifestFacts,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    VersionState,
    read_servable_version,
    version_state_in,
    with_inputs_judged,
)
from dfo_apis.stores.specs.errors import IdentityQuarantined, SpecRegistryError
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.work import page_handler
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

STORED_FILE_PATH = (
    "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/files/{digest}"
)
_SPEC = re.compile(r"spec_[0-9a-f]{32}\Z")
_CV = re.compile(r"cv_[0-9a-f]{32}\Z")
_OPS = re.compile(r"ops_[0-9a-f]{32}\Z")
_OCV = re.compile(r"ocv_[0-9a-f]{32}\Z")
_DIGEST = re.compile(r"(?:sha256:)?([0-9a-f]{64})\Z")


class _TransactionReader:
    def __init__(self, tx: Transaction) -> None:
        self.tx = tx

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        state = version_state_in(
            self.tx,
            subject_id=subject_id,
            content_version=content_version,
            revoked_under=revoked_under,
            facts_stamp=EVERY_FACTS_ROW,
        )
        if state is None:
            return None
        return with_inputs_judged(
            self.tx, state, subject_id=subject_id, content_version=content_version
        )


def _unknown() -> ProblemError:
    return ProblemError("version_unknown", detail="No stored file is available.")


def _resolve(runtime, *, dataset_id: str, version_id: str, digest: str) -> str:
    matched = _DIGEST.fullmatch(digest)
    if not matched or not (
        (_SPEC.fullmatch(dataset_id) and _CV.fullmatch(version_id))
        or (_OPS.fullmatch(dataset_id) and _OCV.fullmatch(version_id))
    ):
        raise _unknown()
    digest = f"sha256:{matched.group(1)}"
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
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            pairs = {(subject, version_id) for subject in ids}
            unknown_roots = False
            if dataset_id.startswith("ops_"):
                roots = ops_proofs.recipe_roots_of(tx, pairs)
                root_pairs = {root for inputs in roots.values() for root in inputs}
                if root_pairs:
                    unknown = tx.fetch_one(
                        """
                        SELECT 1 FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
                        WHERE (named.dataset = '' AND NOT EXISTS (
                          SELECT 1 FROM datasets.v2_version current WHERE current.id = named.version
                        )) OR (named.dataset <> '' AND NOT (
                          EXISTS (
                            SELECT 1 FROM datasets.version_record old
                            WHERE old.content_version = named.version AND (
                              old.subject_id = named.dataset OR old.subject_id IN (
                                SELECT served_spec_id FROM datasets.spec_alias
                                WHERE posted_spec_id = named.dataset
                              )
                            )
                          ) OR EXISTS (
                            SELECT 1 FROM datasets.v2_version current
                            WHERE current.dataset_id = named.dataset AND current.id = named.version
                          ) OR EXISTS (
                            SELECT 1 FROM datasets.pinned_version_map mapping
                            JOIN datasets.v2_version current
                              ON current.dataset_id = mapping.dataset_id AND current.id = mapping.new_version
                            WHERE mapping.old_dataset = named.dataset AND mapping.old_version = named.version
                          )
                        )) LIMIT 1
                        """,
                        tuple(map(list, zip(*sorted(root_pairs), strict=True))),
                    )
                    unknown_roots = unknown is not None
                    pairs.update(root_pairs)
                    unbound = sorted(version for subject, version in root_pairs if not subject)
                    if unbound:
                        known = tx.fetch_all(
                            "SELECT dataset_id, id FROM datasets.v2_version WHERE id = ANY(%s)",
                            (unbound,),
                        )
                        pairs.update(
                            (cast(str, row["dataset_id"]), cast(str, row["id"])) for row in known
                        )
            aliases = tx.fetch_all(
                """
                SELECT alias.served_spec_id, named.version
                FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
                JOIN datasets.spec_alias alias ON alias.posted_spec_id = named.dataset
                """,
                tuple(map(list, zip(*sorted(pairs), strict=True))),
            )
            pairs.update(
                (cast(str, row["served_spec_id"]), cast(str, row["version"])) for row in aliases
            )
            pairs.update(pinned_map.equivalent_frame_versions(tx, sorted(pairs)).values())
            v2_inputs = tx.fetch_all(
                """
                WITH RECURSIVE inputs(id) AS (
                    SELECT version.id
                    FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
                    JOIN datasets.v2_version version
                      ON version.dataset_id = named.dataset AND version.id = named.version
                    UNION
                    SELECT source.value
                    FROM inputs JOIN datasets.v2_version version ON version.id = inputs.id
                    CROSS JOIN LATERAL jsonb_each_text(version.inputs) AS source(name, value)
                )
                SELECT inputs.id, version.dataset_id
                FROM inputs LEFT JOIN datasets.v2_version version ON version.id = inputs.id
                """,
                tuple(map(list, zip(*sorted(pairs), strict=True))),
            )
            for row in v2_inputs:
                if not isinstance(row["dataset_id"], str) or not isinstance(row["id"], str):
                    raise _unknown()
                pairs.add((row["dataset_id"], row["id"]))
            related = dataset_blocks.built_from(tx, *(subject for subject, _ in pairs if subject))
            quarantined = tx.fetch_one(
                "SELECT 1 FROM datasets.identity_quarantine WHERE subject_id = ANY(%s) LIMIT 1",
                (sorted(related),),
            )
            if quarantined is not None:
                raise ProblemError("identity_quarantined")
            if dataset_blocks.refusing_block(tx, dataset_id, also=related) is not None:
                raise ProblemError("version_withdrawn")
            same_data_withdrawn = tx.fetch_one(
                """
                WITH named AS (
                    SELECT * FROM unnest(%s::text[], %s::text[])
                      AS pair(subject_id, content_version)
                ), requested AS (
                    SELECT old.frame_sha256 AS rows_hash
                    FROM named JOIN datasets.version_record old
                      ON old.subject_id = named.subject_id
                      AND old.content_version = named.content_version
                    UNION ALL
                    SELECT current.facts ->> 'rows_sha256' AS rows_hash
                    FROM named JOIN datasets.v2_version current
                      ON current.dataset_id = named.subject_id
                      AND current.id = named.content_version
                )
                SELECT 1 FROM requested
                WHERE requested.rows_hash IS NOT NULL
                  AND (
                    EXISTS (
                      SELECT 1 FROM datasets.v2_version same
                      JOIN datasets.withdrawal w ON w.version_id = same.id
                      WHERE same.facts ->> 'rows_sha256' = requested.rows_hash
                    ) OR EXISTS (
                      SELECT 1 FROM datasets.version_record same
                      JOIN datasets.version_revocation r
                        ON r.subject_id = same.subject_id AND r.content_version = same.content_version
                      WHERE same.frame_sha256 = requested.rows_hash
                    )
                  ) LIMIT 1
                """,
                tuple(map(list, zip(*sorted(pairs), strict=True))),
            )
            if same_data_withdrawn is not None:
                raise ProblemError("version_withdrawn")
            for subject in ids:
                proof = saved_frames.resolve_saved_frame(
                    tx, dataset_id=subject, version_id=version_id
                )
                if isinstance(proof, saved_frames.SavedFrameRefusal):
                    if proof.code == "version_withdrawn":
                        raise ProblemError("version_withdrawn")
                    if proof.code == "identity_quarantined":
                        raise ProblemError("identity_quarantined")
            if unknown_roots:
                raise _unknown()
            reader = cast(SnapshotReader, _TransactionReader(tx))
            for subject in ids:
                try:
                    stored = read_servable_version(
                        reader,
                        subject_id=subject,
                        content_version=version_id,
                        revoked_under=ids,
                        now=deps.now(),
                        artifact_digest=digest,
                    )
                except SnapshotRevoked:
                    raise ProblemError("version_withdrawn") from None
                except (SnapshotNotFound, ArtifactNotFound):
                    continue
                location = stored.servable_digest(digest)
                if location is None:
                    continue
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
                        digest,
                        tier=Tier(location.tier),
                        bucket=location.bucket,
                        object_name=location.object_name,
                        media_type=location.media_type,
                        file_name=file_name,
                        artifact_store=deps.artifact_store,
                    )
                except SnapshotSigningFailed:
                    raise ProblemError("service_unavailable") from None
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
    raise _unknown()


def stored_files_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(STORED_FILE_PATH, include_in_schema=False)
    @page_handler
    def get_stored_file(
        dataset_id: str, version_id: str, digest: str, request: Request
    ) -> Response:
        url = _resolve(cell.get(), dataset_id=dataset_id, version_id=version_id, digest=digest)
        return cached_response(request, json.dumps({"url": url}).encode(), CacheClass.NO_STORE)

    return router
