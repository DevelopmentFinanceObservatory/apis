"""Read the sources of a dataset or verify an exact calculation for a trusted job."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Request, Response

from dfo_apis.datasets.admission.classes import WorkClass
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.analysis.runner.requests import (
    FrameUnavailable,
    RecipeFrozen,
    RecipeNotMigrated,
    RootNotStored,
    RootRecipeMissing,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.execution.verify import (
    VerificationRecordMissing,
    VerificationRecordWithdrawn,
)
from dfo_apis.datasets.identities.adapter import member_read_bounds, resolve_definition_members
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    definition_to_build,
)
from dfo_apis.datasets.versions.storage.description_store import read_description
from dfo_apis.datasets.wire.codes.materialise import MemberNotResolvable, SpecNotExportable
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.database.saved_frames import drawing_refusal
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from dfo_apis.stores.specs.errors import SpecRegistryError
from dfo_apis.stores.specs.inputs import recorded_inputs
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.known import DefinitionQuarantined, record_definition
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.versions import available_version, version_unknown, withdrawal_problem
from dfo_apis.v2.work import blocking
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

_RECORD = "/internal/datasets/records/{dataset_id}"
_VERSION = _RECORD + "/versions/{version_id}"


def _members(runtime: DatasetsRuntime, dataset_id: str) -> dict[str, Any]:
    with runtime.request_scope():
        deps = runtime.definition_deps()
        try:
            with runtime.store.transaction(deadline=deps.deadline) as tx:
                stored = record_definition(tx, dataset_id)
            if "steps" in stored.identity:
                raise ProblemError("derived_membership_requires_version")
            resolved = resolve_definition_members(
                MemberQuery(definition_to_build(stored).identity),
                spec_id=stored.spec_id,
                graph=deps.graph,
                enumerator=deps.enumerator,
                code_index=deps.code_index,
                bounds=member_read_bounds(
                    deps.settings, request_deadline=bounded_deadline(deps.deadline)
                ),
                elects_latest=stored.identity_version == "2",
            )
        except (MemberNotResolvable, DefinitionNotBuildable, SpecNotExportable):
            raise ProblemError("member_not_resolvable") from None
        except DefinitionQuarantined:
            raise ProblemError("identity_quarantined") from None
        except SpecRegistryError:
            raise ProblemError("service_unavailable") from None
    refs = sorted({shape.stat_var for shape in resolved.shapes})
    return {"members": [{"ref": ref} for ref in refs], "served_count": len(refs)}


def _standing(tx: Transaction, dataset_id: str, version_id: str) -> None:
    match drawing_refusal(tx, (dataset_id, version_id)):
        case "revoked":
            raise ProblemError("version_withdrawn")
        case "quarantined":
            raise ProblemError("identity_quarantined")
        case "unknown":
            raise version_unknown(version_id, dataset_id)


def _no_calculation(version_id: str) -> ProblemError:
    """The refusal of a stored version that has no calculation on record, such as one read
    straight from its source."""
    return ProblemError("not_found", detail=f"Version {version_id} has no recorded calculation.")


def _inputs(runtime: DatasetsRuntime, dataset_id: str, version_id: str) -> dict[str, Any]:
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        if dataset_id.startswith("ops_") and version_id.startswith("ocv_"):
            _standing(tx, dataset_id, version_id)
            record = read_description(tx, id=dataset_id, content_version=version_id)
            if record and record.computed and record.computed.inputs:
                return {
                    "inputs": [
                        {"id": item.id, "content_version": item.content_version}
                        for item in record.computed.inputs
                    ]
                }
            # Records published without steps know the versions but may have no owner.
            row = tx.fetch_one(
                "SELECT input_content_versions FROM datasets.version_record "
                "WHERE subject_id = %s AND content_version = %s",
                (dataset_id, version_id),
            )
            if row and isinstance(versions := row["input_content_versions"], list) and versions:
                return {
                    "inputs": [{"id": None, "content_version": version} for version in versions]
                }
            raise version_unknown(version_id, dataset_id)
        version = available_version(
            tx, dataset_id=dataset_id, version_id=version_id, require_record=True
        )
        _standing(tx, dataset_id, version_id)
        if not version.inputs:
            raise _no_calculation(version_id)
        inputs = recorded_inputs(tx, version_id)
        if not inputs or inputs.keys() != version.inputs.keys():
            raise version_unknown(version_id, dataset_id)
        return {
            "inputs": [
                {"id": owner, "content_version": cv} for owner, cv in sorted(set(inputs.values()))
            ]
        }


def _verify(
    runtime: DatasetsRuntime, dataset_id: str, version_id: str, trace_id: str | None
) -> dict[str, Any]:
    if runtime.verify_record is None:
        raise ProblemError("service_unavailable")
    if not (
        (
            re.fullmatch(r"spec_[0-9a-f]{32}", dataset_id)
            and re.fullmatch(r"cv_[0-9a-f]{32}", version_id)
        )
        or (
            re.fullmatch(r"ops_[0-9a-f]{32}", dataset_id)
            and re.fullmatch(r"ocv_[0-9a-f]{32}", version_id)
        )
    ):
        raise version_unknown(version_id, dataset_id)
    with runtime.request_scope():
        deps = runtime.definition_deps()
        deps.deadline = bounded_deadline(deps.deadline)
        with runtime.store.transaction(deadline=deps.deadline) as tx:
            if dataset_id.startswith("spec_"):
                available_version(
                    tx, dataset_id=dataset_id, version_id=version_id, require_record=True
                )
            _standing(tx, dataset_id, version_id)
        try:
            result = runtime.verify_record(
                deps=deps,
                services=runtime.build_services,
                spec_id=dataset_id,
                content_version=version_id,
                trace_id=trace_id,
            )
        except (VerificationRecordMissing, RootRecipeMissing, RootNotStored):
            raise _no_calculation(version_id) from None
        except VerificationRecordWithdrawn as exc:
            with runtime.store.transaction(deadline=deps.deadline) as tx:
                raise withdrawal_problem(tx, exc.withdrawal) from None
        except SnapshotRevoked:
            raise ProblemError("version_withdrawn") from None
        except (RecipeFrozen, RecipeNotMigrated, RootRenderingUnreadable) as exc:
            return {"outcome": "rendering_unproven", "refusal_code": exc.code}
        except FrameUnavailable:
            raise ProblemError("version_expired") from None
        except MintBackpressure:
            raise ProblemError("service_unavailable", retry_after=1) from None
        with runtime.store.transaction(deadline=deps.deadline) as tx:
            _standing(tx, dataset_id, version_id)
    # Archived verification can include v1 pin instructions. Return only comparison facts.
    body = {
        "outcome": result.outcome,
        "frame_content_version": result.frame_content_version,
        "stored_frame_content_version": result.stored_frame_content_version,
        "output_digest": result.output_digest,
        "stored_output_digest": result.stored_output_digest,
        "execution_identity": result.execution_identity,
        "stored_execution_identity": result.stored_execution_identity,
        "refusal_code": result.refusal_code,
        "refusal_reason": result.refusal_reason,
        "unavailable_roots": [{"code": root.code} for root in result.unavailable_roots],
    }
    return {key: value for key, value in body.items() if value is not None}


def records_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    def readers() -> Principals:
        if not cell.is_set:
            raise ProblemError("service_unavailable")
        return Principals.resolve(settings=cell.get().settings, record_reads=True)

    router = APIRouter(route_class=first_party_route_class(readers, grant=Grant.records))
    replay = APIRouter(route_class=first_party_route_class(principals, grant=Grant.verify))

    async def read(request: Request, fn: Callable[..., dict[str, Any]], *args: Any) -> Response:
        result = await blocking(fn, cell.get(), *args, work=WorkClass.background)
        return cached_response(request, json.dumps(result).encode(), CacheClass.NO_STORE)

    @router.get(_RECORD + "/members", include_in_schema=False)
    async def members(dataset_id: str, request: Request) -> Response:
        return await read(request, _members, dataset_id)

    @router.get(_VERSION + "/inputs", include_in_schema=False)
    async def inputs(dataset_id: str, version_id: str, request: Request) -> Response:
        return await read(request, _inputs, dataset_id, version_id)

    @replay.post(_VERSION + "/verify", include_in_schema=False)
    async def verify(dataset_id: str, version_id: str, request: Request) -> Response:
        return await read(
            request, _verify, dataset_id, version_id, getattr(request.state, "trace_id", None)
        )

    router.include_router(replay)
    return router
