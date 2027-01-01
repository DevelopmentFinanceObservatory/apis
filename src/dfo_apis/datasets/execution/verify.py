"""Read-only verification of posted analysis recipes and exact stored dataset versions."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import TYPE_CHECKING

from pydantic import ValidationError

from dfo_analysis_engine.identity.execution_identity import current_execution_identity
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission.admission import refusing_materialise_waits
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as
from dfo_apis.datasets.admission.pricing import class_cap
from dfo_apis.datasets.analysis.builds.reproduce import Reproduced, reproduce
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner.recording import held_file
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    DerivedRoot,
    RootExpired,
    RootRecipeMissing,
)
from dfo_apis.datasets.analysis.runner.runtime import (
    analysis_bounds,
    analysis_permit,
    analysis_stores,
)
from dfo_apis.datasets.analysis.runner.verification import (
    UNPRICED,
    Unavailable,
    Verification,
    VerificationCharge,
    VerifyOutcome,
    verify_analysis,
)
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.stored_facts import CALCULATION_RULES, build_facts
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked

if TYPE_CHECKING:
    from dfo_apis.datasets.execution.deps import Deps
    from dfo_apis.datasets.serving.builds.build import BuildServices
    from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
    from dfo_apis.stores.database.store import Transaction


class VerificationRecordMissing(Exception):
    """The exact requested pair has no stored record."""


class VerificationRecordWithdrawn(Exception):
    """The exact requested native version or an input was withdrawn."""

    def __init__(self, withdrawal: v2_versions.Withdrawal) -> None:
        super().__init__(f"version {withdrawal.version_id} was withdrawn")
        self.withdrawal = withdrawal


def verification_charge(current: Deps, deps: DefinitionDeps) -> VerificationCharge:
    """Price under the bound caller's class and reserve through the shared ledger."""
    ledger = current.materialise_ledger
    if ledger is None:
        return UNPRICED
    return VerificationCharge(cap=class_cap(ledger), reserve=analysis_permit(current, deps))


def verify_request(
    *, deps: DefinitionDeps, current: Deps, body: AnalysisRequest, trace_id: str | None
) -> Verification:
    """Replay a posted v1 verification with no stored writes, latest roots or ledger waits."""
    with admitting_as(CallerClass.outside), refusing_materialise_waits():
        return _verify_request(deps=deps, current=current, body=body, trace_id=trace_id)


def _verify_request(
    *, deps: DefinitionDeps, current: Deps, body: AnalysisRequest, trace_id: str | None
) -> Verification:
    return verify_analysis(
        body,
        source=LiveRootSource(
            deps=deps,
            recipes=current.recipe_store,
            render=False,
            defer_renders=True,
            settled={},
        ),
        stores=analysis_stores(current, deps=deps),
        bounds=analysis_bounds(current),
        charge=verification_charge(current, deps),
        trace_id=trace_id,
    )


def verify_record(
    *,
    deps: DefinitionDeps,
    current: Deps,
    services: BuildServices,
    spec_id: str,
    content_version: str,
    trace_id: str | None,
) -> Verification:
    """Verify the named legacy or native pair, reading its stored inputs at their exact versions.

    The caller admits the verification to the analysis executor. Each phase reserves immediately
    as outside traffic. A failed reservation propagates as `MintBackpressure`.
    """
    try:
        pair = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        raise VerificationRecordMissing from None
    with admitting_as(CallerClass.outside), refusing_materialise_waits():
        if spec_id.startswith("ops_") and content_version.startswith("ocv_"):
            # Check the exact archived record before evaluating its recipe. `held_file` also
            # refuses withdrawn legacy versions before any of their inputs are read.
            if held_file(analysis_stores(current, deps=deps), pair) is None:
                raise VerificationRecordMissing
            request = AnalysisRequest(verify=True, tree=DerivedRoot(**pair.model_dump()))
            return _verify_request(deps=deps, current=current, body=request, trace_id=trace_id)
        if spec_id.startswith("spec_") and content_version.startswith("cv_"):
            return _verify_native(
                pair, deps=deps, current=current, services=services, trace_id=trace_id
            )
        raise VerificationRecordMissing


def _verify_native(
    pair: FrameRef,
    *,
    deps: DefinitionDeps,
    current: Deps,
    services: BuildServices,
    trace_id: str | None,
) -> Verification:
    store = services.store
    with store.transaction(deadline=deps.deadline) as tx:
        stored = v2_versions.get_version(tx, pair.content_version)
        if stored is None or stored.dataset_id != pair.spec_id:
            raise VerificationRecordMissing
        if withdrawal := v2_versions.get_withdrawal(tx, pair.content_version):
            raise VerificationRecordWithdrawn(withdrawal)

    unavailable = Unavailable()
    replayed: Reproduced | None = None
    refusal: tuple[str, str] | None = None
    digest = stored.facts.get("rows_sha256")
    stored_digest = (
        digest
        if isinstance(digest, str)
        and re.fullmatch(r"[0-9a-f]{64}", digest)
        and _has_frame(stored, deps=deps, services=services)
        else None
    )
    if stored_digest is not None:
        bounds = analysis_bounds(current)
        inputs = StoredInputs(
            store=store, code_index=deps.code_index, versions={stored.version_id: stored}
        )
        inputs.read(stored.inputs.values(), max_versions=bounds.max_nodes, deadline=deps.deadline)
        with store.transaction(deadline=deps.deadline) as tx:
            _check_withdrawals(tx, pair, inputs, unavailable)
        for version in inputs.versions.values():
            if not unavailable and version is None:
                raise RootRecipeMissing(
                    spec_id=pair.spec_id,
                    content_version=pair.content_version,
                    reason="a recorded input version is missing",
                )
            if (
                version is not None
                and version.version_id != stored.version_id
                and version.expires_at is not None
                and version.expires_at <= deps.now()
            ):
                unavailable.add(
                    RootExpired(
                        spec_id=version.dataset_id,
                        content_version=version.version_id,
                        reason="its canonical frame has expired",
                    ),
                    pinned=None,
                )
        if not unavailable:
            missing_proof: InputUnreadable | None = None
            try:
                if not stored.inputs or build_facts(stored.facts).rules != CALCULATION_RULES:
                    raise InputUnreadable("the version has no supported recorded calculation")
                replayed = reproduce(
                    stored,
                    inputs=inputs,
                    deps=deps,
                    services=services,
                    bounds=bounds,
                    permit=verification_charge(current, deps).reserve,
                    trace_id=trace_id,
                )
            except InputUnreadable as missing:
                missing_proof = missing
            except AnalysisRefused as refused:
                refusal = refused.refusal.code.value, refused.refusal.message
            with store.transaction(deadline=deps.deadline) as tx:
                _check_withdrawals(tx, pair, inputs, unavailable)
            if unavailable:
                replayed = None
                refusal = None
            elif missing_proof is not None:
                raise RootRecipeMissing(
                    spec_id=pair.spec_id,
                    content_version=pair.content_version,
                    reason=str(missing_proof),
                ) from missing_proof

    replayed_digest = replayed.rows_sha256 if replayed is not None else None
    outcome: VerifyOutcome
    if unavailable:
        outcome = "roots_unavailable"
    elif stored_digest is None:
        outcome = "not_stored"
    elif (
        replayed_digest == stored_digest
        and replayed is not None
        and replayed.version_id == stored.version_id
    ):
        outcome = "same"
    else:
        outcome = "different"
    return Verification(
        outcome=outcome,
        frame=None
        if replayed is None
        else FrameRef(spec_id=pair.spec_id, content_version=replayed.version_id),
        frame_content_version=None if replayed is None else replayed.version_id,
        output_digest=replayed_digest,
        stored=pair,
        stored_frame_content_version=None if stored_digest is None else stored.version_id,
        stored_output_digest=stored_digest,
        stored_execution_identity=None,
        execution_identity=asdict(current_execution_identity()),
        refusal_code=None if refusal is None else refusal[0],
        refusal_reason=None if refusal is None else refusal[1],
        unavailable_roots=unavailable.roots(),
        unproven_roots=(),
    )


def _has_frame(
    version: v2_versions.Version, *, deps: DefinitionDeps, services: BuildServices
) -> bool:
    if "parquet" not in version.files or (
        version.expires_at is not None and version.expires_at <= deps.now()
    ):
        return False
    tier, name = file_location(version, "parquet")
    reader = services.reads.get(tier)
    return reader is not None and reader.exists(name)


def _check_withdrawals(
    tx: Transaction, pair: FrameRef, inputs: StoredInputs, unavailable: Unavailable
) -> None:
    for withdrawal in v2_versions.withdrawals_of(tx, sorted(inputs.versions)):
        if withdrawal.version_id == pair.content_version:
            raise VerificationRecordWithdrawn(withdrawal)
        version = inputs.versions[withdrawal.version_id]
        if version is not None:
            unavailable.add(
                SnapshotRevoked(
                    id=version.dataset_id, content_version=version.version_id, reason=None
                ),
                pinned=None,
            )
