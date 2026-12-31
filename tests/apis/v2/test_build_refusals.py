"""Every exception class a `/v2` build can meet, with the `/v2` problem route 8 answers for it, the
action the failed job stores, and the line the worker logs.

`build_refusals.json` holds the expected values, and `python -m tests.apis.v2.test_build_refusals`
writes them again from the code. Its diff is a change of what a client reads. `_NO_V2_CODE` has the
refusals whose code `/v2` does not have, which no build raises."""

from __future__ import annotations

import json
import logging
import pathlib
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import pytest
from dfo_frame_grammar import FrameError
from dfo_spec_kit.identity import IdentityError

import dfo_apis.datasets.doors.worker.app
import dfo_apis.datasets.render.recorded_rendering  # noqa: F401 (defines `RenderingNotRecorded`)
from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.analysis.runner.requests import AnalysisTooLarge
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.execution.v2_jobs import job_problem, source_down
from dfo_apis.datasets.render.renditions import Frame1PastDecodeBound
from dfo_apis.datasets.render.reshape import FoldPastCeiling
from dfo_apis.datasets.serving.builds.wrong_figures import FiguresKnownWrong
from dfo_apis.datasets.serving.reads.served_definition import DefinitionMemberNotResolvable
from dfo_apis.datasets.wire.codes.materialise import (
    CompositeUnservable,
    CompositeWindowUnsupported,
    CurrencyRoleUndeclared,
    DefinitionNotReproducible,
    ExcludedByRegistry,
    InvalidRoleRef,
    MemberNotResolvable,
    RoleIncompatible,
    RoleSignatureIncompatible,
    SpecNotExportable,
    UnSystemUnavailable,
)
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined, MintBackpressure
from dfo_apis.stores.artifacts.errors import (
    ArtifactInventoryError,
    ArtifactRecordConflictError,
    ArtifactSigningError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecRegistryUnavailable,
)
from dfo_apis.v2.builds import refusal_problem
from dfo_apis.v2.codes import error_body
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxContainmentFilterError,
    SdmxHttpError,
    SdmxIncompatibleVariablesError,
    SdmxMissingFilterError,
    SdmxQueryError,
    SdmxResponseError,
    SdmxRoleCeilingError,
    SdmxTransportError,
    SdmxUnsupportedFilterError,
)
from dfo_data_tools.indexes.statvar_members.member_groups import FiveTuple, MemberReadDeadline
from dfo_data_tools.materialise.output.formats import ParquetSizeBoundError
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    RoleAxisConflictError,
    RoleAxisNotDeclaredError,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    CollectionProbeCeilingExceededError,
    DatasetDisagreementError,
    DefaultFacetUndefinedError,
    DestinationUnclassifiedError,
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
    MembersNotHeldError,
    MixedGrainError,
    OverCeilingError,
    PinnedPeriodGoneError,
    UpstreamResponseError,
    UpstreamVersionChangedError,
    VariableBreadthUnreadError,
)
from dfo_data_tools.platform.wire.codes import registered_status
from dfo_data_tools.platform.wire.problem import Refusal

_GOLDEN = pathlib.Path(__file__).with_name("build_refusals.json")
_FIVE = FiveTuple(
    population_type=None,
    measured_property=None,
    stat_type=None,
    measurement_qualifier=None,
    measurement_denominator=None,
)
_ROWS: dict[str, Any] = {"ceiling_kind": "rows", "count": 11, "cap": 10}


def _record_conflict() -> ArtifactRecordConflictError:
    return ArtifactRecordConflictError(
        digest="sha256:d",
        tier=Tier.working,
        stored_bucket="a",
        stored_object_name="o",
        stored_size_bytes=1,
        incoming_bucket="b",
        incoming_object_name="o",
        incoming_size_bytes=2,
    )


def _pointed() -> OverCeilingError:
    exc = OverCeilingError("too many", **_ROWS)
    exc.pointer = "/set/window"
    return exc


CASES: Mapping[str, Callable[[], BaseException]] = {
    # Size ceilings.
    "OverCeilingError": lambda: OverCeilingError("too many", detail="Too many rows.", **_ROWS),
    "OverCeilingError-pointer": _pointed,
    "CapacityOverCeiling": lambda: CapacityOverCeiling("too many bytes", ceiling_kind="bytes"),
    "FoldPastCeiling": lambda: FoldPastCeiling("too many to fold", **_ROWS),
    "Frame1PastDecodeBound": lambda: Frame1PastDecodeBound("too long", ceiling_kind="bytes"),
    "AnalysisTooLarge": lambda: AnalysisTooLarge(ceiling_kind="analysis_nodes", count=9, cap=8),
    "SdmxCapExceededError": lambda: SdmxCapExceededError(
        "cap", cap_kind="rows", cap=10, observed=11
    ),
    "ParquetSizeBoundError": lambda: ParquetSizeBoundError("past its 10-byte bound"),
    "CollectionProbeCeilingExceededError": lambda: CollectionProbeCeilingExceededError("pairs"),
    # Reads out of time.
    "GraphDeadlineExceededError": lambda: GraphDeadlineExceededError("late"),
    "MemberReadDeadline": lambda: MemberReadDeadline(
        five_tuple=_FIVE, candidates_considered=0, candidate_cap=1
    ),
    # The definition and its members.
    "IdentityError": lambda: IdentityError("schema_violation", "no such axis"),
    "IdentityCollision": lambda: IdentityCollision(subject_id="spec_1"),
    "IdentityQuarantined": lambda: IdentityQuarantined(subject_id="spec_1", id_kind="spec"),
    "SpecNotFound": lambda: SpecNotFound(id="spec_1"),
    "SpecNotExportable": lambda: SpecNotExportable(spec_id="spec_1", detail="No StatVar."),
    "DefinitionNotReproducible": lambda: DefinitionNotReproducible(
        spec_ids=("spec_1",), detail="No such role.", undeclared_roles=("donor",)
    ),
    "MemberNotResolvable": lambda: MemberNotResolvable(members=("A",), truncated=True),
    "MemberNotResolvable-retryable": lambda: MemberNotResolvable(members=("A",), retryable=True),
    "DefinitionMemberNotResolvable": lambda: DefinitionMemberNotResolvable(members=("A",)),
    "DefinitionMemberNotResolvable-retryable": lambda: DefinitionMemberNotResolvable(
        members=("A",), retryable=True
    ),
    "MembersNotHeldError": lambda: MembersNotHeldError(stat_vars=["B", "A"]),
    "InvalidRoleRef": lambda: InvalidRoleRef(stat_var="A", role="donor"),
    "RoleIncompatible": lambda: RoleIncompatible(stat_var="A", role="donor", pinned_value="x"),
    "RoleSignatureIncompatible": lambda: RoleSignatureIncompatible(
        spec_id="spec_1", roles_by_stat_var={"A": ("x",), "B": ("y",)}
    ),
    "CurrencyRoleUndeclared": lambda: CurrencyRoleUndeclared(
        stat_var="A", role="donor", declared_roles=()
    ),
    "CompositeUnservable": lambda: CompositeUnservable("no such slot", identity_pointer="/query"),
    "CompositeWindowUnsupported": lambda: CompositeWindowUnsupported(composite="c"),
    "RollupNotSummableError": lambda: RollupNotSummableError(
        "not summable", axis="sex", precondition="not_declared_summable"
    ),
    # Facets.
    "DefaultFacetUndefinedError": lambda: DefaultFacetUndefinedError("no default"),
    "FacetNotAvailableError": lambda: FacetNotAvailableError("no such facet"),
    "FacetBindingUnsupportedError": lambda: FacetBindingUnsupportedError("no such binding"),
    "ExcludedByRegistry": lambda: ExcludedByRegistry(variables=("A",), provenances=("p",)),
    "FiguresKnownWrong": lambda: FiguresKnownWrong(variables=("A",), refused={}, fields={}),
    "UnSystemUnavailable": lambda: UnSystemUnavailable(variable="A", places=("country/KEN",)),
    # Conversion.
    "RecipeNotDeclaredError": lambda: RecipeNotDeclaredError("none", cause="recipe_undeclared"),
    "RoleAxisNotDeclaredError": lambda: RoleAxisNotDeclaredError("none"),
    "RoleAxisConflictError": lambda: RoleAxisConflictError("two"),
    "RateCoverageGapError": lambda: RateCoverageGapError(
        "gap", cause="rate_missing", entities=("country/KEN",)
    ),
    "NonCurrencyUnitError": lambda: NonCurrencyUnitError("not a currency", unit="Percent"),
    "RateTableInvalidError": lambda: RateTableInvalidError("no USD anchor"),
    # Upstream.
    "UpstreamVersionChangedError": lambda: UpstreamVersionChangedError("moved"),
    "PinnedPeriodGoneError": lambda: PinnedPeriodGoneError("gone"),
    "UpstreamResponseError": lambda: UpstreamResponseError("another variable"),
    "GraphReadError": lambda: GraphReadError("reset"),
    "SdmxTransportError": lambda: SdmxTransportError("reset"),
    "SdmxHttpError": lambda: SdmxHttpError("bad", upstream_status=502),
    "SdmxResponseError": lambda: SdmxResponseError("bad"),
    "SdmxQueryError": lambda: SdmxQueryError("no values"),
    "SdmxRoleCeilingError": lambda: SdmxRoleCeilingError("four roles", upstream_status=400),
    "SdmxMissingFilterError": lambda: SdmxMissingFilterError("missing", upstream_status=400),
    "SdmxUnsupportedFilterError": lambda: SdmxUnsupportedFilterError("no", upstream_status=400),
    "SdmxContainmentFilterError": lambda: SdmxContainmentFilterError("no", upstream_status=400),
    "SdmxIncompatibleVariablesError": lambda: SdmxIncompatibleVariablesError(
        "no", upstream_status=400
    ),
    "VariableBreadthUnreadError": lambda: VariableBreadthUnreadError(["f"]),
    "VariableBreadthUnreadError-defect": lambda: VariableBreadthUnreadError(["f"], transient=False),
    # Capacity, stores and faults of this side.
    "MintBackpressure": MintBackpressure,
    "MintBackgroundDeclined": MintBackgroundDeclined,
    "SpecRegistryUnavailable": lambda: SpecRegistryUnavailable("full"),
    "ArtifactWriteError": lambda: ArtifactWriteError(object_name="o", digest="sha256:d"),
    "ArtifactSigningError": lambda: ArtifactSigningError(
        bucket="b", object_name="o", digest="sha256:d"
    ),
    "ArtifactInventoryError": lambda: ArtifactInventoryError(digest="sha256:d"),
    "ArtifactInventoryError-write": lambda: ArtifactInventoryError(
        digest="sha256:d", tier=Tier.working, bucket="b", object_name="o"
    ),
    "ArtifactRecordConflictError": _record_conflict,
    "FrameError": lambda: FrameError("unknown_column", "an unknown column"),
    "DatasetDisagreementError": lambda: DatasetDisagreementError(
        "two datasets", dataset="p", stat_var="A"
    ),
    "DestinationUnclassifiedError": lambda: DestinationUnclassifiedError(
        destinations=["X"], dataset="p"
    ),
    "MixedGrainError": lambda: MixedGrainError(
        {"year": "2019", "month": "2019-01"}, stat_vars=["A"]
    ),
}


def _answer(exc: BaseException) -> dict[str, Any]:
    """What a client and the log read of a build that raised `exc`."""
    spec = classify_definition_exception(exc)
    assert spec is not None
    assert isinstance(exc, Exception)
    body = error_body(refusal_problem(exc))
    del body["trace_id"]
    return {
        "body": body,
        "retryable": spec.retryable,
        "stored_action": job_problem(spec)["action"],
        "source_down": source_down(exc),
        "log": None
        if spec.log is None
        else [logging.getLevelName(spec.log_level), spec.log_traceback, spec.log],
    }


@pytest.mark.parametrize("name", CASES)
def test_a_refusal_answers_the_recorded_problem(name: str) -> None:
    assert _answer(CASES[name]()) == json.loads(_GOLDEN.read_text())[name]


def test_the_recorded_problems_are_those_of_the_cases() -> None:
    assert json.loads(_GOLDEN.read_text()).keys() == CASES.keys()


@pytest.mark.parametrize("name", CASES)
def test_a_refusal_states_a_code_with_one_v2_problem_status(name: str) -> None:
    spec = classify_definition_exception(CASES[name]())
    assert spec is not None
    assert registered_status(spec.code) == spec.status


_NO_V2_CODE = {
    # A build reads no pivot, no choice of columns and no option of a request for a file.
    "CapabilityUnavailable",
    "ColumnNotDroppableError",
    "ColumnUnknownError",
    "PivotNotHomogeneousError",
    "PivotNotUniqueError",
    "PivotOverCellCapError",
    "PivotOverColumnCapError",
    # `later_files.xlsx_refused` answers for the first, and the writer strips the characters.
    "ExcelIllegalCharacterError",
    "ExcelLimitError",
    # `classify_conversion_exception` gives it the code of a build. Search answers its own.
    "RateTableInvalidError",
    # What a saved chart's analysis raises of a version that was taken down. `/v2` reads the
    # withdrawal of a version before its rows.
    "BuildBlocked",
    "NamedRowsRead",
    "PinnedRootRevoked",
    "SnapshotRevoked",
    # Of an id that a caller sends with a definition, or that only a saved chart names.
    "SpecIdMismatch",
    "SpecNotFound",
    # Of a stored version, its files and its roots, which a job or another route reads.
    "ArtifactExpired",
    "ArtifactNotFound",
    "HeadFrameUnreadable",
    "PinnedFileReplaced",
    "RenderingNotRecorded",
    "RootExpired",
    "RootNotStored",
    "RootRecipeMissing",
    "RootRenderingUnreadable",
    "SeveralMembers",
    "SnapshotInputsUnknown",
    "SnapshotNotFound",
    # Of an analysis run that records its frame and recipe.
    "PublishBytesDiverge",
    "PublishLineageDiverge",
    "RecipeDiverges",
    "RecipeFrameNotStored",
    "RecipeFrozen",
    "RecipeNotMigrated",
    "ReplayKeyHeld",
    # Of a caller without the grant.
    "PublishNotPermitted",
    "RefreshNotPermitted",
    "VerifyNotPermitted",
}


def _refusals(base: type[Refusal] = Refusal) -> Iterator[type[Refusal]]:
    for each in base.__subclasses__():
        yield each
        yield from _refusals(each)


def _has_v2_status(code: str) -> bool:
    try:
        registered_status(code)
    except LookupError:
        return False
    return True


def test_every_refusal_but_those_no_build_answers_states_a_v2_code() -> None:
    without = {
        each.__name__
        for each in _refusals()
        if isinstance(code := getattr(each, "code", None), str)
        and not each.__module__.startswith(("tests.", "dfo_apis.search."))
        and not _has_v2_status(code)
    }
    assert without == _NO_V2_CODE


if __name__ == "__main__":
    answers = {name: _answer(make()) for name, make in CASES.items()}
    _GOLDEN.write_text(json.dumps(answers, indent=1, sort_keys=True) + "\n")
