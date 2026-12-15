"""The mint door's exception inventory: the types its classifier maps, which
`dfo_apis.datasets.doors.minting.mint.build_mint_door` registers on its `DoorContribution`, and one real
instance of each.
"""

from __future__ import annotations

from dfo_frame_grammar import FrameError

from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.serving.heads.kinds.spec_id import EntityKindRefused, WindowOverCap
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.wire.codes.materialise import (
    CapabilityUnavailable,
    CompositeUnservable,
    CompositeWindowUnsupported,
    CurrencyRoleUndeclared,
    DefinitionNotReproducible,
    ExcludedByRegistry,
    InvalidRoleRef,
    MalformedSidecarIdentity,
    MemberNotResolvable,
    RoleIncompatible,
    RoleSignatureIncompatible,
    SpecNotExportable,
    SpecNotFound,
    UnSystemUnavailable,
)
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.role_kinds import RoleKindRefused
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.stores.artifacts.errors import (
    ArtifactInventoryError,
    ArtifactRecordConflictError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.store import (
    Tier,
)
from dfo_apis.stores.specs.errors import SpecIdMismatch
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
from dfo_data_tools.indexes.statvar_members.member_groups import MemberReadDeadline
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.output.formats import (
    ExcelIllegalCharacterError,
    ExcelLimitError,
    ParquetSizeBoundError,
)
from dfo_data_tools.materialise.output.reshape import (
    ColumnNotDroppableError,
    ColumnUnknownError,
    PivotNotHomogeneousError,
    PivotNotUniqueError,
    PivotOverCellCapError,
    PivotOverColumnCapError,
    RollupNotSummableError,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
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
    UpstreamResponseError,
    UpstreamVersionChangedError,
    VariableBreadthUnreadError,
)
from dfo_data_tools.platform.wire.problem import Refusal

MINT_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    # Every door renders any refusal (`dfo_apis.datasets.wire.refusals.classify`).
    Refusal,
    MixedGrainError,
    MemberNotResolvable,
    DefinitionNotReproducible,
    SpecNotExportable,
    RoleSignatureIncompatible,
    CapabilityUnavailable,
    QueryOptionsInvalid,
    SpecNotFound,
    MalformedSidecarIdentity,
    # A sidecar whose identity hashes to another id (`kinds.spec_id.admit_sidecar`).
    SpecIdMismatch,
    InvalidRoleRef,
    RoleIncompatible,
    CurrencyRoleUndeclared,
    CompositeUnservable,
    CompositeWindowUnsupported,
    WindowOverCap,
    EntityKindRefused,
    RecipeNotDeclaredError,
    RateCoverageGapError,
    NonCurrencyUnitError,
    FacetBindingUnsupportedError,
    RateTableInvalidError,
    ExcludedByRegistry,
    UnSystemUnavailable,
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    OverCeilingError,
    MembersNotHeldError,
    DatasetDisagreementError,
    DestinationUnclassifiedError,
    FrameError,
    CollectionProbeCeilingExceededError,
    ExcelLimitError,
    ExcelIllegalCharacterError,
    ParquetSizeBoundError,
    RollupNotSummableError,
    PivotNotUniqueError,
    PivotOverColumnCapError,
    PivotOverCellCapError,
    PivotNotHomogeneousError,
    ColumnNotDroppableError,
    ColumnUnknownError,
    UpstreamVersionChangedError,
    MintBackpressure,
    VariableBreadthUnreadError,
    # A mint over the inline budget submits an operation, which a full backlog refuses.
    OperationBacklogFull,
    GraphDeadlineExceededError,
    MemberReadDeadline,
    GraphReadError,
    SdmxQueryError,
    SdmxTransportError,
    SdmxHttpError,
    SdmxResponseError,
    SdmxRoleCeilingError,
    SdmxCapExceededError,
    SdmxMissingFilterError,
    SdmxUnsupportedFilterError,
    SdmxContainmentFilterError,
    SdmxIncompatibleVariablesError,
    UpstreamResponseError,
    ArtifactRecordConflictError,
    ArtifactWriteError,
    ArtifactInventoryError,
    # Classified at the surface level, but listed here because version writes
    # can raise it.
    DatasetsStoreUnavailable,
)

MINT_EXCEPTION_EXEMPLARS: tuple[BaseException, ...] = (
    MixedGrainError({"year": "2019", "month": "2019-01"}, stat_vars=("dcid:exemplar",)),
    MemberNotResolvable(members=("dcid:exemplar",)),
    DefinitionNotReproducible(spec_ids=("spec_exemplar",), detail="exemplar"),
    SpecNotExportable(spec_id="spec_exemplar", detail="exemplar"),
    RoleSignatureIncompatible(
        spec_id="spec_exemplar", roles_by_stat_var={"dcid:exemplar": ("recipient",)}
    ),
    CapabilityUnavailable(detail="exemplar"),
    QueryOptionsInvalid(pointer="/options/groupby/levels", detail="exemplar"),
    SpecNotFound(subject_id="spec_exemplar", pointer="/input/spec_id"),
    MalformedSidecarIdentity(detail="exemplar", pointer="/input/spec_id"),
    SpecIdMismatch(supplied="spec_exemplar", computed="spec_exemplar_computed"),
    InvalidRoleRef(stat_var="dcid:exemplar", role="exemplar"),
    RoleIncompatible(stat_var="dcid:exemplar", role="exemplar"),
    CurrencyRoleUndeclared(stat_var="dcid:exemplar", role="exemplar", declared_roles=("exemplar",)),
    CompositeUnservable("exemplar", identity_pointer="/slots/0"),
    CompositeWindowUnsupported(composite="provenance/exemplar"),
    WindowOverCap(
        pointer="/input/scope/window",
        start_year=1960,
        end_year=2060,
        too_long=WindowTooLong(
            read=TimeWindow(start_year=1960, end_year=2060),
            years=101,
            cap=80,
            first_year=1960,
            last_year=2087,
        ),
    ),
    EntityKindRefused(
        pointer="/input/scope/entities/origin",
        refused=RoleKindRefused(
            role="origin",
            axis="origin",
            dcid="Count_Person",
            kind="stat_var",
            allowed=("country", "organisation"),
            family=None,
        ),
    ),
    RecipeNotDeclaredError("exemplar", cause="recipe_undeclared"),
    RateCoverageGapError("exemplar", cause="currency_unmapped", entities=("CurrencyExemplar",)),
    NonCurrencyUnitError("exemplar", unit="Exemplar"),
    FacetBindingUnsupportedError("exemplar"),
    RateTableInvalidError("exemplar"),
    ExcludedByRegistry(variables=("Exemplar",), provenances=("dc/base/Exemplar",)),
    UnSystemUnavailable(variable="undata/exemplar/Exemplar", places=("country/Exemplar",)),
    DefaultFacetUndefinedError("exemplar"),
    FacetNotAvailableError("exemplar"),
    OverCeilingError("exemplar", ceiling_kind="rows", count=1, cap=1),
    MembersNotHeldError(stat_vars=("exemplar",)),
    DatasetDisagreementError("exemplar", dataset="provenance/Exemplar", stat_var="dcid:exemplar"),
    DestinationUnclassifiedError(destinations=("Exemplar",), dataset="provenance/Exemplar"),
    FrameError("exemplar", "exemplar"),
    CollectionProbeCeilingExceededError("exemplar"),
    ExcelLimitError("exemplar"),
    ExcelIllegalCharacterError("exemplar", row=0, column=0),
    ParquetSizeBoundError("exemplar"),
    RollupNotSummableError("exemplar", axis="exemplar-axis", precondition="exemplar-precondition"),
    PivotNotUniqueError(
        "exemplar",
        duplicate_keys=(("exemplar-index", "exemplar-columns"),),
        truncated=False,
    ),
    PivotOverColumnCapError("exemplar", count=1, cap=1),
    PivotOverCellCapError("exemplar", count=1, cap=1),
    PivotNotHomogeneousError(
        "exemplar",
        offenders=(("exemplar-column", "exemplar-index", ("exemplar-a", "exemplar-b")),),
        truncated=False,
    ),
    ColumnNotDroppableError("exemplar", columns=("exemplar",)),
    ColumnUnknownError("exemplar", column="exemplar"),
    UpstreamVersionChangedError("exemplar"),
    MintBackpressure(),
    VariableBreadthUnreadError(["fExemplarA", "fExemplarB"]),
    VariableBreadthUnreadError(["fExemplarA", "fExemplarB"], transient=False),
    OperationBacklogFull(in_flight=1, limit=1),
    GraphDeadlineExceededError("exemplar"),
    MemberReadDeadline(five_tuple=FiveTuple(), candidates_considered=0, candidate_cap=1),
    GraphReadError("exemplar"),
    SdmxQueryError("exemplar"),
    SdmxTransportError("exemplar"),
    SdmxHttpError("exemplar", upstream_status=502),
    SdmxResponseError("exemplar"),
    SdmxRoleCeilingError("exemplar", upstream_status=400),
    SdmxCapExceededError("exemplar", cap_kind="rows", cap=1, observed=2),
    SdmxMissingFilterError("exemplar", upstream_status=400),
    SdmxUnsupportedFilterError("exemplar", upstream_status=400),
    SdmxContainmentFilterError("exemplar", upstream_status=400),
    SdmxIncompatibleVariablesError("exemplar", upstream_status=400),
    UpstreamResponseError("exemplar"),
    ArtifactRecordConflictError(
        digest="sha256:exemplar",
        tier=Tier.working,
        stored_bucket="exemplar-bucket",
        stored_object_name="sha256:exemplar",
        stored_size_bytes=1,
        incoming_bucket="exemplar-bucket-2",
        incoming_object_name="sha256:exemplar",
        incoming_size_bytes=2,
    ),
    ArtifactWriteError(object_name="sha256:exemplar", digest="sha256:exemplar"),
    ArtifactInventoryError(digest="sha256:exemplar"),
    DatasetsStoreUnavailable("exemplar"),
)
