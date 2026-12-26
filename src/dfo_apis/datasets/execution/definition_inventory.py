"""Exception inventories shared by definition routes and jobs."""

from __future__ import annotations

from collections.abc import Mapping

from dfo_frame_grammar import FrameError

from dfo_apis.datasets.execution.mint_inventory import MINT_EXCEPTION_EXEMPLARS
from dfo_apis.datasets.frames.query_options import (
    QueryOptionsInvalid,
)
from dfo_apis.datasets.serving.heads.heads import (
    DefinitionMemberNotResolvable,
    SpecNotFound,
)
from dfo_apis.datasets.serving.heads.kinds.spec_id import (
    EntityKindRefused,
    WindowOverCap,
)
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.reads.definition_deps import (
    StoredTraceMissingResolvedStatVars,
    without_pointers,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.wire.codes.materialise import (
    CapabilityUnavailable,
    CompositeUnservable,
    CompositeWindowUnsupported,
    CurrencyRoleUndeclared,
    DefinitionNotReproducible,
    ExcludedByRegistry,
    MalformedSidecarIdentity,
    RoleSignatureIncompatible,
    SpecNotExportable,
    UnSystemUnavailable,
)
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.role_kinds import RoleKindRefused
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.stores.artifacts.errors import (
    ArtifactInventoryError,
    ArtifactRecordConflictError,
    ArtifactWriteError,
)
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotRevoked,
)
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecIdMismatch,
    SpecRegistryUnavailable,
)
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

_DEFINITION_POINTER = "/definition"


class DefinitionBackpressure(Backpressure):
    """The retrieval semaphore is full. It maps to retryable `service_unavailable`, 503."""

    code = "service_unavailable"

    detail = (
        "the definition retrieval door is at its concurrent-materialisation capacity right "
        "now; retry"
    )


# The failures of member resolution: its graph reads fail or run past a deadline, and building
# requests from the identity raises `CurrencyRoleUndeclared` for a unit request whose currency
# role the `StatVar` shape lacks.
_RESOLUTION_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    GraphReadError,
    GraphDeadlineExceededError,
    MemberReadDeadline,
    CurrencyRoleUndeclared,
    # A composite identity's components are derived and resolved with its members
    # (`adapter.resolve_definition_members`). A composite reading one side's destinations
    # refuses while that side's population is unavailable, there and before its run reads
    # (`serve.materialise_components`).
    CompositeUnservable,
    CompositeWindowUnsupported,
    DestinationUnclassifiedError,
)

# The failures of a materialisation run, which the definition and options routes make.
_RUN_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    MixedGrainError,
    MembersNotHeldError,
    DatasetDisagreementError,
    CollectionProbeCeilingExceededError,
    UpstreamVersionChangedError,
    UpstreamResponseError,
    UnSystemUnavailable,
    # A rebuild at one place whose tie needs an unread whole-variable breadth refuses rather
    # than store another facet (`current.serve_current`).
    VariableBreadthUnreadError,
    # A materialisation and a head-hit render have a reservation of the byte ledger.
    MintBackpressure,
    # A frame the grammar refuses, built fresh or read back from the store.
    FrameError,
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
    # A rebuild stores the canonical frame and the statistics.
    ArtifactRecordConflictError,
    ArtifactWriteError,
    ArtifactInventoryError,
)

# The refusals every retrieval route can raise.
_ANY_ROUTE_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    SpecNotFound,
    DefinitionMemberNotResolvable,
    StoredTraceMissingResolvedStatVars,
    FacetNotAvailableError,
    QueryOptionsInvalid,
    DefinitionBackpressure,
    # Admission of a posted definition raises these. The mint and register classifiers map them.
    MalformedSidecarIdentity,
    DefinitionNotReproducible,
    SpecNotExportable,
    RoleSignatureIncompatible,
    OverCeilingError,
    WindowOverCap,
    # The surface composes the store classifier. Version and head writes can raise this type.
    DatasetsStoreUnavailable,
    # Resolving a registered id registers its served identity when that one is new
    # (`kinds.spec_id.resolve_served_definition`), which refuses a colliding identity.
    IdentityCollision,
    # The spec reader raises it for a quarantined id, which every route reads.
    IdentityQuarantined,
    # The spec reader, `register_definition` and `register_served_definition` raise it when the
    # registry pool has no connection free.
    SpecRegistryUnavailable,
    *_RESOLUTION_EXCEPTION_TYPES,
)

# The refusals of the currency check and the materialisation behind it, which the definition
# and options routes run and the members route does not. Resolution confirms registration and a
# head names a recorded version, so only a revoked version reaches this door from the snapshot
# loader. A rebuild over the inline budget submits an operation, which a full backlog refuses.
_MATERIALISING_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    OperationBacklogFull,
    DefaultFacetUndefinedError,
    ExcludedByRegistry,
    RecipeNotDeclaredError,
    RateCoverageGapError,
    NonCurrencyUnitError,
    FacetBindingUnsupportedError,
    RateTableInvalidError,
    SnapshotRevoked,
    *_RUN_EXCEPTION_TYPES,
)

# The refusals of the requested rendering, which only the definition route renders: a head hit
# renders a missing format from the stored frame, and a rebuild renders the request.
_RENDERING_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    CapabilityUnavailable,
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
)

# The types above the mint door raises too, whose exemplars it declares.
_SHARED_WITH_MINT_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    OperationBacklogFull,
    DefaultFacetUndefinedError,
    *_RESOLUTION_EXCEPTION_TYPES,
    *_RUN_EXCEPTION_TYPES,
    *_RENDERING_EXCEPTION_TYPES,
)

SERVING_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    *_ANY_ROUTE_EXCEPTION_TYPES,
    *_MATERIALISING_EXCEPTION_TYPES,
)
"""The refusals of serving a registered id's current version (`served_spec`, then
`serve_spec`), the requested rendering aside."""

ROUTE_EXCEPTION_TYPES: Mapping[str, tuple[type[Exception], ...]] = {
    "datasets.definition": (*SERVING_EXCEPTION_TYPES, *_RENDERING_EXCEPTION_TYPES),
    # A posted body is verified against the path id on the options and members routes. The
    # options route registers a posted definition, refusing a flow-role entity of a kind its
    # role does not take (`kinds.spec_id.register_sidecar`).
    "datasets.options": (*SERVING_EXCEPTION_TYPES, SpecIdMismatch, EntityKindRefused),
    "datasets.members": (*_ANY_ROUTE_EXCEPTION_TYPES, SpecIdMismatch),
}
"""The refusals each route of this door can raise, keyed by the code registry's endpoint name.
The door's `exception_types` is their union."""


_EXCEPTION_EXEMPLARS: tuple[BaseException, ...] = (
    SpecNotFound(id="spec_exemplar"),
    DefinitionMemberNotResolvable(members=("spec_exemplar",)),
    StoredTraceMissingResolvedStatVars(subject_id="spec_exemplar", content_version="cv_exemplar"),
    without_pointers(FacetNotAvailableError("exemplar", facet_pointer="/facets/exemplar")),
    without_pointers(
        ExcludedByRegistry(variables=("Exemplar",), provenances=("dc/base/Exemplar",))
    ),
    QueryOptionsInvalid(pointer="/options/exemplar", detail="exemplar"),
    DefinitionBackpressure(),
    MalformedSidecarIdentity(detail="exemplar", pointer=_DEFINITION_POINTER),
    SpecIdMismatch(supplied="spec_exemplar", computed="spec_exemplar_computed"),
    SpecRegistryUnavailable("registry write pool exhausted"),
    DefinitionNotReproducible(spec_ids=("spec_exemplar",), detail="exemplar"),
    SpecNotExportable(spec_id="spec_exemplar", detail="exemplar"),
    RoleSignatureIncompatible(
        spec_id="spec_exemplar", roles_by_stat_var={"dcid:exemplar": ("recipient",)}
    ),
    OverCeilingError("exemplar", ceiling_kind="rows", count=1, cap=1),
    WindowOverCap(
        pointer=f"{_DEFINITION_POINTER}/identity/requested_window",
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
        pointer=f"{_DEFINITION_POINTER}/identity/entities/origin",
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
    DatasetsStoreUnavailable("exemplar"),
    SnapshotRevoked(id="spec_exemplar", content_version="cv_exemplar", reason=None),
    IdentityCollision(subject_id="spec_exemplar"),
    IdentityQuarantined(subject_id="spec_exemplar", id_kind="spec"),
    # The mint's exemplars of the materialisation and rendering refusals both doors raise.
    *(
        exemplar
        for exemplar in MINT_EXCEPTION_EXEMPLARS
        if isinstance(exemplar, _SHARED_WITH_MINT_EXCEPTION_TYPES)
    ),
)
"""An exemplar of every refusal the door's routes raise."""

ROUTE_EXCEPTION_EXEMPLARS: Mapping[str, tuple[BaseException, ...]] = {
    endpoint: tuple(exemplar for exemplar in _EXCEPTION_EXEMPLARS if isinstance(exemplar, declared))
    for endpoint, declared in ROUTE_EXCEPTION_TYPES.items()
}
"""The exemplars of the refusals each route of this door raises (`ROUTE_EXCEPTION_TYPES`)."""

SERVING_EXCEPTION_EXEMPLARS: tuple[BaseException, ...] = tuple(
    exemplar for exemplar in _EXCEPTION_EXEMPLARS if isinstance(exemplar, SERVING_EXCEPTION_TYPES)
)
"""The exemplars of `SERVING_EXCEPTION_TYPES`, for a door that serves a registered id as this
door does."""
