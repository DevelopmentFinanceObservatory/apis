"""Tests mint error classification for infrastructure failures, request refusals, and
conversion errors.
"""

from __future__ import annotations

import logging

import pytest
from dfo_frame_grammar import FrameError

from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.wire.codes.materialise import (
    InvalidRoleRef,
    RoleIncompatible,
    RoleSignatureIncompatible,
)
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_apis.stores.artifacts.errors import (
    ARTIFACT_INVENTORY_WRITE_FAILED_MARKER,
    ArtifactInventoryError,
    ArtifactRecordConflictError,
    ArtifactSigningError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.store import (
    Tier,
)
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxContainmentFilterError,
    SdmxHttpError,
    SdmxIncompatibleVariablesError,
    SdmxMissingFilterError,
    SdmxQueryError,
    SdmxTransportError,
    SdmxUnsupportedFilterError,
)
from dfo_data_tools.materialise.facets.group_facets import as_issue
from dfo_data_tools.materialise.output.formats import ExcelLimitError, ParquetSizeBoundError
from dfo_data_tools.materialise.output.reshape import (
    ColumnNotDroppableError,
    PivotNotHomogeneousError,
    PivotNotUniqueError,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    DatasetDisagreementError,
    DefaultFacetUndefinedError,
    DestinationUnclassifiedError,
    FacetNotAvailableError,
    MembersNotHeldError,
    UpstreamResponseError,
)

_DAC_RECIPE = "ConversionRecipeDAC"


def _spec_id_body(spec_id: str, *, definition: dict) -> dict:
    """Builds a `spec_id` mint request with a described-arm definition."""
    return {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": spec_id, "definition": definition},
        "options": {"bundle": False},
    }


class TestInfraFailuresClassifyAsHonestAndRetryable:
    """Graph, SDMX, and transient artifact-store failures map to retryable responses."""

    def test_graph_read_failure_maps_to_upstream_error(self):
        exc = GraphReadError("graph transport error calling '/v2/node': connection reset")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 502
        assert spec.code == "upstream_error"
        assert spec.retryable is True

    def test_graph_deadline_exceeded_maps_to_deadline_exceeded_not_upstream_error(self):
        """The deadline subclass maps to 504 before the general graph-read 502 arm."""
        exc = GraphDeadlineExceededError("the graph read exceeded its absolute caller deadline")

        spec = classify_definition_exception(exc)

        assert spec is not None
        assert spec.status == 504
        assert spec.code == "deadline_exceeded"
        assert spec.retryable is True

    def test_sdmx_read_failure_maps_to_upstream_error(self):
        exc = SdmxTransportError("SDMX transport error calling '/sdmx/v3/data/...': timed out")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 502
        assert spec.code == "upstream_error"
        assert spec.retryable is True

    def test_transient_artifact_write_failure_maps_to_service_unavailable(self):
        exc = ArtifactWriteError(object_name="sha256:deadbeef", digest="sha256:deadbeef")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 503
        assert spec.code == "service_unavailable"
        assert spec.retryable is True

    def test_transient_artifact_inventory_failure_maps_to_service_unavailable(self):
        exc = ArtifactInventoryError(digest="sha256:deadbeef")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 503
        assert spec.code == "service_unavailable"
        assert spec.retryable is True

    def test_base_artifact_signing_error_maps_to_service_unavailable(self):
        # An unwrapped signing error maps to a retryable outage.
        exc = ArtifactSigningError(
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:deadbeef",
            digest="sha256:deadbeef",
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 503
        assert spec.code == "service_unavailable"
        assert spec.retryable is True

    def test_upstream_response_inconsistency_maps_to_upstream_error(self):
        exc = UpstreamResponseError(
            "SDMX observation variable 'dcid:Other' does not match the requested stat_var"
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 502
        assert spec.code == "upstream_error"
        assert spec.retryable is True


class TestSdmxQueryErrorIsRequestInvalid:
    """Client-side SDMX query-shape errors map to non-retryable 400 refusals."""

    def test_sdmx_query_error_maps_to_request_invalid(self):
        exc = SdmxQueryError("entity role 'recipient' has no values")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 400
        assert spec.code == "request_invalid"
        assert spec.retryable is False
        assert spec.detail == "entity role 'recipient' has no values"


class TestRoleRefusalsAreNonRetryable422:
    """Scope role errors map to non-retryable 422 responses with one issue per role."""

    def test_invalid_role_ref_maps_to_a_422_with_a_pointer_at_the_role(self):
        exc = InvalidRoleRef(stat_var="dcid:MalariaGrantDisbursements", role="donor")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "invalid_role_ref"
        assert spec.retryable is False
        assert len(spec.issues) == 1
        assert spec.issues[0].pointer == "/input/scope/entities/donor"
        assert spec.issues[0].member == "donor"

    def test_role_incompatible_maps_to_a_422_with_a_pointer_at_the_role(self):
        exc = RoleIncompatible(
            stat_var="dcid:Health-ODAGrants-ETH",
            role="DevelopmentFinanceRecipient",
            pinned_value="country/ETH",
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "role_incompatible"
        assert spec.retryable is False
        assert len(spec.issues) == 1
        assert spec.issues[0].pointer == "/input/scope/entities/DevelopmentFinanceRecipient"
        assert spec.issues[0].member == "DevelopmentFinanceRecipient"


class TestRoleSignatureIncompatibleIsNonRetryable422:
    """Described-arm members with different role signatures map to non-retryable 422 responses."""

    def test_maps_to_a_422_with_one_issue_per_disagreeing_member(self):
        exc = RoleSignatureIncompatible(
            spec_id="spec_exemplar",
            roles_by_stat_var={
                "ODAGrantsAmount": ("recipient",),
                "ODALoansAmount": ("provider",),
            },
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "role_signature_incompatible"
        assert spec.retryable is False
        assert {issue.member for issue in spec.issues} == {"ODAGrantsAmount", "ODALoansAmount"}


class TestSdmxDeterministicRejectionsAreNotRetryable:
    """Typed SDMX query errors map to request or internal refusals.
    Generic HTTP errors remain 502.
    """

    def test_missing_filter_error_is_non_retryable_internal_error(self):
        exc = SdmxMissingFilterError(
            "missing required SDMX component filter: variableMeasured", upstream_status=400
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False

    def test_unsupported_filter_error_is_non_retryable_internal_error(self):
        exc = SdmxUnsupportedFilterError(
            "unsupported SDMX component filter: scalingFactor", upstream_status=400
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False

    def test_containment_filter_error_is_non_retryable_internal_error(self):
        exc = SdmxContainmentFilterError(
            "require containedInPlace+ and typeOf", upstream_status=400
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False

    def test_incompatible_variables_error_is_non_retryable_internal_error(self):
        exc = SdmxIncompatibleVariablesError(
            "incompatible observationProperties", upstream_status=400
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False

    def test_members_not_held_lists_every_absent_stat_var(self):
        absent = [f"AbsentStatVar{i}" for i in range(3)]
        exc = MembersNotHeldError(stat_vars=list(reversed(absent)))

        spec = classify_definition_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "member_not_resolvable"
        assert spec.retryable is False
        assert spec.log == f"Refusal members_not_held: {exc}"
        assert (spec.log_level, spec.log_traceback) == (logging.ERROR, True)
        assert [issue.member for issue in spec.issues or ()] == absent

    def test_a_dataset_disagreement_is_a_server_fault_whose_detail_names_the_dataset(self):
        exc = DatasetDisagreementError(
            "'dcid:Member' is a member of dataset 'provenance/Elected', and its facet "
            "selection chose provenance 'provenance/Other'",
            dataset="provenance/Elected",
            stat_var="dcid:Member",
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False
        assert "provenance/Elected" in spec.detail
        assert [issue.member for issue in spec.issues or ()] == ["dcid:Member"]

    def test_an_unclassified_destination_is_a_server_fault_whose_detail_names_it(self):
        exc = DestinationUnclassifiedError(
            destinations=["SomeNewAgency"], dataset="provenance/OECDDAC2A"
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False
        assert "SomeNewAgency" in spec.detail

    def test_a_frame_the_grammar_refuses_is_a_typed_server_fault(self):
        exc = FrameError(
            "unknown_column", "row carries unknown column(s): ['stat_var_exampleAxis']"
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 500
        assert spec.code == "internal_error"
        assert spec.retryable is False
        assert "stat_var_exampleAxis" in spec.detail

    def test_plain_sdmx_http_error_still_classifies_as_upstream_error(self):
        """An untyped `SdmxHttpError` remains a retryable 502."""
        exc = SdmxHttpError(
            "some other mixer rejection this client doesn't type", upstream_status=400
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 502
        assert spec.code == "upstream_error"
        assert spec.retryable is True


class TestFormatSizeRefusalsAreNonRetryable:
    """Excel and Parquet size limits map to non-retryable 422 refusals."""

    def test_excel_limit_maps_to_excel_limit_422(self):
        exc = ExcelLimitError("17000 columns exceeds Excel's 16384-column limit")

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "excel_limit"
        assert spec.retryable is False
        assert spec.detail == "17000 columns exceeds Excel's 16384-column limit"

    def test_parquet_size_bound_maps_to_too_many_rows_422(self):
        exc = ParquetSizeBoundError("parquet output exceeds its 1000-byte size bound")

        spec = classify_definition_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "too_many_rows"
        assert spec.retryable is False
        assert spec.detail == "parquet output exceeds its 1000-byte size bound"


def test_pivot_not_unique_names_each_duplicate_key_then_each_varying_column():
    exc = PivotNotUniqueError(
        "pivot on index='recipient', columns='time_period' is not unique",
        duplicate_keys=(("country/KEN", "2015"),),
        truncated=False,
        varying=(("provider", 30), ("sector", 4)),
    )

    spec = classify_mint_exception(exc)

    assert spec is not None
    assert spec.code == "pivot_not_unique"
    assert [(i.pointer, i.member, i.axis) for i in spec.issues] == [
        ("/options/pivot", "('country/KEN', '2015')", None),
        ("/options/pivot", None, "provider"),
        ("/options/pivot", None, "sector"),
    ]


@pytest.mark.parametrize(
    ("aggregate_type", "code"),
    [
        (DefaultFacetUndefinedError, "default_facet_undefined"),
        (FacetNotAvailableError, "facet_not_available"),
    ],
)
def test_a_refusal_on_three_axes_serves_each_issue_with_its_own_code_and_detail(
    aggregate_type, code
):
    errors = {
        "unit": DefaultFacetUndefinedError("unit has no default", facet_pointer="/facets/unit"),
        "provenance": FacetNotAvailableError(
            "provenance bound to nothing", facet_pointer="/facets/provenance"
        ),
        "measurementMethod": FacetNotAvailableError(
            "method has no observations", facet_pointer="/facets/measurementMethod"
        ),
    }
    aggregate = aggregate_type(
        "one or more facet axes could not be resolved",
        issues=tuple(as_issue(axis, error) for axis, error in errors.items()),
    )

    spec = classify_mint_exception(aggregate)

    assert spec is not None
    assert spec.code == code
    assert spec.detail == str(aggregate)
    wire = [issue.model_dump(mode="json", exclude_none=True) for issue in spec.issues or ()]
    assert [(issue["axis"], issue["code"], issue["detail"]) for issue in wire] == [
        (axis, error.code, str(error)) for axis, error in errors.items()
    ]


class TestPivotNotHomogeneousCarriesPointerIssuesAndTruncated:
    """`PivotNotHomogeneousError` maps to `/options/pivot` with one issue per offender."""

    def test_pivot_not_homogeneous_maps_to_422_with_pointer_issues_and_truncated(self):
        exc = PivotNotHomogeneousError(
            "pivot on index='recipient' would merge rows that differ on column(s) it drops",
            offenders=(("unit", "country/KEN", ("EUR", "USD")),),
            truncated=False,
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "pivot_not_homogeneous"
        assert spec.retryable is False
        assert spec.pointer is None
        assert spec.truncated is False
        assert len(spec.issues) == 1
        assert spec.issues[0].pointer == "/options/pivot"
        assert spec.issues[0].member == "unit='country/KEN'"

    def test_pivot_not_homogeneous_truncated_flag_passes_through(self):
        exc = PivotNotHomogeneousError(
            "pivot on index='recipient' would merge rows that differ on column(s) it drops "
            "(truncated)",
            offenders=(("unit", "country/KEN", ("EUR", "USD")),),
            truncated=True,
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.truncated is True


class TestColumnNotDroppableCarriesOneIssuePerColumn:
    """`ColumnNotDroppableError` maps to `/options/columns`, with one issue per column."""

    def test_column_not_droppable_maps_to_422_with_one_issue_per_column(self):
        exc = ColumnNotDroppableError(
            "column(s) ('stat_var', 'unit') are grain, unit, or provenance and cannot be dropped",
            columns=("stat_var", "unit"),
        )

        spec = classify_mint_exception(exc)

        assert spec is not None
        assert spec.status == 422
        assert spec.code == "column_not_droppable"
        assert spec.retryable is False
        assert len(spec.issues) == 2
        assert [issue.pointer for issue in spec.issues] == ["/options/columns", "/options/columns"]
        assert [issue.member for issue in spec.issues] == ["stat_var", "unit"]
        assert "stat_var" in spec.detail
        assert "unit" in spec.detail


def test_artifact_record_conflict_stays_non_retryable_and_names_a_reconciliation_warning():
    exc = ArtifactRecordConflictError(
        digest="sha256:deadbeef",
        tier=Tier.working,
        stored_bucket="dev-fin-observatory-datasets-working",
        stored_object_name="sha256:deadbeef",
        stored_size_bytes=100,
        incoming_bucket="dev-fin-observatory-datasets-working-v2",
        incoming_object_name="sha256:deadbeef",
        incoming_size_bytes=120,
    )
    exc.subject_id = "spec_abc123"
    exc.content_version = "cv_deadbeef"

    spec = classify_mint_exception(exc)

    assert spec is not None
    assert spec.status == 500
    assert spec.retryable is False
    # The request path logs the line the problem names (`dfo_data_tools.platform.wire.problem.log_problem`).
    assert spec.log is not None
    assert spec.log_level == logging.WARNING
    assert all(part in spec.log for part in ("spec_abc123", "cv_deadbeef", "sha256:deadbeef"))


def test_artifact_inventory_write_failure_names_the_reconciliation_marker():
    """A failed inventory write after object storage logs the orphan marker."""
    exc = ArtifactInventoryError(
        digest="sha256:deadbeef",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:deadbeef",
    )

    spec = classify_mint_exception(exc)

    assert spec is not None
    assert spec.status == 503
    assert spec.retryable is True
    assert spec.log is not None
    assert spec.log_level == logging.ERROR
    assert spec.log.startswith(ARTIFACT_INVENTORY_WRITE_FAILED_MARKER)
    assert "sha256:deadbeef" in spec.log


def test_artifact_inventory_lookup_failure_does_not_name_the_reconciliation_marker():
    """A failed lookup leaves the object intact. The orphan marker applies to inventory writes."""
    exc = ArtifactInventoryError(digest="sha256:deadbeef", tier=Tier.working)

    spec = classify_mint_exception(exc)

    assert spec is not None
    assert spec.status == 503
    assert ARTIFACT_INVENTORY_WRITE_FAILED_MARKER not in (spec.log or "")


def test_artifact_write_failure_does_not_name_the_reconciliation_marker():
    """A failed object write leaves no orphan to reconcile."""
    exc = ArtifactWriteError(object_name="sha256:deadbeef", digest="sha256:deadbeef")

    spec = classify_mint_exception(exc)

    assert spec is not None
    assert spec.status == 503
    assert ARTIFACT_INVENTORY_WRITE_FAILED_MARKER not in (spec.log or "")


# A subject-only StatVar whose SDMX body names no place on its last row.
