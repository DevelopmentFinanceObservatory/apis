from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, get_args

from dfo_data_tools.indexes.code_index.model.scope_conventions import ProviderScope  # noqa: F401 -- re-exported by dfo_apis.search.models
from dfo_data_tools.platform.vocabulary.roles import RoleAxis  # noqa: F401 -- re-exported by dfo_apis.search.models

SCHEMA_VERSION = 1


def require_schema_version_int(value: object) -> object:
    """Reject booleans and floats, which `Literal[1]` would otherwise coerce."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("schema_version must be the integer 1")
    return value


# After GA, changes to these v1 contract values need a major version bump.
StatusLiteral = Literal["definite", "candidates", "no_data", "unsupported"]
DeclinedReason = Literal["out_of_scope", "requires_analysis"]
OperationVerb = Literal["rank", "aggregate", "growth", "share_of", "explain", "forecast", "report"]
OperationAxis = Literal["place", "origin", "destination", "category", "year"]
BindingKind = Literal["value", "set", "unbound"]
Axis = Literal["what", "how", "where", "when", "source"]
# `unit` and `method` are byline tokens with no request slot.
SentenceAxis = Literal[Axis, "unit", "method"]
SentenceSegment = Literal["coverage", "heading", "byline", "departure", "assumption"]

# Why a slot has its value, independently of its `BindingKind`.
BindingProvenance = Literal[
    "binder", "text_recognized", "measure_elected", "declared_default", "declared_grouping"
]

# Kept apart from `Axis`: `measurementMethod` and `unit` have no request-slot axis.
FacetAxis = Literal["provenance", "measurementMethod", "unit"]

FACET_AXIS_SCHEMA_VERSION: dict[str, int] = {
    "provenance": 1,
    "measurementMethod": 1,
    "unit": 1,
}
"""The schema version that introduced each facet axis. An unknown axis is 400; a version above the
running `SCHEMA_VERSION` is 422. No axis exercises the latter, so tests patch one in.
"""

EntryPath = Literal["raw_text", "parsed", "dataset_resubmit"]
ValueKind = Literal["entity", "enum_value", "time_window", "source", "literal"]
DataCommonsId = Literal["dfo", "base", "un_system"]
"""Must mirror `OriginId`."""
SourceRefKind = Literal["provenance", "dataset", "source"]
SourcePolarity = Literal["include", "exclude"]
EntityRoleKey = Literal["observationAbout", "origin", "destination"]
"""`origin` and `destination` name axes, never a `StatVar`'s declared property."""
NoDataReason = Literal[
    "source_not_resolved",
    "source_ambiguous",
    "source_code_not_held",
    "source_code_ambiguous",
    "source_code_shares_variable",
    "entity_not_resolved",
    "entity_ambiguous",
    "entity_set_too_large",
    "entity_role_not_admitted",
    "variable_not_resolved",
    "role_not_resolved",
    "unit_not_resolved",
    "rate_coverage_gap",
    "no_matching_slice",
    "binding_mismatch",
    "denominator_not_available",
    "no_observations",
    "facet_not_available",
    "role_incompatible",
    "role_signature_incompatible",
    "qualifier_not_bound",
    "timed_out",
]
NoDataCategory = Literal["unresolved", "absent"]
QuantityForm = Literal["per_person", "per_head_base", "per_area", "rate", "share"]
DepartureCode = Literal[
    "closest_match",
    "measure_not_applied",
    "answer_unconfirmed",
    "codes_summed",
    "operation_not_applied",
    "breakdown_not_applied",
    "entity_unavailable",
    "member_unavailable",
    "year_unavailable",
    "modelled_values",
    "group_read_as_members",
    "whole_total_read",
    "whole_total_unpublished",
    "official_donors_read",
    "direction_discarded",
    "organisation_read_as_source",
    "direction_inferred",
    "organisation_read_as_party",
    "core_contribution_read",
    "dataset_defaulted",
    "scope_limited",
]
"""Every way an answer can differ from its request, in precedence order. Closed: none is a
`Warning.code` or refusal code.
"""
DEPARTURE_ORDER: tuple[DepartureCode, ...] = get_args(DepartureCode)
type UndirectedRule = Literal["complement", "operation", "declaration", "coverage"]
"""Why a place named without a direction is read on one flow axis."""
ScopeAxis = Literal["sector", "region", "measure_basis", "provider", "donor", "recipient"]
"""In the order defaults are derived: a provider scope fixes the basis a measure basis default
follows. Only a whole request reads `donor` and `recipient`.
"""
SCOPE_AXES: tuple[ScopeAxis, ...] = get_args(ScopeAxis)
EntryProvenance = Literal["explicit", "carried"]
ChoiceProvenance = Literal["explicit", "carried", "default"]
"""In precedence order; the default is derived after both entries."""
OptionStatus = Literal["available", "partial", "unavailable"]
ScopeReasonCode = Literal[
    "provider_not_offered",
    "imputed_coverage",
    "basis_not_published",
    "residuals_need_summed_region",
    "conflicts_with",
    "carried_choice_not_applied",
    "stated_choice_not_applied",
    "option_not_covered",
    "contributions_counted",
    "multilateral_destination",
    "part_outside_whole",
    "coverage_unknown",
    "source_excluded",
]
"""Closed and separate from `Warning.code` and refusal codes."""
ComponentRole = Literal["whole", "bilateral", "imputed", "headline_net", "headline_ge"]
SCOPE_OPTION_ID_PATTERN = r"^(sector|region|measure_basis|provider|donor|recipient):[A-Za-z0-9_+]+$"
"""One option has one id on every part, so carried entries and calculations compare ids."""
MeasureAskedKind = Literal["named", "elected"]
WindowAskedKind = Literal["named", "latest", "all"]
SourceKind = Literal["equivalent", "same_series"]
SourceStatus = Literal["offered", "greyed"]
SourceGreyReason = Literal[
    "source_excluded",
    "role_not_published",
    "no_counterpart",
    "not_declared",
    "measure_not_published",
    "facet_not_available",
    "no_data",
    "mint_failed",
]
"""In the order the reasons are checked."""
AssumptionKind = Literal["name_corrected", "declared_default", "open_role", "place_scope"]
"""In the order a part's `assumptions` lists them. Closed, outside the platform code registry."""
ObservationsOmissionReason = Literal[
    "observations_timed_out",
    "observations_no_matching_source",
    "observations_windowed_scope_unsupported",
    "observations_converted_scope_unsupported",
    "observations_no_dispatchable_facet",
    "observations_bulk_fetch_failed",
    "observations_probe_failed",
    "observations_preview_too_large",
    "observations_nothing_to_probe",
    "observations_clients_unavailable",
    "observations_no_points",
    "observations_withdrawn",
    "withdrawal_check_failed",
]
"""Must be kept in step by hand with the `OBSERVATIONS_*` warning codes: this package cannot import
the engine. Each is also in `WARNING_CODES`.
"""
WITHHELD_REASONS: frozenset[ObservationsOmissionReason] = frozenset(
    {"observations_withdrawn", "withdrawal_check_failed"}
)
"""Reasons that hide every figure of the dataset, not only the preview."""
NoDataGate = Literal[
    "no_member_has_data_at_place",
    "no_member_asserts_bound_properties",
    "only_alternate_has_data",
]
NO_DATA_RESOLUTION_ORDER: tuple[NoDataReason, ...] = (
    "source_not_resolved",
    "source_ambiguous",
    "source_code_not_held",
    "source_code_ambiguous",
    "source_code_shares_variable",
    "entity_not_resolved",
    "entity_ambiguous",
    "entity_set_too_large",
    "entity_role_not_admitted",
    "variable_not_resolved",
    "role_not_resolved",
    "role_incompatible",
    "role_signature_incompatible",
    "unit_not_resolved",
    "rate_coverage_gap",
    "qualifier_not_bound",
    "no_matching_slice",
    "binding_mismatch",
    "denominator_not_available",
    "no_observations",
    "facet_not_available",
    "timed_out",
)
"""The contract's order of `no_data` reasons: when several apply, the first is reported.

Nothing enforces it at the failure sites, which return immediately, so it can drift if a check is
reordered. Every site that picks from several reasons uses `elect_no_data_reason`.
"""


def elect_no_data_reason(reasons: Iterable[NoDataReason]) -> NoDataReason:
    """Raises:
    ValueError: `reasons` is empty or has a value outside the order.
    """
    return min(reasons, key=NO_DATA_RESOLUTION_ORDER.index)


UNRESOLVED_NO_DATA_REASONS: frozenset[NoDataReason] = frozenset(
    {
        "source_not_resolved",
        "source_ambiguous",
        "source_code_not_held",
        "source_code_ambiguous",
        "source_code_shares_variable",
        "entity_not_resolved",
        "entity_ambiguous",
        "entity_set_too_large",
        "entity_role_not_admitted",
        "variable_not_resolved",
        "role_not_resolved",
        "unit_not_resolved",
        "timed_out",
    }
)
"""Reasons with category `unresolved` (the request could not be read into the graph); the rest are
`absent`. Listed explicitly because the names share no suffix.
"""
Confidence = Literal["high", "medium", "low"]
Ordering = Literal["intent_rank"]
CandidateBasis = Literal["structural", "nominated", "twin", "direction", "breakdown"]
"""Why a reading is offered as a candidate beside the elected one."""
PreviewOrder = Literal["ranked", "fixed"]
"""`ranked` reads every series then picks; `fixed` selects before any value is known."""
FacetBasis = Literal["bound", "declared_default", "fallback"]
"""Why a facet axis or unit member has its value: `bound` by the request, `declared_default` from
the graph or deployment, else `fallback` to the engine's selection.
"""
PartyKind = Literal["party", "total", "residual"]
"""A `total` includes other parties' figures, so summing across a role that counts it counts members
twice. Must mirror the code index's `PartyKind`.
"""
PartyClass = Literal["official", "private", "residual"]
"""Must mirror the code index's `PartyClass`."""
SlotOptionRelation = Literal["child", "parent", "root"]
"""Where a level-scoped option sits in its slot's menu. Must mirror `LevelOption.relation`."""
