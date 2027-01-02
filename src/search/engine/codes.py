"""Search's refusal and warning codes, plus its share of the platform registry.

Codes DFO APIs also mint live in `PLATFORM_CODE_CATALOGUE`, and `merge_catalogues` rejects every
duplicate key, so a shared code has one source. The keys of `CODE_CATALOG` equal `REFUSAL_CODES`.
"""

from __future__ import annotations

from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_WITHDRAWN,
    QUERY_QUALIFIER_DROPPED,
    WITHDRAWAL_CHECK_FAILED,
)
from dfo_apis.search.render.observations import (
    OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
    OBSERVATIONS_PREVIEW_TOO_LARGE,
    OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
)
from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE, merge_catalogues

SEARCH_REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "query_too_long",
        "shape_mismatch",
        "option_target_invalid",
        # A resubmitted identity names an open role its elected members do not serve.
        "open_role_unavailable",
        "unit_request_unsupported",
        "scope_too_broad",
        "facet_probe_ceiling",
        "unsupported_peers_anchor_type",
        "unsupported_children_anchor_type",
        "children_anchor_required",
        "mixed_peers_anchor_types",
        "children_anchor_ambiguous",
        # Reserved by the shared registry. Search accepts multiple origins.
        "provider_ambiguous",
        "only_alternate_has_data",
        "no_member_has_data_at_place",
        "no_member_asserts_bound_properties",
        "population_empty",
        "exact_binding_unsupported",
        # Flow axes have no containment hierarchy for children scope.
        "directional_children_unsupported",
        "requested_option_unavailable",
        "conflicting_requested_options",
    }
)

SEARCH_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    # Code-specific title and fallback detail for problem responses.
    "query_too_long": (
        "Query Too Long",
        "The query text exceeds this deployment's maximum length.",
    ),
    "open_role_unavailable": (
        "Open Role Unavailable",
        "The resubmitted identity names an open role, and the StatVars it elects declare "
        "no role on that axis.",
    ),
    "shape_mismatch": (
        "Shape Mismatch",
        "The posted shape does not match the shape this request resolves to.",
    ),
    "option_target_invalid": (
        "Option Target Invalid",
        "The posted option target does not match any slot or entity this spec exposes.",
    ),
    "unit_request_unsupported": (
        "Unit Request Unsupported",
        "The requested unit phrase was understood but cannot be represented "
        "in the currency/prices/base_year request form.",
    ),
    "scope_too_broad": (
        "Scope Too Broad",
        "The scope this query's open axis would discover exceeds this "
        "deployment's read caps; name an entity on this axis, narrow the "
        "requested time window, or bind a source/unit/method facet to "
        "narrow the scope.",
    ),
    "facet_probe_ceiling": (
        "Facet Probe Ceiling",
        "The bound provenance/measurementMethod combination would exceed "
        "this deployment's cap on facet probes; bind fewer refs on one "
        "axis, or bind a single ref instead of a Set on one axis.",
    ),
    "unsupported_peers_anchor_type": (
        "Unsupported Peers Anchor Type",
        "The anchor's type has no peers-scope mapping in this deployment.",
    ),
    "unsupported_children_anchor_type": (
        "Unsupported Children Anchor Type",
        "The anchor's type has no children-scope mapping in this deployment.",
    ),
    "children_anchor_required": (
        "Children Anchor Required",
        "The children scope requires a bound observationAbout entity to "
        "descend from; bind one, or request peers scope instead.",
    ),
    "mixed_peers_anchor_types": (
        "Mixed Peers Anchor Types",
        "The bound observationAbout anchors do not all resolve to the same "
        "entity type; peers scope requires one shared type.",
    ),
    "children_anchor_ambiguous": (
        "Children Anchor Ambiguous",
        "More than one distinct observationAbout anchor is bound; children "
        "scope requires exactly one to descend from.",
    ),
    "provider_ambiguous": (
        "Provider Ambiguous",
        "The origin-axis bindings cannot be represented unambiguously by this operation.",
    ),
    "only_alternate_has_data": (
        "Only Alternate Has Data",
        "The model's own elected shape returned no data; a distinct alternate "
        "shape with data is surfaced as a flagged match instead.",
    ),
    "no_member_has_data_at_place": (
        "No Member Has Data At Place",
        "No member of the matched variable's family has observations at the resolved place.",
    ),
    "no_member_asserts_bound_properties": (
        "No Member Asserts Bound Properties",
        "No member of the matched variable's family asserts every bound constraint property.",
    ),
    "population_empty": (
        "Population Empty",
        "The identity's own shape resolves to no StatVar population at all, from either the "
        "packaged code index or a graph enumeration.",
    ),
    "exact_binding_unsupported": (
        "Exact Binding Unsupported",
        "A posted slot binding carries state='exact', which no Search door serves; only the "
        "datasets doors read it.",
    ),
    "directional_children_unsupported": (
        "Directional Children Unsupported",
        "A flow role's options were requested with a children scope, but a flow axis has no "
        "containment hierarchy to expand and serves its members from one availability read.",
    ),
    "requested_option_unavailable": (
        "Requested Option Unavailable",
        "A posted scope entry asks for an option this part cannot serve: its axis is not "
        "settled on this part, the axis offers no such option, or the option is unavailable.",
    ),
    "conflicting_requested_options": (
        "Conflicting Requested Options",
        "Two posted scope entries cannot hold together: they ask for different options on "
        "one axis, or for options of two axes that exclude each other.",
    ),
}

CODE_CATALOG: dict[str, tuple[str, str]] = merge_catalogues(
    PLATFORM_CODE_CATALOGUE, SEARCH_CODE_CATALOGUE
)
REFUSAL_CODES: frozenset[str] = SEARCH_REFUSAL_CODES | frozenset(PLATFORM_CODE_CATALOGUE)

SHARED_PLATFORM_CODES: frozenset[str] = frozenset(
    {
        "request_invalid",
        "unsupported_schema_version",
        "upstream_error",
        "service_unavailable",
        "timeout",
        "facet_not_available",
        "facet_binding_unsupported",
        "invalid_role_ref",
        "role_incompatible",
        "role_signature_incompatible",
        "resolution_ambiguous",
        "recipe_not_declared",
        "rate_coverage_gap",
        "capability_unavailable",
        "upstream_version_changed",
    }
)
if not frozenset(PLATFORM_CODE_CATALOGUE) >= SHARED_PLATFORM_CODES:
    raise AssertionError(
        f"SHARED_PLATFORM_CODES names code(s) "
        f"{sorted(SHARED_PLATFORM_CODES - frozenset(PLATFORM_CODE_CATALOGUE))} absent from "
        "PLATFORM_CODE_CATALOGUE"
    )

WARNING_CODES: frozenset[str] = frozenset(
    {
        "date_coverage_partial",
        "default_not_declared",
        "binding_folded",
        "observations_omitted",
        "variables_clamped",
        "skills_index_unavailable",
        "skills_not_matchable",
        "skills_index_incomplete",
        "retrieval_score_weak",
        "degenerate_binding_detected",
        # No stage emits these three: the status rule decides candidates without a score margin.
        "redundant_binding_dropped",
        "near_neighbor_ambiguous",
        "near_neighbor_pool_widened",
        "alternates_unevaluated",
        "entity_label_unresolved",
        "elected_shape_no_data",
        "option_coverage_probe_failed",
        "option_coverage_timed_out",
        "observations_probe_failed",
        "observations_timed_out",
        "observations_no_matching_source",
        "observations_bulk_fetch_failed",
        "observations_scope_partial",
        "observations_series_truncated",
        OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
        OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
        "observations_no_dispatchable_facet",
        OBSERVATIONS_PREVIEW_TOO_LARGE,
        "observations_nothing_to_probe",
        "observations_clients_unavailable",
        "observations_no_points",
        OBSERVATIONS_WITHDRAWN,
        WITHDRAWAL_CHECK_FAILED,
        "availability_probe_failed",
        "place_scope_defaulted",
        QUERY_QUALIFIER_DROPPED,
        "role_scope_defaulted",
        "slot_defaulted",
        "slot_default_not_applied",
        "family_total_absent",
        "membership_unverified",
        "members_absent_from_graph",
        "denominator_unverified",
        "artifact_pair_stale",
        "catalogue_index_drift",
        "place_constraint_seam_off",
        "entity_role_disabled",
        "role_text_not_recognised",
        "variable_text_entity_like",
        "time_text_not_parsed",
        "time_window_defaulted",
        "deflator_projected",
        "currency_unmapped_omitted",
        "deflator_missing_omitted",
        "unit_conversion_unavailable",
        "whole_total_available",
        "exchange_rate_direction",
        "exchange_rate_currency_unsettled",
        "bilateral_reading_unavailable",
        "stated_choice_not_applied",
        "candidates_collapsed_definite",
        "candidates_collapsed_no_data",
        "direction_discarded",
        # Search emits neither of these two.
        "organisation_read_as_source",
        "organisation_read_as_party",
        "role_declaration_unverified",
        "withheld_by_registry",
        "un_system_unavailable",
        "origin_catalogue_stale",
    }
)
