"""Warning codes and probe-result aliases."""

from __future__ import annotations

from dfo_apis.search.models.terms.vocab import NoDataReason, elect_no_data_reason

RETRIEVAL_SCORE_WEAK = "retrieval_score_weak"
# The presence read did not complete, so an alternate was not evaluated and the response is not
# cached.
ALTERNATES_UNEVALUATED = "alternates_unevaluated"
# The elected shape had no data and only an alternate survived, returned as
# `NoData.alternate_match`.
ONLY_ALTERNATE_HAS_DATA = "only_alternate_has_data"
# The elected shape had no data and an alternate answered: 2+ survivors, or one measure sibling. A
# lone non-sibling uses `ONLY_ALTERNATE_HAS_DATA`.
ELECTED_SHAPE_NO_DATA = "elected_shape_no_data"
# `NoData.gate` codes: why a near-match is flagged.
NO_MEMBER_HAS_DATA_AT_PLACE = "no_member_has_data_at_place"
NO_MEMBER_ASSERTS_BOUND_PROPERTIES = "no_member_asserts_bound_properties"
# A probe error or timeout, as opposed to a completed probe with no results.
OPTION_COVERAGE_PROBE_FAILED = "option_coverage_probe_failed"
OPTION_COVERAGE_TIMED_OUT = "option_coverage_timed_out"
# An upstream per-pair failure or no dispatchable facet.
OBSERVATIONS_PROBE_FAILED = "observations_probe_failed"
# A bound-unit request treats this as an unanswered check and returns a retryable 503.
OBSERVATIONS_TIMED_OUT = "observations_timed_out"
# No pair could be formed, before dispatch.
OBSERVATIONS_NOTHING_TO_PROBE = "observations_nothing_to_probe"
OBSERVATIONS_CLIENTS_UNAVAILABLE = "observations_clients_unavailable"
# Zero points with no facet filter. Coverage may still report observations.
OBSERVATIONS_NO_POINTS = "observations_no_points"
# The dataset is withdrawn or can have a wrong source row, so no figure is shown from it.
OBSERVATIONS_WITHDRAWN = "observations_withdrawn"
# Withdrawals could not be read, so no figure is shown from any dataset.
WITHDRAWAL_CHECK_FAILED = "withdrawal_check_failed"
# Whether each reading has data at the named places stays unknown.
AVAILABILITY_PROBE_FAILED = "availability_probe_failed"
OBSERVATIONS_NO_MATCHING_SOURCE = "observations_no_matching_source"
# Registered, but nothing emits it.
REDUNDANT_BINDING_DROPPED = "redundant_binding_dropped"
# The bind reply named a binding with no dcids, which the schema refuses at parse.
DEGENERATE_BINDING_DETECTED = "degenerate_binding_detected"
# The dcid is the fallback label.
ENTITY_LABEL_UNRESOLVED = "entity_label_unresolved"
SEAM_OFF_INFO_CODE = "place_constraint_seam_off"
PLACE_SCOPE_DEFAULTED = "place_scope_defaulted"
# A ranking or selection qualifier that the v1 identity cannot represent.
QUERY_QUALIFIER_DROPPED = "query_qualifier_dropped"
# A flow axis was left open and enumerated. Informational, on fresh and resubmit paths.
ROLE_SCOPE_DEFAULTED = "role_scope_defaulted"
# A declared default or note. A resubmit posts the default and raises none.
SLOT_DEFAULTED = "slot_defaulted"
# No member with the default value has data at the places, so the slot stays open.
SLOT_DEFAULT_NOT_APPLIED = "slot_default_not_applied"
FAMILY_TOTAL_ABSENT = "family_total_absent"
# The mint's member walk did not settle the members, and the mint may resolve others, so the answer
# is not cached.
MEMBERSHIP_UNVERIFIED = "membership_unverified"
MEMBERS_ABSENT_FROM_GRAPH = "members_absent_from_graph"
DENOMINATOR_UNVERIFIED = "denominator_unverified"
# Promote paths refuse `role_incompatible` instead.
DIRECTION_DISCARDED = "direction_discarded"
# Both codes are in the wire vocabulary, and search emits neither.
ORGANISATION_READ_AS_SOURCE = "organisation_read_as_source"
ORGANISATION_READ_AS_PARTY = "organisation_read_as_party"
# The role refresh read failed, so the code index's declarations are used.
ROLE_DECLARATION_UNVERIFIED = "role_declaration_unverified"
# No observations, but coverage is kept. Bound-unit checks escalate this.
OBSERVATIONS_BULK_FETCH_FAILED = "observations_bulk_fetch_failed"
OBSERVATIONS_SCOPE_PARTIAL = "observations_scope_partial"
# Some observation groups exceed `SEARCH_ROLE_BULK_SERIES_MAX` and are omitted, though they have
# data.
OBSERVATIONS_SERIES_TRUNCATED = "observations_series_truncated"
# `OBSERVATIONS_NO_MATCHING_SOURCE` covers the case where a source filter emptied the merge.
OBSERVATIONS_NO_DISPATCHABLE_FACET = "observations_no_dispatchable_facet"
DEFLATOR_PROJECTED = "deflator_projected"
CURRENCY_UNMAPPED_OMITTED = "currency_unmapped_omitted"
DEFLATOR_MISSING_OMITTED = "deflator_missing_omitted"
UN_SYSTEM_UNAVAILABLE = "un_system_unavailable"
WITHHELD_BY_REGISTRY = "withheld_by_registry"
ORIGIN_CATALOGUE_STALE = "origin_catalogue_stale"
# The catalogue and coverage builds read different ingestions, so newer data may be missed.
ARTIFACT_PAIR_STALE = "artifact_pair_stale"
CATALOGUE_INDEX_DRIFT = "catalogue_index_drift"
# A sum of the listed members can differ from the published total.
WHOLE_TOTAL_AVAILABLE = "whole_total_available"
# The bilateral-only read failed, so DAC2a numbers include core contributions to multilaterals.
BILATERAL_READING_UNAVAILABLE = "bilateral_reading_unavailable"
# A stated scope choice the data cannot serve at those places.
STATED_CHOICE_NOT_APPLIED = "stated_choice_not_applied"
UNIT_CONVERSION_UNAVAILABLE = "unit_conversion_unavailable"
DATE_COVERAGE_PARTIAL = "date_coverage_partial"
EXCHANGE_RATE_DIRECTION = "exchange_rate_direction"
EXCHANGE_RATE_CURRENCY_UNSETTLED = "exchange_rate_currency_unsettled"


# Warnings that mark an answer a dependency could not complete, so no cache may store it. A member
# missing from the graph read can be a transient drop, so it counts too.
INCOMPLETE_READ_CODES = frozenset(
    {
        "skills_index_unavailable",
        UN_SYSTEM_UNAVAILABLE,
        ALTERNATES_UNEVALUATED,
        MEMBERSHIP_UNVERIFIED,
        MEMBERS_ABSENT_FROM_GRAPH,
        ROLE_DECLARATION_UNVERIFIED,
        UNIT_CONVERSION_UNAVAILABLE,
        OPTION_COVERAGE_PROBE_FAILED,
        OPTION_COVERAGE_TIMED_OUT,
        AVAILABILITY_PROBE_FAILED,
        OBSERVATIONS_PROBE_FAILED,
        OBSERVATIONS_TIMED_OUT,
        OBSERVATIONS_BULK_FETCH_FAILED,
    }
)

# A grounded near-match disproves these failures for the whole response.
_INCOHERENT_WITH_GROUNDED_NEAR_MATCH = frozenset({"entity_not_resolved", "variable_not_resolved"})


def elect_candidate_no_data_reason(
    *candidates: NoDataReason | None,
    fallback: NoDataReason,
    grounded_near_match: bool = False,
) -> NoDataReason:
    """Return the highest-priority candidate, else `fallback`, which is always in the running."""
    live = [c for c in candidates if c is not None]
    if grounded_near_match:
        live = [c for c in live if c not in _INCOHERENT_WITH_GROUNDED_NEAR_MATCH]
    return elect_no_data_reason([*live, fallback])
