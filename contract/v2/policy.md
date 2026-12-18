# Route policy

Generated from `openapi.yaml` by `policy.py`.

| Route | Cache | Limit | Problem codes |
| --- | --- | --- | --- |
| `GET /v2` | short | — | request_invalid, internal_error, service_unavailable, rate_limited |
| `GET /v2/openapi.json` | short | — | internal_error, service_unavailable, rate_limited |
| `POST /v2/search/resolve` | no-store | answer for a question or parts; read-heavy for a base | request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, dataset_unknown, dataset_not_carried_over, identity_quarantined, rate_limited, allowance_exhausted, capacity_exhausted, model_unavailable, upstream_unavailable, internal_error, service_unavailable, invalid_role_ref, role_incompatible, role_signature_incompatible |
| `POST /v2/datasets` | no-store | write | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, rate_limited, allowance_exhausted, dataset_unknown, dataset_not_carried_over, version_withdrawn, version_replaced, identity_quarantined, no_family, placement_error, merge_unverified, pinned_variable, edit_changes_shape, rollup_not_summable, open_role_unavailable, requested_option_unavailable, conflicting_requested_options, member_not_resolvable, unit_request_unsupported, facet_not_available, default_facet_undefined, facet_binding_unsupported, scope_too_broad, population_empty, excluded_by_registry, recipe_not_declared, rate_coverage_gap, internal_error, service_unavailable, invalid_role_ref, role_incompatible, role_signature_incompatible, breakdown_label_ambiguous, composed_unit_sum_unsupported, cross_frame_facet_mismatch, cross_frame_unit_mismatch, cross_frame_unit_unbound, derived_input_ordinal, derived_input_unusable, facet_heterogeneous, filter_predicate_type_mismatch, filter_unit_conversion_unsupported, mixed_time_grain, operation_uncovered, place_levels_mixed, role_ambiguous, rolling_grain_unsupported, several_members, share_of_grain_mismatch, share_of_key_unknown, stat_var_unresolved, unit_heterogeneous |
| `GET /v2/datasets/{id}` | short | — | capacity_exhausted, not_found, dataset_unknown, dataset_not_carried_over, identity_quarantined, internal_error, service_unavailable |
| `GET /v2/datasets/{id}/options` | short | read-heavy, for reads that reach the origin | capacity_exhausted, request_invalid, unauthenticated, invalid_api_key, not_found, dataset_unknown, dataset_not_carried_over, rate_limited, allowance_exhausted, internal_error, service_unavailable, upstream_unavailable, upstream_error |
| `POST /v2/datasets/{id}/versions` | no-store | build | request_invalid, payload_too_large, capacity_exhausted, not_found, dataset_unknown, dataset_not_carried_over, requested_option_unavailable, unauthenticated, invalid_api_key, forbidden, too_many_rows, rate_limited, allowance_exhausted, upstream_unavailable, upstream_version_changed, member_not_resolvable, unit_request_unsupported, facet_not_available, default_facet_undefined, facet_binding_unsupported, scope_too_broad, population_empty, excluded_by_registry, recipe_not_declared, rate_coverage_gap, version_withdrawn, version_replaced, internal_error, service_unavailable, compare_no_key_matched, comparison_periods_disjoint, coverage_insufficient, growth_gap_year, join_no_common_key_columns, join_output_collision, non_finite_result, quotient_of_no_key_matched, quotient_of_side_unit_unsupported, quotient_of_zero_denominator, rolling_anchor_unresolved, rolling_populations_differ, share_of_key_unmatched, share_of_zero_denominator, sum_of_no_key_matched, upstream_error, deadline_exceeded, identity_quarantined, rollup_not_summable, invalid_role_ref, role_incompatible, role_signature_incompatible |
| `GET /v2/datasets/{id}/versions` | short | — | capacity_exhausted, request_invalid, not_found, dataset_unknown, dataset_not_carried_over, internal_error, service_unavailable |
| `GET /v2/datasets/{id}/versions/{cv}` | stored | — | capacity_exhausted, request_invalid, not_found, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, internal_error, service_unavailable |
| `GET /v2/datasets/{id}/versions/{cv}/data` | [{'class': 'no-store', 'when': 'a file (the 302)'}, {'class': 'short', 'when': 'format=json'}] | An anonymous caller's file redirects are counted per day, by number and by bytes. | request_invalid, allowance_exhausted, not_found, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, licence_not_redistributable, provenance_unavailable, too_many_rows, capacity_exhausted, service_unavailable, internal_error |
| `POST /v2/datasets/{id}/versions/{cv}/data` | no-store | — | method_not_allowed |
| `GET /v2/jobs/{id}` | no-store | — | capacity_exhausted, not_found, request_invalid, unauthenticated, rate_limited, internal_error, service_unavailable |
| `GET /v2/graph/node` | short | — | request_invalid, not_found, internal_error, upstream_error, service_unavailable, deadline_exceeded |
| `GET /v2/graph/node/detail` | short | — | request_invalid, not_found, internal_error, upstream_error, service_unavailable, deadline_exceeded |
| `GET /v2/graph/node/members` | short | — | request_invalid, not_found, internal_error, upstream_error, service_unavailable, deadline_exceeded |
| `POST /v2/components` | no-store | write by minute, component by UTC day, and cite by UTC day for a citation | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, forbidden, subject_inactive, idempotency_key_reused, rate_limited, allowance_exhausted, select_limit_exceeded, not_found, dataset_unknown, dataset_not_carried_over, version_expired, version_replaced, version_withdrawn, internal_error, service_unavailable, binding_invalid, constraint_violation, resource_exhausted |
| `GET /v2/components` | [{'class': 'no-store', 'when': 'owner=me'}, {'class': 'short', 'when': 'listed=true'}] | read-heavy | capacity_exhausted, request_invalid, unauthenticated, invalid_api_key, rate_limited, allowance_exhausted, internal_error, service_unavailable |
| `GET /v2/components/{id}` | [{'class': 'no-store', 'when': 'unpublished or view given or an old alias'}, {'class': 'stored', 'when': 'published and an older revision without expansion or a view'}, {'class': 'short', 'when': 'published and current or expanded without a view'}] | read-heavy | request_invalid, unauthenticated, invalid_api_key, rate_limited, allowance_exhausted, not_found, component_withdrawn, version_withdrawn, version_replaced, binding_invalid, select_limit_exceeded, capacity_exhausted, internal_error, service_unavailable, version_expired |
| `PATCH /v2/components/{id}` | no-store | write by minute, component by UTC day, and cite by UTC day for a citation | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, not_found, component_withdrawn, subject_inactive, edit_conflict, precondition_required, select_limit_exceeded, rate_limited, allowance_exhausted, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, internal_error, service_unavailable, binding_invalid, constraint_violation, resource_exhausted |
| `DELETE /v2/components/{id}` | no-store | write by minute | capacity_exhausted, unauthenticated, invalid_api_key, forbidden, not_found, component_withdrawn, subject_inactive, edit_conflict, precondition_required, rate_limited, internal_error, service_unavailable |
| `POST /v2/mcp` | no-store | — | request_invalid, payload_too_large, forbidden, rate_limited, internal_error, service_unavailable |
| `GET /v2/mcp` | no-store | — | method_not_allowed |

## Limits

| Tier | Limit | Value |
| --- | --- | --- |
| All | description | Limits and cost. Starting values [A], published in GET /v2. A guest is anonymous and is counted by address as well as by subject. Anonymous addresses are keyed by an HMAC, IPv6 by its /56. The daily answer count adds one per part. |
| anonymous | answer | minute 20, day 1000 |
| anonymous | build | minute 10, day 200 |
| anonymous | write | minute 20, day 500 |
| anonymous | read-heavy | minute 60, day 3000 |
| anonymous | file_redirects | day 1000, bytes_day 10 GiB |
| anonymous | component_writes | day 500, mcp_without_token_day 50 |
| anonymous | largest_build | 100,000 rows or 40 source requests |
| anonymous | spend_share | about 40% of the daily ceiling, at most a sixth of that in any clock hour |
| signed-in | answer | minute 60, day 5000 |
| signed-in | build | minute 30, day 1000 |
| signed-in | write | minute 60, day 5000 |
| signed-in | read-heavy | minute 120, day 10000 |
| signed-in | component_writes | day 500 |
| signed-in | cite | day 50 |
| signed-in | largest_build | 2,000,000 rows or 800 source requests |
| signed-in | spend_share | the rest, with first-party |
| first-party | answer | minute 600 |
| first-party | build | minute 300 |
| first-party | write | minute 600 |
| first-party | read-heavy | minute 1200 |
| first-party | largest_build | 2,000,000 rows or 800 source requests |
| first-party | spend_share | the rest, with signed-in |
| All | hosted-mcp-ranges | Known hosted MCP client ranges share one pooled key at ten times the anonymous limits, with the 50 components a day of one address, until MCP sign-in is decided. |
| All | spend | When a tier's share is spent, its new questions answer 503 model_unavailable until 00:00 UTC, or until the next hour for the anonymous hourly part. Memo hits serve every caller. |
