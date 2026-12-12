# Appendix C: fate of every current problem code under /v2

This table gives every one of today's 140 problem codes its fate under the v2 contract: kept under the same name, renamed to a code the contract names, or retired. Read a row from left to right: the current code, its surface and HTTP status today, then the v2 code, status and action (`retry`, `fix` or `stop`). Where the contract fixes an action by status family but names no code, the current name is kept and the status is today's, as marked in the note. A reason shown as `200 in answer, or 422` is an answer-level refusal that becomes a 422 from `POST /v2/datasets` or a build. Retired codes are never reused.

Codes found per surface: search 22, datasets 76, graph 1, presentation 17, skills 2, platform 22, 140 in all. A current status shown as a list means the code answers with more than one status today. Refusals that stay inside a `200` answer use the same code and action as a problem.

## Table

| Current code | Surface | Current status | v2 code | v2 status | v2 action | Note |
| --- | --- | --- | --- | --- | --- | --- |
| `children_anchor_ambiguous` | search | 400 | retired |  |  | retired: scope choices are dropped from answers |
| `children_anchor_required` | search | 400 | retired |  |  | retired: scope choices are dropped from answers |
| `conflicting_requested_options` | search | 422 | `conflicting_requested_options` | 422 | fix | an edit the dataset cannot serve, with alternatives |
| `directional_children_unsupported` | search | 422 | retired |  |  | retired: scope choices are dropped from answers |
| `door_not_implemented` | search | 501 | retired |  |  | doors leave the wire |
| `exact_binding_unsupported` | search | 501 | retired |  |  | posted slot bindings and doors go |
| `facet_probe_ceiling` | search | 422 | `scope_too_broad` | 200 in answer, or 422 | fix | covers every probe ceiling and a scope with no series to list |
| `mixed_peers_anchor_types` | search | 400 | retired |  |  | retired: scope choices are dropped from answers |
| `no_member_asserts_bound_properties` | search | none (answer reason) | retired |  |  | flagged and alternate matches are dropped |
| `no_member_has_data_at_place` | search | none (answer reason) | retired |  |  | flagged and alternate matches are dropped |
| `only_alternate_has_data` | search | none (answer reason) | retired |  |  | flagged and alternate matches are dropped |
| `open_role_unavailable` | search | 422 | `open_role_unavailable` | 422 | fix | an edit the dataset cannot serve, with alternatives |
| `option_target_invalid` | search | 422 | `request_invalid` | 400 | fix | invalid role on the options route. The contract does not name a narrower code |
| `population_empty` | search | 422 | `population_empty` | 200 in answer, or 422 | stop | reason that never has alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `provider_ambiguous` | search | 400 | retired |  |  | reserved and never raised. Origins are accepted as a set |
| `query_too_long` | search | 422 | `request_invalid` | 400 | fix | pointer /q, limit 2,000 characters |
| `requested_option_unavailable` | search | 422 | `requested_option_unavailable` | 422 | fix | an edit the dataset cannot serve, with alternatives |
| `scope_too_broad` | search | 422 | `scope_too_broad` | 200 in answer, or 422 | fix | reason with alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `shape_mismatch` | search | 422 | retired |  |  | posted shapes and resubmitted identities go |
| `unit_request_unsupported` | search | none (answer reason) | `unit_request_unsupported` | 200 in answer, or 422 | fix | reason with alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `unsupported_children_anchor_type` | search | 400 | retired |  |  | retired: scope choices are dropped from answers |
| `unsupported_peers_anchor_type` | search | 400 | retired |  |  | retired: scope choices are dropped from answers |
| `artifact_expired` | datasets | 410 | `version_expired` | 410 | fix | next names the rebuild |
| `artifact_not_found` | datasets | 404 | retired |  |  | artefact references go |
| `breakdown_label_ambiguous` | datasets | 422 | `breakdown_label_ambiguous` | 422 | fix | derive step rule |
| `caller_over_share` | datasets | 429 | `rate_limited` | 429 | retry | held waits and queued jobs |
| `collection_probe_ceiling` | datasets | 422 | `scope_too_broad` | 200 in answer, or 422 | fix | covers every probe ceiling and a scope with no series to list |
| `column_not_droppable` | datasets | 422 | retired |  |  | pivots and column selection on files are dropped |
| `column_unknown` | datasets | 422 | retired |  |  | pivots and column selection on files are dropped |
| `compare_no_key_matched` | datasets | 422 | `compare_no_key_matched` | 422 | fix | derive step rule found by the build. The job has the problem |
| `comparison_periods_disjoint` | datasets | 422 | `comparison_periods_disjoint` | 422 | fix | derive step rule found by the build. The job has the problem |
| `composed_unit_sum_unsupported` | datasets | 422 | `composed_unit_sum_unsupported` | 422 | fix | derive step rule |
| `coverage_insufficient` | datasets | 422 | `coverage_insufficient` | 422 | fix | derive step rule found by the build. The job has the problem |
| `cross_frame_facet_mismatch` | datasets | 422 | `cross_frame_facet_mismatch` | 422 | fix | derive step rule |
| `cross_frame_unit_mismatch` | datasets | 422 | `cross_frame_unit_mismatch` | 422 | fix | derive step rule |
| `cross_frame_unit_unbound` | datasets | 422 | `cross_frame_unit_unbound` | 422 | fix | derive step rule |
| `default_facet_undefined` | datasets | 422 | `default_facet_undefined` | 200 in answer, or 422 | fix | reason with alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `definition_not_reproducible` | datasets | 422 | retired |  |  | ids are independent of graph state (identity version 2) |
| `derived_input_ordinal` | datasets | 422 | `derived_input_ordinal` | 422 | fix | derive step rule |
| `derived_input_unusable` | datasets | 422 | `derived_input_unusable` | 422 | fix | derive step rule |
| `excel_illegal_character` | datasets | 422 | retired |  |  | such characters are removed from cells |
| `excel_limit` | datasets | 422 | `too_many_rows` | 422 | fix | xlsx above 1,048,576 rows, and the other size ceilings |
| `excluded_by_registry` | datasets | 422 | `excluded_by_registry` | 200 in answer, or 422 | stop | reason that never has alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `facet_heterogeneous` | datasets | 422 | `facet_heterogeneous` | 422 | fix | derive step rule |
| `filter_predicate_type_mismatch` | datasets | 422 | `filter_predicate_type_mismatch` | 422 | fix | derive step rule |
| `filter_unit_conversion_unsupported` | datasets | 422 | `filter_unit_conversion_unsupported` | 422 | fix | derive step rule |
| `frame_not_refreshable` | datasets | 422 | retired |  |  | recomputing is another version request |
| `frame_too_large` | datasets | 422 | `too_many_rows` | 422 | fix | over 2,000,000 rows |
| `growth_gap_year` | datasets | 422 | `growth_gap_year` | 422 | fix | derive step rule found by the build. The job has the problem |
| `identity_collision` | datasets | 500 | `internal_error` | 500 | retry | a byte mismatch on store is 500 internal_error |
| `identity_quarantined` | datasets | 500 | `identity_quarantined` | 409 | stop | two definitions that hash to one id |
| `join_no_common_key_columns` | datasets | 422 | `join_no_common_key_columns` | 422 | fix | derive step rule |
| `join_output_collision` | datasets | 422 | `join_output_collision` | 422 | fix | derive step rule found by the build. The job has the problem |
| `licence_not_redistributable` | datasets | 403 | `licence_not_redistributable` | 403 | stop | bundle refused, as named in the contract |
| `member_not_resolvable` | datasets | 422 | `member_not_resolvable` | 422 | fix | a definition naming a node with no usable shape |
| `members_not_held` | datasets | 500 | `member_not_resolvable` | 422 | fix | was 500 |
| `mixed_time_grain` | datasets | 422 | `mixed_time_grain` | 422 | fix | derive step rule |
| `non_finite_result` | datasets | 422 | `non_finite_result` | 422 | fix | derive step rule found by the build. The job has the problem |
| `observations_unavailable` | datasets | 404 | retired |  |  | every version stores its files, so rows read from stored Parquet |
| `op_spec_invalid` | datasets | 422 | `request_invalid` | 400 | fix | step arguments checked against a closed schema, with a pointer |
| `operation_failed` | datasets | 500 | retired |  |  | a failed job has the problem the synchronous call would have returned |
| `operation_not_found` | datasets | 404 | `not_found` | 404 | stop | job rows answer not_found after 30 days |
| `operation_uncovered` | datasets | 422 | `operation_uncovered` | 422 | fix | derive step rule |
| `over_ceiling` | datasets | 422 | retired |  |  | above 100,000 rows the build becomes a job; anonymous callers get unauthenticated |
| `parquet_size_bound` | datasets | 422 | `too_many_rows` | 422 | fix | too_many_rows covers rows, source requests and bytes |
| `pivot_not_homogeneous` | datasets | 422 | retired |  |  | pivots and column selection on files are dropped |
| `pivot_not_unique` | datasets | 422 | retired |  |  | pivots and column selection on files are dropped |
| `pivot_over_cell_cap` | datasets | 422 | retired |  |  | pivots and column selection on files are dropped |
| `pivot_over_column_cap` | datasets | 422 | retired |  |  | pivots and column selection on files are dropped |
| `place_levels_mixed` | datasets | 422 | `place_levels_mixed` | 422 | fix | derive step rule |
| `provenance_unavailable` | datasets | 422 | `provenance_unavailable` | 403 | stop | a bundle whose sources cannot be named |
| `publish_conflict` | datasets | 409 | retired |  |  | the publish door goes |
| `publish_not_permitted` | datasets | 403 | retired |  |  | the publish door goes |
| `quotient_of_no_key_matched` | datasets | 422 | `quotient_of_no_key_matched` | 422 | fix | derive step rule found by the build. The job has the problem |
| `quotient_of_side_unit_unsupported` | datasets | 422 | `quotient_of_side_unit_unsupported` | 422 | fix | derive step rule |
| `quotient_of_zero_denominator` | datasets | 422 | `quotient_of_zero_denominator` | 422 | fix | derive step rule found by the build. The job has the problem |
| `recipe_frozen` | datasets | 422 | retired |  |  | derived data recompute by a new version request |
| `recipe_not_found` | datasets | 404 | retired |  |  | replay keys and recipe routes leave the wire |
| `recipe_not_migrated` | datasets | 503 | retired |  |  | stored recipes are rewritten once. No operator state on the wire |
| `rendering_not_recorded` | datasets | 422 | retired |  |  | renderings leave the wire |
| `role_ambiguous` | datasets | 422 | `role_ambiguous` | 422 | fix | derive step rule |
| `rolling_anchor_unresolved` | datasets | 422 | `rolling_anchor_unresolved` | 422 | fix | derive step rule found by the build. The job has the problem |
| `rolling_grain_unsupported` | datasets | 422 | `rolling_grain_unsupported` | 422 | fix | derive step rule |
| `rolling_populations_differ` | datasets | 422 | `rolling_populations_differ` | 422 | fix | derive step rule found by the build. The job has the problem |
| `rollup_not_summable` | datasets | 422 | `rollup_not_summable` | 422 | fix | named in the contract |
| `several_members` | datasets | 422 | `several_members` | 422 | fix | derive step rule |
| `share_of_grain_mismatch` | datasets | 422 | `share_of_grain_mismatch` | 422 | fix | derive step rule |
| `share_of_key_unknown` | datasets | 422 | `share_of_key_unknown` | 422 | fix | derive step rule |
| `share_of_key_unmatched` | datasets | 422 | `share_of_key_unmatched` | 422 | fix | derive step rule found by the build. The job has the problem |
| `share_of_zero_denominator` | datasets | 422 | `share_of_zero_denominator` | 422 | fix | derive step rule found by the build. The job has the problem |
| `snapshot_not_found` | datasets | 404 | `not_found` | 404 | stop | unknown version id |
| `snapshot_revoked` | datasets | 410 | `version_withdrawn` | 410 | stop | takedown |
| `spec_id_mismatch` | datasets | 422 | retired |  |  | a caller supplies no id beside a definition |
| `spec_not_exportable` | datasets | 409 | `scope_too_broad` | 200 in answer, or 422 | fix | covers every probe ceiling and a scope with no series to list |
| `spec_not_found` | datasets | 404 | `dataset_unknown` | 404 | fix | next names POST /v2/datasets |
| `stat_var_unresolved` | datasets | 422 | `stat_var_unresolved` | 422 | fix | derive step rule. The name contains the retired term StatVar |
| `sum_of_no_key_matched` | datasets | 422 | `sum_of_no_key_matched` | 422 | fix | derive step rule found by the build. The job has the problem |
| `unit_heterogeneous` | datasets | 422 | `unit_heterogeneous` | 422 | fix | derive step rule |
| `node_not_held` | graph | 404 | `not_found` | 404 | stop | name lookups report not_held as an entry status inside the 200, not as a problem |
| `binding_invalid` | presentation | 400/422 | `binding_invalid` | 422 | fix | card select rule; family fixes the action, status chosen from today's |
| `constraint_violation` | presentation | 400/422 | `constraint_violation` | 422 | fix | card rule; family fixes the action, status chosen from today's |
| `edit_conflict` | presentation | 409 | `edit_conflict` | 412 | fix | If-Match mismatch, which is 409 today |
| `frame_expired` | presentation | 410 | retired |  |  | slot reads go. An expired version is version_expired |
| `frame_not_served` | presentation | 404 | retired |  |  | slots and frame pairs leave the wire |
| `frame_unavailable` | presentation | 404/409 | `version_expired` | 410 | fix | a taken-down version gives version_withdrawn |
| `payload_too_large` | presentation | 413 | `payload_too_large` | 413 | fix |  |
| `release_mismatch` | presentation | 409/503 | retired |  |  | card catalogue versions are dropped |
| `render_target_mismatch` | presentation | 409 | retired |  |  | redraw on a caller-named frame is dropped |
| `resource_exhausted` | presentation | 400/409 | `resource_exhausted` | 422 | fix | card size or item limit; family fixes the action, status chosen from today's |
| `schema_invalid` | presentation | 400 | `request_invalid` | 400 | fix | closed request schema, with a pointer |
| `share_id_taken` | presentation | 409 | retired |  |  | share import goes |
| `share_import_not_permitted` | presentation | 403 | retired |  |  | share import goes |
| `share_not_replaceable` | presentation | 409 | retired |  |  | shares become cards with revisions |
| `write_refused` | presentation | 403 | `forbidden` | 403 | stop | token lacks the cards scope or is not the owner's |
| `write_token_invalid` | presentation | 403 | `forbidden` | 403 | stop | the caller is not the card's owner |
| `write_token_required` | presentation | 403 | `unauthenticated` | 401 | fix | send a website token |
| `skill_not_found` | skills | 404 | retired |  |  | guide routes go, and get_skill reads static files |
| `skill_resource_not_found` | skills | 404 | retired |  |  | guide routes go, and get_skill reads static files |
| `allowance_exhausted` | platform | 429 | `allowance_exhausted` | 429 | retry | daily, resets at 00:00 UTC |
| `capability_unavailable` | platform | 501 | retired |  |  | v2 publishes only routes that exist |
| `code_not_found` | platform | 404 | `not_found` | 404 | stop | every code has a static page |
| `facet_binding_unsupported` | platform | 422/501 | `facet_binding_unsupported` | 200 in answer, or 422 | fix | reason with alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `facet_not_available` | platform | 422 | `facet_not_available` | 200 in answer, or 422 | fix | reason with alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `internal_error` | platform | 500 | `internal_error` | 500 | retry |  |
| `invalid_role_ref` | platform | 422 | `invalid_role_ref` | 422 | fix | role rule on a set edit or entity pin; family fixes the action, status chosen from today's |
| `method_not_allowed` | platform | 405 | `method_not_allowed` | 405 | stop |  |
| `not_found` | platform | 404 | `not_found` | 404 | stop |  |
| `rate_coverage_gap` | platform | 422 | `rate_coverage_gap` | 200 in answer, or 422 | stop | reason that never has alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `recipe_not_declared` | platform | 422 | `recipe_not_declared` | 200 in answer, or 422 | stop | reason that never has alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build |
| `refresh_not_permitted` | platform | 403 | retired |  |  | live-refresh and verify principals go |
| `request_invalid` | platform | 400 | `request_invalid` | 400 | fix |  |
| `resolution_ambiguous` | platform | 422 | `resolution_ambiguous` | 200 in answer, or 422 | fix | reason with alternatives. An answer reason in a 200, or 422 from POST /v2/datasets or a build. In an answer the status shows as candidates |
| `role_incompatible` | platform | 422 | `role_incompatible` | 422 | fix | role rule on a set edit or entity pin; family fixes the action, status chosen from today's |
| `role_signature_incompatible` | platform | 422 | `role_signature_incompatible` | 422 | fix | role rule on a set edit or entity pin; family fixes the action, status chosen from today's |
| `service_unavailable` | platform | 503 | `service_unavailable` | 503 | retry | `cause` narrows it. `file_pending` is an xlsx or bundle the worker has yet to store |
| `timeout` | platform | 504 | `deadline_exceeded` | 504 | retry |  |
| `unsupported_schema_version` | platform | 422 | retired |  |  | schema_version leaves the wire |
| `upstream_error` | platform | 502 | `upstream_error` | 502 | retry |  |
| `upstream_version_changed` | platform | 503 | `upstream_version_changed` | 503 | retry | named in the contract |
| `verify_not_permitted` | platform | 403 | retired |  |  | live-refresh and verify principals go |

## New in v2

Problem codes the contract names that no current code maps to:

- `edit_changes_shape`: a set edit that changes the shape
- `select_limit_exceeded`: a card select over its limit
- `version_replaced`: 410, a corrected version; next names the correction
- `card_withdrawn`: 410, a withdrawn card
- `route_removed`: 410, a removed /api/v1 route; next names the v2 request
- `precondition_required`: 428, a PATCH or DELETE without If-Match
- `capacity_exhausted`: 503, interpretation capacity full
- `model_unavailable`: 503, model failing or daily spend ceiling reached
- `upstream_unavailable`: 503, Data Commons failing and no stored version

Answer-level refusals, also new: `out_of_scope` (action `stop`), `requires_analysis` (action `fix`) and `catalogue_question` (action `fix`). The candidate reason `name_ambiguous` and the warnings `not_refreshed` and `binding_folded` are listed separately and are not problem codes.

## Counts

| Fate | Codes |
| --- | ---: |
| Kept under the same name | 69 |
| Renamed | 25 |
| Retired | 46 |
| Total current codes | 140 |
| New in v2 (problem codes) | 9 |
| New in v2 (answer-level refusals) | 3 |
