# Route policy

Generated from `openapi.yaml` by `policy.py`.

| Route | Cache | Limit | Problem codes |
| --- | --- | --- | --- |
| `GET /v2` | short | — | request_invalid, internal_error, service_unavailable, rate_limited |
| `GET /v2/openapi.json` | short | — | internal_error, service_unavailable, rate_limited |
| `GET /internal/search/catalogue` | no-store | — | unauthenticated, forbidden, request_invalid, internal_error, service_unavailable |
| `POST /v2/search/resolve` | no-store | answer for a question or parts; read-heavy for a base | request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, dataset_unknown, dataset_not_carried_over, identity_quarantined, rate_limited, allowance_exhausted, capacity_exhausted, model_unavailable, upstream_unavailable, internal_error, service_unavailable, invalid_role_ref, role_incompatible, role_signature_incompatible, facet_not_available, unsupported_media_type |
| `POST /v2/datasets` | no-store | write | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, rate_limited, allowance_exhausted, dataset_unknown, version_unknown, dataset_not_carried_over, version_withdrawn, version_replaced, identity_quarantined, no_family, placement_error, merge_unverified, pinned_variable, edit_changes_shape, rollup_not_summable, open_role_unavailable, requested_option_unavailable, conflicting_requested_options, member_not_resolvable, unit_request_unsupported, facet_not_available, default_facet_undefined, facet_binding_unsupported, scope_too_broad, population_empty, excluded_by_registry, recipe_not_declared, rate_coverage_gap, internal_error, service_unavailable, invalid_role_ref, role_incompatible, role_signature_incompatible, derive_step_invalid, unsupported_media_type |
| `GET /v2/datasets/{id}` | short | — | capacity_exhausted, not_found, dataset_unknown, dataset_not_carried_over, identity_quarantined, internal_error, service_unavailable |
| `GET /v2/datasets/{id}/options` | short | read-heavy, for reads that reach the origin | capacity_exhausted, request_invalid, unauthenticated, invalid_api_key, not_found, dataset_unknown, dataset_not_carried_over, rate_limited, allowance_exhausted, internal_error, service_unavailable, upstream_unavailable, upstream_error, rate_coverage_gap, recipe_not_declared, facet_not_available, facet_binding_unsupported, requested_option_unavailable |
| `POST /v2/datasets/{id}/versions` | no-store | build by minute, and by UTC day for each build the request starts | request_invalid, payload_too_large, capacity_exhausted, not_found, dataset_unknown, version_unknown, dataset_not_carried_over, requested_option_unavailable, unauthenticated, invalid_api_key, forbidden, too_many_rows, rate_limited, allowance_exhausted, upstream_unavailable, upstream_version_changed, member_not_resolvable, unit_request_unsupported, facet_not_available, default_facet_undefined, facet_binding_unsupported, scope_too_broad, population_empty, excluded_by_registry, recipe_not_declared, rate_coverage_gap, version_expired, version_withdrawn, version_replaced, internal_error, service_unavailable, upstream_error, deadline_exceeded, identity_quarantined, rollup_not_summable, invalid_role_ref, role_incompatible, role_signature_incompatible, derive_step_invalid, unsupported_media_type |
| `GET /v2/datasets/{id}/versions` | short | — | capacity_exhausted, request_invalid, not_found, dataset_unknown, version_unknown, dataset_not_carried_over, internal_error, service_unavailable |
| `GET /v2/datasets/{id}/versions/{cv}` | short | — | capacity_exhausted, request_invalid, not_found, version_unknown, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, internal_error, service_unavailable |
| `GET /v2/datasets/{id}/versions/{cv}/data` | [{'class': 'no-store', 'when': 'a file (the 302)'}, {'class': 'short', 'when': 'format=json'}] | file_redirects by UTC day, one for each 302 an anonymous caller is answered, a repeated request included. A page of rows, a 304, a 308 and a problem count nothing. | request_invalid, unauthenticated, invalid_api_key, allowance_exhausted, not_found, version_unknown, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, licence_not_redistributable, provenance_unavailable, too_many_rows, capacity_exhausted, service_unavailable, internal_error |
| `GET /v2/jobs/{id}` | no-store | — | capacity_exhausted, not_found, request_invalid, unauthenticated, rate_limited, internal_error, service_unavailable |
| `GET /v2/graph/node` | short | — | request_invalid, not_found, internal_error, upstream_error, service_unavailable, deadline_exceeded |
| `GET /v2/graph/node/detail` | short | — | request_invalid, not_found, internal_error, upstream_error, service_unavailable, deadline_exceeded |
| `GET /v2/graph/node/members` | short | — | request_invalid, not_found, internal_error, upstream_error, service_unavailable, deadline_exceeded |
| `POST /v2/components` | no-store | write by minute, component by UTC day, one for the component and one for each component a page makes for an item, inline or as a copy, and cite by UTC day for a citation | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, subject_inactive, idempotency_key_reused, rate_limited, allowance_exhausted, select_limit_exceeded, not_found, dataset_unknown, version_unknown, dataset_not_carried_over, version_expired, version_replaced, version_withdrawn, internal_error, service_unavailable, binding_invalid, constraint_violation, resource_exhausted, unsupported_media_type |
| `GET /v2/components` | [{'class': 'no-store', 'when': 'owner=me'}, {'class': 'short', 'when': 'listed=true'}] | read-heavy | capacity_exhausted, request_invalid, unauthenticated, invalid_api_key, rate_limited, allowance_exhausted, internal_error, service_unavailable |
| `GET /v2/components/{id}` | [{'class': 'no-store', 'when': 'unpublished, an old alias, read by the owner or a curator, or a page with an item whose problem has the action retry'}, {'class': 'stored', 'when': 'published, read by anyone else, and an older revision without expansion that carries no rows'}, {'class': 'short', 'when': "published, read by anyone else, and current, expanded, or carrying rows, as an older revision's CSV or PNG of a chart or table does"}] | read-heavy | request_invalid, unauthenticated, invalid_api_key, rate_limited, allowance_exhausted, not_found, version_unknown, component_withdrawn, version_withdrawn, version_replaced, binding_invalid, select_limit_exceeded, capacity_exhausted, internal_error, service_unavailable, version_expired |
| `PATCH /v2/components/{id}` | no-store | write by minute and component by UTC day, except that a patch of published false alone on a published component counts by minute alone, as DELETE does | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, not_found, dataset_unknown, version_unknown, component_withdrawn, subject_inactive, edit_conflict, precondition_required, select_limit_exceeded, rate_limited, allowance_exhausted, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, internal_error, service_unavailable, binding_invalid, constraint_violation, resource_exhausted, unsupported_media_type |
| `DELETE /v2/components/{id}` | no-store | write by minute | capacity_exhausted, request_invalid, unauthenticated, invalid_api_key, forbidden, not_found, component_withdrawn, subject_inactive, edit_conflict, precondition_required, rate_limited, internal_error, service_unavailable |
| `POST /v2/components/{id}/fix` | no-store | write by minute and component by UTC day, one for the component and one for each item it fixes | capacity_exhausted, request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, not_found, dataset_unknown, version_unknown, component_withdrawn, subject_inactive, edit_conflict, precondition_required, select_limit_exceeded, rate_limited, allowance_exhausted, version_expired, version_replaced, version_withdrawn, dataset_not_carried_over, internal_error, service_unavailable, binding_invalid, constraint_violation, resource_exhausted, unsupported_media_type |
| `POST /v2/mcp` | no-store | — | request_invalid, payload_too_large, forbidden, rate_limited, internal_error, service_unavailable, unsupported_media_type |
| `GET /v/{cv}` | short | — | not_found, version_unknown, version_withdrawn, version_replaced, internal_error, service_unavailable |
| `GET /v/{cv}/data` | short | — | request_invalid, not_found, version_unknown, version_withdrawn, version_replaced, internal_error, service_unavailable |
| `POST /internal/search/restore` | no-store | — | request_invalid, payload_too_large, unauthenticated, invalid_api_key, forbidden, dataset_unknown, dataset_not_carried_over, identity_quarantined, rate_limited, allowance_exhausted, capacity_exhausted, model_unavailable, upstream_unavailable, internal_error, service_unavailable, invalid_role_ref, role_incompatible, role_signature_incompatible, facet_not_available, unsupported_media_type |
| `POST /internal/search/stated-scope` | no-store | — | request_invalid, unauthenticated, forbidden, internal_error, service_unavailable |
| `GET /internal/presentation/catalogue` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/presentation/components/{id}/drawing` | no-store | — | request_invalid, unauthenticated, invalid_api_key, forbidden, not_found, version_unknown, component_withdrawn, version_expired, version_replaced, version_withdrawn, binding_invalid, select_limit_exceeded, rate_limited, allowance_exhausted, capacity_exhausted, internal_error, service_unavailable |
| `GET /internal/presentation/components/{id}/legacy` | no-store | — | request_invalid, unauthenticated, invalid_api_key, forbidden, not_found, version_unknown, component_withdrawn, version_expired, version_replaced, version_withdrawn, select_limit_exceeded, rate_limited, allowance_exhausted, capacity_exhausted, internal_error, service_unavailable |
| `GET /internal/presentation/shares/{id}` | no-store | — | request_invalid, unauthenticated, invalid_api_key, forbidden, not_found, version_withdrawn, rate_limited, allowance_exhausted, capacity_exhausted, internal_error, service_unavailable |
| `GET /internal/presentation/datasets/{id}/versions/{cv}/reference` | no-store | — | capacity_exhausted, request_invalid, unauthenticated, forbidden, not_found, version_unknown, version_expired, version_withdrawn, identity_quarantined, internal_error, service_unavailable |
| `GET /internal/presentation/datasets/{id}/versions/{cv}/drawing` | no-store | — | capacity_exhausted, request_invalid, unauthenticated, forbidden, not_found, version_unknown, version_expired, version_replaced, version_withdrawn, internal_error, service_unavailable |
| `GET /internal/graph/schema` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/terms` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/terms/un_system` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/usage` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/usage/base` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/usage/un_system` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/node` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `POST /internal/graph/schema/check` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/schema/search` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/nodes` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |
| `GET /internal/graph/names` | no-store | — | request_invalid, unauthenticated, forbidden, not_found, internal_error, service_unavailable |

## Compatibility

A breaking change is one a client written against this document can fail on: removing or renaming an operation, a parameter, a response member or a value of a closed set; making an optional request member or parameter required; tightening a request bound; changing a member's type or meaning; changing a default; moving a code to another status or action; and removing a problem code. An additive change is one such a client reads unchanged: a new operation, an optional request member or parameter, a response member, a value of an open string, a problem code, a cause or a warning code, and a loosened request bound. Additive changes ship without notice. A breaking change or a sunset gives notice through the Deprecation and Sunset headers (RFC 9745 and RFC 8594) on every response of the operation it affects, and an entry in the service document's deprecations, at least 60 days before it takes effect on /api/v1 and at least 180 days before it takes effect on /v2. While the service document's stability reads preview, /v2 can change without the notice period; the 180 days apply from the release whose stability reads stable, and the 60 days on /api/v1 apply now.

## Limits

| Tier | Limit | Value |
| --- | --- | --- |
| All | description | Limits and cost. The values are published in GET /v2. A guest is anonymous and is counted by address as well as by subject. Anonymous addresses are keyed by an HMAC, IPv6 by its /56. The daily answer count adds one per part. The daily build count adds one for each build a version request starts, a rebuild included, so a stored version, a joined build and a refused request add none, and a caller at the limit still gets the first two. X-RateLimit headers on a version request show the minute's count, and on its 429 allowance_exhausted the day's. |
| anonymous | answer | minute 20, day 1000 |
| anonymous | build | minute 10, day 200 |
| anonymous | write | minute 20, day 500 |
| anonymous | read-heavy | minute 60, day 3000 |
| anonymous | file_redirects | day 1000 |
| anonymous | component_writes | day 500, mcp_without_token_day 50 |
| anonymous | largest_build | rows 300000, source_requests 150 |
| signed-in | answer | minute 60, day 5000 |
| signed-in | build | minute 30, day 1000 |
| signed-in | write | minute 60, day 5000 |
| signed-in | read-heavy | minute 120, day 10000 |
| signed-in | component_writes | day 500 |
| signed-in | cite | day 50 |
| signed-in | largest_build | rows 2000000, source_requests 800 |
| first-party | answer | minute 600 |
| first-party | build | minute 300 |
| first-party | write | minute 600 |
| first-party | read-heavy | minute 1200 |
| first-party | largest_build | rows 2000000, source_requests 800 |
| All | spend_share | The anonymous tier spends about 40% of the daily model ceiling, at most a sixth of that in any clock hour, and the signed-in and first-party tiers share the rest. |
| All | spend | When a tier's share is spent, its new questions answer 503 model_unavailable until 00:00 UTC, or until the next hour for the anonymous hourly part. Memo hits serve every caller. Open reservations count toward the share. A question refused because reservations in flight fill the share, while the spent part leaves room, answers 503 model_unavailable with cause spend_in_flight and Retry-After 5. |
