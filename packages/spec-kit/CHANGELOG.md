# Changelog

All notable changes to the `dfo-spec-kit` Python package will be documented in
this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this package adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The part of the code registry that described version 1. `registries/codes.json`, its bundled mirror and `schemas/registry/code-registry.schema.json` move to `format_version` 3, which breaks a reader of version 2, so the package moves from `0.2.0` to `0.3.0`.
  - The endpoints are `v2`, `mcp.tools`, `platform.any` and `platform.codes`, and the channels `problem_details`, `answer_refusal`, `warning` and `mcp_refusal`. A mapping is `{endpoint, channel, http_status?}`: `doors`, `operations` and `documents` go. An entry has no `lifecycle`.
  - The 111 entries with no mapping on those endpoints go, 94 active and 17 retired, which leaves 270. Every `mcp.tools` mapping stays.
  - `CodeMapping.doors`, `CodeMapping.operations`, `CodeMapping.documents`, `CodeEntry.lifecycle` and `Lifecycle` go. `CodeEntry.permits` takes `endpoint` and `channel` only. `load_registry` raises `ValueError` on any `format_version` other than 3.
  - `registries/operation-corrections.json` and its schema go.
- The rule that a published entry is never deleted. `tools/validate_registry.py` still refuses a changed meaning: a code published at the baseline keeps every field other than `mappings` and `causes`. It does not compare with a baseline of another `format_version`, and it refuses a code with two HTTP statuses.

### Added

- Channel `warning` on endpoint `v2` in `schemas/registry/code-registry.schema.json`, `registries/codes.json` and its bundled mirror: an entry in a `warnings` list of a `/v2` answer. Each of the 68 codes in the `x-warning-codes` of the version 2 document has one such mapping, written by `tools/validate_registry.py --write-v2`, and the check fails where the two differ. Seventeen of them are new entries: `amounts_overlap`, `combinations_missing`, `currency_not_yet_shared`, `figures_differ_from_source`, `group_total_differs`, `leave_out_notes`, `loose_match`, `measures_mixed`, `members_left_out`, `not_kept`, `not_refreshed`, `one_year_members`, `saved_edit_stale`, `splices_components`, `sums_components`, `unit_per_series` and `years_not_final`.
- Refusal code `version_unknown` on the `/v2` operations that name a version, in `registries/codes.json` and its bundled mirror. It answers `404` where no version with that id is stored under the dataset named. `dataset_unknown` and `not_found` keep the other cases, and the citation links `/v/{cv}` and `/v/{cv}/data` answer it in place of `not_found`.
- Warning code `unit_not_as_stated` on `datasets.mint`, `datasets.definition`, `datasets.options` and `datasets.snapshot` (manifest warnings) in `registries/codes.json` and its bundled mirror. It marks figures that are not in the unit stated for them: the dataset asks for a unit that its series cannot be converted to, such as current US dollars for a series in purchasing-power dollars, or a stored calculation combines amounts in unlike units.
- Warning code `places_or_donors_overlap` on `datasets.analysis` and `datasets.snapshot` (manifest warnings) in `registries/codes.json` and its bundled mirror. It marks a figure that adds up, averages or takes away two places or donors that include the same amounts, such as a country and a region it is in, or that may do so.
- Warning codes `observations_withdrawn` and `withdrawal_check_failed` on `search.resolve` (raw_text, parsed and dataset_resubmit doors) in `registries/codes.json` and its bundled mirror, on the `diagnostics_warning` and `observations_omission_reason` channels. The first marks a part whose dataset's current stored version is withdrawn, and the second a part whose dataset could not be checked, or that a fault stopped from being shown without its figures. Either part keeps its status and its definition and states no value, no count and no year from the data. Without a dataset, the second marks a part that keeps its own figures and whose options are shown without their rows and years after a fault.
- Warning codes `exchange_rate_direction` and `exchange_rate_currency_unsettled` on `search.resolve` (raw_text and parsed doors) in `registries/codes.json` and its bundled mirror. The first states the one direction the source publishes a rate in, on an answer to a question naming two or more currencies, and its `params` hold `from_currency`, `from_label`, `to_currencies` and `to_labels`. The second marks an exchange rate whose currencies the question leaves unsettled. Its `params` hold `cause`: `several_fit` where words of the question name several currencies, with `words`, `currencies` and `currency_labels`, or `unread` where the currencies the question names were not checked.
- Refusal codes `chart_call_conflict`, `chart_compare_ambiguous`, `chart_dimension_unbound`, `chart_not_drawn`, `chart_over_limit`, `chart_too_large`, `definition_not_servable`, `frame_empty`, `frame_holds_one_span`, `frame_invalid`, `frame_unreadable`, `headline_needs_one_series`, `move_unstated`, `part_invalid`, `part_outside_side`, `relative_period_on_closed_window`, `resolved_revision_unavailable`, `role_unresolved`, `rolling_replay_not_configured`, `rolling_replay_pending`, `rolling_replay_refused`, `select_invalid`, `show_empty`, `show_frame_lacks_compare`, `show_invalid`, `show_not_in_frame`, `show_over_cap`, `steps_not_run`, `sum_not_additive`, `sum_unstated`, `title_empty`, `title_quotes_rolling_period`, `whole_ambiguous` and `window_invalid` on `mcp.tools` in `registries/codes.json` and its bundled mirror. Each refuses a chart, a step or a plan of steps. The definition names the keys the refusal's fix carries where it carries any, and says what the caller does next where a changed or repeated call can succeed. They map to `mcp_refusal` only, so the client contract needs no action row.
- An `mcp.tools` mapping on `artifact_expired`, `binding_invalid`, `caller_over_share`, `capacity_exhausted`, `collection_probe_ceiling`, `component_withdrawn`, `constraint_violation`, `definition_not_reproducible`, `facet_binding_unsupported`, `forbidden`, `identity_collision`, `identity_quarantined`, `not_found`, `rate_coverage_gap`, `recipe_not_declared`, `recipe_not_found`, `release_mismatch`, `resource_exhausted`, `role_signature_incompatible`, `rolling_populations_differ`, `select_limit_exceeded`, `several_members`, `snapshot_revoked`, `timeout`, `upstream_unavailable`, `version_expired` and `version_withdrawn` in `registries/codes.json` and its bundled mirror: platform codes the combined MCP server relays from its analysis or presentation tools, whose definitions hold for a caller of a tool. Their definitions and HTTP mappings are unchanged.
- Refusal codes `entity_label_ambiguous`, `entity_value_unmatched`, `facts_unavailable`, `op_unknown`, `step_has_no_frame` and `steps_invalid` on `mcp.tools` in `registries/codes.json` and its bundled mirror. Each refuses a plan of steps, one of its steps, or a call that names an operation or a member, and each is corrected and sent again: the fix carries what the correction needs (`values`, `value`, `verb`, `ops`, `step` or `problems`). They map to `mcp_refusal` only, so the client contract needs no action row.
- Refusal codes `authentication_required`, `not_configured` and `response_invalid` on `mcp.tools` in `registries/codes.json` and its bundled mirror. `authentication_required` is a component write whose sign-in has run out, cannot be read or is missing, so nothing was sent. `not_configured` is a tool server with no first-party principal set. `response_invalid` is an API answer that could not be read, after which a create may be stored. None is retryable. They map to `mcp_refusal` only, so the client contract needs no action row.
- Refusal code `component_stored_unread` on `mcp.tools` in `registries/codes.json` and its bundled mirror: a component write was stored and the component could not be read back. Its fix carries `stored_component`, `url` and `tool`. Where a create's answer did not name the component, the fix is text that asks for the identical call, and the refusal is retryable when the read can still succeed. Otherwise it is not retryable. It maps to `mcp_refusal` only, so the client contract needs no action row.
- `documents` on each `platform.any` mapping in `registries/codes.json`, its bundled mirror and `schemas/registry/code-registry.schema.json`, read as `CodeMapping.documents`: the contracts that own the mapping, `v1`, `v2` or both. `tools/validate_registry.py --write-v2` changes only the `v2` mark, so a code that leaves the version 2 document keeps its version 1 mapping, and the check fails on a `v2` mapping whose code the document no longer lists. Every other endpoint omits the member.
- A `presentation.component_read` mapping (404) on `frame_unavailable` in `registries/codes.json` and its bundled mirror: `GET /api/presentation/components/{component_id}` reads a card whose data was withdrawn, with cause code `revoked`. A card its owner or an operator withdrew stays `not_found`.
- Refusal code `share_not_convertible` (409) on `presentation.shares` in `registries/codes.json` and its bundled mirror: `POST /api/presentation/shares/{share_id}/snapshot` names a live share of a v2 answer, whose parts keep no version. A snapshot of the answer is a new create naming each part's version. It is not retryable.
- Refusal code `version_required` (409) on `presentation.shares` in `registries/codes.json` and its bundled mirror: a snapshot share of a v2 answer names a part without `version`, the version of its dataset the part was drawn from. The pointer names the part, and the detail the version request that gives one. It is not retryable.
- Refusal code `derived_dataset_unavailable` on `mcp.tools` in `registries/codes.json` and its bundled mirror: a `get_data` call sets `scope`, `stat_vars` `"sum"` or `breakdown`, which needs a derived dataset the deployment cannot build. It is not retryable, and its fix carries `asks`, the arguments that asked for the derived dataset. It maps to `mcp_refusal` only, so the client contract needs no action row.
- Refusal codes `left_out_member_absent`, `left_out_group_without_members` and `left_out_member_held` on `datasets.analysis` (422) and `mcp.tools` in `registries/codes.json` and its bundled mirror. A `sum` whose `leave_out` names members answers one of them when a named member has no row of its own, when a named group has no known members, or when a row that stays may include the member's amounts.
- Currency nouns in the unit registry: `currency_nouns` in `registries/units.json` and its bundled mirror gives the plural and singular English noun of 155 of the `currency_codes` ("Kenyan shillings", "Kenyan shilling"), the words dfo-apis's unit tokens use. `dfo_spec_kit.units` exposes them as `CURRENCY_NOUNS` and `CURRENCY_SINGULAR_NOUNS`, and `currency_noun(currency, *, label=None)` reads a code's plural noun, else the label the caller holds, else the code. `tools/validate_unit_registry.py` refuses a noun table out of code order or naming a code `currency_codes` does not list.
- Warning code `official_donors_read` on `datasets.mint`, `datasets.definition`, `datasets.options` and `datasets.snapshot` (manifest warnings) in `registries/codes.json` and its bundled mirror. It marks a frame that reads a donor side naming no donor, on an official-finance measure such as ODA, as its official donors, so private donors that report to the same table are left out, named or not.
- Warning code `stated_choice_not_applied` on `search.resolve` (raw_text, parsed and dataset_resubmit doors) in `registries/codes.json` and its bundled mirror, with its eleven reasons in `registries/warning-reasons.json` and its mirror. A fresh answer raises it for each scope choice the request's words state that it leaves out, and a dataset_resubmit for each `stated_scope` entry of the question record its part returns that the scope it attaches still leaves out: an option partial or unavailable on the part, a provider scope the part's data does not offer (`provider_not_offered`), or an available option on an axis the part has a choice on where the answer holds another (`not_served`). The code matches the part's `dropped_entries` row, and only a part that states `scope_choices` carries it. `params` hold `axis`, `stated`, `served` (absent where the part has no choice on the axis), `cause` and, where the stated option names one, `why`, one of the `provider_not_offered` reasons the warning-reason registry lists for this code.
- Endpoint `graph.variables` (`GET /api/graph/variables`, one page of the StatVars Search serves) in `schemas/registry/code-registry.schema.json` and its README. `request_invalid` (400) and `node_not_held` (404) map to it in `registries/codes.json` and its bundled mirror. `request_invalid` covers an unknown `origin`, a `limit` outside 1 to 5,000, a cursor issued under other filters and a member provenance named as `dataset`, and `node_not_held` covers a `source` or `dataset` the catalogue does not list. The table route `GET /api/graph/variables/table` refuses only the platform code `not_found` and takes no endpoint.
- Unit kind `relative_change`: `RelativeChange` in the unit registry (`registries/units.json` and its bundled mirror), which `dfo_spec_kit.units.parse_unit` reads as the new value `RelativeChange`. It is a change as a fraction of the window's start value, so a stored 0.05 is a rise of 5 per cent, and it does not compare equal to `Percent`, as the vectors `parse-relative-change` and `compare-relative-change-differs-from-percent` pin. The analysis engine writes it on a relative growth; it is not a graph unit.
- `financingExtender` in the flow role-axis registry (`registries/flow-role-axes.json`, its bundled mirror and `dfo_spec_kit.registry.FLOW_ROLE_AXES`), on the origin axis beside `financingProvider`. It is the party that manages the budget and decides what it finances, as the IATI extending agency does. The registry now places nine flow party roles on the two axes.
- Refusal code `recipe_frozen` (422) on `datasets.analysis` and `mcp.tools` in `registries/codes.json` and its bundled mirror: the stored recipe the request names can never be replayed, because the owner accepted it as frozen or its body or roots cannot be read. It is permanent, and a card drawn from the frame keeps the frame it last drew. The client contract gives it the `fix_request` action, as it gives `rendering_not_recorded`.
- Refusal code `recipe_not_migrated` (503) on `datasets.analysis` and `mcp.tools` in `registries/codes.json` and its bundled mirror: the analysis route refuses to replay a stored recipe whose body is at `schema_version` 1, which the migration sweep (`datasets-maintenance normalise-recipes`) has not yet rewritten to the canonical form, version 2. A retry succeeds once the sweep rewrites the recipe. The client contract gives it the `report` action, as it gives the other retryable 503 codes.
- Code `frame_not_served` (404) on `presentation.shares` in `registries/codes.json` and its bundled mirror, for a share slot read that names a frame (`spec_id` and `content_version`) the slot's history never recorded for the card the slot holds now. The existing `frame_expired` gains a `presentation.shares` mapping at 410, for a frame the slot's current card served that is past the share route's retention; a dataset file read can still renew its rows while their bytes exist. Neither is retryable. The client contract gives `frame_not_served` the `check_id` action and `frame_expired` the `take_newest_version` action.
- Warning code `reporters_summed` on `datasets.mint`, `datasets.definition`, `datasets.options` and `datasets.snapshot` (manifest warnings) in `registries/codes.json` and its bundled mirror. It marks a figure that sums transactions several reporting organisations each report, where money one organisation disburses to another can be counted again when the second reports spending it.
- Warning code `reporters_combined` on `datasets.mint`, `datasets.definition`, `datasets.analysis`, `datasets.options` and `datasets.snapshot` (manifest warnings) in `registries/codes.json` and its bundled mirror. It marks a frame that sets figures from two or more reporting organisations side by side whose accounts overlap, so adding them together can count money one passes to another twice. A frame with a value that sums several reporting organisations raises `reporters_summed` alone.
- Warning code `reporters_summed` on `datasets.analysis` (manifest warning), for an analysis result whose steps sum rows several reporting organisations of one dataset each report. The `manifest_warning` channel now names the warnings array of an analysis result beside a manifest's and an options envelope's.
- Frame grammar `1.3.0` (`docs/frame-grammar-v1.md`): the optional `reporting_organisation` column between `provenance` and `status`, the member provenance that reported a row of a declared dataset that groups several publisher provenances, null or a non-empty string. A frame over a plain table omits it and keeps the bytes it had under `1.2.0`. It is outside the row sort key and the grain, so two rows that differ only there are one grain, and a consumer that groups rows leaves it out of the group keys. A reader on `1.2.0` refuses a frame that carries it. `dfo-spec-kit-frame-grammar` implements it.
- `requested_window.include` in the identity core, optional on the `all`, `latest` and `range` window kinds: an array drawn from the closed set `partial` and `projected`, the row classes a read otherwise holds back. The projection sorts and de-duplicates it and drops an empty array, so a window without `include` keeps its existing bytes and `spec_id`. An unknown or non-string member, or a value that is not an array, is a `schema_violation`, and more than 1,024 raw members is `input_limit_exceeded`. A definition carrying `include` is refused by earlier releases' identity builder, so consumers that verify spec_ids (dfo-apis) move to this release before any producer emits the member.
- Endpoint `datasets.heads` (`GET /api/datasets/heads`) in `schemas/registry/code-registry.schema.json` and its README: the stored-head check, which answers, for each `spec_id` its query names, the version a `latest: "stored"` read would serve from the spec's stored head, or null. `request_invalid` (400), `service_unavailable` (503) and `internal_error` (500) map to it in `registries/codes.json` and its bundled mirror.
- Refusal code `breakdown_label_ambiguous` (422) on `datasets.analysis` and `mcp.tools` in `registries/codes.json` and its bundled mirror: a filter value on a breakdown column is a label that names several codes of its axis. Its `fix` is `{parameter: "predicates", column, value, candidates: [{dcid, label}]}`, and the caller picks a candidate and retries.
- Code `verify_not_permitted` (403) on `datasets.analysis` and `presentation.shares` in `registries/codes.json` and its bundled mirror: a caller that did not send the verify principal, or a deployment with none set, on an analysis request with `verify` set and on the share sample route, `GET /api/presentation/share-sample`.
- The flow role-axis registry: `registries/flow-role-axes.json`, its schema `schemas/registry/flow-role-axis-registry.schema.json`, a bundled mirror, and `dfo_spec_kit.registry.FLOW_ROLE_AXES` (a mapping from role name to `"origin"` or `"destination"`). It places the eight flow party roles on the two flow axes: `provider`, `creditor`, `source` and `financingProvider` on origin, `recipient`, `debtor`, `target` and `financingRecipient` on destination. `tools/validate_flow_role_axes.py` checks the file and its mirror.
- Warning code `bilateral_reading_unavailable` in `registries/codes.json` and its bundled mirror: a `search.resolve` warning on the raw_text, parsed and dataset_resubmit doors. It marks a DAC2a total ODA answer or reading whose bilateral reading is unavailable or undecided, so its figures include donors' core contributions to multilateral agencies. It carries the reading's spec_id, and `params.why` names the reason, one of the reasons the warning-reason registry lists for this code, which may add params of its own.
- The warning-reason registry: `registries/warning-reasons.json`, its schema `schemas/registry/warning-reason-registry.schema.json`, a bundled mirror, and `dfo_spec_kit.registry.WARNING_REASONS` (a mapping of `WarningReason` entries keyed by code, then reason). It lists the values a warning carries in `params.why`, starting with the five reasons of `bilateral_reading_unavailable`. Where a reason adds params beside `why`, `WarningReason.params` holds them as (name, definition) pairs sorted by name. `load_warning_reasons` raises `ValueError` on an unknown `format_version` or a reason listed twice for a code. `tools/validate_warning_reasons.py` checks the file, that each code is an active warning, and its mirror.
- The limit-name registry: `registries/limit-names.json`, its schema
  `schemas/registry/limit-name-registry.schema.json`, a bundled mirror, and
  `dfo_spec_kit.registry.LIMIT_NAMES` (a mapping of `LimitName` entries keyed
  by name). It lists the values a `resource_exhausted` problem body carries in
  `limit_name`: `MAX_SELECTORS`, `MAX_SERIES_PER_COMPONENT`,
  `MAX_LINE_CHART_SERIES`, `MAX_POINTS_PER_SERIES`, `MAX_TABLE_ROWS`,
  `MAX_ENVELOPE_BYTES` and `MAX_INTENT_BYTES`, all owned by the Presentation
  contract. `tools/validate_limit_registry.py` checks the file and its mirror.
- Warning codes `organisation_read_as_source` and `organisation_read_as_party`
  on `search.resolve`'s raw_text door in `registries/codes.json` and its
  bundled mirror. `organisation_read_as_source` marks an organisation whose
  role the question's reading states that was read as the source of the data
  where no flow family governs the recall or none lists the organisation as a
  party;
  `organisation_read_as_party` marks an organisation read as a party to the
  flow, not as the source, because the question's reading states its role,
  another named source lists it, its words name no single source, or its data
  does not measure what the question asks.
- `dfo_spec_kit.units.Rate` (`count_base`, `counted`), the typed value of a
  ref that states a value per a count of something. `registries/units.json`
  gains the `rate` kind, whose rows declare the base as an integer and what it
  counts as a plural noun phrase, or `null` where the ref states none. Every
  per-N unit with a series in the graph has a row, so `Per1000Persons` and
  `SDG_PER_1000_POP` parse to one `Rate` and no longer to `Other`.
- Codes `share_id_taken` (409) and `share_import_not_permitted` (403) on
  `presentation.shares` in `registries/codes.json` and its bundled mirror,
  for the share import route. `share_id_taken` covers an id that holds
  another share, or the same share stored with a different write-token
  digest. `share_import_not_permitted` covers a caller that did not send the
  import principal, and a deployment with no import principal set. Neither is
  retryable. The client contract gives them the `fix_request` and
  `request_scope` actions.
- `dfo_spec_kit.units` reads a unit ref into one typed value: `Money`
  (`currency`, `prices`, `base_year`, `chained`), `UnpricedMoney`
  (`currency`), `Percent`, `Count` or `Other` (`ref`). A ref that leaves
  prices unstated (`Currency<ISO>`, a bare code, `USDollar` and the other
  named twins, the UN `CR_USD` and `CR_EUR`) parses to `UnpricedMoney`, which
  raises `TypeError` on any comparison and is unhashable. `complete_prices`
  gives it the price basis of the StatVar's measurement qualifier
  (`Nominal` current, `RealValue` constant) as a comparable `Money`, so
  `CurrencyUSD`, `USDollar` and `USD` are one value once completed under one
  qualifier. A constant-price `Money` with no base year raises the same
  `TypeError` on comparison and hashing, and `parse_unit` returns a new
  object on every call, so neither incomparable value matches by identity
  in a set, dict or list.
  Chained-dollar refs carry `chained=True`, so they never equal a
  fixed-base amount of the same base year. `Money` refuses with
  `ValueError` a `base_year` that is not an `int` (a `bool` included), a
  `prices` that is not a string, and a `chained` that is not a `bool` or is
  true for current prices. A bare ref is money only when it is an ISO 4217
  code from the registry's `currency_codes`, so `TEU` parses as `Other`. A
  ref that scales its values (`SDG_CU_USD_M`, `SDG_NUM_TH`,
  `PeopleInThousands`) parses as `Other`.
- `dfo_spec_kit.currency` holds `is_currency_code`, the currency shape test
  the identity and the frame grammar share. It reads no data file, so
  importing `dfo_spec_kit.identity` never loads the unit registry.
- `registries/units.json` declares 29 typed refs and 176 currency codes, with
  a byte-identical package mirror. `schemas/registry/unit-registry.schema.json`
  closes each row to its kind's members and `tools/validate_unit_registry.py`
  checks it, the sort order, uniqueness, the prefix rule and the mirror in
  CI; the loader refuses a row whose members do not match its kind.
  `vectors/units/` holds 40 conformance vectors validated by
  `schemas/vectors/unit-vector.schema.json` and
  `tools/validate_unit_vectors.py`, which CI runs.
- The identity vector `unit-request-recipe-rejected` pins the identity's
  unit request at `currency`, `prices` and `base_year`: a `recipe` member,
  which a converted frame cell may carry, refuses with `unknown_member`.
- The identity vector `unit-request-deflation-basis-rejected` pins the same
  closure against `deflation_basis`, which a converted frame cell may carry.
- `source_code_not_held`, `source_code_ambiguous` and
  `source_code_shares_variable` are `search.resolve` refusals on the
  `no_data_reason` channel in `registries/codes.json` and its bundled mirror.
  A part's `source_code` whose series no served source can answer the part
  with raises the first: no served source holds the code, the part's
  `sources` exclude every holder, or the code's series cannot answer the
  part as asked. Its detail names the cause and the sources whose codes
  Search holds. One held by more than one
  source, with none named in `sources`, raises the second, naming each. One
  that shares its StatVar with other codes of the same source, where the graph
  does not record what separates them, raises the third, naming the codes
  that share the variable. The retired `code_ambiguous` is unchanged.
- Code `whole_total_available` in `registries/codes.json` and its bundled
  mirror: a `search.resolve` warning on the raw_text, parsed and
  dataset_resubmit doors. It flags an answer that lists each member of a flow
  side whose dataset publishes the total of that side's whole population for
  the answer's years ("Official Donors, Total" in DAC2a and DAC2b, "All
  Recipients, Total" in DAC2a from 1984), so a sum of the listed members can
  differ from the published figure. Its params name the total (`total`,
  `total_label`) and the party classes it covers (`whole_of`: `official`,
  `private` or `residual`, comma-joined).
- Code `allowance_exhausted` in `registries/codes.json` and its bundled
  mirror: a 429 refusal on `datasets.pin`, `presentation.shares` and
  `presentation.write` once the caller has spent its daily allowance of
  pins, shares or cards. Its problem document says `retryable: false`, and
  its `Retry-After` header names the reset.
- Endpoint `datasets.analysis` in the registry schema, with its refusals in
  `registries/codes.json` and its bundled mirror: 36 new codes at 422,
  `rolling_populations_differ`, `several_members` and the 34 the analysis
  engine serves, among them `unit_heterogeneous`, `cross_frame_unit_mismatch`,
  `join_output_collision`, `rolling_anchor_unresolved`, `role_ambiguous`,
  `compare_no_key_matched` and `sum_of_no_key_matched`; `timeout` at 504; and
  27 existing codes at the status each has on `datasets.mint`,
  `datasets.snapshot` or the platform rows, among them `request_invalid`
  (400), `snapshot_revoked` (410), `over_ceiling` (422), `upstream_error`
  (502) and `service_unavailable` (503).
- Endpoint `presentation.shares` in the registry schema, with its refusals in
  `registries/codes.json` and its bundled mirror: `write_token_required` (403)
  for a replace or delete without a write token; `write_token_invalid` (403)
  for one whose token is not the share's, or that names a share created
  without a token; `share_not_replaceable` (409); `payload_too_large` (413)
  for a body larger than the share routes accept; and `binding_invalid`,
  `schema_invalid`, `constraint_violation`, `resource_exhausted` and
  `request_invalid` (400), `not_found` and `frame_unavailable` (404),
  `edit_conflict` (409), `internal_error` (500), `release_mismatch` and
  `service_unavailable` (503), and `timeout` (504), at the statuses the
  components routes give them.
- Endpoints `presentation.frames`, `presentation.component_read` and
  `presentation.component_data` in the registry schema, with existing codes
  in `registries/codes.json` and its bundled mirror at the statuses the
  routes serve. All three carry `request_invalid` (400), `internal_error`
  (500), `service_unavailable` (503) and `timeout` (504).
  `presentation.frames` adds `binding_invalid` (400) and `frame_unavailable`
  (404). `presentation.component_read` adds `not_found` (404), `edit_conflict`
  (409) and `release_mismatch` (503). `presentation.component_data` adds
  `binding_invalid` (400), `not_found` and `frame_unavailable` (404) and
  `edit_conflict` (409).

### Changed

- The `v2` mappings in `registries/codes.json`, its bundled mirror and the operation rule in `schemas/registry/code-registry.schema.json` name no `POST /v2/mcp`, which the version 2 document does not list. The agent connector is part of the AI service, and its codes stay on `mcp.tools`.
- `registries/units.json`, its bundled mirror and `schemas/registry/unit-registry.schema.json` move to `format_version` 2, which requires `currency_nouns`. The version 1 schema rejects a version 2 file and the version 2 schema a version 1 file. `dfo_spec_kit.units` raises `ValueError` at import on a bundled file of any other version, and `tools/validate_unit_registry.py` refuses one through the schema.
- `registries/codes.json`, its bundled mirror, and `schemas/registry/code-registry.schema.json` move to `format_version` 2 to bind each code to HTTP operations. Every mapping except those on `platform.any` and `mcp.tools`, which name no route, includes `operations`, the method and published path of each route on its endpoint where handlers raise that code. The schema defines each endpoint's operations and rejects any other operation on that endpoint's mappings. Mappings for codes raised only by writes therefore omit the read routes of their endpoint: `payload_too_large` maps only to `POST /api/presentation/shares`, `share_not_replaceable` to `PUT /api/presentation/shares/{share_id}`, `publish_conflict` to `PUT /api/datasets/frames/{spec_id}/{content_version}/recipe`, `spec_id_mismatch` to `POST /api/datasets/{id}/options`, and `recipe_not_migrated` and `recipe_frozen` to `POST /api/datasets/analysis`. `spec_not_found` maps only to `GET /api/datasets/{id}/options` on `datasets.options`, since a POST registers an unknown id from the definition it carries. `POST /api/datasets/analysis/anchor` reads Spec and dataset roots and takes their latest period, so it carries none of the codes of recipe expansion, member choice or step execution: `coverage_insufficient`, `derived_input_ordinal`, `derived_input_unusable`, `facet_heterogeneous`, `frame_too_large`, `operation_uncovered`, `place_levels_mixed`, `recipe_not_found`, `rendering_not_recorded`, `role_ambiguous`, `rolling_populations_differ`, `several_members`, `stat_var_unresolved` and `unit_heterogeneous` map to `POST /api/datasets/analysis` alone.
- `CodeMapping.operations` holds a mapping's operations, or `None` for `platform.any` and `mcp.tools`. `CodeEntry.permits` takes an optional `operation`. `load_registry` raises `ValueError` if `format_version` is not 2. `tools/validate_registry.py` checks that each mapping's operations are sorted and that every endpoint in the schema's `endpoint` enum has exactly one operation rule. A published operation may leave a mapping only when it is retired (no endpoint's operation rule lists it), moved (another mapping of the same code still serves it on the same channel and `http_status`, so an endpoint rename or route move carries it along), or corrected (`registries/operation-corrections.json`, validated by `schemas/registry/operation-corrections.schema.json` and sorted by code, endpoint, channel and operation, names the code, endpoint, channel and operation with a reason); a mapping whose published operations are all retired, moved or corrected may be removed, and every other drop fails. Every HTTP endpoint's operation rule lists its operations and requires `operations`. The validator compares against `--baseline <ref>`, or else the latest `v*` tag reachable from HEAD, and refuses to run with neither; CI passes `--baseline origin/main`. It skips the operation comparison against a baseline at format version 1.
- The registry schema and its README include endpoint `graph.schema_node` (`GET /api/graph/schema/node/{dcid}`), and `registries/codes.json` maps six codes to it: `request_invalid` (400), `not_found` (404), `internal_error` (500), `upstream_error` (502), `service_unavailable` (503), and `timeout` (504).
- The registry schema and its README include endpoint `graph.schema_check` (`POST /api/graph/schema/check`), and `registries/codes.json` maps five codes to it: `request_invalid` (400), `internal_error` (500), `upstream_error` (502), `service_unavailable` (503), and `timeout` (504).
- The registry schema and its README include endpoint `graph.schema`, whose seven operations are `GET /api/graph/schema`, `/terms`, `/terms/un_system`, `/usage`, `/usage/base`, `/usage/un_system` and `/search` under it. `registries/codes.json` maps `service_unavailable` (503) to all seven, `timeout` (504) to all but `search`, `upstream_error` (502) to the document, `terms`, `terms/un_system` and `usage`, `internal_error` (500) to the document, `terms` and `terms/un_system`, `not_found` (404) to `terms/un_system`, `usage/base` and `usage/un_system`, and `request_invalid` (400) to `search`.
- The registry schema and its README include endpoint `search.catalogue` (`GET /api/search/catalogue`), and `registries/codes.json` maps `request_invalid` (400) and `service_unavailable` (503) to it.
- `timeout` (504) maps to `graph.node`, `graph.nodes`, `graph.members`, `graph.documentation` and `graph.resolve`, whose routes answer it for a graph read that passes the route's deadline.
- Refusal codes `compare_no_key_matched` and `sum_of_no_key_matched` gain an `mcp.tools` mapping on the `mcp_refusal` channel in `registries/codes.json` and its bundled mirror, beside their `datasets.analysis` mapping at 422, as `quotient_of_no_key_matched` has, so an MCP server can write them in a tool result.
- `share_import_not_permitted` is retired in `registries/codes.json` and its bundled mirror: the share import route is removed, so nothing raises it. Its `presentation.shares` mapping stays, and the client contract drops its `actions.json` row.
- `entities_unbound` is retired in `registries/codes.json` and its bundled
  mirror: a mint that binds no entity reads each unbound role as the total
  over its members, so nothing raises it. Its Datasets mappings stay, and the
  client contract drops its `actions.json` row.
- Codes no Datasets route raises lose those Datasets mappings:
  `resolution_ambiguous` on `datasets.mint`, `datasets.definition` and
  `datasets.options`, `role_incompatible` on `datasets.definition` and
  `datasets.options`, and `invalid_role_ref` on `datasets.definition`. The
  definition and options routes admit a definition with no scope, so no
  scope role refuses there. Their Search mappings stay, as do the Datasets
  mappings of the routes that raise them.
- The `$id` of `schemas/registry/code-registry.schema.json`,
  `schemas/registry/unit-registry.schema.json`,
  `schemas/vectors/identity-vector.schema.json` and
  `schemas/vectors/unit-vector.schema.json` now sits under
  `https://raw.githubusercontent.com/DevelopmentFinanceObservatory/spec-kit/main/`,
  with each file's path unchanged. The previous prefix named a private
  repository and did not resolve.
- On `presentation.write`, codes `binding_invalid`, `constraint_violation`
  and `resource_exhausted` map at 400, `frame_unavailable` at 404 and
  `release_mismatch` at 503, the statuses the Presentation write routes
  serve. `presentation.render` keeps 422 for the first two and 409 for the
  rest. `frame_unavailable` covers a frame that is not held in a state
  Presentation can load, and its definition names each case. A pin of a
  derived frame with no recipe yet is `frame_unavailable` at 404 with
  `cause.code` `recipe_pending` and is retryable, because a recipe write lets
  a retry pin. A store that fails to answer is `service_unavailable` at 503,
  and the definition of `service_unavailable` names it. A pin of a derived
  frame whose recipe cannot be read is `internal_error` at 500 and is not
  retryable, since recipes are write-once and a retry cannot clear it. The
  definition of `release_mismatch` adds a read of a stored payload whose
  shape the release does not recognise.
- Code `unsupported_schema_version` maps to `presentation.render` and
  `presentation.shares` at 422, for a request body that carries
  `schema_version`.
- Code `edit_conflict` maps to `presentation.render` at 409, for a render
  of a component that has no current revision, and its definition names
  that case.
- Codes `identity_quarantined` (500), `service_unavailable` (503) and
  `internal_error` (500) map to `datasets.description` at the statuses they
  have on `datasets.snapshot`.
- Code `internal_error` maps to `datasets.pin` at 500, for a pin whose
  caller the deployment cannot name, a fault a retry does not clear.
- Code `node_not_held` maps to `graph.members` at 404, for a node the
  deployment's graph does not hold.
- Code `upstream_error` maps to `graph.members` at 502, the status the
  members route answers when the read that checks whether the graph holds
  the node fails upstream, as `graph.node` answers for the same read.
- `pin_not_permitted` is retired in `registries/codes.json` and its bundled
  mirror: the pin route admits every caller under its allowance, so nothing
  raises it. Its `datasets.pin` mapping stays.
- `starved_axis_binding_restored` is retired in `registries/codes.json` and
  its bundled mirror: Search no longer restores a starved constraint axis, so
  nothing raises it.
- Code `query_qualifier_dropped` maps to the `parsed` door of `search.resolve`
  as well as `raw_text`, since the resolver also drops a qualifier it cannot
  apply on parsed requests, such as a source exclusion that removed nothing.
- Code `facet_binding_unsupported` maps to `datasets.mint`,
  `datasets.definition` and `datasets.options` at 422, the status those doors
  send. Its `search.resolve` and `search.options` mappings stay at 501.
- Existing codes map onto the Datasets doors that raise them:
  `snapshot_revoked` (410) on `datasets.definition` and `datasets.options`;
  `spec_id_mismatch` (422), `rate_coverage_gap` (422) and
  `capability_unavailable` (501) on `datasets.options`;
  `service_unavailable` (503) on `datasets.operations`; `rollup_not_summable`
  (422) on `datasets.definition`; and `identity_collision` (500) on
  `datasets.definition`, `datasets.options` and `datasets.members`.
- `datasets.refresh` carries the refusals `datasets.definition` raises, at
  the same statuses: `snapshot_revoked` (410), `timeout` (504),
  `upstream_error` (502), `upstream_version_changed` (503),
  `identity_collision` (500), `members_not_held` (500), `spec_not_exportable`
  (409), `capability_unavailable` (501), and at 422
  `collection_probe_ceiling`, `default_facet_undefined`,
  `definition_not_reproducible`, `excluded_by_registry`,
  `facet_not_available`, `member_not_resolvable`, `over_ceiling`,
  `parquet_size_bound`, `role_signature_incompatible`, `rollup_not_summable`,
  `rate_coverage_gap`, `recipe_not_declared` and `facet_binding_unsupported`.
  `snapshot_revoked` (410) also maps to `datasets.mint`.
- Code `identity_quarantined` (500) maps to `datasets.snapshot`,
  `datasets.files`, `datasets.pin`, `datasets.observations` and
  `datasets.refresh`, the same status it has on the other Datasets doors.
- Code `over_ceiling` maps to `datasets.observations` and `datasets.files`
  at 422, for a stored frame whose recorded size passes the decode bound or a
  file render past the fold ceiling, the status it has on the other Datasets
  doors.

### Added

- A unit facet `value` binding may carry `"national_currency": {"role": R}`,
  the ask for the facets whose unit is each `R` entity's own currency, served
  as published. It mints its own id, apart from the conversion request naming
  the same role. A value binding carries exactly one of `ref`, `request` and
  `national_currency`; the member on another axis, beside `ref` or `request`,
  or in a `set` refuses `invalid_binding_shape`, an unknown role refuses
  `schema_violation`, and a member beside `role`, such as `prices`, refuses
  `unknown_member`. `docs/identity-v1.md` states the denotation.
  `IDENTITY_VERSION` stays `"spec1"`, and no existing id moves, since the
  member refused before.
- Graph endpoints `graph.nodes`, `graph.members`, `graph.roots`,
  `graph.documentation` and `graph.sources`, and the Datasets endpoint
  `datasets.description`, in `schemas/registry/code-registry.schema.json`.
  Existing codes map onto them at the statuses the doors send:
  `request_invalid` (400) on `graph.nodes`, `graph.members`,
  `graph.documentation` and `datasets.description`;
  `unsupported_schema_version` (422) on `graph.nodes`; `service_unavailable`
  (503) on `graph.nodes`, `graph.members`, `graph.roots` and
  `graph.documentation`; `upstream_error` (502) on `graph.nodes` and
  `graph.documentation`; `node_not_held` (404) on `graph.documentation`; and
  `snapshot_not_found` (404), `snapshot_revoked` (410) and `spec_not_found`
  (404) on `datasets.description`. `graph.sources` carries no permanent
  codes.
- Code `slot_default_not_applied` in `registries/codes.json` and its bundled
  mirror: a `search.resolve` warning on the raw_text, parsed and
  dataset_resubmit doors. It flags a shape slot default, declared per measure
  class, that is skipped because no member holding the default value has data
  at the place while another member does, so the part answers on the slot's
  other members.
- Endpoint `datasets.files` in `schemas/registry/code-registry.schema.json`:
  `GET /api/datasets/{id}/{content_version}/files/{digest}`, which answers a
  stored artifact with a 302 redirect to its download link. It carries
  `snapshot_not_found` (404), `snapshot_revoked` (410), `artifact_not_found`
  (404), `artifact_expired` (410), `service_unavailable` (503) and
  `spec_not_found` (404).
- Codes `source_not_resolved` and `source_ambiguous` in `registries/codes.json`
  and its bundled mirror: refusals on `search.resolve`, on the `no_data_reason`
  channel, for a source mention whose text matched no admitted source, dataset
  or provenance, and for one that matched two or more unrelated sources, whose
  detail lists the candidates.
- Codes `denominator_unverified`, `artifact_pair_stale` and
  `catalogue_index_drift` in `registries/codes.json` and its bundled mirror:
  `search.resolve` warnings on the raw_text, parsed and dataset_resubmit doors.
  `denominator_unverified` flags a named denominator whose series declares no
  denominator arc, so the ratio base is read from the series name only.
  `artifact_pair_stale` flags an origin catalogue build and a series coverage
  build from different graph ingestions, so the answer may lack observations
  ingested after the older build. `catalogue_index_drift` flags a variable
  whose catalogue schema disagrees with the packaged code index on five-tuple,
  constraint properties, or roles; the answer uses the catalogue's reading.
- Code `members_absent_from_graph` in `registries/codes.json` and its bundled
  mirror: a `search.resolve` warning on the dataset_resubmit door naming the
  elected members the knowledge graph holds no node for, which the answer
  leaves out.
- Endpoints `datasets.refresh` (`POST /api/datasets/frames/refresh`),
  `datasets.recipe` (`PUT` and `GET /api/datasets/frames/{spec_id}/{content_version}/recipe`, and `GET /api/datasets/recipes/replays/{replay_key}`) and
  `presentation.render` (`POST /api/presentation/components/{component_id}/revisions/{revision}/render`
  and `GET .../render/data`) in the registry vocabulary
  (`schemas/registry/code-registry.schema.json` and its README).
- Codes in `registries/codes.json` and its bundled mirror, all refusals on
  the `problem_details` channel: `frame_not_refreshable` (422, a derived
  frame named to `datasets.refresh`), `rendering_not_recorded` (422, a
  grouped rendering whose grouping no record states, on `datasets.refresh`),
  `refresh_not_permitted` (403, a caller that is not the live-refresh
  principal, on `datasets.refresh` and `presentation.render`),
  `render_target_mismatch` (409, a target frame that is not a later state of
  the stored revision's frame, on `presentation.render`) and
  `recipe_not_found` (404, no recipe recorded for the named frame, or no
  frame stored under the named replay key, on `datasets.recipe`).
- Mappings of existing codes onto the new endpoints, at the statuses they
  already carry. Onto `datasets.refresh`: `snapshot_not_found` (404),
  `spec_not_found` (404), `request_invalid` (400), `service_unavailable`
  (503) and `internal_error` (500). Onto `datasets.recipe`:
  `publish_conflict` (409, a recipe that differs from the one held for the
  pair, or a replay key another frame holds), `publish_not_permitted` (403),
  `snapshot_not_found` (404, a recipe write for a pair with no stored
  version), `request_invalid` (400), `service_unavailable` (503) and
  `internal_error` (500). Onto `presentation.render`: `not_found` (404),
  `request_invalid` (400), `schema_invalid` (400), `binding_invalid` (422),
  `constraint_violation` (422), `resource_exhausted` (409),
  `frame_unavailable` (409), `release_mismatch` (409), `internal_error`
  (500), `service_unavailable` (503) and `timeout` (504).
- Endpoint `datasets.members` (`POST /api/datasets/{id}/members`) in the
  registry vocabulary (`schemas/registry/code-registry.schema.json` and its
  README). `request_invalid` (400), `spec_not_found` (404), `spec_id_mismatch`
  (422), `member_not_resolvable` (422), `spec_not_exportable` (409),
  `role_signature_incompatible` (422), `definition_not_reproducible` (422),
  `facet_not_available` (422), `over_ceiling` (422), `service_unavailable`
  (503), `upstream_error` (502), `timeout` (504), `identity_quarantined` (500)
  and `internal_error` (500) map onto it in `registries/codes.json` and its
  bundled mirror, on the `problem_details` channel.
- Code `open_role_unavailable` in `registries/codes.json` and its bundled
  mirror: a 422 refusal on `search.resolve` for a `dataset_resubmit` whose
  identity names an open role, when the StatVars the definition elects declare
  no role on that axis, so the definition cannot give one series per member.
- Codes `tool_not_found`, `frame_ref_incomplete`, `frame_not_held`,
  `frame_expired`, `rolling_reanchor_unavailable`, `provenance_unavailable`
  and `licence_not_redistributable` in `registries/codes.json` and its bundled
  mirror, all refusals. The first five are refusals only an MCP tool result
  carries, on endpoint `mcp.tools` and channel `mcp_refusal`. They cover an
  unknown or removed tool, a frame reference that lacks its content version, a
  frame not held, a frame aged out, and a rolling computation with a derived
  input that has no stored recipe to compute again under the shared latest
  period. `provenance_unavailable` (422) and `licence_not_redistributable`
  (403) are on `datasets.exports`, the latter also on `datasets.export_link`.
  They cover an export of a frame whose sources and licences cannot be named,
  and an export whose source licence forbids redistribution.
- Codes `definition_not_held`, `derived_input_unrecoverable`,
  `entity_not_found`, `frame_integrity_failed`, `operation_still_processing`,
  `publish_not_configured`, `rate_limited` and `transient_unavailable` in
  `registries/codes.json` and its bundled
  mirror, all refusals on `mcp.tools` and `mcp_refusal`. They cover an id with
  no registered definition, an input frame whose period labels do not state
  their years, a scope name that gives no entity, a stored frame that fails an
  integrity check, a build unfinished when the call's wait ended, a deployment
  with no identity to publish a frame under, a service at a limit on calls,
  and a service behind the one called that failed or a lost frame not yet
  computable. The website proxy's `proxy-codes.json` holds the proxy surface
  of `rate_limited` and `transient_unavailable`.
- `mcp.tools` mappings on 54 existing codes the MCP servers also write, among
  them the values of the data-mcp and analysis-mcp `ToolErrorCode` enums.
- Endpoint `mcp.tools` and channel `mcp_refusal` in
  `schemas/registry/code-registry.schema.json`, its README and
  `tools/validate_registry.py`. They describe the refusal envelope of an MCP
  tool result (dfo-ai data-mcp, analysis-mcp, presentation-mcp). A mapping on
  the endpoint carries no `http_status`, `mcp_refusal` is a refusal-only
  channel, and the schema requires each of the two for the other.
- Endpoints `datasets.exports` and `datasets.export_link` in
  `schemas/registry/code-registry.schema.json` and its README.
  `datasets.exports` is `POST /api/datasets/exports`, which prepares an export
  file of a stored frame. It carries `request_invalid` (400), `spec_not_found`
  (404), `snapshot_not_found` (404), `snapshot_revoked` (410),
  `artifact_expired` (410), `identity_quarantined` (500), `over_ceiling`
  (422), `provenance_unavailable` (422), `licence_not_redistributable` (403),
  `allowance_exhausted` (429), `service_unavailable` (503), `internal_error`
  (500), `capability_unavailable` (501), `excel_limit` (422),
  `excel_illegal_character` (422), `parquet_size_bound` (422) and
  `rollup_not_summable` (422). A prepare that names only a `spec_id`
  resolves its newest version, which can rebuild it, so the endpoint also
  carries the codes a rebuild raises on `datasets.definition`, at the same
  statuses: `spec_not_exportable` (409), `identity_collision` and
  `members_not_held` (500), `upstream_error` (502),
  `upstream_version_changed` (503), `timeout` (504), and
  `collection_probe_ceiling`, `column_unknown`, `default_facet_undefined`,
  `definition_not_reproducible`, `excluded_by_registry`,
  `facet_binding_unsupported`, `facet_not_available`, `invalid_role_ref`,
  `member_not_resolvable`, `rate_coverage_gap`, `recipe_not_declared`,
  `role_incompatible` and
  `role_signature_incompatible` (422). `datasets.export_link` is
  `GET /api/datasets/exports/{export_id}`, which answers a 302 redirect to the
  file's download link. It carries `not_found` (404),
  `snapshot_revoked` (410), `licence_not_redistributable` (403),
  `identity_quarantined` (500), `service_unavailable` (503) and
  `internal_error` (500).
- Codes `requested_option_unavailable` and `conflicting_requested_options` in
  `registries/codes.json` and its bundled mirror: 422 refusals on
  `search.resolve` for a `dataset_resubmit` that posts `scope_entries`.
  `requested_option_unavailable` covers an entry that names an axis the part
  does not offer, an option the axis does not list, or an unavailable option.
  `conflicting_requested_options` covers entries that cannot all apply: two
  options on one axis, an option that conflicts with an entry on another
  axis, or entries that rule out every option of an axis.
- Optional top-level identity member `open_roles` in
  `dfo_spec_kit.identity`: a list of flow roles, from `origin` and
  `destination`, whose every member the request asks for, as distinct from an
  absent role, which asks for the total. The projection sorts and
  de-duplicates it and leaves it out when empty or absent, so no existing
  `spec_id` moves. A role also bound in `entities`, a role outside the set, a
  non-array value, and a non-empty `open_roles` on a `stat_var` shape
  refuse as `schema_violation`. An empty list is dropped. Nine `open-roles-*`
  vectors in `vectors/identity/` pin it, and `docs/identity-v1.md` moves to
  `1.2.0` with its denotation.
- Code `deflator_missing_omitted` in `registries/codes.json` and its bundled
  mirror: a warning on the Datasets mint, definition, options and snapshot
  manifests and on `search.resolve` diagnostics for a constant-price
  conversion that left out an entity's rows in the years the deflator table
  holds no value for it, or all its rows when the table holds no value for it
  in the base year, and names those entities and years.
- Mappings of `observations_preview_too_large`,
  `observations_windowed_scope_unsupported` and
  `observations_converted_scope_unsupported` on `datasets.observations` in
  `registries/codes.json` and its bundled mirror, on the
  `observations_omission_reason` channel. The Datasets observations body
  carries the same `omitted` object as a `search.resolve` Spec, and the channel
  description in `schemas/registry/code-registry.schema.json` says so. The
  windowed-scope and converted-scope codes also gain the `search.resolve`
  mapping on that channel, beside their `diagnostics_warning` one, and the
  schema README names the three warning-classified omission reasons.
- Code `observations_unavailable` in `registries/codes.json` and its bundled
  mirror, a 404 refusal on the new `datasets.observations` endpoint
  (`GET /api/datasets/{id}/{content_version}/observations`) for a version the
  observations read cannot build from. Such a version has no stored frame, a
  converted series without its per-series conversion record, no stored default
  place scope, or is a collapsed version. The same endpoint carries
  `artifact_expired`, `internal_error`, `service_unavailable`,
  `snapshot_not_found`, `snapshot_revoked` and `spec_not_found` with the
  statuses they have on `datasets.snapshot`.
- Code `unit_conversion_unavailable` in `registries/codes.json` and its bundled
  mirror: a `search.resolve` diagnostics warning for an answer in a currency
  served while the API's conversion catalogue is not loaded, so the answer
  states no `unit_conversion` offer although its data may convert.
- Code `currency_unmapped_omitted` in `registries/codes.json` and its bundled
  mirror: a warning on the Datasets mint, definition, options and snapshot
  manifests and on `search.resolve` diagnostics for a conversion into each
  entity's own currency that left out the rows of entities no single currency
  names through `nationalCurrencyOf`, and names those entities.
- Code `membership_unverified` in `registries/codes.json` and its bundled
  mirror: a `search.resolve` warning on the raw_text, parsed and
  dataset_resubmit doors for a role-bearing answer whose members the mint's
  member walk did not settle, which the response cache does not store.
- Code `family_total_absent` in `registries/codes.json` and its bundled mirror:
  a `search.resolve` warning on the raw_text, parsed and dataset_resubmit doors
  for an answer whose family total has no data at the place, so it shows the
  closest family member by rollup instead.
- A facet `value` binding on the `measurementMethod` or `unit` axis may carry
  `"ref": null`, the ask for facets that declare no value on that axis. It
  mints its own id, apart from an unbound axis. A null ref on `provenance`,
  as a facet `set` member, or on a slot refuses `schema_violation`.
  `docs/identity-v1.md` states the denotation. `IDENTITY_VERSION` stays
  `"spec1"`, and no existing id moves, since a null ref refused before.
- Code `slot_defaulted` in `registries/codes.json` and its bundled mirror: a
  `search.resolve` warning on the raw_text, parsed and dataset_resubmit doors
  for a query that named a slot by its plain name, such as flow, with no value,
  where a declared default fixed the slot to one value.
- Code `skill_frontmatter_invalid` in `registries/codes.json` and its bundled
  mirror: a `skills.list` warning for a skill left out of the catalogue because
  its front matter is missing, unparsable, lacks a string `name` or
  `description`, or names a different id.
- Codes `withheld_by_registry`, `un_system_unavailable`,
  `origin_catalogue_stale` and `excluded_by_registry` in
  `registries/codes.json` and its bundled mirror. The first is a warning for a
  series left empty because every facet sits under a provenance the origin
  registry does not admit. The second is a warning for a UN System Data
  Commons that did not answer for the resolve or for reads at named places; it
  also reaches the datasets manifest warnings. The third is a warning for an
  origin catalogue more than 14 days old. The fourth is a `datasets.mint`,
  `datasets.definition` and `datasets.options` refusal (422) for a variable
  whose data at the requested places sits only under provenances the registry
  does not admit.
- `dfo_spec_kit.registry`: typed access to the platform code registry, loaded
  from a mirror of `registries/codes.json` bundled as package data. The
  repo-root file stays canonical; `tools/validate_registry.py` fails if the
  two diverge.
- `dfo_spec_kit.identity`: `IDENTITY_VERSION` is now part of the public API,
  so a consumer can import the spec1 literal instead of spelling it.
- `EXPORTS.md`: the export manifest defining this distribution's
  compatibility boundary, governed by `policies/dataset-spec.toml`.
- A slot binding gains a fourth state, `exact`: `{"state": "exact", "ref": "<dcid>"}`, the deliberate parent-only ask on a hierarchical code, denoting
  the bound code alone rather than the code plus its subtree `value` denotes.
  Carrying `refs` on an `exact` binding refuses `invalid_binding_shape`; a
  missing `ref` refuses `schema_violation`; `exact` on a facet binding
  refuses `schema_violation`, since `exact` is a slot-binding-only state.
  `docs/identity-v1.md` is the new normative home for what each binding
  state denotes.

### Changed

- `base_not_found`, `base_identity_mismatch` and `edit_incomplete` are retired
  in `registries/codes.json` and its bundled mirror: a `dataset_resubmit`
  identity entry carries the whole definition, so the resubmit no longer
  reconstructs a base from `base_spec_id` or diffs an edit against it, and
  nothing raises them.
- `multi_recipient_truncated`, `child_places_clamped` and
  `standard_probe_places_clamped` are retired in `registries/codes.json` and
  its bundled mirror: Search binds every place a request names, up to one
  bound, and refuses a larger set with `entity_set_too_large`, so no list of
  places is truncated or clamped and nothing raises them.
- `skill_content_absent`, `skill_content_too_large`, `skill_content_undecodable`
  and `skills_corpus_budget_exhausted` are `skills.list` warnings for a skill
  left out of the catalogue, and no longer map onto `skills.fetch`.
- `code_ambiguous` and `members_deduplicated` are retired in
  `registries/codes.json` and its bundled mirror: Datasets no longer serves
  collections, source-code lookups or multi-StatVar mints, so nothing raises
  them. `code_not_found` loses its `datasets.mint` mapping and stays the
  platform `GET /codes/{code}` miss. `spec_not_found` and `spec_id_mismatch`
  no longer mention collections or member lists, and
  `collection_probe_ceiling` describes a request group's facet probe.
- Breaking. The normative spec1 identity vectors and worked example now use
  `origin` and `destination` flow roles (with `observationAbout` retained for
  the observed subject) rather than `provider` and `recipient`. The identity
  core remains role-vocabulary agnostic. `IDENTITY_VERSION` remains `"spec1"`;
  every affected `spec_id` must be re-minted.
- Breaking. The identity core's opaque `shape_id` string becomes `shape`, a
  closed tagged union on a required `kind`. The described arm
  (`kind: "statvar_schema"`) carries up to five sparse members:
  `population_type`, `measured_property`, `stat_type`,
  `measurement_qualifier`, and a `measurement_denominator` sub-union of
  either `{"ref": "<dcid>"}` or `{"unresolved": true}`. An arm carrying none
  of the five refuses. The pinned arm (`kind: "stat_var"`) carries one
  required dcid `id` and requires an empty sibling `slots` array. A document
  carrying `shape_id` refuses as an unknown member.
- `IDENTITY_VERSION` stays `"spec1"`. The scheme is redefined in place,
  ahead of any minted `spec_id` entering service. Every id computed under
  the previous reading of spec1 must be re-minted.
- Every bare dcid inside `shape` is checked against the identity core's dcid
  grammar: after NFC, non-empty, within the 1,024 code-point cap, free of
  Unicode whitespace and of Cc/Cf characters, and carrying no `:`. Identity
  carries bare dcids, so a `dcid:`-prefixed spelling refuses
  `schema_violation`.
- Breaking. The dcid grammar above now also runs on every slot ref: a
  `value` binding's `ref`, each member of a `set` binding's `refs`, and an
  `exact` binding's `ref`. A `dcid:`-prefixed slot ref, previously accepted,
  now refuses `schema_violation`, ahead of every reader rather than left to
  each consumer to guard.
- A slot binding in the `unbound` state is retained in the projection: the
  wire document and the projection carry the same slot count, every
  shape-declared property appearing at minimum as `{"state": "unbound"}`.
  Reprojecting an already-canonical document, unbound slots included, leaves
  it unchanged.
- Two slots sharing a property refuse `schema_violation`, whatever their
  binding states: the sort by property is not a total order, so an
  unrefused duplicate would let input order pick a winner and mint different
  ids for two orderings of the same slot list. (`duplicate_keys` stays
  reserved for an object repeating a key; slot entries are array members.)
- The top-level `dfo_spec_kit` package no longer re-exports names from its
  subpackages. Each name is public from one path only: import
  `IDENTITY_VERSION` from `dfo_spec_kit.identity` and `REGISTRY` from
  `dfo_spec_kit.registry`.

## [0.1.0]

### Added

- Package scaffolding (uv, ruff, ty, pytest).
- `dfo_spec_kit.identity`: the spec1 identity implementation (strict I-JSON
  parse, schema validation, normalisation, JCS canonicalisation, SHA-256
  `spec_id` minting), conformance-tested against the identity vector suite.

### Fixed

- `dfo_spec_kit.identity`: a unit conversion request's currency code is now
  matched against the full string, not just its start, so a trailing newline
  after an otherwise valid three-letter code is rejected as
  `invalid_unit_request` rather than passing validation. This deliberately
  corrects the reference implementation this package was extracted from.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python
