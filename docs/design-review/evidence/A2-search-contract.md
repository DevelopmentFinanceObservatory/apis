# A2: Search API contract as a client sees it, and the request path by stage

Scope: docs (`src/search/README.md`, `docs/guide/resolve-a-question.md`, `docs/guide/concepts.md`, `docs/conformance-search-api-v1.md`, Search part of `docs/reference.md`), wire models (`src/search/models/`), `render/`, `scope/`, `catalogue/`, `heading/`, the four top-level modules, and the HTTP entry points under `src/search/engine/`.

Method: read the code and docs named above. Model sizes were measured by importing the Pydantic models from `.venv` (introspection only, no server started, no tests run). Throughout, "README" is `src/search/README.md`, "CONF" is `docs/conformance-search-api-v1.md`.

Confidence tags: **[V]** verified in code or by introspection, **[I]** inferred, **[D]** stated by docs only.

## 1. Purpose

Search turns a question into a *spec*: a canonical, hashable definition of a dataset (`spec_id` plus `definition.identity`), with a human confirmation sentence, the facts a client needs to judge it, and "editing" affordances (option lists, switch requests). It does not return the data itself except as an optional preview. Datasets materialises a spec into files.

It has three input "doors" on one `resolve` route (`raw_text`, `parsed`, `dataset_resubmit`), two helper routes that serve the editing UI (`options`, `stated-scope`), and three static-ish routes (`json-schema`, `capabilities`, `catalogue`) plus `healthz`. `resolve` answers as buffered JSON or as an SSE stream from one pipeline generator.

The contract is far larger than a "question in, spec out" API. The response is a 789-field, 12-level model that doubles as a state-carrier for a stateless edit loop, a diagnostics dump and a server-rendered sentence layout. Section 7 lists the consequences.

## 2. Contract inventory

### 2.1 Routes (Q1)

All seven Search routes are registered in one place: `src/search/engine/app.py:1451-1467` [V]. There are no other Search routes: no module in `src/search/` calls `add_api_route` or builds a second `APIRouter`, and `studio_router.py` is **not an HTTP router** (see 2.1.2). The only additions the platform makes are the `/api/v1` alias for every route (`docs/reference.md:7`), `GET /codes/{code}` (`docs/reference.md:97-101`), and registry endpoints keyed `search.resolve`, `search.options`, `search.catalogue` (`app.py:1496-1503`) [V for registry map, D for alias].

| Method, path | Request model | Response model | Success | Problem codes and statuses | Streaming | Other headers |
| --- | --- | --- | --- | --- | --- | --- |
| `POST /api/search/resolve` (`app.py:483`) | `ResolveRequest` (`models/request.py:1408`): `schema_version`, `input` (union of `RawTextInput`, `ParsedInput`, `DatasetResubmitInput`, discriminator `kind`), `response_options` | `Resolution` or `CatalogueAnswer` or `DeclinedAnswer` (`models/response.py:869`, discriminator `kind`) | 200 for every semantic outcome | 400 `request_invalid` (validation, and `skip_cache` without API key, `app.py:518-525`); 422 `query_too_long` (`app.py:509-516`), `shape_mismatch`, `unsupported_schema_version` (`errors.py:143-159`); 403/422 parser-replay refusals (`parser_replay.py:57-62`); 501 `door_not_implemented` (`app.py:498-505`, unreachable, see P-12); 501 `capability_unavailable`, 503 `upstream_version_changed` (rate tables, `errors.py:109-119`); 502 `upstream_error`, 503 `service_unavailable` (infra, `errors.py:120-134`); 504 `timeout` (`errors.py:161-162`); plus resubmit refusals such as `invalid_role_ref`, `open_role_unavailable`, `scope_too_broad`, `requested_option_unavailable` (`codes.py:57-95`, CONF C139) | SSE when `Accept` lists `text/event-stream` with q>0 (`app.py:209-231`); otherwise buffered JSON. `*/*` or no header gives JSON | `X-Search-Degraded-Leg: 1` on buffered JSON only (`app.py:609-612`); five private `X-DFO-Parser-*` request headers (`parser_replay.py:26-30`) |
| `POST /api/search/options` (`app.py:615`) | `OptionsRequest` (`models/options_door.py`): `schema_version`, `identity` (a `BaseIdentity`), `for` (`OptionsFor`: `role` str, `scope` peers/children), `include_coverage` | `OptionsResponse`: `schema_version`, `diagnostics`, `for`, `options` (`OptionsSet`: `items` of `SlotOption`, `truncated`) | 200 | 422 `option_target_invalid`, `role_incompatible`, `role_signature_incompatible`, `population_empty`, `scope_too_broad`, `invalid_role_ref`, `exact_binding_unsupported`, `unsupported_peers_anchor_type`, `unsupported_children_anchor_type`, `children_anchor_required`, `children_anchor_ambiguous`, `mixed_peers_anchor_types`, `facet_probe_ceiling`; 504 `timeout` (`app.py:657-668`); 503 if materialise graph missing (`app.py:645-646`) (`options/*.py` raise sites, grep counts: 14 sites at 422, 3 at 400) | none | none; response dumped `by_alias=True` (`app.py:702`) |
| `POST /api/search/stated-scope` (`app.py:705`) | `StatedScopeRequest`: `texts` (up to 64, each up to `max_query_chars`) | `StatedScopeResponse`: `readings[]` of `entries`, `total`, `mentions`, `sums_providers`, `named_years`, `projection` | 200 | 400 `request_invalid` with pointer `/texts/{i}` (`app.py:714-731`) | none | none |
| `GET /api/search/healthz` (`app.py:750`) | none | `HealthResponse` `{status, build, capability_version}` (`dfo_platform/health.py:12-21`) | 200 | none | none | platform headers |
| `GET /api/search/json-schema` (`app.py:754`) | none | one JSON document `{schema_version, request, response, capabilities}` (`engine/schema.py:27-37`) | 200, ETag, `max-age=300` (`app.py:422-433`, `static_response.py`) | none | none | conditional GET supported |
| `GET /api/search/capabilities` (`app.py:758`) | none | `Capabilities` (`capabilities.py:89`): `capability_version`, `build`, `axes`, `facet_axes`, `recipe_classes`, `doors`, `default_policies`, `caps` (23 numeric caps), `code_index` stamp | 200, ETag, `max-age=300` | none | none | conditional GET supported |
| `GET /api/search/catalogue?place=country/XXX` (`app.py:771`) | query `place` (pattern `^country/\S+$`) | `CatalogueResponse`: `catalogue_version`, `counts`, `examples` (`catalogue/response.py`) | 200 with `Cache-Control: public, max-age=300` (`app.py:767-768,802-804`), no ETag | 503 `service_unavailable` when no catalogue build loaded (`app.py:763-790`); 400 `request_invalid` for a place the catalogue does not count (`app.py:796-800`) | none | none |

Platform headers on every response: `x-dfo-trace-id`, `x-dfo-commit`, `Server-Timing`, `Strict-Transport-Security` (`docs/reference.md:103-111` [D]). The SSE variant has no `Server-Timing`; `done.elapsed_ms` stands in (`README:73`).

Auth: none on Search routes other than the caller-identity gate on `response_options.skip_cache` (`app.py:234-243`, requires a vouched `user:` caller). Rate limits are enforced elsewhere (`dfo_platform/caller.py` names the caller). **Not verified** here.

#### 2.1.1 Routes "not in docs/reference.md"

None. All seven routes are in `docs/reference.md:15-23`. The undocumented surface is *behaviour on `resolve`*, not routes:

- Five private parser-replay headers on `POST /resolve` (`X-DFO-Parser-Replay`, `-Arm`, `-Replay-Key`, `-Cache`, `-Stream`, `parser_replay.py:26-30`). When any is present, the route may refuse with 403 (replay switch off, wrong revision, wrong key) or 422, accepts `raw_text` over SSE only (`app.py:488-495`), forces an uncached run and swaps the extraction model by "arm" (`flash-lite`, `ministral`, `mistral-small`, `parser_replay.py:32-39`). A grep of `docs/` for "replay" finds nothing, so the headers and the 403 status are in no public doc [V]. They are gated by a key and a deployment revision name (`parser_replay.py:60-62`).
- `X-Search-Degraded-Leg` (`app.py:202`) appears in no doc I read (README, reference, guides) [V by grep of those files].

#### 2.1.2 `studio_router.py` is not a route

It decides, from one extra LLM ("Jev") call run beside the first parse, whether a `raw_text` question should be sent to "Studio" (the conversational analyst, an external product). It is enabled per request by `RawTextInput.studio_routing` (`models/request.py:48`) and by `Settings.studio_router` (default `"on"`, `config.py:224`). Outputs: `Resolution`/`Declined.route: StudioRoute` (`models/response.py:637-656`) with `mode` `auto` (answer is `declined`/`requires_analysis`) or `offer` (normal answer plus a `route` SSE event, `events.py:192-218`) [V].

Cross-request side effect: a Jev call still running when the parse returns "routes nothing" for this request, runs on in the background and "leaves its verdict in the memo, keyed by the normalised query", so the *next* request with the same wording routes on it (`studio_router.py:1-13`) [V]. A response therefore depends on whether an earlier request already asked.

### 2.2 The `resolve` request (Q2)

`ResolveRequest` has 3 top-level members (`models/request.py:1408`): `schema_version` (must be integer 1, `Literal[1]`), `input`, `response_options`. The whole request model reaches 52 Pydantic models, 216 fields and 8 nesting levels (introspection) [V]. JSON Schema of the request: 103 KB, 60 `$defs`.

`input` is one of:

| `kind` | Model (line) | What it is for | Key members |
| --- | --- | --- | --- |
| `raw_text` | `RawTextInput` (41) | A natural-language question | `query`, `studio_routing` |
| `parsed` | `ParsedInput` (557) | The caller has already split the question into parts (for the SDK, MCP, `no_data.options[].data_query`) | `parts[]` of `ParsedPart` (374: `variable_text`, `entities[]`, `time_text`, `unit_text`, `sources[]`, `source_code`, `operations[]`, `open_roles`, `separate`, plus deprecated `source_text` and `provenance`), `raw_query`, `user_message`, `carried_entries` |
| `dataset_resubmit` | `DatasetResubmitInput` (1263) | Stateless "edit one part, repost all": the client posts one entry per prior response part | `entries[]`, a union of 4 entry kinds: `identity` (`ResubmitIdentityEntry`, 797, 12 fields), `candidates` (976), `placeholder` (1051, 15 fields), `parsed` (1231); `raw_query` |

`response_options` (`ResolveOptions`, 1331): `include_observations` (per-spec data fetch, off), `include_option_coverage` (probe every option, off), `include_skills` (match skills index, off), `skip_cache` (API-key callers only). `max_candidates` and `include_sentence` are *refused* if posted (README:83; CONF C19, C117): the candidate cap is a server setting.

Caps a client must know: query 2,000 chars (`query_too_long` 422), 6 parts (32 when every part names a `source_code`), 96 distinct entities, up to 6 candidates per part, 8 operations per part (README:22, 91; `capabilities.py` `CapabilityCaps`). A raw-text query with more than `max_variables` (6) variables is *clamped with a warning* (`variables_clamped`) while a parsed request over `max_parts` is *refused* (`capabilities.py` `max_parts` description) [V]. Two different behaviours for the same limit.

### 2.3 The `resolve` response (Q2)

Top-level is a three-way union on `kind` (`models/response.py:727-872`):

| `kind` | Model | Members | When |
| --- | --- | --- | --- |
| `resolution` | `Resolution` (9 fields) | `schema_version`, `query_echo`, `diagnostics`, `route`, `kind`, `parts[]`, `rendered_sentence`, `sentence_plan`, `skills`, plus a **computed** `status` (`definite`, `candidates`, `no_data`, `unsupported`, or `mixed`, `response.py:823-832`) | Question names a measure |
| `catalogue` | `CatalogueAnswer` (6) | envelope plus `scope{place, sources[]}` | "What data do you have?"; also a question naming sources alone (`docs/guide/resolve-a-question.md:90`) |
| `declined` | `DeclinedAnswer` (7) | envelope plus `reason` (`out_of_scope`, `requires_analysis`) and `scope` | Out of scope, or router `auto` |

Size and depth, measured over all three `kind` models (introspection) [V]:

- 159 Pydantic models and 788 fields reachable from `ResolveResponse`.
- Longest nesting path is 12 levels: `Resolution > CandidatesPart > CandidateSet > Spec > ResolvedSpec > PartScope > CompiledScope > Component > BaseIdentity > IdentityFacetValueRequest > IdentityUnitRequest > IdentityCurrencyRole`.
- Published JSON Schema (`GET /json-schema` response branch) is 389 KB with 169 `$defs`, of which about 264,000 characters are prose `description` text (the schema doubles as the prose reference). `capability_version` hashes the schema with the prose stripped (`config.py:694-712`).
- The wire-model package is 10,413 lines (`models/`). `render/` (6,447 lines), `scope/` (about 7,000 lines) and `heading/` support what the wire carries.
- Biggest models: `ResolvedSpec` 39 public fields (plus 16 private attributes, `models/spec.py:1115` onward), `DefinitePart` 18, `NoData` 17, `CandidatesPart` 17, `NoDataPart` 16, `UnsupportedPart` 15, `Shape` 14, `ResolvedFacet` 13, `SentenceToken` 12.

`parts[]` is a union on `status` (`response.py:604-607`). All variants share `_PartBase` (`response.py:214-430`, 13 fields): `variable_text`, `separate`, `warnings`, `timing_ms`, `rendered_sentence`, `sentence_plan`, `restatement`, `entity_refs`, `operations`, `departures`, `assumptions`, `origin`, `entry`. Then:

| `status` | Adds | Key payload |
| --- | --- | --- |
| `definite` (`DefinitePart`, 433) | `spec`, `asked`, `sources`, `excluded_sources` | `Spec{spec_id, definition{schema_version, spec_id, identity}, resolved}` |
| `candidates` (`CandidatesPart`, 498) | `candidates` (`CandidateSet`: `ordering`, `max_candidates`, `specs[]`, `truncated`), `reading_assumptions`, `reading_entries` | 2..N full `Spec`s |
| `no_data` (`NoDataPart`, 536) | `no_data` (`NoData`, 17 fields), `sources` | reason, message, flagged/alternate `Spec`s, ambiguity lists, ready-made request `options` |
| `unsupported` (`UnsupportedPart`, 597) | `unsupported` (`code`, `pointer`, `detail`, `cause`, `definition`) | no `spec_id` |

#### 2.3.1 `ResolvedSpec`, member by member (the largest block)

`ResolvedSpec` (`models/spec.py:674`) is documented as "the engine's report of what it did with the ask ... Never hashed" (`spec.py:1454-1490` `Spec.resolved` description). I classify its 39 public members by audience. The classification is mine; the docstrings do not say it [I]:

| Audience | Members | Count |
| --- | --- | --- |
| Machine: structure and identity of the answer | `shape`, `slots`, `inapplicable_slots`, `unresolved_slots`, `stat_vars`, `entities`, `entity_groups`, `facets`, `scope`, `scope_choices`, `measure_axis_values`, `measure_label_axes` | 12 |
| Human text | `rendered_sentence`, `sentence_plan`, `measure_label`, `concept_label`, `published_tables` | 5 |
| Data summary and preview | `coverage` (3-way union exact/breadth/bare), `headline`, `years_with_data`, `download`, `coverage_stamp`, `observations` | 6 |
| Editing affordances and alternatives (a client UI "open the editor" surface) | `slot_options`, `entity_options`, `facet_options`, `alternative_measures`, `related_group`, `related_measures`, `equivalent_readings` (full nested `Spec`s), `open_axis_facts`, `role_axis_facts`, `unit_conversion`, `price_bases`, `available_at_place`, `skills` | 13 |
| Diagnostics | `trace` (`ResolutionTrace`, 9 fields), `confidence`, `basis` | 3 |

Part-level and response-level groupings:

- **Human-facing:** `rendered_sentence`, `sentence_plan` (token list for rendering and editing), `departures[].text`, `assumptions[].text`, `no_data.message`, `measure_label`, `concept_label`, `PartSource.label`.
- **Machine-facing:** `spec_id`, `definition`, `restatement`, `entry`, `reading_entries`, `origin`, `asked`, `excluded_sources`, `sources[].request`, `no_data.options[].data_query`, `entity_refs`, `coverage_stamp`, `schema_version`.
- **Diagnostics:** `diagnostics{engine_build, trace_id, warnings, timing_ms, llm_usage, timed_out}`, part `timing_ms`, `warnings`, `resolved.trace`, `resolved.confidence`, `resolved.basis`.

#### 2.3.2 Members that exist because a specific client needed them

The docstrings and the SDK confirm a client-shaped design [V unless marked]:

- `restatement`, `entry`, `reading_entries`, `origin`, `asked`, `excluded_sources`, `PartSource.request`, `NoDataOption.data_query`, `placeholder` entries and `ResubmitPlaceholderEntry.form`: Search is stateless ("there is no spec registry", README:263), so every state the next edit needs rides on the wire. The first consumer is the SDK: `developmentfinanceobservatory/sdk/python/src/dfo/_search/answer.py:1-50` describes the exact loop ("posts the ready entry its part's `reading_entries` holds ... unchanged", "any other part that carries an `entry` posts it unchanged").
- `PlaceOptionsEvent` exists "to let a client open the 'Select place' popover ... with zero network round trip" (`events.py:372-374`).
- `StepEvent` "Powers 'N of M complete'" (`events.py:171`).
- `Departure.closest_match` "a client draws a muted 'Closest match:' lead" (`Departure.code` description) and `departures[].binding_ref` ("the identity binding whose edit clears this departure").
- `StatedScope` route exists for the Studio harness: `ai/services/harness/src/harness/pipeline/stated_scope.py:3` calls it ("Search's reader (`POST /api/search/stated-scope`")). The README says "A client confirms which provider options a text states" (`app.py:709-712`).
- `late_departures` and `PartSources` patch lists exist because streamed answers ship before observations are read (`events.py:305-321`, `497-567`).
- `StudioRoute`, `route` event: for the Studio client (`response.py:637`).
- `include_skills`/`skills`: for the MCP/Studio skill loader (`response.py:610-626`, `Resolution.skills`).

### 2.4 Outcome model (Q3)

A client cannot read one field. The signals, in the order a client must apply them:

| # | Signal | Values | Where | Notes |
| --- | --- | --- | --- | --- |
| 1 | HTTP status | 200, 4xx, 5xx | route | Every semantic outcome (`no_data`, `unsupported`, `declined`, partial) is 200 (`docs/guide/resolve-a-question.md:108`). Over SSE the HTTP status is always 200; failure is a terminal `error` event (`app.py:347-353`). Refusals raised *before* the stream starts (validation, `skip_cache`, `query_too_long`) return a normal 4xx even with `Accept: text/event-stream` (`app.py:498-525` precede `StreamingResponse` at `584`) [V] |
| 2 | `kind` | `resolution`, `catalogue`, `declined` | body | `status` exists only when `kind == resolution` |
| 3 | `Resolution.status` | `definite`, `candidates`, `no_data`, `unsupported`, `mixed` | computed field (`response.py:823-832`) | `mixed` is not in `StatusLiteral` (`vocab.py:24`); a part can never carry it |
| 4 | `part.status` | the four | each part | Each part is a complete outcome |
| 5 | `no_data.reason` | 22 codes (`vocab.py:86-109`) | `NoData` | Plus `category` (`unresolved`/`absent`, derived), `cause`, `gate` (3 codes), `flagged_match`, `alternate_match`, `elected_count`. Resolution order is a constant (`vocab.py:254`) "documents the contract sequence; it is not the enforcement mechanism" (`vocab.py:267-270`) |
| 6 | `unsupported.code` | open string from the platform registry (`response.py:570`) | `Unsupported` | A second kind of "refusal inside a 200" beside `no_data`; the split is "valid and understood but not supported" vs "could not read" |
| 7 | `warnings[]` | 66 codes, severity `info`/`warn`/`degraded` | response (`diagnostics.warnings`) and each part | `Warning.params` is an untyped dict whose keys depend on `code`, documented in one 2,000-character prose block (`models/envelope.py:33-112`) |
| 8 | `departures[]` | 20 codes (`vocab.py:115-138`) | part | "Every way this part's answer differs from what its request asked" |
| 9 | `assumptions[]` | 4 kinds (`vocab.py:223`) | part | "Every value the engine filled that the request did not ask for" |
| 10 | `asked.warnings[]` | 3 codes (`asked.py:64-66`) | definite part | A second, replayable copy of selected warnings, kept so a stateless rebuild can restate them (`asked.py:127-141`) |
| 11 | `scope_choices` option `status` | `available`/`partial`/`unavailable` + 13 reason codes (`vocab.py:165-180`) | `resolved.scope_choices` | |
| 12 | `PartSource.status` + `reason` | `offered`/`greyed` + 8 codes (`vocab.py` `SourceGreyReason`) | `sources[]` | |
| 13 | `coverage` kind and `evidence`; `observations.omitted.reason` | exact/breadth/bare; 11 omission codes (`vocab.py:227`) | spec | Omission reason "equals warning code" for every one (`vocab.py:240-248`) |
| 14 | `confidence`, `candidates.basis`, `facets[].basis` | three different 3-to-5 value enums with the same field name `basis` on `ResolvedSpec`, `ResolvedFacet`, and a scope axis `measure_basis` | spec | |
| 15 | `diagnostics.timed_out` | bool/null | body | True when the soft deadline (45 s) cut legs; those legs are backfilled as `no_data`/`timed_out` (`fanout.py:1325-1395`). On SSE the `response` event leaves it null, `done.timed_out` is authoritative (`models/envelope.py` `timed_out` description) |
| 16 | Degraded leg | `X-Search-Degraded-Leg: 1` header | buffered only | `DoneEvent.degraded_leg` is `exclude=True`, "Never serialised" (`events.py:532-539`). An SSE client gets no signal; a JSON client must read a header, not the body |
| 17 | 504 `timeout` | hard cap (47 s; 92 s for a resubmit, `core.py:454-468`) | HTTP or SSE `error` event | A third timeout: soft timeout is 200 + `timed_out`, per-part timeout is `no_data`/`timed_out`, hard timeout is 504 |

Verdict (Q3): it is **several overlapping signals**, not one state machine.

- "Partial" has no first-class representation. A client infers it from `status == mixed`, `diagnostics.timed_out`, a `timed_out` no_data part, `candidates.truncated`, `departures`, `degraded` severity warnings, or a header, depending on the cause.
- `no_data.reason` mixes three things under one enum: "request could not be read" (`unresolved`), "read fine, nothing there" (`absent`), and a transport event (`timed_out`, `vocab.py:108`, treated as `unresolved` at `vocab.py:316`).
- Several codes live in both the HTTP problem registry and `NoDataReason`: `facet_not_available`, `role_incompatible`, `role_signature_incompatible`, `rate_coverage_gap`, `unit_not_resolved`-adjacent codes (`codes.py:115-135`, `vocab.py:86-109`). The same failure is a 200 part on `raw_text` and a 4xx problem on other doors (CONF C139: "a resolution outcome ... is a 200 part"; "a malformed entry fails the whole request 4xx").
- Silent degradation exists on top of all this: a read that "runs out its budget" is noted as `cut` and "leaves `degraded` and so everything the user sees unchanged: no warning, no degraded leg, no incomplete trailing event" (`degraded_reads.py:32-38`) [V]. The only effect is that no cache stores the result.

Closed vocabularies a client may meet: 22 no_data reasons, 22 platform+22 Search refusal codes (44 total, `codes.py` merged catalogue, introspection), 66 warning codes, 20 departure codes, 13 scope reason codes, 11 omission codes, 8 grey reasons, 4 assumption kinds, 3 candidate-gate codes, 5 candidate-basis values.

### 2.5 SSE variant (Q4)

One code path produces both transports: `resolve` (`app.py:483`) builds the same `pipeline_deps` and calls `resolve_events` (`core.py:481`), an async generator of typed `Event`s (`events.py:582-598`). The SSE branch wraps it in `_event_source` (`app.py:310-392`) which serialises each event as `event: <kind>\ndata: <json>\n\n` (`events.py:641-646`). The buffered branch calls `resolve_async` (`core.py:1034-1096`), which drains the same generator, keeps the one `ResponseEvent` and copies `done.timed_out` into `diagnostics` [V].

Event kinds (14, discriminator `kind`) and when they fire:

| Event | Fires | Keyed by |
| --- | --- | --- |
| `step` | extract (request level, `variable_index` null), then per part `recall`, `shape`, `bind`, `materialise`, `answer` (`vocab.py:71`; `raw_text.py:2657`, `envelope.py:49`). `ran` is always True (grep: no `ran=False`) | `variable_index` |
| `route` | `raw_text` + `studio_routing`, after extract, before `interpretation`, mode `offer` only; `auto` rides the response (`events.py:192-218`) | none |
| `interpretation` | once after extract (raw_text, `raw_text.py:2749`) or at the start of parsed (`parsed.py:701`); none on `dataset_resubmit` (`events.py:62-75`) | none |
| `frame` | per part after recall, raw_text and parsed only; held back for source-only questions (`events.py:78-102`, `HeldEvents` 603-638) | `variable_index` |
| `shape` | per part "while bind runs", `provisional: true`, "best-effort projection" (`events.py:105-144`) | `variable_index` |
| `sentence` | per part, ahead of `response`; one more early one "right after bind" naming only the measure (README:207); none from cache hits (`events.py:147-167`) | `variable_index` |
| `response` | exactly once; full `ResolveResponse` "byte-identical to the buffered JSON body" (`events.py:222`) | none |
| `slot_options`, `entity_options`, `facet_options`, `place_options` | after `response`, only when SSE and `include_option_coverage` (`events.py:229-423`) | `spec_id` (not `variable_index`) |
| `observations` | after `response`, one per definite part when `include_observations` (`events.py:426-487`) | `spec_id` |
| `done` | terminal on success and soft timeout: `elapsed_ms`, `timed_out`, `trace_id`, `telemetry{llm_usage}`, late `warnings`, `late_departures` (`events.py:525-567`) | none |
| `error` | terminal on failure, "route-synthesized only", a `ProblemDetails` plus `kind` (`events.py:570-579`; `app.py:347-353`) | none |

Ordering (from `core.py`, `raw_text.py`, `sentence_events.py:231`, `app.py:366-392`) [V for the order of calls, I for interleaving of per-part events across parts]: `step(extract)` > optional `route` > `interpretation` > per part (`step(recall)`, `frame`, `shape`, `step(shape)`, `step(bind)`, early `sentence`, `step(materialise)`, `sentence`, `step(answer)`), parts interleaved > `response` > trailing events > `done`. A `: ping` comment is sent every 10 s (`app.py:372-375`). `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no` (`app.py:574-581`).

Differences between the SSE `response` event and the buffered body (the "byte-identical" docstring is not true as the README and models say) [V]:

- With `include_observations`, SSE's `response` has `observations` null and `coverage.evidence = facet_metadata`; values arrive in `observations` events, plus a `headline` restatement the client must splice in (`events.py:462-471`; README:81).
- With `include_option_coverage`, `slot_options`/`entity_options`/`facet_options` are empty in `response` and arrive as trailing events; `facet_options` carries `sources[]` that "replaces" each definite part's `sources` and the response parts carry no `same_series` rows (`events.py:347-355`).
- `departures` of streamed definite parts are replaced by `done.late_departures` (`events.py:497-517`, 555-567).
- `diagnostics.timed_out` is null on the SSE response (see 2.4 row 15), and `done.warnings` is "never present in `response`'s own diagnostics.warnings" (`events.py:544-548`).
- Null handling: SSE serialisation uses `context={"surface": "sse"}` to keep meaningful `coverage=null` where buffered JSON omits it (`events.py:643-645`).
- Buffered output is `model_dump(mode="json", exclude_none=True)` (`app.py:612`).

Conclusion: transport parity is "same generator, different assembly". A client that wants an SSE answer equal to the buffered answer must implement patch logic for five trailing event types. The guide describes the stream as "a `response` event, one `observations` event ..., and a terminal `done` event" (`docs/guide/resolve-a-question.md:134`) and omits 11 of 14 kinds [V].

Each door emits its own terminal `DoneEvent` (constructed at `raw_text.py:2418`, `parsed.py:800`, `multi.py:138`, `dataset_resubmit.py:1216`, `envelope.py:231`), so "one path" holds for the transport, not for the pipelines behind the three doors.

### 2.6 Vocabulary a client must learn (Q5)

Definitions from code; conflicts flagged **[C]**, internal terms on the wire flagged **[L]**.

| Term | Definition (code) | Conflicts and leaks |
| --- | --- | --- |
| **spec** / `Spec` | `{spec_id, definition, resolved}` (`spec.py:1454`): "the unit of meaning: one named region of the graph" | "spec" also names the Spec Kit package (`dfo_spec_kit`), the `spec1` identity domain separator (`BaseIdentity.identity_version`), and `SpecDefinition` |
| **spec_id** | `spec_` + 32 hex of SHA-256 over the canonical identity (`engine/spec_id.py:1-60`, 37 chars) | **[C]** hashed state includes graph release state via the code index: "Identity hashes graph state", CONF C73 is the only `divergent` clause: "the same query can mint different spec_ids across graph vintages" (`CONF:178`) |
| **identity** / `BaseIdentity` | hashed core: `identity_version`, `shape`, `slots` (what/how only), `entities`, `requested_window`, `facets`, `open_roles` (`identity.py`) | a "definition" is the identity plus `spec_id`; Datasets types it as `dict[str, Any]` (`datasets_api/models.py:46`) |
| **door** | the input kind: `raw_text`, `parsed`, `dataset_resubmit` (`vocab.py:69`, `config.py:89`) | **[C]** `capabilities.doors` also lists `options` and `stated_scope`, which are routes (`capabilities.py:262-266`); "front door" also names the UN System Data Commons entry (`PlaceOptionsEvent`, `Departure` docs). `door_not_implemented` is unreachable (set is empty, `config.py:94`) |
| **part** | one answer per variable asked, in query order | **[C]** synonyms: "variable" (`variable_text`, `variable_index`, `max_variables`, `variables_clamped`), "leg" (fan-out unit), "region" (`RegionResult`, `region/` package), "reading" |
| **status** | part outcome (4 values); resolution adds `mixed` | **[C]** `status` also on `PartSource` (`offered`/`greyed`), scope option (`available`...), `StepEvent`, placeholder entry (`status` field) |
| **candidates** / **reading** | 2..N competing specs; "reading" = one interpretation | **[C]** `reading` also: `AskedReading`, `StatedScopeReading`, `equivalent_readings` (different meaning: same indicator on other StatVars), "a reading" in README prose for any elected shape |
| **recipe** | a currency-conversion recipe, `capabilities.recipe_classes`, `ConversionRecipe.recipe_id`, `recipe_not_declared` (`models/observations.py:146-155`, `config.py:104`) | unrelated to cooking; collides with generic "recipe" for pipeline |
| **role** | flow side of a StatVar: `origin`, `destination`, `observationAbout` (`EntityRoleKey`, `vocab.py`) | **[C]** also `RoleAxis` (2 values), `role_text` free words (creditor, donor, recipient, debtor...), `open_roles`, `role-bearing` (a family declaring a flow), `role_axis_facts`, role *class* election |
| **origin** | | **[C]** four meanings: `PartOrigin` ("the first answer this part was switched from", `response.py:377`), the flow role `origin` (provider), the Data Commons origin `dfo`/`base`/`un_system` (`DataCommonsId`, "origin catalogue"), and `TextOrigin` (character offsets of stated scope, `StatedScopeEntry.origin`) |
| **facet** | a (provenance, measurementMethod, unit) combination of observations (`FacetAxis`, `ResolvedFacet`, 13 fields) | **[C]** "facet" is also the graph's observation facet, the "facet index", and `facet_not_available` (nothing under the requested facet) |
| **provenance / source / dataset / publisher / table** | provenance = import dcid; "source" = slot axis `source`, `SourceMention`, `PartSource`, `ScopeSource`, `SourceRef`; "dataset" = a code-index declared dataset such as DAC2a; "publisher"; "table" | **[C]** "dataset" in Search is a *catalogue table*; in Datasets API a "dataset" is a materialised, versioned file set. `dataset_resubmit` names the Search door "dataset" though Search returns no dataset. "source" is five different wire objects |
| **axis** | `Axis` what/how/where/when/source (slot axes); `FacetAxis`; `RoleAxis`; `OperationAxis`; `ScopeAxis` (sector/region/measure_basis/provider/donor/recipient); `measure_label_axes` | **[C]** six enums named "...Axis" with different members |
| **scope** | many | **[C]** `AnswerScope` (catalogue/declined: place + sources), `ResolvedSpec.scope` (defaulted member set), `scope_choices`/`PartScope` (sector, region, measure basis, provider), `provider scope`, `source scope`, Datasets `Scope` (title collision fixed with `title="AnswerScope"`, `response.py:684,704`), `scope_window.py` (year window rule) |
| **entry** | | **[C]** `entry_path` (door), `entry` (resubmit entry on a part), `entry_kind`, `entries` (resubmit list), scope `Entry`/`carried_entries`, `EntryParams`, `entry/` package |
| **options** | | **[C]** `response_options`, `/options` route, `OptionsFor`, `slot_options`, `entity_options`, `facet_options`, `place_options`, `NoData.options`, `include_option_coverage` |
| **basis** | | **[C]** `ResolvedSpec.basis` (candidate gate), `ResolvedFacet.basis`/`request_basis`, scope axis `measure_basis` |
| **confirmation sentence** | `rendered_sentence` = heading + byline, with a `sentence_plan` of `SentenceToken`s (12 fields) tying text to bindings (`spec.py:855+`, `render/`) | **[C]** also called "heading" and "headline": `Headline` (`resolved.headline`) is a latest-year count object, not the heading |
| **shape** | the structural family (`Shape`, 14 fields, `shape_id`) | **[C]** `BaseIdentity.shape`, the `shape` SSE event, the `shape` pipeline stage, "five-tuple" (population type, measured property, stat type, qualifier, denominator), `IdentityShapePin` |
| **slot** | a bound axis (`Slot`, `SlotKey`, `SlotOption`) | `slot_keys`, `slot_options`, `inapplicable_slots` |
| **StatVar** | a Data Commons statistical variable | **[L]** leaks into `stat_vars`, `source_codes`, `RelatedMeasure.stat_var`, `ParsedEntity.dcid`, "StatVar" throughout descriptions |
| **dcid / ref** | graph node id; `GraphRef{ref,label}` where `ref` holds a dcid (`README:48`) | **[L]** `dcid` in requests, `ref` in responses |
| **departure** | a difference between answer and request (20 codes) | |
| **assumption** | a value the engine filled (4 kinds) | |
| **gate** | `NoData.gate`, 3 codes also in the refusal registry | **[L]** a pipeline term |
| **mint** | `spec_id` hashing (`spec_id.py`), `mint_sources`, "the Datasets mint" | **[C]** same verb for Search id creation, the `sources.mint` module, and Datasets materialisation |
| **open role / open axis** | a flow role asked member by member | |
| **separate** | part asked "to be compared with" others, never folds | |
| **folded** | a later part with the same five-tuple shares an earlier part's `spec_id` and carries `binding_folded`; clients "never dedupe parts by `spec_id`" (`response.py:439-446`) | |
| **frame** | `Frame` plus `FrameEvent` | **[L]** pipeline term. Also "frame data" in the Presentation API |
| **UN pass / UN leg / pool / front door / origin catalogue** | UN System Data Commons second pass (README:18-24) | **[L]** reaches the wire through `data_commons`, `un_system_unavailable`, `DataCommonsId` |
| **Jev / Studio / Gemini / binder / resolvekit / materialise / code index / coverage snapshot** | internal components | **[L]** Jev tokens appear in `llm_usage` keys (`jev_input_tokens`, `decision_input_tokens`, `Diagnostics.llm_usage` description); `Studio` in `route`; `jev_bind` in timing steps (README:206) |
| **pipeline step names** | `extract, recall, shape, bind, materialise, answer` (`vocab.py:71`) | README names `Extract -> Recall -> Shape -> Bind -> Materialise -> Ground -> Spec` and says "six sequential stages" while listing seven names (`README:5-16`). Code `answer` equals README `Ground` [V]. `by_step` also contains non-stage keys: `coverage`, `cache_lookup`, `jev_bind`, `phase_<name>`, `ground_*`, `shape_*` (README:205-206) |

### 2.7 What Search hands to Datasets, and the hop (Q6)

What is handed over [V]:

- `spec.spec_id` and `spec.definition` (`{schema_version, spec_id, identity}`, `models/definition.py:14-49`). Datasets' `SpecIdInput` is `{kind:"spec_id", spec_id, definition?, scope?}` (`datasets_api/mint_models.py:636-657`) with `definition: CanonicalDefinition` (`datasets_api/models.py:28-47`) whose `identity` is an untyped `dict[str, Any]` "shaped as `search.models.identity.BaseIdentity` and published at `GET /api/search/json-schema`". The definition is "required only when the registry does not already hold `spec_id`" (`mint_models.py:636-641`).
- The client makes the hop by copying `.parts[i].spec.spec_id` and `.parts[i].spec.definition` into `POST /api/datasets` (`docs/guide/get-a-dataset.md:21-46`). There is no link, no Search-issued token, no `Location`, no HATEOAS affordance in the response. A candidate part must first be promoted (`reading_entries[spec_id]` posted back to `resolve`) before a definite spec exists to hop with (README:263).
- Facts Search predicts about the mint so a client can judge the hop: `resolved.download` (`rows`, `rows_exact`, `series`, `window`, `licence`, `spec.py:515`), `stat_vars.served_count` and `shape.member_digest` ("what a Datasets mint of this Spec's definition resolves", `spec.py` field descriptions), `slots[].summable`, `stat_vars.sums_components`/`splices_components` (for Datasets `groupby`), `unit_conversion` (for Datasets unit requests), `coverage_stamp`. These are Search making claims about another surface's behaviour; they can drift from what the mint does [I].
- Code coupling in the other direction: Datasets imports Search code in four places: `search.scope_window` (`WindowTooLong`, `role_read_years`), `search.role_kinds` (`check_role_kinds`, `graph_types`), `search.observations` (preview assembly), `search.models` (`TimeWindow`, `SpecObservations`) (`datasets_api/kinds/spec_id.py`, `doors/definition.py`, `doors/mint_inventory.py`, `doors/observations.py`) [V by grep]. Those four top-level Search modules are therefore a shared library, not Search-private.
- Both surfaces hash and validate identity through the shared `dfo_spec_kit` package (`spec_id.py:1-5`), and Datasets keeps its own `_require_schema_version_int` copy "to keep the Search and Datasets API surfaces independent" (`datasets_api/models.py:20-26`).

### 2.8 What makes a response depend on more than the request (Q7)

The response cache (README:267-275, `engine/response_cache*.py`, 2,343 lines) has two layers plus a per-part memo:

- Layer 1 key: normalised query (NFKC, whitespace collapse, case kept, `response_cache_keys.py:92-98`). Layer 2 key: the extraction output (`raw_text`) or the input less `user_message` (`parsed`). Part memo `m_` key: whole `ResubmitIdentityPayload`. Prefixes `l1_`, `l2_`, `m_` (`response_cache_keys.py:1-10`).
- Shared scope document (`scope_document`, `response_cache_keys.py:120-160`): schema version, defaulted options, effective `max_candidates`, `seam_default`, `qualifier_coverage`, `stated_word_bar`, build commit, binder, model, engine model, decision model, LLM seed, **UTC day**, graph generation, coverage stamp, conversion-catalogue revision, origin-catalogue build, `un_system_enabled`, bundle flag, studio routing.
- Not cached: answers with an unstorable warning (13 codes, `response_cache_keys.py:62-77`), a lost or cut read, a UN leg failure, unsettled scope, a pair of LLM samples that disagree for layer 1 (README:267). `skip_cache` bypasses all of it and the LLM memo and extraction store.
- Cache hit visible to client: `diagnostics.timing_ms.by_step.cache_lookup` appears when a lookup ran (`core.py:1000-1003`), otherwise nothing; `cache` outcome is only in the server log line (`core.py:264-435`, README:267) [I for the client-visibility claim].

Other inputs to a response besides the request body:

1. **Time**: UTC day in the key; "latest", "last five years", "this year" resolve against the current date (`StatedScopeReading.named_years`, README:200 `SEARCH_TRAILING_STALE_YEARS`).
2. **Graph release, coverage artifact, code index, origin catalogue, conversion catalogue and skills index**: each is bound per request (`core.py:580-589`, `app.py:1257`); a reload changes answers without a deploy. `spec_id` itself depends on the code index (CONF C73 divergent).
3. **LLM behaviour**: extraction, bind and exclusion reads use Gemini (and "Jev" for some routes); reproducibility "only under a pinned `SEARCH_LLM_SEED` or a pre-3.5-generation Gemini model" (CONF C47 partial). Binder choice (`SEARCH_BINDER` gemini/jev/shadow) and `SEARCH_JEV_TRAFFIC_PCT` pick the model per query by hash (README:309-312, `config.py:148`).
4. **Latency and timing**: soft deadline 45 s and hard 47 s (`config.py:348,355`); UN-pass merge waits `SEARCH_UN_FIRST_PASS_WAIT_S` and "a part with a stronger shape never takes the UN pool on its pass, however soon the leg finishes" (README:20); reads that run out their budget are silently cut (`degraded_reads.py:32-38`); second-sample settle bound (`SEARCH_LLM_SECOND_SAMPLE_SETTLE_S`, README:267).
5. **Earlier requests**: Studio router verdict memo (`studio_router.py:1-13`), LLM memo, extraction store, part memo, options caches, the graph, SDMX and rate-table client caches that `skip_cache` still shares (README:83).
6. **Caller identity**: only `skip_cache` (`app.py:234-243`); also headers for parser replay.
7. **Transport**: `Accept` selects SSE, which changes where fields arrive (2.5).
8. **Server configuration**: 102 `SearchSettings` fields (introspection); `max_candidates`, `seam_default`, caps and `unit_default_currency` change answers without changing the build commit ("The cap, the place default, the coverage mode and its bar can change answers without changing the build commit", `response_cache_keys.py:140-143`). `capability_version` hashes the wire schema and these caps (`config.py:694-712`) but not all settings.
9. **Warm-up state**: skills index "builds after the service starts serving"; a request asking for skills waits up to half the soft deadline and then answers with `skills_index_unavailable` (`app.py:557-565`); `GET /catalogue` is 503 until a build loads (`app.py:763-790`).

## 3. Concepts and vocabulary

See 2.6 (vocabulary table). Additional leaks and observations:

- `Warning.code` is a "stable machine code from the platform registry" (`envelope.py:33`) yet 66 warning codes are defined in `engine/codes.py` and no problem `type` URI exists for them: "Warning codes remain Search-specific because they have no problem `type` URI" (`codes.py:36`). `GET /codes/{code}` therefore does not describe them [I].
- Three warning codes are registered and "no stage emits" them (`redundant_binding_dropped`, `near_neighbor_ambiguous`, `near_neighbor_pool_widened`, `codes.py` comment), one more (`part_restated`) likewise [V].
- `provider_ambiguous` and `resolution_ambiguous` are "contract-reserved" refusal codes with no raise site (`codes.py:13-17`, CONF C112).
- Domain axes of ODA appear in the generic contract: `ScopeAxis` (`sector`, `region`, `measure_basis`, `provider`, `donor`, `recipient`), `role_text` words (`creditor`, `donor`, `recipient`, `debtor`), party kinds (`party`/`total`/`residual`) and classes (`official`/`private`/`residual`), "multilateral", "imputed", DAC1/DAC2a/CRS names in descriptions. `EntityOptionsEvent` says "Dev-finance only in v1" (`events.py:269`).

## 4. Internal structure at the level of stages

### 4.1 Stages (Q: path of a request)

Code names (`models/vocab.py:71`): `extract`, `recall`, `shape`, `bind`, `materialise`, `answer`. The README lists `Extract, Recall, Shape, Bind, Materialise, Ground, Spec` (README:7-16). I map them as: Ground = `answer` (which assembles `Spec`, computes `spec_id`).

Request flow, buffered or SSE [V]:

1. `app.py:483 resolve`: parser-replay gate (488-495), door gate (498-505), query length (507-516), `skip_cache` gate (518-525), `generation.refresh_if_stale` (527-530), build deps; uncached mode drops response cache and part memo (535-551), `request_budget` (556) gives soft 45 s, hard 47 s (92 s for resubmit, `core.py:454-468`); optional skills-index wait (560-565); SSE vs JSON branch (574 / 601).
2. `core.py:481 resolve_events`: bind one catalogue and one coverage snapshot (`core.py:580-589`), build `RequestScope`/concurrency, run `_resolve_pipeline_events` (733).
3. `core.py:733-1004`: derive flags, candidate cap, PAC default (`seam_default`), `today`, the request's binder (`configured_binder`, 824), `studio_routing` (828), `CacheScope` (837), `EntryParams` (859). Dispatch:
   - `dataset_resubmit` (875): `PartMemoScope` then `entry/dataset_resubmit.py handle`; no extract, no recall, posted dcids used (docstring 760-766).
   - `raw_text` (928): layer-1 lookup `scope.lookup_raw` (931); on hit replay events (936-955); else `entry/raw_text.py handle` (956).
   - `parsed` (973): `entry/parsed.py handle`; layer-2 lookup by input.
4. Per door, the stage functions live in the engine (`entry/`, `region/phase_intake.py`, `phase_rank_bind.py`, `phase_place_materialise.py`, `phase_answer.py`, `fanout.py`). Variables fan out concurrently as legs (`fanout.py:1318-1395`), each running recall > shape > bind > materialise > answer; legs not done by the soft deadline are backfilled as `no_data` `timed_out`.
5. `conjoin.py`/`envelope.py:196`: `make_response` folds same-shape parts, composes the envelope sentence (`compose_envelope_sentence`) and builds `Resolution`.
6. Trailing enrichment (observations, slot/entity/facet/place options) streams after `response`, `done` closes (`raw_text.py:2400-2430`, `multi.py:120-150`).
7. `resolve_line` writes one INFO log line per resolve (`core.py:165-435`); SSE writes it after the last frame leaves.

Early exits: a `raw_text` question that extract classifies `catalogue`, `out_of_scope` or `requires_analysis` and that names no measure returns straight after extract with no recall or bind (README:91). An empty query returns a `no_data`/`variable_not_resolved` `Resolution` with 200 (`core.py:1099-1138`, `_quick_no_data`).

### 4.2 Where wire concerns live

- `models/` (10,413 lines, 23 files): the wire. Biggest: `spec.py` 1,521, `request.py` 1,421, `response.py` 878, `identity.py` 638, `grammar.py` 614, `outcomes.py` 545, `observations.py` 543, `asked.py` 517. `models/__init__.py` re-exports about 600 names (650 lines). Descriptions are prose in the schema.
- `render/` (6,447 lines): English-only sentence building (`heading.py` 1,167, `no_data.py` 1,248, `departures.py` 853). The server emits `rendered_sentence`, `sentence_plan`, `Departure.text`, `NoData.message`, `Assumption.text` as English; there is no locale field [V by absence].
- `scope/` (about 7,000 lines): scope axis engine for ODA (`provider.py` 1,838, `composite.py` 1,196, `basis.py` 737), `models/scope.py` 398 wire lines.
- `catalogue/` (about 2,500 lines): an offline job (`python -m search.catalogue.job`, `catalogue/job.py:831`) builds a catalogue artefact, checks every example against the engine (`catalogue/check.py`), publishes to `SEARCH_CATALOGUE_URI`; `GET /catalogue` serves the loaded build; at most every 15 minutes (`app.py:767`). A separate `resolve` answer kind `catalogue` also answers "what data do you have?". Two ways to ask the same question [I].
- `heading/` (about 460 lines): pure facts for sentence phrasing; avoids importing `search.engine` so `render` can use it (`heading/__init__.py`).
- Top-level: `observations.py` 930 (preview caps/assembly, used by Datasets), `role_kinds.py` 227, `scope_window.py` 167, `__init__.py` 158 (re-exports).
- `engine/entry/` (6,085 lines): one module per door plus `multi.py`, `dataset_entries.py`, `placeholder_replay.py`.

### 4.3 Door handler sizes

`raw_text.py` 2,868 lines, `dataset_resubmit.py` 1,243, `parsed.py` 897. Terminal events and the cache protocol are repeated in each (`DoneEvent` built in five places).

## 5. Dependencies

- Platform: `dfo_platform` (problem details, headers, caller identity, health, static JSON with ETag, request deadline), `dfo_spec_kit` (identity hashing, units, code registry), `materialise` (preview and conversion), `dc_graph`, `dc_sdmx`, `code_index`, `graph_release`, `series_coverage`, `origin_catalogue`, `skills_index`, `entity_resolution`/`resolvekit`, `graph_generation`.
- External services: Data Commons graph (ours and UN System), SDMX endpoints, Gemini (default extraction and binders), Mistral (parser-replay arms only), "Jev" (typesafe_sdk; `TYPESAFE_API_KEY` required when `SEARCH_BINDER` sends calls to Jev, `app.py:1295-1301`), Langfuse tracing when `SEARCH_TRACE_ENABLED`, GCS for catalogue and eval runs.
- Config: 102 `SearchSettings` fields (`config.py`, introspected). README documents 50 `SEARCH_*` names in its table (README:301-364); 52 settings are not named there, among them client-visible ones (`max_variables`, `max_entities`, `region_max_members`, `unit_default_currency`, `seam_default`, `qualifier_coverage`, `stated_word_bar`) and the parser-replay settings [V by comparison script]. Default for `SEARCH_ENGINE_MODEL` is `gemini-3.5-flash-lite` in code (`config.py:141`) and `gemini-flash-lite-latest` in README (`README:308`).
- Feature flags: `SEARCH_BINDER`, `SEARCH_JEV_TRAFFIC_PCT`, `studio_router` (default on), `un_system_enabled`, `SEARCH_UN_ON_FIRST_MENU`, `seam_default` (PAC), `qualifier_coverage` log/refuse, `parser_replay_enabled`.
- Inbound: `dfo_apis.app` composes `search_surface`; Datasets imports four Search modules (2.7); SDK (`dfo`), `ai` harness (stated-scope, place options) and website call the HTTP API.

## 6. Patterns worth keeping

1. **One generator, two transports.** `resolve_events` is the only pipeline; JSON drains it (`core.py:1034-1096`) and SSE streams it (`app.py:310-392`). Keeps the pipelines from drifting. Cost: patch events, see P-6.
2. **Discriminated unions on `kind` and `status`** with `Literal` discriminators and `extra="forbid"` models (`StrictModel`, `models/base.py`), so clients can switch exhaustively (`response.py:604`, `869`).
3. **Content-addressed `spec_id`** with the definition riding in the response, so Datasets can verify and register (`SpecDefinition` docstring, `definition.py:14-49`). A resubmit needs no server state.
4. **RFC 9457 problem details with stable codes and a registry**, the same type serving SSE `error` events (`events.py:570-579`: "can never drift apart") and `trace_id` shared across header, body, `done` and problem bodies (`models/envelope.py` `trace_id`).
5. **Capability discovery** with a hashed `capability_version` that moves only when wire-relevant schema or caps change, with prose stripped (`config.py:694-712`), plus ETag/304 on `json-schema` and `capabilities` (`static_response.py`).
6. **Closed vocabularies for machine reasons next to prose for humans** (`NoDataReason` + `message`; `Departure.code` + `text`). Clients can branch on codes and still show text.
7. **Server-side confirmation sentence with a token plan** (`sentence_plan`, `SentenceToken.binding_ref`): the interpretation can be checked by a person and edited token by token.
8. **Resubmit round trip is exact and replayable**: "Posting every part's entry unchanged, in part order, reproduces the response's parts" (`response.py:411-415`), and the SDK implements it (`sdk/.../answer.py`).
9. **Truthful deadline model**: soft deadline returns partials, hard cap bounds all reads, heartbeat keeps SSE alive (`core.py:438-468`, `app.py:317-328`).
10. **Conformance matrix** of 250 clauses with `implemented`/`partial`/`divergent` status and named test files (`CONF`, 230 implemented, 17 partial, 1 divergent, 2 n/a by my count).
11. **Per-request pinned artefacts** (catalogue, coverage snapshot, release) so one answer is internally consistent (`core.py:580-589`).
12. **Refusing inputs that would let clients depend on server tunables**: `max_candidates` and `include_sentence` are refused, not ignored (README:83).

## 7. Problems observed

Format: ID, title. Evidence. Category. Hurts. Severity. Confidence.

**P-1. The response is not a contract a client can hold in its head: 788 fields, 159 models, 12 levels, 389 KB schema.** `ResolveResponse` introspection; `ResolvedSpec` 39 fields (`models/spec.py:674`); schema 389 KB with 264 KB of prose descriptions. Category: complexity. Hurts: every client author (SDK maintains parsing in `dfo/_core/parse.py`), tooling, LLM consumers (MCP). Severity: high. Confidence: verified.

**P-2. One endpoint, three doors, and a mutable "answer object" round-tripped as input.** `resolve` takes `raw_text`, `parsed` and `dataset_resubmit` (`request.py`), the last with four entry kinds and 15-field placeholder entries (`request.py:1051`). Server state is echoed through `entry`, `origin`, `asked`, `restatement`, `reading_entries`, `excluded_sources` (`response.py:377-425`). The README spends one paragraph (`README:263`) and about 30 conformance clauses (C13-C18, C134-C147) on it. Category: complexity, coupling. Hurts: clients (must treat large opaque blobs as an editing protocol), evolvability (every response field added to the echo is a compatibility promise). Severity: high. Confidence: verified.

**P-3. The outcome is several overlapping signals; "partial" is not a state.** Section 2.4: 17 signals. Concrete defects: `mixed` is a status of the resolution but not of a part (`response.py:830`, `vocab.py:24`); `timed_out` is a `no_data` reason (`vocab.py:108`), a diagnostics flag, a done flag and a 504; `degraded_leg` is never in the body (`events.py:532-539`) so SSE clients cannot see it; `unsupported` vs `no_data` boundary is documented by exception lists (`response.py:553-568`); the same registry codes are a part reason on some doors and an HTTP status on others (`codes.py:115-135`, CONF C139). Category: inconsistency. Hurts: every client; SDK needs `gaps`/`IncompleteAnswerError` logic. Severity: high. Confidence: verified.

**P-4. Silent degradation.** A read that exceeds its budget is "noted as cut ... no warning, no degraded leg, no incomplete trailing event" (`degraded_reads.py:32-38`). The only effect is no caching, so the same question can return different answers with no signal. Category: operability, inconsistency. Hurts: clients, evaluators, reproducibility. Severity: high. Confidence: verified (docstring).

**P-5. Non-deterministic and history-dependent responses.** LLM seed or model dependence (CONF C47, C73 `divergent`); Studio verdict memo makes the second request differ from the first (`studio_router.py:1-13`); UN merge depends on how quickly the UN leg returns (README:20); config tunables change answers without a build change (`response_cache_keys.py:140-143`). `spec_id` can change with the graph release (CONF C73, "Identity hashes graph state" gap). Category: inconsistency, evolvability. Hurts: citation and reproducibility, which is the stated purpose of `spec_id`. Severity: high. Confidence: verified (docs and code agree).

**P-6. SSE and JSON are not equal documents, despite the docstring.** `ResponseEvent` "byte-identical to the buffered JSON body" (`events.py:222`) vs five trailing event types that patch the response (`events.py:229-487`, `497-567`); null semantics differ between transports (`events.py:643-645`); `diagnostics.timed_out` null on SSE; `sources` rows replaced from `facet_options`. Guide documents 3 of 14 events (`docs/guide/resolve-a-question.md:134`). Category: inconsistency, naming. Hurts: SSE clients (website UI). Severity: medium. Confidence: verified.

**P-7. Server-rendered English prose and layout are part of the contract.** `render/` 6,447 lines producing `rendered_sentence`, `sentence_plan` (token model with `segment`, `part_index`, `states`, `binding_ref`), `Departure.text`, `Assumption.text`, `NoData.message`; no locale. Envelope sentence composition rules occupy a 1,000-word field description (`response.py:760-794`). Category: coupling, complexity. Hurts: clients wanting their own text, localisation, API stability (a wording change is a wire change). Severity: medium. Confidence: verified.

**P-8. Vocabulary collisions and internal terms on the wire.** Section 2.6: "origin" (4 meanings), "scope" (6), "entry" (5), "options" (7), "basis" (3), "dataset" (Search vs Datasets), "door" (inputs vs routes vs UN "front door"), "axis" (6 enums), "mint" (Search vs Datasets). Internal: `StatVar`, `dcid`, `frame`, `gate`, `leg`, `pool`, `jev_*` token keys (`Diagnostics.llm_usage` description), `shape_arcs`/`phase_*` timing keys in the public `by_step` (README:206). Category: naming. Hurts: new clients, docs, support. Severity: medium. Confidence: verified.

**P-9. The wire is ODA-specific while the model claims generality.** `ScopeAxis` values `sector, region, measure_basis, provider, donor, recipient` (`vocab.py` `ScopeAxis`); `role_text` words; `party_kind/party_class`; DAC1/DAC2a/CRS in field descriptions and `EntityOptionsEvent` "Dev-finance only in v1" (`events.py:269`). About 7,000 lines of `scope/` implement ODA conventions. Category: coupling. Hurts: any future non-ODA domain; the clean-slate redesign. Severity: medium. Confidence: verified.

**P-10. The wire models double as engine working state.** `ResolvedSpec` carries 16 private attributes (`_unserved_entities`, `_held_members`, `_continued`, `_group_totals`, `_sentence_facts`, ... `models/spec.py:1115` onward) copied through `stating_*` methods (`spec.py:1295`). `DoneEvent` and `ObservationsEvent` use `PrivateAttr` for server-only flags (`events.py:476`). Category: coupling. Hurts: maintainers; any model change risks hidden state. Severity: medium. Confidence: verified.

**P-11. Wire fields that are always empty, dead or contradictory.** `ResolvedEntity.confidence` "ships None on every entity today" (`models/entity.py:112-116`, CONF C56, C77); `StepEvent.ran` is never False; `SEARCH_UNIMPLEMENTED_DOORS` is an empty constant so `door_not_implemented` (501) and `doors[].live` can never differ (`config.py:94`, `capabilities.py:262`); `resolved.trace.conversion` "always absent" (CONF C93); `entity_type` absent on option items (CONF C91); four registered warning codes never emitted; two refusal codes with no raise site; deprecated `ParsedPart.source_text` and `provenance` on a ten-week-old API (`request.py:436-446`). Category: dead code. Hurts: clients (fields to ignore). Severity: low. Confidence: verified.

**P-12. Status-code inconsistencies on `resolve`.** Parser-replay misuse raises `EngineInputError(..., status=422)` with no code, so the body code is `request_invalid` at 422, while `request_invalid` is 400 elsewhere (`app.py:492-494`, `errors.py:98-108`); a hard SSE timeout is 504 only in the `error` event (HTTP is 200); `query_too_long` is 422 but over-long parsed parts are 400 (`capabilities.py` caps text). Category: inconsistency. Hurts: clients with status-based retry. Severity: low. Confidence: verified.

**P-13. Doc and code differences.** All verified by reading both:
- README stage list: "six sequential stages" lists seven names and uses `Ground`/`Spec`; code names are `answer` (README:5-16 vs `vocab.py:71`).
- README documents `/api/search/...`; guides and examples use `/api/v1/search/...` (`docs/guide/resolve-a-question.md:7`); `docs/reference.md:7` explains the alias, README does not.
- CONF C5 says `GET /healthz` returns `{"status","build"}` (`CONF:23`); code and README return a third member `capability_version` (`health.py:15-21`, `README:297-299`).
- CONF C50 and C50a say "one of 16 registry codes" (`CONF:114-115`); code has 22 `NoDataReason` values (`vocab.py:86-109`).
- CONF C97, C99, C101, C102 and the "raw_text unit wiring" open gap say raw_text extracts no unit phrase and never calls the unit binder (`CONF:258-263`). `entry/raw_text.py:1043-1044,1678,1751-1752` builds `per_variable_unit_texts` and the README describes converting unit requests (README:81). The gap is stale or the wiring is partial; I did not trace to the binder call.
- CONF header says "Last verified ... 2026-08-08" (`CONF:3`), a date earlier than the repo's creation date in the brief (2026-10-02), so the verification date refers to a predecessor tree [I].
- `Spec.definition` description says `{schema_version, identity}` (`spec.py:1470-1476`) but the model has `spec_id` too (`definition.py:36`), and `Unsupported.definition` really omits it.
- README `SEARCH_ENGINE_MODEL` default differs from code (4 Dependencies).
- 52 of 102 settings are undocumented in the README table.
- `ResponseEvent` docstring says byte-identical (P-6).
- `docs/guide/resolve-a-question.md` steps 1 and 4 index `.parts[0]` and ignore the resolution-level `status` of `mixed`; step 3 lists four part statuses, not `mixed`.
- Five parser-replay headers, the 403 status and `X-Search-Degraded-Leg` are documented nowhere public.
Category: documentation drift. Hurts: client authors, reviewers. Severity: medium (the matrix is the stated contract). Confidence: verified.

**P-14. README as specification, unreadable.** Single paragraphs of 6,000-12,900 characters (longest line 12,909; `README:18-22`, `88-209`). The pipeline description for UN-pass logic, source codes and unit pins is a stream of file-and-function references. A client cannot extract the contract from it. Category: complexity, naming. Hurts: onboarding. Severity: medium. Confidence: verified.

**P-15. Statelessness pushes work to the client and bloats every response.** Because "there is no spec registry" (README:263), the response restates every part's inputs (`restatement`), a ready entry (`entry`), a ready entry per candidate (`reading_entries`), a request per source row (`PartSource.request`, a full `DatasetResubmitInput` nested in each row) and a request per no_data option. Size scales with parts times candidates times sources. Category: performance, complexity. Hurts: payload size, SSE latency. Severity: medium. Confidence: verified for the structure; payload sizes not measured.

**P-16. Overloaded capability document.** `capabilities.doors` mixes inputs with routes; `caps` has 23 members; `default_policies` lists `place_as_constraint` ("seam"/PAC internal term); `axes` and `facet_axes` are enum dumps already in the schema (`capabilities.py:262-320`). Category: naming. Severity: low. Confidence: verified.

**P-17. Catalogue duplicated.** `GET /catalogue` (artefact built offline, ETag-less `Cache-Control`, 503 until loaded) and `kind: catalogue` answers on `resolve` (live, `scope.place`, `scope.sources`) both answer "what do you have?". Different caching headers on static routes (`app.py:802-804` vs ETag in `static_response`). Category: duplication, inconsistency. Severity: low. Confidence: verified.

**P-18. Studio routing leaks a sibling product into the resolve contract.** `studio_routing` request flag, `route` response member, `route` SSE event, `declined/requires_analysis` as a routing outcome, a Jev side call and a verdict memo (`studio_router.py`, `models/response.py:637`). Category: coupling. Hurts: clean contract; response depends on a background call. Severity: medium. Confidence: verified.

**P-19. Documentation of a stable warning vocabulary is out of reach.** 66 warning codes, no `type` URI, `Warning.params` typed `dict[str, int | str | list[str]]` with per-code shapes in prose (`envelope.py:33-112`). Category: inconsistency. Hurts: clients that want to compose text from `params` (the stated purpose). Severity: medium. Confidence: verified.

**P-20. Search code is a shared library for Datasets.** Four imports from `search.*` into `datasets_api` (2.7). The "Search" package is not independently owned; `TimeWindow` and `SpecObservations` live in Search wire models. Category: coupling. Severity: medium. Confidence: verified by grep.

## 8. Not verified

- Actual JSON size and timing of real responses, and which of the 39 `ResolvedSpec` members clients consume. I did not run the service (no live graph, Gemini or Jev). Introspection counted schema, not payloads.
- Exact event interleaving across parts on SSE; I read emit sites and docs, not captured streams. The order of per-part events is stated by README:207 and docstrings.
- Authentication and rate-limit behaviour (`dfo_platform/caller.py`, middleware, `/api/v1` alias mechanics) beyond what `docs/reference.md` states. Is a 429 returned? Unknown here.
- Whether `unsupported` ever fires in current code beyond `unit_request_unsupported`, `facet_binding_unsupported` and `recipe_not_declared`; I read the model docstring only.
- The binder call that consumes `per_variable_unit_texts` on the raw_text door (P-13, C97 staleness).
- Whether `X-Search-Degraded-Leg` and the parser-replay headers appear in `docs/guide/` pages I did not read (`conventions.md` was not read). I grepped README, reference, conformance, `resolve-a-question.md`, `concepts.md`.
- The Search section of `docs/reference.md` was read in full (lines 9-23, with the `years_with_data` paragraph at 13); README lines 93-200 were read truncated to the first 900 characters per paragraph, so details past that are unread.
- The remaining 230 conformance clauses were sampled (header, first 150 lines, statuses, limits, versioning, open gaps), not each read.
- How Datasets validates a posted `definition` against Search's schema at mint (other agent's slice).
- Engine internals (binders, region, retrieval) are out of scope; stage names and flow come from `core.py` and event emit sites only.
