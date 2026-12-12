# A13: spec-kit (the shared contract repository)

Source read: `/home/user/developmentfinanceobservatory/spec-kit` (HEAD `889d2dd`, shallow, one commit visible, no tags). Read in full: `README.md`, `CONTRIBUTING.md`, `docs/*.md`, `policies/*`, `registries/*`, `schemas/registry/README.md`, `schemas/vectors/README.md`, `tools/README.md`, `python/spec-kit/EXPORTS.md`, the identity core (`python/spec-kit/src/dfo_spec_kit/identity/core.py`, header and pipeline), the client-contract README (headings, Contents, Strict fields, Actions, Recording). Sampled: vectors, scenario names, `strict-fields.json`, `actions.json`, `served/openapi.json` (counts only), package READMEs for components, descriptions and provenance-docs. Cross-read from apis: `pyproject.toml`, `packages/dfo-data-tools/pyproject.toml`, `docs/development.md`, `tests/contract/test_client_contract.py`, `src/search/models/{definition,identity}.py`. Cross-read from sdk and ai only for pin evidence.

File counts: 1,046 files. Largest by far is `python/client-contract` (286 files under `src`, of which 162 scenario records plus 21 binary Parquet bodies, 18 MB of scenarios, a 1.3 MB served OpenAPI). Then descriptions (187), provenance-docs (111), frame-grammar (69), components (52), spec-kit (14). Vectors: 138 identity files, 50 unit files. About 10,100 lines of non-test Python.

## 1. Purpose

spec-kit holds the contracts that two or more DFO services must answer identically: what dataset a request names (`spec_id`), whether a table changed (`content_version`), how units compare, what a presentation component looks like on the wire, how a result is documented, and what the clients expect from the API. Each contract ships as JSON schema or registry plus language-neutral conformance vectors; "where prose and vectors disagree, the vectors win" (`README.md`, `docs/identity-v1.md` Precedence, `docs/frame-grammar-v1.md` Precedence). Six Python distributions implement them. Nothing is published to PyPI; consumers pin a git commit (`README.md` Getting started).

## 2. Contract inventory (what spec-kit defines)

### 2.1 Schema families and artifacts

| Family / artifact | Path | One-line purpose | Consumers |
|---|---|---|---|
| Dataset-spec identity (spec1) | `python/spec-kit/.../identity/core.py`, `docs/identity-v1.md`, `vectors/identity/` (138 vectors), `schemas/vectors/identity-vector.schema.json` | Strict parse, validate, normalise, project, JCS-canonicalise and hash a spec definition into `spec_id` | apis (Search mints, Datasets verify; 32 apis modules import `dfo_spec_kit`), ai (data-mcp, analysis-mcp, harness, presentation-mcp pin it), sdk (reimplements in TS? not verified), pipelines (unverified) |
| Generated spec JSON Schema | `schemas/spec/` | Meant to hold JSON Schema generated from spec pydantic models. Holds only a README. `dfo_spec_kit/models/__init__.py` is a docstring: "Extracted from the apis repo's src/search/models.py. Empty until that extraction lands." | none today |
| Code registry | `registries/codes.json` (278 entries), `schemas/registry/code-registry.schema.json`, mirror in `python/spec-kit/.../registry/codes.json` | One permanent meaning for each warning and refusal code, with every endpoint/operation/door/channel it may appear on | apis (`GET /codes/{code}`, `dfo_platform/app.py:24`, eval), ai (MCP refusal codes), sdk and website (actions, proxy codes) |
| Unit registry | `registries/units.json` (89 unit rows, 179 currency codes, 155 currency nouns, format v2), `vectors/units/` (50) | How a unit ref reads as a typed value (money with price basis, percent, count, rate, relative change, other) and which pairs compare | apis (`unit_words.unit_class`), ai, analysis engine |
| Limit-name registry | `registries/limit-names.json` (7: `MAX_SELECTORS`, `MAX_SERIES_PER_COMPONENT`, `MAX_LINE_CHART_SERIES`, `MAX_POINTS_PER_SERIES`, `MAX_TABLE_ROWS`, `MAX_ENVELOPE_BYTES`, `MAX_INTENT_BYTES`) | Values of `limit_name` in a `resource_exhausted` problem; all Presentation-owned | Presentation, clients |
| Warning-reason registry | `registries/warning-reasons.json` (16 entries) | Values of `params.why` per warning code | Search (`bilateral_reading_unavailable`, `stated_choice_not_applied`) |
| Flow role-axis registry | `registries/flow-role-axes.json` (9 roles on origin/destination) | Which party role names sit on which flow axis | analysis engine (`place_type.py:49`), descriptions |
| Operation corrections | `registries/operation-corrections.json` (0 entries) | The only sanctioned way to drop a published operation from a code's mapping | validator |
| Compatibility policies | `policies/dataset-spec.toml`, `policies/component-spec.toml` | Which change to which artifact needs which bump | maintainers, CI |
| Identity prose | `docs/identity-v1.md` v2.0.0 | What a binding state denotes (value = subtree, exact = node only, set = union, open roles, null facet ref, national-currency binding) | Search, Datasets export door |
| Frame grammar | `docs/frame-grammar-v1.md` v1.3.0, `python/frame-grammar` (vectors in package) | Canonical frame bytes (`frame1`) and `content_version` for an observation table | Datasets, ai, engine |

### 2.2 Python packages

| Distribution (import) | Version | Purpose | Depends on |
|---|---|---|---|
| `dfo-spec-kit` (`dfo_spec_kit`) | 0.2.0 | identity core, units, registries, currency, place_type | `rfc8785` |
| `dfo-spec-kit-frame-grammar` (`dfo_frame_grammar`) | 0.1.0 | canonical frame bytes, `content_version`, period counting | `dfo-spec-kit` (path source) |
| `dfo-spec-kit-components` (`dfo_spec_kit_components`) | 0.1.0 | presentation catalogue bundle: envelope, components (`line_chart`, `stat_card` so far), write-side intent grammar v0, fixtures, `manifest.json` digests | `dfo-spec-kit-descriptions` |
| `dfo-spec-kit-provenance-docs` (`dfo_provenance_docs`) | 0.1.0 | decoder and parsers for the Markdown documents a Provenance graph node carries | `markdown-it-py` |
| `dfo-spec-kit-descriptions` (`dfo_descriptions`) | 0.5.0 | step and description schemas, `operations.json` (18 ops), `check_steps` / `check_description` | `rfc8785` |
| `dfo-spec-kit-client-contract` (`dfo_client_contract`) | 0.1.0 | what the clients are built to (section 5) | stdlib |

Per-package changelogs: every package except `dfo-spec-kit` has only `[Unreleased]`; `dfo-spec-kit` has `[0.1.0]` at line 581 under a 580-line `[Unreleased]`. The version numbers in `pyproject.toml` are not release markers (no tag, no registry).

## 3. The spec

### 3.1 What it is

The central object has three layers, spread across two repositories.

1. **Identity core (spec-kit, `spec1`).** The hashed document. Top-level members, closed (`core.py:75-84`, unknown members refuse as `unknown_member`):
   - `identity_version`: literal `"spec1"` (`IDENTITY_VERSION`, `core.py:56`). Hashed into the bytes, so changing it rotates every id.
   - `shape`: what is measured. Three kinds in the vectors: `statvar_schema` (members `population_type`, `measured_property`, `stat_type`, `measurement_qualifier`, `measurement_denominator`; at least one required, sparse), `stat_var` (a pinned StatVar `id`; must have empty `slots`), and a denominator form `{ref}` or `{unresolved}`. A legacy slug-form shape is rejected (`shape-slug-form-legacy-document-rejected`).
   - `slots`: list of `{property, binding}`. Each property bound at most once; sorted by property. Binding states `unbound`, `value{ref}`, `set{refs}`, `exact{ref}` (`exact` added at identity doc 1.0.0). A singleton `set` collapses to `value` before hashing. Refs are bare NFC dcids: non-empty, at most 1,024 chars, no whitespace, no control/format characters, no `:` (so `dcid:X` refuses rather than being stripped).
   - `entities`: map of role name to non-empty list of dcids; roles are an open vocabulary; arrays sorted by code point and de-duplicated; a single member stays an array.
   - `open_roles` (optional): subset of `origin`, `destination`; "every member with data" as separate series. Sorted and de-duplicated; empty or absent is omitted; refuses overlap with `entities` and use on a `stat_var` shape.
   - `facets` (optional): up to three axes `provenance`, `measurementMethod`, `unit`, each a binding. `value.ref` may be `null` on `measurementMethod` and `unit` ("facets declaring none"), not on `provenance`. A unit `value` carries exactly one of `ref`, `request` (`{currency: code|{role}, prices: current|constant, base_year}`; base_year required with constant, refused with current) and `national_currency{role}`. Empty `facets` is omitted.
   - `requested_window`: `all`, `latest`, or `range{start_year,end_year}` (half-open ranges allowed, reversed and endpoint-less refused), each with optional `include` drawn from `partial`, `projected` (sorted, empty dropped).
2. **Canonical form and id (spec-kit).** Pipeline (`core.py` module docstring): strict I-JSON parse (duplicate keys, NaN, Infinity, lone surrogates, numbers above 2^53-1 refused), version gate, schema validation, normalisation and projection, JCS (RFC 8785) serialisation, `spec_id = "spec_" + first 32 lowercase hex of SHA-256(canonical bytes)` (`core.py:1175-1179`, 128 bits). Limits (`core.py:61-72`): 65,536 bytes, nesting depth 5, string 1,024, number literal 16 chars, 64 slots, 16 entity roles, 1,024 values per role, 1,024 set members, 3 facet axes; all raise `input_limit_exceeded`, checked before the version gate. NFC normalisation everywhere. Failure categories are a frozen closed vocabulary (`IdentityError`).
3. **Spec envelope (apis).** `Spec = {spec_id, definition, resolved, ...}` with `SpecDefinition = {schema_version, spec_id, identity}` (`src/search/models/definition.py:14-30`); `identity` is the identity-core projection, "so hashing `identity` again reproduces `spec_id` by construction". `Spec` in `src/search/models/spec.py:1454` carries the resolved readings (entity groups, labels, observations preview, warnings). The `unsupported` response's definition omits `spec_id`. These Pydantic models (`StrictModel`) are the only typed definition; spec-kit's `models/` is an empty placeholder.

### 3.2 Identity rules that matter for a redesign

- **`spec_id` names a request as asked, not the set of codes it resolves to** (`docs/identity-v1.md`). `exact(L)` and `value(L)` on a leaf denote the same codes but mint different ids (vectors `binding-states-value-diverges-from-exact`). Two spellings that converge mint one id (`facets-explicit-empty-object-converges`, `numeric-float-spelling-converges`, `open-roles-empty-list-converges`).
- **Denotation is outside the bytes.** `value(ref)` means ref plus its subtree in the code system's declared hierarchy, but the hierarchy is graph data the vectors cannot pin. Content changes surface through `content_version`, not `spec_id`.
- **Versioning is additive and id-stable.** New optional members (`open_roles`, `national_currency`, `window.include`, null facet ref) were added with the rule that empty or absent leaves the projection unchanged, so no stored id moved ("Documents minted before this revision"). The cost: a consumer that verifies ids must upgrade before any producer emits the new member (changelog `requested_window.include`: older builders refuse it).
- **Identity version is a one-way door.** Bumping `identity_version` rotates every id; `policies/dataset-spec.toml` lists it as immutable.
- Two documented gaps: entity dcids are not yet run through the dcid grammar check; hierarchy resolution is graph-dependent.
- `content_version` (frame grammar): JCS of `{frame_version:"frame1", columns, rows}`, columns in a fixed order (`stat_var`, role columns by code point, `time_period`, `value`, `unit`, then `measurementMethod`, `provenance`, optional `reporting_organisation`, `status` last), digests hashed; version 1.3.0 added `reporting_organisation`. Vector suite is "a regression pin" against the repo's own implementation; no independent second implementation exists (`docs/frame-grammar-v1.md` Precedence). The same caveat holds for identity vectors (`policies/dataset-spec.toml` vectors description).

## 4. The code registry

- **What a code is.** A lower-snake-case string `^[a-z][a-z0-9]*(_[a-z0-9]+)*$`, unique, with one permanent meaning. Entry fields: `code`, `classification` (`refusal` | `warning`), `definition` (one to three sentences), `owning_contract`, `owner`, `introduced_in`, `mappings[]`, `lifecycle` (`active` | `retired`). Registry `format_version` is 2 (v2 added per-mapping `operations`).
- **Size.** 278 entries: 173 active refusals, 89 active warnings, 7 retired refusals, 9 retired warnings (retired examples: `base_not_found`, `code_ambiguous`, `edit_incomplete`). Every `owner` is `platform` (all 278; the field carries no information today). `owning_contract` varies (search 120, datasets 103, skills 17, presentation 16, mcp 13, platform 8, graph 1). The entries carry 798 mappings in total; by surface: datasets 408, search 163, presentation 74, mcp 72, graph 45, skills 31, platform 5. By channel: problem_details 517, mcp_refusal 72, diagnostics_warning 71, manifest_warning 70, no_data_reason 23, skills_warning 23, observations_omission_reason 9, done_event_warning 6, unsupported_code 4, flagged_match_gate 3.
- **Mappings.** Each mapping is `(endpoint, channel)` unique within an entry, with `operations` (method + OpenAPI path, sorted), optional `doors` (Search only: `raw_text`, `parsed`, `dataset_resubmit`, `options`), `http_status` only on `problem_details`. The `endpoint` enum has about 50 named endpoints (`search.resolve`, `datasets.mint`, `presentation.shares`, `graph.schema_node`, `mcp.tools`, `platform.any`, ...), each with exactly one operation rule in the schema. So the registry encodes the API's route inventory, and a new route means a schema change plus a registry change (README: "a route added to an endpoint is added to the schema, and a code reaches the new route only when a mapping lists it").
- **Classification.** "refusal" covers non-2xx problem details, 200 `no_data.reason`, 200 `unsupported.code`, `flagged_match.gate`, `observations.omitted.reason`, MCP refusal envelopes; "warning" covers `diagnostics.warnings`, SSE `done` warnings, manifest/options/analysis warnings, skills warnings. Classification collapses transport to two buckets; severity is not in the registry (the occurrence supplies it). One legal exception channel, `observations_omission_reason`, accepts both classes.
- **Lifecycle.** active to retired only. Published entries are immutable except `lifecycle` and `mappings`. Mappings may grow (doors and operations widen); `http_status` is fixed; an operation may leave only if retired, moved, or listed in `operation-corrections.json`. A retired spelling is reserved and never reused.
- **Relation to the apis problem codes.** `GET /codes/{code}` (`platform.codes`) serves exactly this registry (`dfo_platform/app.py:24` imports `REGISTRY`). Every problem document's `code` must be an active code registered at that status on that route; `tests/contract/test_client_contract.py` enforces it (docstring: "every problem code a recorded response carries is active, and its status is the one the server would serve"). apis keeps a second layer, `dfo_platform.codes.registered_status` and `Surface.registry_endpoints`, mapping routes to registry endpoints. Proxy-only and client-only codes live in separate client-contract tables so the registry is not extended for them (`proxy-codes.json`: `invalid_api_key` 401, `rate_limited` 429, `transient_unavailable` 502; `client-codes.json`; `warning-codes.json`). `rate_limited` and `transient_unavailable` also exist in the registry on `mcp.tools` only.
- **Warning params.** `warning-reasons.json` registers `params.why` values; `schemas/registry/README.md` notes the registry "has no severity or message template".

## 5. The client contract

### 5.1 How it works

`dfo-spec-kit-client-contract` is a data package (stdlib only) that both clients (Python `development-finance`, TypeScript `@developmentfinance/client`) generate from and replay against. Contents (`python/client-contract/README.md` Contents):

- `served/openapi.json` (1.3 MB, 78 paths: datasets 31, graph 21, presentation 18, search 7, plus `/codes/{code}`; 515 component schemas) and `served/SOURCE.json` (`repository: DevelopmentFinanceObservatory/apis`, `commit: 878b296...`, `captured_from: dfo_apis.app.create_app() in process`). Skills is excluded from the served document.
- `strict-fields.json`: JSON pointers into the served OpenAPI that a client cannot act without (`/components/schemas/Spec/properties/spec_id`, `.../SpecDefinition/properties/identity`, `.../NoData/properties/reason`, ...), plus `enums` whose values must stay admitted. A strict member must stay required and non-nullable; the client raises `ContractError` `contract_violation` if one is missing or null. Everything outside the strict path is parsed tolerantly (unknown members and enum values pass through).
- `actions.json`: one row per active refusal code that reaches a problem document or a `no_data` reason, giving the caller's next step (`fix_request`, `check_id`, `choose`, `ask_data_question`, `take_newest_version`, `log_in`, `request_scope`, `stop`, `wait`, `wait_for_reset`, `report`, `upgrade`; 12 actions mapped to 11 client error classes) and, for no_data reasons, a gap kind (`choice`, `no_data`, `not_understood`, `unsupported`, `timed_out`).
- `scenarios/`: 141 JSON records plus 21 binary Parquet bodies: scripted client sessions (`search`, `choose`, `follow_source`, `fetch`, `mint`, `operation`, `result`, `newest_version`, `analysis`, `stored_versions`) with recorded exchanges and an `expect` of outcomes (errors, retries, waits, warnings, columns). Synthetic scenarios edit recorded ones to test malformed answers.
- `rules/` (20 vector files): client behaviour the wire cannot express: base URL, credentials, key format and lookup, timeout and retry count, cache layout, reading order of columns and rows, role keys, file selector query, `X-DFO-Client` header, publication, analysis summary, series-left-out.
- Format schemas: `dataset-ref.schema.json` (frozen DatasetRef formats 1 and 2), `saved-file.schema.json` (`dfo.*` Parquet key-value metadata, `dfo.format_version` 1/2/3), `provenance.schema.json`, `stored-versions.schema.json`.
- It also specifies behaviour that is not in the OpenAPI: the StatVar Parquet table (`GET /api/graph/variables/table`, columns, `ETag` digest, cache headers, 304 rules), the cursor/`listing` walk, retry rules, `Retry-After` handling, polling of 202, and the licence/license spelling transition.

### 5.2 What it guarantees

- apis CI (`tests/contract/test_client_contract.py`): each recorded request matches a served route and validates against the app's own current OpenAPI request schema; each response validates against the route's schema for its status; every strict member stays required and non-null; every strict enum value stays admitted; every `actions.json` code is an active registry code; role-keys rule matches `ROLE_AXES`.
- spec-kit CI: `tools/validate_client_contract.py` checks consistency inside the contract (every pointer resolves, actions table equals the active refusal set of the registry, scenario `expect` equals the outcomes derived from its steps, problem documents carry registered codes, no 202 reads `done`, every absolute URL is redacted storage or `location`, etc.). The README's validator description is one paragraph of about 5,000 characters.
- Not guaranteed: behaviour. "A change that keeps the shape and alters behaviour passes this test, and the sdk's scheduled end-to-end run catches it after merge" (`docs/development.md` Changing what the clients read). The README says the same: "a change that preserves the schema can pass the API gate".

### 5.3 Procedure and cost of a wire change

From `apis/docs/development.md:74-88`, `tools/README.md`, `python/client-contract/README.md` Recording, `sdk/CONTRIBUTING.md`:

1. Change the API in apis; `tests/contract/test_client_contract.py` fails if the wire change breaks a strict pointer or a recorded exchange.
2. Commit in apis, then in spec-kit run `uv run tools/capture_client_contract.py openapi --dfo-apis <checkout>` (builds the app in process; refuses a dirty checkout or an environment out of step with `uv.lock`), then `record --base-url http://127.0.0.1:8083/api` against the branch's local app (or dev with `--cloud-run-token`), then `record --offline` to rederive outcomes.
3. Open a spec-kit PR (CI: lint, tests, validators, 8-shard `tools/tests` about 20 minutes locally; `ci` check "about 3 minutes").
4. "Cut a spec-kit release": there is no tag and no registry workflow, so a release is a commit SHA on `dev`.
5. In one apis PR, move all pins to that SHA: `dfo-spec-kit` and `dfo-spec-kit-client-contract` in root `pyproject.toml:416-417`; four in `packages/dfo-data-tools/pyproject.toml:96-100`; the analysis engine package also pins three. The root `pyproject.toml:207-414` carries about 207 comment lines explaining the pins and listing what each pin contains. All ten pins must equal one rev; uv does not enforce this for the contract package, so the test checks its rev equals `dfo-spec-kit`'s.
6. sdk: write the new SHA to `contract/SOURCE`, run `scripts/sync_contract.py` (fetches package data from public spec-kit, or `--from ../spec-kit`), regenerate Python and TypeScript types, and `scripts/check_contract_pin.py` requires that `SOURCE` equal dfo-apis `dev`'s pin or an ancestor of it. The sdk's SOURCE (`33e1a1d`) differs from apis's pin (`d8ffbc5`), i.e. the clients can lag behind by design.
7. ai repo pins the same rev in six `pyproject.toml` files (harness, data-mcp, analysis-mcp, presentation-mcp, common, testkit). Website reads `proxyCodes.ts` and description fixtures (copies; mechanism not verified).

Cost: three to four PRs across three repos for one wire change, a lockstep rev across about 20 `pyproject.toml` pins, an 18 MB scenario tree and a 1.3 MB OpenAPI snapshot that must be re-captured, and a circularity: the served document says which commit of apis it came from, and apis pins the spec-kit commit that holds it, so every capture lags the code it describes. A schema change that merely adds an optional field still touches both repos (the apis pin comment at `pyproject.toml:285-415` is a changelog of such bumps).

## 6. Other contracts

- **Frame grammar** (`docs/frame-grammar-v1.md` 1.3.0): see 3.2. Surface depending on it: Datasets (`content_version` in every manifest, snapshot URL `/{id}/{content_version}`, file `artifact_digest`), Presentation (frames by `spec_id`/`content_version`), the Parquet files clients save (`dfo.*`). apis pin comment: `CANONICAL_SLICE_ROWS` 16,384 and `write_frame1` use it.
- **Components** (`dfo-spec-kit-components`): presentation catalogue, closed union of `line_chart` and `stat_card` (2 of the product's components), envelope schema referencing the description schema by `$id`, intent grammar v0, `manifest.json` digests, TypeScript-first per `docs/development.md` (Zod v4 authors, generated Pydantic and TS types "checked for drift"), but the repo has no TypeScript package and the authoring source is not here. Surface: Presentation write/read/render, MCP presentation-mcp, website studio.
- **Provenance docs**: parsers for the Markdown a graph Provenance node carries (templates for transformations, changelogs, methodology). Surface: Graph `documentation`, Datasets manifests' citations; markdown-it-py dependency.
- **Descriptions** (`dfo-spec-kit-descriptions`, v0.5.0, the most-changed package): step schema (op, policy, left_out reason as bounded strings), `operations.json` (18 ops, nine analysis operations), description schema (five reader questions), `check_steps` structure rules (`missing_sides`, `sides_roles_mismatch`), `MAX_STEPS` and `MAX_STEPS_BYTES`. Surface: Datasets analysis/recipes/descriptions, Presentation cards, MCP.
- **Place type** (`dfo_spec_kit.place_type`): the place-level vocabulary (`PLACE_LEVELS`, role columns `{role}_type`, `_party_kind`, `_party_class`, `_party_whole`) shared by the analysis engine and ai. This is domain logic inside the identity package.

## 7. Division of responsibility

### 7.1 Who specifies what

| Concern | In spec-kit | In apis |
|---|---|---|
| Identity bytes, `spec_id`, units, frame bytes | normative code + vectors + prose | consumes via import (32 modules), also re-describes in Pydantic |
| Spec/SpecDefinition/Identity wire shape | nothing typed (`models/` empty, `schemas/spec/` README only) | `src/search/models/*.py` Pydantic `StrictModel`s, OpenAPI generated from them |
| Wire format of every route | `served/openapi.json` snapshot | FastAPI app and models (the origin) |
| Error codes | registry (meaning, mappings, status) | raises codes, serves `/codes/{code}`, a route-to-endpoint map (`Surface.registry_endpoints`) |
| Client behaviour | rules, scenarios, actions | none; test only |
| Search semantics (what an answer must do) | none | `docs/conformance-search-api-v1.md` (372 lines of table rows; one row C66g is about 5,000 characters), `-datasets-` (409), `-presentation-` (174); each row names its `tests/...` |
| JSON Schema export | none for apis | `GET /api/{search,datasets,graph}/json-schema` generated from Pydantic |

### 7.2 Same contract defined twice

1. **Identity-core structure.** spec-kit's `core.py` hand-validates the identity document (closed member sets `_TOP_LEVEL_KEYS`, `_SHAPE_STATVAR_SCHEMA_KEYS`, `_FACET_BINDING_KEYS`, `_UNIT_REQUEST_KEYS`, ...). apis' `src/search/models/identity.py` (`BaseIdentity`, line 523, plus the unit request and currency models) re-declares the same shape in Pydantic and refers back in comments to `dfo_spec_kit.identity`'s `_build_currency` and `_build_unit_request` (`identity.py:102,124`). Drift is possible and the only guard is vectors plus apis tests. The plan to generate `schemas/spec/` from pydantic models "extracted from apis" never landed (`models/__init__.py`).
2. **Served OpenAPI snapshot vs the live app.** `served/openapi.json` (1.3 MB) is a generated copy of `app.openapi()`. The test compares the two for the strict subset only; the rest of the document can drift between capture and pin without failing.
3. **Code registry vs apis runtime.** The registry's endpoint/operation vocabulary repeats the route list (README lists about 60 route patterns); apis repeats it as `Surface.registry_endpoints`. A route addition needs a spec-kit schema edit and a registry mapping edit before the apis test passes.
4. **Wire-shape facts in prose.** The client-contract README repeats response behaviour (Parquet column table, `Cache-Control`, `ETag` rules, cursor rules, licence/license spelling) that is also implemented in apis and described in the conformance docs.
5. **Unit and frame facts.** `unit_words` in apis reads `dfo_spec_kit.units` (good, single source); frame column order is in prose, in `dfo_frame_grammar`, and again in the client `reading-order` rule.
6. **Mirrors.** Every registry file is duplicated byte-for-byte under `python/spec-kit/.../registry/` because `uv_build` includes only files inside a package; validators fail on divergence ("edit the file under `registries/` and copy it").
7. **Licence spelling.** `licence*` and `license*` both served (deprecated alias) in many shapes.

### 7.3 Source of truth for the wire format

There is no single one; by layer:

- **Producer truth:** the Pydantic models and FastAPI routes in apis, via the generated OpenAPI document. Clients do not read this live; they read the snapshot.
- **Client truth:** spec-kit's `served/openapi.json` plus `strict-fields.json` plus scenarios. This is what both SDKs compile against. It is a derived artifact, captured from apis by tool, committed by hand.
- **Semantic truth for identity and frame bytes:** spec-kit vectors (they "win over prose") and the reference implementation. Vectors are regression pins of that implementation, not independent evidence.
- **Behavioural truth for Search:** conformance prose in apis, each row tied to a pytest test; the tests are the real authority.
- **Vocabulary truth:** the code registry (codes, mappings, statuses), enforced in apis CI.
- **Never authoritative:** the READMEs, the prose, the `json-schema` routes (which cover request and response bodies of three surfaces but not the closed runtime models; the client-contract README says the per-surface schema routes "leave open" the closed runtime models, so `served/openapi.json` is the more complete form).

Concrete: the exact `Manifest` and `ProblemDetails` models are only in the OpenAPI snapshot, not in the per-surface `json-schema` routes. Spec identity's input grammar exists in three forms (core.py, Pydantic `BaseIdentity`, vectors). Problem code to status mapping exists in registry JSON and is checked against apis behaviour.

## 8. Governance and versioning

- **No tags, no releases, no registry.** "No registry workflow exists for any package, so releases are git revisions" (`docs/development.md`). `git tag` is empty. Policies define "released" as the latest `v*` tag, falling back to `origin/main`; no tag exists so CI uses `origin/main` as the baseline for `validate_registry.py` (refuses to run otherwise). The default branch is `dev`; the baseline is `main`. The apis pin comment itself says "Follow-up: move all ten to a real spec-kit tag once one is cut, so a future force-push or GC on spec-kit's dev can't silently break this lock" (`pyproject.toml:414`). The pinned rev `d8ffbc5` is not in the shallow clone (unverifiable here).
- **Version numbers.** Each package has its own SemVer in `pyproject.toml` (0.1.0 to 0.5.0), but because no one installs by version, the number carries nothing; changes are listed under `[Unreleased]` (580 lines in `dfo-spec-kit`). Documents have their own versions: identity 2.0.0, frame grammar 1.3.0, registry `format_version` 2, units `format_version` 2, client contract `format_version` 1, `catalog_version` calver for components. Version meaning is pinned per document (major = redenotation, minor = additive, patch = prose).
- **Compatibility policy.** `policies/*.toml`: per artifact, lists of `immutable_once_released`, `major`, `minor`, `patch`, `forbidden` changes. Code registry: never change a published entry's meaning (forbidden), never reuse a retired spelling, new code is minor. Dataset-spec: changing `IDENTITY_VERSION` is major; adding a stable closed union arm is major (so accepting a new facet axis is breaking for consumers).
- **Export manifest.** `python/spec-kit/EXPORTS.md`: a closed module list, an admission rule (contract-defined and at least two independent consumers or needed for a published schema), per-symbol `stable`/`provisional` labels.
- **Breaking change signalling.** Per policy: major bump of the owning package or document; for the registry, the schema `$id` moves and "needs that version's own schema"; for identity, "a consumer that verifies spec_ids moves to this release before any producer emits the member" (a coordination instruction in a changelog, not a mechanism). Clients are told `upgrade` via the `ContractError` class when they meet an unknown `kind`.
- **Ownership.** `CODEOWNERS`: one individual for `/schemas/`, `/registries/`, `/vectors/`, `/python/` ("placeholder until platform-team slugs exist"). The registry's `owner` field is `platform` on all 278 entries.
- **Dependency hygiene.** `exclude-newer = "7 days"` everywhere; Dependabot; ruff, ty, pre-commit.
- **Scale of ceremony.** 11 validator scripts plus tests (about 20 minutes unsharded, 8 CI shards), changelogs, policies, manifests, mirrors, vectors per artifact.

## 9. Strengths worth keeping

1. **Identity as content-addressed canonical form** with a strict, closed grammar: JCS plus NFC plus SHA-256, sparse-member rule (empty equals absent), converging spellings and diverging asks pinned by name. Evidence: 138 vectors including limit-at/over pairs and convergence pairs; `docs/identity-v1.md`. The distinction "id names the request, version names the content" (`spec_id` vs `content_version`) is the load-bearing idea of the data model.
2. **Normative vectors in a neutral format** with a validator that does not import the implementation (`tools/validate_vectors.py` checks `canonical_bytes == JCS(expected_projection)` and the id). It makes a second-language implementation possible. Caveat in 10.
3. **Code registry with an addition-only rule** and per-code mappings to endpoint, channel and status; validated by diff against a baseline. It gives the clients their `actions.json` (12 actions to 11 error classes) automatically. A redesign should keep the idea: one registry, one meaning forever, machine-checked growth.
4. **Strict-fields discipline**: clients enforce only the members they act on and tolerate the rest; the gate keeps those members required. A cheap consumer-driven contract.
5. **Recorded scenarios replayed by both SDKs**, plus `rules/` for behaviour the schema cannot express, mean the two clients agree by construction.
6. **Closed registries for values clients match on** (limit names, warning reasons, flow-role axes).
7. **Typed units** that refuse to mix price bases (`compare-unstated-prices-incomparable`).
8. **Export admission rule** (`EXPORTS.md`): public surface only if contract-defined and has two consumers.

## 10. Weaknesses

| # | Problem | Category | Evidence | Who it hurts | Sev | Conf |
|---|---|---|---|---|---|---|
| W1 | Wire change costs 3 to 4 PRs over 3 repos and a lockstep rev across about 20 pins, with no tag | coupling, evolvability | `docs/development.md:74-88`; `pyproject.toml:207-415`; ai six `pyproject.toml`; `sdk/CONTRIBUTING.md:85-101` | every API developer | high | verified |
| W2 | No releases or tags; pin is a bare SHA on a branch that may be force-pushed; baseline for breaking-change check is `origin/main` while default branch is `dev` | governance | `pyproject.toml:414`; `docs/development.md` Releases | all consumers | high | verified |
| W3 | Wire contract is a captured snapshot of the live app (1.3 MB OpenAPI + 18 MB scenarios) committed in a different repo; tests compare only the strict subset; capture needs a clean apis checkout and a running local app | duplication, testing cost | `served/SOURCE.json`; `tools/README.md` capture; `test_client_contract.py` | API and SDK devs | high | verified |
| W4 | Identity core validated three ways (hand code, Pydantic, vectors); Pydantic extraction into spec-kit never landed | duplication | `models/__init__.py`; `schemas/spec/README.md`; `identity.py:102,124` | spec changes | medium | verified |
| W5 | Code registry encodes the route inventory (endpoint enum with per-endpoint operation lists); adding a route edits the registry schema in spec-kit | coupling | `schemas/registry/README.md` vocabulary and "a route added to an endpoint is added to the schema" | every new route | medium | verified |
| W6 | Registry `owner` is `platform` for all 278 entries; classification collapses transport into two buckets and one channel is legal for both | complexity | `codes.json` (counts above) | maintainers | low | verified |
| W7 | One mega-package does three jobs: identity, units, registries, place_type and currency in `dfo-spec-kit`; a client-contract package carries 18 MB of test fixtures as "package data"; ten pins | coupling | package table; `du` output | installers | medium | verified |
| W8 | Python-only distribution of cross-language contracts; no TypeScript package in the repo despite a TypeScript-first component family and a TS client; `uv`-path-source installs fail under pip | coupling | `docs/development.md` Two schema families; README pip note | ai, website, sdk TS | medium | verified |
| W9 | Vectors are self-captured, so they pin the implementation, not the prose; no second implementation exists | testing | `docs/frame-grammar-v1.md` Precedence; `policies/dataset-spec.toml` vectors | spec correctness | medium | verified |
| W10 | Behaviour that matters to clients (Parquet table, ETag, cursor, retry rules) lives in a README paragraph of several thousand characters per topic rather than schema; only partially machine-checked | complexity | `README.md` StatVar table, `tools/README.md` validator paragraph | client authors | medium | verified |
| W11 | Prose conformance rows in apis are very long and cite many test names per row, so they are close to unreadable as a contract | complexity | `docs/conformance-search-api-v1.md` C66g, C201b | reviewers | medium | verified |
| W12 | Single-person CODEOWNERS; `tools/tests` takes about 20 minutes unsharded; mirror copying is manual (validator enforced) | operability | `CODEOWNERS`; CONTRIBUTING | maintainers | low | verified |
| W13 | Additive changes can still break consumers: a producer emitting `open_roles` or `window.include` makes older verifiers refuse the identity, so rollout order is a human rule | evolvability | changelog `requested_window.include` | verifying consumers | medium | verified |
| W14 | The docs state semantics ("`value` denotes ref plus subtree") that depend on graph data vectors cannot test | testing | `docs/identity-v1.md` Scope | spec correctness | low | verified |
| W15 | Compat rule "adding an arm to a stable closed union is major" plus strict `unknown_member` refusal means any new optional member in identity needs a coordinated roll | evolvability | `policies/dataset-spec.toml` major list | spec evolution | low | verified |

## 11. If spec-kit could change

### 11.1 The ultimate need, free of packaging

All consumers (apis, sdk, ai, website, pipelines) need four things defined once and checkable by machine in any language:

1. **What dataset is being asked for** and a stable name for it: a canonical definition (the spec) with a deterministic id, a clear rule for which spellings are the same ask, and a version token for content.
2. **What can be said about failures and caveats**: a permanent vocabulary (codes, reasons, limit names), each with one meaning and a next step for the caller.
3. **The wire format of the API**, with a compatibility promise a client can rely on, plus the shared vocabulary of the data (units, flow roles, place levels).
4. **The presentation and description documents** that travel between services (components, steps, descriptions, provenance docs, saved files) with their own formats.

Clients additionally need behaviour rules (retry, polling, caching) that a schema cannot say. Everything else (route inventory, packaging, scenario replay machinery) is a means.

### 11.2 Ideal source of truth and delivery

- **One authoritative wire contract, owned where it is produced.** The API's OpenAPI 3.1 document (with JSON Schema 2020-12 components) should be the source for wire shapes, generated from or hand-authored beside the code in the apis repo, and published as a versioned release artifact (tagged semver release, with an immutable URL). Today the same information is reachable five ways (Pydantic, OpenAPI at runtime, `json-schema` routes, spec-kit snapshot, conformance prose). A clean design picks one and generates the rest.
- **Consumers get a release, not a rev.** A tagged bundle: `openapi.json`, schema JSON for non-HTTP documents (spec definition, saved file, DatasetRef, step and description, components), registries, vectors, and the client rules. Per-language packages (PyPI, npm) generated from the bundle carry types and the reference identity implementation. Pinning becomes one version number per consumer, and a breaking change is a major bump signalled by the bundle, checked by an automated OpenAPI diff (oasdiff or equivalent) rather than by a hand-maintained `strict-fields.json`.
- **Contract tests against the live app, not a snapshot.** Schema-diff in the producer's CI on every PR; consumer-driven checks (what each client reads, as strict-fields does today) run against the released bundle. Scenario replay stays, but scenarios are small and shared (not 18 MB of recorded Parquet in a package).
- **Identity stays a language-neutral spec with at least two implementations**, one Python and one TypeScript, run against the same vectors, because sdk TS, website and any pipeline need to mint or verify `spec_id` client-side. That fixes W9 and W8.
- **Spec JSON Schema generated, not re-written.** Author the spec definition once (JSON Schema or Pydantic with generated schema), and generate the other (the abandoned `schemas/spec/` plan).

### 11.3 What should move

| Move | From to | Why |
|---|---|---|
| `served/openapi.json`, `scenarios/` captured exchanges, `SOURCE.json`, capture tool | spec-kit to apis (or to a generated release artifact of apis) | The producer owns the wire; copies in another repo guarantee lag (W3) |
| Registry `endpoint` and `operations` vocabulary | spec-kit to derived from the apis OpenAPI (operationIds) | Removes W5; the registry keeps code, classification, definition, lifecycle and statuses |
| Pydantic spec models (`BaseIdentity`, `SpecDefinition`, unit request models) | apis stays authoritative for wire shape, but identity grammar moves to one JSON Schema in spec-kit that apis validates against | Ends W4 |
| Conformance prose (`docs/conformance-*.md`) | stays in apis, but becomes behaviour specs tied to tests, not a registry of claims | Reduces W11 |
| `place_type`, `currency` | out of `dfo-spec-kit` into the analysis engine or a vocabulary package | Not an identity concern |
| `rules/` (retry, credentials, cache layout, key lookup) | stay in the client repo (sdk), or a client-spec package, not in the server contract | Client-only behaviour; the API does not need it |
| Presentation components and descriptions | stay in a shared repo, authored once in the language that generates both Pydantic and TS (Zod today) with the generator in the repo | Satisfies the "TypeScript-first" claim that the repo cannot currently back |
| Identity core, frame grammar, units, code registry, limit names, warning reasons, flow role axes, vectors | stay in spec-kit | True cross-repo standards |

### 11.4 Cross-repo standard or artifact of the current API

**True standards (fixed points for the new API to build on):**
- spec1 identity: closed grammar, JCS+NFC+SHA-256, `spec_id = spec_ + 32 hex`, sparse and convergence rules, binding-state denotation (value=subtree, exact, set, unbound, open roles, null facet ref). It encodes the domain, not the URL layout. Keep identity_version spec1 so stored ids and permalinks survive.
- `content_version` and frame grammar `frame1`.
- The idea and format of the code registry (one meaning per code, addition-only, retire-never-reuse); the 278 entries' definitions are largely reusable; `status` and `channel` columns are API-specific.
- Unit registry and typed units; flow role-axis registry; limit names; warning-reason registry.
- Vector format and the "vectors win" rule.
- RFC 9457 as the error envelope (not owned by spec-kit but assumed).
- Saved-file metadata (`dfo.*`), DatasetRef formats (published to users' disks, so long-lived by nature, but should be revisited if the spec name changes).
- Steps and description schema and `operations.json` (domain vocabulary for provenance of computation), once its op list is judged complete.

**Shaped by the current API's accidents (candidates to redesign):**
- The `endpoint`/`operations`/`doors`/`channel` vocabulary in the registry: `doors` (`raw_text`, `parsed`, `dataset_resubmit`, `options`) encode Search's three input paths; endpoint names mirror routes; channels such as `flagged_match_gate`, `observations_omission_reason`, `done_event_warning` mirror the current response shapes (nearest-real match, SSE `done`).
- Refusals inside 200 responses (`no_data.reason`, `unsupported.code`, per-part statuses) forcing a "refusal" classification that spans HTTP and body; a redesign that returns problems as problems would collapse channels.
- `actions.json` 12-actions-to-11-classes mapping and `gap_kind` (derived from Search part statuses).
- `strict-fields.json` and the whole "snapshot plus strict pointer" mechanism (a workaround for not having a released, diffed schema).
- Served document that excludes Skills and includes `/codes/{code}` only; two-spelling `licence`/`license` fields; `schema_version` inside `SpecDefinition` as well as `identity_version`.
- Frame column `reporting_organisation`, `status` column, `open_roles` and `national_currency` and `exact` (domain features added to meet current Search behaviour; keep as features but check they belong in the identity and not in a request layer).
- The Parquet StatVar table and `listing` cursor protocol (a bulk-sync shortcut for the clients).
- Warning-reason `params.why` schema (specific to `bilateral_reading_unavailable` and `stated_choice_not_applied`).
- Components catalogue with two components (`line_chart`, `stat_card`) is an early, partial design, not a standard yet.
- The ten-pin, one-rev scheme and the byte-identical mirrors are a packaging accident of `uv` git sources and `uv_build`.

## 12. Fixed points vs accidents: short answer (question 9)

Fixed points: spec1 identity and its vectors; content_version/frame1; code registry model (code, classification, definition, lifecycle, one meaning forever) and its definitions; unit, flow-role, limit-name and reason registries; description/steps vocabulary; RFC 9457.
Shaped by accidents: registry endpoint/door/channel vocabulary; `actions.json` and gap kinds; the served-snapshot and strict-fields mechanism; scenario tree as 18 MB package data; Parquet table and cursor protocol; the ten-pin scheme; `schemas/spec/` placeholder.

## 13. Not verified

- Whether the pinned rev `d8ffbc5` and sdk's `33e1a1d` are ancestors of the clone's HEAD (shallow clone; `git cat-file` fails on `d8ffbc5`).
- sdk and website internals beyond pin mechanics: whether sdk TS or website reimplement spec1 (not checked); website's use of `proxyCodes.ts` and component fixtures was only seen by file name.
- The full text of `core.py` (read to line 140 plus the pipeline functions), the frame-grammar rules after "Cell domains", the full client-contract Scenarios and Rules sections, and the contents of components and provenance-docs schemas.
- Whether `registries/codes.json` entries each correspond to a live raise site in apis (the apis pin comment says some do not map as the registry's schema is older than a code's door).
- The exact tally of "about 60 route patterns" in the registry README and "about 50 endpoint values": the schema enum was not counted.
- Pipelines consumers: no pipelines repo is in the clones, so pipeline use of spec-kit is unverified.
- Registry counts were computed from `codes.json` with a script (278 entries, 798 mappings by both channel and surface).
