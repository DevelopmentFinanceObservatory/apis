# A7: Presentation API and Skills API

Scope read: `src/presentation_api/` (README, `app.py`, `routes.py`, doors, `share_slots.py`, `newest_frames.py`), `src/presentation_store/` (README, `store.py`, `provider.py`, migrations list, `shares.py` and `frame_store.py` in part), `src/skills_api/` (all), `packages/dfo-data-tools/src/skills_index/` (`shared.py`, `types.py`, `match.py`, `build.py` skimmed), `assembler/pipeline/write.py`, `assembler/ports.py`, `assembler/write_token.py`, `docs/conformance-presentation-api-v1.md`, `docs/reference.md` sections. Consumers read in `/home/user/developmentfinanceobservatory/{ai,website}` by grep and spot reads. "Read" means I read the code. "Inferred" is marked.

## 1. Purpose

**Presentation** (`/api/presentation`, gated by `DFO_PRESENTATION_SURFACE`, `src/dfo_apis/app.py:186`) stores and serves "cards": a chart, stat card, bar chart, table, note or source card drawn from a dataset frame by a typed *intent*. A caller posts an intent; the service resolves it against a frame, validates it against the spec-kit component catalogue, mints a self-contained envelope (every resolved point, provenance, description), stores it as an append-only revision, and returns it. A second family, "shares", publishes one or more cards under a short public id (`/s/<id>`), either as a snapshot or as a live share that re-draws on newer data. It also exposes frame inspection (dimensions and values of a frame) so a client can build a valid intent, the catalogue release (schemas, limits, retry modes), and a data export (zip/CSV/XLSX/Parquet) for any revision.

**Skills** (`/api/skills`, gated by `DFO_SKILLS_SURFACE`) serves a catalogue of "agent skills" (Markdown guidance bundles: `SKILL.md` plus reference files) that are stored as `AgentSkill` and `AgentSkillReference` nodes in the Data Commons graph. It is read-only, four routes, no storage of its own. It reads an in-memory index (`skills_index.SharedSkillsIndex`) that Search also uses to attach skill matches to search results.

Verdict in one line each:
- Presentation is a back end for one product (the website's chart/canvas/share feature and the AI service's `chart` tool), not a general-purpose API. Its public footprint is narrower than its route list (section 4).
- Skills is a small, clean, read-only catalogue endpoint whose only real consumer is the AI service's MCP layer. It is served here because the index is built from the graph client Search already owns.

## 2. Contract inventory

### 2.1 Presentation routes (21 registered, read from `routes.py:68-90`, `doors/*.py`)

Common to all: RFC 9457 problem bodies with `code`, `retryable`, `retry_mode`; headers `x-dfo-trace-id`, `x-dfo-commit`, `Server-Timing` (platform). Bodies on writes are `JSONResponse` built by hand with `response_model` only used for OpenAPI documentation on some routes (`components.py:615-617`, `meta.py:37`). Status codes below are from the README tables and `codes.py`; "(code)" means verified in the door code, "(doc)" means from README only.

Auth legend: **open** = no credential; **id** = possession of the unguessable id grants read; **wtok** = `x-dfo-write-token` header; **principal:X** = shared-secret header `x-dfo-principal` matching a configured secret with grant X (`datasets_api/principals.py`); **quota** = spends the caller's daily allowance (`resolve_caller`, `dfo_platform/caller.py:370`).

| # | Method path | Request | Success response | Statuses and problem codes | Auth | Caching |
|---|---|---|---|---|---|---|
| 1 | `GET /healthz` | none | `{status, build, capability_version}` (`meta.py:24`) | none specific | open | platform default |
| 2 | `GET /capabilities` | none | `{capability_version, catalog_version, build}` (`meta.py:37`) | none | open | `public, max-age=300` via `freeze_public_json` (`meta.py:32-35`) |
| 3 | `GET /release` | none | catalogue release: `catalog_version, schema_version, member_types, constraint_ids, retry_modes, envelope_schema, component_schemas, intent_schemas_tolerant, minimal_intents, limits` (`release.py:41-54`) | none | open | none set (plain `JSONResponse`, `release.py:75`) although the document is a pure function of the baked release |
| 4 | `GET /frames/{spec_id}/{content_version}?dimension&query` | path ids format-checked (`frames.py:212-213`) | structural view, one dimension's values, or filtered view (`FrameViewResponse`) | 400 `request_invalid`; 404 `frame_unavailable` (causes `unknown, expired, revoked, quarantined, ops_unsupported, missing_rendering, digest_mismatch`); 503 `service_unavailable` (pool full or store down); 504 `timeout` (doc) | open | none set |
| 5 | `GET /frames/{spec_id}?dimension&query` (bare id) | `spec_` + 32 hex only (`frames.py:231`) | same body plus `spec_id`, `content_version` actually read | as 4, plus 400 `binding_invalid` for an enrichment dimension; 503 retryable when version still building | open | none set |
| 6 | `POST /components` | `{intent, composition_id?, write_token?}` closed body; header `x-dfo-write-token` only when joining an existing composition (`components.py:621-624`) | 201 `{component_id, revision, catalog_version, composition_id, composition_revision, changed, fact_summary, resolved_payload, period_*, affordance, write_token, composition_write_token?, retention}` (`components.py:660`) | 400 `schema_invalid, binding_invalid, constraint_violation, request_invalid, resource_exhausted`; 404 `frame_unavailable, not_found`; 403 `write_refused`; 422 `unsupported_schema_version`; 429 `allowance_exhausted`; 503 `release_mismatch, service_unavailable`; 500 `internal_error` (doc, `codes.py`) | open to create; **quota** (card limit, default 500/day/caller, `publish` principal exempt, `components.py:597-611`); wtok only for joining a composition | not cacheable |
| 7 | `PATCH /components/{component_id}` | `{intent (a partial patch), composition_id? (refused)}`; `x-dfo-write-token` | 200 write reply (no `affordance`, no token) | as 6, plus 403 `write_refused` for missing or wrong token; 409 `edit_conflict` | **wtok** + **quota** | not cacheable |
| 8 | `GET /components/{component_id}?revision=N` | `revision >= 1` | 200 read reply with `stored_intent`, `fact_summary`, `resolved_payload`, `period_*`, `retention` (`components.py:694-712`) | 404 `not_found`; 400 `request_invalid`; 503 `release_mismatch` | **id** (capability URL) | none set, although a pinned revision is immutable |
| 9 | `GET /components/{id}/revisions/{rev}/data?format=csv\|xlsx\|parquet&bundle=true` | | zip bundle by default (`README.md`, data file, `codes.csv`, `SOURCES.md`, `CITATION.cff`, `datapackage.json`), `Content-Disposition` (`component_data.py:96-144`) | 404 `not_found` (also for note and source cards); 400; 503 | **id** | `private, max-age=3600` (`component_data.py:49`) |
| 10 | `POST /components/{id}/revisions/{rev}/render` | `{frame:{spec_id, content_version}}` | 200 read-shaped body drawn on that frame; appends nothing | 403 `refresh_not_permitted`; 409 `render_target_mismatch, edit_conflict`; **422** `binding_invalid, constraint_violation`; **409** `frame_unavailable, release_mismatch, resource_exhausted` (statuses differ from the write routes, `codes.py` docstring); 503 | **principal:refresh** (`LIVE_REFRESH_PRINCIPAL`) | `no-store` (`render.py:348`) |
| 11 | `GET /components/{id}/revisions/{rev}/render/data?spec_id&content_version&format&bundle` | | export drawn on that frame | as 10 | **principal:refresh** | `no-store` (`render.py:397`) |
| 12 | `POST /shares` | `{cards:[{component_id, revision}] (max 24), latest (required bool), title?, kind?, payload? (<=10 MiB), write_token? (shw_)}`; caller headers | 201 `{id, url, embed_url, data_urls, write_token, revision, latest}` | 400 `request_invalid`; 404 `not_found, frame_unavailable`; 413 `payload_too_large`; 429 `allowance_exhausted` (share or pin limit); 503 `service_unavailable` (pin budgets, copy claims) | open + **quota** (share limit 250/day, pin limits) | `no-store` (`shares.py:829`) |
| 13 | `GET /shares/{share_id}` | | `{id, kind, mode, title, revision, slots:[{slot, card, data_url}], payload, created_at}` | 404 `not_found` (also after take-down) | **id**, `ACAO: *` | none documented beyond CORS |
| 14 | `PUT /shares/{share_id}` | `{cards}`; wtok | 200 `{id, url, embed_url, data_urls, revision, latest}` | 403 `write_token_required, write_token_invalid`; 409 `share_not_replaceable, edit_conflict`; 429 | **wtok** + quota (pin only) | `no-store` |
| 15 | `DELETE /shares/{share_id}` | wtok | 204 (204 again once down) | 403 token codes | **wtok** | none |
| 16 | `POST /shares/{share_id}/snapshot` | wtok | 200 body of 14 with `latest:false` | 403; 409 `edit_conflict`; 429 | **wtok** + quota | `no-store` |
| 17 | `PUT /shares/{share_id}/import` | website export line plus `write_token_sha256` | 201 `{id, imported:true}` or 200 `imported:false` | 403 `share_import_not_permitted`; 409 `share_id_taken`; 400; 404; 413 | **principal:share_import** (`PRESENTATION_SHARE_IMPORT_PRINCIPAL`), checked before body read (`shares.py:604`) | `no-store` (`shares.py:1046`) |
| 18 | `GET /share-sample?limit&created_after&created_before` | | `{shares:[{share_id, kind, mode, created_at, slots}]}` random sample | 403 `verify_not_permitted` | **principal:verify** (`VERIFY_PRINCIPAL`) | not cacheable |
| 19 | `GET /shares/{share_id}/history?limit&before` | | `{id, served:[{slot, component_id, revision, frame, rendering, first_served_at, retention, fetchable}], next}` keyset-paged | 404; 400 | **id**, `ACAO: *` | `no-store` (`shares.py:1090,1138`) |
| 20 | `GET /shares/{share_id}/slots/{slot}?spec_id&content_version&component_id&revision` | | the slot's card drawn on the served frame, plus `frame`, `retention`, freshness; `x-dfo-freshness`, `x-dfo-checked-at` | 404 `not_found, frame_not_served`; 410 `frame_expired`; 400; 503 | **id**, `ACAO: *` | strong `ETag`, `If-None-Match` gives 304 (`shares.py:1203-1268`); live `no-cache`, snapshot and named-frame `public, max-age=300` (`shares.py:417-422`) |
| 21 | `GET /shares/{share_id}/slots/{slot}/data?format=json\|csv\|parquet(\|xlsx)&bundle&frame params` | | rows behind the slot's card | as 20 | **id**, `ACAO: *` | as 20 |

Notes on the table:
- The path prefix is `/api/presentation`. Public CORS (`ACAO: *`) is granted only on the four `public_paths` (`shares.py:1840-1842`): rows 13, 19, 20, 21.
- Row 21: the README says `format` is `json`, `csv` or `parquet` (README line 90); the route description adds `xlsx` and `bundle=true` (`shares.py:1809-1830`). Docs differ from code.
- Row 17 is the only route that exists for a one-off migration job (website share export). It stays registered after the migration is done.
- Row 18 exists only for the "replay probe" (a verification job); another operational route on a public surface.
- Statuses per code differ by endpoint (`binding_invalid` 400 on write, 422 on render; `resource_exhausted` 400 vs 409; `frame_unavailable` 404 vs 409 vs 503 by cause). The registry binds status by endpoint name (`presentation.write`, `.render`, `.shares`...), `routes.py:59-81`. This is a deliberate design with a real client cost: the same code means different statuses.

### 2.2 Skills routes (4 registered, `skills_api/doors/*.py`)

| # | Method path | Request | Success | Statuses and codes | Auth | Caching |
|---|---|---|---|---|---|---|
| 1 | `GET /api/skills/healthz` | none | `{status, build, capability_version: "skills_<16hex>"}` (`doors/health.py:23`) | none | open | platform |
| 2 | `GET /api/skills` | none | `{skills:[{id, name, description, frontmatter, frontmatter_text, content_version, url, attached, excluded, statvar_count, statvar_count_truncated, warnings, resources:[{path,size,digest,media_type}]}], warnings}` ordered by id (`doors/list.py:36-43`) | 503 `service_unavailable` retryable, if first index build not done within 30 s | open | strong `ETag`, `Cache-Control: public, no-cache` (`deps.py:93`), 304 on match; bodies memoised per index generation (`doors/_response_cache.py`, 8 MiB per door per README) |
| 3 | `GET /api/skills/{skill_id}` | `skill_id` segment, max 512 chars, not a reserved name | list entry plus `content_text` (the `SKILL.md`) | 400 `request_invalid` (pointer `/skill_id`); 404 `skill_not_found`; 503 | open | as 2, key per skill id |
| 4 | `GET /api/skills/{skill_id}/resources/{path}` | `path` max 512 chars, matched exactly against the manifest | `{skill_id, path, size, digest, media_type, content_text}` | 400; 404 `skill_not_found` or `skill_resource_not_found`; 503 | open | as 2 |

Skills has no `capabilities` and no `json-schema` route and no write route. Auth is nil: it serves graph-derived Markdown verbatim to anyone. The trust boundary is documented as an external assumption: "graph-write access to `AgentSkill` and `AgentSkillReference` nodes is restricted to the approved publishing pipeline" (`skills_api/README.md`, Trust boundary section). Nothing in this repo verifies it (stated by the README itself, and the read path drops `provenanceId`).

## 3. Concepts and vocabulary

Defined from code. Where a term collides with another surface, it is flagged.

| Term | Definition in this code | Notes and collisions |
|---|---|---|
| **frame** | A materialised dataset version addressed by the pair `FrameRef(spec_id, content_version)` (`assembler/ports.py:51`). `spec_` ids are dataset definitions and `ops_`/`ocv_` ids are derived (analysis) frames. `LiveFrameStore.load` (`presentation_store/frame_store.py:1379 _resolve`) reads the version record and the canonical Parquet frame from the Datasets artefact store (`datasets_api.render.servable_frame_location`) and builds a "frame1 document" (`materialise.formats.canonical_frame_document`). | **Same concept as the Datasets API frame** (same ids, same stored artefacts, same version records) and the `materialise` frame (it is `materialise`'s output). It is not a separate "frame" resource owned by Presentation. Presentation's own `frame_store` is an adapter that reloads, labels and caches the Datasets frame (64 MiB LRU). A "frame view" (`/frames/...`) is a Presentation-specific read model over it (dimensions, values, `holds_null`, `plural`, `selects_per_period`). Also "frame1" is a separate media type (`FRAME1_MEDIA_TYPE`). |
| **intent** | The request document: `{type, frame_ref, select, window, order, scale, range, change, title ...}`. Six `type` members: `line_chart, stat_card, bar_chart, table, note_narration, source_card` (`assembler/catalogue/__init__.py:24`). The JSON Schemas come from `dfo_spec_kit_components` (tolerant intent schemas served on `/release`). A revise sends a partial intent merged onto the stored one. | "intent schema" = per-type schema, `minimal_intents` gives the smallest legal one. |
| **binding / select** | `select` maps dimension to value or list of values; the assembler binds it to frame rows and resolves "observation groups" (`series`). `binding_invalid` is the refusal when a select cannot bind, carrying `alternatives`. `assembler/resolve.py`, `select.py`. | "series", "observation group", "coordinates" are used interchangeably. "binding" is also used loosely for the data-to-component link. |
| **component** (`cmp_<ULID>`) | The stored resource: one card, with append-only revisions (`presentation.component`, `component_revision`). | Called "card" in shares and in `harness`, "component" in the API paths, "draft" in store errors (`DraftNotFound`, `draft_lease`). Three names for one thing. |
| **revision** | Integer from 1 per component. Row `(component_id, revision)` holds `stored_intent`, `resolved_payload` (the envelope), `series_coordinates`, `catalog_version`, `schema_version`, `formatter_profile`, `frame_rendering` (`0003`, `0005`, `0010`, `0011`). Append-only; a no-op revise appends nothing (`write.py:379-391`). | Shares, compositions and slots also have their own revision counters. Four independent revision sequences in one service. |
| **catalog version / release** | Version of the spec-kit component catalogue (example `2026.8.0`), loaded by `BakedReleaseRegistry` from package data and digest-verified (`assembler/catalogue/__init__.py`). The surface "pins" one release at startup. `capability_version` is a hash over the release document, the intent grammar and the refusal surface (`version.py`). | **Name collision**: `/api/presentation/release` is the component catalogue release; the platform also has `graph_release` (the Data Commons graph release, `GRAPH_RELEASE_URI`) and the Datasets "release". The Presentation `request_scope` binds both (`app.py:164-168`). A reader of "release" cannot tell which. |
| **envelope / resolved_payload** | The stamped, schema-validated JSON stored per revision: `{schema_version, catalog_version, component_id, revision, provenance, component, description?}`. Self-contained: all resolved points are inside, so a renderer needs no frame read. | Stored per revision, so every reader sees the exact historical bytes; a "remint" tool exists for operators (`write.py remint_component`). |
| **composition** (`cps_<ULID>`) | A group of components with an append-only `blocks` revision log (`presentation.composition(_revision)`). Created by `composition_id:"new"` on a component create, which returns a `cpw_` write token. | I found no consumer sending `composition_id` (grep of `ai` and `website`; `ai` mints its own `cps` ids for its studio composition, `harness/turn/conversation/state.py:1465`, which are a different thing). Likely unused by clients. The write path hard-codes `actor="model"` (`write.py` CompositionAppend). Inferred unused. |
| **share** (8-char id) | Publishing handle over cards: `kind` in `card, canvas, conversation, search`, `mode` in `live, snapshot`, ordered `slots`, a website-owned opaque `payload` JSON up to 10 MiB, `write_token`. Tables `share, share_revision, share_slot, served_frame, share_slot_check` (`0012`-`0020`). | A share is the website's `/s/<id>` page record, so the service stores website payloads it never interprets (`payload` "website-owned JSON", README line 85). Strong product coupling. `owner` column is "left NULL" (store README). |
| **slot** | Position n in a share revision; holds one card revision (or empty) and the frame it draws. Empty slots keep their URLs. | |
| **write token** | Bearer secret returned once at create; prefixes `cmw_` (component), `cpw_` (composition), `shw_` (share). 128 random bits; only unsalted SHA-256 is stored (`assembler/write_token.py:1-12`). Client may mint its own (22 url-safe chars) to make the create idempotent. | Section 5. |
| **caller** | The identity a daily limit is charged to: kind `address`, `account`, `conversation`, named via `x-dfo-caller` plus a vouching principal, or via `X-Forwarded-For` hashed with `DFO_CALLER_HMAC_KEY` (`dfo_platform/caller.py:370-392`). | Shared with Datasets. |
| **principal** | Shared-secret header value with a `Grant` (`publish, pin, refresh, share_import, verify`) (`datasets_api/principals.py`). | Defined in `datasets_api`, used by Presentation. |
| **skill** | A directory-shaped bundle: a `SKILL.md` with YAML front matter (`name == id`, `description`) plus up to 50 Markdown reference files, authored in the external `skills` GitHub repo, published as graph nodes, indexed and served here. `id` is the dcid minus `skill/`. | Not an API "skill" in the OpenAPI sense. It is agent guidance text, with a graph "reach" (which ontology nodes or provenances it applies to). |
| **reach / attachment / breadth** | A skill's arcs `skillAppliesTo` (ontology node: tuple member, constraint property or value) and `skillAppliesToProvenance`; `statvar_count` is the breadth; `attached` and `excluded` flags (`skills_index/types.py`, README). | |

### 3.1 How the Presentation resources relate

```
                catalogue release (spec-kit, baked, pinned)  --- catalog_version, schema, limits, retry modes
                                   |
 Datasets frame (spec_|ops_, content_version) <--- frame_ref --- INTENT (typed, 6 members)
        ^   (dataset_store + artefacts)                              |  write_component (assembler)
        |                                                            v
        |                         COMPONENT cmp_  --1:N-->  REVISION (append-only)
        |                              |  \                  stored_intent, resolved_payload(envelope),
        |   (pin when a share          |   `-- cmw_ token     series_coordinates, frame_rendering
        |    first includes it)        |       (sha256)
        |                       0..1   v
        |                      COMPOSITION cps_ --1:N--> composition_revision(blocks[{component, revision}])  cpw_ token
        |
        +---- SHARE (8-char id, kind, mode, shw_ token, payload) --1:N--> share_revision --1:N--> SLOT --> (component, revision, frame)
                                                                                 \--> served_frame timeline, share_slot_check (live freshness cache)
```

A component belongs to at most one composition, fixed at create. A share points at component revisions by value (component id and revision), not by id of a card inside the share's own store. "Card" is the user-facing word for a component revision shown in a slot.

## 4. What job the API does, and for whom

Callers found (read in sibling clones):
- **Website** proxies only two Presentation sub-trees publicly, `presentation/components` and `presentation/shares`, as `/api/v1/presentation/...` (`website/src/lib/proxy/surfaces.ts:11-17`; dirs `website/src/app/api/v1/presentation/{components,shares}`). Its OpenAPI document drops "the skills API and the rest of the presentation API, which the site does not proxy" (`website/src/lib/proxy/openapi.ts:11-14`). So `frames`, `release`, `capabilities`, and the render routes are not on the public host. The website reads components for Studio (`website/src/app/api/presentation/components/[id]/route.ts`), and `website/src/lib/chat/apisShares.ts` is the single module that calls the share routes (create, read, history, snapshot, delete, slot card, slot data). The website also calls render with the live-refresh principal (README line 496).
- **AI service**: `presentation-mcp` (`ai/services/presentation-mcp/.../assembler/client.py`) implements an `Assembler` over this API for tools `write_component` and `describe_frame`, loads `/release` at startup to build its tool schema, and mints the `cmw_` token itself for idempotent creates. The public MCP `chart` tool (`ai/services/harness/src/harness/public_mcp/tools/chart/run.py`) drives it (it handles `write_token` and `component_id` on revise, `run.py:739-751`). `ai` also uses the render routes with the live-refresh principal and the `publish` principal (card limit exempt).
- **SDK**: no Presentation client found in `sdk` (grep returned nothing). The client contract in spec-kit (`dfo_client_contract/served/openapi.json`) does include these paths.
- **Skills**: consumed by `ai/services/data-mcp/src/data_mcp/skills/{client,extension}.py`, which probes `/api/skills/healthz` and serves skills over MCP (the `get_skill` tool, Skills-over-MCP extension). Not proxied by the website, so not reachable on the public host.

Conclusion (verified for routes and consumers, inferred for intent): Presentation is a back end for the chart/card/share product feature. Its design centre is "an LLM or the website stores a validated card, and the site can later re-draw it on fresh data and share it". Parts that look general (frames, release, capabilities) are the tooling an LLM tool bridge needs to author valid intents. It is not a general "chart rendering API": no pixels, no layout, no image output; the output is a validated JSON envelope for the website's renderer, and the `/share-sample` and `/import` routes are internal operations of the website's product.

## 5. Write model and auth

### 5.1 Mechanism (read)

1. **Create is unauthenticated.** `POST /components` needs no credential. Abuse control is the per-caller daily `card` allowance (default 500; `DATASETS_CARD_DAILY_ALLOWANCE`), spent through `spending()` around the write and refunded on failure (`components.py:597-611`, README line 218). A caller holding the `publish` principal (`ai`) spends none. Share create spends the `share` limit (250/day) plus `pin` limits and two shared pin budgets (`DATASETS_PIN_DAILY_MAX`, `DATASETS_PIN_OPEN_DAILY_MAX`).
2. **Read is a capability URL.** The ULID `cmp_`/`cps_` id grants read of every revision (48-bit time plus 80 random bits, `presentation_store/ids.py`). Shares: 8-char `[A-Za-z0-9]` id, about 47.6 bits, and public CORS on reads. No enumeration route except `/share-sample`, which is principal-gated.
3. **Write is a bearer token** returned once (`cmw_`+22 chars). Stored as unsalted SHA-256 (`0007_write_token.sql`, `assembler/write_token.py`). A revise sends it as `x-dfo-write-token` and the check runs before any frame work (`write.py:192-198`, `_require_write_token` at `write.py:580`). A pre-0007 draft has no digest and refuses every write (`write_refused`).
4. **Idempotent create.** The client may send its own `cmw_` token as body `write_token`; a unique index (`0008_idempotent_create.sql`, `component_write_token_sha256_key`) plus `create_request_sha256` (SHA-256 of RFC 8785 canonical JSON of `{intent, composition_id}`) makes a retry replay the first reply without re-resolving the frame or spending allowance (`write.py:199-206`, `components.py:635-650`). Two racing creates with one token serialise on the unique index (`WriteTokenInUse` then `_replay_create`, `write.py:421-431`). Shares do the same with `shw_` (`0015_share_create_token.sql`).
5. **Revisions, not ETags, for versioning.** Each revise reads the head, builds a candidate (the expensive frame-load-and-mint) outside the transaction, then opens a store transaction that locks `SELECT ... ORDER BY revision DESC LIMIT 1 FOR UPDATE` on the head revision (`store.py:394-397`), and if the locked head differs from the one the candidate was built on, rebuilds the candidate against the new head ("rebase", `write.py:342-358`). `component_revision (component_id, revision)` is unique, so a lost race becomes `EditConflict` (409, `refresh_then_retry`) (`store.py:629-662`). Components in a composition lock the composition row first, then the component (`store.py:343-376`), "composition before component".
6. **A PATCH is a merge** onto the head, not a replace; object fields such as `window` and `order` are merged as one object and `null` clears (README lines 459, 463).
7. **Share replace** locks the share row `FOR UPDATE`; `replace_share(share_id, revision, cards)` takes the expected latest revision and raises `EditConflict` if it moved (`presentation_store/shares.py` around 594, 640; store README). Snapshot conversion refuses `edit_conflict` if the share was replaced meanwhile (README line 105).

### 5.2 Concurrency control: what is and is not there

- There is **no client-visible precondition**. No `ETag` or `If-Match` on components; no `revision` field in a PATCH body ("revise from revision N"). I searched `presentation_api`, `presentation_store` for `If-Match` and found none (ETag exists only on share slot reads and on Skills). A client PATCHing "the card I last saw" will silently merge onto whatever head exists. Verified by grep and by `ComponentBody` having only `intent` and `composition_id` (`conformance C11`).
- Server-side serialisation by row lock plus unique constraint is sound for integrity. Inferred detail: README says "two overlapping revises of a standalone component leave one refusing `edit_conflict`" (README line 463) while the code rebases when the head differs after the lock. Both are consistent if Postgres's `ORDER BY ... LIMIT 1 FOR UPDATE` re-check returns the old head after the wait, so the insert then collides on `(component_id, revision)`. I did not run it.
- Read replies for components carry no `ETag` or `Cache-Control` even though a revision-pinned read is immutable and the envelope is append-only; the JSON key order from JSONB differs from the create reply order ("A consumer that compares or hashes the bytes should canonicalise first", README line 319).

### 5.3 Compared with the Datasets "first-party principal" model: confirm or correct

The premise "two auth models in one service" is true but incomplete. There are **three** mechanisms and the first-party-principal one is shared, not Datasets-only:

| Mechanism | Where | Who it serves |
|---|---|---|
| (A) Capability URLs and bearer write tokens, minted per resource | Presentation only (components, compositions, shares). Grep of `write_token` finds it only in `presentation_*` and `assembler` (`src/`). | End users and LLM sessions, unauthenticated |
| (B) Shared-secret "principals" in `x-dfo-principal`, each with one `Grant`, constant-time compared, no per-caller identity | Defined in `datasets_api/principals.py`; used by Datasets (publish, pin, refresh, verify) and Presentation (render=`refresh`, import=`share_import`, share-sample=`verify`, card limit exemption=`publish`) | First-party services (website, `ai`, jobs) |
| (C) Caller naming for quota (`x-dfo-caller` + `x-dfo-caller-principal`, or hashed `X-Forwarded-For`) | `dfo_platform/caller.py`; used by Datasets and Presentation | Rate control |

What differs is the trust model. (B) authenticates a *service* with a static shared secret that also is its identity: "knowing the value is what admits a caller"; "Nothing in this service or in front of it sets, replaces or removes the header" (`principals.py` docstring; README line 496). There is no rotation story visible, no per-caller audit identity beyond a hash label (`Principal.label`), and the same secret value is shared by the website and `ai` for `refresh`. (A) authenticates a *resource* with a per-resource secret. They are orthogonal rather than conflicting: (A) gives users write access to what they made with no accounts; (B) gates privileged server-to-server actions. The cost is that a client must learn three vocabularies (token, principal header, caller header) and the website's proxy forwards `Authorization` "upstream unread" (`app.py` docstring), so the API-key scheme the website documents in its OpenAPI is not enforced here at all (the platform's `security` is empty on this side; the website declares an optional API key "when dfo-apis's own sets none", `openapi.ts`).

Correction to the brief: the share routes' owner concept is vestigial here: the schema has `owner` ("left NULL", store README) and the website keeps the owner's token in its own `share_token` table (`apisShares.ts`). There is no user identity in this service.

## 6. Boundary with Datasets (coupling)

Verified by import scan of `src/presentation_api` and `src/presentation_store`:

- **Shared tables/storage**: Presentation has its own Postgres **database** `presentation` (default `PRESENTATION_STORE_DATABASE`, `presentation_store/connection.py`), own pool (size 2) and runtime DB user. It reads Datasets' tables through `dataset_store` (version records, snapshots: `dataset_store.snapshot.read_servable_version`) over a *second* connection pool, `PRESENTATION_STORE_RUNTIME_DB_USER` and `DATASET_STORE_RUNTIME_DB_USER` both required (README config table). It **writes into the Datasets database**: pinning a frame inserts into `datasets.artifact_reference` with `reference_kind="presentation_draft"` via `ArtifactReferenceWriter` and promotes artefacts from the working bucket to the pinned bucket (store README "pin" steps; `DATASETS_ARTIFACT_BUCKET_PINNED` is a Presentation config var). `list_orphaned_presentation_references` (`store.py:408`) exists so Datasets can reconcile references against Presentation's DB: a cross-database referential contract with no foreign key.
- **Shared code**: 36 distinct `datasets_api.*` modules and 8 `dataset_store.*` modules are imported by the two Presentation packages. Examples: `datasets_api.allowance`, `principals`, `live_refresh`, `door_executor`, `shutdown`, `backpressure`, `config` (platform-like utilities that live in the wrong package); `datasets_api.recipe_store`, `reference_store`, `description_store`, `manifest`, `manifest_models`, `render`, `retention`, `retention_admission`, `exports`, `artifact_delivery`, `derived`, `analysis`, `analysis_roots`, `operations.renewal`, `doors.refresh`, `doors.analysis`, `doors.definition`, `doors.publish` (domain internals). Presentation's response model imports `datasets_api.manifest_models.RetentionModel` (`models.py:15`). Presentation therefore cannot be built or deployed without Datasets' code, and `reference.md` understates it ("Reads from `presentation_store` and `dataset_store`", `docs/reference.md:73`).
- **Calls through an interface, in process**: live share slots ask Datasets for newer data through `NewestFrames` (`newest_frames.py`), implemented by `DatasetsNewestFrames(datasets.cell, running=datasets.running_analyses, ...)` which wraps `answer_frame_refresh` and the analysis runner, wired in `dfo_apis/app.py:129-162` with a `DatasetsLink` (the Datasets surface's `DepsCell` and `RunningAnalyses`). This works only when the Datasets surface is mounted in the same process; otherwise live slots "serve their cards' frames as stale". Also the bare `spec_id` frame route and bare-`frame_ref` create resolve through it, so they refuse `frame_unavailable` without Datasets. So the "interface" is a Python protocol over in-process objects, not HTTP and not versioned.
- **Render acceptance rule** reaches into Datasets semantics: `datasets_api.doors.refresh.refresh_can_answer` decides which frames may stand in for a stored one; a derived frame is accepted when the recipe store has recipes with the same `normal_form_hash` (README lines 498-504).
- **Shared allowance ledger and principals**: the same `SharedAllowanceLedger` object counts Datasets and Presentation limits per caller; Presentation passes `allowances=` into both doors (`app.py:131,167`).

Verdict: not a clean boundary. Presentation is a second application layer on the Datasets store: shared code, writes into the other database, and in-process object calls. The only clean seam is the `assembler.ports` Protocols (`FrameStore`, `RevisionStore`, `ReleaseRegistry`, `VocabularySource`, `ports.py:283-461`) that keep `assembler` free of both stores.

## 7. Conventions compared with Search, Datasets and Graph

(Search, Datasets and Graph facts are from grep of route registrations, not a full read; A1 to A6 own those.)

| Convention | Search | Datasets | Graph | Presentation | Skills |
|---|---|---|---|---|---|
| `healthz` | yes (platform) | yes (`doors/meta.py`) | `/api/graph/healthz` | `/api/presentation/healthz` | `/api/skills/healthz` |
| `capabilities` | `/api/search/capabilities` (`search/engine/app.py:1466`) | `/api/datasets/capabilities` (`meta.py:493`) | `/api/graph/capabilities` | `/api/presentation/capabilities` (3 fields only) | **none**; `capability_version` only inside `healthz` |
| `json-schema` | `/api/search/json-schema` | `/api/datasets/json-schema` | `/api/graph/json-schema` | **none**. The schema is partly served by `GET /release` (envelope and component schemas) and by FastAPI's OpenAPI | **none** (wire schemas are hashed into the capability version, `version.py:67-74`, but not served) |
| code registry `/codes/{code}` | platform-wide | | | platform-wide; Presentation merges two catalogues (`merge_catalogues(PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE)`, `app.py:196`) | `SKILLS_CODE_CATALOGUE` |
| capability version | yes | yes | yes | hash over release doc plus grammar plus refusal surface (`version.py`) | hash over refusal bodies, warning catalogue, wire schemas (`skills_api/version.py`) |
| conformance doc | `docs/conformance-search-api-v1.md` | `conformance-datasets-api-v1.md` | none found in `docs/` | `conformance-presentation-api-v1.md` (174 lines, "Last verified 2026-10-03") | none |
| refusal status source | literal statuses in classifiers, swept against registry (conformance doc line 150-151) | | | status from registry by endpoint (`presentation.write` ...), startup check `check_endpoint_exemplars` | same registry approach |
| door/composition style | doors | doors | doors | five doors (`meta, components, frames, release, shares`) plus `render` and `component_data` sub-routers hung on the components door | four doors |
| `retry_mode` on every problem body | ? | ? | ? | yes (`with_retry_mode`, `app.py:197`) | `retryable` only |
| path style | `/api/search/...` | `/api/datasets/...` | | `/api/presentation/...`; ids in path; mixed nouns (`share-sample` outside `/shares`, deliberately, `routes.py:57-58`) | `/api/skills/{id}/resources/{path}` |
| HTTP caching | | | | mostly none set; strong ETag only on share slot reads | strong ETag + `public, no-cache` on every 200 (the most uniform in the service) |

What is actually different from the other three:
- Presentation and Skills are **mutable-resource-less versus mutable-heavy** respectively: Skills is the only surface that does cache validation properly; Presentation is the only one with writes keyed by capability tokens and the only one with public CORS on specific `public_paths`.
- Both depart from "healthz plus capabilities plus json-schema" in different ways: Presentation has no `json-schema` but ships schemas through `/release` (richer than the others, and a different shape from `json-schema`); Skills has neither document.
- Presentation's capability document is a 3-field object (`meta.py:38-42`) while the others' document door liveness, limits and kinds (`docs/reference.md` Graph row: "Door liveness, kinds, input limits, and the data builds in use"); it is not the same kind of document under the same name. The route that carries the equivalent content is `/release`.

## 8. Internal structure and traces

### 8.1 Presentation layout

```
dfo_apis/app.py (composition root, gated factories)       :129 build_presentation_surface, :186 _GatedSurface
presentation_api/app.py                                    :73  presentation_surface(...)  assemble doors, classify, lifespan, request_scope
   routes.py                                               route paths + ROUTE_ENDPOINTS (route -> registry endpoint)
   doors/meta.py, release.py, frames.py, components.py (+component_data.py, render.py), shares.py
   codes.py, refusals.py, version.py, models.py(913)       refusal catalogues, retry modes, capability hash, 38 response models
   share_slots.py(897), newest_frames.py(340), retention.py, stored_intent.py, path_params.py, vocabulary.py, live.py
presentation_store/  store.py(689) LivePresentationStore (RevisionStore adapter)
                     frame_store.py(2685) LiveFrameStore (FrameStore adapter): load, label, cite, cache, pin
                     shares.py(1315) LiveShareStore; share_import.py; card_pins.py; ids.py; migrate.py; connection.py; provider.py
assembler/ (packages/dfo-data-tools): pipeline/{write,candidate,render,export_component,describe_frame}, mint/*, resolve, select, bind, rolling, frame_view, reply, ports, catalogue
spec-kit packages: dfo_spec_kit_components (catalogue + schemas), dfo_descriptions (description schemas), dfo_frame_grammar, dfo_provenance_docs
```

Layering is a textbook hexagon at the `assembler` level (pure domain behind Protocols) and a ball of mud above it (doors import 36 `datasets_api` modules). The pipeline functions take every collaborator as an argument (`write_component(... frame_store, revision_store, release_registry, vocabulary_source, resolve_spec, clock)`, `write.py:116-128`), which makes them testable with `assembler.fakes`.

How Presentation uses the spec-kit packages (read lightly): `assembler.catalogue` loads schemas, intents, fixtures, constraint specs and a digest manifest from `dfo_spec_kit_components` package data (`catalogue/__init__.py:160`), verifies digests including the referenced `dfo_descriptions` schemas, and exposes an immutable `CatalogueRelease`. Wire shape and validation therefore live in spec-kit (a separate repo, pinned by git commit in `pyproject.toml:209-218`), and the `apis` code adds the assembler on top. The release the service serves is whichever the pinned commit baked.

### 8.2 Trace 1: `POST /api/presentation/components`

1. Router entry `create_component`, `presentation_api/doors/components.py:615-663`.
2. `_card_spender(request)` (`:597`) parses the principal (`allowance.principals.parse(request)`), skips quota if `publish`, else `resolve_caller` (`dfo_platform/caller.py:370`). Raises `CallerHeaderInvalid` or `CallerUnresolved` (500 `internal_error` when HMAC key unset).
3. If the intent's `frame_ref` is a bare `spec_id`, `resolve_bare_spec(spec_id, newest=newest)` runs on the `bare_reads` executor (`:635-650`), asking `DatasetsNewestFrames.newest_of_spec` (`newest_frames.py`) which re-enters Datasets code (`datasets_api.analysis_roots.newest_spec_version`) and may rebuild the dataset inline.
4. `_run(job)` (`:578-585`) submits to the door executor (bounded: `PRESENTATION_COMPONENTS_MAX_CONCURRENCY`=4, reject at saturation as `service_unavailable`), with `asyncio.wait_for` timeout 30 s and `frame_reads_bounded_by` to bound label reads.
5. `_spending_card` (`:603`) debits the ledger, refunded on exception.
6. `write_component` (`assembler/pipeline/write.py:116`): `_check_intent_size`, release pin, `_client_create` (token and request hash), token checks (`:185-198`), replay check (`:199`), `_with_resolved_frame_ref` (`:101`), mint token, `_write` (`:~300`).
7. `_write`: `allocate_component_id` (`store`), `_build_candidate` (`candidate.py:137`) which validates the intent against the tolerant schema, loads the frame via `FrameStore.load` (`frame_store.py:1379 _resolve`, 243 lines), resolves selects (`resolve.py`), draws, runs catalogue constraints, applies caps (8 line-chart series, 24 per component, 2 MiB envelope), builds the description from the version's description record and the vocabulary.
8. `revision_store.begin_write(...)` (`store.py:~280`) opens one Postgres transaction: inserts `presentation.component`, locks composition if any, returns a `_LiveWriteContext`.
9. Inside the transaction: re-check release not behind, rebuild candidate if head moved (`write.py:342-358`), `stamp_envelope`, structural no-op test, `ctx.append(record, composition_entry)` (`store.py:612-689`) inserts `component_revision` (and `composition_revision`), maps unique violations to `EditConflict`.
10. `build_reply` (`assembler/reply.py`), then `serialize_create_reply`, plus `retention` via `stated_retention` (a second Datasets read through `snapshot_reader`), returned as 201 `JSONResponse` (`components.py:659-661`). The token appears only here.
11. Errors: every `Refusal` exception goes through `classify_components_exception` (146 lines, `components.py:251`) wrapped by `replayed(...)`, then `combine_classifiers(classify_by_door(doors), request_validation_spec)` (`app.py:157`), then the platform `Envelope` renders RFC 9457 and `with_retry_mode` adds `retry_mode`.

### 8.3 Trace 2: live share slot read `GET /api/presentation/shares/{id}/slots/{n}/data`

`read_share_slot_data` (`shares.py:1355`) runs on the shares executor (own pool, 5 s admission wait, `SHARES_ADMISSION_WAIT_SECONDS`). It reads the share record, then `serve_on_slot_frame` (`share_slots.py:286`, 100 lines): a live slot consults `presentation.share_slot_check`; if `next_check_at` has passed, one read claims the check (`0016_share_slot_check_claim.sql`), asks `NewestFrames.newest` (in-process Datasets frame refresh or analysis runner), draws the card on the new frame through `assembler.pipeline.render_component`, falls back to the last good frame `stale` on transient failure, records a `served_frame` row when the slot's shown card or frame changes (`0017`-`0019`), computes a strong ETag over share state, mode, retention, freshness and (for a newer frame) release and vocabulary (`shares.py:1203`), and answers rows via `export_component_data` (`assembler/pipeline/export_component.py`, 906 lines). A GET therefore performs hidden writes (check claims, served-frame history) and can trigger a dataset rebuild. Cache: live `no-cache`, snapshot `public, max-age=300`.

### 8.4 Skills layout and trace

Layout: `skills_api/app.py` (`skills_surface`, 98 lines) composes four doors; `deps.py` holds the dependency slot, error types and `built_index`; `routing.py` the `dfo_skill_id` URL convertor (excludes `healthz`); `models.py` the wire models and `skill_summary`/`skill_body`; `version.py` the capability token. All index logic is in `packages/dfo-data-tools/src/skills_index/` (2,893 lines; `build.py` 1,460).

Trace `GET /api/skills/oda-concepts`: `get_skill` (`doors/fetch.py`) -> length check (512) -> `built_index(shared)` (`deps.py:48`) which awaits `SharedSkillsIndex.ready(timeout_s=30)` (`skills_index/shared.py`) -> `deps.fetch_cache.respond(generation=index, key=skill_id, build_payload=...)` (`_response_cache.py`): body and strong ETag memoised per index object, 304 on match -> `_build_response` looks up `index.skills.get(skill_id)`, raises `SkillNotFound` -> `skill_body` -> JSON. No I/O per request.

Index build: `build_index` (`build.py:950`): read the roster of `skill/` nodes (`_read_roster :219`), front matter and `SKILL.md` text (`_read_front_matter :273`, `_judge_skill_text :336`), references (`_read_references :449`, `_judge_reference :1038`), attachment targets (`_extract_targets :381`, `_classify_targets :1168`), reach and breadth with graph expansion capped by node budget (`_reach_and_breadth :900`, `_expand_by_counting_property :1318`), assemble (`_assemble_skills :535`, 163 lines), emitting `SkillsIndex` (`skills`, `node_to_skills`, `issues`, `failed_reads`). Bounds: 256 KiB per skill and per reference, 50 references, 128 MiB corpus, YAML depth 32 (README tables).

### 8.5 How the index is shared with Search

`SharedSkillsIndex` is a process-wide, reference-counted singleton (`dfo_platform.singleton.RefCountedSingleton`, `skills_index/shared.py`). Search's lifespan acquires it with the live graph client (`search/engine/app.py:1095`); the Skills surface then acquires the same object with `graph=None` (`skills_api/app.py:66`), so Skills **only works if Search is mounted first in the same process**. The refresh task builds once and then once per graph release swap (`graph_release` service `on_swap` callback; backoff retry after a failed read) and runs no timer (`shared.py` docstring). Search uses the index in `search/engine/assemble.py:171` (`with_skills`) via `search.engine.skills.match_spec_skills` and `skills_index.match.match_dcids` to put `resolved.skills` on a spec, and tags responses with `skills_index_unavailable`/`skills_index_incomplete` warnings which affect the response cache (`response_cache_keys.py:745-793`). The index package lives in `dfo-data-tools` so both can import it without Search importing Skills.

## 9. Dependencies

Presentation in: `assembler` (and through it `dfo_spec_kit_components`, `dfo_descriptions`, `dfo_frame_grammar`), `dfo_platform`, `datasets_api` (36 modules), `dataset_store` (8), `materialise` (formats, unit cells, provenance doc, graph), `description` (vocabulary, compose, steps, citation, facts, world_bank), `code_index`, `dc_graph`, `origin_catalogue`, `graph_release`. Storage: Postgres DB `presentation` (own pool) plus Datasets DB and GCS artefact buckets (working and pinned) read and written. Config: `DFO_PRESENTATION_SURFACE`, `PRESENTATION_COMPONENTS_MAX_CONCURRENCY` (4), `_TIMEOUT_SECONDS` (30), `PRESENTATION_FRAMES_MAX_CONCURRENCY` (4), `PRESENTATION_FRAMES_BARE_MAX_CONCURRENCY` (2), `PRESENTATION_STORE_RUNTIME_DB_USER`, `DATASET_STORE_RUNTIME_DB_USER`, `DATASETS_GRAPH_BASE_URL`, `UN_GRAPH_BASE_URL`, `ORIGIN_CATALOGUE_URI`, `DATASETS_SDMX_BASE_URL` (required by Presentation only because it reuses `DatasetsSettings`, `config.py` docstring), `DATASETS_ARTIFACT_BUCKET_WORKING`/`_PINNED`, `DFO_PUBLIC_SITE_URL`, `LIVE_REFRESH_PRINCIPAL`, `PRESENTATION_SHARE_IMPORT_PRINCIPAL`, `VERIFY_PRINCIPAL`, `DATASETS_PRINCIPAL_HEADER`, `DATASETS_*_ALLOWANCE`, `DATASETS_PIN_*`, `DFO_CALLER_HMAC_KEY`, `GRAPH_RELEASE_URI`. Startup fails when the catalogue or release is unreadable (`app.py:106-114`).

Skills in: `skills_index`, `dfo_platform`. No config beyond the gate; no storage; no connection. Depends at runtime on Search's graph client and on `graph_release`/`origin_catalogue`.

## 10. Patterns worth keeping

1. **Ports and adapters at the assembler boundary** (`assembler/ports.py:283-461`: `FrameStore`, `RevisionStore`, `ReleaseRegistry`, `VocabularySource`; `assembler/fakes.py`). The domain core is testable without Postgres. Evidence: `write_component` signature takes every collaborator.
2. **Self-contained, append-only revisions with a stamped, schema-validated envelope** (`stamp_envelope`, `component_revision` is insert-only, no-op revise appends nothing, `write.py:372-391`). Readers never recompute; history is immutable; a release rollback is detected (`release_mismatch`).
3. **Idempotent create keyed by a client-minted token plus canonical request hash** (RFC 8785, `0008`, `write.py:199-206`). The right way to make retries safe; the AI client relies on it.
4. **Capability-URL read and per-resource bearer write token** with only the digest stored, no accounts. Well suited to anonymous LLM-driven authoring (`write_token.py`).
5. **Refusals that teach**: `alternatives`, `pointer`, minimal legal intent in `detail`, `limit_name`, `retry_mode` on every body, headline mode per code mirrored from the catalogue manifest (`codes.py`, README refusals table). Clients can self-correct.
6. **Registry-bound statuses and startup exemplar checks** (`routes.py:ROUTE_ENDPOINTS`, `dfo_platform.doors.check_endpoint_exemplars`, `app.py:158`): a route with no registry row, or a raised exception with no exemplar, fails at startup. Strong drift protection. Skills uses the same mechanism.
7. **Skills index**: immutable per-generation index served by ETag, built off-request with bounded resources and an explicit warnings channel, and 503 rather than an empty 200 before the first build (`skills_api/deps.py:48-58`, `_response_cache.py`). Content bounds and left-out reasons are listed as codes. This is the cleanest surface in the A7 slice.
8. **Bounded executors with backpressure per door** (4/4/2 thread pools, 503 on saturation, `door_executor`) so a slow frame load cannot starve the process.
9. **Pinning model with retention** (`retention`, `pinned`/`held_until`, `fetchable`, `frame_expired` 410): a share keeps the data it showed, and the history route says what is still fetchable.

## 11. Problems observed

Format: ID. Category. Problem. Evidence. Hurts. Severity. Confidence.

**P1. Coupling. Presentation is not separable from Datasets.** 36 `datasets_api.*` and 8 `dataset_store.*` imports in the two packages; writes `datasets.artifact_reference`; in-process `DepsCell` and `RunningAnalyses` calls (`newest_frames.py`, `dfo_apis/app.py:129-162`); reuses `DatasetsSettings` so it needs `DATASETS_SDMX_BASE_URL` for no SDMX use (`config.py` docstring). Hurts: anyone splitting deployment or redesigning Datasets; operators. Severity high. Verified.

**P2. Coupling/duplication. Platform utilities live in `datasets_api`.** `allowance`, `principals`, `live_refresh`, `door_executor`, `shutdown`, `backpressure`, `config` are generic mechanisms imported by Presentation from the Datasets package (`app.py:34-38`). `live_refresh.py` exists to avoid importing a door ("This module imports no door"). Hurts: redesign, dependency direction. Severity medium. Verified.

**P3. Evolvability/naming. One word, several referents.** "frame" (dataset version vs. frame1 document vs. frame view), "release" (component catalogue vs. graph release), component/card/draft, "composition" (this API's `cps_` vs. `ai`'s studio composition). `/api/presentation/release` is not the graph release. Hurts: every newcomer and the redesign vocabulary. Severity medium. Verified.

**P4. Inconsistency. Three auth/identity mechanisms and weak principal model.** Capability tokens, static shared-secret principals (same secret value held by website and `ai` for `refresh`, `principals.py`, README line 496), caller naming. No rotation, per-client identity or audit beyond a hash label. `Authorization` is passed upstream unread, so the website's advertised API key is not enforced here (`app.py` docstring; `openapi.ts:15-18`). Severity medium-high for a clean-slate design. Verified (mechanism), inferred (no rotation story).

**P5. Inconsistency. No client-visible optimistic concurrency.** PATCH merges onto the current head; no `If-Match`, no `base_revision` (`ComponentBody` closed to `intent`, `composition_id`; grep shows no `If-Match`). Two tabs or a tool retry can silently overwrite each other's merged fields. Hurts: Studio and any multi-writer client. Severity medium. Verified.

**P6. Inconsistency. Same code, different status by endpoint.** `binding_invalid` 400 (write) vs 422 (render); `resource_exhausted` 400 vs 409; `frame_unavailable` 404/409/503; `release_mismatch` 503 vs 409 (`codes.py` docstring, README lines 506-521 vs 537-555). The registry makes this explicit, but a generic client needs a table per endpoint. Hurts: client authors, SDK. Severity medium. Verified.

**P7. Evolvability. Docs lag code, in three places.**
 a. `docs/reference.md:71-82` lists 8 of 21 Presentation routes; missing: data export, both render routes, and all 10 share routes.
 b. `docs/conformance-presentation-api-v1.md` ("Last verified 2026-10-03", 174 lines) has clauses C1-C26 for healthz, capabilities, components, frames, release, data and render, and contains **no clause for any share route** (only a mention of the `presentation.shares` endpoint name, lines 118-149). The shares door is 1,930 lines, the largest in the surface.
 c. Presentation README: tree omits `/shares/{id}/slots/{slot}` (card route, in prose only), `/import` and `/share-sample`; says slot data `format` is json/csv/parquet while the route adds xlsx and `bundle` (`shares.py:1809`).
 d. Skills: `docs/reference.md:~92` says the index is "rebuilt on a timer", but the code runs no timer and rebuilds on release swap (`shared.py` docstring); `skills_api/doors/list.py:1-9` docstring says `Cache-Control` uses seconds until next refresh, but `deps.py:93` is the constant `public, no-cache`. `presentation_api/newest_frames.py:3` refers to a nonexistent `presentation_api.doors.share_data` module.
 e. Skills README says callers reach it "through the website's proxy"; the website does not proxy Skills (`surfaces.ts`, `openapi.ts:12-14`).
 Severity medium. Verified.

**P8. Complexity. Oversized modules and functions.** `doors/shares.py` 1,930 lines, 47 top-level defs, 61 import statements, `build_shares_door` 370 lines (`:1561`); `doors/components.py` 815 lines, `build_components_door` 364 lines (`:452`), `classify_components_exception` 146 lines (`:251`); `presentation_store/frame_store.py` 2,685 lines with `_resolve` 243 lines (`:1379`); `presentation_store/shares.py` 1,315; `share_slots.py` 897; `assembler/pipeline/candidate.py` 1,058; `export_component.py` 906; `models.py` 913 with 38 classes. The `shares.py` door lists about 41 exception types and 40+ exemplars by hand (`:1842-1920`). Total: Presentation 7,400 + store 5,400 + assembler 10,450 lines, roughly 23,000 lines for what clients use as "create a card, read it, share it". Hurts: change cost. Severity high. Verified.

**P9. Complexity. The README is a spec and a change log.** 594 lines; single paragraphs of 3,000+ characters (for example the share slot paragraph, README line 101; `period_mode` lines 441-447). Behaviour is documented in prose that must be kept in sync by hand with a 174-line conformance matrix and docstrings. Hurts: maintainers, reviewers. Severity medium. Verified.

**P10. Operability/evolvability. Hidden writes and side effects on GET.** Slot reads claim checks, write `served_frame` history and may trigger dataset rebuilds (`share_slots.py`, `newest_frames.py`); `GET /frames/{spec_id}` may rebuild a dataset ("rebuilt when its head is stale", README line 58; `components.py:~575` comment "refill queue ... runs before the response"). Public, CORS-open, unauthenticated GETs can therefore cause backend work. Severity medium-high. Verified (docs and code docstrings); behaviour not exercised.

**P11. Coupling. A back-end for one product feature carries product-specific and migration routes.** Opaque website `payload` up to 10 MiB stored in the share row; `PUT /shares/{id}/import` for a one-off website migration; `GET /share-sample` for a verification probe; `datasets-maintenance take-down-share` CLI; website-owned id alphabet "the shape of the website's `/s/<id>` links" (store README); `owner` column never populated. Hurts: API clarity, a clean-slate design must decide what is product versus platform. Severity medium. Verified.

**P12. Evolvability. Unused or unproven feature: compositions.** `composition_id`, `cps_`, `cpw_`, `composition_revision`, a second lock hierarchy ("composition before component", `store.py:343`) and replies carrying `composition_*` on every read, yet no client in `ai` or `website` sends `composition_id` (grep). `actor` hard-coded `"model"`. Severity low-medium. Inferred (no callers found in two repos; production traffic not checked).

**P13. Performance/operability. Small pools and in-process caches.** Component executor 4 threads, bare-frame executor 2, share executor 4, Presentation DB pool size 2 (`connection.py` default `pool_size=2`), 64 MiB per-process frame cache, per-process live-slot check claims (the claim is in Postgres, good). A share page "reading more slots than the executor can serve" waits up to 5 s (README line 594). Hurts: throughput under a busy share page. Severity medium. Verified (config), inferred (impact).

**P14. Inconsistency. Caching headers are mostly missing.** No `Cache-Control` or `ETag` on `GET /components/{id}` (even `?revision=N`, immutable), `/frames/...`, `/release`; `private, max-age=3600` on the export; ETag only on share slots. Skills has them everywhere. Hurts: website and CDNs. Severity low-medium. Verified by grep.

**P15. Inconsistency. Meta documents differ in kind.** Presentation `capabilities` is 3 fields; no `json-schema`; Skills no `capabilities`/`json-schema` (section 7). A generic client cannot discover limits the same way on every surface. Severity low-medium. Verified.

**P16. Coupling/operability. Skills depends on Search being mounted in the same process.** `acquire_shared_index(graph=None)` only works because Search already acquired the index with a live client (`skills_api/app.py:66`, `shared.py`). Deploying Skills alone yields a permanent 503 (inferred; no test run). Also the index is built per replica; replicas may disagree on `skill_not_found` until all swap (README "Each replica swaps releases ... remedy is to retry"). Severity medium. Verified (mechanism), inferred (standalone behaviour).

**P17. Operability. Skills trust model is an out-of-repo assumption.** Verbatim serving of graph-derived Markdown "as platform guidance" with no provenance check; the read path drops `provenanceId` (`README` Trust boundary). Any `AgentSkill` node written by another pipeline is served as guidance. Hurts: agents consuming it (prompt-injection surface). Severity medium-high. Verified (self-documented).

**P18. Duplication. Two Skills id grammars and a dual maximum.** Skills API accepts `skill_id` up to 512 chars; `data-mcp` restricts to 64-char kebab-case (`skills/client.py` `SKILL_ID_MAX_CHARS = 64`). Resource path 512. The server is more permissive than every client; low impact. Severity low. Verified.

**P19. Testing cost.** `tests/presentation_api` 10,281 lines (25 files), `tests/presentation_store` 11,979 (15), `tests/assembler` 23,752 (44), `tests/skills_api` 1,848 (12): about 48,000 test lines for about 23,000 lines of Presentation-side source. Not itself a defect, but the ratio and the hand-maintained exemplar lists make each new code or route a multi-file change. Severity low-medium. Verified.

**P20. Dead/legacy. Migration scars.** `0004_draft_lease` created then dropped in `0009`; `0006` rewrites stored `bar_chart` keys, and the code still has a path where an un-migrated bar_chart row yields `release_mismatch` (README refusals table); `0010` hard-codes the 2026.8.0 formatter profile and "fails the migration" on any other release; 21 migrations in about ten weeks, 8 of them touching shares. "A draft created before write tokens" refuses all writes. Severity low. Verified (docs and migration list); migration bodies not read.

**P21. Inconsistency. `edit_conflict` is overloaded.** It means: head moved mid-write (retry), component or revision vanished mid-read, share replaced during snapshot, no current revision on render (`README` lines 463, 513, 542, 105). Retry mode `refresh_then_retry`. One code, four situations. Severity low. Verified.

## 12. Not verified

- No running service, no OpenAPI dump: route list is from source (`routes.py`, door registrations) and README, not from `/openapi.json`. Presentation route count (21) and Skills (4) are counts of registrations I read; mounting is conditional on env flags and on `revision_store`/`share_store` wiring (`app.py:132-137`).
- Whether any client sends `composition_id` in production; whether the website still calls `import` and `share-sample`. PostHog or access logs not examined.
- Behaviour claims about Postgres lock re-check (section 5.2) are inferred, not tested.
- Skills standalone behaviour without Search (permanent 503) is inferred from `acquire_shared_index(graph=None)`.
- Search, Datasets and Graph conventions (section 7) are from grep on route registrations and docs, not a full read; Graph conformance doc absence is from `ls docs`.
- `presentation_store/shares.py`, `frame_store.py`, `assembler/mint/*`, `candidate.py` internals and migration SQL bodies were read at the level of docstrings and spot checks only; line counts and function sizes are from an AST scan (`src/presentation_*`, `skills_*`, `skills_index`), not review.
- Per-route status codes marked "(doc)" in the route table come from README tables and `codes.py` docstrings, not from tracing each raise.
- The `ai` `chart` tool call path was followed to `presentation-mcp` by grep; I did not read the harness end to end.
- The Skills source of truth (the `skills` GitHub repo and the publishing pipeline into the graph) is outside the repo and unread.
