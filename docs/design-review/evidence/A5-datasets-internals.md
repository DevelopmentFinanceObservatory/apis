# A5: Datasets API internals and storage

Scope: `src/datasets_api/*.py` (92 top-level modules, 66k lines; the whole package is 85k lines with `doors/` 11.5k, `operations/` 6.7k, `kinds/` 0.8k), `src/dataset_store` (2,260 lines, 64 migrations, 2,398 lines of SQL), `src/artifact_store` (1,899), `src/spec_registry` (750), and the docs named in the brief. HTTP contract is A-other's job. Reading method: every module docstring (AST dump), an AST import graph over `datasets_api`, then the main flows read in depth: `doors/mint.py`, `kinds/spec_id.py`, `current.py` (docstring and entry points), `serve.py`, `render.py` (docstring, outline, `render_and_store`), `operations/*` docstrings, `ledger.py`, `door_executor.py`, `admission.py`, `allowance.py`, `retention_admission.py`, `version_store.py` (outline and UPDATE sites), every migration (headers plus all `CREATE TABLE` bodies), `docs/datasets-sync-ceiling.md` in full.

Evidence tags: **[V]** verified in code, **[D]** stated in docs only, **[I]** inferred.

## 1. Purpose

The Datasets API turns a definition (a `spec_` identity: a set of statistical variables plus roles, window and facets) into immutable, content-addressed data: a canonical frame, a manifest and downloadable renderings (CSV, XLSX, Parquet, optionally a Frictionless bundle). It keeps a mutable "head" per subject saying which content version is current, decides when to rebuild, stores artefacts in two GCS tiers, and hosts a second product on the same stores: derived frames (`ops_` ids) produced by the analysis runner or published by clients, plus exports, pins and daily allowances. The same package also administers Presentation shares (take-down, reference gate) and carries about 19 one-off data-migration jobs. [V] `datasets_api/maintenance.py:7700-7930`, `datasets_api/README.md:1-9`.

Numbers worth holding in mind: 27 live tables, 22 migrations that create tables and 28 that alter them, 15 that rewrite data. Four in-process executors plus a task-create pool. At least seven distinct admission or throttling mechanisms (section 5). A 29-module import cycle at module level and a 61-module cycle when lazy imports count (section 2.4).

## 2. Internal structure

### 2.1 Components (grouping of the 92 flat modules and subpackages)

Sizes are lines. Modules in brackets fit two groups; the "misfits" list below the table covers modules that fit none or whose names mislead.

| Component | Modules | Lines (approx) |
| --- | --- | --- |
| **C1 Surface composition and config** | `app` 357, `deps` 525, `config` 1048, `mint_deps` 121, `capabilities` 337, `schema` 438, `openapi_examples` 210, `routing` 126, `headers` 70, `timings` 104, `delivery` 358, `version` 163 (capability token, not content version) | 3.9k |
| **C2 Refusal vocabulary** | `codes` + 7 `codes_*`, `refusals`, `failures` 219, `store_errors` 174, `warnings` 186, `backpressure` 17, `doors/mint_errors`, `doors/mint_inventory` 262, `doors/conversion_errors` | 2.0k |
| **C3 Wire and domain models** | `models`, `mint_models` 709, `manifest_models` 1441, `publish_models` 861, `pin_models`, `query_options` 211, `output_options` 277, `root_options` 248, `versions` 950 (records plus protocols plus null stores) | 4.8k |
| **C4 Identity and member resolution** | `adapter` 1262, `shape`, `surgery`, `subject_ids`, `origin` 619, `kinds/spec_id` 735, `kinds/statvar_set`, `decode`, `generation`, `profile_breadth`, `default_enrichment` | 3.5k |
| **C5 Admission and capacity** | `admission` 834, `ledger` 963, `pricing` 823, `door_executor` 307, `background_admission` 75, `shutdown` 29, `allowance` 737, `retention_admission` 556, `principals` 233, `live_refresh` 80, `operations/task_create_pool` 284 | 5.0k |
| **C6 Head rule and version serving (the core)** | `current` 3186, `serve` 1588, `manifest` 1868, `version_store` 2311, `description_record` 2271, `description_store` 406, `version_descriptions` 502, `retention` 152, `reference_store` 325, `recorded_rendering` 542 | 13.1k |
| **C7 Rendering and files** | `render` 4869, `render_ahead` 423, `rendering_names` 90, `frame_layout`, `frame_name`, `artifact_delivery`, `unit_labels`, `groupby` 1742, `party_totals` 753, `reporter_counts`, `move_facts` 895, `exports` 1012, `export_store` | 10.5k |
| **C8 Async operations** | `operation_store` 1397, `operations/` (`worker` 1299, `worker_app` 810, `move_facts_refill` 1251, `move_facts_sweep` 777, `head_check` 334, `renewal` 259, `dispatch`, `submit`, `task_client` 266, `render_ahead_queue`, `lease`, `oidc`) | 8.3k |
| **C9 Analysis and derived frames** | `analysis` 5797, `analysis_roots` 3287, `recipe_store` 1669, `recipe_replay` 683, `replay_verdict`, `recipe_golden`, `derived` 843, `output_digest`, `publish_body` 761, `lineage_continuations`, `lineage_incomplete` | 15.5k |
| **C10 Retention and integrity** | `reconciliation`, parts of `retention_admission`, `allowance`, `reference_store`, `operations/renewal` | (shared) |
| **C11 Maintenance and backfills** | `maintenance` 7930, `warning_backfill` 1299, `recipe_golden`, `rendering_names`, `store_errors` | 9.5k |
| **C12 HTTP doors** | `doors/*` 20 modules, 11.5k (`publish` 1948, `analysis` 1725, `definition` 1304, `derived` 1050, `files` 936) | 11.5k |

Modules that fit no group cleanly, or several: `groupby` (validation of request options, collapse axes, used by `mint_models`, `render`, `analysis`), `party_totals`, `reporter_counts` (domain rules that three components call), `manifest` (assembles manifests, records facts, judges rows, counts year coverage, and `record_collapsed_head_version`, which writes versions), `current` (head freshness, stored-version rendering, unstored rendering, derived-version recording and render-flight sharing all in one 3,186-line file), `render` (see 2.5), `version_store` (five stores in one file: version writer, lister, head store, root-reads cache, rendering names), `versions` (types, protocols and Null fakes together), `config` (settings, plus startup memory and pool consistency checks, `config.py:864`), `timings`, `recipe_golden` (test-fixture tooling shipped in the runtime package, only imported by `maintenance`).

Names that do not say what the module does: [V]
- `version.py` is the capability-document hash (`dset_`+16 hex, `version.py:1-25`), not a content version. Beside `versions.py` (records), `version_store.py` (SQL) and `version_descriptions.py` this is four near-identical names for four unrelated things.
- `live_refresh.py` is a principal/authorisation wrapper for Presentation's render routes (`live_refresh.py:1-9`), not anything to do with refreshing or versions. It is imported by `dfo_apis/app.py:140` and `presentation_api/doors/{render,components}.py`.
- `serve.py` "renders nothing" (`serve.py:1-5`); it builds, describes and records a version. Rendering is in `current.py` and `render.py`.
- `current.py` is the head rule; `delivery.py` is a log line (`delivery.py:1-5`), not file delivery (that is `artifact_delivery.py`); `derived.py` is reads of derived frames; `surgery.py` applies a scope to an identity; `adapter.py` maps identities to materialisation requests; `origin.py` is the UN origin catalogue; `generation.py` is the graph generation; `shape.py` resolves a StatVar's roles; `settle` (maintenance task) labels pin principals.
- `backpressure.py` is 17 lines holding one base class. `shutdown.py` 29 lines holding one class.
- `retention.py` (what a manifest reports) vs `retention_admission.py` (pin budgets and copy claims) vs `allowance.py` (daily limits plus the claim state machine) share a stem but not a job.
- `kinds/` has two modules; `doors/mint.py` selects between them by input type.

### 2.2 Flow A: mint a dataset (synchronous), handler to stored artefact

1. **Handler** `doors/mint.py:212-241` (`POST /api/datasets`). Reads `X-DFO-Mint-Admission`; `background` flips the caller class. `_mint_response` (`mint.py:127`) checks render options up front (`check_options_supported`), builds a `MintDeps` copy of `Deps` (`mint.py:95`, 27 fields copied by hand), binds a request deadline (`mint_timeout_seconds` 120 s minus unwind), then runs `mint_spec_id` or `mint_statvar_set` on the **work executor** under `asyncio.wait_for` (`mint.py:150-175`). A full executor answers 503 `MintBackpressure`.
2. **Resolution** `kinds/spec_id.py:535 mint_spec_id`: read stored definition, else register a supplied sidecar; resolve members from graph and code index (`_resolve_members`), check roles, window span and entity kinds (these rules are imported from `search.*`, `spec_id.py:87-89`), canonicalise to the served identity (`resolve_served_definition`, `:498`).
3. **Admission** `kinds/spec_id.py:634 serve_mint`: one coverage snapshot; first `serve_current_head` (a fresh head with the rendering answers with no fetch). Else `sync_estimate` (`admission.py:540`, exact rows and SDMX request count from the `series_coverage` artefact, grouped by dispatch key), `refuse_excel_over_estimate`, then `submit_over_budget` (over 100,000 rows or 40 requests: becomes an operation, 202; over 2,000,000 rows or 800 requests: `over_ceiling`; more than 700 uncovered members: refused, `admission.py:109`).
4. **Budgets (memory)**: `serve_current` -> `_materialise_and_record` (`current.py:3105`) -> `_admitted_ceiling` (raw-fetch guard 1.5x the estimate, floor `publish_models.MAX_ROWS` = 1,000,000, `deps.py:91`) -> `serve_definition` (`serve.py:1250`) which takes one `ByteLedger` reservation priced by `pricing.build` (default build charge 480 MiB of a 1,440 MiB budget; Studio reserve 480 MiB; background cap 480 MiB). Waits up to 30 s, else 503.
5. **Materialise** `serve.py:958 build_version` -> `materialise_group` (dfo-data-tools; `serve.py:735-790`) fans out members over `member_concurrency` (16) SDMX fetches with hedging, builds the frame, computes `content_version` (see 6), trace, output profile, per-series statistics. Frame chunks stream straight into the store as the canonical frame (`_store_canonical_frame`, `serve.py:1085`) through a `deferred` artefact store whose inventory rows are batched (`serve.py:1-60`). Frame memory is freed before the reservation is returned.
6. **Describe** `serve.py:1113 describe_version`: label reads from the graph, citation, origin findings, judged record, year coverage, manifest, description record. A failure here does not fail the mint; it stores without a description, which `backfill-descriptions` fixes later (`version_descriptions.py:1-25`).
7. **Record** `serve.py:1441 _record_version` -> `version_store.LiveVersionRecordWriter.write_version` (`version_store.py:955`): one transaction writes `version_record`, `version_artifact` links, `description_record`; then `_record_run` (`serve.py:1551`) inserts a `materialisation` row and advances `subject_head` by compare-and-set in one transaction (`version_store.py:1996 advance_head`). Three or four DB transactions per mint (`serve.py` docstring).
8. **Render** (after the record, not inside `serve_definition`): `current.py:2959 _minted_rendering` -> `head_rendering` (`:1847`) -> `_render_stored_rendering` (`:1505`) -> `render.render_and_store` (`render.py:3640`, 31 keyword parameters, 450 lines) which reads the canonical frame back in 8,192-row slices (`_reslice_chunks`) and applies party-totals cut, decode, groupby, selection, enrichment, pivot, then `materialise.formats.write_csv | write_excel | write_parquet` (`render.py:325-327`), optionally a bundle zip. Output goes to `artifact_store.open_put` and a `version_artifact` link row. The rendering is held under a second, separate ledger reservation (`current.py` docstring).
9. **Manifest** `manifest.py` assembles the manifest from stored facts; `retention.py` stamps `retention`; `rendering_names.named` records the frame name of each data file (`mint.py:34-40`); `move_facts_refill.deliver_manifest` offers a Cloud Tasks refill for any Parquet file whose move facts were not read (`mint.py:20-26`).
10. **Signing**: not at mint. The manifest carries stable relative links `/api/datasets/{id}/{cv}/files/{digest}`. The Files door resolves them on click: reads version, revocation and location in one transaction, then `signed_location_url` with a 5-minute TTL (`config.py:1041`, `doors/files.py:200-209`, `artifact_store/store.py:238`), IAM `signBlob` for V4 URLs, in-process reuse for 1 minute, 302 redirect. Docs and code agree here [D][V]. Past retention the file is re-rendered from the stored frame on the work executor and the object renewed under a new name (`<digest>#r<n>`).

A GET `/api/datasets/{id}` and `/options`, the frame refresh and the worker all go through the same `serve_current` (`current.py:2744`), so a GET can materialise: reads are not side-effect free on the stores. [V]

### 2.3 Flow B: the async path

There is no in-process job queue. Deferred work is Cloud Tasks plus a second Cloud Run service built from the same image (`DFO_WORKER_SURFACE`, `operations/worker_app.py:301`, `build_worker_app` is a 507-line function).

- **Submit** (`operations/submit.py`, `dispatch.py`): over-budget request becomes a row in `datasets.operation` with a deterministic id (hash of subject, origin catalogue build, rendering key; coverage stamp stored but not in the id). Backlog check under an advisory lock refuses at 20 live rows (`DATASETS_OPERATION_BACKLOG_MAX`). The row commits, then the Cloud Tasks task is created outside any transaction with a deterministic task name `{queue}/tasks/{operation_id}-{submission_count}`, so a repeat create is idempotent. If the create fails or the process dies between commit and create, the row stays `dispatched_at IS NULL`; the next poll or submit after 30 s claims a retry (`ENQUEUE_RECOVERY_SECONDS = 3 * ENQUEUE_TIMEOUT_SECONDS`, `dispatch.py:42`). Response 202 with `Location`, `Retry-After` computed from submission age (1.5-8 s).
- **Run** (`worker.py:279 run_operation`, 269 lines): Cloud Tasks POSTs `/internal/datasets/operations/{id}/run` with OIDC; the worker (Cloud Run concurrency 1, 2 vCPU, 6 GiB, up to 4 instances [D], infra repo not checked) claims the row with one conditional UPDATE that increments `attempt_count`, the fencing token, and sets a static 1,620 s lease (`operations/lease.py:10-14`: run deadline 1,500 s plus 120 s). Every later write (progress, estimate, complete, fail, head advance) is fenced on that token; the head advance locks the operation row in the same transaction (`HeadFence`). Progress goes through a writer thread every 1.5 s (`worker.py:226`).
- **Failure and retry**: deterministic failures are terminal; transient ones release the row to `pending`, schedule a retry task named `...-retry{n}` (60 s, then 900 s later), max 3 attempts. Last attempt fails retryable so an identical resubmit resets it. A client poll fails an abandoned row (`Operation.abandoned`) and a daily `age-operations` job does the same for unpolled rows, then deletes terminal rows after 30 days.
- **What the same table also carries**: `datasets.operation` is the single job table for six unrelated job kinds, discriminated by JSON keys in `request_identity`: mint/definition rebuild, `head_check` (`operations/head_check.py`), `render_ahead` (`render_ahead_queue.py`), renewal (`renewal.py`), move-facts refill, move-facts sweep (`move_facts_sweep.py`, with `resume_state` added in migration 0065). The backlog cap of 20 is shared; background kinds leave half free (`render_ahead_queue.py` docstring). [V]
- **Work inside the request-serving process** is limited to: the four executors (below); the `TaskCreatePool` (2 threads, capacity 32) which creates head-check tasks beside the request, whose futures the door **joins before it responds** because Cloud Run throttles CPU once no request is in flight (`task_create_pool.py:1-40`); and a daemon thread that "ensures" the move-facts sweep at startup and after each graph-release swap (`move_facts_sweep.py:377`). Nothing is left running after the response by design. [V]
- **On instance shutdown** (`deps.py:337-460`): executors stop accepting work, `cancel_futures=True` cancels queued jobs, running jobs are waited for within one shared 5 s `ShutdownBudget` (`shutdown.py`), then the task create pool gets what remains (at least 1.5 s), then clients and the DB pool close "anyway" (`door_executor.py:drain`). A running sync mint that outlives 5 s is abandoned mid-flight; because the version, links and head are written only at the end in transactions, a lost mint leaves at most unlinked inventoried bytes (reconciliation reports these) and is simply redone by the next request. There is no resume for sync work and no resume for 5 s-late renders. Cloud Run's SIGTERM grace is 10 s by default [I; not checked in infra], so the 5 s budget is plausible but unverified against the deployed revision.
- **Resume or loss on the worker**: a worker that dies mid-run leaves its lease to lapse; Cloud Tasks redelivers after its 1,680 s backoff, or a poll fails the row retryable. Work is redone from scratch; only the artefacts already stored (content-addressed, so deduplicated) survive. Move-facts sweep is the one job with a checkpoint (`resume_state`). [V][D]

### 2.4 Dependency picture

- Most-imported (all imports): `manifest_models` 35, `config` 34, `timings` 32, `mint_models` 31, `store_errors` 28, `versions` 26, `render` 24, `operation_store` 21, `deps` 20, `current` 18, `ledger` 18. Highest fan-out: `maintenance` 42, `current` 36, `app` 34, `analysis_roots` 30, `doors/derived` 30, `doors/definition` 29, `doors/analysis` 29. [V, AST walk]
- **One strongly connected component**: 61 of 128 modules (counting subpackages) form a single import cycle when lazy (function-level) imports count; 29 do at module level, including every door, `current`, `analysis`, `analysis_roots`, `exports`, `derived`, `app`, `render_ahead` and `operations/move_facts_refill`. The cycles are broken by 13 function-level imports. Example: runtime `recipe_store.py:1372` imports `maintenance.normalised_record`, so a hot-path store depends on the 7,930-line maintenance module. [V]
- Cross-surface coupling, both directions. Datasets imports Search (`kinds/spec_id.py:87-89`, `doors/definition.py:206-208`, `doors/observations.py:113`, `doors/mint_inventory.py:77-79`) and Presentation (`maintenance.py` 21 imports of `presentation_store` and `presentation_api`, `assembler.*` for the remint-card task). Presentation imports from 36 distinct Datasets modules (`recipe_store` 5, `allowance` 5, `door_executor` 4, `config` 4, `live_refresh` 3, ...). `caller_allowance` kind `card` (migration 0042) and the shared `ShutdownBudget` exist for Presentation. [V]
- Libraries: `materialise` 236 import sites (formats 23, errors 22, graph 17), `dfo_platform` 176, `dataset_store` 88, `code_index` 76, `dfo_analysis_engine` 52 (recipe, engine.columnar, refusal, evaluate; used almost entirely by `analysis*`, `recipe_*`, `derived`, `move_facts`), `artifact_store` 50, `spec_registry` 47, `series_coverage` 32, `dc_sdmx` 15, `assembler` 5 (maintenance only). `dfo_frame_grammar` (a site-packages dependency, not in `packages/`) defines `content_version`.
- `dataset_store` is thin: 2,260 lines, mostly connection and the snapshot reader. Table SQL lives in `datasets_api`: `version_store` (80 table references), `maintenance` (62), `allowance` (20), `recipe_store` (18), `reference_store` 13, `operation_store` 13, plus `spec_registry` and `artifact_store/inventory`. So "the PostgreSQL layer" is five packages. [V]
- `artifact_store` ports: GCS via `google-cloud-storage`, local runs through `STORAGE_EMULATOR_HOST` plus `DFO_LOCAL_STACK=1` (README); no filesystem implementation exists in `artifact_store` (files: `store.py`, `inventory.py`, `signing.py`, `errors.py`). The brief's "local files" is the emulator path. [V]

### 2.5 Complexity hot spots (numbers) [V, AST]

Largest modules: `maintenance` 7,930; `analysis` 5,797; `render` 4,869; `analysis_roots` 3,287; `current` 3,186; `version_store` 2,311; `description_record` 2,271; `manifest` 1,868; `groupby` 1,742; `recipe_store` 1,669; `serve` 1,588; `operation_store` 1,397; `manifest_models` 1,441; `warning_backfill` 1,299. Doors: `publish` 1,948, `analysis` 1,725, `definition` 1,304. Operations: `worker` 1,299, `move_facts_refill` 1,251. Seven modules above 3,000 lines; 29 above 1,000.

Functions: 2,965 across the four packages, 59 of at least 100 lines and 11 of at least 200: `build_worker_app` 507, `render_and_store` 450 (31 parameters), `_reshape_groupby_collapse` 325 (21), `run_operation` 269, `run_normalise_recipes` 247, `resolve_definition_members` 242, `_stream_bare_pivot` 241, `main` (maintenance) 227, `record_published_frame` 220, `run_backfill_frame1` 212, `_reshape_stream` 209. `datasets_surface` in `app.py:180` takes 28 parameters.

Docs size: `datasets_api/README.md` is 276 KB in 424 lines; 15 single paragraphs exceed 3,000 characters and the longest is 18,377 characters (the move-facts paragraph, line 134). Config: the README table lists about 71 environment variables; `DatasetsBuildSettings` enforces cross-field constraints at startup.

`render.py` is four modules in one: output-option validation, groupby/pivot reshaping (`_reshape_groupby_collapse`, `_stream_bare_pivot`, `_reshape_stream`), move-facts tapping (`move_facts_tap`, `file_move_facts`, `check_summed_read`), and artefact linking/storing (`linked_stored_frame`, `render_and_store_frame_file`). A change to the bundle format and a change to move facts edit the same file.

## 3. Data model (PostgreSQL, schema `datasets`)

64 migration files, numbered 0001-0065 (0005 is absent [V]; why unknown, history is shallow). Forward-only, checksummed (`dataset_store/migrate.py`). Presentation has its own 21 migrations and tables in a separate schema using the same migrator engine. [V]

Tables (27 live, 3 dropped). `(sid, cv)` = `(subject_id, content_version)`; FK means a foreign key to `version_record(sid, cv)` unless stated.

| Table | Migration | Key | Purpose |
| --- | --- | --- | --- |
| `spec_registry` | 0002 | `spec_id` | Immutable canonical identity bytes, digest |
| `spec_definition` | 0002 | `(spec_id, schema_version)`, FK registry | Definition JSONB per schema version |
| `identity_quarantine` | 0002 | `id` | Audit of identity hash collisions on 128-bit ids; written in a separate transaction on collision, read by `version_store.py:2166` |
| `spec_alias` | 0028 | `(posted, served)` | Posted id to canonical served id when the code index changes canonical form |
| `artifact_inventory` | 0003 | `artifact_digest` | One row per stored digest, size |
| `artifact_location` | 0003, 0025 | `(digest, tier)` | Bucket and object name per tier; `renewal` counter after 0025 |
| `version_record` | 0004, ++23 ALTERs | `(sid, cv)` | The immutable version: `immutable_body` JSONB plus, since 0030, one column per fact |
| `version_artifact` | 0004, 0055 | `(sid, cv, rendering_key)` | A file linked under a version: rendering JSONB, media type, move facts |
| `version_artifact_head` | 0047, 0049, 0050 | `(sid, cv, rendering_key, head_cv)` | Which raw heads rendered a derived version's file (`read_at` for render-ahead) |
| `version_revocation` | 0006 | `(sid, cv)` | Takedown audit; "no code path writes it", operators insert by SQL (README) |
| `artifact_reference` | 0007, 0026 | `(principal, digest, sid, cv, kind)` | Pins and references for GC; soft-delete `removed_at` |
| `subject_head` | 0009, 0027, 0046 | `subject_id` | Mutable pointer to current cv, `confirmed_at`, `materialised_at`, dependency fingerprint, family; `signal` unused |
| `materialisation` | 0027 | `id` identity | One row per run: trigger, release, code index, catalogue, coverage, fingerprint |
| `operation` | 0011..0065 (10 migrations) | `id` | The single async job table (six job kinds) |
| `frame_recipe` | 0023, 0043 | `(sid, cv)`, unique replay key | Recipe of a derived frame; `superseded_at` |
| `frame_recipe_preimage` | 0053 | `(run_id, sid, cv)` | Rollback copy for the `normalise-recipes` maintenance task |
| `frame_run_warning` | 0052, 0060 | `(sid, cv, policy_key)` FK `frame_recipe` | Warnings of the latest analysis run per overlap policy |
| `analysis_answer` | 0041, 0056 | `request_key` | Cached 200 body of an analysis request |
| `description_record` | 0034 | `(sid, cv)` | Facts a description is composed from; `basis` mint/publish/backfill |
| `export` | 0044 | `export_id` | One row per prepared export |
| `copy_claim` | 0045 | `claim_key` | State machine (open, held, copying, landed) for pinned-copy units |
| `caller_allowance` | 0039, 0040, 0042 | `(caller_key, kind, day)` | Daily counters: share, pin, card, pin_budget, open_pin_budget; shared with Presentation |
| `version_stat_vars` | 0057 | `(sid, cv)` | Cache: StatVars in a stored frame |
| `version_sum_refusal` | 0057 | 6-column key | Cache: refused sums per rendering/fold version |
| `move_facts` | 0059 | `(sid, cv, digest, stamp, judged)` | Facts of a Parquet file keyed by code index and coverage stamp |
| `file_read` | 0064 | `(sid, cv, digest)` | Last-listed time for the sweep's priority |
| `rendering_name` | 0061 | `(spec_id, frame_version)` | Frame names dfo-ai uses for a linked file |
| `dataset_store_schema_migrations` | bootstrap | `version` | Migration bookkeeping |

Dropped in 0021: `collection_registry`, `collection_member`, `version_member` (collections never shipped). Rows with `subject_kind='collection'` and the CHECK still remain (`0004`, README line 190). [V]

Relationships: `version_record` is the hub; 13 tables reference `(sid, cv)`. `subject_head` points at it. `operation` references it once complete. Other tables join by convention on `spec_id`/`subject_id` with no FK (`export`, `move_facts`, `file_read`, `rendering_name`, `copy_claim.artifact_digest`, `artifact_reference.principal`). Content versions are `cv_` (raw) and `ocv_` (derived) in one column (README). Three id families (`spec_`, `ops_`, legacy collection) share the `subject_id` column. [V]

### 3.1 What the migration history says

- **Churn pattern**: 22 migrations create a table, 28 alter one, 15 rewrite data, 9 add indexes, 5 drop constraints or tables, 4 touch roles and grants. 33 of 64 files mention `version_record`; that table gained 23 columns in 56 migrations after its creation. `operation` was altered in 10 migrations. [V, script over the SQL]
- **Build-then-reshape**: `version_record` started as one `immutable_body` JSONB (0004). 0017-0022 and 0033, 0035 rewrite that body in place (conversion trace shape, `prepared_at`, null `collection` key, party-kind rename, strip documentation). 0030 then adds 14 fact columns beside the body and 0031 backfills them. The body and the columns are both kept and kept consistent by code ("the two never disagree", `version_store.py:520-565`). The model moved from document to columns without retiring the document. [V]
- **"Immutable" is not**: `version_record` is described as immutable (README 197, 0004) but `version_store.py` UPDATEs it at eight sites (`:559, :594, :643, :658, :743, :772, :862, :1254`): reporter verdict refresh, year coverage fill, judged record refresh, rebuilt reads, labelled profile, continuations, `frame_sha256`. A re-mint of an existing version can rewrite its facts (`_refresh_*` functions, `:520-780`). The invariant that holds is on `content_version`, not on the row. [V]
- **Deploy-ordering tax**: 0018 and 0019, and 0017 and 0020, are the same backfill run twice because a previous image kept writing the old shape between migrate and deploy ("after_deploy" files). 0024 and 0051 carry prose warnings about image/migration ordering. The rolling-deploy contract is manual. [V]
- **Maintenance as migration**: eleven data-only passes live in Python (`maintenance.py`) rather than SQL: `backfill-frame1`, `backfill-continuations`, `backfill-descriptions`, `backfill-within-sets`, `backfill-frame-summed`, `backfill-party-kind-coverage`, `backfill-reporters-combined`, `rewrite-warnings`, `normalise-recipes`/`restore-recipes`, `remint-card-descriptions`, `settle`. [V]
- Dates: the local clone is shallow (50 commits, migrations touched on 2 dates only), so per-migration dates and author churn could not be established. [Not verified]

### 3.2 Vestigial or doubtful tables and columns

- `subject_head.signal`: "keeps its default and nothing reads it" (README 199, `version_store.py:80`). Dead column. [V]
- `version_record.subject_kind` CHECK `('spec','collection')` and any `collection` rows: no route serves them (README 190). [V]
- `version_revocation`: read on every snapshot/versions/files path (`snapshot.py:618,699`, `version_store.py:1361`), written by no code; operator SQL only. A live feature with no write path. [V]
- `frame_recipe_preimage`: a one-off rollback table for a data migration; keep only while the recipe v2 cutover is open. [I]
- `identity_quarantine`: guards a 128-bit hash collision; the write path exists (`spec_registry/registry.py:34`), the event has no way to have occurred. Disproportionate machinery (alert marker, separate transaction, `identity_quarantined` 4xx on six doors). [I]
- `spec_alias`: solves the code index changing canonical forms, needed only while links with posted ids are in the wild. [I]
- `analysis_answer`, `version_stat_vars`, `version_sum_refusal`, `move_facts`, `file_read`, `frame_run_warning`, `rendering_name`: derived caches and bookkeeping kept as tables with their own migrations, retention jobs (`age-operations` deletes two of them) and backfills. 7 of 27 tables exist to memoise computations or to track reads. [I]
- `materialisation`: written on every run; read once in a LEFT JOIN (`version_store.py:1907`). An audit log, never aged out. [V/I]

## 4. Storage tiers, retention, pinning, ledger, allowances, pricing

| Mechanism | Problem solved | Proportionate? |
| --- | --- | --- |
| Content-addressed artefact store (`put` with `if_generation_match=0`, sha256 name) | Idempotent writes, no read before write, dedup | Yes. Clean, small (`artifact_store` 1.9k lines) |
| Working tier (30-day bucket lifecycle) and Pinned tier (no expiry) | Cheap default, durable on request | Yes in concept |
| Renewal under `<digest>#rN` (`artifact_store`, `operations/renewal.py`, `doors/files.renew_and_resolve`) | Runtime identity can create but not overwrite or delete objects, lifecycle clock cannot be reset | The constraint is IAM-driven; three renewal code paths exist: artifact_store `renew()`, the operations kind, and file-click renewal |
| `retention.py` (manifest `retention` field) | Tell clients when a version will expire; walks serving frames, base versions | Complex (152 lines of docstring-driven rules about which frame's age counts) |
| Reconciliation sweep (`reconciliation.py`) | Detect orphaned/missing objects; report-only | Yes, small |
| `artifact_reference` and pins | Prevent GC of pinned bytes | Needed; but GC itself is not implemented here, only the sweep report [I] |
| `copy_claim` plus `allowance` state machine (open/held/copying/landed, generations, leases, 5-minute sweep, 550 s worst-case refund delay) | Spend daily pin budget exactly once across instances and crashes, refund on failure | Heavy. A 4-state, 11-transition, generation-fenced ledger (`allowance.py:1-60`, `retention_admission.py:1-60`) to protect pinned-copy cost; the docs list four cases where units come back after a copy lands. Disproportionate to a per-day count |
| `caller_allowance` (share 250, card 500, pin 100 per day) plus `pin_budget` 2,500 and `open_pin_budget` 2,000 | Abuse control on write routes | Four counters and caller classes; also serves Presentation (`card`) |
| `ByteLedger` (`ledger.py`, 963 lines) | Cap resident frame bytes in a 1.5 GiB budget across concurrent builds | Needed given 6-thread executor and frame-sized memory, but its rules (class caps, lift, hand-over, exclusive swap, give-back queue) are a second scheduler. `pricing.py` (823 lines) prices every holder from records with per-phase measured constants |
| `frame1` format | Legacy frame document | "No code writes frame1 documents" (`deploy/postgres.md:358`) yet 377 mentions in 25 modules and a 40 MB decode cap and backfill remain. Legacy read path outlives the writer. [V] |

## 5. Concurrency and resource control: how many mechanisms, and do they overlap

Distinct mechanisms in the Datasets path [V]:

1. **Executor plus semaphore (per door class)**: `door_executor.py`; four executors in `deps.py` (read 8, work 6, analysis 2, analysis-key 4), non-blocking `take_seat`, 503 on full.
2. **Class seats**: `ClassSeats` splits work seats into studio / outside / background (`door_executor.py:30-60`); `HeadroomSemaphore` lets background leave one free (`background_admission.py:47`).
3. **Byte ledger** with the same three caller classes again, plus holder count, lift, exclusive reservations (`ledger.py`).
4. **Cost admission**: sync budget (100,000 rows, 40 requests), async ceiling (2,000,000 rows, 800 requests), Excel limit, 700 uncovered members, 1.5x raw-fetch guard, groupby fold ceilings (1,192,064 API, 2,000,000 worker), pivot cell cap (5,000,000), publish row cap (250,000) and body cap (129 MB), frame1 decode cap. Ten-odd numeric ceilings in `admission.py`, `config.py`, `doors/publish.py`, `serve.py`.
5. **Operation backlog**: 20 live rows via advisory lock (`operation_store`), `BACKGROUND_HEADROOM` 1, plus Cloud Tasks queue dispatch concurrency and worker concurrency 1 [D].
6. **Single-flight rebuilds** per subject (`admission.RebuildFlights`, `admission.py:383`) and per rendering (`current.render_flight_key`).
7. **Daily allowances and pin budgets** (`allowance.py`), plus **per-caller concurrency share** on analysis (`caller_over_share` 429, `DATASETS_ANALYSIS_*_PER_CALLER`).
8. **Deadlines**: mint 120 s, definition 120 s, SDMX 90 s, analysis 120 s, member read 60 s, ledger wait 30 s, worker run 1,500 s, lease 1,620 s, operation deadline 36,000 s.
9. **Pool coupling**: `check_pool_covers_holders` requires pool >= 2*holders+2 (`config.py:864`) and memory checks refuse to start otherwise.
10. **Gating, not throttling**: `principals.py` grants (`publish`, `pin`, `refresh`, `share_import`, `verify`) via shared-secret headers.
11. **Shutdown drain**: `shutdown.py` 5 s shared budget.

Overlaps and gaps: (a) The three caller classes are defined once in `ledger.py` but enforced separately in seats, bytes, backlog headroom and rebuild turns (`background_admission.py:1-35` lists four places that each decide "background"). (b) The backlog of 20 is shared between user mints and system housekeeping (head checks, render-ahead, renewals, refills, sweep), so background maintenance can crowd out an over-budget mint, mitigated only by the headroom rule. (c) Sync and async admission use the same estimator but different ceilings, and the API and worker read their own environment with "no process compares the two" (`docs/datasets-sync-ceiling.md`, section "The worker service"); a mismatch costs a queued operation. (d) Publish has a fixed 250,000 row cap while mint has an estimator; the raw-fetch floor borrows `publish_models.MAX_ROWS` (1,000,000), a constant from a different feature (`deps.py:89-91`). (e) Cloud Run service-level concurrency and instance count are not visible in this repo; the pool maths in `deploy/postgres.md` ("at most two instances, 20 connections", lines ~128-140) does not mention the worker (up to 4 instances at pool 10 by default [I]) or maintenance jobs, against `max_connections=50` with about 45 usable. Not verified against infra.

## 6. Versioning of content (the model in plain words)

- A **subject** is a served definition (`spec_...`), or a derived frame (`ops_...`). Subject id = hash of the canonical identity (`spec_registry/identity.py`: JCS, sha256, first 32 hex). Posted ids may be non-canonical; the registry maps them (`spec_alias`) to a served id and the head, versions and operations key on the served one.
- A **content version** `cv_<32 hex>` is the hash of `{"identity_version":"cv2","frame_sha256": <sha256 of the canonical frame bytes>}` (`dfo_frame_grammar/content_version.py:133`, called from `materialise/finish.py:219`). Lineage and request fields cannot enter. So the version changes exactly when the frame's bytes change, and is the same for two subjects that produce the same rows. Derived frames use `ocv_`. A groupby collapse or party-totals cut that changes rows is a new "derived version" whose record names its `base_content_version`; one that changes nothing shares the raw version.
- **What triggers a new one**: only a rebuild producing different frame bytes. A rebuild is triggered by `serve_current` finding the head not current. The head is current for 15 minutes after `confirmed_at` (no read); past that, if older than 24 h (or 7 days for imported data) it rebuilds; otherwise one graph read compares the stored dependency fingerprint (members, `lastDataRefreshDate` of each source and rate table, conversion recipe digests, open window, elected year for `latest`) with the current one; a match just moves `confirmed_at`, a difference rebuilds (`current.py:1-60`). Reads up to 14 days stale are answered from the head while the check is submitted as an operation and the response says `x-dfo-freshness: pending|stale`.
- **Head**: `subject_head` is one row per subject; `advance_head` is compare-and-set against the previous `materialisation_id`, in the same transaction as the `materialisation` insert. Many `materialisation` rows can point at one version. The worker's fence adds an operation-row lock.
- **What "live_refresh" is**: nothing to do with this; it is the principal gate for Presentation render routes. The currency check is exposed as `POST /api/datasets/frames/refresh` (`doors/refresh.py`), which answers `current`/`moved`/`pending` for a named frame and is itself gated by the `refresh` grant.
- **Reconciliation**: `reconciliation.py` is storage reconciliation (bucket listing versus `artifact_location`), not version reconciliation. Version-level repair is by maintenance tasks.
- **move_facts**: facts about a Parquet file's frame used by the analysis engine to guard calls; stored per `(version, digest, code-index+coverage stamp, judged digest)`, computed during render (8 s budget), refilled by the worker if skipped, swept per stamp after a release swap (`move_facts.py`, `operations/move_facts_*`). It adds two tables, two operation kinds, a daemon thread and about 2,900 lines (`move_facts` 895 + refill 1,251 + sweep 777).
- **Lineage**: for derived (`ops_`) versions, `lineage_continuations` and `lineage_incomplete` derive series-continuation and completeness facts from input versions, stored with the publish; `frame_recipe` holds the op tree, `replay_key` (unique) and `normal_form_hash`; `recipe_replay` and `replay_verdict` recompute recipes; `version_artifact_head` ties derived files to the raw heads they came from.
- A version's identity is separate from its **trace** (graph revision, coverage stamp, code index stamp, origin catalogue build): these are recorded, not hashed. Consequence: the same `cv_` can be produced under different traces, and its record is refreshed in place (section 3.1).

## 7. Duplication and near-duplication (concrete pairs)

1. `current.py:579 _store_head_hit_derived` / `:656 _record_head_hit_derived`, `manifest.py:1796 record_collapsed_head_version` (16 parameters), `doors/publish.py:856 record_published_frame` (220 lines), `analysis._store`, `serve._record_version`: five sites write a version and its links, each with its own describer and fact assembly (`version_descriptions.py` exists because of this: one describer factory per writing site). [V by grep and reading names; bodies not diffed]
2. `render.py:730 _reshape_groupby_collapse` (325), `:1236 _reshape_groupby` (144), `:3412 _reshape_stream` (209), `:2745 _stream_bare_pivot` (241), `:1380 _reshape_select_pivot_enrich` (163) and `groupby.py` (1,742): groupby/pivot appear in a streaming and a whole-table form each, plus `render.check_summed_read` again for move facts (the fold is run a second time just to see if it refuses, `move_facts.py:50-60`).
3. Three renewals (artifact_store `renew`, `operations/renewal.py`, `doors/files.py renew_and_resolve`) and two pin paths (`doors/pin.py`, `exports.PreparingCopy`) both through `retention_admission`.
4. Capacity doors: `door_executor.py` (seats, semaphores) versus the analysis door's per-caller share, publish seat logic (`doors/publish.py publish_decoded_cap`), `task_create_pool` (another bounded pool with its own shutdown), `HeadroomSemaphore`. Four bounded-pool idioms.
5. `codes.py` plus `codes_core`, `codes_analysis`, `codes_exports`, `codes_materialise` (464), `codes_publish` (21), `codes_refresh` (23), `codes_snapshot`: eight files for one catalogue; `codes_publish` and `codes_refresh` are 21 and 23 lines each and imported only by `codes.py`. [V]
6. `doors/definition.py` versus `doors/mint.py`: both resolve members, estimate, admit and call `serve_current`. `mint.py` hands `MintDeps` (27 fields) and definition builds `DefinitionDeps` (`current.py:275`); `Deps.to_definition_deps()`, `mint_deps()` and `serve_deps()` convert between three nearly identical dependency bags. [V]
7. `Deps` / `MintDeps` / `DefinitionDeps` / `ServeDeps` (`deps.py`, `mint_deps.py`, `current.py:275`, `serve.py:280`): four dependency carriers with overlapping fields.
8. `retention.py` and `recorded_rendering.serving_frames` and `current.plan_stored_render`: all decide "which stored frame serves this version".
9. Operation kinds in `operations/`: `head_check`, `render_ahead_queue`, `renewal`, `move_facts_refill`, `move_facts_sweep` each re-implement "create row, offer task create, tolerate refusal, log" (docstrings of each describe the same recovery contract).
10. Doc duplication: `datasets_api/README.md`, `docs/datasets-sync-ceiling.md`, `deploy/postgres.md`, `deploy/README.md`, module docstrings and `docs/conformance-*.md` all restate the same async/admission rules with numbers; the numbers appear in 3-4 places each.

## 8. Performance design

- **Where time goes** (from the docs' measurements; I did not run anything): inline mint cost is SDMX fetch plus frame build; move facts add 15-19% of mint time at 2,000,000 CRS rows, budget 8 s (README line 134); canonical frame statistics and profile at most 3.52 s over 2,000,000 rows. Hedged SDMX reads (`DATA_HEDGE_AFTER_SECONDS`) trade duplicate load for tail latency.
- **Memory**: the byte ledger is the design's centre. Measured and documented peaks: publish 26.9 MiB at 10k rows, 194.9 MiB at 250k, 721.5 MiB at 240k wide rows (about 6x decoded size); writers at 2.5M rows: Parquet 141 MB, CSV 366 MB, xlsx refuses past 1,048,576 rows (xlsx 407 MB at 462k rows); whole-table builds used 636 MB to 3.28 GB (`docs/datasets-sync-ceiling.md`, "Writer memory"). Process idle 1,190 MiB; worker 6 GiB with a 3,341 MiB single-holder ledger (4,531 MiB peak) and a start-up refusal if memory is too small. Measurements are from `scripts/measure_writer_rss.py` and a "Linux arm64" benchmark; no CI gate found [I].
- **Cached**: coverage snapshot per request (stamp and index), `RateTableCache`, graph client caches (label type 50,000, arcs 4,096, obs properties 5,000, obs 512 entries), resolved member families (`shared_enumerator`, keyed on graph generation), signed URLs (1 minute), head (15 minutes), render-ahead of groupby/cut renderings the analysis reads, `analysis_answer` rows, `version_stat_vars`, `move_facts`.
- **Recomputed**: canonical frame is stored and every later rendering rereads and reshapes it (8,192-row slices) rather than keeping rendered output; the summed-read fold is run during render and again in the refill; a head check re-resolves members from the graph; files past 30 days are re-rendered on click.
- **Event loop**: doors are async but every DB, GCS and materialise call is on an executor (`read_executor.run`, `work_executor.run`). Admission polling uses `asyncio.sleep(0.02)` on the loop (`door_executor.py:run`), fine. Blocking risk: a running thread continues after request cancellation and keeps its permit until it returns (`mint.py:1-12`), so a client timeout does not free capacity. `asyncio.wrap_future` handoff is timed (`queue`, `handoff` phases).
- **Measured ceilings**: sync 100,000 rows / 40 requests; async 2,000,000 rows / 800 requests; xlsx 1,048,576 rows; publish 250,000 rows, 129 MB body, Cloud Run 32 MiB HTTP/1 limit (about 150,000 `ai` rows) [D]; groupby fold 1,192,064 rows (API) or 2,000,000 (worker); 700 uncovered members; operation backlog 20; 3 attempts; 4.7 MB gzip for 250,000-row benchmark.
- **Request-based CPU**: the design assumes Cloud Run CPU throttling when idle (`task_create_pool.py` docstring, deploy warm probe) and works around it by joining task creates before responding, and static (never renewed) leases with no heartbeat thread (`retention_admission.py:1-60`).

## 9. Patterns worth keeping (with evidence)

1. Content-addressed immutable frames: `content_version` is a hash of frame bytes alone, so re-minting unchanged data is free and caches are safe (`content_version.py:133`, `finish.py:219`).
2. Deterministic operation ids and Cloud Tasks names: idempotent submit, dedup of concurrent identical requests, safe retries (`docs/datasets-sync-ceiling.md`, Dispatch).
3. Fencing token on the worker plus conditional UPDATE for claims, with the head advance locking the operation row (`worker.py`, `version_store.py:1996`). Correct crash semantics for at-least-once delivery.
4. Compare-and-set head advance in the same transaction as the audit row (`materialisation`), so the head always names the run that made it.
5. Pre-fetch admission from an exact coverage estimate (`admission.sync_estimate`): refusals before network and memory are spent, with structured refusal codes.
6. Pricing every memory holder from records before reading bytes (`pricing.py` rules 1-7) and refusing to start when ledger plus idle exceeds container memory (`config.py:864-884`).
7. Streaming writers with measured memory (`materialise.formats`, `render_and_store`), frame never held whole.
8. `artifact_store` itself: small, protocol-based, `deferred` view for batched inventory writes, sanitised errors that avoid leaking signed URLs.
9. Stable manifest links with late signing: manifests never contain expiring URLs.
10. Forward-only checksummed migrations with per-file transactions (`dataset_store/migrate.py`).
11. Server-Timing and per-door timing lines with named phases (`timings.py`, `delivery.py`): the system is observable.

## 10. Problems observed

Format: ID, problem, evidence, category, who it hurts, severity, confidence.

**High**
- **P1 Import cycle spanning the core.** 61 modules in one SCC (29 at module level) including all doors, `current`, `analysis`, `exports`, `render_ahead`, `app`; broken by 13 lazy imports (AST walk). Runtime `recipe_store.py:1372` imports `maintenance`. Category coupling. Hurts every change; no layer can be tested or reasoned about alone. High, verified.
- **P2 God modules mixing layers.** `maintenance` 7,930 (22 subcommands, 3 recurring, 19 backfills/migrations/Presentation admin), `render` 4,869, `analysis` 5,797, `current` 3,186, `version_store` 2,311 (writer, lister, head store, caches, rendering names). Complexity. Hurts every contributor; review cost scales with file size. High, verified.
- **P3 `datasets.operation` is a polymorphic job table.** Six job kinds discriminated by JSON keys in `request_identity`, one shared 20-row backlog, 10 migrations (0011-0065), user-visible poll semantics reused for system jobs (`operation_store.py:1-110`, `head_check.py`, `render_ahead_queue.py`). Evolvability. Hurts anyone adding a job kind, and user mints compete with housekeeping. High, verified.
- **P4 "Immutable" version row mutated in place and stored twice.** `immutable_body` JSONB plus 14+ fact columns kept in sync by code; eight UPDATE sites; re-mint rewrites facts (`version_store.py:520-780`, migrations 0030/0031). Category evolvability. Hurts correctness reasoning and backfills (each fact change needs a migration plus a maintenance task). High, verified.
- **P5 Health of docs vs code in the primary README.** 276 KB README in 424 lines with 15 paragraphs over 3,000 characters (longest 18,377) is unusable as a reference and cannot be diffed against code by a reader. It lists 6 doors and 15 routes while 20 door modules exist (`README.md:11`, `doors/`). `deploy/postgres.md:37-45` still says the surface mounts "the register door and mint door"; the connection budget (`postgres.md` "Connection budget") ignores the worker and maintenance jobs. Category operability. Hurts new engineers and reviewers. High, verified for README size and door count; the connection claim is inferred.
- **P6 Datasets hosts three products in one package.** Presentation concerns (`caller_allowance.card`, `maintenance` share take-down, reference gate, remint-card-descriptions, `assembler`), the analysis runner (15.5k lines, its own recipe tables and migrations), and dataset minting, with Presentation importing from 36 Datasets modules back. Category coupling. Hurts independent deploy, ownership and the redesign. High, verified.

**Medium**
- **P7 Admission is seven overlapping mechanisms** with the caller class implemented four times and ten-plus numeric ceilings in five files; API and worker settings are not cross-checked (`docs/datasets-sync-ceiling.md` worker section; `background_admission.py:1-35`). Complexity/operability. Medium, verified.
- **P8 Retention and pin accounting is over-engineered.** `copy_claim` state machine with generations, leases and a sweep; worst-case refund delay 550 s; four documented ways a unit can be repaid after a copy landed (`retention_admission.py:44-62`, `allowance.py:1-60`). Complexity. Medium, verified.
- **P9 Migration churn and deploy ordering.** 56 post-creation migrations touching one table; duplicate "after_deploy" backfills (0018/0019, 0017/0020); migration/image ordering enforced by prose (0024, 0051, `postgres.md`). Evolvability. Medium, verified.
- **P10 Dead and vestigial data.** `subject_head.signal`; collection rows and CHECK; `frame1` read path (377 mentions) with no writer; `identity_quarantine`; `frame_recipe_preimage`. Dead code. Medium, verified for signal and frame1, inferred for the rest.
- **P11 Naming collisions.** `version.py` / `versions.py` / `version_store.py` / `version_descriptions.py`; `live_refresh`; `serve`; `delivery`; `settle`; `current`. Naming. Medium, verified.
- **P12 Five version-writing sites and four dependency bags.** Duplication list items 1 and 7. Hurts change safety: a new fact column needs all five writers plus describers. Medium, verified by reading signatures; bodies not diffed.
- **P13 PostgreSQL layer split across five packages.** `dataset_store` (2,260 lines) vs SQL in `datasets_api` (version_store 80 table refs, maintenance 62), `spec_registry`, `artifact_store.inventory`. Coupling. Medium, verified.
- **P14 Sync mint threads are not cancellable and are lost at shutdown.** A timed-out request leaves its thread and permit until it returns (`mint.py:1-12`); 5 s shared drain then deps close "anyway" (`deps.py:437-455`, `door_executor.py:drain`). Operability. Medium, verified; deployed SIGTERM grace unchecked.
- **P15 GET is not read-only.** `GET /api/datasets/{id}` and `/options` can materialise, store and advance the head (`current.py:1-60`); a GET can occupy a work seat and ledger bytes. Inconsistency. Medium, verified.
- **P16 Connection budget unsafe by inspection.** `max_connections=50`, API pool 10 x 2 instances (documented), worker up to 4 instances [D], maintenance jobs; `postgres.md` counts only the API. Operability. Medium, inferred.
- **P17 Config surface.** About 71 documented environment variables for Datasets plus cross-field startup rules (`config.py:864-884`, `fold_rows_fitting`, `frame1_decode_fitting`); documented values like 1,509,949,440 bytes derive from three others. Complexity/operability. Medium, verified.
- **P18 Analysis load control is separate.** Per-caller share and settle executors for analysis (`DATASETS_ANALYSIS_*`), different from mint's classes (`doors/analysis.py:93`). Inconsistency. Medium, verified.
- **P19 Search imports.** Datasets mint logic reuses Search rules (`TimeWindow`, `check_role_kinds`, `role_read_years`), so Search engine changes can break minting (`kinds/spec_id.py:87-89`). Coupling. Medium, verified.

**Low**
- **P20** `recipe_golden` test tooling shipped in runtime package; `rendering_names` and `warning_backfill` are one-off repairs retained as modules. Dead code/testing cost. Low, verified.
- **P21** Eight `codes_*` files, two under 25 lines. Naming/structure. Low, verified.
- **P22** `MATERIALISE_RAW_FETCH_GUARD_ROWS = publish_models.MAX_ROWS` (`deps.py:91`): a mint ceiling floor borrowed from the publish model. Naming/coupling. Low, verified.
- **P23** `datasets_surface` takes 28 parameters; `render_and_store` 31 (`app.py:180`, `render.py:3640`). Complexity. Low, verified.

## 11. What makes this code hard to change safely (judgement)

1. **A fact is stored in many forms and changing it means touching the writers, the describers, the body JSON, the column, the backfill task, the stored-facts reader and the manifest model.** The move-facts, reporter-verdict, year-coverage and incomplete-after features each did this (migrations 0030-0063). There is no single place a version's fact set is declared.
2. **Behaviour is defined by prose contracts with numbers.** Admission ceilings, timeouts and image/migration ordering live in 200-line docstrings and 18 KB README paragraphs, repeated across files. No test or type enforces that the API's and worker's settings agree. A change is safe only if the author finds every restatement.
3. **The import cycle and the god modules** make unit isolation impractical; `current.py`, `render.py` and `version_store.py` are touched by almost every feature.
4. **Data migrations are code in the serving package**, gated by flags (`DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES`, `DATASETS_RECIPE_WRITE_FENCE`) and ordered by deploy runbooks. Runtime paths reference maintenance helpers.
5. **Concurrency correctness depends on subtle invariants** (give-back never blocks or runs ledger code inside ledger code, ledger holders never grow, a thread keeps its permit after cancellation, GC may free owners between bytecodes). They are documented carefully but any change to executors, ledger or leases needs the whole set in mind.
6. **Presentation and Datasets share tables, allowances, executors, a shutdown budget and a migrator**, so a Presentation change can need a Datasets migration or image order.
7. **Test volume**: repo-wide tests are 798,000 lines (brief); I did not measure the datasets share, so the real cost of a refactor is unknown.

## 12. Calls into `dfo-data-tools` and `dfo-analysis-engine` (not read in depth)

- `materialise.*` is the compute core: `materialise_group` (`serve.py:735-790`), `formats.write_*`, `bundle.assemble_bundle`, `content_version`, `reshape`, `projection`, `groupby_codes.collapse_codes`, `continued_series`, `dependencies`. Datasets calls it with explicit ceilings, deadlines and a row-progress hook. `dc_sdmx.SdmxClient` supplies the fetch with hedging. `series_coverage` supplies the estimator. `code_index` supplies decode, canonical identity, parties. `origin_catalogue` and `graph_release` supply a bound release context via contextvars.
- `dfo_analysis_engine` is used by `analysis.py` (evaluate, recipe, refusal, op_spec, anchor, calls) and `move_facts`/`derived`; the runner in Datasets owns root reading, storage, replay and warnings around it. `execution_identity` from the engine is stored with each recipe and compared on verify.
- Context is carried by contextvars (bound release, origin catalogue, caller class, request deadline) through `ContextCarryingExecutor`; this is implicit coupling between the HTTP layer and the library packages. [V]

## 13. Not verified

- Per-migration dates, authors and why `0005` is missing (shallow clone, 50 commits).
- Deployed Cloud Run settings (service concurrency, min/max instances, SIGTERM grace, worker connection pool size): live in the `infra` repo, not available. All "worker up to 4 instances / 6 GiB" statements are from `docs/datasets-sync-ceiling.md` and `deploy/postgres.md`.
- Whether the five version-writing sites duplicate logic line for line: only signatures and docstrings compared, not bodies.
- Any runtime behaviour: no code was executed. Performance numbers are quoted from docs and comments, not re-measured. No profile of event-loop blocking.
- Whether tests enforce API/worker setting agreement, or the 61-module cycle exists at import time under every entry point (lazy imports are executed only on first call).
- The HTTP contract, door list and status codes (A-other). Route counts here come from grepping `@router.*` and README, which undercounts routes registered through helpers.
- `packages/dfo-data-tools` and `packages/dfo-analysis-engine` internals, `dfo_frame_grammar` beyond `content_version.py`.
- Whether `version_revocation` has any operator tooling outside this repo.
