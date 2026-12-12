Verdict: the plan's consumer numbers hold, but Step 4 and section 6 name too few consumers. I found seven gaps, and four of them change the step's size or order. Read-only throughout. The analytics repository is not cloned, so its jobs are checked from `infra` only.

**1. `ai`'s deploy pipeline calls the job the plan deletes (changes size and order, high).**

- Section 6 deletes `reference-gate` and `list-frame-references` and names no consumer.
- `ai/.github/scripts/recipe_gate.sh:213` runs apis's `reference-gate` Cloud Run job before an `ai` deploy. `build-deploy.yml:128-141` calls the script.
- The gate skips the job only when every serving image reads level 2 and all can be read. Otherwise the deploy fails.
- The repository variable is wired in `infra/scripts/deploy-targets.sh:291`, `handoff.test.sh:170`, `ai/deploy/README.md:61` and `stacks/apis/datasets_reference_gate_job.tf`.
- Effect: remove the gate step and variable in `ai` first, then the job, its service account and the handoff line, in the same set as the Step 4 cut.
- The gate also protects rollbacks to older `ai` images, which is the hazard the plan only names for D1.

**2. `ai`'s buckets are bigger and harder to delete than stated (changes size, high).**

- There are two buckets, in dev and prod. `definition_store.tf:23` has a 30-day rule. `materialisation_store.tf:1-3` has no age rule, which is why it needs the back-fill.
- Both have `prevent_destroy`, `force_destroy=false`, and the `check-destroys.sh` guard on buckets. The runtime has no delete grant.
- "Read-only" means removing `objectCreator` from the runtime service account, which `common` (the shared `ai` package that owns the store) and four services write through.
- The store is in `packages/common/materialisation` (3,054 lines). `get_store` or `MaterialisationStore` appears in 12 harness source files, 7 in data-mcp, 5 in analysis-mcp and 1 in presentation-mcp.
- It also holds mint records and anchors. `run_steps` reads them for move facts (`harness/public_mcp/tools/steps/macros.py:166-175`).
- The infra comment says a derived frame holds the "only copy of its op-spec". `ai/deploy/README.md:139` says apis holds the recipe. Settle this before the back-fill rules for derived frames.

**3. Consumers the plan does not name (changes size, medium).**

- Four scheduled analytics jobs, per `stacks/telemetry/analytics_jobs.tf`:
  - **replay** (Mondays 06:00) calls `POST /api/datasets/analysis` with `verify` plus share-sample (`stacks/apis/verify_principal.tf:1-8`). D3 covers share-sample only.
  - **topics-specs** (daily) calls apis for spec members.
  - **edge** (hourly) stores `spec_id`, `content_version` and `file_digest` parsed from `/api/datasets/` paths (`analytics.tf:262-276`).
  - **call-specs** (hourly) reads spec ids from Langfuse observations.
- The website's daily Library share check (`stacks/website/library_share_check.tf:154`, `website/db/library-share-check.ts`) reads shares, slot cards and rows. It will alert as Step 4 moves pins, and it can serve as a gate.
- Live refresh: the website's `/api/share/[id]/cards/[cardId]/refresh` leads to `ai` `studio/refresh.py` (923 lines) and `cards/rolling/recipe_replay.py` (1,042 lines). Those call `frames/refresh`, `recipes/replays`, `frames/{spec}/{cv}/recipe` and `analysis/anchor` (`common/apis/client.py:101-106`). None maps to routes 1-20 of 05, and the plan lists only refine and card writes.

**4. Stored references are described too narrowly (changes size and order, high).**

- The plan says "`ops_` and `ocv_` references in the consumer databases are rewritten once". The stores hold more:
  - Website `share_ref` holds `spec_id`, `content_version`, `artifact_digest` and `identity` (`db/schema.ts:127-143`).
  - Website `conversation.data` and `share.data` hold widget frames (`db/card-ref-backfill.ts:30-50`).
  - The `ai` harness database holds `spec_id` and `content_version` in `conversation_card_lineage` (`0004_card_lineage.sql`) and `turn_specs`.
  - SDK users hold saved JSON and a digest-keyed local cache (`sdk/python/src/dfo/_datasets/stored_versions.py`, `dataset.py`). These sit outside any database the plan can rewrite.
- Snapshot downloads find the file by stored digest in the old manifest (`website/src/lib/search/shareDownload.ts:243-253`). A `308` to a kept `cv_` does not carry the digest, and route 11 selects by `format=`.
- Step 3 changes `spec_` ids and identity, so `share_ref.identity` stops replaying.
- Only `website_share_migrate` and `website_migrate` jobs exist. The one-off rewrite job is new infra work, needed before the first new id is stored.

**5. Fixtures are not mentioned (changes size, high).**

- `ai/evals`: 414 files name `spec_` ids, 52 MB.
- `ai` tests: 199 files name `/api/datasets` or spec ids.
- Website: 62 fixture files, including `e2e/studio-replay/fixtures/*.json` with `ops_` and `ocv_` ids.
- SDK: 68 files.
- Wire-pair fixtures: `ai/packages/common/tests/fixtures/dfo_apis_live_refresh_wire_pairs.json` and `website/src/lib/studio/test/fixtures/wire-pairs.json`.

**6. Minor corrections (correction of fact).**

- `strict-fields.json` is not in the SDK. It lives in `spec-kit/python/client-contract/src/dfo_client_contract/strict-fields.json` and is synced into the gitignored `sdk/contract/`. `scripts/gen_wire.py:67` reads it, so deleting it needs a new generation source from Step 2.
- Step 7's "`ai`'s three MCP services (about 20,000 lines)": data-mcp alone is 20,180 source lines and the three total 40,690 (analysis-mcp 13,055, presentation-mcp 7,455). Medium confidence on what the plan meant.
- I found no "early-mint settle" in `ai`. Cannot be checked.
- The website issues API keys with quotas (`db/migrations/0029_api_keys.sql`, `scripts/api-key-sdk-demo.py`). Outside v1 callers are likely, which bears on the "no long 410 window" rule in section 7. Low confidence.

**Claims checked and true:**

- Mint ledger is 288 lines: `ai/services/data-mcp/src/data_mcp/get_data/ledger.py`.
- `get_data` code is about 5,000 lines: `get_data/*.py` totals 4,756.
- Search digest is 973 lines: `data_mcp/search/digest.py`.
- `view.ts` is 2,897 lines: `website/src/lib/search/view.ts`.
- The working bucket has a 30-day age rule: `stacks/dcp/dfo_datasets.tf:81-90`.
- The pinned bucket has no age rule: `dfo_datasets.tf:129-152`.
- `ai`'s frame bucket has no age rule: `materialisation_store.tf`.
- The website has `x-dfo-artifact-tier` logic: `website/src/lib/proxy/datasetReads.ts:138`.
- The SDK has `held_until` handling: `sdk/python/src/dfo/_datasets/dataset.py`, `pin.py`.
- The website calls the v1 pin route: `website/src/lib/search/snapshot.ts:141`.
- The `share_token` table exists: `db/schema.ts:159`.
- The cache rule excludes Authorization and `x-api-key`: `cloudflare_rules.tf:209-210`.
- Background mint admission already exists: `get_data/admission.py:47`.

**Not checked:** the analytics repository's code, production row counts, the GitHub repository variables, the contents of the ADK session JSON, and the service repository.
