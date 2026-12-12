# 07 Migration from `/api/v1` to `/v2`

This document orders the work that takes the Development Finance Observatory API from today's `/api/v1` to the target in `05-target-contract.md` and `06-target-architecture.md`. It is the current plan. Needs (N-, F-) and scenarios (Q-) are defined in `02-needs.md`, problems (P-, G-) in `03-problems.md`, invariants (I-) and constraints (K-) in `evidence/A16-rationale-invariants.md`. File paths follow the working tree and will move as the code reorganisation lands.

Labels: [M] measured, with the source; [E] estimated, with what it is built from; [A] assumed. One engineer-week is one person for one week. The team on this work is one to two engineers [A]. Every effort figure is an estimate, and a total is never more certain than its least certain part.

## 1. The approach in one page

The outside is written new. The inside is kept.

- **Written new, under `/v2` on the running `api` service:** the contract and its routes, the OpenAPI document, the service document `GET /v2`, and problems with `action`. Access (website-issued tokens, tiers, the per-instance rate, the daily limits and the spend breaker) is new too. So are the card routes, the answer projection and its five-event stream, the MCP adapter, and the data clients in `ai`, the website and the SDK.
- **Kept and reached through seams:** the Search engine (interpretation rules and pipeline), the build core (`materialise`, facet election, units, content versions), the analysis engine (`dfo_analysis_engine`), the graph release builder, and card validation and assembly.

The test estate decides this [E, `evidence/A19-test-portability.md` §6]. Under a new contract over the kept core, about 63% of the 21,369 test functions pass unchanged (range 41% to 83%), about 32% need a reader swapped, and about 5% die. The shared packages are 91% to 100% unchanged. A rewrite of the Search pipeline alone would kill about 49% of the 8,994 tests in its scope (4,401 functions). The eval corpus (671 cases, 645 eligible to gate) states its expectations in domain terms. It reaches the response through 42 literal field paths in one layer, so it can prove a new contract over the old engine. Nothing proves a new engine as cheaply.

Those tests survive only if three seams stay intact. The first is the graph client fake (`FakeGraph`, 365 files, 5,544 functions). The second is the SDMX client fake (`FakeSdmxClient`, 292 files, 4,511 functions). The third is the model fake (`FakeLLM`, 95 files, 1,846 functions) [M, A19 §3]. New behaviour such as bounded and hedged reads sits behind today's client method signatures. `Spec` and the request models stay internal types and the adapter translates. Changing them would move the estate to the 41% band, because 414 test files import `search.models` [M, A19 §6].

How the change moves:

1. New resources are added to the running service one route group at a time. `/v1` and `/v2` share one process and one core. There is no compatibility adapter and no second service.
2. Every capability moves in one coordinated set of pull requests across `apis`, `ai`, the website and the SDK, merged and deployed together. The v1 route group that capability used is deleted in the same set. Revert is `git revert` of the set, until that step's point of no return.
3. Every step names one check that can fail, its size, its point of no return and how to back out before it.

This is fixing in place. Where a resource is new (a version with stored facts, a job, a card with an owner) it gets a new route, and the `/v2` prefix keeps old and new shapes apart while both exist. Whether the prefix reads `/v2` is a naming choice, not a programme.

## 2. Before anything else: deletions that pay whatever happens

These ship first, one pull request or small set per item, independent of `/v2`. Order is lowest risk first. Sizes in lines are source lines. Test lines removed are roughly one to two times as many [E].

| # | What goes | Where | Lines removed | Check before merge | Size [E] |
| - | --------- | ----- | ------------- | ------------------ | -------- |
| D1 | The publish door, which has no caller | `src/datasets_api/doors/publish.py` 1,948, `publish_body.py` 761, `publish_models.py` 861, `codes_publish.py` 21. Move `MAX_ROWS` to a constant. Lift `fastapi<0.166` at `pyproject.toml:50` | 3,591 [M, wc] | A search of `ai`, `sdk` and `website` for `frames/publish` finds generated types only. The suite passes on the newest FastAPI minor | 0.5 |
| D2 | One-off maintenance tasks that have run: `backfill-*`, `remint-card-descriptions`, `normalise-recipes`, `restore-recipes`, `diff-recipes`, `record-recipe-golden` and their helpers (`warning_backfill.py` 1,299, `recipe_golden.py` 286, `dataset_store/warning_formats.py` 200). Then `settle` and `rewrite-warnings`, then the frame1 read path | `src/datasets_api/maintenance.py` (7,930 lines, 22 subcommands) | 4,000 to 5,500 [E]; frame1 path 800 to 1,500 [E] | Every task's `*_verified` or `*_backfilled` line is found in production logs before its deletion. `settle` and `rewrite-warnings` go only when no older image can serve. Frame1 goes only after `backfill-frame1 --verify` passes in production. `sweep`, `age-operations` and `take-down-share` stay | 1 to 2 |
| D3 | One-off routes: `PUT /api/presentation/shares/{id}/import` and `GET /api/presentation/share-sample`, with their `share_import` and `verify` principals | `src/presentation_api/doors/shares.py` | 400 to 800 [E] | The website's share migration (`website/db/share-migrate.ts`) has finished in production. The replay probe reads shares by SQL | 0.25 to 0.5 |
| D4 | Dead discovery plumbing: the Datasets and Graph `json-schema` routes, `SCHEMA_ROUTE_LIVE` (`src/datasets_api/doors/meta.py:230`), and four of the five `version.py` copies (`datasets_api` 163, `graph_api` 126, `presentation_api` 131, `skills_api` 105) folded into `dfo_platform/version.py` | as named | 500 to 800 [E] | Search's `GET /api/search/json-schema` stays: the eval harness scores field paths against it (`src/search/eval/checks/base.py`). Per-surface `healthz` and capabilities stay until `ai` stops probing them | 0.5 |
| D5 | The 156 of 279 settings that nothing sets, turned into module constants | `datasets_api/config.py` 1,048, `search/engine/config.py` 1,126 and the other settings classes | 1,200 to 2,000 [E] | A set difference of setting names against the deploy workflows, `justfile`, `.env.example` and the infra repo is empty for every name converted. About 100 of these are set by tests, which patch the constant instead | 1 to 2 |
| D6 | `graph_generation`, which polls the Cloud Run Admin API every 60 s; caches key on the bound release id instead | `packages/dfo-data-tools/src/graph_generation` | 838 [M, wc], and an Admin API grant | No cache depends on the code revision. Every cache depends on the data. Removing the import in `dfo_platform/single_flight_cache.py:61` breaks the 12-package cycle | 1 |
| D7 | Three pointer-recheck loops merged into one `PointerFollower` | `graph_release/service.py:650-672`, `origin_catalogue/service.py:150-185`, `src/search/catalogue/service.py:98-125` | 200 to 300 [E] | Release, catalogue and origin swaps pass their existing tests | 0.5 |
| D8 | The Skills surface: guides served as files in the image | `src/skills_api` and `skills_index`, 3,996 lines [M, wc] | 3,000 to 3,500 [E] | Guide authors agree to edit files, with `AgentSkill` graph nodes retired. `ai`'s skills client reads the files' route. The 22.5 s skills wait on a new instance is gone | 1 to 1.5 |

Total about 6 to 9 engineer-weeks [E, the sum of the rows]. With two engineers that is about three to five calendar weeks.

Some work waits for the contract change that touches it, so that nothing is done twice. That covers the resubmit and promote assemblers (step 5), the shared-secret principals, admission classes and response-cache layers (step 6), and the job table (step 4).

## 3. Day one evidence

Nobody outside the team is known to call the API. That is a belief until two queries confirm it. The key table cannot see anonymous v1 callers, who do not need a key, so the request logs are the evidence.

| Query | Source | If it shows | Then |
| ----- | ------ | ----------- | ---- |
| Keys by account, and calls per key over 30 days | Website `apikey` table; `api key call` log lines (`keyId`, `outcome`) | A key belonging to an account outside the team and used in 30 days | That caller's route groups get `Deprecation` and `Sunset` headers and stay on frozen code for a notice period the owner sets. The `later` key routes in 05 meet their trigger if the caller needs a higher rate or unattended writes |
| Requests by route and caller over 30 days | Website request log (`caller`, `path`, `kind`, `agent`, `agent_name`, `tier`); `dfo-apis` Cloud Run request logs; `/mcp` lines | Only the website, `ai`, the SDK journeys and team scripts | No compatibility work at all. v1 route groups go as their first-party callers move (section 7) |
| The same, for non-browser agents on `/api/v1` and `/mcp` | Same | An outside script or MCP host | Its route group is kept as above. For `/mcp`, the edge forwards to the new address for the notice period and does not answer `410` |
| PyPI and npm downloads of the SDK | Package statistics | Downloads beyond the team and CI | Installed SDKs get the same notice period on the routes they call. SDK generation (section 9) meets its trigger |
| Graph reads over 2 s and over 25 s | Cloud Run logs | Whether 30 s graph reads happen in production or only in dev | Sizes step 0's bound and hedge. The change ships either way because it is cheap |
| Verify lines of the one-off tasks, and whether the share migration finished | Production logs and website `share` tables | Which D2 and D3 deletions can go now | Unconfirmed tasks wait until their verify line is seen |
| Revisions of cards made through MCP or the API in 30 days | Presentation request logs | How many people would lose edit rights if ownerless cards become read-only (step 6) | Above a handful, the claim route moves into step 6 |

Size: under one engineer-week [E].

## 4. Step 0, two to three weeks

Four items and the eval gate. Everything here ships to today's callers on `/api/v1` with no contract change. Terraform changes go to the infra repo, producer stacks before consumers.

1. **Per-call logging, first.** One structured log line per request with per-upstream timings (stage, model, latency, hedged, cut, memo hit, instance age) into the existing BigQuery sink, `Server-Timing` and a trace id header. A weekly saved query reads it. Without it the next item cannot be tuned and every later target stays provisional.
2. **Bound and hedge graph reads.** Every Data Commons graph read is bounded at about 2.5 s and hedged once at that endpoint's logged p90, through the degraded-read path. Engine p99 should fall from about 21 s towards 8 to 10 s [E, from two recorded 30 s reads that answer in 2 to 5 s once bounded, `evidence/A18-performance.md` §0]. Check: the daily count of graph reads over 2 s and over 25 s, and an unchanged degraded-answer rate on the nightly eval.
3. **Warm before ready.** One warm `api` instance with CPU always allocated and an HTTP startup probe on `/readyz`. The Graph schema, usage documents and UN terms are built before ready. A short sweep sets vCPU and memory from measured RSS (8 GiB if two releases are resident during a swap). Check: zero `503 service_unavailable` with cause `schema_building`; the share of requests served by an instance under 60 s old, which is also the trigger for a second warm instance (above 1%).
4. **The `accepted` event** before any upstream call, so the first event moves from 1.0 to 1.4 s to under 0.3 s [E]. Check before release that the website's stream parser and both SDKs ignore an unknown event kind.
5. **Eval-gate stabilisation.** The gate is live Gemini plus live SDMX and passed 10 of 30 recent runs [M, A19 §5]. It cannot tell a regression from sampling, data movement or a flaky shard. So:
   - Record a full-corpus bank of every model response and every SDMX and graph read for the 645 eligible cases. Key it by stage name, a hand-assigned answer version and the request digest, not by prompt text.
   - Replay it offline on every pull request. Replay is deterministic, so its output can be compared exactly.
   - A CI test fails when a prompt or output schema changes without an answer-version bump. A bump re-records the bank.
   - The live gate runs nightly as a trend: pass rate per case over a rolling 14 nights, pushed to Langfuse.

"Equivalent", for every later step, means two things. Offline replay is identical: the same parts, statuses, dataset ids (compared under the id map after step 3), sentences, assumptions and warning codes, read through one neutral answer view. The live trend stays within thresholds. The nightly pass count is no more than 2 percentage points below its trailing 14-night median. No case that passed on 12 of the last 14 nights fails three nights running [A, thresholds set from the first month of trend data]. The 128 known failures are reported, not gated.

Size: 3 to 5 engineer-weeks [E]. The estimate is built from logging 0.5 to 1 and bound and hedge 0.5 to 1. It also counts warm instance and Terraform input 0.5 to 1, `accepted` 0.25, and bank and replay 1.5 to 2. With two engineers, about two to three weeks.

## 5. The core programme

Seven steps, in order. A step starts when the one before it has passed its check. Design work for the next step may overlap. The sizes sum to 21 to 36 engineer-weeks [E], about 20 to 35 in round numbers. Identity version 2 accounts for most of the spread.

| Step | Ships | Size [E] | Built from |
| ---- | ----- | -------- | ---------- |
| 1 | Durable memo | 2 to 3 | One table and adapter over canonical keys that already exist |
| 2 | spec-kit folded in, OpenAPI committed | 1 to 2 | Mostly file moves and re-pointing three repos |
| 3 | Identity version 2 spike | 4 to 8 | Rules not yet written, low confidence |
| 4 | Data path with retention | 5 to 8 | Two handlers and one job protocol over the kept build core; about 5,000 lines of retention code deleted |
| 5 | Answer projection and stream | 4 to 7 | A mapper over the kept engine; Search tests 65% unchanged, 32% adapter [E, A19 §6] |
| 6 | Route-by-route clean-up, cards, nodes | 3 to 5 | Card routes over today's store, token checks, remaining v1 groups |
| 7 | Go or no-go: public host and MCP adapter | 2 to 3 | A small infra change and seven thin tools |

With deletions (6 to 9), day one (under 1) and step 0 (3 to 5), the whole programme is about 30 to 50 engineer-weeks [E]. That is about 4 to 7 months with two engineers and 7 to 12 months with one [A, at about 80% of time on this work].

**v1 freeze.** `/api/v1` is frozen on its existing code once step 1 has shipped, on a date the owner sets after the day-one evidence. From then v1 takes bug fixes only, and nothing beneath it changes except code deleted in the same set that removes the v1 route using it. Retention (step 4) is the one exception, stated there.

### Step 1. The durable memo

- **Ships:** one table in the existing Datasets database for complete answers whose two samples agree, and for extraction readings. The key is the release content the interpreter read, a hand-assigned answer version and the resolved model names; a relative-date answer is stored under a dated key. A Postgres fault skips the lookup. It serves v1 resolves at once.
- **Consumers:** none change.
- **Deleted:** nothing yet. The L2 and part-memo layers are measured for a week and go in step 6 if they add little.
- **Check that can fail:** offline replay is identical with the memo on and off. Memo hit and miss counts are read across instances. Memo lookup p95 stays under 20 ms [A]. Release flips per day are read from the log line. If flips empty the memo several times a day, the key is narrowed to what the interpreter read before the step closes.
- **Point of no return:** none. **Back out:** a setting turns the lookup off and the table is dropped.

### Step 2. spec-kit folded in, OpenAPI committed

- **Ships:** the identity vectors (137), unit vectors (50), unit registry, code registry and SDK client scenarios move into `apis/contract/`. The OpenAPI document, with the error responses every route raises, is committed and tagged with apis releases.
- **Consumers:** the SDK reads `contract/` from a tagged apis release. The website reads its codes from the same tag and drops its copied `proxy-codes.json`.
- **Deleted:** ten spec-kit pins and the 207-line changelog comment (`pyproject.toml:208-415`), the SDK's `scripts/sync_contract.py` (288 lines) and its pin gate.
- **Check that can fail:** all vectors and the SDK scenario replay pass from the new location. A trial additive field reaches the SDK in one apis pull request and one SDK pull request.
- **Point of no return:** archiving the spec-kit repository. **Back out:** restore the pins.

### Step 3. Identity version 2, a gating spike

- **Ships:** frozen identity rules, published vectors beside the 137 existing ones, and a rehearsal on a production snapshot of the Datasets registry. The rules are slots keyed by property from an append-only taxonomy, no graph state in the hash, and a node-alias table for renamed Data Commons ids. The rehearsal recomputes every stored definition, then maps it or lists it with a reason. It writes a collision report. Every new id with more than one old id must show byte-equal frames on one fixed release, or be listed for a named successor. The owner decides the name (`ds_` or `spec_` with a version) before the rules freeze.
- **Consumers:** none. No id is issued, so no preview ids exist.
- **Deleted:** nothing.
- **Check that can fail:** an empty collision report or a reasoned list the owner accepts. Every old vector maps to exactly one new id. Zero id changes occur across two recorded releases in offline replay of the corpus (Q-05).
- **Point of no return:** the first new id served to a consumer that stores it, in step 4. **Back out:** if the report is not clean after one revision of the rules, the owner decides between more spike time and shipping step 4 on today's ids with Q-05 open.

### Step 4. The data path, with retention as one rule

- **Ships:** routes 1, 2, 5, 6, 8, 9, 10, 11 and 12 of 05. They give one version request with stored facts and frozen labels, `Prefer: wait` on the version request and the job read, problems with `action`, and reads that write nothing. Facts are computed in the pass that writes the Parquet. Builds under the synchronous estimate run in `api` in a thread with `pyarrow.csv`, at most one per vCPU. Larger builds go to the worker through Cloud Tasks with the job row, the `dispatched_at` recovery, a lease renewed by the progress write and quarantine after two out-of-memory attempts. Container concurrency is set to about 250 with per-class caps in the application. The id map table, `308` from old dataset ids, and retention (section 6) ship here too.
- **Consumers, same set:** `ai`'s data MCP server calls the one-call path for `get_data` and `run_steps`; the Studio harness's early builds use `priority=background`. The website's share downloads and snapshot shares use the version and rows routes. The SDK's fetch moves in both languages. Stored `ops_` and `ocv_` references in the consumer databases are rewritten once.
- **Deleted:** v1 mint, operations, files, exports, register and analysis routes. In `ai`, the frame store, definition store, mint ledger (288 lines), early-mint settle and most of its `get_data` code (about 5,000 lines with digests) go. In the SDK, the recovery ladder, version walk and `strict-fields.json` go. Move-facts refill and sweep (1,500 to 2,000 lines [E]) and the retention code in section 6 go too.
- **Check that can fail:** an agent `get_data` on a stored version is one tool call and two API calls, counted once with a counting fake. The GET ratchet passes for the new routes. The frame back-fill leaves zero cited frames without a kept version. The 20-question, 5-dataset benchmark meets the provisional Q-02 targets. The daily SDK journey passes in both languages.
- **Point of no return:** deletion of `ai`'s buckets, and the first new id stored by a consumer. **Back out:** revert the set; `ai`'s buckets are read-only, not deleted, until the back-fill check passes.

### Step 5. The answer projection and the five-event stream

- **Ships:** routes 3, 4 and 7. They give the answer of about 70 fields, `text` edits on `POST /v2/answers` with `base`, options for refine and five events. They also give a buffered body drained from the same generator, the memo written before the final `result`, and a run that completes after a disconnect. The daily limit row and the global model-spend breaker ship here, because the `answer` class writes already. The first pull request makes the eval checks read a neutral answer view, so the 42 paths become one mapper.
- **Consumers, same set:** the website's search client and view mapper; the Studio harness's refine path; `ai`'s `search` and `refine` tools; the SDK's `ask` in both languages.
- **Deleted:** the v1 resolve and resubmit routes. The resubmit and promote assemblers go once edits read stored definitions and the 10 resubmit cases pass (about 4,800 to 6,900 lines [E]; `engine/entry/dataset_resubmit.py` 1,243, `region/promote_*.py` 3,414, `region/resubmit*.py` 1,370). The website's hand-written stream union and most of `view.ts` (2,897 lines) go. So do most of `ai`'s search digest (973 lines) and refusal mapping (about 5,000 lines across `ai`).
- **Check that can fail:** offline replay identical through v1 and v2 for the days both exist. Stream equals buffer on recorded responses. The 15 s answer deadline is adopted only after the corpus has run under it, the share of changed answers is known and partial answers stay under 2%.
- **Point of no return:** deletion of the assemblers and the v1 resolve route. **Back out:** revert the set, and the website returns to v1 resolve.

### Step 6. Route-by-route clean-up

- **Ships:** routes 13 to 15 (nodes) and 16 to 20 (cards) of 05. Cards and pages are served from today's Presentation tables, with components as cards and shares as pages. Every card and page gets a `card_` id with a map row, an owner column, the revision as the `If-Match` value, and the 24-hour create de-duplication. Card writes take a website-issued token (ES256, 10 minutes). The Studio harness obtains one per relayed turn. Owners come from the website's `share_token` table. Cards with no known owner become read-only. A one-page threat model, account deletion and takedown authority are written first. The remaining writing GETs are fixed. Principals become the IAM-verified service account mapped to grants. Admission collapses to one bounded executor per class. The duplicate rules of section 10 are deleted one per pull request.
- **Consumers, same set:** `ai`'s `chart` and `describe` tools; the Studio harness's card writes; the website's shares, Library, share and embed pages and pickers; the SDK's `keep()` (a `source` card) and cards.
- **Deleted:** v1 Presentation component and share routes, the v1 pin route, and v1 Graph routes other than the Explorer's. Write tokens for new cards, the website's `share_token` writes, L2 and part-memo cache layers if their measured hit rate is low, and settings whose surface died go as well.
- **Check that can fail:** zero first-party calls to every removed route group in the week after its set ships, read from the log line. `PATCH` without `If-Match` answers `428`. The invariant register lists a test id for every new or changed invariant row.
- **Point of no return:** the first card created with a `card_` id and an owner. **Back out:** revert per route group before that.

### Step 7. Go or no-go: the public host and the MCP adapter

- **The owner decides** once steps 4 to 6 are in use through today's IAM-only path.
- **Ships on go:** `api.developmentfinance.org` in light form, with the anonymous tier, website-issued tokens for writes and the per-instance token bucket behind the Cloudflare rule already deployed. It also has the spend breaker, the anonymous build cap of 100,000 rows and no keys. Internal callers use the public host. The flood guard is merged into one of Cloudflare Pro's two existing rate-limit rules and answers with a problem body. No response computes before its first byte, so responses stay inside the 100 s origin timeout. The edge header is rotated. `X-Robots-Tag: noindex` and a disallowing `robots.txt` ship with it. Dev stays IAM-only. The MCP adapter moves into `api` as `/v2/mcp` with seven tools, the 2,000-character text cap and 50 tokenless cards a day per address.
- **Consumers, same set:** MCP clients and the website gateway, which shrinks to page concerns.
- **Deleted:** `ai`'s three MCP services (about 20,000 lines [E]), the website gateway's key, limit and cache code for API traffic.
- **Check that can fail:** 429 and 503 include `Retry-After` and a problem body, at the edge too. The text cap test runs on the largest corpus answer and a 44-series version. `ai`'s planner evals pass against the in-process tools.
- **Point of no return:** publishing the host address to outside callers. **Back out:** route first-party traffic back to the internal path.
- **On no-go:** the internal path stays, `ai` keeps a thin MCP client over `/v2`, the website gateway keeps keys and edge rules, and P-07 stays open.

## 6. Retention migration

Data are temporary by default and kept by a card (05, Retention). A version expires 30 days after it was built. A definition expires 12 months after its last version request or creation. The migration runs in step 4, after identity version 2, so every kept object is mapped once to its final id.

1. **Today's pins become kept versions.** Every object in `datasets-pinned` gets a version row with `kept_at` set and a map row from its old version id. Old ids answer `308` to the kept `cv_`. The bytes do not move.
2. **Frames cards cite in `ai`'s stores are back-filled first.** For every card or Studio conversation that cites a frame pair in `ai`'s bucket, the bytes are written to the pinned bucket as a kept version, with a map row from the old pair. Only then are `ai`'s stores deleted. A rebuild would serve today's data, not the cited data (I-16).
3. **The working bucket's 30-day lifecycle rule stays.** It is the expiry. No sweep, renewal or reconciliation code runs.
4. **Keeping is one function.** It copies a version's objects to the pinned bucket with `if_generation_match=0` and sets `kept_at`. In step 4 today's share and component creates call it in place of the pin door. This is the one change beneath frozen v1 code, because those routes keep their callers until step 6. The v1 pin route becomes a call to it until step 6 deletes it.
5. **What is deleted** [E, from the files and call sites]:

| Today | Lines today | After |
| ----- | ----------: | ----: |
| `doors/pin.py` (promotion walk, three budgets, repair paths) | 465 | about 60 |
| `retention_admission.py` (copy claims, leases, refunds) | 556 | 0 |
| Pin kinds and claim code in `allowance.py` | about 400 of 737 | 0 |
| `retention.py` (serving-frame walk) | 152 | about 10 |
| `operations/renewal.py` and renewal call sites | about 550 | 0 |
| `reference_store.py`, `reference-gate`, `list-frame-references` | about 775 | 0 (a `kept_at` column) |
| `reconciliation.py`, `sweep-export-claims` | about 250 | 0 |
| Exports (`exports.py`, `doors/exports.py`, `export_store.py`, `codes_exports.py`) | 1,675 | about 150 (the bundle as a stored file) |
| Tier branches in `artifact_store/store.py`, pin paths in `presentation_store/frame_store.py` | about 600 | about 100 |
| **Total** | **about 5,400** | **about 320** |

With them go 10,000 to 15,000 test lines [E], the copy-claim table, `artifact_reference` and Presentation's write to it. Two scheduled tasks, three budget settings, the `x-dfo-artifact-tier` header logic in the website and the SDK's held-until warnings go as well.

## 7. The v1 surface

- **Frozen** on its existing code after step 1, on the owner's date (section 5).
- **Coordinated cuts.** Every capability moves in one set of pull requests across `apis`, `ai`, the website and the SDK. Its v1 route group is deleted in that set. Groups go in steps 4 (datasets), 5 (search), 6 (presentation, pin, graph except the Explorer) and 7 (`/mcp`).
- **Removed routes** answer `410 route_removed`, action `stop`, with `next` naming the v2 request.
- **Permanent redirects** stay for share and embed links (`/s/{id}`, `/embed/{id}`, resolved through the card map) and for old dataset ids (`spec_` to the new id). Nothing else redirects.
- **No shadow traffic, no long `410` window, no `Deprecation` or `Sunset` headers**, unless day-one evidence shows an outside caller. Then that caller's route groups get those headers and stay on frozen code for the notice period the owner sets, and the matching `later` items in section 9 meet their triggers.

## 8. The in-flight reorganisation

It keeps moving code the programme keeps unchanged: `materialise`, `dfo_analysis_engine`, `graph_release`, `code_index`, `statvar_members`, `series_coverage`, `dc_graph` and `dc_sdmx` (with the method signatures the fakes implement), and the Search rule modules. It should make one move first, as a standalone pull request with a shim. The Data Commons client goes into `graph`, and election, projection and held-back predicates go into a `rules` layer below it, because `graph_api` imports `materialise` in 25 places.

It leaves alone code the programme deletes or re-cuts. That includes the `datasets_api` doors, `maintenance.py`, the pin, retention, renewal, reference, export and move-facts modules, and the `presentation_api` doors. It includes `skills_api`, `skills_index`, `graph_generation` and the per-surface `version.py` modules. It also includes `artifact_publication`'s recheck loops, Search's `engine/entry`, `region/resubmit*` and `region/promote_*`, the response-cache modules, the admission modules, principals and the settings classes.

During step 0 it also pauses on the graph clients and the startup path, which step 0 edits. No import-linter contract is written against an intermediate layout. One forbidden-import contract serves as a ratchet.

## 9. Later, on a trigger

| Item | What it is | Trigger | Size [E] | Left open until then |
| ---- | ---------- | ------- | -------- | -------------------- |
| API keys | `/v2/keys` routes, no usage counter | The first outside developer who needs a higher rate or unattended writes | 2 to 3 | Scripts read anonymously at the anonymous rate and cannot write |
| OAuth for hosted MCP clients | User identity for hosted agents | A hosted client needs user identity | 2 to 4 | MCP cards are tokenless, 50 a day per address, unowned |
| Cards and pages store | One cards table, shares moved into pages with owners, Library tables folded, a claim route for write tokens, the Presentation database merged | Listing one's saved work is asked for, or owners are needed beyond cards | 3 to 6 | Ownerless cards are read-only, the website keeps its share tables, and P-13 stays open in part |
| SDK generation | Python and TypeScript types generated from OpenAPI | PyPI or npm downloads show users outside the team | 3 to 6 | Every wire change needs hand edits in two languages (part of P-09) |
| Job consolidation | Release and admin jobs folded into one job per kind | A job's feature is deleted, or a schedule needs a second copy of a fix | 3 to 5 | Eight jobs and six schedules (P-15, P-16 in part) |
| Edge-cached answers | Answers cached at the edge by release | About 1,000 answers a day | 1 to 2 | Repeats answered by the memo at the origin, 0.1 to 0.2 s [E] |
| Tracing and SLOs | Spans to Cloud Trace, burn-rate alerts, a nightly benchmark | A latency question the log line cannot answer, or volume enough for alerts | 2 to 3 | No per-request waterfall. The weekly query is the view |
| Every build on the worker | Small builds leave `api` | Interactive answer p95 more than 2 s worse while a build runs in the same instance | 2 to 4 | Small builds share the answer process |
| Job cancel | `DELETE /v2/jobs/{id}` | Abandoned builds measurably occupy worker slots | 1 | Abandoned builds run to the end |
| Model and checks | `GET /v2/model`, `POST /v2/checks` | The owner rules them public, or an outside data engineer asks | 2 to 3 | The Graph Explorer uses today's Graph routes |
| Interpretation refactor | A frozen interpretation context, `ResolveState` (207 fields) split into per-phase results, starting by re-keying the 1,631-response test bank by stage and answer version | Search fix-to-feature ratio above 3 for a quarter, or a feature that cannot land without adding to `ResolveState`. Review date: six months after step 0 closes | 8 to 16, open-ended | P-12 stays open: the 56-parameter functions and the 207-field state remain |

Five operational items take under a week apiece. All have a trigger and a running cost in the architecture document. They are a second warm `api` instance, import contracts for layers, Cloud SQL high availability, the Cloudflare Business plan and a dual-region copy of kept versions.

## 10. Duplicate-rule inventory

Every rule below has more than one implementation. One function owns it and every reader calls it. A CI test lists the remaining copies, and the list can only shrink. Every deletion is one pull request behind offline replay and the invariant grids.

| Rule | Copies | Owner | Deleted in |
| ---- | ------ | ----- | ---------- |
| Absent readings | `search/engine/options/population.py:93`, `search/engine/retrieval/read_plan.py:287`, `datasets_api/adapter.py:179` | One function over the code index in `rules` | Step 6 |
| Year window | `materialise/window.py` mirrors `search/models/grammar.py:129` | `rules` | Step 6 |
| Rolling period | `dfo_analysis_engine/rolling.py`, `assembler/rolling.py`, spec-kit `dfo_frame_grammar.rolling`, a copy in `ai` | `dfo_analysis_engine/rolling.py` | spec-kit copy step 2, `ai` copy step 4, assembler copy with the cards and pages store (later) |
| Five-tuple type | `search/engine/retrieval/facts.py:28`, `statvar_members/types.py:34`, `code_index/export.py:1744` | One type in `rules` | Step 6 |
| Facet election | The build's `materialise/group_facets.py` (`elect_probes`, `elect_group`, `rank_group`); Search's `retrieval/facet_election.py`, which composes over it; family election in `retrieval/bound_values.py` | One election function in `rules` | Step 6 |
| Held-back years | `search/engine/retrieval/held_back.py`, `datasets_api/manifest.py:592`, `materialise/held_runs.py` | The shared predicate in `rules`. The two readers keep their different inputs | Step 6 |
| Preview reader | `search/engine/region/phase_answer.py:895`, `region/promote_finalize.py:92` | `phase_answer.py` | Step 5 |
| Result assembly | Fresh path, resubmit and promote assemblers | The fresh path | Step 5 |
| Content hashes and replay keys | `ai` recomputes them in process | `apis` | Step 4 |
| Problem to action | `ai`'s refusal mapping, the SDK's action tables | The code registry with `action` | Steps 4 and 5 |
| ETag recipes (3), timeouts (5) | Per surface | `dfo_platform` | New routes use the owner from step 4, and v1 copies go with their routes |
| Caller class (4 copies) | Admission modules | One executor per class | Step 6 |
| Pointer recheck (3), `version.py` (5) | Section 2 | `artifact_publication`, `dfo_platform` | D4, D7 |

## 11. Options appraisal

| Option | Closes | Partly closes | Leaves | Effort [E] | Running cost | Risk |
| ------ | ------ | ------------- | ------ | ---------- | ------------ | ---- |
| Do nothing | None | None | P-01 to P-16 and Q-01 to Q-17 | 0 | Unchanged | Engine p99 stays near 21 s. Every wire change costs four repos and about 20 pins. Consumers keep compensating |
| Deletions and step 0 only | P-16 and Q-16 | P-03 (tail, cold start, first event), P-11, P-15; Q-01, Q-12 | P-01, P-02, P-04 to P-10, P-12 to P-14; Q-02 to Q-11, Q-13 to Q-15, Q-17 | 9 to 15 | One warm instance with CPU always allocated, about +$90 to +$110 a month [E] | Low. Every later fix lands on 788 answer fields and 87 routes |
| Core programme | P-01, P-02, P-03, P-04, P-05, P-08, P-10, P-16; Q-01, Q-02, Q-05, Q-07, Q-08, Q-15, Q-16, Q-17 | P-06, P-09, P-11, P-14, P-15. Q-03 (no cancel), Q-04 (no edge file hits without the host), Q-06, Q-09, Q-10, Q-11, Q-12, Q-13, Q-14 | P-07, P-12, P-13 | 30 to 50 | As above, plus memo rows and job columns in the existing database and a CSV stored per version for 30 days | Medium. Identity version 2 and the eval gate are the hard parts, and both have a check that can fail |
| Core programme, public host and later items | Adds P-07, P-09, P-12 (after the refactor); Q-04, Q-06, Q-09, Q-13 | Adds P-13; Q-12, Q-14 | Search accuracy, which is out of scope | 30 to 50, plus 30 to 55 for the later items | Adds anonymous model spend under the owner's ceiling, Cloud SQL HA if chosen (about double the instance), a Cloudflare plan change if a third rule is needed | Medium to high. The API becomes a public trust boundary for the first time |

The core programme is a fair reading of "fix in place". It changes the running service route group by route group over the kept core, and adds a route only where the resource is new. A narrower fix in place that forbids new routes would leave P-01, P-04 and P-05, because a version with stored facts, a job and an agent-sized answer are new resources. The recommendation is deletions, step 0 and the core programme, with step 7 at the owner's call and every later item on its trigger.

## 12. The first four weeks

Two engineers, A and B [A].

- **Week 1.** A runs the day-one queries and reports them to the owner with a proposed v1 freeze date. B deletes the publish door (D1) and lifts the FastAPI cap, then starts D2 with the tasks whose verify lines A has found. The owner is asked for the name decision so step 3 can start on time.
- **Week 2.** B continues D2 task by task. A deletes the one-off routes (D3) and the dead discovery plumbing (D4), then starts turning unset settings into constants (D5).
- **Week 3.** A finishes D5. B keys caches on the release id and deletes `graph_generation` (D6), then merges the recheck loops (D7). The guide authors confirm the move to files.
- **Week 4.** B moves guides to files (D8). A starts step 0 with the per-call log line, then begins recording the full-corpus bank. Step 0 closes in weeks 5 to 7.

## 13. Risks

| Risk | Measurement that shows it | What to do |
| ---- | ------------------------- | ---------- |
| The eval gate stays unusable | Two offline replays of the same head differ. The nightly pass rate moves more than its threshold with no code change | Quarantine the cases that move. No step that deletes a v1 path merges until replay is stable |
| Identity version 2 collapses or splits stored definitions | Collision report entries, and old ids with no new id | Named successors, or the owner's back-out in step 3 |
| An outside caller exists after all | Day-one logs and the weekly count of `410 route_removed` by caller | Restore the group on frozen code with `Deprecation` and `Sunset` for a notice period |
| Temporary versions break citations | Weekly count of `410 version_expired`, and rebuilds that return a different `cv_` | Owner lengthens the period or requires keeping on citation |
| A cited `ai` frame is lost | Cited pairs without a kept version after back-fill | Buckets stay read-only until the count is zero |
| Inline builds slow answers | Answer p95 with and without a build in the same instance, from the log line | Above 2 s, move every build to the worker (section 9) |
| One warm instance runs out of memory | RSS from the sweep and out-of-memory restarts | 8 GiB, then the second-instance trigger |
| Postgres becomes a single point of failure | Memo and limit lookups skipped on fault, and Cloud SQL incidents | Fail open as designed. The owner decides on HA |
| The 15 s deadline changes answers | Share of corpus answers that change under it, and partial share in production | Do not adopt it above 2% partial |
| The reorganisation collides with the programme | Merge conflicts and reverted pull requests per week | Pause moves in the modules the current step edits |
| A small team is overtaken by product work | Engineer-weeks spent against every step's estimate | At the end of every step, re-size the rest and tell the owner |
| Ownerless cards lose edit rights | Revisions of ownerless cards in the last 30 days (day one) | Above a handful, the claim route moves into step 6 |
| Hedged reads overload the mixer | Mixer CPU and latency, and hedge rate | Lower the hedge cap per endpoint |

## 14. Open decisions for the owner

1. **The public host:** go or no-go as step 7, or defer it until an outside caller appears.
2. **The name:** `dataset` and `ds_`, or keep `spec_` with an identity version. Needed before step 3 freezes its rules. Recommendation: `ds_`, because every id changes anyway and a new prefix keeps old and new apart.
3. **Retention:** the expiry period (30 days for versions, 12 months for definitions, as starting values) and whether keeping needs a credential. Needed before step 4. Recommendation: keeping needs a credential.
4. **The daily model-spend ceiling** and the behaviour on breach. Needed before step 5.
5. **MCP authentication for hosted clients.** Needed before step 7.
6. **Postgres high availability** and the durability targets. Needed before step 1 puts the memo on the answer path.
7. **The v1 freeze date**, once the day-one evidence is in.
8. **Whether the Graph Explorer's model and checks are ever public.** This is the trigger for two `later` routes.
9. **Takedown authority and account deletion.** Needed before step 6, when cards gain owners.
