# Rulings for 07-migration.md after the claim checks

The reports are r1a to r1g and r2-cold-read.md in this folder. Every finding with a file and line was spot-checked or is taken as reported. Apply them as corrections of fact. Where a ruling below gives a number, use it.

## The release rule (section 1 point 2, section 7, every step's "Consumers, same set")

"Merged and deployed together" is replaced. Each repository releases on its own: `ai` and the website deploy on push to main, the SDK publishes by tag to PyPI and npm, and pins force an order. The rule is:

1. `apis` ships the v2 route group beside v1 in one release.
2. Consumers move in their own releases, in the order the pins force: contract files and wire types from `apis`, then the SDK, then the website (it vendors an SDK tarball), then `ai`.
3. The v1 route group is deleted in a later `apis` release. That waits for a week of zero first-party calls and for no `ai` revision that speaks v1 to be one a traffic move can return to.
4. Published SDK versions call `https://developmentfinance.org/api/v1` by default and the website mirrors `/api/v1/search/*` publicly. They break when a v1 group is deleted. Day-one evidence on SDK downloads and API keys decides the notice period before any v1 deletion.
5. Revert is per release, until that step's point of no return.

Every step's "Consumers, same set" becomes "Consumers, in release order". Every step that deletes a v1 group names the zero-call week.

## Section 2, deletions

- D2: 21 subcommands. The deploy workflow runs `settle`, `rewrite-warnings`, `backfill-warnings` and `backfill-descriptions` on every deploy, so they leave `deploy.yml` first. `normalised_record`, `unswept_recipes`, `reference-gate` (the `ai` deploy gate) and most of `recipe_golden.py` stay. About 2,500 lines of task code plus the frame1 path of about 990. `ai` names `normalise-recipes` as a remedy in refusal text. Only frame1 logs a `*_verified` line, so the check for the other tasks is their own completion line and the production tables. Size 2 to 3.
- D3: the `verify` principal also opens analysis `verify` for the telemetry replay job, so it stays until that job changes. Six principal secrets exist.
- D4: about 300 to 400 lines. `datasets_api/schema.py` stays apart from `build_schema_document`. The routes have callers: `ai` tests and justfile, the TypeScript SDK's `openapi.ts`, spec-kit `served/openapi.json`. Deleting them moves `DATASETS_CAPABILITY_VERSION` and the Graph token, and a golden file pins one. The four `version.py` files share about 35 lines each. Size 0.5.
- D5: deferred. 176 names are absent from deploy config, of which about 15 are platform or secret names. Tests set up to 91 through settings constructors at about 1,290 sites in 306 files, and documents, the local stack and consumers name others. The yield is 300 to 600 lines. Each step converts the settings of the code it rewrites. D5 leaves the table as a row marked deferred with this reason, size 0.
- D6: about 350 to 450 lines deletable. The token is the Data Commons serving revision. Invalidation moves from a 60 s poll to the release job and the pointer recheck. The stamp, registry, TTL and `CloudRunAdmin` stay. 25 source modules and 124 test files use it, the wire field `builds.graph_generation` and a column in migration 0027 carry it, and two `run.viewer` grants and one variable leave `infra`. Size 2 to 3.
- D7: dropped. The three loops share about 20 lines each and the saving is 30 to 60 lines. Row marked dropped with this reason.
- D8: split. The Skills HTTP surface (`skills_api`, 1,103 lines) goes when `ai`'s skills client, `deploy_warm.sh`, `deploy.yml` and `DFO_SKILLS_SURFACE` in `infra` stop using it. `skills_index` (2,893 lines) stays while Search attaches skills to answers, and step 0's warm check awaits it. 05 drops HTTP routes for guides, so `ai` reads guide files in the image. Size 2 to 3.
- Total: about 8 to 11 engineer-weeks. The section's opening no longer says the deletions are independent of everything: say which wait on consumers.

## Step 0

Items 1 to 3 partly exist. `x-dfo-trace-id`, `Server-Timing` and a resolve log line with cache outcome and read tally exist. Per-read latency, hedged and instance age are missing. Fail-open graph reads are bounded at 2.0 s and SDMX is hedged at 0.5 s. The 30 s reads are fail-closed by design, so bounding them changes answers and the unchanged-degraded-rate check carries the weight. `min_instances = 1` and `deploy_warm.sh` exist. New are `cpu_idle = false`, an HTTP readiness probe and warming of scale-out instances. Deadline and clock sites number more than ten: 9 wall-date reads, 5 deadline mechanisms and 61 `time.monotonic()` uses in the engine. The eval gate is advisory today. Size stays 5 to 7.

## Step 1

The canonical key builders exist, and the memo key is a new design: today's key has build commit, date, seed, the graph-generation token and the coverage stamp, and nothing records what the interpreter read. Search has no database dependency today, so the memo adds one to Search and to the engine-only eval app. Size 3 to 4.

## Step 2

spec-kit publishes six Python packages, about 9,950 source lines, imported by 349 files in `apis` and by `ai`. They move into `apis/packages/`, and `ai` pins them from `apis` by git rev as it pins `dfo-analysis-engine`. Four consumers sit on different revisions: `apis` and `ai` on one, the website's vendored tarball and its copied `proxy-codes.json` on two others, the SDK's `contract/SOURCE` on a fourth. `ai` has ten pins of its own. OpenAPI is already committed in spec-kit `served/openapi.json`, so the step moves it and adds the error responses. `strict-fields.json` lives in spec-kit and the SDK's `gen_wire.py` reads it. Size 3 to 5.

## Step 3

"Consumers: none" is false. `ai` mints and verifies `spec_` ids itself (`data_mcp/definitions/identity.py`, `writes.py`, the harness `cards/units/switch.py` and `series.py`), so its window and unit edits move to the server's edit route before the first version 2 id is served. The hash and `IDENTITY_VERSION` live in spec-kit, which refuses other versions, and a new version needs its own vector set and schema. `identity_version` is a hard-coded `"spec1"` literal in four `apis` modules, Search's wire model and the SDK's generated types, and tests assert the refusal of `"spec2"`. `canonical_identity` has five more callers in Search. `served_spec_id` and `spec_alias` feed v1 doors that stay until steps 4 and 6, and dropping `spec_alias` needs a forward migration. Ids are also persisted in `version_records`, `rendering_name`, the presentation store's `frame_spec_id`, `collection_member` and `identity_quarantine`, and the rehearsal covers collection ids. A setting keeps version 2 ids unserved until step 4. The id map ships in step 4, so step 0's replay compares ids through the rehearsal's mapping. Size 8 to 12.

## Step 4

- Presentation imports the retention, renewal, export, reference and analysis modules in process and is live until step 6. Step 4 rewires `presentation_store/frame_store.py`, `presentation_api/shares.py`, `share_slots.py`, `newest_frames.py` and `live.py` onto the new data path. `presentation_api/retention.py` joins the section 6 table.
- The head rule's settings are imported by `render_ahead_queue.py`, `renewal.py` and both move-facts modules, and `task_create_pool.py` is built on it. `render_ahead_queue.py` (140) and `render_ahead.py` (423) become dead. About 270 of the 770 lines of `materialise/dependencies.py` serve only the head rule.
- Move-facts is 2,028 lines and its `deliver_manifest`, `sweep_stamp` and `FILE_READ_RETENTION` have callers in five doors, `maintenance.py`, the worker and the app.
- Forward migrations are needed for `copy_claim`, `artifact_reference` and `export`.
- Tests build apps with the pin, ledger and export stores as set-up. Whole test files that go total about 6,300 lines, about 13,900 with head and move-facts tests.
- `ai`'s deploy runs the `reference-gate` job and fails without it, so `ai` drops the gate step first, then `apis` and `infra` drop the job.
- `ai` has two buckets with `prevent_destroy`. Read-only means removing `objectCreator` from the runtime account. The store is 3,054 lines in `packages/common` and is used by 25 source files across four services. It also holds mint records and anchors that `run_steps` reads. Whether a derived frame's only recipe copy is in the bucket or in `apis` is settled before the back-fill.
- Consumers the step did not name: four scheduled analytics jobs (replay, topics-specs, edge, call-specs), the website's daily Library share check, and live refresh (`ai` `studio/refresh.py` 923 lines and `cards/rolling/recipe_replay.py` 1,042 lines, which call routes appendix A maps to routes 5, 6, 8 and 9).
- Stored references are wider than `ops_` and `ocv_`: the website's `share_ref` (`spec_id`, `content_version`, `artifact_digest`, `identity`), `conversation.data` and `share.data`, the `ai` harness tables `conversation_card_lineage` and `turn_specs`, and SDK users' saved JSON and local cache, which no rewrite reaches. Snapshot downloads find a file by stored digest. The rewrite job is new infra work.
- Fixtures: `ai` evals 414 files, `ai` tests 199, website 62, SDK 68, and the two wire-pair files.
- Step 4 ships before route 3. `ai`'s `get_data` takes a question through v1 search until step 5, and the step's check reads "on a stored version".
- The derive operations' arguments are confirmed against today's engine here.
- Size 11 to 16.

## Step 5

- `resolve_spec_resubmit` and the promote chain are called by the fresh path (composite previews and candidate entries). They go only after those two have another builder. Without that work 1,500 to 2,500 lines can go, and with it 4,800 to 6,900.
- `promote_relaunch.py` is imported by the response cache, whose L2 and part-memo layers the plan keeps until step 6. Step 5 edits those layers or their removal moves here.
- Other readers of the answer: the Langfuse trace, `artifact_checks.py`, three scripts. The eval runner posts to `/api/search/resolve`, and 81 corpus cases use the parsed or resubmit doors.
- `/api/search/resolve` is one route with three doors. Today's stream has 14 event models and the website parses nine.
- Consumer names: `ai` has `search` and `resolve_definition` (no `refine` tool), the SDK has `search()`, `Answer.choose`, `Answer.follow` and `fetch` (no `ask`), and `refine.ts` is the website's.
- 86 non-test files in `ai` touch the envelope. Recorded answers: spec-kit 85 of 162 scenarios, `ai` 349 JSON files, the website 28 fixture files and 7 replay fixtures.
- Stored v1 shapes that a revert does not undo: `share_ref` rows, `?s=` permalinks, Studio seeds from the website to `ai`, and the SDK's `Answer.to_json()` formats.
- `candidates` for a name with more than one reading is engine work with no size of its own. Give it one piece.
- Size 12 to 17.

## Step 6

Graph v1 has unlisted consumers: `ai` data-mcp and analysis-mcp, `common/breakdown_labels`, and the website's Sources pages. The Explorer calls `graph/schema/node`, which appendix A merges into route 14. `share_token` is keyed by share for signed-in users only, so guest shares and components have no owner source and become read-only. Five principals change, of six that exist. Counts from `app_routes.json`: search 7, datasets 33, graph 21, presentation 21, skills 4, codes 1. Size 5 to 7.

## Step 7

The MCP server is `ai`'s `public_mcp` (12,648 lines) over data-mcp (20,180), analysis-mcp (13,055) and presentation-mcp (7,455), 40,690 source lines after `public_mcp` is counted apart. Studio calls the children in process and 94 harness files import them, so deleting them is harness work. `mcp.developmentfinance.org` and its redirect exist. The load balancer has one backend, the website's. A public host needs a DNS record, a NEG and backend, a host rule and an invoker grant on `apis`, which ends the IAM-only boundary. The two rate-limit rules match `/api/` paths only. The cache rule is tied to Logpush counting reads. Size 4 to 6.

## Sizes

Step table [E]: 1 is 3 to 4, 2 is 3 to 5, 3 is 8 to 12, 4 is 11 to 16, 5 is 12 to 17, 6 is 5 to 7, 7 is 4 to 6. Core sum 46 to 67. Deletions 8 to 11, day one under 1, step 0 5 to 7. Whole programme about 60 to 86 engineer-weeks, about 9 to 13 months with two engineers at 80%.

Section 15 pieces: step 0 4 to 5, step 1 2, step 2 2 to 3, step 3 4 to 5, step 4 8 to 10, step 5 8 to 10, step 6 5 to 6, step 7 2 to 3, total 35 to 44. Full-time weeks at 10 to 40 active hours a piece and 120 hours a week: deletions 0.6 to 1.5, day one 0.1, step 0 0.4 to 1.6, 1 is 0.2 to 0.7, 2 is 0.2 to 1.0, 3 is 0.3 to 1.6, 4 is 0.7 to 3.3, 5 is 0.7 to 3.3, 6 is 0.4 to 2.0, 7 is 0.2 to 1.0. Rows sum to between 4 and 16. Judgment: 8 to 12 weeks of full-time work, about three times the first build (the middle of the piece range gives about ten). Waits: the month of trend data, a zero-call week before each v1 deletion in steps 4, 5 and 6, and steps 4 to 6 in use before go or no-go. Calendar: about four months (13 to 18 weeks) full-time, six to nine months at the first build's rhythm, floor about eight weeks. Deletions and step 0 alone: one to three weeks of work, four to six calendar weeks.

Section 15 gains one paragraph: a check of every step's claims against the code found most steps had dependants the plan had not named, and the sizes above include them. Say it as current fact with no history: "Every step's claims were checked against the code, and the sizes include the dependants that check found."

## Other

- Section 6 says "0 (a `kept_at` column)". 06 uses a `hold` table with `released_at`. Use the `hold` table.
- D2 keeps `sweep` until step 4, when 06 deletes it.
- Section 12 (first four weeks) and section 13 (risks) follow the new deletion list and release rule. Add one risk row: a claim in the plan is wrong about the code, sign: a step's first pull request finds an unnamed caller, response: re-size the step before continuing.
- Section 14 open decisions gain: the notice period for installed SDK versions before the first v1 deletion.
