Verdict: none of D2, D4, D5, D6, D7 or D8 is a deletion that pays "whatever happens" as written. Every row has a live caller or a wrong size. D7 saves about 40 lines, not 200 to 300.

**D2 (maintenance.py).**

- False: "22 subcommands". `sed -n 7690,7930p src/datasets_api/maintenance.py | grep -c 'add_parser('` gives 21. The line counts hold (`wc -l`: 7,930; 1,299; 286; 200).
- Hidden caller: `.github/workflows/deploy.yml` runs `settle`, `rewrite-warnings`, `backfill-warnings` and `backfill-descriptions` on every deploy (lines 824, 847, 879, 906), plus a "Fail on a failed warning step" gate. The plan fences only settle and rewrite. `warning_backfill.py`, `warning_formats.py`, `warning_rewrite.sql` (279) and the live tests at `migrations.yml:309` go with them.
- Stays:
  - `normalised_record`, called on every recipe write (`recipe_store.py:1372`, `deps.py:480`).
  - `unswept_recipes` and `reference-gate`, which `ai/.github/scripts/recipe_gate.sh` runs as its deploy gate.
  - Most of `recipe_golden.py`: `test_analysis_golden.py` replays it.
  - `test_normalise_recipes.py` (4,607 lines) holds helpers that four other test files import.
  - `test_replay_verdict.py` calls three of the deleted tasks as set-up.
- Consumers: ai's refusal text names `normalise-recipes` as the remedy (`harness/studio/refresh.py:238`, `cards/rolling/recipe_replay.py:710`, `ai/deploy/README.md:126`). The infra website README says to run it after the share migration. The frame1 read path is 264 source lines in 14 files, with 53 test files. ai's `analysis-mcp/tests/runner_record/answer.py:71,220` imports `DatasetsBuildSettings().frame1_decode_max_bytes`.
- Size: an AST reachability count on `maintenance.py` gives about 2,500 lines of task code (excluding frame1 and the four deploy-run tasks), plus frame1 at 991. The 4,000 to 5,500 figure needs the deploy-run tasks too.
- Check: only frame1 logs a `*_verified` line (`maintenance.py:1938`). Remint, diff and golden log neither a `_backfilled` nor a `_verified` line; normalise logs `_normalised` and restore `_restored`. Production log retention is a fact about production, not something the repository can show.
- Revised size: larger (2 to 3 weeks, from 1 to 2).

**D4 (discovery plumbing).**

- Version files confirmed: 163, 126, 131 and 105 lines.
- Not dead. The Graph route feeds ai's `data-mcp/tests/upstream/test_graph_wire.py`, the live test at `test_contract_integration.py:133`, and `ai/justfile:542`. The Datasets route is in `sdk/typescript/.../openapi.ts:180` and spec-kit `served/openapi.json:494`.
- The schema payload is hashed into `DATASETS_CAPABILITY_VERSION` (`datasets_api/version.py` docstring, input 3) and the Graph token. Deleting the route moves both tokens. `tests/datasets_api/root_plan_golden.json` pins `dset_a3131a8b05d77abb`.
- Stays: `datasets_api/schema.py` (438 lines of live door models); only `build_schema_document` and its response schema (about 50 lines) go. `graph_api/doors/json_schema.py` (102) goes.
- The four version files share only the `_render_body_exemplars` skeleton, about 35 lines each. Their hash inputs differ.
- The two named stays (Search json-schema, healthz) are true and checkable in the repository.
- Revised size: same time, about 300 to 400 lines, not 500 to 800.

**D5 (settings).**

- Recount: `docs/design-review/evidence/mechanical/env_vars_by_package.json` has 289 names, 276 literal. Matched as whole words against `.github`, `justfile`, `.env.example` and the infra clone, 176 names are absent, not 156 of 279.
- About 15 of those are not settings: `K_SERVICE` and `K_REVISION` (set by Cloud Run), `STORAGE_EMULATOR_*`, `DFO_LOCAL_STACK`, `LANGFUSE_*`, `MISTRAL_API_KEY`, `DATASET_STORE_USER` and `PASSWORD`.
- Sampled 26 of the rest (seed 7). Setters the plan's check list misses:
  - `scripts/local-stack/local.env:55` sets `DATASETS_ANALYSIS_SUM_SELECTED_CODES`.
  - `deploy/README.md:66-67` sets `SEARCH_PARSER_REPLAY_ENABLED`, `_REVISION` and `_KEY` by `gcloud`.
  - `deploy/origin-catalogue.md:266` and `deploy/graph.md:25` document optional knobs.
  - Consumers mirror values: spec-kit `client-contract/README.md:260` runs `DATASETS_SYNC_BUDGET_ROWS=100000`; `website/src/lib/sources/graph.ts:43` names `GRAPH_NODE_TIMEOUT_SECONDS`; `ai/.../data_mcp/settings.py:60` names `SEARCH_REQUEST_TIMEOUT_S`.
- Tests: up to 91 of 154 tunables are set by tests (an upper bound; some names are generic). They pass the field into a settings constructor (`DatasetsBuildSettings(mint_timeout_seconds=1)`, `search_settings(max_options=2)`), not patch a constant. That is about 1,290 sites in 306 files.
- Size: the 138 matched field declarations total 534 lines including comments. The net removal is roughly 300 to 600, not 1,200 to 2,000.
- Check: the set difference is repository-checkable but incomplete. The live Cloud Run environment can differ from Terraform; that is a production fact.
- Revised size: smaller yield, larger effort (2 to 3 weeks of test churn).

**D6 (graph_generation).**

- 838 lines confirmed. The token is the Data Commons service's serving revision (`graph_generation/source.py`; infra `graph_generation_access.tf:1-6`: "changes after each ingestion"), not the apis code revision.
- Replacing it is not "key on the bound release id instead". Invalidation moves from a 60 s request-triggered poll to the release job (every 2 minutes after the Data Commons restart) plus a 60 s pointer recheck.
- Stays: the stamp, registry and TTL, and the origin-catalogue build binding (`stamp.py`, `provider.py:87`). `CloudRunAdmin` also stays (`graph_release/job.py:136`). Deletable is about 350 to 450 lines.
- Callers: `single_flight_cache.py` takes a `GenerationProvider` in its API. 25+ source modules import the package, and 124 test files mention generation. The wire field `builds.graph_generation` (`graph_api/doors/health.py:44`, sdk `wire.py:298`) and the DB column in migration 0027 also carry it.
- Infra changes in the same set: two `run.viewer` grants and `DFO_GRAPH_GENERATION_SERVICE` (`main.tf:263`, `datasets_worker.tf:327`).
- D5 converts `GRAPH_CACHE_*` in the same `config.py` that D6 deletes.
- Revised size: larger (2 to 3 weeks, from 1).

**D7 (pointer loops).**

- The cited ranges total 87 lines (23 + 36 + 28). Only the thread-start and in-flight lines are shared, about 20 per loop. The swap bodies differ: refused-release memory, swap callbacks and failure counters.
- Net saving is about 30 to 60 lines, not 200 to 300. Tests touch `checked_at` and the recheck settings: `tests/origin_catalogue/test_service.py` (19 hits), `tests/search_catalogue/test_service.py` (9).
- Check: repository-checkable.
- Revised size: smaller (0.25), and hardly worth doing.

**D8 (Skills surface).**

- 3,996 lines confirmed: `skills_api` 1,103 plus `skills_index` 2,893. `skills_index` is not removable with the surface. Search attaches skills through it (`search/engine/assemble.py:83`, `skills.py`, the `skills_index_*` warnings, `include_skills` on the request). It is built from graph `AgentSkill` nodes (`skills_index/build.py:1`, `graph_release/reads.py`). Removing it changes the Search v1 wire (sdk, spec-kit, ai `data-mcp/search/tool.py`).
- Callers of the surface: ai's `data_mcp/skills/client.py` (three routes, a healthz probe, `skills/list` and `skills/get`); `deploy_warm.sh:107` (`GET /api/skills`); `deploy.yml:668`; infra `DFO_SKILLS_SURFACE` (`main.tf:268`); spec-kit `provenance-docs/decode.py`.
- Contradictions in the design documents:
  - 07 line 192 leaves `skills_api` and `skills_index` alone.
  - 05 line 803 drops HTTP routes for guides, yet D8 says ai reads "the files' route".
  - Step 0 item 3 awaits the skills index before ready, while D8 deletes it.
- Check: "Guide authors agree" is a human decision. The "22.5 s wait gone" is a production timing; the wait is at `search/engine/app.py:565` and survives while Search attaches skills.
- Revised size: larger (2 to 3 weeks for the surface alone, with the ai client rewrite).

**Not checked:** production logs and live Cloud Run environment; whether the test suite passes after any deletion; D1 and D3; where `AgentSkill` content is authored (outside the clones); whether D6 actually breaks the 12-package cycle.
