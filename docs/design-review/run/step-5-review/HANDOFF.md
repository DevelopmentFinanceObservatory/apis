# Step 5 review: state for whoever picks it up

Status on 16 December 2026: apis is ready for review. The ai integration branch is close but not yet green. The website and SDK need a final fixture regeneration. No ai PR into `v2` is open yet.

`plan.md` in this folder is the full checklist, with every decision (D-A1 to D-A25) and consult outcome. `consult-exec.md` has the design that the ai executor work follows. `fanout-brief.md` and `parallel-rules.md` are the rules each implementing agent follows.

## The apis repository

Eight stacked PRs into `v2`, all green on CI: #853 (eval view), #919 (identity), #854 (engine), #855 (spend), #856 (contract), #857 (projection), #858 (routes) and #859 (equality). Branch `cc/step-5-int` has the same tree, at bdd2ffb6f. Two commits went on top of #859 after the stack was cut:

- `dimensions[].axis` is pinned in `contract/v2/openapi.yaml` as `origin` or `destination`. This moved `contract_sha256` to `34a3b1c8…`.
- The spec-kit registry gains the MCP refusal `derived_dataset_unavailable`.

The CI flakes seen on this stack are `test_response_cache_sse_bundle`, `test_pool_election` and the route 4 deadline test. Rerun the failed jobs.

## The ai repository

The integration branch is `cc/step-5-ai-ingress`, at e43d5ccbe, pushed. Every finished slice is merged into it. It passes ruff, passes ty on every package, and keeps all 24 lint-imports contracts. Its apis pins sit at 903f27f39, which registers `derived_dataset_unavailable`.

A full ai suite run at e43d5ccbe (`pytest -n 4 services packages evals`, about 5 minutes) gives 37 failures and 27,284 passes; at b486b602e it gave 892. The 37 are: 30 in `agents/planner/draft/test_draft.py`, 4 analysis-mcp opspec fixtures recorded at the old engine pin, 2 in `test_plan_prices.py` (a window copy now sits beside the stored dataset), and 1 in `test_price_key_rewrite.py`.

Work in flight when this note was updated. It sits uncommitted in local worktrees under `~/repos/dfo-ai-worktrees/`; a new session on this machine can commit it from there:

- `step5-ai-chart`, branch `cc/step-5-ai-rows` (R5 done, R6 running). Studio's chart kinds read goes through `get_data {"spec_id", "place_types": true}`, and rolling cards read a dataset's window from route 6. R6 makes the chart parity recording store each reply once in files under the 5 MB hook limit (it is 29 MB as recorded, so do not commit it as is), moves presentation-mcp's frame lookup off the v1 renderings route, and routes `charts._fetched_again` through `window_copy.read_as_stored`. The 9 chart parity rows for growth, share and the rolling anchor stay strict xfail: `POST /api/datasets/analysis` has no /v2 version path, which belongs to slice 4.
- `step5-ai-sweep2`, branch `cc/step-5-ai-sweep2` (S2 running): the opspec fixtures, `test_plan_prices` and `test_price_key_rewrite`.

In apis, two root fixes landed this round, both with tests:

- A family that lists datasets refused every member read from the graph, so 3,893 undeclared base families, life expectancy among them, never built a /v2 version. `scope_to_family` in `datasets/serving/builds/engine_query.py` now filters graph-read members to the family's datasets. It sits on #854 and is merged up the stack.
- Route 4 labelled the first member of a named set with the whole phrase (Ghana as "Ghana and Kenya") and marked a defaulted whole total `asked`. `v2/answer/projection.py` now labels each member by its entity and marks the total `assumed`. It sits on #859 (0dcbd1064). `contract_sha256` is unchanged. ai fixtures are regenerated; website and SDK fixtures did not change.

`cc/step-5-int` is at 85695f101.

The local v2 rig (scripts in the coordinator's scratchpad, `v2rig/`) serves presentation routes. It runs apis 0ba85af84, which predates the labelling fix, and its Postgres is tmpfs, so a restart drops every stored dataset.

### What is left

1. Commit R6 and S2 into the ingress branch.
2. Restart the rig on `cc/step-5-int` 85695f101, then re-record all planner-entry cases at concurrency 1 (`DFO_APIS_URL=http://127.0.0.1:8083 just eval-planner-entry-record --all`). Before recording, re-pin three eval tasks whose pins name datasets nothing holds: series-france-oda-africa (`spec_e840088d…`), rank-dac-humanitarian-2023 (`spec_5d2e3e38…`) and share-togo-education-health-of-total-aid `req_total` (`spec_c66dcc25…`). Then work the remaining `test_draft.py` failures and the eval marks `_PIN_NOT_DISCOVERED`, `_NO_RESOLVE_DEFINITION`, `broken_arm`, `realigned_input`, `exception_in_scoring`, `_PRIOR_PINS_V1` and `_V1_WINDOW_COPY`.
3. Run the full ai suite once on the result.
4. Run the e2e checks on the rig:
   - route 7 currency and base year
   - a provider switch
   - a v1 conversation converting at load
   - the public door's child tools on an imported v2 id
   - a "current dollars" question keeping current prices
   - a stored-version `get_data`
   - `derived_dataset_unavailable` for a sum
   - a Studio window change
5. Run `/code-review high` with the full PR URL, and a reviewer given only the diff and the acceptance criteria. Then one fix pass, then a prose pass.
6. Open the ai PR into `v2`. It changes production without adding a setting, and it stays on `v2` until release 11. Update website PR #433, and open the SDK PR from `cc/step-5-sdk-int`. Check CI on the apis stack after the two fixes.
7. Fill in `gates/step-5.md` with the results.

### Items for the owner

- Slice 4 (sums, breakdowns and analysis through route 5 derive and route 8) is unbuilt, and Studio's growth, share and rolling-anchor charts need it on /v2.
- A family member whose only facets at the bound places come from outside the family fails the whole build (`FacetNotAvailableError`) where an elected member would be left empty.
- A chart's kinds read re-reads the whole version CSV (about 10 MB for life expectancy) though `get_data` already read the frame.
- apis `scripts/project_consumer_fixtures.py --consumer ai` reads v1 envelopes from the recordings at `--ref ai=3b801e440`; it should read the vendored `services/data-mcp/tests/fixtures-v2/v1/` folder.
- Decision D-A29: translation drops an `across` word on a side a pin holds at its total when every reader sums that side away (`discovery/groups.py`).
