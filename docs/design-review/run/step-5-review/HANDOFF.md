# Step 5 review: state for whoever picks it up

Status on 16 December 2026: apis is ready for review. The ai integration branch is close but not yet green. The website and SDK need a final fixture regeneration. No ai PR into `v2` is open yet.

`plan.md` in this folder is the full checklist, with every decision (D-A1 to D-A25) and consult outcome. `consult-exec.md` has the design that the ai executor work follows. `fanout-brief.md` and `parallel-rules.md` are the rules each implementing agent follows.

## The apis repository

Eight stacked PRs into `v2`, all green on CI: #853 (eval view), #919 (identity), #854 (engine), #855 (spend), #856 (contract), #857 (projection), #858 (routes) and #859 (equality). Branch `cc/step-5-int` has the same tree, at bdd2ffb6f. Two commits went on top of #859 after the stack was cut:

- `dimensions[].axis` is pinned in `contract/v2/openapi.yaml` as `origin` or `destination`. This moved `contract_sha256` to `34a3b1c8…`.
- The spec-kit registry gains the MCP refusal `derived_dataset_unavailable`.

The CI flakes seen on this stack are `test_response_cache_sse_bundle`, `test_pool_election` and the route 4 deadline test. Rerun the failed jobs.

## The ai repository

The integration branch is `cc/step-5-ai-ingress`, at b9a82118d, pushed. Every finished slice is merged into it. It passes ruff, passes ty on harness, data-mcp, common, testkit and evals, and keeps all 24 lint-imports contracts.

These were running when this note was written. Their work was uncommitted in local worktrees under `~/repos/dfo-ai-worktrees/`:

- `cc/step-5-ai-triage` (T1). It sorts the known failures into those that also fail at the `v2` merge-base be2532203f49 and those step 5 caused, then fixes the step 5 ones. Most of the 348 known failures are `test_draft.py::test_every_legacy_plan_projects_to_a_program` (288).
- `cc/step-5-ai-clean` (C1). It fixes one merge regression, `test_apply_unit::test_a_headline_moved_with_a_facet_unbound_fetches_the_year_it_draws_alone`. It also deletes paths that are dead on v2: the family-moved stop, the member-digest overlap, the drift identity comparison, the v1 statistics reader, the summed stat-var counts, `summaries._held_periods` / `_data_through`, `digest.card_runs` and the period-note wording in the model-facing text.
- `cc/step-5-ai-evref2` (R3). It changes the evals planner-entry recorder and replay to digest answers with `recorded_answer_digest`, which reads route 6 and route 7 as Studio does. It then re-records the six cases that refuse, and clears `MALAWI_PIN_UNMOVED`, `_V1_RECORDINGS`, `_V1_WINDOW_COPY`, `DONOR_DROPPED` and the `test_rank_roles` v1 read.
- Fixture regeneration (F1), from apis `cc/step-5-int`, into the website, the SDK and the ai `contract-v2` copy.

If a worktree is gone, restart that item from its description here and in `plan.md`.

The list of known failures sits in the coordinator's scratchpad, which a new session will not have. Rebuild it by running the files that import the changed modules on the ingress tip.

### What is left

1. Merge T1, C1 and R3 into the ingress branch and run the full ai suite once on the result. Bump the spec-kit pin to the apis rev with the registry entry. That clears the strict xfail `test_combined::pinned_registry[data-mcp]`.
2. Run the e2e checks on the local v2 rig, apis `cc/step-5-int`:
   - route 7 currency and base year
   - a provider switch
   - a v1 conversation converting at load
   - the public door's child tools on an imported v2 id
   - a "current dollars" question keeping current prices
   - a stored-version `get_data`
   - `derived_dataset_unavailable` for a sum
3. Run `/code-review high` with the full PR URL, and a reviewer given only the diff and the acceptance criteria. Then one fix pass, then a prose pass.
4. Open the ai PR into `v2`. It changes production without adding a setting, and it stays on `v2` until release 11 (consult-switch). Update website PR #433, and open the SDK PR from `cc/step-5-sdk-int`.
5. Fill in `gates/step-5.md` with the results.

## Owner decisions in the handback

- From the step 5 Studio PR on, ai `v2` merges into `dev` only at release 11, and that merge is the turn-on (consult-switch).
- Slice 4 is unbuilt: sums, breakdowns and analysis through route 5 derive and route 8. Until it lands, ai v2 refuses those calls as `derived_dataset_unavailable` (D-A20, D-A23). The recommendation is a named step before release 11.
- The contract does not mark multilateral totals on route 4 names. Only route 14's `NodeDetail` has `holds_multilaterals`. As a result, five alignment tests stay strict xfail, and bilateral plus multilateral ODA is refused as double counting.
- `GET_DATA_READS_V2_VERSIONS` stays off until the typed version reader is on `dev`.

## Local rig

The rig is in the coordinator's scratchpad (`v2rig/start.sh`, `check.sh`, `stop.sh`). It runs apis `cc/step-5-int` on 127.0.0.1:8083 with the graph and skills surfaces on, raised spend ceilings, and the per-minute answer limit scaled by `V2RIG_MINUTE_SCALE` in its launcher. Record evals at concurrency 1.
