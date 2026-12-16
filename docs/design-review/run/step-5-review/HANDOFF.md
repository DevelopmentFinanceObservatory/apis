# Step 5 review: state for whoever picks it up

Status on 16 December 2026: apis is ready for review. The ai integration branch is close but not yet green. The website and SDK need a final fixture regeneration. No ai PR into `v2` is open yet.

`plan.md` in this folder is the full checklist, with every decision (D-A1 to D-A25) and consult outcome. `consult-exec.md` has the design that the ai executor work follows. `fanout-brief.md` and `parallel-rules.md` are the rules each implementing agent follows.

## The apis repository

Eight stacked PRs into `v2`, all green on CI: #853 (eval view), #919 (identity), #854 (engine), #855 (spend), #856 (contract), #857 (projection), #858 (routes) and #859 (equality). Branch `cc/step-5-int` has the same tree, at bdd2ffb6f. Two commits went on top of #859 after the stack was cut:

- `dimensions[].axis` is pinned in `contract/v2/openapi.yaml` as `origin` or `destination`. This moved `contract_sha256` to `34a3b1c8…`.
- The spec-kit registry gains the MCP refusal `derived_dataset_unavailable`.

The CI flakes seen on this stack are `test_response_cache_sse_bundle`, `test_pool_election` and the route 4 deadline test. Rerun the failed jobs.

## The ai repository

The integration branch is `cc/step-5-ai-ingress`, at 4c0f1c7c4, pushed. Every finished slice is merged into it. It passes ruff, passes ty on harness, data-mcp, common, testkit and evals, and keeps all 24 lint-imports contracts.

A full ai suite run at b486b602e gave 892 failures and 25,889 passes in under 5 minutes. Since then these are merged: the evals recorder reading route 6 and 7 (all 97 cases re-recorded on the rig), the v1 envelopes behind the equality tests vendored into data-mcp `tests/fixtures-v2/v1` (705 tests pass again), held-back years and the harness database tests restated on /v2 parts, and Studio's window change through route 5 copies (fetch tool and card change).

These were running when this note was updated. Their work was uncommitted in local worktrees under `~/repos/dfo-ai-worktrees/`:

- `cc/step-5-ai-tdisc` (P1): translation accepts a pin whose definition is on record, such as a route 5 copy, without the fresh search naming it. About 20 eval tasks refuse `pinned_source_not_found` today.
- `cc/step-5-ai-topen` (P2): an "every country" reading keeps its open side when the draft lowers it; `SourceReadings.get` keeps bound refs; `test_replay` and `test_switch` restated on /v2 ids.
- `cc/step-5-ai-hby2` (H1): the testkit scripted search serves route 6 definitions, so the Studio orchestrator eval behaves as live.
- `cc/step-5-ai-routes` (W3): 12 `test_routes` tests restated on window copies; the rig restarted with presentation routes and chart parity re-recorded.

In apis, `cc/step-5-lifeexp` (A3) looks for the root cause of a searched dataset whose version cannot build: route 4 answers life expectancy by place with a dataset that route 2 refuses (422 `requested_option_unavailable`).

If a worktree is gone, restart that item from its description here and in `plan.md`.

To rebuild the list of known failures, run the full ai suite once on the ingress tip: `pytest -n 4 services packages evals` takes about 5 minutes.

### What is left

1. Merge the running items into the ingress branch and run the full ai suite once on the result. Bump the spec-kit pin to the apis rev with the registry entry. That clears the strict xfail `test_combined::pinned_registry[data-mcp]`.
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
