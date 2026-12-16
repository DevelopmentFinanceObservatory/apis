# Step 5 review: state for whoever picks it up

Status on 16 December 2026: the review's fixes are built in every repository and pushed. The results are in [the step 5 gate](../../gates/step-5.md) under "Review fixes, 16 December 2026". `plan.md` in this folder holds the decisions (D-A1 to D-A29), and `parallel-rules.md` the rules each agent followed.

## The apis repository

Eight stacked PRs into `v2`: #853 (eval view), #919 (identity), #854 (engine), #855 (spend), #856 (contract), #857 (projection), #858 (routes) and #859 (equality). The review's fixes sit on #858 and are merged up through #859 to `cc/step-5-int` at bddb2246e:

- route 7 lists a bound role's peers with data (ee9be8f1f);
- route 5 refuses a role member or facet value that is no graph node (5020c6046, 56e297888, db4b03e8b);
- the served schema follows the options door's description (38e0a4faa);
- the consumer projection leaves route 7 entity lists unevidenced (23f3f6b41, on #859).

`contract_sha256` is unchanged. CI flakes seen on this stack: `test_response_cache_sse_bundle`, `test_pool_election` and the route 4 deadline test. Rerun the failed jobs.

## The ai repository

ai#501 (`cc/step-5-ai-int`, base `cc/step-4-ai-identity`) is at 0ceec289b and mergeable. It holds the step 4 base's 201f52910 merged in; step 5's `get_data` version path replaces that commit's v1 manifest mapping. The working branch `cc/step-5-ai-ingress` is at the same commit.

## The SDK and the website

sdk#94 passes everything but its contract job, which waits for apis `v2` to contain the commit it pins. website#433 is green. Regenerating either consumer's equality manifest moves `EntityOptions.role`, `EntityOptions.truncated` and `ResolvedSpec.entity_options` to not evidenced, as in apis.

## The local rig

The v2 rig scripts are in the coordinator's run folder (`v2rig/`). The rig serves apis `cc/step-5-int` at 3b205f6c6 on 127.0.0.1:8083. Its Postgres is tmpfs, so a restart drops every stored dataset. The harness needs the rig's publish principal for `/api/search/stated-scope-read`, or every share refuses.

## Items for the owner

- Slice 4 (sums, breakdowns and analysis through route 5 derive and route 8) is unbuilt. Studio's growth, share and rolling-anchor charts, `run_steps` over a /v2 frame, and any share over a DAC composite need it.
- Planner-entry task sum-net-flows-aid-debt-ghana stays a strict xfail: a /v2 definition lists only the slots it binds, so the sum cannot be shown disjoint.
- apis#935: route 5 stores a facet binding to a node the dataset holds no data under, and route 7 answers 404 on it.
- A unit change on a card a places pick made posts two route 5 edits, and that card has no provider chip, because a default's series stays off every surface the model reads.
- A family member whose only facets at the bound places come from outside the family fails the whole build (`FacetNotAvailableError`).
- A chart's kinds read re-reads the whole version CSV (about 10 MB for life expectancy).
- Decision D-A29: translation drops an `across` word on a side a pin holds at its total when every reader sums that side away (`discovery/groups.py`).
