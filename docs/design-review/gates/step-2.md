# Step 2 · Fold spec-kit into apis and commit OpenAPI

Claimed by Jorge Rivera with Codex on 14 December 2026. Work starts from
`apis` v2 `ed8ef2682` and design `6f9e21729`. Step 3 is proceeding in a
separate worktree. The owner approved the v2 integration exception below.

## Brief

Move the six Python distributions and the contract history into `apis`.
Record the source revision in `contract/SOURCE`. Commit the served OpenAPI
and fail CI on drift. Put the closed v2 schemas, generated tool schemas,
journey examples and route policy under `contract/`. Preserve published schema
IDs and maintain the client files with their SDK and website owners.

Prepare the release mirror and keep it off at the gate merge. Point the SDK,
website and ai v2 branches at a recorded apis revision before the first
mirror release. Step 2 adds no production-changing runtime settings.

## Check and back-out

Run the moved vectors and SDK scenario replay, demonstrate a trial additive
field in apis and SDK, check that every journey refuses its failing example,
and rerun the agent trial against the mock and prototype adapter. Record the
v2 environment gate with offline v1 replay and the rollback drill. Restore
the pins before the first mirror release if the step is backed out.

## Implementation results, 14 December 2026

**Step 2 released the shared v2 deployment window on 14 December at 20:52 UTC. No Step 2 hold on Step 3 remains. All five implementation PRs merged into v2. The formal gate remains open.** Jorge approved merging Step 2 into v2 while the [Step 1 performance gate](step-1.md) was open. That exception to section 8 covered v2 integration only. Keep the memo off. No promotion into dev, production release or mirror activation. [Sync #826](https://github.com/DevelopmentFinanceObservatory/apis/pull/826) brings the v1 prerequisite from dev into v2. The fold retains workspace sources in the three manifests and lockfile.

| Order | Change | Tested revision and dependency |
| --- | --- | --- |
| 1 | [apis #822](https://github.com/DevelopmentFinanceObservatory/apis/pull/822) into dev | Merged `5da91fd6d` into dev at [4bd2abacf](https://github.com/DevelopmentFinanceObservatory/apis/commit/4bd2abacf8390b28884f1757c3bf40c594b0c366) after [CI passed](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49313578166). Run the existing AI pair check before production promotion. |
| 2 | [apis #811](https://github.com/DevelopmentFinanceObservatory/apis/pull/811) | Merged `4b30a74df` at `1817956a3` after [CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49356744895). The Graph concurrency test passed on rerun after recording 15 concurrent probes instead of 16. |
| 3 | [apis #813](https://github.com/DevelopmentFinanceObservatory/apis/pull/813) | Merged `a3d4d744a` at `21946a756` after [CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49356759108). The SDK reads `b77ea66bc` in its history. |
| 4 | [ai #499](https://github.com/DevelopmentFinanceObservatory/ai/pull/499) | Merged `5f29ed3a` at `be2532203` after [CI](https://github.com/DevelopmentFinanceObservatory/ai/actions/runs/49360881302). It pins the engine and packages at `d5e4678d6` in #811. |
| 5 | [sdk #88](https://github.com/DevelopmentFinanceObservatory/sdk/pull/88) | [CI](https://github.com/DevelopmentFinanceObservatory/sdk/actions/runs/49373193248) passed at `d4f1783`. Jorge authorized an admin merge at `a9acc13` to bypass the independent approval requirement for this PR. [Push CI](https://github.com/DevelopmentFinanceObservatory/sdk/actions/runs/49377400970) passed. Release also checks main and production. |
| 6 | [website #423](https://github.com/DevelopmentFinanceObservatory/website/pull/423) | Merged `f355397` at `db78643` through normal protections after both upstream pins reached v2. |

The old v1 pin already includes rank totals. The separate v1 change tightens checks on keyed shares and series points in spec-kit #167 and #168 and includes the #164 lock updates. The ten source declarations, six lock entries and installed distributions match `889d2dde0`. The frozen install and 129 focused tests passed. Before production, run `deploy/release_pair_check.py --expect-apis <sha>` from the serving AI revision against the exact dev API candidate. Restoring the old pins and lock backs out #822.

A rehearsal starting from API v2 `b05e3e556` merged the dev pin first. In the root, engine and data-tools manifests and uv.lock, keep the workspace entries from #811 when resolving those four conflicts. The resulting tree retained the spec-kit and consumer commits. All 314 tests under tests/ci passed on the combined tree at the first rehearsal. The final five-file delta touched only trial files. Both registry comparisons checked 278 codes. A simulated squash failed the ancestry check. After #822, dev pins `889d2dde0` and v2 still pins `d8ffbc5b5`. Bring the change through the regular dev-to-v2 sync before #811.

### Branch protections applied on 14 December 2026

GitHub reports `pull_request.parameters.allowed_merge_methods` as `["merge"]` for all eight rulesets. Before and after comparisons confirmed that branch targets, bypass actors, enforcement and unrelated rules stayed unchanged.

| Repository | v2 ruleset | Promotion ruleset | Required checks |
| --- | --- | --- | --- |
| apis | 29457344 | dev 25151128 | Retained lint, test, docker |
| ai | 29457752 | dev 25151131 | Retained lint, test, docker |
| website | 29457753 | dev 25151133 | Retained ci |
| sdk | 29457754 | main 26458993 | Added the GitHub Actions check `ci` on both |

Both SDK rulesets now have `required_status_checks: [{"context":"ci","integration_id":15368}]` and `strict_required_status_checks_policy: false`. SDK #88 includes the contract job in this aggregate and supports the v2 workflow trigger. SDK #88 brought the v2 trigger into the base branch. The SDK has no dev branch. These rules apply to other teams too.

### Local evidence

- The six standalone packages passed 3,115 tests on each of Python 3.12 and 3.13. Vale found zero warnings in all 77 imported Python files. The required test job now checks the standalone job, including skips. The 51 workflow tests passed on #811. The API Linux amd64 images built and passed local read-only smoke tests before the last workflow and mock edits. GitHub reported zero unresolved threads across the six implementation and two disposable drafts after cleanup.
- On #813 the CI and validator suites passed 1,337 tests. All eleven validators passed, including 141 client scenarios. Both dev and production enable Skills alongside Graph, Datasets and Presentation. The capture from `a0384c157` includes all four Skills paths. The scenarios keep their separate `878b296db` revision. Removing a required field in an isolated checkout failed validation. The staged mirror passed all 3,115 package tests on 3.13.
- The SDK passed 5,669 Python tests (four skipped and 31 deselected) and 2,746 TypeScript tests. The website passed both type checks and 4,788 tests with PostgreSQL. The vendored build matched a clean SDK build. Altering built JavaScript while preserving its API marker failed the comparison. The API changes include breaking type changes. The four Skills routes add seven types and no proxy paths.
- AI checked all 296 captured frames. The recorder now resolves omitted enrichment before selecting a frame and refuses missing columns. The final targeted PostgreSQL run passed 1,961 tests. The 26 affected requests were re-recorded and 395 replies recomputed. Corrections to three test doubles changed six request keys. Every retained key gave the previous reply. Broader type checking still reports existing test diagnostics. The full harness and container were outside this run.

[API trial #818](https://github.com/DevelopmentFinanceObservatory/apis/pull/818)
and [SDK trial #89](https://github.com/DevelopmentFinanceObservatory/sdk/pull/89)
are disposable drafts into v2. Do not merge either trial. The API at
`a005b728c` captured an optional nullable GraphResolveRequest input from the
app at `353b8fbcb`. It reached both generated clients at `a37f428`.
Local results were 99 Graph tests, 141 client scenarios, 1,177 SDK Python
checks, a TypeScript build and 693 TypeScript scenario checks. The main
implementation branches contain no trial field.

### Contract and blind trial

The [decision register](../07-migration.md#14-decisions-for-the-owner) requires fresh blind diagnostics. Reproducible contract defects block release. Step 7 evaluates Studio separately. The mock selects fixtures by task, so this check cannot establish search quality.

Withdraw the previous **52/63** estimate. The old T04 text inferred a change to figures from a version change, T11 lacked usable recovery instructions, and the rank mock ignored the requested key in 18 T12 and T16 runs. The previous T13 score also lacked evidence of the conflict after a GET. Do not combine old and new results.

The final preview check passed 55 regressions, ten journeys (74 HTTP responses) and 16 scripted tasks (47 tool calls and 75 HTTP requests). The largest text and structured outputs measured 1,991 and 5,776 characters. Regressions include partial matches, explicit growth dates, provenance when output rows stay equal, ordered log comparisons and unexpected server errors.

Each variant below used two fresh Luna agents and one Terra agent. No agent saw the fixtures. Count an invented argument as a miss even if the answer later recovers.

| Case | Local outcome |
| --- | --- |
| T02 | 3/3 named both Congos or asked which one. |
| T04 | 2/3 reported the rebuild, differing rows, uncertainty over the figures and 101.9. One Luna answer contradicted itself and tried an invalid argument. |
| T08 | 1/3 clean. All reported 0.0074%. One Luna agent calculated it by hand. Another tried an invalid role, then followed the recovery instruction and obtained the quotient. |
| T11 | 0/3 surfaced both choices. The visible text named debt service and tax revenue and provided specific search calls to list all five candidates for each. All three still selected measures without explaining the alternatives. |
| T12 | 8/9 identified Japan and the 412 million dollar increase. One Luna run under analyze invoked the literal placeholder TOOL and stopped. The previous run_steps error is also retained in the earlier logs. |
| T13 | All six reached revision 3 with the correct title. Five explicitly called describe after conflict. One chart run supplied the revision from the error and the adapter re-read the component before patching. Count 5/6 for an explicit agent re-read. |
| T16 | All nine ranked the five recipients correctly. One run_steps attempt invented a top-level dataset argument before recovering, leaving 8/9 clean runs. |
| V02 | 3/3 downloaded the 13-column CSV with one curl command. The Germany to Kenya row was 301,250,000. |

Replaying the nine T16 command sequences after updating derived version identifiers returned identical ranked rows. None of the rescored runs showed a retry after stop, an early retry or a size violation. Earlier T08 probes exposed unhelpful advice for an invalid role. The new message explains how to divide by a single series without a shared role.

A new test followed a failed share retry and exposed a cache shared by the worlds. The mock now scopes downloads to each world. The quickstart passed both before and after the share tests. Replaying all three T08 command sequences after aligning the CSV fixtures changed only the displayed CSV metadata, apart from the world URL. The suggested quotient worked for one compatible denominator, and no retry was offered for the unmatched 44 versus 33 series.

Keep `run_steps` and `chart`. The small samples do not establish an advantage for renaming. Earlier developer checks on V01 and V03 remain [in the previous record](https://github.com/DevelopmentFinanceObservatory/apis/blob/699ca4bbafc123abf51f05a4f9bb88fea5ae8b28/docs/design-review/gates/step-2.md#developer-quickstart).

### Integration checks and restart approval

[Sync #826](https://github.com/DevelopmentFinanceObservatory/apis/pull/826) merged into v2 at `0b3ecbcf4389131c38bb8df1f4b7bbcdaaef4abe`. The [protected push](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49356677160) and migrations passed. The sync-only deploy was cancelled while SQL was stopped. Both #809 and #810 remain ancestors. The synced tree is `8281511ab`.

The protected v2 tip before the sync was `8b49a9285`. Its push CI passed and it contains #809 and #810. The Step 1 team confirmed it will hold #825 and infrastructure changes pending handoff. Jorge approved a separate Step 2 restart on 14 December, within the shared USD 300 ceiling. Allow USD 15 for this window, using the Montréal standing estimate of USD 2.50 per hour in the Step 1 record. Drain within two hours of restart and before 18 December at 17:00 UTC. Jorge owns final disposal.

Restore only the five temporary dev mixer read grants and two existing provider versions for the approved probes. Keep the memo, publication, render-ahead and mirror off. The read-only plan shows those five grants, two service minima and three cleanup schedules, with no replacements or deletions. The existing graph and origin pointers and mixer revision match the Step 1 record. No new data copy.

With the memo off, the frozen `6b87cbd01` dev tree and `3dd330d66` preview each replayed 645 eligible answers with zero degradation. The local CI and validator suites passed 1,359 tests on the fold and 1,368 on the preview. All ten journeys, 74 responses and 16 scripted trial tasks passed. The wider sum-refusal fingerprint covers 78 newly local definitions. All 245 prior definitions have the same syntax trees. All 100 analysis-root tests passed with version 9 unchanged.

### Deployment and shutdown on 14 December

The merged API tree at `21946a7561635a8016d3d253e319f3801b0cacfe` matches the reviewed head. Its only changes from the offline replay tree are a test and the mirror workflow. The [push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49360897597) ran the moved suites, validators, vectors and preview checks. It skipped the bank. [Migrations](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49360897408), the [question-to-chart fixture](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49360897380) and [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49360897555) passed. The four candidate probes returned 200. API revision `00011-4nq` and worker `00007-2l6` received 100% of their respective traffic. Both and the maintenance job used that commit. The live surface flags matched the OpenAPI capture. The memo stayed off.

The isolated window ran from 18:25:55 to 19:01:03 UTC. Only the five temporary mixer grants were applied through Terraform. Both service minimums stayed zero and all six schedules stayed paused. The queue was empty and maintenance jobs completed. After shutdown the mixer had zero v2 memberships, both provider versions were disabled and SQL reported STOPPED with activation policy NEVER and deletion protection enabled. The standing allowance for the window was about USD 1.47, excluding jobs, storage, network and logs. Actual billing was unavailable. The Step 1 team received the handoff.

### Consumer integration

SDK replay passed 1,017 Python and 693 TypeScript tests. The SDK follow-up verifies every recording at SOURCE and requires the core contract on the target. All 114 code generation tests passed. The changelogs distinguish the 14 renamed TypeScript exports since 0.10.0 from 18 renames and one removal since the unreleased v2 base. The website retains its original build pin `8be33a1`, an ancestor of `d4f1783`. [Website CI](https://github.com/DevelopmentFinanceObservatory/website/actions/runs/49361755173) passed on the second attempt after the SDK merge. The provenance check verified the pinned client against the integrated history. The SDK and website merge trees match their reviewed heads. Repository protections stayed in place.

### Four-repository checks and local rollback, 14 December

The Step 2 window is released. The memo team and Step 2 agreed to keep #825 merged and [#827](https://github.com/DevelopmentFinanceObservatory/apis/pull/827) unmerged. The isolated environment stayed shut down throughout this pass. No shared settings, deployments, interfaces or replay inputs changed. A subsequent v2 push can trigger deployment against stopped services. The next operator must check the graph publication against the candidate builder. The #825 snapshot hold has been cleared.

**Offline parity.** Three fresh processes ran `PYTHONHASHSEED=0 .venv/bin/python -m search.eval.bank_cli replay <bank>` from frozen installations with default settings. Each matched all 645 eligible answers with zero degradation. The bank was the existing Step 0 archive used by Step 1.

| API revision | Result |
| --- | --- |
| dev `6b87cbd01` | 645 matched |
| v2 `00a155db3` including #825 | 645 matched. The merge preview against dev had tree `01131642d7ab742ab4d9f35cbc37608742a6b3fd`, identical to v2. |
| #827 `88da5178b` | 645 matched. Both the v2 merge preview and the dev preview had tree `4c698a3f0d338e4d6f2a8ad21fb2164e88046d69`, identical to Step 2 at `21946a756`. |

**Local integration.** With AI `be253220`, SDK `a9acc13` and website `db78643`, the same checks passed against both API trees above. Each consumer checkout matched its merged v2 tree. The SDK's `scripts/local-stack-journeys.sh both` passed 14 initial Python cases and eight TypeScript cases. The Python crossing case skipped before TypeScript produced its reference and passed on the return trip. The `proxy` run passed analysis and card creation, share replacement and deletion, and caller accounting. During each proxy run the AI data MCP upstream client read the seeded German ODA manifest and description through the website, both HTTP 200, and validated the description with `VersionDescription`. The AI pin and fixture suite passed 15 tests.

**Contract preview.** On each API tree `contract/v2/replay_journeys.py` passed the quickstart and all nine journeys, including refusal cases, with zero validation errors in 74 responses. The scripted mock trial ran 16 tasks, 47 tool calls and 75 HTTP requests without failure. The original Step 2 tree also passed all 55 trial conformance checks, packaged-data verification and served OpenAPI comparison. The preview uses the mock. The local four-repository checks used existing Datasets and Presentation routes. They do not establish that the future routes are live.

**Local fold rollback.** On one disposable PostgreSQL 18 and storage emulator stack, start the Step 2 API at `21946a756` and seed five readings once. Stop only the API and switch to the pre-fold tree `0b3ecbcf4`. Run `verify-rollback` and `up` for both Datasets and Presentation. Both verified the ledgers and found no pending migrations. Switch back to Step 2 and repeat `up`. The same 33 smoke checks passed on all three starts without reseeding or replacing either store or the fixture publications. The stack was removed afterward. All 207 deployment and rollback tests passed in the matching Git checkout. An initial archive-only run lacked the Git index required by the Docker context test.

## Closeout review, 15 December 2026

The owner [deferred Step 1](step-1.md) after the fifth comparison. Keep the memo off. Step 2 can proceed independently of memo performance. The five original PRs are on v2. This review covers local compatibility only. The promotion gate remains open.

### API preview and replay

A local merge of API dev `8695fefe9` and v2 `a8972a3cf` produced tree `fac05b8a7985abeea2c873be74e35fbe7ee2d009` without conflicts. The contract matched v2. All eleven validators and 61 preview tests passed. The quickstart and nine mock journeys produced 74 responses with no contract errors. All 16 scripted tasks passed with 47 tool calls and 75 HTTP requests.

The standard replay stopped before comparing answers on both dev and the preview. The current corpus has 701 eligible requests. The available recording covers 645. All recorded requests remain unchanged, with 56 additional requests since the recording. The same 701 requests occur on both trees.

For diagnosis only, a temporary local selector restricted both runs to the 645 recorded IDs. Their request digest matched the recording. With the memo off, both runs matched every recorded answer with zero degraded results. The bank and repository checks are unchanged. This leaves 56 cases unverified. Refresh the recording at the authorized gate and compare the entire eligible corpus on dev and the actual merge candidate.

### Consumer checks

The preview ran locally with AI `be2532203`, SDK `a9acc13fa` and website `db7864354`. The SDK pin check, 1,017 Python contract tests, 693 TypeScript contract tests, 15 AI fixtures and website client rebuild passed. The direct journeys passed 14 Python tests and eight TypeScript tests. The one deferred Python crossing passed after TypeScript wrote its reference. All three proxy tests passed. The AI client read a manifest and decoded its version description through the website, both HTTP 200. The test stack was removed.

AI and website merged cleanly with their default branches in local previews. SDK main `8f03a439b` conflicted with v2 in both changelogs, the release preflight and its tests. [SDK #99](https://github.com/DevelopmentFinanceObservatory/sdk/pull/99) resolves these conflicts for v2. It preserves the 0.11.0 notes, accounts for all 19 removed exports and keeps both release checks. On `0964b94d0`, 1,031 Python tests and 693 TypeScript tests passed, along with type checking in TypeScript and Ruff lint and formatting in Python. The PR requires review. Recheck the integrated revisions before promotion.

### Deployment evidence

The [Step 1 rollback and restoration](step-1.md#rollback-and-shutdown) through #864 and #866 rebuilt the trees before and after #860. Both retained the Step 2 fold. That drill proves the deployment path on those trees only. Switching off the memo after #880 did not exercise a code rollback. This review used no paid restart, live model calls or release credentials.

### Still required at the promotion gate

Run the integrated journeys on the isolated environment when the routes and clients exist. Repeat offline parity if the candidate or dev changes. Run the reviewed rollback and restoration through `deploy.yml` on the actual promotion candidate with the memo off. Record the previous, candidate and restored revisions and image digests, graph compatibility, four branch revisions, migration checks, probes, traffic and shutdown. #827 removes #825 and retains the fold, so it cannot prove removal of Step 2. Reassess the target after any intervening merges. No v2-to-dev gate PR, tag or publication has been made.

Keep the mirror off. Freeze spec-kit dev at contract/SOURCE, reconcile its protected main with that commit and retire its old validator jobs first. Staging refuses workflows that still invoke removed tools. The publisher must be able to update main under ruleset 24499548. Current access does not permit that. Recheck deployed switches with `served_openapi.py --check-surfaces` before promotion. Only release commits on API main qualify. Credentials and owner enablement are separate release steps.
