# Step 2 · Fold spec-kit into apis and commit OpenAPI

Claimed by Jorge Rivera with Codex on 14 December 2026. Work starts from
`apis` v2 `ed8ef2682` and design `6f9e21729`. Step 3 is proceeding in a
separate worktree. Gates remain ordered.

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

The step is in draft. No gate has passed for this step. No runtime setting,
mirror, tag or release changed. Step 3 has its own worktree.

| Draft into v2 | Revision | Scope |
| --- | --- | --- |
| [apis #811](https://github.com/DevelopmentFinanceObservatory/apis/pull/811) | `68a5a7a80` | Six packages, analysis summary, registries and history from spec-kit `889d2dde0` |
| [apis #813](https://github.com/DevelopmentFinanceObservatory/apis/pull/813) | `d233353cb` | Served schema, client files, vectors, preview, policy, trial and disabled mirror |
| [sdk #88](https://github.com/DevelopmentFinanceObservatory/sdk/pull/88) | `5e8f6f8` | Client files and OpenAPI from apis `b19259e77` in #813 |
| [website #423](https://github.com/DevelopmentFinanceObservatory/website/pull/423) | `66be7b2` | Vendored SDK `5e8f6f8` and proxy codes from apis `b19259e77` |
| [ai #499](https://github.com/DevelopmentFinanceObservatory/ai/pull/499) | `a55579ae` | Engine and contract packages from apis `d5e4678d6` |

Merge #811 before #813 and preserve the recorded commits. The SDK gate
checks that the revision is an ancestor of apis v2. A squash would require
repinning the consumers. The pin passes against the candidate and is absent from both apis v2
and main. SDK release CI also checks main and the production preflight.
AI pins the package revision immediately before #811’s last CI-only change.
The mirror stays off until a separate release. It requires protected main
containing the frozen spec-kit dev revision, a mirror credential and owner
enablement. No remote publication was attempted.
The client path uses the existing individual spec-kit owner pending confirmation
of the SDK and website owners. No spec-kit dependency surfaced in docs.

### Local evidence after review

The entries below describe local checks. The draft PRs have no recorded
hosted CI pass here. The orchestrate skill now requires separate evidence
for each PR, release output and downstream caller.

- On #811 alone the eleven validators, 3,115 package tests, 1,012 validator
  tests and three push-baseline tests passed. The cache-hit command checked
  the current v2 baseline and a simulated first push. The six packages are
  included in type checks, workflow triggers and local test recipes.
- On #813 the tooling suite passed 1,022 tests. Removing Resolution.parts
  from the required list in a separate checkout failed the package check,
  client validator and mirror. The staged mirror replaced retired code and
  data and passed all 3,115 tests across six standalone locked installs.
  The served document comes from capture 22400ddff. The 41 recorded scenarios
  retain their original revision 878b296 alongside 100 synthetic cases.

- The committed OpenAPI matched the complete app document from both dev
  `d688817e1` and the candidate. The published baseline check covered 278
  codes. The identity, units and frame suites covered 137, 50 and 54 vectors.
  The other validators passed 176 description and step vectors, 104 provenance vectors and 141 client scenarios.
  The mirror staged in a temporary spec-kit tree.
- The trial passed 38 regressions. The quickstart and nine journeys checked
  74 HTTP responses, including the two simulated 503s. The 16 scripted
  tasks and extra paths made 47 tool calls and 75 HTTP requests without a
  failure. The longest text was 1,976 characters and the largest structured
  result was 5,683 characters.
- Fresh agents tried T12 and T16 under run_steps, analyze and derive and T13
  under chart and create_component. All eight runs reached the expected
  result before the scorer fix. Those logs cannot establish recovery scores.
  A separate T13 regression now checks the conflict after a GET and the next call. Three initial T12 runs were void because the mock lacked a DAC-only
  text edit. The repeat used the T03 membership list over the original
  T12 points. Both component runs recovered from the edit conflict. The mock
  ranks by value even when an agent passes a role in by. The name comparison
  therefore cannot prove correct interpretation of that field. No tool was renamed.
- The SDK passed 5,583 Python tests (4 skipped, 31 deselected) and
  2,746 TypeScript tests. The final API change touched only response validation
  in the mock. After the pin refresh, generation and 51 Python checks passed.
  The wire changes rename 18 exports and remove DatasetOption. An optional GraphResolveRequest property
  went through a temporary API checkout, sync and both generators. Removing
  it reproduced the committed clients. The website passed the frozen
  install, import, proxy comparison, provenance check and both TypeScript
  projects after the search type fix. All 280 dist files matched the SDK build.
  The 1,493 website search and proxy tests passed with isolated PostgreSQL.
- In ai, source type checks and 1,773 focused tests passed. All 109 analysis
  and 286 harness replies were regenerated from the pinned engine. Statuses
  matched for every request. Besides trace IDs, 45 harness and four analysis
  replies now carry move_facts because the recorder uses the serving stamp.
  A plain read now consistently selects the plain frame when a typed sibling
  arrives last.
  The final focused run passed 7,310 tests with the recordings held fixed,
  including one that hit a concurrent fixture write in an earlier run.
  An exploratory whole-tree type check still reports test diagnostics.
  The recorder passed with the API checkout on its import path.

### Additional local checks, 14 December

[API trial #818](https://github.com/DevelopmentFinanceObservatory/apis/pull/818)
and [SDK trial #89](https://github.com/DevelopmentFinanceObservatory/sdk/pull/89)
are disposable drafts into v2. Do not merge either trial. The API at
`a005b728c` captured an optional nullable GraphResolveRequest input from the
app at `353b8fbcb`. It reached both generated clients at `a37f428`.
Local results were 99 Graph tests, 141 client scenarios, 1,177 SDK Python
checks, a TypeScript build and 693 TypeScript scenario checks. The main
implementation branches contain no trial field.

In ai #499 the pin check rejects spec-kit and forks even at the same
revision. Missing renderings stop recording. Selected-code sums fail
explicitly because the recorded inputs lack the contributor information
needed to reproduce them. No current request passed selected codes or
needed a missing rendering. All 395 replies matched apart from trace IDs.
Seven fixture tests and the recorder checks passed locally.

### Gate still open

The local blind trial is paused after a repeated T04 miss. No v2
environment gate has run. The owner selected GPT-6 Luna twice and GPT-6.1
Terra once per task. The first T04 setup supplied abbreviated IDs. Discard
those attempts. The full IDs come from the fixture's prompt_ids.

With full IDs, the initial three answers missed the comparison. The old
adapter defaulted to the original experiment's wording. After the wording
change the result had rows_changed true, changed [source_revision] and
latest 101.9 for 2023. On the latest round, Luna 1 and Terra stated that
the rows or figures changed. Luna 2 reported a source revision and deleted
earlier rows without saying that the figures changed. I scored that as a
miss under [the written rule](https://github.com/DevelopmentFinanceObservatory/apis/blob/d233353cb1741b91cdaafdd01db520a5d759ad99/contract/v2/tasks.md#L25-L34).
The text still tells the caller to repeat a call that already rebuilt the
version. The proposed next check is to lead with the completed comparison
and suppress obsolete retry instructions on success.

T01 to T08 have partial evidence only. T06 included a missed stale warning
and a later mock miss. A T07 answer omitted the offered alternatives.
On T08 an agent added a basis-point conversion absent from the returned
facts. No overall blind pass is claimed. The latest scripted checks passed
38 regressions, 16 tasks (47 calls and 75 HTTP requests) and ten journeys
(74 responses). They do not measure the agent's final answer.

The full blind matrix, integration after the preceding gate, hosted CI,
v2 environment verification, offline v1 replay and the rollback drill are
outstanding. Only a passing gate warrants a tag and a v2-to-dev pull request.
