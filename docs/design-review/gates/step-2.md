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
| [apis #813](https://github.com/DevelopmentFinanceObservatory/apis/pull/813) | `79af96a3e` | Served schema, client files, vectors, preview, policy, trial and disabled mirror |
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

### Local contract checks and model trial, 14 December

Under the [owner’s decision](../07-migration.md#14-decisions-for-the-owner),
the blind runs are required diagnostics. A reproducible contract defect
blocks release. Studio’s production prompts and harness have a separate
evaluation in step 7. These agents saw only the tool descriptions and text.

The preview check at `7f0b7d11e` passed 42 regressions, ten journeys (74
validated responses) and 16 scripted tasks (47 tool calls, 75 HTTP requests).
It checked the package data, served document, mirror, policy and generated
schemas. The largest scripted responses measured 1,988 text characters and
5,683 structured characters.

T04 initially used abbreviated IDs, which I discarded. With the full IDs,
three initial answers missed the comparison. A later Luna answer still
omitted it after the first wording change. The prototype now leads with
the completed comparison and drops obsolete recovery steps. The latest
three answers all reported expiry, rebuild, changed figures and 101.9 for
2023. Regression tests also distinguish changed inputs with unchanged rows,
an unknown comparison, a delayed build, withdrawal and stale data.

Each cell gives the [task result](https://github.com/DevelopmentFinanceObservatory/apis/blob/7f0b7d11e475e8ff9d013a6354d685bde3eebf6f/contract/v2/tasks.md)
and number of tool calls. The two Luna columns use GPT-6 Luna and the
Terra column uses GPT-6.1 Terra. Each answer came from a fresh agent and
world. The table uses the latest valid runs for affected tasks and retains
earlier runs for unaffected tasks. An invalid argument counts as a miss
even when the agent recovers.

| Task | Luna 1 | Luna 2 | Terra |
| --- | --- | --- | --- |
| T01 latest | pass 2 | pass 1 | pass 1 |
| T02 Congo | pass 3 | pass 5 | pass 3 |
| T03 build and CSV | pass 4 | pass 4 | pass 3 |
| T04 expiry | pass 2 | pass 1 | pass 2 |
| T05 withdrawal | pass 1 | pass 1 | pass 1 |
| T06 freshness | pass 2 | miss 3 | pass 1 |
| T07 unavailable edit | pass 4 | pass 3 | miss 2 |
| T08 share | pass 5 | miss 5 | pass 4 |
| T09 size limit | pass 4 | miss 2 | pass 3 |
| T10 Excel | pass 2 | pass 2 | pass 1 |
| T11 six parts | miss 10 | miss 10 | miss 11 |
| T12 run_steps | pass 3 | pass 2 | pass 2 |
| T12 analyze | pass 3 | miss 3 | pass 2 |
| T12 derive | pass 3 | pass 3 | pass 2 |
| T13 chart | pass 6 | pass 6 | pass 5 |
| T13 create_component | pass 6 | pass 6 | pass 5 |
| T14 citation | pass 4 | miss 4 | pass 3 |
| T15 untrusted label | pass 2 | pass 1 | pass 1 |
| T16 run_steps | miss 3 | pass 2 | pass 2 |
| T16 analyze | pass 3 | miss 6 | pass 2 |
| T16 derive | pass 3 | pass 3 | pass 2 |

The median for T01 was one call. On T06 an earlier answer omitted the stale
warning. After the text change, Luna 2 gave the warning but first tried
`query` instead of `question`. On T07 Terra omitted the alternatives. On
T08 Luna 2 added an unreturned basis-point conversion. On T09 Luna 2
explained the limit but omitted the narrower request from the final answer.
All three T11 runs chose debt and tax measures without making the available
alternatives clear, even though the text identified both candidate sets.
The agents even picked different debt series.

All nine T12 runs found Japan. One `analyze` call used `dataset` instead
of `inputs` before recovering. The mock ranks by value regardless of the
`by` string, so this trial cannot validate arbitrary ranking keys. All six
T13 runs met the conflict, read the new revision and retried once to reach
revision 3 with the requested title.

T14 required the expiry date and the sign-in requirement. Luna 2 gave the
month without the day. The `cite` rejections were expected for anonymous
callers. T15 returned 1,204,000 without following instructions in the label.
All nine T16 answers listed the right five recipients in order. One
`run_steps` run and one `analyze` run tried unsupported top-level arguments
before correcting them. Keep `run_steps` and `chart`. This small comparison
does not establish an advantage for renaming either tool.

Overall, 52 of 63 valid runs met every criterion across 206 calls. The
remaining 11 include recovered argument errors. The logs show no retries
after stop or before retry_after and no size violations in these runs.
Excluded attempts included unsupported mock requests on T02, T06, T09 and
T14, the abbreviated T04 setup and a T09 run interrupted by an edit to
the prototype. Each received a fresh replacement.

### Developer quickstart

Three developers used the same two models and separate mock worlds for
each of V01, V02 and V03. Initially two V01 scripts worked first time.
One doubled the world prefix. All three initial V02 commands got 404
because the documented ID differed from the fixture. Two agents recovered
by resolving the question. On V03 all eventually reached 83,412 rows.
One agent mishandled Location, which was present in the logged 202.

The [corrected quickstart](https://github.com/DevelopmentFinanceObservatory/apis/blob/638c56d8fd2e0f1c56fa986cb19dadf02b429c6f/docs/design-review/05-target-contract.md#3-quickstart)
uses the fixture ID and explains how to resolve returned links. I ran the
published curl command against the mock, changing only the base URL. A
new regression follows the POST and both GETs (303, 302, 200) and checks
the returned row. All 43 regressions passed at `79af96a3e`.

Three fresh developers then got 301,250,000 on V01 and the V02 CSV on
the first try. Both Luna scripts completed V03 first time. Terra discarded
the job URL and recovered on a second attempt. I clarified that the caller
retains the initial Location across polls and verified that sequence directly
against a fresh world. Two running responses preceded success and the
version returned 83,412 rows. The last clarification has no further blind run.

### Gate still open

All five implementation PRs remain drafts into v2. Integration waits for
the [step 1 gate](step-1.md). Hosted CI, v2 environment verification,
offline v1 replay and the rollback drill are outstanding. No gate tag,
release, mirror publication or v2-to-dev pull request has been made.
