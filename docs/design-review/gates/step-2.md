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
| [apis #811](https://github.com/DevelopmentFinanceObservatory/apis/pull/811) | `8e4ccc82a` | Six packages, analysis summary, registries and history from spec-kit `d8ffbc5` |
| [apis #813](https://github.com/DevelopmentFinanceObservatory/apis/pull/813) | `5f8646759` | Served schema, client files, vectors, preview, policy, trial and disabled mirror |
| [sdk #88](https://github.com/DevelopmentFinanceObservatory/sdk/pull/88) | `ba219a1` | Client files and OpenAPI from apis `8682aa1` in #813 |
| [website #423](https://github.com/DevelopmentFinanceObservatory/website/pull/423) | `d80fb2d` | Vendored SDK `ba219a1` and proxy codes from apis `8682aa1` |
| [ai #499](https://github.com/DevelopmentFinanceObservatory/ai/pull/499) | `a5e8011c` | Engine and contract packages from apis `8e4ccc82a` |

Merge #811 before #813 and preserve the recorded commits. The SDK gate
checks that the revision is an ancestor of apis v2. A squash would require
repinning the consumers. The mirror stays off until a separate release.
The client path uses the existing individual spec-kit owner pending confirmation
of the SDK and website owners. No spec-kit dependency surfaced in docs.

### Local evidence

- The committed OpenAPI matched the complete app document from both dev
  `d688817e1` and the candidate. The published baseline check covered 278
  codes. The identity, units and frame suites covered 137, 50 and 54 vectors.
  The other validators passed 176 description and step vectors, 104 provenance vectors and 141 client scenarios.
  The mirror staged in a temporary spec-kit tree.
- The trial passed 32 regressions. The quickstart and nine journeys checked
  74 HTTP responses, including the two simulated 503s. The 16 scripted
  tasks and extra paths made 47 tool calls and 75 HTTP requests without a
  failure. The longest text was 1,961 characters and the largest structured
  result was 5,618 characters.
- Fresh agents tried T12 and T16 under run_steps, analyze and derive and T13
  under chart and create_component. All eight scored runs reached the expected
  result. Three initial T12 runs were void because the mock lacked a DAC-only
  text edit. The repeat used the T03 membership list over the original
  T12 points. Both component runs recovered from the edit conflict. The mock
  ranks by value even when an agent passes a role in by. The name comparison
  therefore cannot prove correct interpretation of that field. No tool was renamed.
- The SDK passed 1,153 Python checks, 693 TypeScript contract checks and
  31 TypeScript answer checks. An optional GraphResolveRequest property
  went through a temporary API checkout, sync and both generators. Removing
  it reproduced the committed clients. The website passed the frozen
  install, import, proxy comparison and provenance check.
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

### Gate still open

The scratch field exercise and focused naming trial leave the two-PR
additive-field demonstration and the full two-model blind matrix outstanding.
The v2 environment check follows the earlier gates and integration of the
candidate revisions. It includes offline v1 replay and the rollback drill.
Only a passing gate warrants a tag and a v2-to-dev pull request.
