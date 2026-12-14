# Step 1 · Durable answer memo

**14 December 2026 · Merged into v2. Live gate open.** [APIs #806](https://github.com/DevelopmentFinanceObservatory/apis/pull/806) merged at [`ed8ef2682`](https://github.com/DevelopmentFinanceObservatory/apis/commit/ed8ef268232d84dcdf598de039c1d4a58045265d). This commit includes the [rollback fix](https://github.com/DevelopmentFinanceObservatory/apis/pull/807) and [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/pull/808). The memo remains off by default. There is no gate merge into dev or production activation.

The PR opened at 07:41 UTC and merged at 09:17 UTC. That interval measures PR turnaround only. [Section 15](../07-migration.md#15-the-plan-at-the-teams-measured-pace) estimated 0.2 to 0.7 full-time weeks for the implementation at team pace. Record the deployment and observation intervals separately when the gate closes.

## What shipped

Search can share agreed complete answers and extraction readings across instances for seven days in `datasets.memo`. The table is additive. Serving v1 from it is production-changing and requires `DFO_V2_ANSWER_MEMO=true`. No consumer changes. [Architecture section 7](../06-target-architecture.md) describes the dependencies and failure behavior.

## Evidence

| Check | Result |
| --- | --- |
| [PR CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49247940358) at `ba8b77978` | All eight shards passed. The PR had 24 successful checks and three skips. |
| Local checks | 572 focused tests, 72 import contracts, type checks and lint passed on the final PR head. |
| Offline bank at `43a3fd3a7` | All 645 recorded answers matched with the setting off and on. Neither run degraded. The enabled run verified 348 warm hits using an in-memory adapter. The later commit fenced overlapping outage observations and filtered worker logs. |
| Local PostgreSQL at `43a3fd3a7` | 12 integration tests passed. Reapplying migrations made no changes. The rollback verifier passed locally. |
| Protected push | [CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503118), [migrations](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503261) and the [isolated fixture journey](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503137) passed. |
| [Deploy v2](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503286) | The push trigger, same-commit CI check, environment configuration and Google authentication worked. The service lookup failed on `run.services.get` for `dfo-v2-apis`. The full API and its grants have yet to be provisioned. No candidate or traffic move occurred. |

## Environment and approval

The GitHub environment accepts only the `v2` branch. Twelve deployment variables and two federation references point to `v2-fin-observatory`. The dedicated pool, provider, deployer and binding were applied. A repeat plan showed no drift. The existing [fixture job](https://github.com/DevelopmentFinanceObservatory/infra/pull/322) keeps its separate identity. Only the fixture currently runs.

[Infra #324](https://github.com/DevelopmentFinanceObservatory/infra/pull/324) merged the [staged plan](https://github.com/DevelopmentFinanceObservatory/infra/blob/1816e50/infra/dfo-v2/README.md) into dev. The dev plans for APIs, AI and website showed no changes. Live plans proposed 15 foundation resources, five platform resources and 27 empty-store resources, with no updates or deletions. The serving and application configurations were tested with mock providers. Generate fresh live plans from actual predecessor outputs at each stage. No approval for paid provisioning or data movement has been given.

[APIs #810](https://github.com/DevelopmentFinanceObservatory/apis/pull/810) merged into v2 at `3e46527b9`. Its CI and fixture rehearsal passed. The [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49264326575) stopped when Cloud Run denied the service lookup. [APIs #809](https://github.com/DevelopmentFinanceObservatory/apis/pull/809) merged into dev at `5f1ed822e`. [Sync #816](https://github.com/DevelopmentFinanceObservatory/apis/pull/816) passed CI and merged both parents into v2 at [`fef41e437`](https://github.com/DevelopmentFinanceObservatory/apis/commit/fef41e4374238b07afdd7024dc719b12c9d917c5). Its tree matches the reviewed trial merge `db3281bcf`. The deployment build accepts only listed application inputs. Rehearsal adds tracked tests from a clean archive.

1. Verify [push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49267045299) on the combined tip before granting resource access. The v2 deploy requires an authenticated warm probe before updating maintenance, the worker and API traffic.
2. Obtain approval for the regional estimate, spending ceiling and shutdown date. Approve the sanitized data, replay corpus, provider egress, access, retention and disposal separately. Stored answers can contain the original question. Verify the isolated log link with known events.
3. Deploy the approved tip. Check both migrations, the mixer and all catalogue builds, authenticated and anonymous access, and the deployed maintenance image. Review and apply a refreshed plan without `gate.tfvars` to activate cleanup before testing a queued worker operation. The placeholder image cannot run maintenance. Budget for 2,030 scheduled cleanup executions per week through drain. Record service revisions, image digests and settings.

## Checks still outstanding

Compare the same weekly traffic sample with the memo off and on on production-sized v2. Record the revision and UTC window for each arm. Probe each revision after configuration changes. Reconcile the client log with routed resolve counts, including rejections and failures after HTTP 200. Record successful and all-request p95 separately. Check missing usage counts before comparing reported tokens. Require at least one timed hit or miss in the enabled arm. Require per-instance hits and misses and lookup p95 below 20 ms, including failed attempts. Count backoff skips separately. Exercise same-content and changed-content releases on a surviving instance. Record daily flips and narrow the key if repeated flips empty the memo.

Before a gate merge, prove v1 replay against dev on the proposed merge tree with every v2 setting off. Run the rollback drill through `deploy.yml` using a reviewed v2 push that restores the prior behavior while retaining migration history, the deploy caller, answer-version guard and bank checks. Record both bank runs explicitly. After sampling, pause publication and render-ahead. Keep cleanup running, confirm expired rows disappear and check that export claims settle. Drain enabled instances and empty the memo before reverting cleanup. Keep the table for roll-forward. Permanent removal requires a new migration.

Record the decision and evidence in the eventual v2-to-dev PR. Turning on the memo in production remains a separate owner-approved release after /v2 goes live.
