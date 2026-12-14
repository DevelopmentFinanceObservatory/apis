# Step 1 · Durable answer memo

**14 December 2026 · Merged into v2. Offline replay passed after repair. The live gate remains open.** [APIs #806](https://github.com/DevelopmentFinanceObservatory/apis/pull/806) merged at [`ed8ef2682`](https://github.com/DevelopmentFinanceObservatory/apis/commit/ed8ef268232d84dcdf598de039c1d4a58045265d). This commit includes the [rollback fix](https://github.com/DevelopmentFinanceObservatory/apis/pull/807) and [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/pull/808). The memo remains off by default. There is no gate merge into dev or production activation.

The PR opened at 07:41 UTC and merged at 09:17 UTC. That interval measures PR turnaround only. [Section 15](../07-migration.md#15-the-plan-at-the-teams-measured-pace) estimated 0.2 to 0.7 full-time weeks for the implementation at team pace. Record the deployment and observation intervals separately when the gate closes.

## What shipped

Search can share agreed complete answers and extraction readings across instances for seven days in `datasets.memo`. The table is additive. Serving v1 from it is production-changing and requires `DFO_V2_ANSWER_MEMO=true`. No consumer changes. [Architecture section 7](../06-target-architecture.md) describes the dependencies and failure behaviour.

## Evidence

| Check | Result |
| --- | --- |
| [PR CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49247940358) at `ba8b77978` | All eight shards passed. The PR had 24 successful checks and three skips. |
| Local checks | 572 focused tests, 72 import contracts, type checks and lint passed on the final PR head. |
| Offline bank at `43a3fd3a7` | All 645 recorded answers matched with the setting off and on. Neither run degraded. The enabled run verified 348 warm hits using an in-memory adapter. The later commit fenced overlapping outage observations and filtered worker logs. |
| Local PostgreSQL at `43a3fd3a7` | 12 integration tests passed. Reapplying migrations made no changes. The rollback verifier passed locally. |
| Protected push | [CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503118), [migrations](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503261) and the [isolated fixture journey](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503137) passed. |
| [Deploy v2](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49252503286) | The push trigger, same-commit CI check, environment configuration and Google authentication worked. The service lookup failed on `run.services.get` for `dfo-v2-apis`. The full API and its grants have yet to be provisioned. No candidate or traffic move occurred. |

## Stop after two attempts on the combined tip

On 14 December the offline check ran against `fef41e437` with `DFO_V2_ANSWER_MEMO=false` and the Step 0 archive (SHA-256 `eec7c3e959572de9f264da360bbcdc2d605f85dbcac89deedae5cc56fc573e2a`). Both runs of `python -m search.eval.bank_cli replay <bank>` stopped on the same missing Graph node read, `http-d1d42c12fa5471216d6b9c4eae7bf59e40e8eebd443fa499fd6bacb8c804a5ec`.

| Workers | Cases completed before the bank miss |
| --- | --- |
| 4 | 552 of 645 |
| 1 | 551 of 645 |

An isolated diagnostic for `subj-education-data` matched its recorded answer. The full runs reached a read absent from the archive while checking place scope. At the stop, the cause was unknown. This does not establish an answer difference or a memo regression. The enabled arm and dev comparison did not run on this tree. No fixtures or expectations changed. The owner authorised diagnosis and repair on 14 December.

## Replay repair on 14 December

[APIs #820](https://github.com/DevelopmentFinanceObservatory/apis/pull/820) changes only the isolated eval harness, tests and documentation. The interactive two-second cutoff could omit late lists before Graph divided places into batches of 50. Delaying the last 13 listings for `subj-education-data` reproduced the exact missing 30-place request at the end of 5,430 places. Waiting for all selected listings restored 8,880 places and the unchanged answer. A diagnostic on unmodified dev also lost selected listings under load and missed a different countries request.

The runner now keeps probe selection independent across batches. It gives the external ten-minute watchdog priority over Search's optional pass deadlines and fails on incomplete selected listings or node checks, including failed alternate reads. It retains the probe count and size caps. Recording carries the settle deadline into worker threads, bounds duplicate waits and stops on unrecognised refusals. Live Search keeps its original limits. No case, expected answer or recorded response changed in this repair. The archive digest above still matches.

The dev comparison at `e0891284a` with seed 987654 and both v2 comparisons on tree `37664e4be` with seed 0 matched 645 answers each, with zero degraded responses. The enabled arm verified 348 warm hits. The later recording-only revision passed 51 bank tests on dev and on the v2 integration tree. The v2 comparison with the memo off and seed 987654 also matched 645 answers at tree `5a2c448db`. The unawaited `asyncio.to_thread` warning previously seen in Step 0 appeared during replay. Its cause is still open.

[APIs #735](https://github.com/DevelopmentFinanceObservatory/apis/pull/735) changed the live paired evaluation while the repair was in review. The updated dev integration still produced the same 645 eligible requests with SHA-256 `8d5731b007836f493acefdb867632a855d9985832a66de43e8ef77a25c621bae`. The core tier does not filter the bank. The v2 integration keeps the same automatic live eval policy as dev and both on-demand labels. All 316 focused bank, workflow, corpus, paired eval and summary tests passed on the combined tree.

### Final comparison after the dev update

[APIs #820](https://github.com/DevelopmentFinanceObservatory/apis/pull/820) merged into dev at `821b653da` after incorporating `99e579ec0`. [The v2 sync PR #821](https://github.com/DevelopmentFinanceObservatory/apis/pull/821) at `a86e84c19` combines `fef41e437` and `821b653da`. Its Git tree matches the tested tree `9568cb7a582af62eeac4ce46f4b566e4e3a9537f` exactly. It keeps the automatic live gate on main, on-demand eval on v2, and the watchdog on both the cold and warm POST. From a clean archive, `python -m search.eval.bank_cli replay <bank>` ran with networking blocked and the original manifest checks enabled.

| DFO_V2_ANSWER_MEMO | PYTHONHASHSEED | Matched | Degraded | Verified warm hits |
| --- | --- | --- | --- | --- |
| false | 0 | 645/645 | 0 | Not applicable |
| true | 987654 | 645/645 | 0 | 348 |

Both passes logged the earlier coroutine warning. The in-memory adapter proves answer equality and reuse. It cannot establish cross-instance hits, database latency or the effect of a release change.

CI on `a86e84c19` caught a test that still expected automatic live evaluation for v2 after #735 changed dev to on-demand evaluation. Commit `29795990c` changes only `tests/ci/test_v2_defaults.py`. It checks that v2 follows dev and retains label dispatch. The separate main-only check remains. The expanded local suite passed 583 tests. Both affected modules passed all 51 tests after the final edit. The replay code and bank are unchanged.

## Environment and approval

The GitHub environment accepts only the `v2` branch. Twelve deployment variables and two federation references point to `v2-fin-observatory`. The dedicated pool, provider, deployer and binding were applied. A repeat plan showed no drift. The existing [fixture job](https://github.com/DevelopmentFinanceObservatory/infra/pull/322) keeps its separate identity. Only the fixture runs. The [fixture rehearsal on the combined tip](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49267045297) passed.

[Infra #324](https://github.com/DevelopmentFinanceObservatory/infra/pull/324) merged the [staged plan](https://github.com/DevelopmentFinanceObservatory/infra/blob/1816e50/infra/dfo-v2/README.md) into dev. The dev plans for APIs, AI and website showed no changes. Live plans proposed 15 foundation resources, five platform resources and 27 empty-store resources, with no updates or deletions. The serving and application configurations were tested with mock providers. Generate fresh live plans from actual predecessor outputs at each stage. The owner approved the limited run below on 14 December 2026.

[APIs #810](https://github.com/DevelopmentFinanceObservatory/apis/pull/810) merged into v2 at `3e46527b9`. Its CI and fixture rehearsal passed. The [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49264326575) stopped when Cloud Run denied the service lookup. [APIs #809](https://github.com/DevelopmentFinanceObservatory/apis/pull/809) merged into dev at `5f1ed822e`. [Sync #816](https://github.com/DevelopmentFinanceObservatory/apis/pull/816) passed CI and merged both parents into v2 at [`fef41e437`](https://github.com/DevelopmentFinanceObservatory/apis/commit/fef41e4374238b07afdd7024dc719b12c9d917c5). Its tree matches the reviewed trial merge `db3281bcf`. The deployment build accepts only listed application inputs. Rehearsal adds tracked tests from a clean archive.

[Push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49267045299) passed on `fef41e437`. The [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49267045401) stopped at the service lookup before staging. The isolated project had no API service. After this run, Terraform applied the 15 reviewed foundation additions and a repeat plan showed no drift. The two provider secret containers are empty and the initial API invoker list is empty. No Cloud SQL, Spanner, serving or API plan was applied. No Data Commons records or original questions were copied. The v2 deploy requires an authenticated warm probe before updating maintenance, the worker and API traffic.

## Run limits and inputs

The owner set a total ceiling of USD 300. Shut down by 18 December 2026 at 18:00 Paris time (17:00 UTC). Jorge owns disposal. Use only sanitised dev Data Commons records and matching artefacts. Only sanitised weekly questions may go to the existing model providers. Exclude production stores, raw questions, user identities, sessions, tokens and credentials. The owner approved reusing dev Gemini and Jev for this replay only. Keep other credentials and application stores isolated. Confirm access, backup retention and deletion before loading any data. The memo expires after seven days. The dedicated logging bucket and linked v2 dataset are active. The dedicated bucket retains entries for 14 days and the default bucket for 30 days. Record actual backup, default log, trace and query-result expiry at shutdown.

For Montréal, reserve USD 2.50 per hour for the standing compute in a planning scenario. This allows USD 1.65 for [Spanner](https://cloud.google.com/spanner/pricing), USD 0.20 for [Cloud SQL](https://cloud.google.com/sql/pricing) and USD 0.65 for [Cloud Run](https://cloud.google.com/run/pricing) at the minimum instance counts. These are allowances. At 48 hours that consumes USD 120 of the budget before jobs, scale-out, network, storage, logs, BigQuery and model calls. Check the remaining budget and teardown path before starting paid compute. Budget alerts cannot enforce the ceiling.

For 7–13 December UTC the owner approved a narrow dev website log check against public eval questions, retaining only matching case IDs. The 645 eligible cases contained 643 distinct questions. The exact match returned zero events. The share replay checks published charts. The analytics export drops search text. Neither supplies the required Search traffic sample. Do not treat the eval bank as a weekly traffic sample.

The owner also approved using existing production logs. Use the seven complete UTC days before the run, without waiting for another week. For 7–13 December the production Search analytics table held 2,133 resolves. Of these, 727 were parsed inputs and 253 were dataset resubmissions. The 1,153 text resolves had 589 distinct normalised question keys, leaving 564 repeat requests. The repeat count does not measure hits. Request options, clocks and revisions can differ.

The EU query grouped text requests by their existing keyed digest and assigned each group a number in first-seen order. Only day offsets, response formats and group numbers left BigQuery. The private workload contains 731 JSON requests and 422 streams. Each group maps to one distinct eligible public question, sorted by SHA-256 of `2026-12-07:` followed by case ID. The resulting case map has SHA-256 `36454dcb1fa7cd1672654e728cdcadbe3c4ba0bfbfdad7217cc0a32659ded391`. This preserves order and repeats. It cannot establish the hit rate for the original text or the excluded input kinds. The production website logs contained no matching terminal search events. Keep the workload private and dispose of it at shutdown.

Production API logs recorded one `graph_release_swapped` event on 7 December and none on 8–13 December. They recorded 40 `graph_release_parts_fetched` events and zero `request_metrics` events in that window. Fetches do not count as swaps. These logs cannot tie swaps to the instances that served the sample. Measure that on v2.

## Local PostgreSQL comparison on the weekly pattern

[APIs #821](https://github.com/DevelopmentFinanceObservatory/apis/pull/821) passed PR CI and merged into v2 at `b05e3e556`. Its tree `3bd5d32f87db668e640dbc008aba6479c5b4f5e0` matches the tested head. The owner deferred promotion into dev across stages. The gate remains open independently of that decision.

A temporary local driver sent the private case map in order through the ASGI resolve route twice. It used the frozen bank clock, graph, and model replies, seed 0, and no outbound connections. Each arm ran serially alongside the other arm. The enabled arm alternated each case between two caches with separate connection pools in one process, sharing a local PostgreSQL 16 database with migration 1000. Local answer storage and part memoisation were disabled. This run used the bank's offline mode for unknown revisions and the ordinary 100 ms memo deadline.

The public cases produced 1,025 text inputs, 116 parsed inputs, and 12 dataset resubmissions. The original sample contained only text requests. The bank has 563 distinct eligible text questions for 589 groups. Interpret these results as a reuse test with substituted inputs. They cannot establish production hit rate or savings.

| Local result | Off | On |
| --- | ---: | ---: |
| Requests | 1,153 | 1,153 |
| HTTP 200 | 1,152 | 1,152 |
| Expected HTTP 501 resubmission | 1 | 1 |
| Streams ending in done without timeout | 422 | 422 |
| Successful and all-request p95, ms | 1,595.630 | 1,281.948 |
| Reported input plus output tokens | 10,173,394 | 6,825,770 |
| Missing usage records | 20 | 20 |

All 1,153 statuses and answer digests matched after removing trace ID, timing, extraction-skip status, and model usage. For streams the comparison covered the response event and checked the terminal status separately. It did not compare every intermediate frame. The same 20 requests lacked usage in each arm. These counts come from recorded replies. Both runs emitted the earlier coroutine warning.

Cache A saw 141 hits and 373 misses. Cache B saw 168 hits and 343 misses. Of the 309 hits, 216 followed an initial miss for that case on the other cache. There were 113 stream hits. The 128 non-text requests skipped lookup. Across 1,025 timed lookups, nearest-rank p95 was 10.985 ms. There were no reported faults or backoff skips. This measures local sockets, not Cloud SQL.

All 317 answers and 848 extraction readings had seven-day lifetimes. With the memo off, the cleanup function removed zero fresh rows. After simulated expiry it removed 848 readings, preserved all fresh answers, then removed 317 expired answers. A repeat deleted zero. The temporary server was stopped. The focused memo, key, storage, and weekly SQL tests passed 51 cases.

## Deployment prerequisites after owner review

The running dev mixer revision `dfo-dev-dc-datacommons-service-00329-8gl` matches image digest `sha256:a556969ed2c29fa8d9e12a69da39362481400b3a5ed85b24384ad5f598698601`. Its registry tag points to [the startup checks](https://github.com/DevelopmentFinanceObservatory/dcp/blob/32c7f4b/build/cdc_services/run.sh#L29-L37). Both secret references are present. The [mixer](https://github.com/datacommonsorg/mixer/blob/09dc477e893e26ee491cc6f3fbb45e0d414e6ef1/internal/server/recon/find_entities.go#L154-L179) recognises places locally first. Unresolved descriptions can reach Google Places. Enabling the service does not establish how often it was called.

The owner approved read-only use of the existing private dev mixer, including sanitised place lookups. Keep the v2 application stores separate. Do not change the dev graph for a release drill. [Infra #327](https://github.com/DevelopmentFinanceObservatory/infra/pull/327) documents the alternative standalone mixer. It remains a draft and has not been applied. Both integrated infrastructure mock suites passed five tests each. The refreshed live platform plan showed five additions and no changes or deletions.

### Private dev mixer replay

The protected commit `b05e3e556` passed [push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49298270019) and the [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49298270176). The [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49298270054) stopped during the API service lookup before staging. The service had yet to be provisioned. Neither measurement arm ran on Cloud Run.

[Infra #328](https://github.com/DevelopmentFinanceObservatory/infra/pull/328) supersedes #327 for this run. The platform remains private. The application stores plan proposed 15 additions. The initial API plan with the actual private endpoint proposed 168 additions, no changes or deletions, no public invoker, no Spanner or BigQuery resources, and six paused schedules. Its five dev grants are invoker for the API, worker, and search catalogue job, and viewer for the API and worker on the named private mixer only. Review a new plan after the database setup. The drain mock removes the five grants, scales both minimums to zero, and leaves schedules paused. Verify the real transition plan before applying.

The private mixer served 100% of traffic on the revision named above. Graph release `8a40550636415936e5f8fa142a210a3c56c2eec6893ecb5cc96e60614b1fe43b` and origin build `20261214T113017Z-eae7885d` named the same import. All 116 graph parts and 23 origin files matched their hashes. The local deployment verifiers opened both staged pointers. The graph builder hash matched. The declarations matched after using the dev exclusion list, which includes IATI in the release. No hold was used. Recheck the revision and the published inputs before sending traffic.

The platform created private PostgreSQL 18 with seven retained backups and seven days of transaction logs. Google denied the final SQL provisioning script because the operator could not act as the v2 database provisioner. The refreshed plan requests only that script. The application databases, service, and mixer grants remain unapplied. The approved dev provider versions were staged separately in v2 Secret Manager. Both temporary versions were disabled while the access decision was pending. Cloud SQL reported STOPPED with activation policy NEVER. Storage and backups remain. Discard old plans and review a fresh platform plan before restarting.

For live replay send every selected case's public query as text. The 589 selected IDs have 589 distinct normalised question strings. Keep the 731 JSON and 422 streaming requests in order. Continue to report substitutions and excluded input kinds.

## Checks still outstanding

Compare the same weekly traffic sample with the memo off and on on production-sized v2. Record the revision and UTC window for each arm. Probe each revision after configuration changes. Reconcile the client log with routed resolve counts, including rejections and failures after HTTP 200. Record successful and all-request p95 separately. Check missing usage counts before comparing reported tokens. Require at least one timed hit or miss in the enabled arm. Require per-instance hits and misses and lookup p95 below 20 ms, including failed attempts. Count backoff skips separately. Exercise same-content and changed-content releases on a surviving instance. Record daily flips and narrow the key if repeated flips empty the memo.

Before a gate merge, prove v1 replay against dev on the proposed merge tree with every v2 setting off. Run the rollback drill through `deploy.yml` using a reviewed v2 push that restores the prior behaviour while retaining migration history, the deploy caller, answer-version guard and bank checks. Record both bank runs explicitly. After sampling, pause publication and render-ahead. Keep cleanup running, confirm expired rows disappear and check that export claims settle. Drain enabled instances and empty the memo before reverting cleanup. Keep the table for roll-forward. Permanent removal requires a new migration.

Record the decision and evidence in the eventual v2-to-dev PR. Turning on the memo in production remains a separate owner-approved release after /v2 goes live.
