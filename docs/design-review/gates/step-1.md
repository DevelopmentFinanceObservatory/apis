# Step 1 · Durable answer memo

**15 December 2026 · Closed as deferred by the owner.** The performance gate failed. Keep `DFO_V2_ANSWER_MEMO=false`. Retain the implementation and measurements for a possible future review. Later steps may proceed without a memo pass. This decision authorizes no promotion, activation or further paid comparison. See the [decision register](../07-migration.md#14-decisions-for-the-owner).

**15 December 2026 · [Fifth comparison](#fifth-comparison) failed.** [APIs #880](https://github.com/DevelopmentFinanceObservatory/apis/pull/880) is deployed to v2 and the memo is off. The average improved by 120 ms but successful-answer p95 rose by 574 ms. The isolated run is closed. No gate tag, promotion to dev or activation.

**15 December 2026 · [One-CPU value comparison](../experiments/memo-redesign/value/direct/gain/README.md).** The ordinary memo saved 74% of recorded model calls on serial repeats after local cache reset. It added 89 calls on warm bursts. The separate reader added 26 there. Keep the current CPU limit and leave the memo off pending reliability work. The gate remains failed.

**15 December 2026 · [Offline comparison at equal CPU capacity](../experiments/memo-redesign/value/direct/capacity/README.md).** The existing engine measured 123.111 ms pooled lookup p95 on two CPUs. The separate reader measured 18.005 ms, or 29.814 ms including worker checks. One split run exceeded 30 ms including those checks. Write faults persisted. The live gate remains failed.

**15 December 2026 · [Offline CPU crossover](../experiments/memo-redesign/value/direct/affinity/README.md).** Giving the reader another logical CPU brought busy lookup p95 to 13.773 and 15.800 ms. Including worker checks gave 21.700 and 20.432 ms. Write faults persisted. The memo remains off and the live gate is unchanged.

**15 December 2026 · [Direct reader experiment](../experiments/memo-redesign/value/direct/README.md).** Both offline readers served 48 of 48 selected busy repeats without model calls. Including new questions, lookup p95 was 64.207 ms with exact registration and 45.506 ms with shared scopes. Both exceeded 30 ms. The gate remains failed and the memo stays off.

**15 December 2026 · [Offline database process experiment](../experiments/memo-redesign/value/isolated/README.md).** The isolated adapter preserved the compared answers. With little overlap it took 8.207 ms p95 against 5.181 ms for threads. At six clients it took 95.805 and 102.670 ms in opposite run orders. The gate remains failed. The implementation and cloud environment are unchanged.

**15 December 2026 · Gate failed.** [The pinned model implementation](https://github.com/DevelopmentFinanceObservatory/apis/pull/860) is on v2 with the memo off. [The fourth comparison](#fourth-comparison) measured **115.096 ms p95**, above both 30 and 20 ms. The [serving release check](#serving-release-check) and [rollback drill](#rollback-and-shutdown) passed. [The contention experiment](#why-the-deployed-lookup-missed-its-budget) reproduced the slowdown locally. No promotion to dev.

**14 December 2026 · Merged into v2. Offline replay passed after repair. [Three live comparisons failed](#third-comparison-and-shutdown). Step 1 is stopped with the memo off.** [APIs #806](https://github.com/DevelopmentFinanceObservatory/apis/pull/806) merged at [`ed8ef2682`](https://github.com/DevelopmentFinanceObservatory/apis/commit/ed8ef268232d84dcdf598de039c1d4a58045265d). This commit includes the [rollback fix](https://github.com/DevelopmentFinanceObservatory/apis/pull/807) and [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/pull/808). The memo remains off by default. There is no gate merge into dev or production activation.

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

### Live comparison on 14 December

The first live comparison **failed**. Lookup p95 was **122.844 ms** against a limit below 20 ms. All five instances exceeded it. Keep the setting off. The shorter end-to-end p95 does not override the lookup check.

The protected commit `b05e3e556` passed [push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49298270019) and the [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49298270176). [Deployment attempt 2](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49298270054/attempts/2) passed after provisioning from [Infra #328](https://github.com/DevelopmentFinanceObservatory/infra/pull/328). The temporary database provisioning grant was revoked. Migrations, catalogue verification, warm probes and a queued worker operation passed. Each arm ran four probes and two public resolves before measurement. Only the memo setting changed.

The dev mixer stayed on `dfo-dev-dc-datacommons-service-00329-8gl` at both checks. Graph release `8a40550636415936e5f8fa142a210a3c56c2eec6893ecb5cc96e60614b1fe43b` and origin build `20261214T113017Z-eae7885d` named the same import. The 116 graph parts and 23 origin files matched their hashes. Neither pointer moved. Neither arm recorded a swap on a serving instance. Only one of 30 available dev manifests matched the approved mixer. This static run cannot test invalidation across releases.

Both arms launched the same 1,153 public text requests in order, at most six at once. The historical pattern above preserves repeats and transport, with compressed timing. It cannot establish actual production hit rate or savings. Each revision below has prefix `dfo-v2-apis-`. The UTC windows include a second of padding on each side.

| Measure | Off · 00002-q8p | On · 00003-95z |
| --- | ---: | ---: |
| Window | 15:00:37.093364–15:14:49.837175 | 15:19:16.960637–15:32:04.931254 |
| Routed requests | 1,153 | 1,153 |
| HTTP 200 / 500 | 1,153 / 0 | 1,152 / 1 |
| Streams ending in done | 422 | 421 |
| Application metrics / errors | 1,153 / 1 timeout | 1,152 / 0 |
| Application p95, all / successful (ms) | 11,603 / 11,578 | 10,232 / 10,232 |
| Client p95, all (ms) | 12,536 | 10,502 |
| Reported input / output tokens | 6,792,507 / 224,856 | 6,623,468 / 223,964 |
| Jev input / output tokens | 9,726,692 / 2,016,255 | 9,413,769 / 1,947,263 |
| Uncounted calls | 85 | 77 |

The enabled arm's HTTP 500 had no corresponding application metric. Both arms had 33 buffered HTTP 200 responses outside the client's narrow resolution check. The table uses server outcomes for application errors, including errors after HTTP 200. No application row lacked an input count. Decision token counts were unavailable. Live response equality was not tested.

| Instance | Timed | Hits | Misses | Read faults | Write faults | Backoff | Lookup p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 47 | 11 | 30 | 6 | 4 | 6 | 110.837 |
| B | 228 | 31 | 176 | 21 | 36 | 28 | 120.395 |
| C | 221 | 20 | 180 | 21 | 31 | 28 | 122.844 |
| D | 302 | 39 | 221 | 42 | 22 | 38 | 153.085 |
| E | 233 | 47 | 161 | 25 | 17 | 21 | 106.860 |
| Total | 1,031 | 148 | 768 | 115 | 110 | 121 | 122.844 |

Of 1,031 attempts, 367 took at least 20 ms. Hits had median 28.502 ms and p95 76.016 ms. Misses had median 9.834 ms and p95 79.954 ms. Fault p95 was 584.328 ms. The longest fault took 2,005.854 ms despite the 100 ms timeout. Measure executor wait, database time and event-loop delay separately.

A separate one-CPU job ran 60 synthetic misses per concurrency level through the deployed adapter. P95 was 16.947 ms for one, 24.853 ms for two and 50.739 ms for six. With the same driver, 20 timed synthetic 128 KiB reads had median 42.577 ms in a PostgreSQL array versus 5.404 ms as scalar bytes. At 32 KiB the medians were 13.294 and 4.467 ms. Test ordered scalar rows while preserving a single snapshot, purge fencing and provider checks. These diagnostics do not establish the full cause or a passing repair.

### First shutdown and remaining checks

Revision `00004-tnh` received all traffic with the setting removed. The enabled revision retired. Four probes passed and two resolves logged no memo lookup. The 265 answers and 655 readings each had a seven-day lifetime. The other two rows held model metadata. After drain the operator expired all 922 test rows early and removed the two finished test operations. The deployed age-operations job ran with the memo off. An independent count found zero memo rows, operations and export claims. This tests early expiry, not a seven-day wait.

All six schedules are paused. Both minimums are zero. At 15:54 UTC Cloud Monitoring showed zero active and idle instances for both services. The five dev mixer grants were removed, the two temporary provider versions disabled and the four temporary jobs deleted. Cloud SQL reported STOPPED with activation policy NEVER. Keep both read-only and drain variable files on API plans. A normal platform apply can restart SQL. The local workload and copied publications were removed.

Jorge owns disposal. Protected storage still incurs charges. Two successful automated backups were visible on 14 December. Retention is seven backups by count and seven days of transaction logs. Do not assign a calendar deletion date to a backup while SQL is stopped. Catalogue buckets have seven-day soft deletion, pinned artefacts 90 days and working artefacts none. Dedicated and default logging retention is 14 and 30 days respectively. Provider traces, query result expiry and final billed spend have not been independently reconciled.

[Repair #824](https://github.com/DevelopmentFinanceObservatory/apis/pull/824) returns ordered scalar payloads. At `0a5b28600`, 70 focused tests passed including live local PostgreSQL. Alternating the old and new adapters for 40 timed reads each on PostgreSQL 16 reduced the median for a synthetic 128 KiB payload from 19.040 to 2.066 ms. Empty lookups measured 0.998 and 1.020 ms. The second comparison below measures the deployed change.

In 60 local synthetic 128 KiB reads at six concurrent requests, p95 fell from 109.42 to 7.51 ms and timeouts from 11 to zero. With three hits submitted before three misses per batch, p95 across 60 misses fell from 56.68 to 5.40 ms. Pure miss p95 was 4.06 and 4.27 ms. This shows how large hits can delay unrelated reads. In the live enabled run Cloud SQL CPU averaged 8.53% across the 13 minute samples ending 15:20–15:32 UTC and peaked at 9.10%. The local test does not include Cloud SQL latency, application work or writes.

The first comparison called for a second paired run with the same threshold, including faults. A controlled same-content and changed-content drill still needs compatible approved releases on a surviving instance. The setting rollback does not cover the separate reviewed push through the deployment workflow. Retain the migrations and guard checks, and run both bank comparisons. The owner deferred the dev merge. Recheck v1 against the proposed merge tree with all settings off when that decision changes. Production activation requires separate approval.

## Second live comparison and stop on 14 December

[APIs #824](https://github.com/DevelopmentFinanceObservatory/apis/pull/824) merged into v2 at [`8b49a9285`](https://github.com/DevelopmentFinanceObservatory/apis/commit/8b49a9285714af868f9b832ea7cd1003aed5dd4e). Its tree matched the reviewed head. [PR CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49328854250), [push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49331445502), [migrations](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49331445578), [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49331445632) and [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49331445570) passed. The API, worker and maintenance job used that commit.

**Stop under section 8 of [08](../08-implementation.md).** Lookup p95 exceeded the 20 ms limit twice. The second result was 209.982 ms. Leave the memo off. No gate tag, dev merge, production activation or further gate attempt. The owner needs to re-scope the work before it continues.

### Evidence

The Step 0 archive passed `python -m search.eval.bank_cli replay` with 645 matching answers and zero degraded results per run. With the memo off the seed was 0. With it on the seed was 987654 and 348 warm hits were verified. Both dev `3abe1edd0` and preview tree `079b7ed75a7239bf5e4d85413e0808899958ba50` passed the same off check under their frozen lockfiles. The preview came from `git merge-tree --write-tree` and did not update either branch. Repeat this proof if the proposed tree changes.

The exact workload checksum above matched after reconstruction. Each arm ran with six requests in flight at most, the same order and the same two public preflight requests after four probes. Both preflight lookups on the enabled revision timed out. The published pointers and dev mixer were unchanged. There were no serving-instance swaps during measurement. Both arms sent 731 JSON and 422 streaming requests. All HTTP statuses were 200 and all streams ended in done. As before, 33 buffered replies in each arm fell outside the narrow client resolution check. The measurements below use the application outcome rules in `scripts/step_one_weekly.sql` and UTC windows padded one second at each end.

| Measure | Off · 00007-z2d | On · 00008-p84 |
| --- | ---: | ---: |
| Window | 16:38:05.258861–16:51:46.778733 | 16:55:18.882004–17:09:34.672874 |
| Routed / recorded | 1,153 / 1,153 | 1,153 / 1,153 |
| Application errors | 1 timeout | 0 |
| Application p95, all / successful (ms) | 11,427 / 11,412 | 11,216 / 11,216 |
| Client p95, all (ms) | 11,864 | 11,610 |
| Reported input / output tokens | 6,980,308 / 229,703 | 7,264,594 / 243,178 |
| Jev input / output tokens | 9,907,081 / 2,049,744 | 10,166,456 / 2,103,571 |
| Uncounted calls | 88 | 106 |

No application row lacked an input count. Decision token counts were unavailable. Reported token use increased. This paired sample establishes neither total spend nor the original production hit rate.

| Instance | Timed | Hits | Misses | Read faults | Write faults | Backoff | Lookup p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 254 | 17 | 177 | 60 | 44 | 41 | 206.699 |
| B | 213 | 32 | 147 | 34 | 11 | 23 | 195.076 |
| C | 115 | 2 | 90 | 23 | 18 | 18 | 667.370 |
| D | 44 | 6 | 34 | 4 | 2 | 6 | 101.567 |
| E | 57 | 3 | 38 | 16 | 9 | 18 | 405.323 |
| F | 221 | 20 | 170 | 31 | 17 | 25 | 128.161 |
| G | 91 | 2 | 65 | 24 | 13 | 27 | 275.656 |
| Total | 995 | 82 | 721 | 192 | 114 | 158 | 209.982 |

Seven process IDs served requests across the window, including autoscaling starts. Of 995 attempts, 398 took at least 20 ms. Hit median fell from 28.502 to 12.235 ms. Hit p95 was 54.479 ms and miss p95 was 85.626 ms. Every read fault took at least 100 ms. Fault p95 was 708.838 ms. The SQL CPU samples from 16:56 through 17:09 peaked at 8.37%. The existing logs do not distinguish executor wait, database connection time, query time and event-loop delay. The comparison does not isolate a cause.

### Release and rollback coverage

All 18 local release-view and key checks passed. In v2 job `dfo-v2-step1-swaps-fgkb5`, the rehearsal image for this commit loaded four fixture publications using one ReleaseService and one memo in one process. It reused the answer and extraction on equivalent republication, missed on a changed origin view, then missed on a changed mixer token with identical views. All three swaps passed. This used fixture storage inside the job. The serving API and Cloud SQL still lack a controlled live release transition. Dev publications were left untouched.

The flag rollback sent all traffic to `00009-87m` and retired the enabled revision. Four probes and two public resolves passed with no memo reads. A reviewed rollback push through `deploy.yml` remains outstanding. The 236 answers and 595 readings had seven-day lifetimes. Two model metadata rows brought the count to 833. Early expiry followed by the deployed age-operations job cleared them all. The operator cancelled an unclaimed startup sweep after checking its timestamps and empty task queue. The counts then showed zero memo rows, operations and claims.

A second count after the shutdown revisions started still showed zero memo rows, operations and claims. All six schedules were paused, both service minimums were set to zero, all five temporary mixer grants were removed and both v2 provider versions were disabled. The operator deleted the temporary jobs, local workload, request records and used plans. Cloud SQL reported STOPPED with activation policy NEVER. Protected storage and two backups remain with Jorge for disposal. The retention and cost qualifications above still apply.

Cloud Monitoring showed zero active and zero idle instances on the worker at 17:25 UTC and the API at 17:31 UTC.

## Local diagnosis after the second stop

[APIs #825](https://github.com/DevelopmentFinanceObservatory/apis/pull/825) targets v2. The gate remains stopped. No cloud services were restarted for this investigation.

The pool treats a socket timeout as a broken connection. The adapter raised the same exception inside the transaction when its own deadline expired or a purge held the lock. A successful rollback therefore discarded a healthy connection. In a local PostgreSQL test with 140 ms added to every new connection, the base opened four connections and timed out four times. The patch opened one connection, timed out once and returned three hits under 3 ms each. Both versions returned four hits with a 60 ms delay.

Cloud SQL recorded 59 new Datasets connections in 13 minutes with the memo off and 344 in 14 minutes with it on. These counts include other clients. Reconstructing request overlap from the second run's completion times and durations gives 10 faults in 354 timed lookups with no other resolve apparent on the process, and 87 in 136 with at least three others. The logs cannot attribute individual faults to a particular cause.

The local comparison used the first 120 raw text cases from the recorded bank, a fresh PostgreSQL database per run, two warm connections and offline mode with backoff suppressed. The adapter retained its 100 ms timeout. Each row represents one diagnostic run. These cold answer lookups test contention and carry no evidence of real traffic hit rates.

| Code | Concurrent requests | Connections used | Answer lookup p95 (ms) | Read faults on answers |
| --- | ---: | ---: | ---: | ---: |
| v2 at `8b49a9285` | 6 | 14 | 95.71 | 4 |
| #825 at `9b9b8f92b` | 6 | 2 | 77.63 | 2 |
| #825 at `9b9b8f92b` | 1 | 2 | 1.42 | 0 |

Across answers and extractions with six requests on #825, 74 of 346 reads took at least 20 ms. In 37 of those the database worker had finished within 20 ms. The caller was still waiting for the event loop. Stack samples during these waits showed synchronous work in shape ranking, bind menu availability and shape event construction.

A local experiment moved the calls to `_read_offer` in pruning and `_read_bind_menu` in binding to worker threads. At six concurrent requests answer lookup p95 was 29.93 ms with one fault. The p95 delay between worker completion and caller resumption across completed reads fell from 81.58 to 18.65 ms. This still misses the target. The experiment checked HTTP status and timings only. It was absent from the first revision of #825. Before adopting any such change, isolate pure index reads from request state mutations, bound the parallel work and verify cancellation, release pinning and answer parity.

Publication has a separate timing issue on both revisions. A controlled test delayed the model observation and answer insert. Publication returned after 102 ms and the worker started the answer commit at 145 ms. A single absolute publication deadline would let workers reject expired writes before commit. A commit already in progress can still succeed after a caller times out.

## Local repair after the stop

Jorge initially authorised one further isolated comparison once six concurrent local requests measure below 20 ms p95 and the full recorded bank agrees with the memo off and on. The total limit remains USD 300. Shut down by 18 December 2026 at 18:00 Paris time. Coordinate the deployment window with Step 2. There is no approval to merge v2 into dev.

[APIs #825](https://github.com/DevelopmentFinanceObservatory/apis/pull/825) at `800373a42` incorporates the v2 sync through `0b3ecbcf4`. CPU-heavy catalogue reads run in workers when the memo shares the event loop. The caller applies region changes after successful reads. Observation and writes share a publication deadline checked again before commit. Expiry during local preparation skips storage without disabling healthy lookups. A commit already sent can still complete after timeout.

The focused suite passed 1,432 tests, including disposable PostgreSQL. All 72 import contracts held. A local replay using uvloop and the pg8000 DB-API driver ran the first 120 recorded text requests at concurrency six against a fresh database with two warm connections. All 120 returned HTTP 200. Answer lookups were all misses with 2.84 ms median and 20.41 ms p95. Four publications reported faults. This misses the target.

A separate prepared statement experiment measured 19.38 ms p95 over 120 requests and 42.48 ms over 240. The longer experiment recorded four lookup faults and twelve publication faults. The PR excludes that experiment.

## Third comparison decision

On 14 December Jorge approved the simpler implementation for one more live comparison after recorded parity, superseding the local latency prerequisite above. Require **p95 below 30 ms on v2** and report the original 20 ms threshold too. Include timed faults. The budget and shutdown are unchanged. Step 2 reserved USD 15 within the USD 300 total and returned the environment stopped.

[APIs #825](https://github.com/DevelopmentFinanceObservatory/apis/pull/825) at `bf34d25cd` includes the Step 2 packages through `21946a756`. Both 645-case runs matched with zero degradation and 348 verified warm hits. The expanded suite passed 3,965 tests with one empty parameter set skipped. Standard DB-API commits replace the driver-specific path. A cancellation before the commit call rolls back. The driver can complete a commit already in progress after expiry. An uncertain reply discards the connection without retrying. No new row cache, prepared statement, SQL batching or garbage collector tuning ships.

The first 240 recorded text requests at concurrency six returned HTTP 200 on disposable PostgreSQL. There were 237 misses, one hit, two lookup faults and 13 write faults. Median lookup was 3.96 ms and p95 was 42.54 ms. This misses both thresholds locally. A variant with a shared request dictionary of catalogue row wrappers reached 27.89 ms but retained mutable worker state and still saw 13 publication faults. The owner prioritised design simplicity. The local workload compresses model calls into recorded replies. Only the live comparison can establish v2 latency.

## Third comparison and shutdown

**14 December 2026. Failed at 127.266 ms p95 against both 30 ms and 20 ms.** The setting is off. No further comparison is authorised. No promotion to dev.

[#825](https://github.com/DevelopmentFinanceObservatory/apis/pull/825) merged into v2 at [00a155db3](https://github.com/DevelopmentFinanceObservatory/apis/commit/00a155db3c0b20c4fd458c08d8312581637846f8). Its tree matched the recorded parity run on `bf34d25cd`. [Push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49368625914) passed. The first [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49368625745) stopped at graph verification. The builder hashes the whole coverage index file, where the only change was adding the read method `has_series`. Both source hashes were reproduced. The declarations matched. The v2 graph job held the original snapshot at `8a4055063641` for the second deployment attempt, which passed. The image opened the existing snapshot under the documented hold. A fresh publication from the changed builder remains unverified. A future deployment needs a compatible publication or another explicit hold decision.

The 7–13 December pattern matched the prior checksum. Each arm ran six concurrent clients with 1,153 requests in order, 422 streams and 589 distinct public substitute questions. This measures the replay pattern only. The mixer stayed on `00329-8gl` and the origin pointer digest stayed at `8c043e03e37b`. Both arms passed four probes. The enabled arm saw one content key. No swap was observed in the window, which cannot establish daily churn.

| UTC window | Revision | Processes | Server wall p95 | Gemini input / output tokens | Jev input / output tokens | Uncounted calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19:41:28–19:54:19 | 00013-htb, off | 5 | 10,671 ms | 6,821,473 / 225,926 | 9,726,238 / 2,017,611 | 73 |
| 19:56:39–20:12:05 | 00014-4js, on | 7 | 12,895 ms | 7,314,188 / 244,506 | 10,045,989 / 2,075,503 | 86 |

All streams completed. The server recorded no request errors. In both arms the same 33 buffered requests returned HTTP 200 without the client's expected resolution kind. The client retained counts and positions for comparison and no bodies. Decision token counts were unavailable. Reported usage increased and cannot establish exact spend.

Of 1,070 timed lookups, 90 hit, 858 missed and 122 faulted. Another 83 skipped during backoff. All seven processes had hits. Median was 11.71 ms. The exact nearest-rank p95 agreed with the weekly query. Of 322 attempts at or above 20 ms, 250 reached 30 ms, including 128 completed reads and all 122 faults. Hit p95 was 82.775 ms, miss p95 71.963 ms and fault p95 576.548 ms. There were 49 publication faults. P95 fell from 209.982 ms in the second comparison, but even successful reads missed the target.

At request start, 2 of 468 requests with no other active resolve on the same process faulted. With at least three others active, 71 of 184 faulted. With only one other active, lookup p95 was 121.007 ms, versus 21.595 ms with none. Overlap is inferred from wall times. It does not isolate database latency, worker queueing or event-loop delay. The next design decision should address contention before another paid comparison.

All traffic moved to disabled revision `00015-dqh`. The enabled revision retired. Four probes and two public resolves passed without memo reads. Before early expiry, 327 answers and 854 readings had the correct seven-day lifetimes. Two model records brought the total to 1,183. The deployed maintenance job removed all 1,183 and a fresh count showed zero active operations and claims. One completed operation remained. The temporary count job, sample, per-request records and saved plans were removed. The original graph pointer was restored without a hold. No alternate publication was activated.

All five temporary mixer permissions were removed. Six schedules were paused, both minimums returned to zero, the queue was empty and both provider versions were disabled. SQL reported STOPPED with activation policy NEVER and deletion protection on at 20:19 UTC. The restart window from 19:11 UTC used about USD 2.83 of standing allowance before ancillary costs. The billing export still ended at 13:00 UTC. Retained storage, backups, logs and final disposal remain subject to the original owner and deadline.

The controlled serving swap and the code rollback through the deploy workflow remain open. [Rollback PR #827](https://github.com/DevelopmentFinanceObservatory/apis/pull/827) restores exactly the pre-#825 source tree and must be reassessed if v2 moves. It has not been merged.

At 20:34 UTC on 14 December, Cloud Monitoring showed zero active and idle instances for both the API and worker. Jorge stopped the work after cleanup, leaving #825 merged and #827 unmerged pending [redesign](../experiments/memo-redesign/README.md). The proposal does not reopen the gate.

## Pinned models, offline only

On 15 December 2026 the owner confirmed that DFO pins the models. The engine can use those pins for reuse without discovering revisions from replies. [APIs #860](https://github.com/DevelopmentFinanceObservatory/apis/pull/860) removes that shared state and the PostgreSQL model-row locks. An injected client needs to declare its model. A separate parser override, missing client pin or explicit floating alias bypasses answer reuse with the memo enabled. Mixed deployments have separate keys. Existing rows expire under the original cleanup job. No schema change or separate reader is needed.

The [earlier synthetic revision race](../experiments/memo-redesign/integrated-reader.md) is outside the revised contract. It no longer rules out a separate reader. We kept the engine path to avoid duplicating release validation and response handling while the additional process has no demonstrated net benefit.

A local diagnostic compared `4c5f5f9ab` with `2698c7249` before the final guard for clients without a declared pin. Each pass used a fresh process, the first 120 raw-text cases of the recorded bank, six concurrent clients, 50 ms delay per recorded sample and an empty memo on local PostgreSQL 16. The replay used the bank's fixed inputs and two warm connections over a Unix socket. The production 100 ms memo budget and backoff applied. Both passes returned 120 HTTP 200 responses with matching bank answers, made 741 recorded sample calls and had 117 misses, three lookup faults and no skips. P95 includes the faults.

| Tree | Lookup p95 | At least 20 ms | At least 30 ms | Write faults | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 40.762 ms | 15 | 11 | 6 | 39.932 s |
| Pinned models | 29.322 ms | 12 | 6 | 3 | 42.027 s |

The pinned pass missed the original 20 ms target and came under 30 ms by one observation. Elapsed time increased. These were single local runs with other tests running. The recorded provider supplied no live revisions in either arm. Cold misses cannot measure the benefit of shared hits. This is insufficient evidence of an improvement in user latency or cost. No paid comparison, release transition, rollback deployment or promotion followed.

At [the draft head](https://github.com/DevelopmentFinanceObservatory/apis/commit/e97a2252291cfb9cd1b9980a5ce56042ea37aad6), `python -m search.eval.bank_cli replay` matched all 645 recorded cases with the memo off and on, with zero degraded answers. The enabled run verified 348 warm hits. The focused cache, client, parser and PostgreSQL suite passed 992 tests with 19 skips for refusals that cannot be stored. Ruff, ty and all 72 import contracts passed. The disposable local database was removed.

## Fourth comparison preparation

15 December 2026. Jorge approved one full isolated v2 gate under the existing USD 300 total and the 18 December 17:00 UTC shutdown. No promotion to dev. Keep the 7–13 December UTC public substitution pattern for comparison. Its 1,153 text requests, 589 distinct public cases and 422 streams reproduced the prior checksum. Of 2,133 requests, 727 parsed requests and 253 dataset resubmissions were excluded. A substitute replay cannot determine the original hit rate. Use six clients, retain timed faults and report untimed backoffs. Report both the 30 ms and 20 ms thresholds.

[APIs #860](https://github.com/DevelopmentFinanceObservatory/apis/pull/860) at [5d4a8ebdd](https://github.com/DevelopmentFinanceObservatory/apis/commit/5d4a8ebdd3743b834802bf8334506f96730ae2a3) matched all 645 recorded cases with the memo off and on. Both runs had zero degraded answers. The enabled run verified 348 warm hits. The final focused run passed 219 tests. Two tests exceeded their database deadline on the ephemeral migration runner. The [unchanged job](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49511285473/attempts/2) passed on rerun. Three local runs passed all 13 PostgreSQL memo checks each.

The [collection and timeout investigation](../experiments/memo-redesign/value/pauses.md) removed a redundant decoded manifest from the diagnostic harness. The collector, timeouts and catalogue caches are unchanged in the service. An observed purge invalidates parked callers. When a probe confirms the same purge counter, a waiting caller can still share the leader's answer. Injected binders keep their declared model.

The SQL restart began at 09:48:28 UTC. The builder sources match the third comparison and the mixer, origin and graph remained on the previously checked inputs. The temporary v2 hold used the original graph snapshot. A fresh publication from this builder remains unverified.

## Fourth comparison

**Failed on lookup latency.** [The protected build](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49513368130) deployed `b674634f0`. Revisions `00019-q22` and `00020-bfj` used the same image digest, one CPU, 4 GiB, concurrency limit 160, mixer revision, graph and origin. Each arm ran six clients against five serving instances. The baseline ran from 10:18:59 to 10:32:09 UTC and the enabled arm from 10:35:47 to 10:47:28 UTC. Removing one duplicated baseline log insert left 1,153 distinct traces per arm. The same 33 buffered positions in each arm returned a kind other than resolution. All 422 streams per arm completed. The server flagged one timeout with the memo enabled, despite an HTTP 200 response.

| Measure | Off | On |
| --- | ---: | ---: |
| Server p95, all requests | 10,509 ms | 9,308 ms |
| Server p95, successful requests | 10,509 ms | 9,111 ms |
| Client p95, all requests | 11,224 ms | 9,895 ms |
| Errors including timeouts | 0 | 1 |
| Gemini input / output tokens | 6,878,187 / 226,816 | 6,790,421 / 227,623 |
| Jev input / output tokens | 9,560,455 / 1,974,805 | 9,400,236 / 1,945,344 |
| Calls without usage counts | 76 | 87 |

All five instances recorded hits. There were 129 hits, 821 misses, 89 timed faults and 114 untimed backoffs. There were 76 write faults. One content key served the sample with no release flips. The exact nearest-rank p95 of 1,039 timed attempts was **115.096 ms**. Of these attempts, 231 took at least 20 ms and 190 took at least 30 ms, including 101 completed lookups. Even the hit-only p95 was 52.694 ms. A single sequential comparison with incomplete usage counts cannot establish a cost or latency improvement.

We estimated overlap by subtracting logged wall time from completion time and counting earlier resolves still open on that instance. With zero, one and two earlier requests, the approximate p95 was 16.394, 93.852 and 137.371 ms respectively (422, 330 and 155 timed attempts). This associates slow reads with overlap. It cannot separate event loop stalls, pool waits, garbage collection and database time. A 100 ms timeout sometimes returned much later, up to 833.128 ms.

### Serving release check

After the sample, a public control hit on the original release `8a4055063641`. Reformatting declarations changed the release to `30e73fa36bd4` and kept content `5cc6a4374aa1`. The control hit after the swap. Changing an entity alias moved the serving process to `f80592988b3e` with content `19acf6928501`. The first observed lookup there missed and the repeat hit. Restoring the original release restored the original hit. We judged each request by its bound release because the process continued serving its old snapshot during reload. The mixer stayed fixed throughout. A separate local fixture also missed on a mixer-only change.

### Why the deployed lookup missed its budget

Query Insights reports cumulative server-side histograms. Between 10:36:44 and 10:47:44 UTC, 2,542 memo reads including extraction reads averaged 0.101 ms. Of those, 2,421 took under 0.256 ms and all fell below 4.096 ms. The shared lock statement averaged 0.027 ms over 3,890 executions. Database CPU averaged about 6% and peaked below 8% in the one-minute samples around the run. These figures exclude network travel, transaction setup and commit, Python scheduling and waits for a connection. They do not support blaming SQL execution for the long tail.

To check whether several instances slowed down together, we excluded requests on instances under two minutes old. In start order, we selected timed lookups that started while another resolve was active on the same instance. Each was paired with the closest unused timed lookup on a different instance with no earlier resolve active. The maximum separation was 500 ms. Among 156 matched pairs, the busy side had 37 lookups at or above 30 ms versus one on the idle side. Their p95s were 119.569 and 12.473 ms. At a two-second tolerance, 261 pairs yielded 125.299 and 14.112 ms. Across all warm timed lookups, 123 of 480 overlapped reads exceeded or equalled 30 ms versus 6 of 394 without overlap. Overlap is estimated at request start. The requests can differ in work and the comparison is observational.

The six-client replay compresses an entire week into minutes. Only 55 of 1,152 timed production text requests overlapped another text request across the whole service in the [original week](../experiments/memo-redesign/value/README.md). In this stress run 722 of 1,153 started with another resolve already active on the same instance. Neither the isolated p95 nor the stress p95 is a production estimate. The gate still fails.

The application starts timing before key generation and awaits the transaction on a two-thread executor. A 100 ms asyncio timeout requires the event loop to run to deliver cancellation. The timer also includes key generation and fault handling. Elapsed times above 100 ms do not imply that PostgreSQL spent that long executing a statement.

Two offline replays of 576 requests each preserved every compared answer. We instrumented the [paired harness](../experiments/memo-redesign/value/probe.py) with the burst worker timestamps, a 5 ms event loop heartbeat and full collection callbacks. Immediately before each read transaction the worker called `time.sleep` with either zero or six milliseconds. This models time away from the interpreter, without modelling a particular network. At one client p95 rose from 2.43 to 9.66 ms. At six it rose from 20.78 to 55.43 ms. In the delayed arm nine of ten reads taking at least 30 ms overlapped a heartbeat gap exceeding 15 ms. Only one overlapped a full collection. None waited ten milliseconds after worker completion to resume. The worker can itself stall during the transaction.

The [thread control](../experiments/memo-redesign/value/contention.py) held the memo implementation, warm local PostgreSQL connection and two absent keys constant. Run it on the [disposable cluster](../experiments/memo-redesign/value/README.md#reproduce) with `PYTHONPATH="$PWD/src" .venv/bin/python "$EXP/contention.py" "$work/.s.PGSQL.56493"`. Each block issued 80 serial lookups. We reversed the order for the second half.

| Competing Python arithmetic | First p95 | Second p95 | Attempts ≥30 ms | Faults |
| --- | ---: | ---: | ---: | ---: |
| None | 0.559 ms | 0.639 ms | 0/160 | 0 |
| Separate process | 0.625 ms | 0.593 ms | 0/160 | 0 |
| Another thread in the same process | 100.887 ms | 103.747 ms | 160/160 | 5 |

A rerun after switching the control process to asynchronous startup and shutdown produced 106.301 and 105.233 ms p95 on competing threads, with 15 faults in 160 attempts. The other four blocks stayed below 1.05 ms p95 with no faults. The exact fault count varies.

In the table above the worker consumed under 0.84 ms of thread CPU at p95 in both competing-thread blocks, while its transaction took 79–85 ms at p95. Python code must reacquire the interpreter lock after blocking socket calls. A competing Python thread can repeatedly delay that handoff. This mechanism reproduced the scale of the failure without model calls, index data, pool competition or a remote database. It does not identify which production functions held the interpreter lock or prove that every deployed fault shared this cause. The process control ran on a multicore laptop. It cannot predict the cost of splitting a one-CPU container.

Before another live run, compare the pinned candidate with a reader isolated from engine CPU work under the same total CPU and memory. Include queueing and handoff in elapsed time, check live scope and purge validity on every hit, and compare both representative arrivals and the six-client stress case. Keep the existing timeout and collector settings. No additional deployment is approved by this result.

### Rollback and shutdown

Terraform removed the setting. Revision `00021-4wj` took 100% of traffic. Four probes and two public resolves passed without memo activity. All 350 answers and 915 readings had seven-day lifetimes. No model rows existed. After expiring only the replay interval, the maintenance job removed all 1,265 rows. One completed operation remained with no active operations or claims.

[Rollback #864](https://github.com/DevelopmentFinanceObservatory/apis/pull/864) at `6b08c8a93` matched the pre-#860 tree `4c5f5f9ab` exactly, retaining #825, the intervening v2 work and the migration ledger. [Deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49523798419) served API `00022-5df` and worker `00014-brp` with the memo off. All four probes passed. #827 remained unmerged.

[Restore #866](https://github.com/DevelopmentFinanceObservatory/apis/pull/866) at `5820a8ea0` matched the tested #860 tree exactly. Both legs rebuilt images from source.

[The restored deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49528198624) served API `00023-tv2` and worker `00015-zl4`. Both legs passed protected CI, migrations, fixture rehearsal and deployment. The restored images took 100% of traffic and the four probes passed. A final count showed no memo rows, active operations or export claims. The temporary count job was removed. The two test manifests and two parts were removed by generation after checking the original was the only other manifest and referenced neither test part. The bucket retains soft-deleted objects for seven days.

The original release pointer had no hold after cleanup. All five temporary dev mixer grants were removed, all six schedules paused and the queue was empty. Both service minimums were zero. Both v2 provider versions were disabled. At 11:45 UTC SQL reported STOPPED with activation policy NEVER and deletion protection enabled. From 09:48:28 UTC this window used about USD 4.87 of standing allowance at USD 2.50 per hour. This excludes ancillary usage. Actual shared billing was unavailable. Jorge retains responsibility for disposal, backups and log expiry under the [approved limits](#run-limits-and-inputs).

## Fifth comparison

On 15 December 2026 the owner approved an isolated run at current capacity and asked to judge the benefit even if lookup p95 exceeded 30 ms under load. We treated both lookup limits as diagnostics. To recommend enabling the memo we required parity and no increase in server errors, successful-answer p95 or reported provider work. **Successful-answer p95 regressed by 5.7%.** Keep the one-process implementation disabled. Review this result before attempting another gate. No consumer changed.

[APIs #880](https://github.com/DevelopmentFinanceObservatory/apis/pull/880) merged as [a8972a3cf](https://github.com/DevelopmentFinanceObservatory/apis/commit/a8972a3cf08bb84214d16ffa16c505ad47359a16) with the reviewed tree. It groups publications in one transaction and lets reads validate purge state after a failed write. The [one-CPU experiment](../experiments/memo-redesign/value/direct/gain/reliability/README.md) found fewer repeated calls after this change but more first-pass write faults under load. Both bank runs matched 645 cases with zero degraded answers. The enabled run verified 348 warm hits. All 250 focused tests and 15 PostgreSQL integration tests passed. [CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49572977275), [migrations](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49572977205), [fixture rehearsal](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49572977398) and [deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49572978564) passed.

### Replay and result

The [fourth comparison inputs](#fourth-comparison-preparation) reproduced the same checksum. This preserves order, repetition and transport for 1,153 text requests from 7–13 December UTC. Substituting 589 public questions cannot establish the historical hit rate. Six clients ran against five instances per arm, each with one CPU and 4 GiB. Only the memo setting changed. The graph stayed on `8a4055063641`, origin on `20261214T113017Z-eae7885d` and mixer on `00329-8gl`. Neither window logged a release flip. Each arm had 1,153 distinct traces, 422 completed streams and the same 33 buffered positions with a response kind other than resolution. The server recorded no unanswered requests, problems or timeouts.

| Measure | Off · 00026-xcr | On · 00027-6rv |
| --- | ---: | ---: |
| Window UTC | 16:09:14–16:21:31 | 16:23:37–16:35:28 |
| Mean server time | 3,648 ms | 3,528 ms |
| Successful server p95, nearest rank | 10,040 ms | 10,614 ms |
| Client p95, all requests | 10,365 ms | 10,971 ms |
| Errors | 0 | 0 |
| Gemini input / output tokens | 6,763,838 / 224,569 | 6,167,831 / 209,848 |
| Jev input / output tokens | 9,443,764 / 1,954,665 | 8,829,776 / 1,828,785 |
| Calls missing usage | 88 | 81 |

The reported token sum fell 7.3%. Missing usage and different prices preclude a billing estimate. All five instances reused answers. In instance order the hit/miss counts were 50/158, 58/227, 52/199, 1/36 and 34/199. In total 195 hits, 819 misses, 91 timed faults and 48 untimed backoffs covered all requests. There were 52 write faults. Of 1,105 timed lookups, 224 reached 20 ms and 178 reached 30 ms. Exact p95 was **113.527 ms**.

Hits had a server p95 of 105 ms against 9,429 ms for misses, 17,346 ms for faults and 23,535 ms for backoffs. The slowest groups include requests where the engine was already busy. The comparison ran off first and on second with live providers. It cannot separate provider variation, scaling and contention from memo overhead. The measured regression is sufficient to withhold activation.

### Fifth rollback and shutdown

Removing the setting routed 100% to `00028-grh`. All four probes and two control resolves passed with no memo activity. The [release change](#serving-release-check) and [code rollback and restoration](#rollback-and-shutdown) were exercised on the preceding implementation. This run repeated the setting rollback only. It held the graph fixed and did not verify a fresh publication or a code revert of #880.

The database started with no memo rows. All 321 answers and 863 readings had the seven-day lifetime. After expiring just these rows, age-operations removed all 1,184. One completed operation remained with no active operations or claims. The temporary job, local workload, request records and saved plans were removed. The original graph pointer has no hold. The five temporary mixer permissions are gone. All six schedules are paused, the queue is empty, both service minimums are zero and both provider versions are disabled. The drained API revision `00029-ts5` has the memo off.

SQL reported STOPPED with activation policy NEVER and deletion protection enabled. The 14:56:45–16:41:08 UTC window used about USD 4.35 of standing allowance at USD 2.50 per hour. This excludes ancillary usage and model calls. Shared billing remains unreconciled. SQL retains seven backups by count. The [run limits and disposal responsibilities](#run-limits-and-inputs) remain in effect.
