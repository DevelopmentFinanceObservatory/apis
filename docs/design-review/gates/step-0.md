# Step 0 · Measure v1 and stabilise the eval gate

Claimed by Jorge Rivera with Codex on 13 December 2026. Work starts from
`apis` dev `426aaf5a` against design `cb46eafd`. Status **merged into dev, offline replay passed, v2 gate pending**.

## Brief

Ship request timings and a weekly query first. Use endpoint p90s to set
at most one hedge per Graph read within its deadline. Warm new instances before
readiness and send `accepted` before upstream work. Keep each change off
by default. Record eligible eval cases through the app and replay offline
on every pull request. Read the nightly trend separately. Measure journeys,
builds, pinned bytes and memo reuse. Run the identity pilot on a snapshot.

After the Search move, rehearse one question through one version to one
chart on v2 with isolated fixtures and today's ids. Record the deployment,
consumer revisions and timings here. Persist no new id.

## Checks and back-out

- Compare daily reads over 2 s and 25 s and require no increase in degraded
  answers. Check for zero schema-building 503s and report the fraction of
  requests served under 60 s of instance age.
- Verify unknown events in the website and both SDKs before enabling the
  stream change. Measure first event against 300 ms.
- Require identical neutral answers and zero bank misses offline. Compare
  nightly pass rates with the preceding 14 runs, allowing a two percentage
  point drop. Flag three consecutive failures after 12 passes in 14.
  Report known failures separately. Reset history on schedule or corpus changes.
- Disable the individual settings and return to the previous revision and
  probe. Keep the prior bank. Stop on a second gate failure or an unplanned
  caller and review scope with the owner.

## Implementation against dev

Both pull requests merged into dev. Both offline replays passed.
[apis #804](https://github.com/DevelopmentFinanceObservatory/apis/pull/804)
merged as [`fef777685`](https://github.com/DevelopmentFinanceObservatory/apis/commit/fef777685fdc2133012c299ebc44b127569621e4) and [infra #321](https://github.com/DevelopmentFinanceObservatory/infra/pull/321)
merged as `97fac867e`. Neither requires a database migration.
The [dev Terraform apply](https://github.com/DevelopmentFinanceObservatory/infra/actions/runs/49164205697) passed. Follow `docs/step-zero.md` and
`docs/eval-bank.md` in the API checkout.

1. `DFO_REQUEST_METRICS` records a completion line after the last ASGI
   frame. It includes instance age, cache outcome, stream milestones,
   upstream timings, and worker phases. Read the weekly query in
   `scripts/step_zero_weekly.sql` before setting p90s. It counts omissions
   past 1,000 reads and estimates memo savings from repeated wording.
   A six-day follow-up of file redirects measures early demand.
2. `DFO_GRAPH_BOUND_READS` gives interactive Search reads 2.5 seconds after
   admission when the caller provides no deadline. Explicit deadlines
   stand. The request deadline limits both cases, including queue time.
   `DFO_GRAPH_HEDGE_P90_MS` supplies measured delays per endpoint and
   origin. The losing request can finish in flight. Optional
   cuts prevent caching without warning. Required cuts can return 503 or a
   stream error, so compare refusals as well as degraded answers.
3. Enable `graph_publish_documents` in infra first. Both jobs prepare
   documents before moving either pointer. Backfill the existing pair with
   `python -m dfo_apis.graph.doors.release_documents --current`.
   `warm_before_ready` keeps CPU allocated and gates startup on the HTTP
   probe. Instances that miss both changes refresh the catalogue first.
   Set retention for the separate document prefix before rollout.
4. `SEARCH_STREAM_ACCEPTED` sends the first frame after validation and
   before generation refresh. Static review found that website dev
   `1a1aab34` forwards and ignores unknown events. The Python and TypeScript
   answer clients on SDK main `286e347` request buffered answers. Exercise
   all three against the deployment before switching it on.
5. The bank saves model replies, upstream responses, the skills snapshot,
   rate versions, and both staged inputs. Replay blocks network access and
   checks the full neutral answer. The CI shard needs an approved bank URL
   and digest. The repository is public. The recording stays private.
   Nightly CI tracks per-case verdicts across comparable scheduled runs.

## Baselines

Read on 13 December 2026. The production and dev values below come from
separate Cloud Run logs. The graph counts use existing slow-read messages
and rounded elapsed times over 30 days.

| Environment | Reads over 2 s | Reads over 25 s |
| --- | ---: | ---: |
| Production | 4,801 | 343 |
| Dev | 21,276 | 1,253 |

Across 71 production starts, application build median and p95 were
37.432 s and 48.035 s. The graph release took 31.405 s and 39.405 s,
and the catalogue took 18.352 s and 23.275 s. Staging overlaps.
Five release swaps reported a maximum process peak of 4,680,491,008
bytes. That peak spans the process lifetime. Run the sizing sweep before
choosing memory or a second instance.

The production pinned bucket held 990,319,487 bytes. A bucket total cannot
identify live references. Run `scripts/step_zero_pins.sql` on the registry
snapshot. The production held share remains unknown.

For the dev pilot, Codex listed the AI definition store and read each v1
object at the generation listed. The snapshot identifier is the SHA-256
of the ordered JSON list of name, generation, and size
(`3bfa66aab3ce80e909b85c45902e4ea8d268957ec7bad6980360c9cf1b6aa3c4`).
The pilot used the E1 taxonomy and aliases at `cb46eafd`, without rendering
options or row hashes. This sample covers stored definitions. The consumer databases still need
a separate count of references.

| Result | Definitions |
| --- | ---: |
| Publishable with a single source | 2,054 |
| Held without a family | 338 |
| Held for placement | 427 |
| Held for two unverified merges | 4 |

Overall, 769 of 2,823 were held (27.24%). All 427 placement cases reproduced
their v1 id. Round trips and append-only growth checks found no id drift
among candidates tested. The pilot wrote no ids to any store.

The latest scheduled dev eval passed 83.88% with zero unscored cases.
Of the 15 records read, eight earlier runs shared the current corpus.
The 14-run comparison remains pending.

## Recording and checks

The dev recording ran four queries at a time from 17:28 to 18:07 UTC.
It used the rebuilt graph release
`4dcb3e917e70ff659a37e00d544cb1f6e4086fb9acef3613d10849ccf57aa5f8`
and origin catalogue `20261213T011515Z-c2ee1dd5`. It covered 645 of
671 cases, including 564 raw queries, 71 parsed requests, and 10 dataset
resubmissions. There were 644 HTTP 200 answers and one expected HTTP 501
refusal for XDR. No answer reported a degraded leg. These are response
counts. The nightly run scores correctness separately.

After upstream errors the recorder reused successful requests, prioritised
unfinished cases, and allowed 240 seconds for slow Gemini calls. The original private
archive contained 3,336 model entries, 6,811 HTTP responses, four rate
versions, and the skills index. Its SHA-256 is
`d46175711a93ce18bdd69dd70cbb40ed17060d6dcbff943f230675cee0784649`.
**Keep this archive out of CI.** It is incomplete.

Credential-free replay with hash seeds 0 and 987654 stopped on the same
missing second extraction sample for `dq-crs-067`. Both runs reported 76
completed cases before the miss. A check of the checkpoint keys found 20
extraction prompts with only the first seed recorded. The request holder
can cancel an outstanding second call when it closes. The missing sample
guard correctly rejected the recording. No test, case, or fixture changed.

The last full local suite reported 59,234 passed, 231 skipped, 11 expected
failures, and one timeout on the stalled UN shape read in
`tests/engine/test_pool_election.py`. Both variants passed in isolation.
The earlier focused run passed 267 tests. Ruff, formatting, ty, 38 import
contracts, actionlint, the BigQuery dry run, and Terraform validation for
dev and production passed.

## Follow-up review

The two reviews raised 16 findings covering 13 distinct failure modes.
The table uses the finding numbers from each review. All settings remain
off by default. These checks cover the failure paths locally. Actual
contention, cold-start frequency, alert rates and latency under load
still need measurement.

| Infra #321 | APIs #804 | Assessment and change |
| --- | --- | --- |
| 1 | 1 | A changed or unknown mixer revision blocked replacement instances. The deployed API skips stale documents and warms in the background. The warm deployment can also recover cold when documents are missing. Watch for temporary `schema_building` responses. |
| 2 | 2 | Contention on the release lease failed catalogue jobs. A scheduled refresh keeps the current pointer and reports a heartbeat. First publication retries for up to five minutes. A candidate still needs a compatible build to pass verification. |
| 3 | | Enabling both switches could admit an unprepared revision. Terraform checks the exact document path for the current release, catalogue and UN setting before enabling warm startup. |
| 4 | | A mixer ahead of the release caused a failed catalogue execution. The publisher defers the update and the next tick can rebuild it. |
| 5 | | A crashed catalogue publisher could block releases for two hours. Its release lease now lasts 15 minutes. The publisher rechecks ownership and remaining time before committing the catalogue pointer. |
| 6 | | Publishing documents requires release serving, matching mixer URLs and two published manifests. Terraform checks each prerequisite. |
| 7 | 3 | Preparation bypassed outage handling. Mixer and storage failures now use the release job's dependency backoff. A revision change discards the obsolete build. |
| | 4 | The real catalogue callback cleared prepared entries. Warm swaps keep bounded caches keyed by catalogue build. A mixer change still invalidates them. An idle process can catch up when both pointers move. |
| | 5 | One queue let another client consume the read budget. Each client now admits reads within its own capacity. The caller deadline includes queue time. The 2.5 s cap starts after admission. |
| | 6 | The cap affected long-running builds. Only foreground requests on the Search client opt in. |
| | 7 | A stalled duplicate could hide a refusal. A definitive error now ends the race. A losing HTTP read may wait for its next chunk or socket timeout. |
| | 8 | Catalogue freshness used the wall clock during replay. It now uses the recording date, including across the 14-day boundary. |
| | 9 | Losing required group membership could silently shrink totals. Resubmits mark affected entries degraded, including sets checked before per-entry processing. |

Before enabling warm startup, drain executions that began before publication
was enabled. Backfill the pair and recheck it after any pointer change.
Terraform checks names at plan time. The API validates contents. Disable
warm startup before holding an older release without a matching document.

After the review fixes, 7,800 focused tests passed and 21 skipped. All
31 new regression cases also passed together. Ruff, formatting, ty and
all 38 import contracts passed. Both Terraform stacks validated and all
five mock plans passed. No live plan or apply ran.

## Second review

The numbers below refer to the second review of each draft. Two reports
described a narrower problem than the review suggested. The deployed API
already handled mixer drift, and disabling readiness already removed the
document check. The new cases exercise those paths as well as later drift.

| Finding | Outcome |
| --- | --- |
| Infra 1 | Each environment supplies the reader versions. The release job compares them with the candidate image during deployment verification. Disable warm startup and publishing before changing formats. |
| Infra 2 | Terraform requires the document on activation and format changes. Later document loss warns without blocking unrelated work. Turning off readiness removes the activation record. Both manifests are still required while publishing. |
| Infra 3 | Terraform enables `DFO_GRAPH_COLD_ON_MISSING` on warm revisions. Missing documents or a different pair after planning can start or swap cold. Corrupt payloads and access failures still surface. |
| Infra 4 | Measure cold starts first. Supply the slowest observed start in `warm_start_sample_seconds`, then measure the staged revision and check the margin below the 240-second probe limit before moving traffic. No warm Cloud Run timing is claimed here. |
| Infra 5 | The composed service already started cold on a changed or unknown mixer token. Keep monitoring `schema_building` responses during cold recovery. |
| APIs 1 | Transport cuts on labels, types and members now warn and prevent memo storage. Tests cover named groups and sets, streams, buffered requests and multiple entries. The shorter optional timeout remains quiet and uncached. |
| APIs 2 | Swaps request a fresh mixer token, sharing an in-flight poll. A failed or timed-out refresh cannot authorize seeding. |
| APIs 3 | Stage catalogue files once and build the documents before acquiring the release lease. Recheck the release and mixer under the lease. A slow final bundle write can still defer publication before the pointer moves. |
| APIs 4 | Stage remote reads and Parquet decoding before draining Datasets. Under the guard, build release views and revalidate the staged data before switching. Check the memory peak under load, since staging overlaps active work. |

The first independent review of the integrated fixes also found adjacent
failure paths. Catalogue publication can now leave UN terms cold during
an outage. The release builder still uses its dependency backoff. CI runs
the shards again whenever an external bank digest is configured. The
weekly p90 uses eligible foreground reads. Timings include SDMX deadline
cuts and the additional model calls. A preview needs a non-null data
point, including zero.

The infra runbook now calls for verifying the reader formats on the release
job after publishing is enabled, staging a warm revision with zero traffic
and restoring the original configuration before a fresh Terraform plan.
Neither the rehearsal nor a live Terraform apply ran during this review.

A second independent pass exercised simultaneous swaps and partial
activation. A release now keeps the local catalogue fixed through the
flip. If a reload holds the lock, the swap retries later without waiting
for remote I/O under the Datasets guard. Terraform checks that the live
warm revision actually became ready before accepting an earlier activation
record during document loss.

Nightly history excludes reruns. The download cohort now counts first
writes that also advanced the head and attributes derived files to their
raw version. Estimated memo savings exclude incomplete, failed, degraded
and timed-out answers. Allow a full reporting window for the new fields.

Further independent checks reproduced three ordering failures. Startup
now requests a fresh mixer token even when Search has recently polled.
The isolated recorder and replayer preserve whole observation-property
and subject batches through the shared and Search clients. The regression
tests record overlapping batches and replay them in reverse order.
On every catalogue publication attempt the job checks the ingestion
lock and import stamp again after preparing documents. A changed stamp
or an active ingestion discards the build before the pointer moves.

The weekly report separates eligible slow reads and cuts from totals
across clients. BigQuery accepted all five reports in a dry run. The
expanded API suite passed 8,925 tests with 38 skips. Another 176 focused
tests passed after the startup and measurement changes. Terraform
validation passed in both environments and all 14 mock scenarios passed.
Ruff, formatting, ty, 38 import contracts and actionlint passed.

A ten-minute sweep requeued for one second reported 601 seconds to claim.
The worker now measures from the current submission. A worker fencing
test exposed a change to the manifest return value. The original interface
is restored. All 146 worker and head tests passed. The nightly report
counts degraded responses among modal 2xx answers, independently of check
verdicts. Its offline command starts without service settings. Recording
rejects an incomplete judged second sample even when the model deadline
cancels it. All 86 focused eval tests passed.

## Third review

These changes supersede the second review's behaviour for deployment
checks, corrupt documents and the skills index. At this point both PRs were open for
review. This review covers the switches enabled as well as their defaults.

| Finding | Outcome |
| --- | --- |
| Infra 1 | Apply the two bucket grants with publishing off first. The planner can list objects and read the format pointers and Graph references. The default plan skips these reads and cannot prove that the grants work. |
| Infra 2, 5, 6 | The persistent stack no longer consults Cloud Run. Only the recorded preflight matters after activation. Deployments, missing service metadata and zero-traffic rehearsals cannot waive first activation or make later document drift fatal. An interrupted apply can retain the preflight. Turn warm startup off and on to repeat it. |
| Infra 3 | Both publishers write a small reference after storing the bundle and before pointer publication. The deployed stack selects the release, catalogue and UN variant and reads the key from that reference. Only standalone legacy checks still derive the old key. |
| Infra 4 | Scheduled and candidate catalogue jobs receive the same format pins as the release job. Both builders, both verifiers and the manual backfill check them. |
| APIs 1 | Allow ten seconds to confirm the mixer. A timeout cannot authorise seeding. Under `DFO_WARM_COLD_FALLBACK`, a cache failure logs and allows cold startup or a cold swap. The schema can return temporary 503s while it rebuilds. |
| APIs 2 | After a failed first skills build, the service stays ready and the background builder retries. Missing required configuration still stops startup. A test exercises recovery in the same process. |
| APIs 3 | Missing release pointers defer the catalogue job even without a lease. An initial build can retry within its five-minute window. A scheduled refresh keeps the previous pointer. |

The combined wait matters because Search and Graph start sequentially.
The deployed service limits each optional wait to 45 seconds. Both
waits end by 180 seconds from service composition. This leaves time for
other work but cannot guarantee a 240-second Cloud Run start. The
zero-traffic rehearsal and verification with the actual planner identity
remain outstanding.

The Datasets and eval suite passed 9,749 tests with 25 skips and three
expected failures before the third round. The final Graph, composed API,
publisher and Search integration run passed 2,572 tests. All 42 focused
warmup and document tests passed. Both Terraform stacks validated and all
19 mock scenarios passed. The independent reviewer found no further
material issues across the two updated diffs.

## Gate

**Offline replay passed on 13 December 2026.** The owner approved a repair
after the two misses. In the isolated eval process, the recorder and
replayer now wait for a second sample once its first sample supplies the
judge. They also finish a speculative extraction before counting its usage
and discarding it. Live request cleanup is unchanged.

At four queries in flight, the repair reused the existing inputs and
captured 59 additional extraction and six exclusion responses. Only model
usage diagnostics changed in 30 answers. All other fields matched the
original recording. The new private archive has SHA-256
`1f47454c98cb1bad3a24aaac0d0283aa86cce1402d8ef231b2c5281c0fb76b79`.

| Hash seed | Source | Answers matched | Missing inputs | Degraded |
| --- | --- | ---: | ---: | ---: |
| 0 | Repaired bank | 645/645 | 0 | 0 |
| 987654 | Freshly unpacked archive | 645/645 | 0 | 0 |

Both runs blocked network access and used a clean environment without
cloud credentials. All 104 focused tests passed after the repair. Both
Terraform stacks validated on the infra review commit. Archive distribution
for PR checks still needs approval.

After the review fixes, both replays again matched 645 of 645 answers
with zero missing inputs and zero degraded results. The second run set
the catalogue wall clock to 1 February 2027 around the recording-day
override to exercise ageing. Neither run made live model calls.

### Graph-only repair

With both subject caches bypassed, replays with seeds 0 and 987654
stopped at the same missing inbound `memberOf` request after 242 and 243
completed cases. The earlier capture had requested a subset of the batch.
The step stopped. The owner approved a separate copy and Graph reads only.

The repair allowed only missing inbound `memberOf` reads against the dev
Graph node endpoint. It added one response. The original model inputs,
other recorded reads, request digest, staged files and all 645 expected
answers stayed unchanged. The repair made no model calls. The new private
archive has SHA-256
`d0d5bf428cbeca2d2dbbf08ae2100190eb751bb9152561dd5f79ba9d94b5091f`.
The final check below supersedes this copy. Distribution still needs approval.

Both network-blocked, credential-free replays passed. Seed 0 used the
repaired copy. Seed 987654 used a fresh extraction of the archive. Each
matched 645 of 645 answers with no missing inputs or degraded responses.

All eight active infra checks passed, including the API stack plan.

### Review and gate stop on 13 December 2026

The 2.5 s default had cut healthy member and observation reads. Tests
now exercise slow successes, shorter parent deadlines and a hedge sharing
the same budget. Catalogue publication checks the service name and release
location before the build. A warm bundle must match the packaged source
registry as well as the release pair. A mismatch takes the configured cold
fallback. The Graph and Search run passed 1,547 tests with two skips.
All 220 catalogue and publication tests passed.

An additional replay with seed 987654 missed a place probe after 361
answers. Overlapping probes had shared individual results and changed
the batch. The isolated recorder and replayer now bypass the cache
that shares per-place results between probes.
The first capture stopped at an observation request outside its filter.
The next capture allowed only missing Graph reads and let independent
requests proceed concurrently. A local capture limit interrupted the run
after 315 saved reads.
The resumed capture added 437 Graph `typeOf` responses in total.
No model calls ran during this repair. Every pre-existing input and all
645 expected answers stayed unchanged.

The candidate archive has SHA-256
`1c888d33b97fc34b8a42ded65a648524683e89243ff63578a224e2d1069bbeaf`.
Seed 0 replayed the directory and seed 987654 replayed a fresh extraction.
Both stopped after 364 completed cases on the same three missing Graph
place batches. Their request hashes start with `2abc1aa5`, `6b04e0bb`
and `b625694b`. The two failures stopped the step under the implementation
rules. Keep this archive out of CI. The earlier passes above describe
older commits.

The independent reviewer reproduced a recoverable UN Graph refusal.
The recorder now lets Graph split recognised batches and still stops on
authentication failures and rate limits. All 50 focused tests passed.
The reviewer verified the original six-label example offline and found
no further material issues.

### Replay after the Search move on 14 December 2026

The owner approved resuming the repair. Commit `9f62360b0` integrated
the Search move from [#805](https://github.com/DevelopmentFinanceObservatory/apis/pull/805)
at `c064804b7`. The PR's tests follow the moved modules and keep the same
assertions. The three missing requests matched a list of 121 places in
chunks of 50, 50 and 21. A cached variable scope could remove a whole
list before the Graph client formed its batches. Bypassing the individual
place cache alone left this second cache active.

The isolated harness now bypasses both references to the scope cache.
An independent reviewer reproduced similar changes in batch boundaries
for SDMX facets and entity admission. Commit `eb5a9d2fc` also isolates
these reads and entity resolution. Production caches are unchanged.
Reverse-order regressions cover the overlapping inputs. The reviewer
verified the fixes. All 223 tests in the PR and 72 import contracts
passed locally. Ruff and ty passed.

The repair preserved all 10,655 inputs in the previous candidate and
all 645 expected answers. It added 93 Graph responses for the scope
repair and 109 for the remaining caches. No live model calls ran.
The corrected batches no longer required the three partial requests.

| Hash seed | Source | Answers matched | Missing inputs | Degraded |
| --- | --- | ---: | ---: | ---: |
| 0 | Private directory | 645/645 | 0 | 0 |
| 987654 | Fresh extraction | 645/645 | 0 | 0 |

Both runs blocked network access and used a clean environment without
credentials. Both logged an unawaited `asyncio.to_thread` coroutine
warning also seen before the Search move. Its origin is unconfirmed.
The verified archive has SHA-256
`eec7c3e959572de9f264da360bbcdc2d605f85dbcac89deedae5cc56fc573e2a`.
Keep it private until distribution for CI is approved.

All eight [PR test shards](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49233862020)
and the remaining required checks passed. The squash merge on 14 December
has the same Git tree as the reviewed head `eb5a9d2fc`. This verifies the
merge. Deployment and feature rollout require separate evidence.

### Thin rehearsal on 14 December 2026

Jorge Rivera with Codex resumed the rehearsal after the Search move.
[APIs #808](https://github.com/DevelopmentFinanceObservatory/apis/pull/808)
starts from `fef777685`. The client sends “population of Kenya” to
Search. Datasets receives the existing v1 ID and definition, returns one
version and serves the Parquet file. The client verifies its digest and
selects the series from the rows. Presentation returns a line chart whose
provenance must name that version. Each of the 65 points from 1960 through
2024 must equal the synthetic input. The fixtures replace the model and
upstream data. The stores disappear on exit. No new ID persists.

[Infra #322](https://github.com/DevelopmentFinanceObservatory/infra/pull/322)
at `ed857badd` defines the isolated job and registry. The new project
has a separate state bucket. The job has no public endpoint and its
runtime account has no project roles. Terraform reported no drift after
the workflow identity update. No production data was copied.

The Linux image passed with networking disabled. The same image passed
in Cloud Run in execution `v2-rehearsal-m5pg9`. Its digest was
`sha256:f3e9c96b269e34879a13a74e40812108a370ac8e6ffe720a8a29656be90a9d6c`.
The bootstrap used the fixture and Dockerfile from `23fee49fc` over the
v2 base. These are single in-process measurements through the payload.
They exclude browser paint and container startup.

| Run | Search | Version | Parquet | Chart | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linux container | 228.7 ms | 123.1 ms | 23.2 ms | 31.1 ms | 406.1 ms |
| Cloud Run bootstrap | 497.7 ms | 140.3 ms | 47 ms | 55 ms | 740 ms |
| Cloud Run from v2 push | 389.9 ms | 114.1 ms | 43.4 ms | 42.6 ms | 590 ms |

[APIs #808](https://github.com/DevelopmentFinanceObservatory/apis/pull/808)
merged into `v2` at `0ce2458c4`. After [push CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49243793868)
passed for that commit, [the workflow](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49243793972)
built and deployed the image by digest to `v2-fin-observatory`.
Execution `v2-rehearsal-tjs9p` passed on its first attempt with all 65 points.
The image digest was
`sha256:0695be463245e9a128cd0910ea3760beb18c7db2293ef4685405aea638fbf97c`.

The protected consumer branches started at
[ai `e0a0626`](https://github.com/DevelopmentFinanceObservatory/ai/pull/498),
[website `1a1aab3`](https://github.com/DevelopmentFinanceObservatory/website/pull/422)
and [sdk `286e347`](https://github.com/DevelopmentFinanceObservatory/sdk/pull/87).
These links track CI setup. No consumer deployment ran in the fixture job.

### Database rollback

[APIs #807](https://github.com/DevelopmentFinanceObservatory/apis/pull/807)
merged into `dev` at `d688817e1` after the branch cut. This departed from
the planned order. The rehearsal ran without a persistent database.
The [Step 1 merge](step-1.md) brought the rollback change into v2 at
`ed8ef2682`. The database rollback drill remains open.

The owner chose manual opt-in and a reviewed checksum for each omitted
file. Only the Datasets migration `1000_memo.sql` from #806 at `a1190a6a1`
qualifies. Its raw SHA-256 is
`f8b08ee886a4a49a277c28d59816b4cb03e58d257da9cda72d11f1be42db33c8`.
The reviewed SQL adds a table, index and sequence. A disposable PostgreSQL
16 run applied that SQL, refused the missing file on an ordinary run,
accepted explicit verification and refused a changed recorded digest.
All 334 local workflow and migration tests passed. A Search timing check
failed in CI and passed on rerun without edits.
[Post-merge CI](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49246787712)
passed. The [dev rollout](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49249475418)
logged `ROLLBACK=false` for both migration jobs. Both passed and the
released image served. The live rollback drill remains outstanding.

### Remaining gate

No full environment gate or tag. Step 1 still needs the deployed API,
worker, isolated stores and a production-sized comparison. The fixture
job cannot measure cross-instance memo hits or database latency.
Run the weekly traffic comparison, client timings including chart paint,
worker and inline comparison, memory sweep, pinned registry count, and
rollout checks above. Record the deployed commits and results here before
claiming a pass.
