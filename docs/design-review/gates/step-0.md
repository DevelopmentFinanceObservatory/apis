# Step 0 · Measure v1 and stabilise the eval gate

Claimed by Jorge Rivera with Codex on 13 December 2026. Work starts from
`apis` dev `426aaf5a` against design `cb46eafd`. Status **offline replay passed, v2 gate pending**.

## Brief

Ship request timings and a weekly query first. Use endpoint p90s to set
one hedge per graph read within a 2.5 s budget. Warm new instances before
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

## Local implementation based on dev

Codex reviewed these results on 13 December 2026. The implementation is
in [apis #804](https://github.com/DevelopmentFinanceObservatory/apis/pull/804)
at `00daaa17c` and [infra #321](https://github.com/DevelopmentFinanceObservatory/infra/pull/321)
at `6e4f586`. It has no database migration.
Nothing has been deployed. Follow `docs/step-zero.md` and
`docs/eval-bank.md` in the API checkout.

1. `DFO_REQUEST_METRICS` records a completion line after the last ASGI
   frame. It includes instance age, cache outcome, stream milestones,
   upstream timings, and worker phases. Read the weekly query in
   `scripts/step_zero_weekly.sql` before setting p90s. It counts omissions
   past 1,000 reads and estimates memo savings from repeated wording.
   A six-day follow-up of file redirects measures early demand.
2. `DFO_GRAPH_BOUND_READS` caps each foreground Search read at 2.5 seconds
   after admission or the earlier caller deadline.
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
| 1 | 1 | A changed or unknown mixer revision blocked replacement instances. The deployed API skips stale documents and warms in the background. A matching revision still requires valid documents. Watch for temporary `schema_building` responses. |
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

No v2 environment gate or tag. After the Search move and environment setup,
rehearse one question through a version to a chart on isolated fixtures.
Run the weekly traffic comparison, client timings including chart paint,
worker and inline comparison, memory sweep, pinned registry count, and
rollout checks above. Record the deployed commits and results here before
claiming a pass.
