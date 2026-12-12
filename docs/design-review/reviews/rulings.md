# Review record and rulings

One review round over the target contract (05), architecture (06) and migration (07), followed by one fix pass. This file says what each review found, where the reviewers disagree, and what the fix pass must do. The fix pass follows the rulings in section 3. Where a ruling and an older draft or `synthesis.md` disagree, the ruling wins.

## 1. Reviews run

| Review                                                                     | File                                                             | Knows the design history | Verdict or count                                                               |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------ | ------------------------------------------------------------------------------ |
| Consultant, adversarial                                                    | `consult.md` round 2                                             | yes                      | REVISE, 12 findings                                                            |
| Disposition check (87 routes, 73 features, 488 clauses, invariants, codes) | `review-c3-disposition.md`, `drafts/appendix-a-disposition.md`   | yes                      | 63 gaps: 3 high, 35 feature loss, 25 cosmetic; 22 mismatches between 05 and 06 |
| Scenario walkthrough (17 scenarios, 16 needs, 16 hard cases)               | `review-c3-walkthroughs.md`, `drafts/appendix-b-walkthroughs.md` | yes                      | 1 pass, 11 pass with a dependency, 4 unproven, 1 fail; 2 hard cases undefined  |
| Red team, contract                                                         | `review-redteam-contract.md`                                     | no                       | 54: 6 critical, 24 major, 24 minor                                             |
| Red team, architecture and migration                                       | `review-redteam-architecture.md`                                 | no                       | 58: 8 critical, 32 major, 18 minor                                             |
| Over-engineering, contract                                                 | `review-simplicity-contract.md`                                  | no                       | 40 items: 4 cut, 7 defer, 15 simplify, 14 keep                                 |
| Over-engineering, architecture and migration                               | `review-simplicity-architecture.md`                              | no                       | 28 items: 3 cut, 7 defer, 14 simplify, 4 keep                                  |
| Ponytail review of the design                                              | `review-ponytail-design.md`                                      | no                       | see section 6                                                                  |
| Ponytail audit of today's code, scored against the target                  | `review-ponytail-current.md`                                     | no                       | see section 6                                                                  |

## 2. What the round shows

**All reviewers agree the core is right.** Content-hash identity that does not move with a graph release, a version resource with stored facts, one call for data, one job protocol with a wait, problem documents with an `action`, a small answer projection over the kept engine, and the step 0 latency fixes. No reviewer asked to drop any of these.

**The adversarial reviews and the over-engineering reviews mostly point the same way.** Most of the critical adversarial findings sit in the parts the over-engineering reviews would cut or defer: content negotiation by `Accept` on cached routes, edge caching of answers, renders streamed by the API, an open anonymous tier on a public host, two token issuers, every build through the queue, and a Postgres write on every request. Removing or deferring those parts closes more critical findings than adding the guards the adversarial reviewers propose.

**Where they disagree:**

| Topic                             | Adversarial reviews                                                            | Over-engineering reviews                                       | Ruling                                                                                                                              |
| --------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Small builds                      | Direct call from `api` to the worker, reserved worker slots, lanes by estimate | Keep small builds in `api`, release the GIL with `pyarrow.csv` | R6: inline small builds. It is the shorter path and keeps the answer's reads warm                                                   |
| Job cancel                        | Let any id holder cancel, track joiners                                        | Defer cancel                                                   | R6: defer. Today has no cancel, Q-03 is medium rank                                                                                 |
| Hosted MCP clients | OAuth 2.1 resource server now | Defer keys and auth | R4: anonymous MCP with a small card allowance now, OAuth on a trigger. Owner decision |
| Public host | Many guards before it opens | One review defers it; the ponytail review leaves it alone as a small infra change that deletes about 20,000 lines in `ai` | R9.4: last step of the core programme, light form, behind a go or no-go |
| v1                                | Six months of notice, dual read, tombstones                                    | Cut each capability over on one day, delete v1 with it         | R10: dated freeze, coordinated cuts, redirects only for public links. Depends on the day-one key query                              |
| Interpretation refactor (phase 9) | Time-box it and put it on the calendar                                         | Defer behind a trigger                                         | R10: not in the core programme, with a trigger and a review date. The documents say plainly that P-12 stays open until then         |
| Observability                     | Tracing, SLOs with RTO and RPO, load tests                                     | One log line, a weekly query                                   | R9: log line and weekly query now. State RTO, RPO and the single-region choice in one paragraph                                     |
| Identity prefix                   | (none)                                                                         | Keep `spec_` with an identity version                          | R8: owner decision. Recommendation unchanged (`ds_`), reason stated                                                                 |
| Is a v2 needed                    | (none)                                                                         | Fix in place; the prefix is a naming choice                    | R10: same work either way. New resources go under `/v2` on the running service, built over the kept core, one route group at a time |

**Under-built, found by both sides:** the eval gate passes 10 of 30 recent runs and every step depends on it; model spend by anonymous callers has no ceiling; takedown does not reach derived data, cards and browser caches.

## 3. Rulings for the fix pass

### R0. Shape of the three documents after the fix pass

- 05 describes the **target contract**, with each route marked `core` or `later`. `later` routes carry the trigger that brings them in.
- 06 describes the **target architecture** in the same two tiers: what the core programme builds, and what is added later on a named trigger, each with its running cost.
- 07 becomes a **core programme** of about 20 to 35 engineer-weeks [E] followed by a list of later work, each item with its trigger. The ten-phase plan goes.
- No document claims a number it cannot derive. Latency targets stay as targets; budgets are marked provisional until step 0's per-call timings exist.

### R1. Representations and caching

1. A representation is chosen in the URL. `format=` selects `json`, `csv`, `parquet`, `xlsx`, `png`. `Accept` negotiation is allowed only on responses that are `no-store`, which means the answer stream (`text/event-stream`).
2. Markdown is not an HTTP representation. The MCP adapter and the SDKs render text from the JSON.
3. One shape per route. `view=brief|full` goes. The MCP adapter owns the compact text form, with a stated truncation rule (five series, then `series_total` and a paging argument), tested against the real maximum. `get_skill` is exempt from the cap and paged; guide reference files are read with a `path` argument.
4. Answers are not edge-cached. `GET /v2/answers` and `POST /v2/answers` are `no-store`; the origin memo serves repeats. Edge caching of answers is `later`, trigger: answer volume above about 1,000 a day.
5. Every byte served under a version URL is a stored object. The canonical Parquet and the default CSV are written at build. xlsx and the bundle are written on first request for a version of up to 100,000 rows, and by the worker at the end of the build above that, then stored. Nothing is rendered per request except a paged JSON preview. `layout`, `columns`, `group_by` and `totals` go from the rows route; reshaping is a derive step or client work, and 05 states that loss.
6. xlsx above 1,048,576 rows refuses with `422 too_many_rows`, action `fix`, `next` naming Parquet.
7. Stored objects are served by redirect to a short-lived signed URL, as today. `api` does not stream large files.
8. Three cache classes: stored facts and fixed card revisions (`public, max-age=86400`, so an expired or withdrawn version leaves every cache within a day and expiry needs no purge); public short (`s-maxage` with `max-age=0, must-revalidate`); `no-store`. Any response built from a cut read is `no-store`. One table, identical in 05 and 06.
9. Version facts are stored at build with labels frozen and a 50-row preview. Member labels are inline in dataset bodies.
10. `POST .../versions` returns the version as JSON: `200` stored, `201` built, `202` job. With `format=` it answers `303` to the rows URL once the version exists.
11. A `cv_` belongs to one dataset: the hash covers the dataset id and the canonical bytes. Storage may share bytes underneath.

### R2. Retention (owner direction)

1. A dataset definition and its versions are temporary by default. A version expires a fixed period after it was built (30 days as the starting value). A definition is a few kilobytes and outlives its versions so that an expired version can be rebuilt: it expires 12 months after its last version request or creation.
2. A version is kept while something holds it: a fixed card or page drawn on it, an explicit keep by a credentialed caller, or a kept derived version that takes it as an input. A live card holds its dataset definition. When the last holder goes, the expiry clock restarts.
3. The explicit keep is saving a `source` card on the version (a citation with no chart). It uses the card routes, owners and allowances that exist, so keeping adds no route and no concept. An SDK `keep()` is that call.
4. An expired version answers `410 version_expired`, action `fix`, with `next` naming the build request. A rebuild from unchanged upstream data returns the same `cv_` and the same bytes.
5. Buckets stay as they are. A built version goes to the working bucket, whose 30-day lifecycle rule is the expiry, with no sweep code. Keeping copies the objects to the pinned bucket and sets `kept_at`. Today's pins migrate to kept versions. Today's tier headers, pin routes and recovery ladder go.
6. Datasets an answer merely names live in the answer memo. A dataset row is written at the first version request, card or keep (today's "first durable use", I-11).
7. 05 and 07 list the citation action for anonymous callers as an owner decision. Recommendation: keeping needs a credential.

### R3. Anonymous cost, limits and takedown

1. A global daily model-spend breaker. On breach, answers come from the memo only, else `503 model_unavailable` with `Retry-After`. The ceiling is an owner decision.
2. Anonymous builds stop at the synchronous estimate (100,000 rows). Larger builds need a credential. Queued jobs are capped per caller.
3. IPv6 callers are keyed by /64. Daily allowances return on the `answer` and `build` classes. Guest card writes count against the address as well as the owner.
4. Three tiers (anonymous, authenticated, first-party) and two metered classes (`answer`, `build`). The per-minute rate is a token bucket held in each instance, in front of the Cloudflare rule already deployed. Daily allowances and the spend breaker are one Postgres row per caller and day, written only by `answer` and `build` requests, which write already. Reads write nothing. `RateLimit` headers go; `Retry-After` and the problem body stay; limits are published in `GET /v2`.
5. A Postgres fault leaves the per-instance rate in force and skips the daily count and the memo lookup. Readiness does not depend on the model key, a token issuer or the memo.
6. `X-Robots-Tag: noindex` and a robots disallow on the API host. `q` has a stated maximum length and is redacted in logs.
7. Takedown is a closure: withdrawing a version withdraws derived versions built on it and makes fixed cards on it answer `410`. A corrected version answers `410 version_replaced` (action `fix`, `next`); a withdrawn one `410 version_withdrawn` (action `stop`). 05 states that private caches may hold a withdrawn version for up to a day.
8. Dev stays IAM-only.

### R4. Access

1. One token issuer, the website. The Studio harness obtains a website-signed token for its user, or acts as a guest. Tokens carry a scope. Lifetime is one value in both documents (10 minutes).
2. Callers are anonymous or carry a website-issued token. API keys (verification, routes 25 to 27, the key store) are `later`; trigger: the first outside developer who needs a higher rate or unattended writes. When they come, `usage`, `last_used_at` and `Idempotency-Key` on keys stay out.
3. Card create is idempotent by owner and canonical body within 24 hours. The `Idempotency-Key` header and its two codes go.
4. Guest-to-user transfer is one first-party operation at sign-in, not a public `PATCH` of `owner`.
5. `published` (link can be shared) is separate from `listed` (editorial, first-party only). Card text is plain text.
6. MCP callers: anonymous by default, keyed per address, with a small daily card allowance so `chart` works as it does today. OAuth for hosted clients is `later`; trigger: a hosted client needs user identity. Owner decision.
7. CORS: `*` on public reads, an allow-list on writes. `PATCH` is `application/merge-patch+json`.
8. A one-page threat model, account deletion and takedown authority are listed as work before the access phase.

### R5. Answers

1. `text` edits move to `POST /v2/answers` with `base`. `POST /v2/datasets` takes a definition, a `set` edit or a derive; it returns a dataset or a `422` problem with alternatives. It never calls a model.
2. Ambiguity, of a name or a measure, is `candidates`. `no_data` means the data is absent. An alternative that edits carries its `base`.
3. The part input schema and its caps are published. `refine` does not offer a measure change.
4. `get_data` with a question builds only when the answer is one definite part; otherwise it returns the answer. It always echoes assumptions. On a job id it waits `min(25, 44 - elapsed - 2)` seconds.
5. MCP annotations: `search`, `get_data`, `refine`, `describe`, `get_skill` are read-only; `chart` is not idempotent by hint and is made idempotent by R4.3.
6. A catalogue question is declined with a `next` to `GET /v2`, which carries release id, counts and examples. 05 states the change.
7. The memo key is the release content the interpreter read, a hand-assigned answer version, and the resolved model names. A CI test fails when prompts change without a bump. A relative-date answer is stored under a dated key; lookups try the undated key, then the dated one.
8. The memo is written before the final `result` event. An answer runs to completion after a disconnect. There is no cross-instance single flight; 05 and 06 say a repeat during a run starts a second run.
9. The 15 s deadline is adopted only after the eval corpus has been run under it and the share of answers that change is known. A guard objective holds partial answers under 2%. The headline Q-01 metric is the time until the interpretation is shown.
10. Names: the dataset member `latest` becomes `newest_version`; the answer's `as_of` becomes `read_on`. `next` is the one list of follow-ups; `alternatives` stays only inside refusals.
11. Node ids travel as a query parameter where they contain slashes. Operations are seven, with an argument on `compare` and `share`.

### R6. Builds and jobs

1. Builds under the synchronous estimate run in `api`, in a thread, with `pyarrow.csv`, at most one per vCPU. Larger builds go to the worker through Cloud Tasks with the job row, as today. Trigger to move all builds to the worker: interactive answer p95 more than 2 s worse while a build runs in the same instance.
2. `Prefer: wait=N` on the version request and the job read. A job read with no `Prefer` returns at once. Held waits are capped per caller and per instance; over the cap the reply is `202` at once. `priority=background` stays. `respond-async` goes.
3. Cancel is `later`. Trigger: abandoned builds measurably hold worker slots.
4. A terminal job is never joined; a repeat starts a new job (a partial unique index on non-terminal rows). Job rows are readable for 30 days, then `404`.
5. The worker lease is renewed with the progress write; a job is quarantined after two out-of-memory attempts. Today's `dispatched_at` recovery stays.
6. A stored version is served at once. The release job marks datasets stale; there is no upstream read on the request path.
7. A derived build first builds any input with no stored version, in the same job.
8. The build ceiling refuses with `422 too_many_rows`.
9. Cloud Run container concurrency is set high (about 250) and the application enforces per-class limits.

### R7. Problems

1. An appendix maps each of today's 140 codes to its v2 code, status and action, or marks it retired. Retired codes are never reused.
2. Each `no_data` and `unsupported` reason has one action. `500` and `504` carry `retry`. A response with no problem body means `retry`. The edge flood guard returns a problem body.
3. Removed `/api/v1` routes answer `410` with action `stop` and a `next` naming the v2 request.
4. Warning codes are separate from problem codes. A refunded write unit is stated (I-63).

### R8. Identity

1. Identity version 2 is a design spike that gates the first v2 id: frozen rules, published vectors, a snapshot rehearsal with a collision report. No preview ids.
2. The taxonomy is append-only. A node-alias table maps a renamed Data Commons id to its successor.
3. Old `spec_` ids redirect permanently. Stored `ops_` and `ocv_` references are rewritten once in the consumer databases.
4. The name (`dataset` and `ds_`, or keep `spec_` with a version) is an owner decision. Recommendation: `ds_`, because the hash inputs change, so every id changes anyway, and a new prefix makes old and new ids impossible to confuse.

### R9. Architecture

1. Units: `api` (one warm instance, CPU always allocated, HTTP startup probe; vCPU count and memory set from a measured sweep, 8 GiB if two releases are resident during a swap) and the existing worker. Trigger for a second warm instance: more than 1% of requests served by an instance under 60 s old.
2. Stores: existing databases and buckets. New tables (memo, keep, id map, job columns) go in the existing Datasets database. No database merge, no bucket merge.
3. The MCP adapter moves into `api` when the public host exists (R9.4). Until then `ai`'s MCP server calls the one-call data path and loses its frame store, definition store and mint ledger.
4. The public host `api.developmentfinance.org` is the last step of the core programme, in a light form: anonymous tier, website-issued tokens for writes, the per-instance limiter, the spend breaker, the anonymous build cap, no keys. It sits behind an owner go or no-go once the data path and answers are in use through the existing internal path. With it: internal callers use the public host; the flood guard is merged into one of Cloudflare Pro's two existing rate-limit rules; the 100 s origin timeout is respected because no response computes before its first byte; the edge header is rotated; the website gateway shrinks to page concerns; version files and facts are edge-cached by URL.
5. The release-model and checks routes (17 to 19) leave the public contract; `GET /v2` carries the release id and counts. Today's Graph routes keep serving the Explorer, warmed before ready.
6. Observability: one structured log line per request with per-upstream timings into the existing BigQuery sink, `Server-Timing`, a trace id header, a weekly saved query, and a 20-question, 5-dataset benchmark script run on demand. Tracing, SLO alerts and the nightly benchmark are `later`.
7. Module map: add a `rules` layer below `graph` for election, projection and held-back predicates. One forbidden-import contract as a ratchet. A duplicate-rule inventory names each copy, its owner and the step that deletes it.
8. CI gates kept: "GET changes nothing" ratchet, stream equals buffered body, invariant grids, an invariant register (I-01 to I-67) with a test id per row for new and changed rows, a cache-class assert per route class. `oasdiff` joins when v2 is declared stable. Schemathesis, the route budget and calls-per-tool in CI go.
9. An operations paragraph states RTO, RPO, the single-region choice, backups and the account-deletion hook. Cloud SQL HA is an owner decision with its cost.
10. The cost table lists what the core adds and what each `later` item adds, including model spend, HA and a Cloudflare plan change.

### R10. Migration

1. Day one: the API-key query and 30 days of request logs by route and caller. The key table cannot see anonymous v1 callers, so the logs are the evidence. If neither shows an outside caller, there is no compatibility ceremony.
2. Step 0 (about two weeks): bound and hedge graph reads; per-call logging; warm before ready with an HTTP probe; the `accepted` event; eval-gate stabilisation, which means recording a full-corpus model and SDMX bank for offline replay and keeping the live gate as a nightly trend.
3. Then, in order: durable memo; spec-kit folded into apis with the OpenAPI document committed; identity version 2; the data path (one call with stored facts, `Prefer: wait`, problems with `action`, pure reads) with retention as one rule, and ai's frame store, definition store and mint ledger deleted after frames that cards cite are back-filled as kept versions; the answer projection and five-event stream; route-by-route clean-up; then the go or no-go on the public host and the MCP adapter (R9.4).
4. v1 is frozen on its existing code from a stated date. Each capability moves in one coordinated set of pull requests across apis, ai and website, and its v1 route is deleted in the same set. Permanent redirects stay for share and embed links and old dataset ids. Each step names its point of no return.
5. The in-flight reorganisation continues for code the core programme keeps unchanged and pauses for code on the deletion list.
6. `later`, each with a trigger: API keys and OAuth; cards and pages rewrite (until then `If-Match` on today's `PATCH`, and Presentation stops writing Datasets tables); SDK generation; job consolidation; edge-cached answers; tracing and SLOs; the interpretation refactor (trigger: Search fix-to-feature ratio above 3 for a quarter, or a feature that cannot land without adding to `ResolveState`; review date six months after step 0).
7. The options appraisal says what the core programme leaves open: P-07, P-12, P-13 and part of P-11 and P-14.
8. Before step 0, and independent of v2, the deletions the code audit found, each shipping alone: the publish door with no caller (3,591 lines; it also lifts the FastAPI version cap); one-off maintenance tasks that have run (4,000 to 5,500 lines of 7,930), each after its verify line is checked in production logs; one-off routes (share import, share sample); dead discovery plumbing (unused `json-schema` routes, five copies of `version.py`); the 156 of 279 settings that nothing sets, turned into constants; then caches keyed on the release id so `graph_generation` goes, the three pointer-recheck loops merged, and skills served as files. 07 lists these with the audit's sizes. Left until their contract change lands: the resubmit and promote assemblers, principals, admission classes, the response-cache layers and the job table.

## 4. Findings not taken

| Finding                                                                                                     | Reason                                                                                                                             |
| ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| OAuth 2.1 resource server in v2.0 (red team contract C3)                                                    | No hosted client needs user identity yet. Anonymous MCP with a card allowance keeps today's behaviour. Listed as an owner decision |
| Direct OIDC call from `api` to the worker, reserved slots, lanes by estimate (consultant 6, R-16, R-17, S3) | Inline small builds remove the hop these guard                                                                                     |
| Single flight across instances for answers (consultant 11, M22, S7)                                         | Duplicate runs are rare at this traffic. The claim is corrected instead                                                            |
| `POST /v2/jobs/{id}/cancel`, joiner tracking (S4, R-42, minor 5)                                            | Cancel is deferred                                                                                                                 |
| Six months of v1 notice, dual read (R-27, R-28)                                                             | No outside caller is known. The day-one query is the protection                                                                    |
| Cloud Trace, burn-rate SLOs, nightly benchmark, 100 rps load test (consultant 11 in part, R-45)             | At about five searches a day a p95 alert is noise. Log line and weekly query first                                                 |
| Batch "newest version" read, names in dataset requests (simplicity contract §3)                             | SDK helpers cover both. Revisit on demand                                                                                          |
| `as_of` on cards, `changes` diff, `layout=wide`, card list filters                                          | Cut or deferred as the over-engineering review proposes                                                                            |
| Global SDMX in-flight budget (R-36)                                                                         | Build concurrency stays as today, so mixer load does not rise                                                                      |
| Key the facts on (`ds_`, `cv_`) (M15)                                                                       | R1.11 makes a `cv_` belong to one dataset                                                                                          |

Every other finding in the seven files is taken, either directly or through a ruling above. The fix pass works from the review files for the detail.

## 5. Owner decisions carried to the handback

1. Go or no-go on the public host as the last core step, or defer it until an outside caller appears.
2. The name: `dataset` and `ds_`, or keep `spec_`.
3. Retention: the expiry period, and whether keeping needs a credential.
4. Daily model-spend ceiling and what happens on breach.
5. MCP authentication for hosted clients.
6. Postgres high availability and the durability targets.
7. v1 freeze date, once the key query is in.
8. Whether the Graph Explorer's model and checks routes are ever public.
9. Takedown authority and account deletion.

## 6. Ponytail reviews

**Design (`review-ponytail-design.md`), 22 findings: 3 must fix, 15 should fix, 4 nice to have.** It judged the design against measured load (well under one origin request a minute) and climbed its ladder: does it need to exist, is it already in this codebase, does the platform do it. Its largest items: retention should reuse the two buckets that exist (taken, R2); the Postgres limiter should be a per-instance bucket plus the deployed edge rule (taken, R3.4); the table-held scheduler should be Cloud Tasks queues (taken, R6); keys, the second issuer, the shadow run and the 12-month `410` window should go (taken, R4, R10); one warm instance (taken, R9.1). It left alone the MCP adapter in `api`, the public host, the Postgres memo, problems with `action`, identity version 2 and step 0. It disagrees with the other over-engineering review on the public host and on one database with six schemas; R9.2 keeps the existing databases, R9.4 takes the host in light form.

**Current code (`review-ponytail-current.md`), 29 findings checked against the code.** Acting on all of them would cut about 31,000 to 45,000 source lines [E], 7% to 10% of the service. Scored against the draft target: 15 removed, 1 kept, 5 moved, 8 replaced (3 lighter, 2 the same weight, 3 heavier). The three heavier replacements are the access system, every build as a job, and the `ds_` rename with its map; R4, R6 and R9 lighten the first two and R8 leaves the third to the owner. The audit found that one retention rule would take about 5,400 lines of tier, pin, renewal, reference and export code down to about 320 (taken, R2). It lists deletions worth doing whatever happens to v2 (taken, R10.8).
