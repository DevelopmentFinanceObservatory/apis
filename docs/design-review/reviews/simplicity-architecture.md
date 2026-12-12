# Simplicity review: 06 target architecture and 07 migration

Reviewer brief: find what is more than the job needs. Not balanced by design. Sources read: `06-target-architecture.md`, `07-migration.md`, `03-problems.md`, `02-needs-one-page.md`, `05-target-contract.md` (route table, auth and limits), `evidence/A15-usage.md`, `A17-infra.md` (topology), `A18-performance.md` (sections 0 to 7), `A19-test-portability.md` (sections 6 and 7), `A9-mechanical.md` (size).

## The setting the plan has to fit

- Traffic, last three weeks (A15): 34 to 43 searches a week, 70 to 168 Studio prompts a week. That is about 5 searches and 15 to 25 prompts a day. 28 Graph Explorer page views from 7 visitors in 16 days. 17 downloads in 90 days. No measured API, SDK or MCP traffic from anyone outside the team.
- Code: 436,555 source lines and 779,214 test lines, 1,492 commits in ten weeks (A9). The cost the owner feels is change cost and latency, not capacity.
- The plan: ten steps, 40 to 90 engineer-weeks before the orchestration refactor, which is "large, open-ended" on top (07 §9). On one stream of work that is 10 to 20 months, longer than the platform has existed five times over.
- The plan's own evidence says the median answer is already near its floor (A18 §0: engine p50 2.7 s against a 2.6 to 4.3 s serial floor). The latency gains are in the tail (unbounded graph reads), repeats (per-process caches), cold instances (lazy state) and agent round trips (nine calls per `get_data`). Each has a local fix. None of them needs a public host, owners, a database merge, a bucket merge, generated SDKs or a job consolidation.

## 1. The 80/20 cut

What the owner would feel, ranked by value over cost:

| Rank | Change | What the owner feels | Cost | In the plan |
| ---- | ------ | -------------------- | ---- | ----------- |
| 1 | Bound and hedge graph reads at about 2.5 s (O1) | Tail: two recorded 30 s reads become 2 to 5 s; engine p99 21 s towards 8 to 10 s | Days. Hedging already exists for SDMX | Step 0 |
| 2 | Warm everything before ready, HTTP startup probe (O5) | No 22.5 s skills wait, no 20 s schema wait, no 503 `schema_building` | Days plus one Terraform input | Step 0 |
| 3 | Durable answer and extraction memo in the existing Postgres, day dropped from the key (O2) | About half of website searches are repeats: 2.7 s to 0.1 to 0.2 s, and it survives the frequent deploys | 1 to 3 weeks | Step 0 |
| 4 | `accepted` event before any upstream call (O16) | First event from 1.0 to 1.4 s to under 0.3 s | Days | Step 0 |
| 5 | One call for data plus stored facts and labels, with `Prefer: wait` on the existing operation row (O13, O15) | Agent `get_data` from 6 to 9 serial calls to 1; deletes the ai frame store, definition store, mint ledger and most digest code | 4 to 8 weeks | Phase 1, buried under a platform module, a worker move and an MCP move |
| 6 | Small agent-sized answer projection and one five-event stream (P-04, Q-15, Q-17) | Website `view.ts` (2,897 lines) and ai digests (about 4,500 lines) shrink to a small mapper | 4 to 8 weeks | Phase 3 |
| 7 | One problem shape with `action` on every failure, one pending protocol (Q-08) | Deletes about 5,000 lines of refusal mapping in ai and the SDK code-to-action tables | 2 to 4 weeks, route by route | Phase 1 |
| 8 | Identity that does not move with a graph release, with a map from old ids (Q-05) | Cited ids stop rotating; SDK recovery ladder can go | 4 to 8 weeks, uncertain | Phase 2 |
| 9 | Fold spec-kit vectors and registries into apis; commit the OpenAPI document | One wire change is one repo, not 3 to 4 PRs and 20 pins (P-09) | 1 to 2 weeks | Phase 8, last |
| 10 | Reads write nothing (fix the seven writing GETs) | Cacheable reads, fewer surprises (Q-04) | 1 to 3 weeks | Phase 1 and 3 |

Everything else in the plan ranks below these on value over cost.

The smallest programme that meets Q-01, Q-02, Q-04, Q-05, Q-08 and Q-15 and the high-ranked problems is rows 1 to 10, about 20 to 35 engineer-weeks [E, from the plan's own sizes for the parts kept]. It leaves out phase 4 (access and public host), phase 5 (cards and pages), phase 6 (SDK 1.0), most of phase 8's consolidations, all of phase 9, the database and bucket merges, the every-build-on-the-worker path, tracing and SLOs, and the nightly benchmark. By the plan's own sizing that is roughly half to two thirds of phases 0 to 8 and all of phase 9 left undone. Q-04's "90% edge hits on files" is the one high target it does not fully reach (it needs the public host); the reads-write-nothing half of Q-04 is met.

## 2. Ranked cut candidates

Ordered by how sure I am times how much it saves. Sizes use the plan's units: small up to 3 engineer-weeks, medium 3 to 8, large 8 to 16.

| # | Item | What it claims to serve | Recommendation | Saved | Lost | Confidence |
| - | ---- | ----------------------- | -------------- | ----- | ---- | ---------- |
| 1 | Compatibility ceremony: 410 with `action: upgrade` for 12 months, eight-week SDK window, last 0.x deprecation release, `Deprecation` headers, six months' notice change policy, two-week shadow comparison of v1 mirrored to v2 | Unknown outside callers, P-09, Q-06 | **Cut.** Run the key-table query on day one. If it shows no outside key used in 30 days, cut each consumer over in one coordinated set of PRs and delete the v1 route the same day. Keep only permanent redirects for share and embed links and old dataset ids, which are public URLs | 2 to 4 weeks of calendar per consumer, a 12-month tail of dead code, the shadow-mirroring harness | Protection against callers the evidence says do not exist; the query is the protection | High |
| 2 | Bucket merge, seven buckets to two, with an `admin backfill`, re-hash of every object and a content-equality gate | "Every version kept" (N-04, Q-04) | **Cut.** Remove the 30-day delete rule on the working bucket (one Terraform line) and stop deleting. Leave objects where they are | A migration, a rehearsal, a gate and a class of failure (versions expiring mid-copy, the plan's own risk) | Tidier bucket list | High |
| 3 | SLOs with burn-rate alerts, nine objectives | Q-12, Q-14 | **Cut** at this traffic. At about 5 searches a day a p95 has no statistical meaning and burn-rate alerts will page on noise. Replace with a weekly saved query over the request log | Alert tuning, on-call noise | Automated paging on slow weeks | High |
| 4 | Every build through a job row and Cloud Tasks, including tables of a few hundred rows; worker concurrency 4 under a byte ledger; queue raised to 16; background priority with mixer-latency admission; a 200 ms poller per instance with a LISTEN/NOTIFY replacement; a direct-OIDC fallback for small builds; caps of 64 and 20 | C8 (GIL contention between builds and interpretation), Q-02, Q-03 | **Simplify.** Keep small builds inline in `api`, move CSV parsing to `pyarrow.csv` so it releases the GIL (O8), and keep today's async path for large builds. Add `Prefer: wait` as a long poll over the existing operation row, and progress-based `Retry-After` (O10). Trigger to move all builds off `api`: the request log shows interactive answer p95 more than 2 s worse while a build runs in the same instance. The plan already designs two fallbacks for its own small-build path, which says the path is not needed yet | A dispatch hop (0.1 to 0.5 s) on every first build, the background scheduler, the poller, two fallback designs, a dev worker at min 1 (+$40 to $60 a month) and the risk-6 mixer analysis | Isolation from a contention case that the measured traffic rarely produces | High |
| 5 | Two warm `api` instances, CPU always allocated, 2 vCPU, concurrency 40; one always-allocated dev instance "so the nightly benchmark measures the production CPU mode" | O18, Q-01 cold, Q-12 | **Simplify** to min 1, CPU always allocated, 2 vCPU, HTTP startup probe on `/readyz`; dev unchanged. At these volumes scale-out almost never happens, so the second warm instance buys redundancy during deploys that Cloud Run's revision rollout already gives. Trigger for min 2: more than 1% of requests served by an instance under 60 s old, read from the log line | About $90 to $110 a month in prod and $70 to $90 in dev [E from 06 §2's own arithmetic], roughly $2,000 to $2,400 a year | Crash redundancy for the minutes a replacement takes to start | High |
| 6 | Phase 4: public host `api.developmentfinance.org`, ingress opened to unauthenticated with auth in the application, issuer tokens from two issuers with JWKS, API keys copied into `access`, owners on everything, one limiter with `policy.yaml`, security review and penetration test | P-07, Q-09, Q-13, the gateway hop | **Defer.** The website gateway already does keys, quotas and CDN rules and works. Shrink it as routes standardise (one problem shape removes `proxy-codes.json`; committed OpenAPI removes the rewrite). Trigger: a named outside developer or partner needs a key, or the request log shows the gateway hop costs more than 300 ms at p50 on a hot journey | A medium phase, a change of security posture the plan itself flags for owner approval, a pen test, two issuers' key rotation (risk 12) | P-07 stays partly open; the browser keeps one extra in-region hop | High |
| 7 | Phase 5: cards and pages rewritten with owners, `If-Match`, a `page` kind, shares migrated into pages, Library tables folded | Q-13 (medium), N-15 | **Defer.** Add `If-Match` to today's PATCH (the only correctness symptom, A7) and stop Presentation writing `datasets.artifact_reference` (P-13). Trigger: owners are needed because phase 6 of this list (access) happens, or listing one's saved work is asked for by users | A medium phase and a rehearsed migration of about 300 shares | Owner model and a cleaner card store | High |
| 8 | Phase 9 and 06 §8 steps 2 and 4: one frozen interpretation context replacing the 56-parameter functions; splitting the 207-field `ResolveState` into per-phase results; re-keying the model bank first | P-12 (medium) | **Defer** with a trigger: the Search fix-to-feature ratio stays above 3 for a quarter after the lean programme, or a planned feature cannot land without adding to `ResolveState`. Keep step 1 (bounded reads, `accepted`, memo) and step 3 (delete the resubmit and promote assemblers once edits read stored definitions). Keep O3 | A large, open-ended item; 4,401 tests at risk (A19 §6b) | Cleaner internals; no user-visible gain claimed | High |
| 9 | Nightly benchmark protocol: 60 questions, 20 parsed requests, 10 refinements, datasets at three sizes, Explorer documents, 20 nodes, cold and warm, JSON and SSE, concurrency sweep with a 250k build, cold-start revision, JSON baselines, 20% p95 gate | Q-01, Q-02 regressions | **Simplify** to a 20-question and 5-dataset script run on demand and weekly, with production log lines as the source of truth. Dev runs in Montreal against a mixer with a federation hop (K-03), so a dev p95 gate measures dev | A new flaky nightly gate on top of an eval gate that passes 10 of 30 runs; the dev always-allocated instance | Early warning of regressions before prod logs show them | High |
| 10 | Database merge into one `dfo` database with six schemas | P-13, P-16, AD-5 | **Simplify.** Add the memo table (and the job columns you need) to the existing Datasets database. Leave Presentation's database alone until cards are touched. A new schema per new table is fine; moving existing tables is not needed by any scenario | A migration of 27 plus 9 tables, cross-database rewiring, coupled migration jobs | One pool instead of two in Presentation | High |
| 11 | Edge cache of answers (`GET /v2/answers?q=` with `Cache-Tag`, purge by engine build, Logpush extension), and the two unverified Cloudflare assumptions (tag purge on the plan, no `Accept` variance) | O14, Q-01 repeats, Q-04 | **Defer.** The Postgres memo answers repeats in 0.1 to 0.2 s at the origin. At 5 searches a day the edge hit rate on answers is near zero. Keep immutable `Cache-Control` on version bytes, which costs nothing. Trigger: answer volume above about 1,000 a day or a link that goes viral | Purge-by-tag plumbing, two risks (8 and 9), the `Accept` workaround | 0.1 s instead of 0.2 s on repeats | High |
| 12 | Release and admin job consolidation: 8 jobs, 6 schedules into one `release` job and one `admin` job with four subcommands; memo expiry and job GC moved into the release job | P-15, P-16 | **Defer.** Delete a job when the feature it serves is deleted (for example `presentation-migrate` with the share import route). Do not redesign working schedulers | A medium rework of the graph release path, which the plan calls sound (G-06) | Fewer moving parts on a diagram | High |
| 13 | Graph surface rewrite: routes 14 to 19, model document as a release artefact, builder and serving halves split | P-03 (Explorer), N-12 | **Simplify** to O5 (build the schema and usage documents before ready) and an immutable per-release URL for the one Explorer document if cheap. Leave the routes. 28 page views from 7 visitors in 16 days | Most of a medium sub-phase; Graph tests are 70% adapter, 15% die under a new contract (A19) | A tidier Graph contract | High |
| 14 | Cloud Trace with W3C `traceparent` through website, ai harness, worker, Gemini, Jev and Data Commons; `Trace-Id` and `Server-Timing` on cached responses; metrics catalogue | O21, Q-12, Q-14, P-15 | **Simplify** to one structured log line per request with per-upstream-call timings (stage, model, latency, hedged, cut, memo hit) into the existing BigQuery log link. That is what answers A18's open questions. Trigger for tracing: a question the log line cannot answer, most likely the Studio turn split, which belongs in ai first | Instrumenting four services and three upstream clients | A waterfall view per request | Medium-high |
| 15 | CI gates: `oasdiff` against the last tag, Schemathesis, route budget, every documented example run against dev, API calls per MCP tool call on the eval corpus, cache-header matrix | P-02, P-14, Q-06, Q-07 | **Simplify.** Keep "GET changes nothing" (as a ratchet), "stream result equals buffered body", the invariant grids and the eval gate. Cut `oasdiff` and the route budget until there is an outside caller or a stable declaration; cut Schemathesis (cost and flakiness against a gate that already passes a third of the time); measure calls per tool call once, not in CI; reduce the cache-header matrix to a handful of route-class asserts | Four gates to build and keep green | Machine checks of contract drift that only first-party code would trip | Medium-high |
| 16 | import-linter layers and independence contracts plus a rule-owner test, across a codebase with a 12-package cycle, a 61-module cycle and an 84-module strongly connected component; phase 8 exit is "contracts pass with no exceptions" | P-06, P-12, P-13, Q-10 | **Simplify** to one forbidden contract as a ratchet (FastAPI, Starlette and Google SDKs out of the facet, held-back, units and identity modules) and delete the duplicate rule copies directly (P-06's real fix). Defer layer and independence contracts until the cycles have gone by deletion | Weeks of cycle breaking done for the linter's sake | A machine-held architecture diagram | Medium-high |
| 17 | Configuration from 289 settings to about 40 with a generated reference page and `policy.yaml` | P-11, P-14, Q-12 | **Simplify.** Validate settings at start (cheap, catches the real failure). Delete settings when their surface or flag dies. No target count | A sweep through 289 names | A short settings page | Medium |
| 18 | Identity version 2 with a new `ds_` prefix, preview `ds_` ids in phase 1 that are mapped again in phase 2, map from `spec_`, preview `ds_` and `ops_` | Q-05 (high), I-02 | **Keep the fix, simplify the form.** Fix the identity so it does not hash graph state, keep the `spec_` prefix with an identity version, map old ids once on read and in one backfill, rehearse once on a snapshot. Do it before the data path ships so no preview ids exist. The prefix rename touches every consumer, every fixture and every doc for no scenario | One id form, preview-id machinery, a second mapping pass | A cleaner name | Medium |
| 19 | MCP server moved into the `api` process, seven tools, guides as files | Q-15, P-09, AD-4 | **Simplify.** The gain is in the API offering one-call data with facts and a brief answer; once it does, data-mcp shrinks from about 15,000 lines to a thin client wherever it lives. Shrink it in ai first; move it only if the thin client is then smaller to move than to keep. Keep `/mcp` as an edge route either way | A coupling of MCP spec churn to API releases; a migration of tool tests | One deploy unit and one in-region hop (20 to 60 ms against a 38 s Studio turn) | Medium |
| 20 | Datasets file bytes and renderings streamed by `api` from canonical Parquet and cached at the edge; signed URLs removed from the main path | AD-6, AD-11, Q-04 | **Defer** with item 6 (it needs the public host). Keep the Files door and apply O11 (sign for 5 minutes, reuse for 4). Return the URL in the one-call facts response | Streaming render code and two flip conditions | One hop on downloads, which number 17 in 90 days | Medium |
| 21 | Memo with four kinds (answer, model call, extraction, exclusion), engine-build hash of code and prompts at image build, 7-day expiry, purge drill per release | O2, Q-01 repeats | **Keep, simplify.** One table, kinds answer and extraction first; store only complete, agreed answers (that rule is right); key on release and a hand-bumped engine version rather than a hash of all interpretation code, which with daily deploys turns the memo over every day | One kind, a build-time hashing step | Automatic invalidation on any code change (replaced by discipline plus the agreed-answer rule) | Medium |
| 22 | SDK 1.0: Python and TypeScript types generated from OpenAPI, thin hand layer, a last 0.x warning release | P-09, Q-06, N-11 | **Defer** until PyPI or npm downloads show non-team users. Meanwhile delete SDK workarounds as each route improves (`strict-fields.json`, recovery ladder, second Search call) | A medium phase in two languages | Typed clients for developers who are not known to exist | Medium |
| 23 | One request budget and structured concurrency for every request class (read 10 s, write 10 s, MCP 44 s, version wait plus 1 s) | P-03, C19 | **Simplify** to the answer path, which already has `RequestBudget` (G-16). Other classes keep today's timeouts until one is shown to stack | Platform plumbing across all routes | Uniformity | Medium |
| 24 | Clause markers with CI failing when any of 488 clause rows names no test | P-14, Q-11 | **Simplify.** Markers on new and changed clauses only; no CI failure for the 421 untested rows | Writing or waiving hundreds of tests to satisfy a gate | A complete clause-to-test index | Medium |
| 25 | Answer projection and five-event stream (brief and full views) | P-04, Q-01, Q-15, Q-17 | **Keep.** It is a mapper over the kept engine, the eval gate can prove it through one 42-path adapter, and it deletes the most consumer code per week spent | | | High |
| 26 | Step 0 latency fixes (O1, O5, O16, memo) and the log line | Q-01, Q-16, P-03, P-15 | **Keep, and do them first** | | | High |
| 27 | Ratchet tests and seams: "GET changes nothing", answer view for eval checks, wire-assertion helper | Q-04, test portability | **Keep.** Cheap and they make every later change cheaper | | | High |
| 28 | Folding spec-kit into apis | P-09, Q-06 | **Keep, and move it from phase 8 to week 1.** It is mostly file moves and it removes the cross-repo lockstep that makes every other step expensive | | | High |

Counts: cut 3 (items 1 to 3), defer 7 (6, 7, 8, 11, 12, 20, 22), simplify 14 (4, 5, 9, 10, 13 to 19, 21, 23, 24), keep 4 (25 to 28). Items 18 and 21 keep the capability in a simpler form and are counted as simplify.

## 3. Lean programme

In order, with rough relative sizes (1 unit is about one engineer-week [E]):

1. **Day one: the key-table query and per-route caller counts** (under 1). This decides whether any compatibility work is needed at all.
2. **Latency step 0** (3 to 5): bound and hedge graph reads; build skills, schema, usage and UN terms before ready with an HTTP startup probe; `accepted` event; quantity read before recall (O3); min 1, CPU always allocated, 2 vCPU; the request log line with per-upstream timings. The quick wins that survive (1, 3, 5, 10, 14, 15 from `03-problems.md` §5).
3. **Durable memo** (2 to 3): one Postgres table in the existing database for complete, agreed answers and extraction readings, keyed on release and engine version, without the UTC day unless the question has a relative date.
4. **spec-kit into apis, OpenAPI committed with error responses** (1 to 2). Every later step is then one repo.
5. **Identity fix** (4 to 8, uncertain): identity stops hashing graph state; old ids map once; one snapshot rehearsal. Ship before the data path so no consumer stores an id twice.
6. **Agent data path on the existing service** (4 to 8): one call returning version, stored facts (series summary computed at build), labels and a file URL; `Prefer: wait` long poll and progress `Retry-After` on the existing operation row; cancel; one problem shape with `action`; pure reads for these routes; `pyarrow.csv` for builds. Then delete from ai the frame store, definition store, mint ledger, early-mint settle and most refusal mapping; shrink data-mcp to a thin client.
7. **Answer projection** (4 to 8): brief and full views, five-event stream, stream equals buffered; eval checks through the answer view. Website `view.ts` and ai digests move to it; delete the resubmit and promote assemblers once edits read stored definitions.
8. **Route-by-route clean-up** (ongoing, 2 to 4): fix the remaining writing GETs, add `If-Match` to card PATCH, stop Presentation writing Datasets tables, delete v1 routes and settings as their consumers move, each in a single PR set.

Total about 20 to 35 units against the plan's 40 to 90 plus phase 9.

Deliberately left undone, each with its trigger in the table: public host and in-app auth, owners and the API limiter, cards and pages rewrite, SDK 1.0, database merge, bucket merge, job consolidation, every-build-on-the-worker, edge-cached answers, streamed renderings, MCP move, Cloud Trace, SLOs, nightly benchmark, import-linter layers, config target count, phase 9.

## 4. The question sections

### Q3. Is a v2 needed at all?

The plan's own "fix in place" row (07 §11) is drawn too narrowly: it forbids new routes and projections, so of course it "leaves P-01, P-02, P-04, P-05". A fair fix in place adds new resources and representations to the running service route by route, which is exactly what the plan does under the name `/v2`, minus the programme around it.

What a fair fix in place fixes:

- P-01 mostly: a version resource with stored facts, one job protocol with wait and cancel, reads that write nothing.
- P-03: all of step 0 plus the memo. The plan's latency gains are almost all here.
- P-04: the brief projection is a new representation on the answer route.
- P-05 mostly: `Prefer: wait`, idempotent create, cancel, `Retry-After` from progress.
- P-08: one problem shape with `action`, adopted per route.
- P-10: the identity fix and immutable version rows.
- P-09 and P-02 largely: spec-kit folded, OpenAPI committed and true.
- P-15: the log line. P-16 and P-06 partly, by deleting dead routes and duplicate assemblers.

What it leaves: P-07 (policy in the gateway), P-13 and P-12 (package shape and god functions), P-11 partly (platform plumbing on routes not touched), P-14 partly. All are medium or low except P-07, and P-07's harm is to Q-13 and Q-09 (medium) and to outside integrators who are not known to exist.

My choice for this team: fix in place, adding new routes where a resource is new. Whether those routes sit under a `/v2` prefix is a naming choice, not a programme. The reason is that the high-ranked scenarios are met by about a third to a half of the work, the rest of the plan buys structure for callers and scale that the evidence does not show, and a small team running ten phases on a ten-week-old codebase with 1,492 commits of churn will be overtaken by its own product changes before phase 5.

Evidence that would change my mind: the key query or PyPI and npm statistics show real outside users; a partner or funder needs a public, keyed API with a change policy; or two or three route conversions show that each still needs coordinated changes in the gateway, ai and the SDK so that the per-route overhead exceeds a single cut.

### Q4. Rewrite versus refactor

Rewritten that should only be adjusted:

- Cards resource layer: add `If-Match` and stop the cross-database write; leave the store.
- Edge and public policy: leave it in the gateway and shrink it; do not rebuild it in the API.
- SDK transport and core: delete workarounds as routes improve; do not regenerate in two languages for unknown users.
- Graph routes 14 to 19: warm and cache; do not redesign.

Refactored that should be left alone:

- Platform consolidation of ETags, timeouts and recheck loops across every surface. Touch only what the new routes use.
- Graph release builder split into serving and builder halves. The plan calls the builder sound (G-06).
- Job and schedule consolidation, and the database and bucket merges.
- Breaking every import cycle to satisfy linter contracts.

The interpretation pipeline should be touched only at the edges: bound reads, `accepted`, the memo, the early quantity read, and deletion of the resubmit and promote assemblers once edits read stored definitions. Leave the context object and the `ResolveState` split behind the trigger in item 8. The plan's own evidence (A19 §6b: 4,401 tests die in a pipeline rewrite; 1,846 depend on a prompt-keyed bank) argues for leaving it, and nothing on the latency path needs it.

### Q5. Migration weight

Sized for a public API with many callers, and shrinkable for three first-party repos owned by the same team:

- Ten steps with "one consumer moves at a time" and "every step can be reverted by configuration". Replace with a cut per capability: one coordinated set of PRs across apis, ai and website, merged and deployed on the same day, v1 route deleted in the same set. Revert is `git revert`.
- Two-week shadow comparison. Cut.
- 12 months of 410s, an eight-week SDK window, a deprecation release, six months' notice. Cut, after the key query.
- Preview ids mapped later. Cut by ordering the identity fix first.
- Security review and penetration test. These exist only because of the public host; defer with it.
- Parity of the eval gate through two contracts on one release. Keep, but only for the answer projection, and only for the days the two exist.

Keep: one snapshot rehearsal for the identity map (irreversible for stored definitions) and, if cards are ever migrated, one for shares (public links). Keep permanent redirects for share and embed links and old ids.

Can be done as a hard cut on one day: the MCP tool switch (`/mcp` stays the address), the Studio harness switch, the website's switch to the new answer projection, deletion of each v1 route once its first-party callers moved, and removal of ai's frame and definition stores (they are copies; the plan already says they need no migration).

### Q6. Sequencing against the in-flight reorganisation

There is double work. The reorganisation moves files now; the target then deletes or re-splits many of them: the Datasets doors, tiers, pins, exports and maintenance; the Presentation and Skills surfaces; `graph_generation`; the graph builder and serving split; `dfo_platform`'s domain content. Moving code that the plan will delete is wasted work, and moving it into a layout that the plan then re-cuts (`datasets` versus `build`, `graph` builder versus serving) moves it twice. The plan only says the boundaries "can inform" the reorganisation and that a module's move should land "before the phase that changes its behaviour", which does not prevent either case.

Recommendation: finish the reorganisation only for code the lean programme keeps unchanged (materialise and the build core, the analysis engine, the graph release builder, the rule modules), and freeze moves of anything on the deletion list. Under the lean programme far less is deleted or re-split, so the clash mostly disappears. Write no import-linter contract against an intermediate layout.

### Q7. The reverse: under-built

- The eval gate passes 10 of 30 recent runs (A19 §5) and is the gate for almost every step. "Fix flaky shards in step 0" is one line. Without a gate that is green when behaviour is unchanged, every step here, lean or full, either stalls or merges blind. This deserves real time first.
- Whether 30 s graph reads happen in production at all is unverified (A18 §7: they may be dev artefacts). Read 30 days of Cloud Logging before sizing anything else; O1 is cheap enough to ship anyway.
- Cost per anonymous answer (Q-14 ceiling unset) while about half of Studio sessions are guests. Any widening of anonymous access needs a model-call budget first.
- Answer quality: 25% of searches end `no_data` and the nightly eval has 167 unmarked failing checks. The owner may feel this more than latency; the plan is silent on it by scope.

## 5. Three cuts I am surest of

1. **Compatibility ceremony** (item 1): shadow traffic, 12-month 410s, SDK windows and deprecation releases for callers the evidence says do not exist. Run the key query instead.
2. **Bucket merge** (item 2): a backfill, a re-hash and a gate to achieve what removing one 30-day delete rule achieves.
3. **Every build through the job queue** (item 4): a dispatch hop, a background scheduler, a poller, a LISTEN fallback and a direct-call fallback, at a traffic level where concurrent builds and answers rarely meet. Release the GIL with `pyarrow.csv` and keep small builds inline.

## 6. Three things examined and worth their weight

1. **Bounded, hedged graph reads and warm-before-ready** (O1, O5): days of work for the largest tail and cold-start gains in the evidence.
2. **One call for data with stored facts, plus `Prefer: wait`** (O13, O15): the biggest cut in agent round trips and the biggest deletion of consumer code (ai frame store, definition store, mint ledger, poll loops).
3. **The answer projection over the kept engine, proved by the eval through one 42-path adapter**: it attacks P-04, the cause of the website's and ai's largest mappers, without touching the pipeline, and the plan's choice to keep `Spec` and the request models internal is right.
