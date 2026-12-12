## Verdict: GAPS_FOUND

Design under test: `drafts/05-target-contract.md` (05) and `drafts/06-target-architecture.md` (06). Appendix written to `drafts/appendix-b-walkthroughs.md`.

Marks. Scenarios: 1 pass (Q-07), 11 pass with a named dependency, 4 unproven (Q-02, Q-04, Q-09, Q-11), 1 fail (Q-03). Needs: 5 pass, 8 pass with a named dependency, 2 unproven (N-07, N-12), 1 fail (N-02). Hard cases: 3 defined (c, j, k), 11 partly defined, 2 not defined (m, n).

Severity scale: **H** breaks a high-ranked scenario (Q-01, Q-02, Q-04, Q-05, Q-08, Q-15); **M** breaks a medium one; **U** undefined behaviour; **C** clarity.

## 1. Scenario marks that are unproven or fail, and dependencies outside the design

**S1. Q-02 first-build p50 of 5 s does not follow from the numbers. H.**
Evidence: 05 §6c table ("7.2 s at 10 members ... plus 0.1 to 0.5 s dispatch", target 5 s); 06 §9 table row O6 credits "0.3 to 1.5 s on a cold build after a search" to Q-02; 06 §6 says the graph read cache is "in process, one per instance"; 06 §1 rule 1 puts every build on the worker. A18 §2c: about a third of door time is CSV parsing. Arithmetic: 7.16 s less about 2.1 s of parsing, plus dispatch 0.1 to 0.5 s, poller wake up to 0.2 s and hops, gives 5.3 to 5.7 s. The O6 gain cannot reach the worker, which has its own cache. 05 also quotes 15.1 s "at 44 [members]" for builds under 100,000 rows; A18 §2c measured that figure at 250,000 rows.
Change: in 06 §9 drop O6 from Q-02 and state the arithmetic; either set the first-build p50 at 6 s or name the saving that reaches 5 s (for example seeding the worker's member read from the head row). Correct the 15.1 s label in 05 §6c.

**S2. Q-02 stored-version p50 rests on the 15-minute head check. H.**
Evidence: 05 §6c "a fingerprint read only when the last check is over 15 min old"; 06 §9 agent table "p50 0.1 to 0.2 s, p95 1.2 s". A dataset not read in the last 15 minutes pays a 0.5 to 1 s Data Commons read; the share of such reads is not estimated. With a slow mixer the cap of 2.5 s sets p95 at about 2.6 s, over the 1.5 s target. The fingerprint read has no hedge stated.
Change: in 06 §7 hedge the fingerprint read like other graph reads, and state the expected share of reads over 15 minutes old, or serve the stored version at once and check the fingerprint after the response (CPU is always allocated).

**S3. Q-02 and Q-15 tail: worker cold start and large builds. H.**
Evidence: 06 §2 worker min 1, max 4, concurrency 4 "under the byte ledger"; K-19 gives a 1,440 MiB ledger at 480 MiB per build, so about three concurrent builds per instance, not four; 06 §9 "instance ready 6 to 20 s". A burst of more than three or four builds starts a worker cold. Interactive large builds (up to 1,500 s) can fill every slot, and only background work is held back from the last slot (06 §7).
Change: in 06 §7 reserve one slot per worker for builds under the synchronous estimate, and state the ledger-bound concurrency; carry worker cold start as a named risk with its measurement.

**S4. Q-03 cancel is unavailable to anonymous callers and to agents. M.**
Evidence: 05 §5 Job "Cancel (route 13) is open to the credential that started the job"; 05 §1 rule 6 "Reads need no credential", so builds are started anonymously; 05 §4 MCP tool table has no cancel. Q-03's source is "an analyst or agent".
Change: let any holder of the job id cancel a job nobody else has joined (the id is a ULID with 80 random bits, the same trust the card id gets), and add `cancel: true` to `get_data` when given a job id.

**S5. Q-04 read routes still write, and the 90% file hit ratio has no mechanism. H.**
Evidence: 05 §1 rule 2 and §7 "Reads change nothing" name the answer route's dataset inserts, memo fills, the limiter and (points for the coordinator 6) `last_used_at`. Q-04 target is zero read routes that write. 05 §1 quickstart returns rows from `POST .../versions` (class N, never edge-cached), and 05 §5 Version lets the rows URL vary by `format`, `layout`, `columns`, `group_by` and `totals`, each a separate edge key.
Change: in 05 §6c answer a stored version requested with a file `Accept` by `303 See Other` to the immutable rows URL (one hop, then edge hits), and make the quickstart use it; in 06 §16 add the hit-ratio estimate as a risk with Logpush as the measurement; ask the owner to accept content-addressed dataset inserts as outside Q-04's count.

**S6. Q-05 rendered bytes can change under an unchanged `cv_`. H.**
Evidence: 05 §1 rule 3 "A version URL returns the same bytes for ever"; 06 §7 Rendering "Other formats, layouts and column choices are rendered by `api` as a stream ... never written by the API"; 06 §5 still lists a `rendering` table; 05 §8 tests only canonical rows against `cv_`. A10 §7 and P-10 record this failure today (a layout changed under a stable version).
Change: put a renderer version in the rows URL and the strong `ETag` (for example `r=1`), with golden byte vectors per format in CI; any renderer change moves the version. Remove the `rendering` table from 06 §5 or say what it holds.

**S7. Q-01 and Q-17: repeat-wording p95 on every instance depends on memo state the design flushes. H.**
Evidence: 06 §6 memo key "release, engine build"; 06 §6 "The engine build is a hash of the interpretation code, prompts, model names and answer-changing settings"; 06 §8 "Write the memo after the response"; memo stores only "answers whose samples agree". Every release and every deploy that touches `interpret` empties the memo and the edge keys; concurrent first repeats run cold; disagreeing answers are never stored. 05 §6a quotes "memo service time 1 to 4 ms [M, A18 §2a]", which is today's in-process cache, not a Postgres read.
Change: in 06 §6 state the release cadence and its effect on hit rate, add single flight for an answer key in flight, and relabel the 1 to 4 ms figure as in-process [M] and the Postgres read as [E] 2 to 10 ms.

**S8. Q-01 first-event tail under load. H.**
Evidence: 05 §7 "Each instance caps concurrency per class with a queue of up to 2 s"; 06 §8 "Emit `accepted`" after "Normalise the input. Look up the memo." If the class queue sits in middleware, `accepted` can wait 2 s, against a p95 target of 0.5 s.
Change: in 06 §8 state that admission to the answer class happens after `accepted` is flushed, or that the queue wait counts against the first-event objective.

**S9. Q-01 complete-answer p95 and the 15 s hard stop change answers. H.**
Evidence: 06 §8 one 15 s deadline; 06 §9 O4 "Adopted later"; A15 via 02 Q-01: no-result answers p99 36 s in the engine; A18 §2a golden cases 19 to 34 s cold. Today these finish; under a 15 s stop they become `partial` or `timed_out`. Neither document states the effect on the eval gate.
Change: add to 06 §16 a risk "answers that take over 15 s today change outcome", measured by running the corpus with the 15 s budget before step 1 merges.

**S10. Q-08 errors outside the application have no problem body. H.**
Evidence: 05 §7 "Every `429` and `503` carries `Retry-After` and a problem body"; 05 §7 "Cloudflare's per-IP rule stays as a flood guard"; 06 §3. Cloud Run front-end and ALB errors also bypass the application. 07 answers removed `/api/v1` routes with `action: upgrade`, outside `retry`, `fix`, `stop`. 05 §6h gives `410 version_withdrawn` action `stop` with a `replaced_by` the caller should follow.
Change: configure the Cloudflare rule's custom response as `application/problem+json` with `Retry-After`; state in 05 §7 that a non-problem 5xx means `retry`; change 07 to `action: stop` with `next` naming the v2 request; make `version_withdrawn` action `fix` when `replaced_by` is set.

**S11. Q-09 interactive p95 under saturation is unmeasured, and waits hold slots. M.**
Evidence: 06 §2 `api` concurrency 40 (today 80), max 5; 05 §7 `Prefer: wait` default 25 s, maximum 60 s; 05 §6a streams up to 15 s. Five instances admit 200 open requests, and waiting requests count against Cloud Run concurrency whether or not they hold a database connection.
Change: in 06 §7 count held waits in the per-class caps and say what a caller gets when the wait class is full (a `202` at once); size concurrency from the concurrency sweep before the website moves.

**S12. Q-11 has no per-invariant test list. M.**
Evidence: 06 §13 maps invariant families to modules, not tests; 06 §4 "every documented example run against dev" follows merge.
Change: add a column "pre-merge test" to 06 §13 and fail CI when an invariant has none.

**S13. Q-13 retried MCP `chart` creates a second card. M.**
Evidence: 05 §4 "Annotations mark ... every tool as `idempotentHint`"; 05 §7 `Idempotency-Key` is optional.
Change: the `chart` tool sends an `Idempotency-Key` derived from owner and request body, or drops `idempotentHint` from `chart`.

**S14. Q-16 partial answers and cut reads can be cached publicly. M.**
Evidence: 05 §5 Answer "A part cut by the 15 s budget sets `partial: true`, and the answer is not memoised"; 05 §4 route 3 is class R; 05 §3 header `public, max-age=300, stale-while-revalidate=3600`. Options (route 7) and nodes (routes 14 to 16) are class R and have no partial field. A16 lesson 6: never cache failures or cut reads.
Change: in 05 §7 send `no-store` on any response built from a cut read, and add `partial` to options and node responses.

**S15. Q-17: the same question can differ between delivery modes across a release or a rollout. M.**
Evidence: 05 §5 Answer "The same question under the same release and engine build gives the same body, whether from the edge, the shared memo or a fresh run"; the edge key is the URL alone (06 §3), and a fresh run after a memo miss samples Gemini again.
Change: weaken the sentence in 05 §5 to "a stored answer is served the same from the edge and the memo", and purge answers by release tag on a release flip, or add `release` to the cache key by redirecting `GET /v2/answers?q=` through the current release.

**S16. Q-14 sets no ceiling. M.** The design records cost but leaves the ceiling to a later owner decision (05 §10). Change: name the date and owner of the ceiling decision in 06 §12.

**S17. Q-12, Q-06, Q-10 rest on work outside this document set.** Cloud Trace and probes (infra), v2 stability and SDK generation, and five refactoring steps. Severity M each if they slip. Change: none to 05 or 06; keep them as exit tests in 07.

## 2. Need marks that are unproven or fail

**N1. N-02 refine: measure changes and ambiguous-name alternatives. M.**
Evidence: 05 §4 `refine` description lists "measure"; 05 §5 Dataset "A shape change refuses `edit_changes_shape` (I-06)", and the shape holds the measure. 05 §6i shows `entity_ambiguous` alternatives as `edit: {"set": ...}` inside a `no_data` part that names no dataset, while 05 §5 lists only `set` and `text` in an edit, with no base.
Change: remove "measure" from the `refine` description and say a measure change is a new question; for a refused part, store the partial definition and name its dataset in the part, or put `base` inside each alternative's `edit`.

**N2. N-07 derived build with unbuilt inputs is not defined. M.**
Evidence: 05 §5 Dataset "An input that names a dataset follows its newest version"; 05 §6f build "Stored input frames, the pure engine on the worker". No text covers an input with no stored version.
Change: one sentence in 05 §5: a derived build first builds any input with no stored version in the same job, and the job's progress counts both.

**N3. N-12 checks have no budget or job form. M.**
Evidence: 05 §5 Release "Checks (route 19) take up to 2,000 candidate rows"; 06 §8 "read 10 s, write 10 s"; A12 §4.5 gives the website a 5-minute check limit today.
Change: give route 19 `Prefer: wait` and a job like route 8, or state a measured p95 for 2,000 rows.

**N4. N-03b full facts are unbounded. U.**
Evidence: 05 §5 Version "The brief view lists at most ten series, then `series_total` and a `next` link", with the example `next` pointing to `run_steps`; A11 §5.4 cites 25,000-series CRS frames.
Change: page `series` in the full view with `page_size` and `page_token` as 05 §7 Pagination defines.

**N5. N-08 outside agents lose `chart`, and the PNG renderer has no home. M.**
Evidence: 05 §7 "With no credential a caller is in the anonymous tier, which may call every route except card writes and keys"; 05 §4 `chart` calls route 20; 05 §9 OAuth only "if MCP clients outside DFO need delegated user access". Today outside MCP clients chart through client-minted write tokens (A11 §4). 05 §4 route 22 `Accept: image/png`; 06 §4 modules name no image renderer and 06 §2 costs none.
Change: state in 05 §3 how an outside MCP client sends a key (an `Authorization` header in the client's MCP configuration), or admit guest-like anonymous cards with a daily allowance per address; place PNG rendering in 06 `cards` or `http` with its CPU budget.

**N6. N-10 non-definite answers and the job wait in `get_data`. U.**
Evidence: 05 §4 `get_data` "3 when given a question, then 8 ... or 12 given a job" with no wait for route 12 and no rule for `candidates`, `mixed`, `no_data` or `declined`.
Change: one paragraph in 05 §4: `get_data` with a question builds only a single definite part and otherwise returns the answer's brief view; on a job id it waits the remainder of the 44 s budget less 3 s.

**N7. N-15 published listing and topic filters. M.**
Evidence: 05 §4 route 21 `published=true` lists every owner's published cards; no role restricts publishing. A12 §7 Library pages are staff-published with topics in the website database; 05 §4 route 21 filters by `kind`, `source`, `since`, `q`.
Change: let `published=true` list only cards published by a first-party owner, or add an `editor` claim required to set `published`; state that topics stay in the website and the Library reads cards by id.

**N8. N-05 counts by place. C.** The website's `/data` page reads `catalogue?place=` today (A12 §6); the release document carries totals only (05 §5 Release). Change: add counts by place to the release document or name `GET /v2/nodes/{place}/members?relation=variable` as the read.

## 3. Hard cases not defined or partly defined

Each is detailed in the appendix. Severity U unless noted.

1. (a) `entity_ambiguous` alternatives cannot be applied (see N1); MCP `get_data` on `mixed` undefined (see N6).
2. (b) Relative dates: 05 §3 header carries `stale-while-revalidate=3600`, which serves the previous day's answer after midnight; 06 §3 says `s-maxage=300` with no midnight cap; the memo cannot know a question is relative before extraction (06 §8 looks up the memo first). Change: send `stale-while-revalidate=0` on answers with a relative date, align 05 §3 and 06 §3, and state in 06 §6 that the memo is looked up under both keys or that the dated key is written beside the undated one.
3. (c) Which refusals an edit returns and which only a build finds. C. Change: one sentence in 05 §5 Dataset.
4. (d) Repeat after a failed job: 06 §7 "inserts or finds the job row keyed by dataset and fingerprint" may find the failed row. Status during transient retry waits of 60 s and 900 s undefined. Change: 05 §5 Job: "a terminal job is never joined; a repeat starts a new job", and the job shows `queued` with `retry_at` during a retry wait.
5. (e) Joiner cancel, starter re-post and priority on join undefined. Change: state that a cancel by a non-starter answers `403`, a repeat by the same credential is not a join, and an interactive joiner raises the job to interactive.
6. (f) The wait `get_data` uses on a job id (see N6).
7. (g) Takedown does not reach derived versions or fixed cards, and browsers keep `immutable` copies. I-19 requires a revoked base to revoke derived downloads. H (Q-04, Q-05 artefacts and I-19). Change: 06 §3 `Cache-Tag` on a derived version includes its input `cv_` tags; 05 §5 Card: a card fixed on a withdrawn version answers `410` naming the replacement; 05 §8 states that private caches may hold a withdrawn version until its `max-age`.
8. (h) `members.count` in `GET /v2/datasets/{id}` moves at once while `latest` lags, with no field saying the latest version predates the release. Change: add `release` to `latest` in 05 §5 Dataset.
9. (i) Bulk move of a guest's cards and listing them with a user token. Change: `POST /v2/cards/claim` is a new route; the smaller change is to let `GET /v2/cards?owner=guest_...` accept a user token whose `guest` claim names that owner, and state that an owner change is not a revision.
10. (l) Edge caching of partial answers, options and nodes (see S14).
11. (m) Not defined. Deploys: drain of old instances, the five-instance cap shared across revisions (06 §2), and memo and edge flush on a new engine build. Change: add a "Rollout" paragraph to 06 §10 stating Cloud Run's drain, a `max_instances` headroom of at least two during rollout, and that streams and long polls are retried by the client.
12. (n) Not defined. Derived dataset refresh when an input moves (see N2); whether the release job refresh reaches inputs of a derived dataset a live card draws on. Change: 06 §2 release job refreshes the inputs before the derived dataset.
13. (o) The field that "says so" is not named; I-66 and I-42 failures of a live card's newest version are not covered. Change: 05 §5 Card adds `drawn_on.fallback: {"reason": ...}` and applies the fallback to any I-42, I-66 or I-67 failure.
14. (p) `/api/v1` after removal: 05 §7 says "a removed thing answers `410`", 07 says `410` with `action: upgrade` and permanent redirects for file and share links, and 06 names no unit to serve them once the website gateway is deleted. `ocv_` ids whose rebuilt bytes differ have no `cv_`. 05 §7 says the old-id map is "written once" while 07 maps on read first. Change: 06 §3 names the website (or the `api` service on the apex path) as the permanent redirect owner; 05 §2 states the answer for an unmappable `ocv_`.

## 4. What the design makes worse or newly risky

Beyond 05 §10 and 06 §16.

**W1. Postgres is on the critical path of every origin request. M.** 06 §3 "One Postgres upsert per origin request"; key lookup and memo lookup also hit Postgres; the instance is zonal with no HA and shared with the website and ai (A17 §3). Today Search answers without Postgres. A database fault now takes down every origin route, and a flood against one key serialises on one counter row. Change: 06 §3 state that the limiter fails open to an in-process counter and that memo lookup is skipped after 50 ms on error.

**W2. The Studio harness can act as any user, including issuing keys. H (security).** 05 §7 "Both sign subjects in the website's account namespace"; 05 §4 route 25 `POST /v2/keys` caller "owner (user token)". A compromised ai service can mint long-lived keys and withdraw cards for every user. 06 risk 12 covers only outages. Change: issuer tokens carry a `scope` claim; Studio tokens are limited to card writes; route 25 accepts only website-issued tokens.

**W3. Anonymous GETs write permanent rows, and anonymous builds create permanent versions. M.** 05 §5 Answer "Every dataset an answer names, candidates included, is stored"; 05 §5 "A dataset is never deleted"; 05 §9 "Every version is kept". Random questions from bots grow `datasets.dataset` without bound; anonymous builds up to 2,000,000 rows are kept for ever. Change: store answer-named datasets in the memo and write the `datasets` row at first version request or card create (today's "first durable use", I-11), and give anonymous builds a lower row ceiling.

**W4. Guest identities are self-issued, so per-owner allowances can be reset. M.** 05 §5 Card "Each owner may create 500 cards a day"; guests come from a cookie the visitor can clear (06 §3 "the guest cookie"). Change: count guest card writes against the address digest as well as the owner.

**W5. Public answers are edge-cached through a release flip. M.** The edge key is the URL (06 §3) while the release is only in the `ETag`; nothing purges answers on a release flip; 05 §3 adds `stale-while-revalidate=3600`. After a release, callers receive answers naming the old release for up to 65 minutes, while SSE callers get the new one. Change: as S15.

**W6. Halved concurrency with default waits. M.** See S11. Today 80; target 40 with `Prefer: wait` default 25 s on every version request.

**W7. A 15 s hard stop changes slow answers. H.** See S9.

**W8. Outside MCP clients lose card creation. M.** See N5.

**W9. Dev cannot test edge behaviour. M.** 06 §3 "Dev has no load balancer or Cloudflare"; risks 8 and 9 (purge by tag, `Accept` keying) and the nightly benchmark (06 §12, "in dev") run without the edge, so the cache rules that Q-01 repeat, Q-04 and takedown rely on are first exercised in production. Change: add a preview host behind Cloudflare for the edge tests in 06 §16.

**W10. `immutable` one-year responses defeat takedown in private caches. M.** See hard case (g).

**W11. Two hostnames for MCP. C.** 05 §1 `https://api.developmentfinance.org/v2/mcp`; 06 §3 `mcp.developmentfinance.org/mcp`. Change: name one canonical endpoint and redirect the other.

## 5. Simplicity and intuitiveness (sections 1 to 4 of 05)

Each point: what a new reader could not predict, then the smallest change. Severity C unless noted.

1. **Rule 6 is false as written.** "Writes need a bearer credential" but `POST /v2/datasets`, `POST .../versions`, `POST /v2/answers` and checks are open to anonymous callers (05 §7 Authentication). Change: "Card and key writes need a credential. Everything else is open."
2. **Rule 1 and §5 disagree on where a decline sits.** Rule 1: "a `200` answer whose part carries a `refusal`"; §5 Answer: "`declined`, with a `refusal` at answer level". Change: say "answer level" in rule 1.
3. **Rule 2 counts three writes, §7 counts two, the coordinator note adds a fourth** (`last_used_at`). Change: list four named writes once, in rule 2.
4. **Rule 4 "Anything that may run long takes `Prefer: wait`"** but only routes 8 and 12 do; answers (15 s), checks and large row streams do not. Change: "Builds take `Prefer: wait`."
5. **Rule 5 "Every read has two views"** but rows, the model document, OpenAPI and node lists do not. Change: "Every resource read has two views."
6. **`POST .../versions` does several jobs.** It gets a stored version, builds, returns facts or rows by `Accept`, and answers `200`, `201` or `202`. A reader cannot predict when bytes arrive in a `POST` body or why they are not cacheable. Change: a three-row table of outcomes in 05 §4 under route 8, and `303` to the rows URL for a stored version with a file `Accept` (S5).
7. **`POST /v2/datasets` does four jobs**, and its `text` form reads words with a model while §5 says edits make "No model call". Change: move `text` edits to `POST /v2/answers` with `base`, or state that `text` makes one model call.
8. **"dataset" names a definition with no data.** 05 §9 admits the risk. `GET /v2/datasets/{id}` returns no rows. Change: open the glossary row with "A dataset is a definition; its data are versions."
9. **`latest` has four meanings**: the dataset's newest stored version, a window kind, a derive period and a series value. Change: rename the dataset member to `newest_version`.
10. **`as_of` has two meanings**: the UTC day a relative date was read against (answer body) and "show what was current that day" (card query). Change: rename the answer member `read_on`.
11. **`members` has three meanings**: a count in an answer part, a count and list in a dataset, and a node relation with value `member`. Change: rename the node relation `member` to `includes`.
12. **Ambiguity has two outcomes.** I-27 offers `candidates`; 05 §6i shows an ambiguous name as `no_data` with `entity_ambiguous`. A reader cannot predict which. Change: one sentence in 05 §5 Answer: ambiguous names refuse, ambiguous measures offer candidates.
13. **"Nodes have four routes" (05 §9) while route 14 alone has four modes** with different entry shapes. Change: say "one route per resource, route 14 with four modes, each with a fixed shape."
14. **Cache class names and headers differ between documents.** 05 §4: R `max-age=300, stale-while-revalidate=3600`, S "short"; 06 §3: `s-maxage=300`, "Revisable"; `GET /v2/releases/current` is class S in 05 and "Never" in 06. U for the edge. Change: one table, copied verbatim into 06 §3.
15. **Tier names differ.** 05 §7: `anonymous`, `guest`, `user`, `first_party`; 06 §3: anonymous, key, first-party. Change: use 05's four names in 06.
16. **Token lifetime differs.** 05 §7 "at most 10 minutes"; 06 §3 "at most 15 minutes". Change: one value.
17. **Cancel rules surprise.** A caller cannot know whether someone joined before it cancels, and anonymous callers cannot cancel (S4).
18. **`409 job_shared` uses action `stop`** though nothing failed for the caller and the build continues. Change: answer `202` with the job and a note, or keep `409` with action `fix` and `next` naming the long poll.
19. **`410 version_withdrawn` uses `stop` with a replacement** (S10).
20. **Two ids for one job.** The job has a `job_` ULID, and 05 §5 says its "key is the dataset plus its upstream fingerprint". Change: say the key is internal.
21. **`refine` lists measure** (N1).
22. **`GET /v2/releases/current` answers `307`**, so the Explorer pays a hop to learn the release. Change: let `GET /v2` carry the current release id, which it already lists, and point the Explorer there.

## 6. Problem coverage

| Problem                               | Effect                        | Mechanism                                                                                                                                                                           |
| ------------------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P-01 No resource model                | Removed                       | Answer, dataset, version, job resources; reads never build; one job protocol (05 §1, §5)                                                                                            |
| P-02 No authoritative contract        | Reduced                       | One committed OpenAPI with `oasdiff` and Schemathesis; the stream is described only by an `x-sse-events` extension, which generators ignore, so the website still hand-types events |
| P-03 Latency tail and serial steps    | Reduced                       | O1, O2, O3, O5, O13 to O16 adopted; O4 deferred; first build arithmetic short of target (S1)                                                                                        |
| P-04 Engine state as the answer       | Removed                       | 72 fields in two views (05 §5)                                                                                                                                                      |
| P-05 Capacity passed to callers       | Reduced                       | Queue of 2 s, job joins, cancel, `Retry-After`; full queues still answer `503`; anonymous and agents cannot cancel                                                                  |
| P-06 Rules implemented more than once | Reduced                       | One owning module per rule, rule-owner test, import-linter; resubmit assemblers deleted at step 3                                                                                   |
| P-07 Policy and identity outside      | Removed, partly moved         | Keys, limits, cache headers and OpenAPI in `api`; user identity and token issuing stay in the website and the harness                                                               |
| P-08 Outcome semantics spread         | Removed in the application    | `action` everywhere; Cloudflare and front-end errors left (S10)                                                                                                                     |
| P-09 One release unit                 | Reduced                       | Path major, preview then stable, deprecation headers, spec-kit retired, MCP in `api`; preview keeps lockstep                                                                        |
| P-10 Ids on mutable inputs            | Reduced                       | Identity version 2, append-only versions; rendered bytes not covered (S6)                                                                                                           |
| P-11 Opt-in cross-cutting             | Removed                       | Middleware owns auth, limits, budget, problems, cache headers                                                                                                                       |
| P-12 God functions                    | Reduced if steps 2 and 4 land | Frozen interpretation context; per-phase results                                                                                                                                    |
| P-13 Boundaries                       | Reduced                       | Module rules; both cycles end (06 §4)                                                                                                                                               |
| P-14 Prose as spec                    | Reduced                       | Committed OpenAPI, generated settings page, examples in CI; much behaviour remains in 05 prose                                                                                      |
| P-15 No visibility                    | Removed, pending infra        | Tracing, log line, objectives, benchmark                                                                                                                                            |
| P-16 One-off code in the path         | Removed, moved for a while    | Import, share-sample, publish, compositions, skills routes go; the `/api/v1` adapter sits in `api` until removal                                                                    |

## 7. Patterns kept

| Pattern                                             | Kept          | Note                                                                              |
| --------------------------------------------------- | ------------- | --------------------------------------------------------------------------------- |
| G-01 Content-addressed identity                     | Yes           | `ds_` and `cv_`                                                                   |
| G-02 Problem registry                               | Yes           | `retryable` replaced by `action`                                                  |
| G-03 Closed request schemas                         | Yes           | 05 §7                                                                             |
| G-04 Typed outcomes and sentence                    | Yes           | Tokens in the full view                                                           |
| G-05 One function owns a rule                       | Yes           | Rule-owner test                                                                   |
| G-06 Gated graph release                            | Yes           | `release` job                                                                     |
| G-07 Estimate, lease, fencing, compare-and-set head | Yes           | 06 §7                                                                             |
| G-08 Stable links, late signing, tiers              | Partly        | Stable links kept; signing and tiers dropped on purpose                           |
| G-09 Conditional GET, `Server-Timing`               | Yes, extended | Every GET                                                                         |
| G-10 Eval gate and grids                            | Yes           | Paired runs per refactoring step                                                  |
| G-11 Pure engine, stored recipes, replay verdict    | Partly        | Engine pure; the replay verdict (Replayable, Settleable, Frozen) is not mentioned |
| G-12 Batch reads with per-entry status              | Yes           | `id=` 50, `name=` 25                                                              |
| G-13 Idempotent create                              | Yes, changed  | `Idempotency-Key` with an RFC 8785 fingerprint; optional (S13)                    |
| G-14 HMAC caller digests                            | Yes           | Anonymous tier                                                                    |
| G-15 Token-free key checks, heap freeze             | Yes           | 06 §10                                                                            |
| G-16 One request clock                              | Yes           | `platform` budget                                                                 |
