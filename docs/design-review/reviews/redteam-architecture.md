# Red-team review: target architecture (06) and migration (07)

Scope: `docs/design-review/06-target-architecture.md` (06), `07-migration.md` (07), against `05-target-contract.md` (05), `02-needs.md`, A16, A17, A18, A19, the code at `5ec3231f`+docs, and the infra clone. I did not read `run/`, `proposals/` or `.claude/`.

Every finding gives the claim, what it rests on, a failure scenario, severity, confidence with what I checked, and the smallest fix. Findings are ranked by severity, then by confidence.

Counts: 8 critical, 32 major, 18 minor. 58 in total.

Facts I verified first and rely on below:

- The service runs one uvicorn process with no `--workers` flag (`Dockerfile:120`).
- The Cloudflare zone is on the Pro plan: two rate-limit rules, both in use, and no regex (`infra/stacks/edge/cloudflare_rules.tf:37,127,173`). Purge by tag already works on it (`:236`).
- A dev instance takes 61 to 90 s to start, p10 to p90, measured (`src/graph_api/config.py:74-77`).
- The composed app takes about 1,170 MiB before the catalogue. A catalogue build adds about 1.64 x 384 MiB, and two builds are resident during a swap. Graph release parts are about 240 MB, two releases are held during a swap, and they sit on Cloud Run's in-memory filesystem (`deploy/origin-catalogue.md:142`, `deploy/graph-release.md:23`, `graph_release/service.py:8-16`).
- A release swap enters `ByteLedger.exclusive`. It waits for every frame in flight, and no frame starts until the flip ends (`graph_release/service.py:15-17`, `datasets_api/deps.py:431`).
- Today's lost-dispatch recovery is `dispatched_at` plus `claim_dispatch_retry`, run by polls and joins (`datasets_api/operations/dispatch.py:1-27`).
- The lease is static, 1,620 s, with no renewal (`operations/lease.py`).
- The website limiter and key check fail open into in-memory counting (`website:src/lib/proxy/rateLimit.ts:270-300`, `keyVerifier.ts:25`).
- `graph_api` imports `materialise` in 25 places: the DC graph client `materialise.graph`, `facet_profile`, `member_folds.is_projection`, `roles` and `national_currency`. `graph_release` and `series_coverage` also import `materialise`, and `materialise` imports `series_coverage`, `origin_catalogue` and `code_index`.
- Held-back years have three readers: `search/engine/retrieval/held_back.py`, `datasets_api/manifest.py:592` and `materialise.held_runs`.
- Parquet row groups are 100,000 rows (`materialise/formats.py:796,1156`). The xlsx writer is openpyxl. Cell safety runs as Python per cell (`materialise/cell_safety.py`).
- The eval gate is live Gemini plus live SDMX. 10 of 30 recent runs succeeded (A19 §5).

---

## Critical

### R-01. Cloud Run concurrency 40 is shared by long polls, SSE streams and file streams, so waiting requests starve answers
- **Rests on.** 06 §2: "concurrency 40", max 5 shared across revisions. 06 §7: wait "capped at 60 s". 06 §8: SSE up to 15 s with a heartbeat. AD-6 streams bytes through `api` inside the 300 s timeout. 06 §3: "per-instance concurrency per class with a queue of up to 2 s".
- **Scenario.** Cloud Run counts every open request against container concurrency, before the app's per-class queue sees it. 25 agents hold `Prefer: wait=25` on builds during a mixer brownout. 10 SSE answers are open and 5 browsers download 300 MB CSVs at 2 MB/s, for 150 s each. That is 40 slots, a full instance. Cloud Run starts a new instance, which takes 61 to 90 s (R-09). Five instances give 200 slots service-wide. A 2x burst of agents fills them, and cached JSON answers that miss the edge start returning 429 from the Cloud Run front end. No `Retry-After` from the app is sent, which breaks Q-09.
- **Severity.** Critical: outage of Q-01 and Q-02 under ordinary agent load.
- **Confidence.** High. Cloud Run's concurrency semantics, and the design text for each held request type.
- **Fix.** Set container concurrency to about 250. Enforce per-class limits in the app (waits, streams and answers counted apart). Cap long polls per instance and answer `202` beyond the cap. Size the instance count from held requests, not CPU.

### R-02. Postgres becomes a hard dependency of every origin request, on a zonal instance with no HA and no fail-open
- **Rests on.** 06 §3, Limits: "One Postgres upsert per origin request". Key check: "one indexed read". 06 §8: "Look up the memo" before `accepted`. 06 §10: lifespan loads "Postgres pools and a schema version check". A17 §3: "zonal (no HA)", one instance shared with the website and ai.
- **Scenario.** Cloud SQL Enterprise maintenance, a zone incident, or a vacuum or checkpoint stall lifts statement latency past the 50 ms admission cap. Every request fails, including immutable rows on an edge miss, nodes, and SSE answers. Today Search has no Postgres dependency (A18 §2a), and the website limiter falls back to memory (verified). New instances cannot pass `/readyz`, so scale-out and deploys stop. The website and Studio fail at the same moment because they share the instance. Q-16 ("unaffected journeys carry on") is missed for every journey. Nothing states an RTO or RPO.
- **Severity.** Critical: outage.
- **Confidence.** High. A17 §3, the design text, and website `rateLimit.ts`, which shows the fail-open being lost.
- **Fix.** The limiter and key check fail open to per-instance memory counting, with a short statement timeout. Make the memo optional on the read path. Readiness must not require Postgres for read-only classes. Enable Cloud SQL HA for prod, or move the access and memo schemas off the shared instance. State the RTO and RPO.

### R-03. Anonymous, unauthenticated callers can spend Gemini and worker time with only per-address limits and no global ceiling
- **Rests on.** 05 §4: routes 3, 4, 5 and 8 are caller "any". 06 §3: anonymous tier "counted per HMAC of the client address". 06 §7: "Queued interactive jobs are capped at 64". 02 Q-14: "a ceiling set after one month of data". 07 §11: "Q-14 cost ceiling unset".
- **Scenario.** A script on an IPv6 /64 rotates addresses. Each address is a fresh bucket, so `GET /v2/answers?q=<random question>` misses edge and memo every time. Each miss costs two samples for two Gemini stages, plus a quantity read and a bind per part, up to 8 parts. It also inserts datasets forever (append-only). A second script stores 64 distinct definitions near 2,000,000 rows and posts versions. That fills the interactive cap and holds all 16 worker slots for up to 1,500 s each, so every real build gets `503` for about 25 minutes per wave. Today none of this is reachable without the website gateway's limits, because apis is IAM-only (A17 §1).
- **Severity.** Critical: cost and security, and Q-02 outage.
- **Confidence.** High. The design text, and the IAM posture in A17.
- **Fix.** Aggregate IPv6 to /64 or /56 in the digest. Daily global and per-tier spend ceilings on model calls and worker-seconds in `policy.yaml`, fail closed for the anonymous tier. Anonymous builds above the sync estimate need a key. A separate, much smaller anonymous cap on the job queue.

### R-04. Dev `api` becomes a public, unauthenticated model proxy with no edge
- **Rests on.** 06 §3: "Dev has no load balancer or Cloudflare (A17 §1), so dev `api` keeps ingress all with the same application authentication". A17 §1: dev has no Cloud Armor and no WAF. A17 §2: "one Gemini key per caller in prod, shared in dev".
- **Scenario.** The dev run.app URL is guessable from the project number. Anonymous answers drive the shared dev Gemini key and the dev mixer, which carries the federation hop to public Data Commons (K-03). There is no Cloudflare client-address header, so the limiter keys on a spoofable `X-Forwarded-For` or on Google front-end addresses. The nightly benchmark and the eval then run against a contended dev.
- **Severity.** Critical: security and cost.
- **Confidence.** High. The design text.
- **Fix.** Keep dev IAM-only (`allow_unauthenticated=false`), with tests and the benchmark using ID tokens. Or put dev behind the same LB with an IP allow list.

### R-05. Large files cannot be streamed through `api` as specified: a 300 s timeout, no Content-Length or Range, and whole-frame renders in a 4 GiB process
- **Rests on.** 06 §7, Rendering: "rendered by `api` as a stream from the canonical Parquet in 8,192-row slices". AD-6. 05 §5: rows take `layout=wide`, `group_by`, `totals`, and "Every response carries `Repr-Digest`". 06 §2: timeout 300 s. 05 journey (d): 2,000,000-row builds.
- **Scenario 1, timeout.** A 2M-row CSV is about 300 MB (K-19: 366 MB at 2.5M). A client at 0.8 MB/s is cut at 300 s. The response is generated on the fly, so it has no Content-Length and no Range support, and the download cannot resume. Today GCS serves the bytes through a 900 s gateway with Range.
- **Scenario 2, memory and GIL.** `layout=wide` or `group_by` needs the whole frame (a pivot or group-by), not slices. openpyxl and per-cell `spreadsheet_safe` are pure Python on the same single-process event loop as interpretation. That contradicts Rule 1 and brings C8 back. Four concurrent wide renders of a 2M-row version, each holding hundreds of MB, plus release state (R-08), push the instance past 4 GiB. Cloud Run kills it and every in-flight request on it.
- **Scenario 3, digest.** `Repr-Digest` is a header, so it must be known before the first byte. It forces either buffering the whole file or dropping the guarantee.
- **Severity.** Critical: Q-03 large data fails, and an OOM takes down an instance.
- **Confidence.** High on the timeout, Range and digest, from the code and Cloud Run limits. Medium on memory.
- **Fix.** The worker writes every format the build offers, keyed by options. `api` answers `307` to a short-lived signed URL above about 20 MB, or for any non-slice layout. Store `Repr-Digest` with the object. This is the flip in AD-6, made the default.

### R-06. Engine build is hashed at image build but model names and settings are runtime, so the memo and edge serve answers from the wrong model
- **Rests on.** 06 §6: "The engine build is a hash of the interpretation code, prompts, model names and answer-changing settings, computed at image build". 06 §11: "Upstream locations and model names ... 8" are runtime `Settings`.
- **Scenario.** An operator switches the bind model or the binder (today `SEARCH_BINDER=jev`, A17 §2) through Terraform. The image is unchanged, so the engine build is unchanged. Every instance keeps serving memo rows, and the edge keeps serving `max-age=300, swr=3600` answers made by the old model, for up to 7 days. The same happens when Google repoints the `gemini-3.5-flash-lite` alias, when Jev's server-side model changes, and when UN Data Commons data moves, because UN reads are cached up to 86,400 s (K-23) and are not covered by the release id.
- **Severity.** Critical: a wrong answer served everywhere (risk 5, by a path the mitigation misses).
- **Confidence.** High. The two sections contradict each other.
- **Fix.** Compute the engine build at startup from the image hash plus the resolved answer-changing settings. Include the model version the provider returns, and the UN cache day. Refuse to start if a setting is not classified as answer-changing or not.

### R-07. Relative-date keying is decided before interpretation, so year-relative answers go stale across midnight and the new year
- **Rests on.** 06 §6: memo key includes "the UTC day only for relative dates". 06 §8: "Normalise the input. Look up the memo." comes before extraction. 05 §7: a relative date "takes `max-age` up to the next UTC midnight", but class R adds `stale-while-revalidate=3600`, and the ETag is "release and engine build" only. Today the L1 key always includes the UTC day (A18 C2).
- **Scenario.** "Aid to Kenya over the past five years", "most recent", "this decade" or "current" is not caught by a lexical relative-date test. On 1 January it is served from the memo with 2021 to 2025 for 7 days. Even when it is caught, the edge revalidates after midnight with the same ETag, gets `304`, and serves the old window for another hour through swr. Held-back years (I-37) that depend on the current year have the same exposure.
- **Severity.** Critical: a wrong answer served everywhere.
- **Confidence.** Medium-high. The design text. I did not test the normaliser.
- **Fix.** Keep the UTC day in every answer key until the interpretation states that it read no date. Put the day in the ETag. Drop `stale-while-revalidate` past midnight.

### R-08. Memory: 4 GiB is unchanged while the instance now holds two full releases during a swap, a 256 MiB cache, and renders at concurrency 40
- **Rests on.** 06 §2: 4 GiB. 06 §6: graph cache "256 MiB [A]". 06 §10: swap "builds the new views in a thread ... drains". Risk 11 is "assumed".
- **Scenario.** The baseline app is 1,170 MiB. Two catalogue builds are about 1,260 MiB. Two release parts are about 480 MB on the in-memory filesystem, plus views. The model document, entity packs and the cache add 256 MiB. That is about 3.2 GiB before requests, already at the 80% alert (3.28 GiB). The docs today leave only about 1.6 GiB headroom for the catalogue alone (`deploy/origin-catalogue.md:142`), and 06 folds more into "release". A swap left 0.3 to 0.4 GB unreturned once already (K-19). Add renders (R-05) and streaming SSE, and an OOM kill drops 40 requests.
- **Severity.** Critical: outage.
- **Confidence.** Medium. The arithmetic uses the repo's own measurements. The prod footprint is not measured.
- **Fix.** Measure RSS of the composed app in the concurrency sweep before step 0 ships. Set memory to 8 GiB (about +$40 a month per warm instance), or load swaps without a second full copy. Put renders under a byte ledger.

---

## Major

### R-09. Instance-ready budget of 6 to 20 s is contradicted by a recorded 61 to 90 s start, and readiness depends on the website and ai being up
- **Rests on.** 06 §9 g: "6 to 20 s [E]". 06 §10: readiness waits for "issuer keys" from two issuers, plus the Gemini and Jev checks (10 s).
- **Scenario 1, scale-out.** An answer burst makes Cloud Run start instances that take 60 to 90 s or more. With R-01, the burst is shed rather than served.
- **Scenario 2, dependency.** A broken website deploy, or ai at its 2-instance cap and failing, means JWKS fetches fail. New `api` instances never become ready, and deploys and scale-out stop. The design adds a cycle: the website needs the API, and API readiness needs the website.
- **Confidence.** High. `graph_api/config.py:74-77`, and the design text.
- **Fix.** Measure the real start time. Cache issuer JWKS in GCS or the image and treat a fetch failure as degraded, not unready. Keep three warm instances until start time is measured under 20 s.

### R-10. A dead worker stalls a job for 28 minutes, and with concurrency 4 one poison build kills three neighbours on every attempt
- **Rests on.** 06 §7: "lease 1,620 s ... queue's 1,680 s backoff exists only to outlast a dead worker's lease". 06 §2: worker "concurrency 4".
- **Scenario.** A 2M-row build OOMs the 6 GiB worker (the one-holder ledger is already 3,341 MiB plus 1,190 MiB idle, `docs/reference.md:156-157`). Cloud Run kills the container and the three other builds on it. All four stay `running` with silent leases for 27 minutes. Joiners and new identical requests join the zombies. This repeats on 3 attempts, so about 84 minutes of collateral damage per poison job. Q-03's "survives a restart" holds only after about 28 minutes. Today concurrency 1 isolates the failure.
- **Confidence.** High. `operations/lease.py`, and the design text.
- **Fix.** Renew the lease with the 1.5 s progress write, with a 30 s lease, and reclaim on a missed heartbeat. Use concurrency 1 for jobs estimated above 100k rows (a separate task route or queue). Quarantine a job after two OOM-terminated attempts.

### R-11. The release swap guard blocks builds and renders, so "keeps serving the old release throughout" is false
- **Rests on.** 06 §10. Today's mechanism is kept (07 §2: "release builder is sound"). `graph_release/service.py:15-17`: on the Datasets surface and worker the guard is `ByteLedger.exclusive`, and "no frame starts until the flip ends".
- **Scenario.** With a 2-minute release tick and 1,500 s builds at worker concurrency 4, a swap waits for the longest build in flight. Every new frame on that instance blocks until then, so small interactive builds stall up to 25 minutes per flip. On `api`, renders hold frames, so a 300 s download delays the swap, and new renders wait behind it.
- **Confidence.** High. Verified in code.
- **Fix.** Make frames hold a reference to their release, so a swap never waits on them. Keep two releases resident by reference count, not by exclusion. Give the worker its own swap policy: swap only between jobs.

### R-12. The 15 s hard deadline and 2.5 s per graph read cut legitimate large-scope reads, so those answers are partial for ever
- **Rests on.** 06 §8: "Each Data Commons graph read 2.5 s ... 15 s deadline". K-11: a full member-set read gets 90 s today. A18 §2b: refine p99 8.6 s "is the full member-set read". K-25: member walk page 4,000, subject ceiling 20,000.
- **Scenario.** "ODA from all DAC donors to all recipients" walks thousands of members. The read is cut at 2.5 s and the part is marked partial. It is never memoised, so every repeat re-spends Gemini. Answers that finish in 15 to 45 s today (engine p99 20.9 s, no-data p99 36 s) become `timed_out`, while the cause, C4's six serial passes, waits for O4 ("adopted later"). That is an answer-quality change the eval will flag, during a migration that needs green evals.
- **Confidence.** High.
- **Fix.** Give a per-read budget by read class (member walk or detect), with paging. Ship O4 before the 15 s hard stop. Keep the 45 s soft deadline on `/api/v1` until parity is reached.

### R-13. A hedge at 0.5 s with a 10% cap does not fit graph reads that cost 0.5 to 1 s each
- **Rests on.** 06 §8: "one hedge after 0.5 s, hedges at most 10% of reads", tuned on mixer p95 0.39 s for SDMX `/data` in dev (K-09). K-02: "Every request costs roughly 0.5 to 1 second". K-07: batched shape reads take 0.82 s at 44 members.
- **Scenario.** Most graph reads pass 0.5 s, so the 10% budget is spent on ordinary reads within seconds, and the stuck 30 s reads O1 targets go unhedged. Or, without the cap, hedges double reads on 2 prod mixer instances (A17 §3), which raises the tail they were meant to cut.
- **Confidence.** Medium. No production per-read distribution exists (A18 §7).
- **Fix.** Hedge at each endpoint's measured p90, per endpoint, after step 0's per-call timing lands.

### R-14. Answer p50 and p95 claims sit at or below A18's own floor, and p95 10 s is not derivable
- **Rests on.** 06 §9: "part flushed about 3.0 to 3.2 s at the client", "p50 about 4 s". A18 §5: the floor to a first definite part is "about 3.2 s" server-side, with the quantity read overlapped (O3). 07 §4: O3 is "Not in step 0".
- **Scenario.** At A18's midpoints: network 0.08 + admission 0.02 + extraction 1.2 + recall 0.45 + shapes 0.45 + bind 1.35 = 3.55 s at the client, and 4.6 s complete with the preview. The C6 serial re-extraction (+1.0 to 1.4 s) is not budgeted. At p95 the per-stage caps chain to 5 + 2.5 + 2.5 + 4 + 1.5 + 3 = 18.5 s. With Gemini's tail unmeasured, extraction and bind at 3 s each already reach about 9 s before any graph read. A top-ranked target, Q-01, is likely missed and nothing currently shows otherwise.
- **Confidence.** Medium-high.
- **Fix.** Restate the targets as provisional until step 0's per-call data exists. Budget the re-extraction path. Ship O3 in step 0.

### R-15. Agent stored-version p95 of 1.2 s assumes a head checked within 15 minutes
- **Rests on.** 06 §9, agent table: "Fingerprint check, only when the last is over 15 minutes old: 0, or 0.5 to 1 s capped 2.5 s". Total "p95 1.2 s".
- **Scenario.** Agents asking about cited or long-tail datasets nearly always find a head older than 15 minutes. The median then pays one DC read (0.5 to 1 s, K-02) and the p95 approaches the 2.5 s cap: about 2.6 s against the Q-02 and Q-15 target of 1.5 s. Studio's early-build path hides this today (A18 §2c).
- **Confidence.** Medium. Head-age distribution unknown.
- **Fix.** Serve the stored version at once with `checked_at`, and refresh the fingerprint in the background (stale-while-revalidate on facts). Or lengthen the recheck for unchanged releases.

### R-16. Small builds get slower than today, and the p50 5 s target is unsupported
- **Rests on.** 06 §9: "c. Small build under 100k rows 5 s / 15 s [E]". 06 §7: every build goes through job row, task and worker. I-22: `succeeded` only after "its default rendering" is readable. Worker min 1 with 4 slots.
- **Scenario.** A measured 100k-row, 10-member build takes 7.16 s today, inline on `api`. The target adds dispatch (0.1 to 0.5 s [A]), claim, job writes, a mandatory CSV render, the poller (0.2 s), and contention from 4 builds sharing one GIL per worker. That is about 8 s p50. A 5th concurrent build scales the worker cold, at 60 to 90 s (R-09). A burst of Studio early builds is slower than today's inline path.
- **Confidence.** Medium-high.
- **Fix.** Keep inline builds under 10k rows on `api` (the AD-2 fallback, made the default). Worker min 2. Render the default CSV after `succeeded`, behind its own job.

### R-17. One "interactive" class mixes 1,500 s builds with 300-row builds, so 16 slots can be held for 25 minutes
- **Rests on.** 06 §7: "Interactive is the default", "Interactive jobs are always dispatched at once". 16 dispatches.
- **Scenario.** Sixteen analysts start 2M-row builds, which are interactive by default. Every worker slot is held for up to 1,500 s, and Cloud Tasks queues the small builds with no priority. The direct-call fallback in AD-2 lands on the same saturated workers, and Cloud Run returns 429.
- **Confidence.** High.
- **Fix.** Use lanes by estimate, not by caller intent: a reserved slot pool or a separate queue for builds under 100k rows. Cap large builds per caller.

### R-18. Background jobs are dispatched only "when a worker finishes", and lost-dispatch recovery is dropped
- **Rests on.** 06 §7: "Background jobs stay in the table without a task until a worker slot is free ... A worker that finishes a job dispatches the oldest waiting background job". "After the commit the API creates one Cloud Task". Today: `dispatched_at` plus `claim_dispatch_retry` by polls and joins (`operations/dispatch.py:1-27`).
- **Scenario 1.** On a quiet system no job finishes, so background jobs, including the release job's refreshes for live cards, never run.
- **Scenario 2.** An API instance dies between the commit and task creation. The job stays `queued` for ever, and because identical requests join it, that dataset and fingerprint is wedged for every caller.
- **Confidence.** High. The design text, and the verified code it fails to carry over.
- **Fix.** Keep `dispatched_at` and the recovery claim. Add a dispatcher tick to the release job, or a Cloud Scheduler call, that dispatches waiting background jobs and re-dispatches stale queued ones.

### R-19. 2 vCPU buys little for one uvicorn process
- **Rests on.** 06 §2: "2 vCPU, CPU always allocated", costed at about $231 a month for two instances. `Dockerfile:120` runs uvicorn with no `--workers`.
- **Scenario.** Interpretation is Python under one GIL, so the second core serves only pyarrow, gzip and httpx threads. About $115 of the $190 to $230 increase buys idle CPU. Adding workers multiplies the 1.2 GiB baseline, the releases, the graph cache, pollers and pools per process, which breaks R-08 and the connection budget.
- **Confidence.** High.
- **Fix.** Use 1 vCPU and CPU always allocated, and measure. Or decide on multiple processes explicitly and size memory and pools for them.

### R-20. The dependency rule is a diagram: `graph` cannot import only `platform` from where the code is
- **Rests on.** 06 §4: `graph` may import `platform` only. `build` owns election, held-back years and units. Verified: `graph_api` imports `materialise` 25 times (the DC graph client `materialise.graph`, `FacetProfileCache`, `is_projection`, `roles`, `national_currency`). `graph_release` and `series_coverage` import `materialise`, and `materialise` imports `series_coverage`, `origin_catalogue` and `code_index`.
- **Scenario.** Node views need facet profiles and the projection rule for coverage. Either `graph` imports `build`, which breaks the layers contract, or the rule is copied into `graph`, which repeats lesson 1. Untangling it means moving the DC client and facet profiles. FakeGraph is used in 365 files, so import paths across 5,544 test functions move during the in-flight reorganisation.
- **Confidence.** High.
- **Fix.** Name a `rules` layer below `graph` that holds election, projection and held-back predicates as pure functions. Move the DC client into `graph` first, as a standalone pull request with a shim.

### R-21. Step 0 is not 2 to 4 weeks of work
- **Rests on.** 07 §4: hedging graph reads across three synchronous DC clients, a Postgres memo in the target schema, Terraform module changes (a new concurrency input and an HTTP probe), O5 builds before ready, seven measurement streams (one in the dcp stack, owned by others), the nightly benchmark, a GET ratchet test over every route, 488 clause markers, the eval answer view, the wire helper, the recorder pattern, six quick wins, and fixing flaky shards (10 of 30 green).
- **Scenario.** A team of one to two engineers ships part of it. The memo lands without the measurements, so the AD-1 flip conditions cannot be read.
- **Confidence.** Medium. Team size is not stated.
- **Fix.** Make step 0 four items: bound and hedge graph reads, per-call logging, a warm instance with an HTTP probe, and eval-gate stabilisation. Move the memo to step 1, after the measurements.

### R-22. Equivalence cannot be proved with these gates
- **Rests on.** 07 §7 and 06 §8: "byte-identical corpus outputs" and "parity through `/api/v1` and `/v2`". A19 §5: the gate is live Gemini and live SDMX, 10 of 30 runs green, and "167 unmarked failing checks over 645 cases" nightly. 07 §7: 128 known failures are unmeasured.
- **Scenario.** A head run differs from base in 12 cases. Nobody can separate a regression from sampling, data movement or flakiness. Byte-identity against live models is impossible. The gate is either ignored or blocks every pull request, which drives the stall in R-24.
- **Confidence.** High.
- **Fix.** Before step 1, record a full-corpus model and SDMX bank keyed by stage and contract version (A19 §7.4, moved from phase 9 to step 0), and replay it offline for byte-identity gates. Keep the live gate as a nightly trend with statistical thresholds.

### R-23. The identity v2 exit test checks totality, not injectivity, and the change is irreversible once ids are cited
- **Rests on.** 07 phase 2: "every v1 vector maps to exactly one v2 id". 07 §9: "Confidence is low because the frozen rules are not yet written".
- **Scenario.** The fixed slot taxonomy collapses two `spec_` meanings, for example a place-dependent slot key that really differed, into one `ds_`. Both old ids 308 to the same dataset, and one citation now resolves to different data. After phase 7 the `ds_` ids are in papers and cannot be withdrawn.
- **Confidence.** Medium.
- **Fix.** Add a collision report to the rehearsal: every `ds_` with more than one source `spec_` must show byte-equal frames on a fixed release, or be listed for a named successor.

### R-24. The phase most likely to stall is the website cut-over, which leaves three systems
- **Rests on.** 07 §5 phase 7: "needs phases 4 and 5". 07 §9: phase 9 is "Large, open-ended" and not on the calendar. 07 §9: the calendar assumes the reorganisation lands early and the eval runs green.
- **Scenario.** Phases 1 to 4 ship. The website cut-over (medium to large, a new token flow and a new data client) slips, so the gateway, `/api/v1`, `/v2`, two limiters (website and `access`), two key tables and both caches all run. Phase 9 never starts, so P-12 (the 207-field state) remains behind a facade.
- **Confidence.** Medium.
- **Fix.** A dated v1 freeze, with no v1 changes after phase 3. Make phase 7 the next phase after 4. Re-key the model bank in step 0 (R-22) so phase 9 has its gate.

### R-25. Retiring write tokens and assigning ownerless components to "the website's own owner" removes edit rights for ever
- **Rests on.** 07 §6: components are mapped with "Owners from the website's `share_token` table, else the website's own owner. Write tokens retired". I-62: a write token is returned once and only its digest is stored.
- **Scenario.** A user or agent who made cards through MCP or the API holds valid write tokens. After phase 5 they cannot revise or withdraw their cards, and no claim path exists.
- **Confidence.** High.
- **Fix.** Add a claim route: present a write token while signed in, and own the card. Keep it for 12 months.

### R-26. Deleting the ai frame stores loses cited bytes, because "rebuilt on demand" gives today's data
- **Rests on.** 07 §6: "Frames held under option-derived pairs that apis never stored are rebuilt on demand from their definition". Phase 1: ai buckets "read-only for 90 days, then go".
- **Scenario.** A Studio answer from October cites values from a frame. After deletion, a rebuild returns December data. I-16 (a cited pair reproduces) is broken without notice.
- **Confidence.** High.
- **Fix.** Back-fill those frames into `frames` as versions (content-addressed), with a map row, before deleting the buckets.

### R-27. v1 removal 8 weeks after SDK 1.0 contradicts the design's own 6-month notice
- **Rests on.** 07 coordinator point 7: "no earlier than eight weeks after SDK 1.0". 05 and 07 phase 8: "six months' notice for any later removal". Q-06: "removal announced at least 6 months ahead".
- **Scenario.** Notebooks and pipelines pinned to SDK 0.x get `410` two months after 1.0. The `/api/v1/*` 410 also conflicts with "file links answer 308 permanently" for old links under `/api/v1/datasets/...`.
- **Confidence.** High.
- **Fix.** Give v1 six months, and keep the redirect table for file paths explicitly outside the 410 prefix.

### R-28. "Every step can be reverted" is false after the first v2 write
- **Rests on.** 07 §3.2: "A consumer's switch to `/v2` is a configuration change it can undo".
- **Scenario.** After phase 5 or 7, cards, keys and `ds_` ids created on v2 have no v1 representation. Rolling back the website loses users' new cards and breaks share links issued since the switch.
- **Confidence.** Medium-high.
- **Fix.** State the point of no return for each phase. Before it, dual-read: the v1 client reads v2 cards through an adapter.

### R-29. The one-time key copy diverges: keys revoked in the website keep working on v2
- **Rests on.** 07 phase 4: "Key hashes copied from the website's `apikey` table into `access`". The website remains the issuer until phase 7.
- **Scenario.** A user revokes a leaked key on the website in month 4. It still works on `/v2` until someone re-copies. Keys issued after the copy fail on v2.
- **Confidence.** Medium. The website hashes with base64url SHA-256 (`keyVerifier.ts:14`), so the copy is feasible, but sync is not designed.
- **Fix.** `access` becomes the only key store at phase 4. The website issues and revokes through `POST /v2/keys` and `DELETE /v2/keys/{id}`.

### R-30. The harness as an issuer can impersonate any website user, and free guest tokens defeat per-owner rationing
- **Rests on.** 05 §7: "Both sign subjects in the website's account namespace (`user_...`, `guest_...`)". 06 §3: card writes need "a key or an issuer token". I-63: 500 cards a day per owner, 2 MiB per card (I-66).
- **Scenario 1.** ai (public ingress, A17 §1) is compromised, and every user's cards can be revised or withdrawn.
- **Scenario 2.** A script clears cookies, gets a new guest token per run, and writes 500 x 2 MiB cards per guest.
- **Confidence.** Medium.
- **Fix.** Scope the harness issuer to `guest_` and harness-session subjects, with user subjects only through a website-signed delegation. Rate-limit guest-token issuance per address, and add a per-address card cap.

### R-31. Internal ingress lets VPC callers bypass Cloud Armor, and the client address header is trusted
- **Rests on.** 06 §3: ingress "internal and load balancer". The anonymous tier counts "the client address Cloudflare reports". Cloud Armor checks a static `x-dfo-edge-auth`.
- **Scenario.** Any Cloud Run service or job in the project with VPC egress (website, ai, telemetry jobs, `dc-workshop`) can call `api` directly and set `CF-Connecting-IP` freely. Anyone who learns the static edge header can do the same through the LB.
- **Confidence.** Medium.
- **Fix.** Trust the client-address header only when the request carries the edge header, or verify Cloudflare's address ranges. Rotate the edge header through Secret Manager. Prefer Authenticated Origin Pulls (mTLS) between Cloudflare and the LB.

### R-32. Cache classes disagree between 05 and 06, and browser caches cannot be purged
- **Rests on.** 06 §3: release-scoped is `public, s-maxage=300` and revisable is `s-maxage=60`. 05 §4: R is `public, max-age=300, stale-while-revalidate=3600` and S is `max-age=60, stale-while-revalidate=600`. 06 says invalidation is "by ETag change", which does not invalidate any cache.
- **Scenario.** A withdrawn card stays visible in browsers for up to 11 minutes after the edge purge. A bad engine build's answers stay in browsers for up to 65 minutes after `admin purge`.
- **Confidence.** High.
- **Fix.** Use `s-maxage` plus `max-age=0, must-revalidate` for classes R and S, and drop swr on answers.

### R-33. Partial, budget-cut answers get the route-class edge header
- **Rests on.** 05 §7: cache classes are "set by route class in one place". 05 §5: a cut part "is not memoised", and nothing is said about the edge. A16 lesson 6: "never cache ... budget-cut reads".
- **Scenario.** During a mixer brownout, `GET /v2/answers?q=<example chip>` returns `partial: true`. Cloudflare holds it for 300 s plus 3,600 s swr and serves the degraded answer to every visitor for about an hour after the mixer recovers.
- **Confidence.** Medium-high. It follows from "one place", and the A6 pattern 3 (typed gaps decide cache policy) is not carried over.
- **Fix.** Any partial or refused-for-capacity answer is `no-store`. Add it to the cache-header matrix test.

### R-34. A wrong but agreed answer has no targeted purge
- **Rests on.** 06 §6: purge is by engine build only. Rows live 7 days.
- **Scenario.** Both samples agree on a wrong binding, which is lesson 8's sampling error repeated. It is stored, served everywhere, and edge-cached. The only remedy is purging the whole engine build, which empties the memo and edge for every answer.
- **Confidence.** Medium.
- **Fix.** `admin purge --question` or `--dataset`, deleting memo rows and purging by a per-answer tag.

### R-35. Two engine builds during a rollout share one edge key
- **Rests on.** 06 §3: the edge key is the URL. 06 §2: no traffic split is described, and today 100% moves at once (A17 §6).
- **Scenario.** During a deploy the old and new revisions both answer. Whichever fills the edge first serves for up to about 65 minutes. On rollback, the bad build's answers remain at the edge unless someone runs the purge.
- **Confidence.** Medium.
- **Fix.** Put the engine build in the answer URL (a redirect from `?q=` to `/v2/answers/{engine}/{hash}`), or purge the engine tag automatically on every deploy and rollback.

### R-36. Mixer load from builds rises about 4x with no interactive admission
- **Rests on.** 06 §2: 16 dispatches. K-20: 20 SDMX GETs in flight per process. Risk 6's gate covers background builds only. The prod mixer runs at most 2 instances.
- **Scenario.** Sixteen concurrent interactive builds put up to 80 SDMX GETs in flight, against 4 builds today. The mixer p95 rises and every answer's graph reads slow down, which is Q-01's floor.
- **Confidence.** Medium.
- **Fix.** Set a global SDMX in-flight budget across workers (a Postgres semaphore or a queue rate), and admit interactive builds against mixer latency too.

### R-37. The Cloudflare Pro plan cannot carry the edge design as written
- **Rests on.** 06 §3: a "per-IP rule at ten times the anonymous rate" and cache rules by `Accept`. Verified: Pro allows two rate-limit rules, both used (`cloudflare_rules.tf:127`), and has no regex. On non-Enterprise plans, Cloudflare's origin response timeout is a fixed 100 s.
- **Scenario 1.** The `api.` backstop needs a third rule, so a plan upgrade is needed, and that cost is missing from the table.
- **Scenario 2.** A wide or xlsx render that computes for more than 100 s before its first byte returns 524 at the edge.
- **Confidence.** Medium on the plan limits. The plan itself is verified.
- **Fix.** Merge the backstop into an existing rule's expression. Cost the Business plan if needed. Fix R-05 so no render computes before sending its first byte.

### R-38. The cost table leaves out the largest variable costs
- **Rests on.** 06 §2 total "+$190 to +$230".
- **Missing items.**
  - Cloud SQL HA, needed for R-02: about doubling a `db-custom-2-7680`.
  - Gemini spend from public anonymous answers (R-03).
  - Two weeks of shadow mirroring, which doubles production model calls (07 §7).
  - Running the eval through two contracts.
  - The default CSV stored for every version, about 2.6x the Parquet (K-19), on top of the 5 MB per version assumption.
  - Write-ahead log volume from memo bodies under PITR.
  - A Cloudflare plan change (R-37).
- **Confidence.** Medium.
- **Fix.** Add these rows with [A] ranges, and set the Q-14 ceiling before public answers open.

### R-39. Backups, disaster recovery, deletion, audit, abuse response and runbooks are not designed
- **Rests on.** Absence in 06 and 07. A17 §3: PITR is on and the instance is zonal. The `frames` bucket is regional, with soft delete only.
- **Scenario.**
  - A region or zone loss, or a bad migration, has no stated RTO or RPO and no restore drill. "Every version is kept" rests on one regional bucket.
  - A user deletes their website account, and their cards, keys and owner rows stay in `access` and `cards`. The `usage` digests of addresses are kept for 35 days. There is no erasure path under EU data law (prod runs in `europe-west1`).
  - There is no audit trail for takedown, withdrawal or key issuance.
  - There is no blocklist at the origin by subject, key or digest.
  - No runbook replaces today's `deploy/*.md` for the merged release job.
- **Confidence.** High that these are absent.
- **Fix.** Add a §18 "Operations" with RTO and RPO, a dual-region or cross-region copy of `frames`, a deletion webhook from the website to the API, an append-only `audit` table, and `policy.yaml` blocks.

### R-40. The release cadence will defeat the memo and edge hit rates the design counts on
- **Rests on.** 06 §6: answers are keyed on the release id. `deploy/graph-release.md:109`: the Search response cache "keys on the release id and start[s] cold after every swap". The release can flip on any import or DC serving revision, on a 2-minute tick.
- **Scenario.** Several flips a day each empty the answer memo and change every answer ETag. O2's "repeats from 2.7 s to 0.1 s" holds only between flips, and no flip frequency is measured.
- **Confidence.** Medium.
- **Fix.** Key answers on the release content key plus the mixer generation actually read, as other caches already do (`graph-release.md:107`). Measure flips per day in step 0.

---

## Minor

### R-41. The poller's switch condition can never fire
- **Rests on.** 06 §7: switch to `LISTEN` "when poller queries exceed 50 per second per instance". By construction the poller runs one statement every 200 ms, at most 5 a second.
- **Confidence.** High.
- **Fix.** Switch on wake latency or awaited-job count instead.

### R-42. Cancel semantics contradict each other
- **Rests on.** 06 §7: "every joined waiter sees" `cancelled`. 05 §5: "Once another caller has joined, cancel answers `409 job_shared`".
- **Confidence.** High.
- **Fix.** Choose one rule, and track joiners on the job row.

### R-43. Withdrawn versions stay in caches for a year
- **Rests on.** The immutable class (one year, `immutable`) applies to `/versions/{cv}` and rows, but withdrawal answers 410.
- **Scenario.** Browser and SDK caches keep withdrawn facts and rows for a year. The edge purge cannot reach them.
- **Confidence.** High.
- **Fix.** Accept this and state it in the takedown policy, or use `max-age=86400` with `s-maxage=31536000`.

### R-44. Expired memo rows and old usage windows have no reliable deleter
- **Rests on.** 06 §2: memo and job deletes ride on a release job that "exits at once when no upstream changed". Nothing deletes `usage` windows ("kept 35 days").
- **Scenario.** On quiet days the deletes never run. Bulk deletes bloat a TOAST-heavy table.
- **Confidence.** High.
- **Fix.** Partition `memo.entry` and `access.usage` by day and drop partitions from a dedicated scheduled admin step.

### R-45. The Postgres write load is not modelled, and the headroom figure comes from dev
- **Rests on.** AD-1 cites "<15% CPU in 99% of dev minutes", from a 1 vCPU dev instance with none of the new load.
- **Estimate [E].**
  - A cold answer costs about 15 to 35 statements, 12 to 30 of them writes (limiter, key `last_used_at`, dataset inserts, about 10 to 25 memo rows).
  - A cache hit at origin costs 2 writes.
  - 10 rps is trivial. At 100 rps with 20% misses it is about 600 to 900 writes a second and tens of GB a day of write-ahead log.
- **Confidence.** Medium.
- **Fix.** Batch memo rows into one row per answer. Update `last_used_at` at most once a minute. Load-test at 100 rps in the nightly sweep.

### R-46. Instances can serve different releases for 60 s or more
- **Rests on.** 06 §10: each instance rechecks the pointer every 60 s.
- **Scenario.** The same URL returns different answer ETags depending on the instance, and the edge keeps whichever filled first.
- **Confidence.** Medium.
- **Fix.** Pin the release per request through a header from the first response, or accept this and document it.

### R-47. A deploy can be starved of instances
- **Rests on.** 06 §2: a max of 5 shared across revisions, with long-held requests on the old revision.
- **Scenario.** The new revision cannot reach its minimum of 2 during a deploy.
- **Confidence.** Low-medium. Not verified on Cloud Run.
- **Fix.** Raise the shared cap during deploys, or cap held requests (R-01).

### R-48. The memo write after the response is lost on SIGTERM or a crash
- **Rests on.** 06 §8.
- **Scenario.** "Recover a dropped stream by repeating the GET" then recomputes the answer and pays Gemini again.
- **Confidence.** Medium.
- **Fix.** Write the memo before the final `result` flush when the samples are already in, or on drain.

### R-49. Questions in URLs leak into logs and invite crawler-driven spend
- **Rests on.** `GET /v2/answers?q=`.
- **Scenario.** User questions land in Logpush, LB logs, BigQuery (365 days) and `Referer` headers. Link unfurlers and crawlers trigger model runs, and only JSON is edge-cached.
- **Confidence.** High.
- **Fix.** Add `robots.txt` on `api.`, redact `q` in logs, and refuse non-JSON or non-SSE `Accept` with 406.

### R-50. The in-flight reorganisation collides with step 0
- **Rests on.** 07 §10: "land the reorganisation's move of a module before the phase". Step 0 changes Search clients and caches now.
- **Scenario.** 47% of tests are coupled to internal paths (A19 §3), so every move conflicts with every step 0 change.
- **Confidence.** Medium.
- **Fix.** Freeze the reorganisation for the step 0 modules, or land it first.

### R-51. Old file links redirect to different bytes
- **Rests on.** 07 §6: old file links 308 to route 11.
- **Scenario.** Route 11 renders anew, so the bytes and digest differ from a cited `artifact_digest` (I-18).
- **Confidence.** Medium.
- **Fix.** Keep old digests resolvable to their stored objects in `frames`.

### R-52. A unique job key may block retries after a failure
- **Rests on.** 06 §7: a job "keyed by dataset and fingerprint", with terminal rows kept 30 days.
- **Confidence.** Low.
- **Fix.** Use a partial unique index on non-terminal statuses.

### R-53. A model-key rejection stops data reads that need no model
- **Rests on.** 06 §10: readiness blocks on 400 to 404 from the Gemini key check.
- **Scenario.** A revoked or billing-disabled key prevents new instances from serving rows and nodes, which breaks Q-16.
- **Confidence.** High.
- **Fix.** Make the answer class unavailable instead, and stay ready.

### R-54. JWKS reload on an unknown `kid` is an amplification path
- **Rests on.** 06 §3: issuer keys "reload on an unknown `kid`".
- **Scenario.** Every forged token sends a fetch to the website or ai.
- **Confidence.** High.
- **Fix.** Single-flight the reload, at most once per 60 s.

### R-55. Anonymous dataset inserts grow an append-only table for ever
- **Rests on.** 06 §5: `datasets` is append-only. Route 5 and answers are open to "any".
- **Confidence.** High.
- **Fix.** Count inserts against the write class, and expire orphan datasets that no version, card or answer has referenced in 90 days.

### R-56. The Redis fallback is blocked by another team's rights
- **Rests on.** AD-1's reversal "needs network rights the infrastructure applier lacks".
- **Scenario.** The fallback is not available when its trigger fires.
- **Confidence.** High.
- **Fix.** Get the grant now, or name a different fallback such as a per-instance L1 in front of Postgres.

### R-57. The MCP `get_data` budget is tight against the 45 s host cap
- **Rests on.** A question, then a build: 15 s (answer) + 25 s (wait) + up to 2.5 s (fingerprint) + hops, which is about 43 s against 44 s.
- **Confidence.** Medium.
- **Fix.** Make the version wait `min(25, 44 - elapsed - 2)`.

### R-58. Unifying held-back years under `build` can change Search answers
- **Rests on.** 06 §4 and §13: `build.held_back` owns I-37. Verified: Search states runs from facet metadata (`search/engine/retrieval/held_back.py`), while the mint states them from rows, with the reported share (`datasets_api/manifest.py:592`). Both use `materialise.held_runs`.
- **Scenario.** Making one reader own both inputs changes `coverage.held_back` in answers.
- **Confidence.** High that both readers exist. Medium on the impact.
- **Fix.** Keep the shared predicate as the owner and state that the two readers have different inputs. Gate the change with the eval.

---

## The three findings I would refuse to start the migration with

1. **R-02: Postgres on every request with no HA and no fail-open.** Step 0 already puts the memo on the hot path, and v2 adds the limiter and keys. One zonal instance shared with the website and ai would become a single point of failure for the whole product, and today's fail-open is lost.
2. **R-03 with R-04: public, anonymous model and build spend with no ceiling, and dev wide open.** Opening an IAM-only service to the internet without a spend cap, IPv6 aggregation, or a protected dev is a cost and availability incident waiting for its first script.
3. **R-22: no deterministic equivalence gate.** The plan rests on "the eval gate proves the new contract over the old engine". A live gate that is green in 10 of 30 runs, with 167 unmarked failures, cannot prove parity or byte-identity. Record and replay the bank before any phase that deletes a v1 path.
