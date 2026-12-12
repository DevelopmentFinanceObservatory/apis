# 06 Target architecture

This document states the internal architecture that serves the `/v2` contract in `05-target-contract.md`. The names are fixed there: answer, dataset (`spec_`), version (`cv_`), job (`job_`), node and card (`card_`), plus problem, owner and release. Infrastructure facts come from `evidence/A17-infra.md` (A17), latency facts from `evidence/A18-performance.md` (A18) and test facts from `evidence/A19-test-portability.md` (A19). Problems (P-), patterns (G-), needs (N-), scenarios (Q-), invariants (I-) and constraints (K-) are defined in `03-problems.md`, `02-needs.md` and `evidence/A16-rationale-invariants.md` (A16). The order of work is in `07-migration.md`.

Every latency and cost figure has a label. [M] is measured, with its source. [E] is estimated from structure or arithmetic. [A] is assumed, meaning a design parameter or a list price not checked against billing. [R] is read from code or a document that records no method. Every latency target is provisional until step 0 has logged per-call timings. E1 to E9 are the experiments in `experiments/`.

The design has two tiers. **Core** is what the core programme builds. **Later** is added when a named trigger fires, and not before. Section 2 lists the later items.

## 1. The architecture in one page

```
 Browsers        SDK and scripts       MCP hosts        Studio harness (ai)
     |                  |                   |                   |
     v                  v                   v                   v
 core, before the public host:  website gateway and ai call `api` by run.app URL with
                                Google ID tokens (IAM), as today
 core, last step:               Cloudflare (Pro) -> api.developmentfinance.org -> ALB host
                                rule -> Cloud Armor (edge header) -> serverless NEG
     |
     v
 api   dfo-<env>-apis, Cloud Run, min 1, CPU always allocated, one uvicorn process
   http, mcp (with the host)     adapters: routes, limits, problems, SSE, MCP tools
   interpret datasets build cards compute    domain
   graph                         release, nodes, one Data Commons client and read cache
   rules                         election, projection, held-back and window predicates
   platform                      settings, budget, memo, jobs, storage, log line, LLM port
     | job row + task                        | Gemini, Jev     | Data Commons mixer, UN DC
     v
 Cloud Tasks (existing queue, plus a background queue) --OIDC--> datasets worker (existing)
 Postgres, existing shared instance: Datasets database (+ memo, id map, holds, counts),
          Presentation database (cards, unchanged until the cards rewrite)
 GCS, existing: datasets-working (30-day lifecycle rule), datasets-pinned (kept versions),
          graph-release, origin-catalogue
 existing jobs: graph-release (every 2 min), datasets-maintenance (daily tasks), migrate jobs
 Website: pages, sign-in, guest cookie, the one token issuer (ES256, JWKS)
```

Five rules shape it.

1. **Large builds leave the API.** Builds over the synchronous estimate (100,000 rows, 40 requests, K-25) run on the worker. Smaller builds run inline in `api`, in a thread, with `pyarrow.csv`, which releases the GIL, at most one per vCPU.
2. **One rule in one place.** Facet election, held-back years, windows, absent readings, identity and units have a single owning function in `rules` or `datasets`, and every reader calls it (G-05, A16 lesson 1). Section 10 lists every copy and the step that deletes it.
3. **Reads change nothing.** No `GET` builds, starts a job, stores a dataset or moves a pointer. One `GET` write is named and exempt by name in CI: `GET /v2/answers` fills the memo and counts the caller's daily answers.
4. **One budget per answer.** The answer request has one deadline, divided among its calls. Other request classes keep today's timeouts until one is shown to stack (C19).
5. **Ready means warm.** An instance answers `/readyz` only after the release, the guides and the model document are loaded. Readiness does not depend on the model key, the token issuer or the memo (K-13, G-15).

## 2. Later items

A later item comes in when its trigger fires. Costs are per month at list price, europe-west1.

| Later item                                                     | Trigger                                                                                                                                                  | Added running cost                                      |
| -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| Second warm `api` instance                                     | More than 1% of requests served by an instance under 60 s old, from the log line                                                                         | +$90 to +$140 [E]                                       |
| Every build on the worker                                      | Interactive answer p95 more than 2 s worse while a build runs in the same instance                                                                       | dev worker min 1, +$40 to +$60 [E]                      |
| Job cancel (`DELETE /v2/jobs/{id}`)                            | Abandoned builds measurably occupy worker slots                                                                                                          | none                                                    |
| API keys (`/v2/keys`)                                          | The first outside developer who needs a higher rate or unattended writes                                                                                 | under $1 [E], one table                                 |
| OAuth for hosted MCP clients                                   | A hosted client needs user identity                                                                                                                      | none                                                    |
| Edge-cached answers                                            | About 1,000 answers a day                                                                                                                                | none on Pro                                             |
| Graph model and checks routes (`/v2/model`, `/v2/checks`)      | The owner rules the Explorer's model public, or an outside data engineer asks                                                                            | none                                                    |
| Cards and pages rewrite, cards in the Datasets database        | Listing one's saved work is asked for, or owners are needed beyond cards                                                                                 | none                                                    |
| SDK generated from OpenAPI                                     | PyPI or npm downloads show users outside the team                                                                                                        | none                                                    |
| Job and schedule consolidation                                 | A job's feature is deleted, or a schedule needs a second copy of a fix                                                                                   | a small saving                                          |
| Tracing (Cloud Trace), SLO alerts, nightly benchmark           | A question the log line cannot answer, or daily volume high enough for a p95 alert to mean something                                                     | Trace under $5 [E], benchmark model spend $5 to $30 [A] |
| Interpretation refactor (context object, `ResolveState` split) | Search fix-to-feature ratio above 3 for a quarter, or a feature that cannot land without adding to `ResolveState`; checked again six months after step 0 | none                                                    |
| Layer and independence import contracts                        | The package cycles have gone by deletion                                                                                                                 | none                                                    |
| Cloud SQL high availability                                    | Owner decision                                                                                                                                           | +$90 to +$130 [A]                                       |
| Cloudflare Business plan                                       | A third rate-limit rule, regex matching, or an origin wait over 125 s is needed                                                                          | +$175 to +$225 [A]                                      |
| Dual-region copy of kept versions                              | Owner decision on regional loss of cited data                                                                                                            | under $5 [E]                                            |

Until the cards rewrite, today's card `PATCH` takes `If-Match`, and Presentation stops writing Datasets tables. Until the interpretation refactor, P-12 stays open.

## 3. Deployable units

All units run one image. Today's values are from A17 §2 and §3.

| Unit                                   | Today                                                                                                                                            | Core                                                                                                                                                                                                                                                                                                                                             |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `api` (`dfo-<env>-apis`)               | 1 vCPU, 4 GiB, min 1, max 5, request-based CPU, concurrency 80 (default), TCP startup probe 240 s, timeout 300 s, IAM invoker only.              | Prod: min 1, max 5 shared across revisions, CPU always allocated, startup CPU boost. Container concurrency 250 with per-class limits in the application. HTTP startup probe on `/readyz` every 2 s up to 240 s, liveness on `/livez`, timeout 300 s. vCPU and memory set from the sweep below. Dev: request-based CPU, min 1, IAM-only, as today |
| `worker` (`dfo-<env>-datasets-worker`) | 2 vCPU, 6 GiB, min 0 dev and 1 prod, max 4, concurrency 1, timeout 1,860 s, internal ingress                                                     | Unchanged. The lease is renewed with every progress write                                                                                                                                                                                                                                                                                        |
| Cloud Tasks                            | One queue: 4 dispatches, 4 a second, 3 attempts, constant backoff 1,680 s                                                                        | The same queue with backoff 180 s [A], since a renewed lease lapses within 120 s of a dead worker. A second queue for `priority=background` with 1 concurrent dispatch                                                                                                                                                                           |
| Jobs and schedules                     | graph-release every 2 min, origin-catalogue every 15 min, search-catalogue, datasets-maintenance (daily tasks), two migrate jobs, reference gate | graph-release also marks stale datasets, and an hourly sweep of base refresh dates marks datasets with base sources (section 6). datasets-maintenance `age-operations` runs the daily deletes (section 5). The reference gate goes with the reference table. Other jobs stay                                                                     |

**`api` size.** Interpretation is Python in one uvicorn process (`Dockerfile:120`), so a second vCPU serves only work that releases the GIL: `pyarrow.csv`, Parquet writes, gzip and socket I/O. Two vCPU earns its cost only if inline builds overlap answers. One 100,000-row inline build measured a concurrent-request p95 of 42 to 75 ms against 6 to 9 ms idle, and two inline builds at once 44 to 75 ms [M, E3]. The concurrency sweep in step 0 runs at 1 and 2 vCPU, with and without an inline build, and picks the smaller size that meets the answer targets. The start value is 2 vCPU [A].

Memory, from the repository's measurements [M where marked]:

| Item                                                                    | MiB                   |
| ----------------------------------------------------------------------- | --------------------- |
| Composed app before the catalogue [M, `deploy/origin-catalogue.md:142`] | 1,170                 |
| Two catalogue builds resident during a swap, 2 x 1.64 x 384 [M]         | 1,260                 |
| Two graph release parts on the in-memory filesystem, 2 x 240 MB [M]     | about 460             |
| Graph read cache [A]                                                    | 256                   |
| Before any request                                                      | about 3,150 (3.1 GiB) |

That sits at the 80% memory alert of a 4 GiB instance (3.28 GiB) before one request or one inline build. `api` runs at 8 GiB while two releases are resident during a swap, as they are today [E]. A swap that loads without a second full copy would allow 4 GiB, and the sweep measures resident memory to decide.

**Start time.** A code comment records 61 to 90 s for a dev instance start, p10 to p90, with no method [R, `src/graph_api/config.py:74-77`]. Import is 3.0 s offline for five surfaces [M, E7]. The code that runs offline or can be read explains 23 to 47 s of it [E, E7]. A18 estimates 6 to 25 s [E], below the measured offline floor of 12 s [M, E7]. The rest of the gap is unexplained. The stage lines `apis_startup_begin`, `search_startup_stage`, `graph_release_opened`, `entity_pack_built` and `apis_app_built` exist today. Step 0 reads them in prod, adds one stage line per surface lifespan and splits the time by stage. Until that split exists, a crash or scale-out leaves up to about 90 s on the remaining capacity, and the second warm instance is the fix if the trigger in section 2 fires.

## 4. Stores

No new database, bucket or service. Today's databases and buckets stay (A17 §3).

| Store                     | Contents                                                                     | New in core                                                                                                                                                                                                                                                                                                                               |
| ------------------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Datasets database         | Definitions, versions, heads, operations (jobs), daily limits                | `memo`; `id_map` (version 1 `spec_` to version 2 `spec_`); `hold` (version or dataset, holder); version columns `kept_at`, `released_at`, `withdrawn_at`, `withdrawn_by`, `withdrawn_reason`, `replaced_by`; dataset columns `last_used_at`, `stale_at`; `version_source` (version, source, revision); job columns (below); `daily_count` |
| Presentation database     | Cards, compositions, shares                                                  | `If-Match` on `PATCH`. Card writes call `datasets.hold` and `datasets.release` in process and do not write Datasets tables                                                                                                                                                                                                                |
| `datasets-working` bucket | Built versions: canonical Parquet, default CSV, xlsx and bundle once written | Its 30-day lifecycle rule is the version expiry                                                                                                                                                                                                                                                                                           |
| `datasets-pinned` bucket  | Pinned objects today                                                         | Copies of kept versions                                                                                                                                                                                                                                                                                                                   |
| Release buckets           | graph-release, origin-catalogue, search-catalogue                            | None                                                                                                                                                                                                                                                                                                                                      |

Job columns on the operation row: `kind`, `lease_until` (renewed), `oom_attempts`, `priority`, `caller`. Today's `dispatched_at` stays. A partial unique index on (dataset, fingerprint) where status is not terminal makes an identical request join a running job and a repeat after a finished or failed job start a new one (I-22).

`daily_count` has one row per caller, UTC day and class (`answer`, `build`, `card`), and one global row per day for model spend. Only `answer`, `build` and card requests write it, and they write already.

`memo` has one row per answer, extraction reading or answer-named definition: key hash, kind, value, created and expiry at 7 days [A]. Object keys follow from the `cv_` (`{cv}/canonical.parquet`, `{cv}/default.csv`, `{cv}/data.xlsx`, `{cv}/bundle.zip`), so no rendering table exists.

**Connection budget.** `api` 12 per instance (today's 10 plus 2), up to 5 instances, 60; worker 10 by 4, 40; website 25; ai 20; jobs 10; reserve 10. Total 165 of 300, as today's budget comment (A17 §3). A request waiting under `Prefer: wait` uses a connection only during every 250 ms job read.

## 5. Retention

Data are temporary by default and kept by a card (05 §5 Retention).

1. **Expiry is the bucket's.** A built version's objects go to `datasets-working`, whose lifecycle rule deletes them at 30 days. No sweep code runs for objects.
2. **Keeping is a copy.** When a card holds a version, `datasets.hold(cv, holder)` inserts a `hold` row, copies the version's objects to `datasets-pinned` with `if_generation_match=0`, so a repeat is free, and sets `kept_at`. Holders are a fixed card or page, a `source` card, and a kept derived version that takes the version as an input. A live card holds its dataset. The build of a held dataset's new version copies and holds that version and releases the live card's hold on the one before. Cards made without a token hold nothing.
3. **Release restarts the clock.** When the last hold on a version goes, `released_at` is set. The daily delete removes pinned objects of versions released more than 30 days ago.
4. **The daily delete** runs in the existing `age-operations` task. It keeps an unkept version's row, without its preview, while its dataset definition lives, so a rebuild reads under the recorded window end and resolved periods. The bucket rule deletes its objects at 30 days. It deletes released versions' pinned objects after 30 days, and their rows then stay as unkept rows do. It deletes dataset definitions with no hold and no kept version whose `last_used_at` (creation, version request, card) is more than 12 months old [A], with their version rows. It deletes job rows over 30 days, expired memo rows and `daily_count` rows over 35 days. Statements are batched by index. At today's volume the statements run in seconds [E].
5. **No purge on expiry.** A stored-class response stays in any cache for one day (`max-age=86400`), so an expired version leaves every cache within a day.
6. **Expired reads.** A version row past expiry, or a missing object, answers `410 version_expired`, action `fix`, `next` the build request. A rebuild from unchanged data returns the same `cv_` and rows, with a new `built_at`. It reads under the window end and resolved periods the version row recorded.
7. **First durable use.** Datasets an answer only names live in the memo. The answer writes one memo row of kind `definition` per dataset it names, keyed by the `spec_` id, and every route that takes a dataset id reads it for the memo's 7 days. A dataset row is written at the first version request, card or `POST /v2/datasets` (I-11).
8. **Migration.** Today's pins become kept versions with a hold from the card or share that made them. Frames that cards cite in ai's stores are back-filled as kept versions before those stores go. Nothing else moves between buckets.

What today's tier, pin, renewal, reference and export code reduces to [E, from a count of the files]:

| Today                                                                                        | Lines today      | After                 |
| -------------------------------------------------------------------------------------------- | ---------------- | --------------------- |
| `doors/pin.py` (frame promotion walk, three budgets, repair paths)                           | 465              | about 60              |
| `retention_admission.py` (copy claims, leases, refunds)                                      | 556              | 0                     |
| Pin kinds and claim code in `allowance.py`                                                   | about 400 of 737 | 0                     |
| `retention.py` (serving-frame walk)                                                          | 152              | about 10              |
| `operations/renewal.py` and renewal call sites                                               | about 550        | 0                     |
| `reference_store.py`, `reference-gate`, `list-frame-references`                              | about 775        | 0, the `hold` table   |
| `reconciliation.py`, `sweep` and `sweep-export-claims`                                       | about 250        | 0, the lifecycle rule |
| Exports (`exports.py`, `doors/exports.py`, `export_store.py`, `codes_exports.py`)            | 1,675            | about 150             |
| Tier branches in `artifact_store/store.py`, pin paths in `presentation_store/frame_store.py` | about 600        | about 100             |
| **Total**                                                                                    | **about 5,400**  | **about 320**         |

About 10,000 to 15,000 test lines go with them [E]. So do the copy-claim table, `artifact_reference`, two scheduled tasks, three budget settings and the website's tier header logic.

## 6. Builds and jobs

**Admission.** `POST /v2/datasets/{id}/versions` reads the dataset and its newest version. A stored version that is not stale is served at once, with no upstream read. Otherwise the cost estimate runs (G-07). Over 2,000,000 rows or 800 source requests the request refuses with `422 too_many_rows`. Anonymous callers stop at 100,000 rows; larger builds answer `401 unauthenticated`. A caller may have 4 queued jobs. The fifth answers `429 rate_limited`.

**Inline builds.** Under the synchronous estimate the build runs in `api`, in a thread, with `pyarrow.csv`, at most one per vCPU. It writes the canonical Parquet and the default CSV to `datasets-working`, the facts with labels frozen and a 50-row preview, then the version row. A build that outlasts the caller's wait continues in its thread, and the request answers `202` with a job whose row the thread updates. Inline builds reuse the instance's graph read cache, so a build after an answer reads members the answer already read (O6). xlsx and bundle are rendered only on the worker, after the build, whatever its size. An xlsx render of 100,000 rows in `api` puts the concurrent-request p95 at 223 to 1,077 ms [M, E3]. After the version row, the inline build's request queues a worker task that renders the xlsx and the bundle. A `GET` for either before it is stored answers `503 service_unavailable` with cause `file_pending` and `Retry-After`, action `retry`. xlsx above 1,048,576 rows refuses with `422 too_many_rows`. An option is to set `sys.setswitchinterval(0.0005)` in `api`, which removes the stall in E3's test and needs a production sweep before it is adopted.

**Worker builds.** Larger builds insert a job row and create a Cloud Task, as today. The worker builds in 8,192-row slices, writes progress every 1.5 s, and renews `lease_until` (120 s [A]) with every progress write. A claim on a job whose lease has lapsed takes it with the attempt count as fencing token (G-07). At the end of the build the worker writes the Parquet, the CSV, the xlsx (up to 1,048,576 rows) and the bundle, so no `GET` renders a file. The job is `succeeded` only once the version and its facts are readable (I-22). A failure stores the problem the synchronous call would raise (Q-08).

**Out of memory.** A worker killed for memory leaves the job's lease to lapse. The retry increments `oom_attempts`. After two such attempts the job fails with `422 too_many_rows`, and a repeat for the same dataset and fingerprint within 24 hours [A] gets the same problem without a build.

**Lost dispatch.** Today's recovery stays: `dispatched_at`, and `claim_dispatch_retry` run by job reads and joins (`operations/dispatch.py`). The daily maintenance task also re-dispatches queued jobs with no claim for 10 minutes [A].

**Background work.** `priority=background` answers `202` at once and goes to the background queue, which dispatches one task at a time.

**Waits.** `Prefer: wait=N` on the version request and the job read, at most 60. The version request waits 25 s when `Prefer` is absent. A job read without `Prefer` returns at once. A waiting request reads its job row every 250 ms through a pooled connection it releases between reads. Open waits are capped at 3 per caller and at a per-instance figure set from the sweep. Over either cap the reply is `202` at once with `Location` and `Retry-After` from the estimate and progress (O10). MCP `get_data` on a job id waits `min(25, budget - elapsed - 2)` seconds, where `budget` is the 45 s tool limit DFO sets (`EXTERNAL_CALL_LIMIT_S` in ai).

**One release per build (I-21).** A build reads one release from start to end. If the source changes under it, the build fails with `503 upstream_version_changed`, action `retry`.

**Stale marking.** The release builder writes a `source_revisions` part with one revision per DFO provenance. Each build records the revision of every source it read in its trace and in `version_source`. When graph-release flips the release, it diffs that part against the previous release's and sets `stale_at` on datasets whose newest version read a provenance that moved, by a join on `version_source`. A flip that moves only the DC serving revision or the builder marks nothing. A derived dataset is stale when an input is. Base Data Commons and UN System data are outside the release (K-23) and publish no revision. An hourly task reads the refresh dates of admitted base provenances in one batched read and marks datasets whose base sources moved. Datasets with a base or UN source are marked stale 24 hours [A] after their newest build, and DFO datasets after 7 days [A] for Spanner edits made without an import. The owner confirms the windows. A catalogue flip marks datasets whose sources' horizon or admission moved, and a deploy marks datasets whose recipes changed. A stale dataset's version request builds; a derived build first builds any input with no stored version or a stale one, in the same job, and its progress counts both. Nothing reads upstream on a request to decide freshness. Today's head check, the head rule in `current.py`, `operations/head_check.py` and `doors/heads.py`, is deleted with step 4.

**Release swap.** Today a swap enters `ByteLedger.exclusive`: it waits for every frame in flight, and no frame starts until the flip ends (`graph_release/service.py:15-17`). In `api` that guard stays. A swap waits for at most one inline build per vCPU. Such a build is under 100,000 rows and a few seconds [E], with about 0.7 s of CPU per 100,000 rows [M, E3]. New inline builds wait for the flip. Answers and reads continue with the old release throughout. On the worker a swap happens only between jobs, so a 1,500 s build never blocks a flip and never sees one. If swap waits show in the log line, frames keep a reference to their release and the exclusion goes (risk 9).

## 7. Answers

**One facade.** `interpret` exposes `answer(question or parts, context)`, which yields events, and `describe(dataset)`, which composes the answer for an edited or derived dataset without a model call (I-14). Routes, MCP tools and the remaining `/api/v1` answer routes call only these.

**Order.** Emit `accepted`, then take an answer slot (per-instance class limit), so the first event never waits on the slot (Q-01). Normalise, look up the memo, run the exclusion read and extraction in parallel, emit `interpretation`, run the parts (at most 6), emit `part`, write the memo, emit `result`. Text edits (`POST /v2/answers` with `base`) read the stated scope once with a model and echo the `set`. `POST /v2/datasets` never calls a model.

**Memo key.** The key combines four things. The first is the normalised input. The second is the release content the interpreter read, meaning the code index, catalogue and coverage parts. The release id is left out, so a flip that changes only other parts keeps the memo. The third is a hand-assigned answer version. The fourth is the resolved model names, including the model version the provider returns. Model names and binder settings are read at start, so a Terraform change of model moves the key. A CI test fails when a prompt or output schema changes without an answer-version bump.

**Dated and undated keys.** An answer that read a relative date ("last year", "latest", "past five years") is stored under a key that adds the UTC day, with `read_on` set. Lookups try the undated key, then the dated key for today. An answer is stored under the undated key only when the interpretation states that it read no date.

**What is stored.** Complete answers whose samples agree and whose reads all finished. A part cut by the deadline sets `partial: true` and the answer is not stored (Q-16, lesson 6). A wrong stored answer is removed by `admin purge --question` or `--dataset`, or for all answers by an answer-version bump.

**Write before `result`.** The memo is written before the final `result` event, and an answer runs to completion after its client disconnects, with CPU allocated. A repeat after the run is a memo hit. There is no single flight across instances. A repeat during a run starts a second run. At about five searches a day [M, A15] that is rare, and its cost is one more model run.

**Deadline.** The answer keeps today's 45 s soft deadline until the eval corpus has run under 15 s and the share of answers that change is known. The 15 s deadline is adopted only then, with a guard objective keeping partial answers under 2%. The headline Q-01 metric is the time until `interpretation` is shown.

**Graph reads.** Every Data Commons graph read gets a cap of 2.5 s [A] and is paged where it walks members, so a large-scope read is several bounded reads, not one cut read. Hedging starts once step 0 has per-endpoint timings: every endpoint hedges at its measured p90, which keeps hedges near 10% of reads by construction. Until then only SDMX `/data` hedges, as today (O1). The client is the one Data Commons client in `graph`, shared by every module and read through one cache per process (O6).

**Stream.** Five events: `accepted`, `interpretation`, `part`, `result` and `error`, and a comment every 15 s. The buffered body drains the same generator, so `result` equals it by construction (Q-17).

## 8. Limits and cost control

| Control               | Where                            | How                                                                                                                                                                                                                                     |
| --------------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Per-minute rate       | `api`, in process                | A token bucket per caller and class (`answer`, `build`) at the tier rate in 05 §7. Instances keep separate buckets, so during a scale-out a caller can briefly exceed the rate. Reads are not metered beyond the edge flood guard       |
| Daily limit           | Datasets database, `daily_count` | One upsert per `answer` or `build` request, which writes already. A failed write returns its unit (I-63). Resets at 00:00 UTC                                                                                                           |
| Card writes           | `daily_count`, class `card`      | 500 a day per owner. A guest's writes also count against its address at 500. MCP cards without a token count against the address at 50 a day                                                                                            |
| Model-spend breaker   | `daily_count`, global row        | An answer that calls a model adds its token cost. At the owner's ceiling, answers come from the memo only and other questions answer `503 model_unavailable` with `Retry-After` until 00:00 UTC                                         |
| Anonymous builds      | Admission                        | Stop at 100,000 rows, 4 queued jobs and 3 open waits per caller                                                                                                                                                                         |
| Caller key            | `api`                            | Token subject, else an HMAC of the client address (G-14), IPv6 keyed by its /64. The address header is trusted only on requests with the edge header. Before the public host it comes from the website's existing `x-dfo-caller` digest |
| Per-class concurrency | `api`, per instance              | Answers, inline builds (one per vCPU), open waits and open streams are counted apart, all from the sweep. A full answer class answers `503 capacity_exhausted` with `Retry-After` after `accepted`                                      |

**Postgres fault.** Daily counts, the spend row and the memo lookup run with a 50 ms statement timeout [A]. On a fault or timeout the per-minute rate stays in force, the daily count and the memo lookup are skipped, and the request goes on. Routes that need a stored row answer `503 upstream_unavailable`. The edge keeps serving what it has cached.

**Dev** stays IAM-only (`allow_unauthenticated = false`). Tests, the eval and the benchmark call it with ID tokens. The dev Gemini key and mixer are not reachable from the internet.

## 9. Edge and public host

**Before the public host.** Browsers reach `/v2` through the website's server-side gateway, which forwards to the `api` run.app URL with an ID token and the `x-dfo-caller` digest, as it forwards `/api/v1` today. ai calls the run.app URL with its ID token. ai's MCP server keeps `/mcp` and calls the one-call data path, and loses its frame store, definition store and mint ledger. The PNG renderer stays in ai's presentation-mcp. `/v2` responses have their cache headers, but nothing at the edge stores them.

**The public host** is the last step of the core programme, behind an owner go or no-go once the data path and answers are in use through the internal path. In its light form it adds:

- A proxied Cloudflare record `api.developmentfinance.org`, covered by the wildcard certificate, and one host rule on the existing ALB to a serverless NEG (A17 §8).
- `api` ingress "internal and load balancer" with unauthenticated invocation, since a NEG does not send an identity token. Authentication moves into the application. Internal callers (website, ai, telemetry jobs, the deployer warm-up) use the public host, because their direct VPC egress covers private ranges only and their calls to a run.app URL count as external. Their hop goes through Cloudflare: 30 to 80 ms [E] against 20 to 60 ms direct.
- Every remaining `/api/v1` and Graph Explorer route requires the existing caller-principal header. It is a Secret Manager secret the website and ai already have. IAM does not guard the service once it is open to the load balancer.
- Cloud Armor's edge-header rule, with the header value rotated through Secret Manager.
- The flood guard merged into the existing data-API rate-limit rule's expression. The Pro plan allows two rate-limit rules and both are in use; it has no regex, so paths match by wildcard (`cloudflare_rules.tf:127,173`). The rule's custom response is a problem body with `Retry-After`.
- A cache rule on the host for `GET` and `HEAD` that follows origin `Cache-Control`. Version facts and stored card revisions are cached by URL. Purge is by URL. Purge by tag also works on this plan (`cloudflare_rules.tf:236`).
- The origin timeout of the Pro plan, 100 s, is respected because no response computes that long before its first byte. SSE flushes `accepted` first, waits are at most 60 s, and inline files are under 100,000 rows.
- The MCP adapter moves into `api` at `/v2/mcp`, the only MCP address. `mcp.developmentfinance.org/mcp` redirects there. The PNG renderer moves into `cards` (39 to 105 ms a render [M, ai]). A card revision's image is rendered on first request and stored in `datasets-pinned`. A live card's image is rendered per request under the short class.
- The website gateway shrinks to page concerns. `X-Robots-Tag: noindex` and a robots disallow on the host. `q` is redacted in logs.

Before it opens to everyone, the host runs behind Cloudflare Access, as `preview.` does today, for edge tests: cache-class headers, purge by URL, the flood guard's body.

**Access.** One issuer, the website. Tokens are JWTs, ES256, lifetime 10 minutes, audience `api.developmentfinance.org`, with a `scope` claim (`cards`, `builds`). The Studio harness obtains a website-signed token for its user on every relayed turn, or acts as a guest. `api` verifies in process against the website's published keys, which load at start and are cached in the image's last known copy; an issuer outage degrades writes and leaves the instance ready. A token with an unknown `kid` triggers at most one reload per 60 s across the instance. MCP callers are anonymous by default, counted per address. CORS sends `Access-Control-Allow-Origin: *` on public reads and an allow-list of first-party origins on writes, with `Access-Control-Max-Age`.

**Cache classes**, set by route in one place and checked by a CI test per route class:

| Class    | `Cache-Control`                                   | Validator   | Routes                                                                                                             | Removed from the edge                        |
| -------- | ------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------ | -------------------------------------------- |
| stored   | `public, max-age=86400`                           | strong ETag | 10; 18 with `revision=`                                                                                            | ages out in a day; purged by URL on takedown |
| short    | `public, max-age=0, must-revalidate, s-maxage=60` | ETag        | 1, 2, 6, 7, 9, 13, 14, 15; 11 with `format=json`; 17 with `listed=true`; 18 without `revision=`                    | ages out in 60 s                             |
| no-store | `no-store`                                        | none        | 3, 4, 5, 8, 12, 16, 19, 20, MCP; 11 for a file (the `302`); 17 with `owner=me`; 18 when unpublished; every problem | never stored                                 |

Any response built from a cut read is `no-store` whatever its route. Files are not cached by URL. Route 11 answers a `no-store` `302` to a storage URL signed for 5 minutes, and storage serves the bytes.

## 10. Modules and duplicate rules

One Python distribution, one image. Every module is stated by responsibility and what it may import.

| Module        | Responsibility                                                                                                                        | May import                                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `platform`    | Settings, answer budget, problem registry, Postgres pools, GCS, Cloud Tasks, job lease and fencing, memo store, LLM port, log line    | third-party libraries                                   |
| `rules`       | Pure predicates: facet election and ranking, projection, held-back years, windows, absent readings, the five-tuple type               | nothing in this repository                              |
| `compute`     | The analysis engine: verbs, step grammar, rolling periods, summable axes (G-11)                                                       | nothing in this repository                              |
| `graph`       | Release loading and swap, nodes, coverage, code index, origin catalogue views, the one Data Commons client and read cache             | `rules`, `platform`                                     |
| `datasets`    | Identity version 2, id map, registry, edits, derived definitions, holds and retention                                                 | `graph`, `rules`, `compute`, `platform`                 |
| `build`       | Materialise, frame build, units, content version, facts, file writers, cell safety                                                    | `datasets`, `graph`, `rules`, `compute`, `platform`     |
| `interpret`   | The question pipeline behind one facade, sentence and outcomes                                                                        | `datasets`, `build.units`, `graph`, `rules`, `platform` |
| `cards`       | Today's Presentation store and assembler, PNG renderer (with the host)                                                                | `datasets`, `build`, `graph`, `platform`                |
| `http`, `mcp` | Routes, token check, limits, problems, cache headers, SSE, the `/api/v1` code until every group is removed; MCP tools (with the host) | everything above                                        |

`graph` imports `materialise` in 25 places today, including the Data Commons client `materialise.graph`, facet profiles and `is_projection`. The first pull request moves the Data Commons client into `graph` with a shim. The predicates move into `rules` one per pull request behind the eval gate.

**One import contract** runs as a ratchet: FastAPI, Starlette, Gemini, httpx and the Google Cloud SDKs may not be imported by `rules`, `compute` or the identity module. Its exception list only shrinks.

**Duplicate-rule inventory.** The table lists every copy, its owner and the step in `07-migration.md` that deletes it. Steps: pre-step deletions, step 0, memo, contract fold, identity, data path, answers, clean-up, public host.

| Rule                 | Copies (path)                                                                                                                                                                                                              | Owner                                  | Deleted in                                                                                        |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Absent readings      | `src/search/engine/options/population.py:93`, `src/search/engine/retrieval/read_plan.py:287`, `src/datasets_api/adapter.py:179`                                                                                            | `rules.absent_readings`                | clean-up                                                                                          |
| Window               | `packages/dfo-data-tools/src/materialise/window.py` mirrors `src/search/models/grammar.py:129` `in_window`                                                                                                                 | `rules.window`                         | clean-up                                                                                          |
| Held-back years      | Readers `src/search/engine/retrieval/held_back.py:93`, `src/datasets_api/manifest.py:592`, `materialise.held_runs`. The readers keep different inputs (facet metadata, rows)                                               | `rules.held_back` predicate            | clean-up, readers stay                                                                            |
| Facet election       | Owner `materialise/group_facets.py` (`elect_probes`, `elect_group`, `rank_group`); Search's `retrieval/facet_election.py` composes over it; family election in `retrieval/bound_values.py` "matches the mint" by docstring | `rules.election`                       | clean-up                                                                                          |
| Five-tuple           | `src/search/engine/retrieval/facts.py:28`, `packages/dfo-data-tools/src/statvar_members/types.py:34`, `packages/dfo-data-tools/src/code_index/export.py:1744`                                                              | `rules.FiveTuple`                      | clean-up                                                                                          |
| Identity role keys   | `materialise/recipes.py:46` copies `search.models.identity._IDENTITY_ENTITY_ROLE_KEYS`                                                                                                                                     | `datasets` identity                    | identity                                                                                          |
| Rolling periods      | `packages/dfo-analysis-engine/src/dfo_analysis_engine/rolling.py`, `packages/dfo-data-tools/src/assembler/rolling.py`, spec-kit `dfo_frame_grammar.rolling`, a copy in ai                                                  | `compute.rolling`                      | spec-kit copy at contract fold, ai copy at data path, assembler copy at the cards rewrite (later) |
| Bound unit gate      | `phase_answer`, `promote_finalize`, `candidate_unit_election` around `src/search/engine/region/bound_unit_gate.py`                                                                                                         | `bound_unit_gate.py`                   | answers                                                                                           |
| Result assembly      | Resubmit and promote assemblers (`engine/entry/dataset_resubmit.py`, `region/resubmit*.py`, `region/promote_*.py`, 4,784 lines); `_preview_reader` at `phase_answer.py:895` and `promote_finalize.py:92`                   | `interpret.describe`                   | answers, once edits read stored datasets                                                          |
| Pointer recheck loop | `graph_release/service.py:650-672`, `origin_catalogue/service.py:150-185`, `src/search/catalogue/service.py:98-125`                                                                                                        | one follower in `artifact_publication` | pre-step deletions                                                                                |
| `version.py`         | Five copies (`datasets_api`, `graph_api`, `presentation_api`, `skills_api`, platform)                                                                                                                                      | `platform`                             | pre-step deletions                                                                                |

About 50 "Mirrors" comments and 152 mentions of the Datasets mint in `src/search` mark further parallel rules [M, count]. These are added to the inventory when their owners are named.

## 11. Cold start, readiness and rollout

Lifespan loads these items, in parallel where independent:

- Settings validation.
- Postgres pools and a schema version check (an instance stops start against a database older than its image, K-24).
- The release (graph views, code index, coverage, origin catalogue part, conversion catalogue, model document, entity pack).
- The guides, the website's keys, and the heap freeze.

The Gemini and Jev key checks run beside it. A rejected key makes the answer class unavailable and leaves the instance ready. An unreachable database at start leaves the schema check to the first request that needs it.

`/livez` returns a constant. `/readyz` returns 200 after lifespan. The startup probe polls it every 2 s for up to 240 s, so a scale-out instance takes traffic only when warm. With CPU always allocated, release swaps, memo writes and log export run between requests (K-28).

**Rollout.** Every deploy makes a new revision take all traffic, as today (A17 §6). Cloud Run drains the old revision; streams and long polls cut by the drain are retried by the client, which a dropped stream already needs. With min 1 and a shared max of 5, the new revision needs one instance slot. A new answer version changes the memo key, so a deploy that bumps it starts with an empty memo.

## 12. Observability and CI gates

**One log line per request** goes into the existing BigQuery log sink. It records the route template, status, problem code, tier and cache result (memo hit). It records per-upstream timings (stage, model or endpoint, latency, hedged, cut), model calls and tokens. It records Postgres, CPU and wall milliseconds, time to `accepted` and to `interpretation`, instance age, release and answer version. The worker writes one line per job phase. `q` is redacted. `Server-Timing` and `Trace-Id` go on every origin response, and `traceparent` is passed to the worker, Gemini and Data Commons calls.

**A weekly saved query** reads percentiles per journey against the targets in section 14, the share of partial answers, memo hit rate, release flips per day, cut reads by class, and model spend. A 20-question, 5-dataset benchmark script runs on demand against dev.

**CI gates.**

- The eval gate: a full-corpus bank of model, graph, SDMX and staged-data reads, replayed offline on every pull request with a pinned clock and joined reads, compared through the neutral answer view, failing on any bank miss. The live gate runs nightly as a trend.
- "GET changes nothing": every `GET` in the suite runs against a snapshot of the resource tables, exempting the named write. A ratchet over routes as they move.
- Stream equals buffered body, one test on recorded model responses.
- Invariant grids and identity vectors, including version 2 vectors over a test taxonomy, a test that every positive old vector maps to exactly one new id, and a test that every negative vector stays refused.
- An invariant register, I-01 to I-67, with a test id per new or changed row; CI fails on such a row without one.
- A cache-class assert per route class, including `no-store` on a cut read.
- Golden byte vectors for the Parquet, CSV and facts writers.
- An MCP text size test on the largest corpus answer (six parts) and a 44-series version.
- The prompt-without-version-bump test (section 7), and the import contract (section 10).
- `oasdiff breaking` joins when v2 is declared stable.

## 13. Operations

**Region and recovery.** Prod runs in one region, `europe-west1`, with Cloud Run, Cloud SQL, GCS and the mixer in it (A17 §7). Cloud SQL is zonal with point-in-time recovery on. A zone or instance loss is restored from PITR to a new instance: RTO 4 hours [A], RPO 5 minutes [A] for Postgres. Built but unkept versions do not need a backup, because they rebuild to the same `cv_`. Kept versions sit in the regional pinned bucket with 90-day soft delete. A regional loss loses them until the owner chooses a dual-region copy (section 2). HA is an owner decision at +$90 to +$130 a month [A]; without it, a Postgres outage stops builds, cards and stored reads, and the edge and the per-minute rate keep working. A restore drill runs once before the public host.

**Takedown** is a closure, run by `admin takedown cv_...` in the maintenance job. It marks the version withdrawn with who, why and when (`withdrawn_by`, `withdrawn_reason`, `withdrawn_at`, and `replaced_by` for a correction). It finds every derived version that names it in `inputs`, recursively, and every fixed card that holds any of them. It marks those withdrawn, deletes their objects from both buckets, and purges their URLs at the edge. A withdrawn version answers `410 version_withdrawn`. A corrected one answers `410 version_replaced`. Private caches may keep its facts for up to a day. A signed file URL lapses in 5 minutes. The version columns are the audit record and are never deleted.

**Account deletion.** The website calls one first-party operation when an account is deleted: the owner's cards are withdrawn, their holds released (the 30-day clock restarts), and the subject's `daily_count` rows deleted. Address digests in `daily_count` are deleted after 35 days. Who may order a takedown, and whether a deleted owner's cited versions stay kept, are owner decisions.

**Runbooks.** Today's `deploy/*.md` stay for the jobs that stay. The takedown, purge and restore commands get one page apiece.

## 14. Performance budgets

Targets are A18 §5's, all provisional. Hop costs are 30 to 80 ms [E] from client to Cloudflare to `api`, 2 to 10 ms [E] for a Postgres statement and under 1 ms [E] for a token check.

**(a) Cold question, streamed.** At A18 §1 midpoints:

| Step                                                   | Time at the client                      | Basis       |
| ------------------------------------------------------ | --------------------------------------- | ----------- |
| Network and admission                                  | 0.08 + 0.02 = 0.10 s                    | [E]         |
| `accepted`                                             | about 0.1 s                             | [E]         |
| Extraction (parallel with exclusion read)              | + 1.2 s = 1.3 s, `interpretation` shown | [M, A18 §1] |
| Re-extraction when the exclusion read blanks text (C6) | + 1.0 to 1.4 s on that path             | [M]         |
| Recall, shapes and place probe                         | + 0.45 + 0.45 = 2.2 s                   | [M, K-07]   |
| Quantity read and bind                                 | + 1.35 = 3.55 s, first definite part    | [M, A18 §1] |
| Observations preview                                   | + 1.05 = 4.6 s complete                 | [M, A18 §1] |

The targets are first event 0.3 / 0.5 s, interpretation 1.3 / 2.5 s, first part 3 / 6 s and complete 4 / 10 s. The arithmetic gives 3.55 s and 4.6 s at p50, above the targets. The quantity read before recall (O3) and the Jev binder's early start bring the first part to about 3.2 s server time [E, A18 §5]. The p95 cannot be derived. The per-call caps chain to 5 + 2.5 + 2.5 + 4 + 1.5 + 3 = 18.5 s, and Gemini's tail is unmeasured. Step 0's per-call log line decides it.

**Repeat wording.** The network takes 0.03 to 0.08 s and one memo read takes 2 to 10 ms [E]. With admission, the total is 0.1 to 0.3 s at the client [E]. The target is 0.2 / 0.5 s. Today's in-process cache answers in 1 to 4 ms of service time [M, A18 §2a] on the same instance only. Every memo-key change empties the memo, so the hit rate depends on release flips per day and answer-version bumps, which step 0 measures.

**(b) Refine.** A `set` edit is document surgery and reads of the edited scope, with no model. It takes 0.65 s p50 and 2.0 s p90 today [M, A15]. Target 0.6 / 2 s.

**(c) Stored version.** For facts, the network takes 0.03 to 0.08 s, two Postgres reads take 4 to 20 ms and there is no upstream read, which gives 0.1 to 0.3 s [E]. A file adds `303`, `302` and a storage first byte of 30 to 100 ms [E], which gives 0.2 to 0.5 s. Target 0.6 / 1.5 s. A stale dataset builds instead.

**(c) First build under 100,000 rows, inline.** 7.16 s at 10 members today [M, A18 §2c], of which about a third is CSV parsing under the GIL [M]. `pyarrow.csv` removes most of it, which gives 7.16 s less 1.7 to 2.4 s = about 4.8 to 5.5 s [E], with no dispatch hop. Target 5 / 15 s, at the edge of the arithmetic. The 15.11 s measurement is 44 members and 250,000 rows, which goes to the worker.

**(c) Large build, completion seen.** The waiting request reads the job row every 250 ms, so completion is seen within about 0.25 s [E] against up to 8 s of poll quantisation today [M, A18 C12]. A burst over the prod worker floor of one instance starts workers cold. Target build + 1 s / build + 3 s.

**(d) Agent, one `get_data`.** For stored data and a repeat question, a memo read plus stored facts in process take under 0.6 s p50 [E] against 1.5 to 3 s today [E, A18 §2d]. For a new question and new data, a cold answer takes 3.5 to 4.6 s. An inline build adds 4.8 to 5.5 s, less 0.3 to 1.5 s of member reads already in the instance's graph cache (O6). That gives about 8 to 9 s p50 [E]. Inside the 45 s host cap (K-27) the job wait is `min(25, 44 - elapsed - 2)`.

**(e) Studio turn.** API tools are 15 to 30% of a 38 s median turn [E, A18 §2e]. Before the public host every tool call is one in-region hop of 20 to 60 ms [E]. After it, the hop is 30 to 80 ms through Cloudflare [E]. The target is API tools under 20% of the turn.

**(f) Explorer.** Today's Graph routes, with the schema and usage documents built before ready, respond in under 1 s warm [E]. Target 1 / 2 s.

**(g) Instance ready.** It was measured at 61 to 90 s in dev [M]. The target is 10 / 20 s. A18 estimates 6 to 25 s once nothing builds lazily [E]. The difference is what step 0 must measure. A request on a new instance waits for nothing, because the probe withholds traffic until ready.

## 15. Where the invariant families live

| Family (`02-needs.md` §4)                                                 | Home                                           | Test today                                                                                                              | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. One computed id (I-01 to I-07, I-09 to I-11)                           | `datasets` identity and registry               | `tests/engine/test_identity_vectors.py`, `tests/spec_registry/test_identity_vectors_cross_check.py`                     | I-02 repaired by identity version 2. It hashes the shape, the bound slots, an `absent` slot for each property of the definition's family that it excludes, and `family` where the five-tuple has more than one family and its provenance gives none. Families and their properties come from a taxonomy frozen once from a named graph release and checked in, so the id reads no graph and no release. The registry row records the identity version. Search mints version 2 from the taxonomy instead of the recall pool. Datasets drops `canonical_identity` at hash time, `served_spec_id` and `spec_alias` in favour of the id map. I-11 applies as written: answer-named datasets live in the memo, and a row is written at the first version request, card or `POST /v2/datasets` |
| 2. Deterministic edits and replays (I-08, I-12 to I-14, I-29, I-30, I-33) | `datasets` edits, `interpret.describe`         | resubmit corpus cases in the eval                                                                                       | I-14 and I-30 change form: a replay reads the stored dataset                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| 3. Immutable versions (I-15 to I-22)                                      | `build`, `datasets` retention, `platform` jobs | `tests/materialise/test_content_version.py`, `test_content_version_stability.py`                                        | I-15: `cv_` hashes the dataset id and the canonical bytes, so a `cv_` belongs to one dataset. I-18 and I-20: tiers and pins become holds. I-19: takedown is a closure over derived versions and fixed cards. I-21: one release per build, `503 upstream_version_changed`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 4. Sentence and honest outcomes (I-23 to I-28, I-31, I-32, I-34, I-35)    | `interpret`                                    | `tests/render/test_sentence_golden.py`                                                                                  | I-27 drops `confidence`. I-34: catalogue questions are declined with `next` naming `GET /v2`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| 5. When a number may be stated (I-36 to I-43)                             | `rules.held_back`, `build` facts, `compute`    | `tests/materialise/test_held_back.py`, `tests/engine/test_held_back_agreement.py`, `tests/engine/test_slot_summable.py` | I-37's predicate has one owner. Its two readers keep different inputs. I-43 strengthened: every fact equals a row                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 6. Units (I-24, I-44 to I-48)                                             | `build.units`, binder in `interpret`           | `tests/engine/test_streamed_unit_conversion_parity_e2e.py`                                                              | None                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 7. One facet election (I-49 to I-55)                                      | `rules.election`                               | `tests/engine/test_facet_election.py`, `tests/engine/test_dataset_election_grid.py`                                     | Copies deleted per section 10                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 8. Provenance and citation (I-56 to I-59)                                 | `build` facts and bundle                       | `tests/materialise/test_source_citations.py`                                                                            | None                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 9. Safe files and links (I-60, I-61)                                      | `build` file writers                           | cell-safety tests in `tests/materialise`                                                                                | I-61 is met: files are served by a `no-store` `302` to a URL signed for 5 minutes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 10. Access and refusals (I-62 to I-64)                                    | `http`, `platform` registry                    | `tests/platform/test_code_registry.py`                                                                                  | I-62: a card id grants read while published. I-63: daily rationing in `daily_count`, tiers anonymous, authenticated and first-party, a failed write returns its unit. I-64: a retired code is never reused                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 11. Cards trace to data (I-42, I-65 to I-67)                              | `cards`                                        | `tests/assembler/test_count_vectors.py`                                                                                 | I-42: `payload.rows` lists the rows shown. I-65: the card catalogue version is retired. The card schema is versioned with the contract                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

## 16. The boundary with the consumers

| Consumer | Keeps                                                                                     | Deletes in core                                                                                                                                                                |
| -------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ai       | Agent loop, planner, plan cards, conversation store; the MCP server until the public host | Frame store, definition store, mint ledger (288 lines), early-build settle, most refusal mapping (about 5,000 lines) and digests (about 4,500); its MCP services with the host |
| Website  | Pages, sign-in, guest cookie, the token issuer and JWKS, Library editorial content        | `view.ts` (2,897 lines) shrinks to a mapper; `proxy-codes.json`, the OpenAPI rewrite and download pin; the gateway shrinks to page concerns with the host                      |
| SDK      | Hand-written client, deletes workarounds route by route                                   | `strict-fields.json`, the version walk and recovery ladder, the second Search call, code-to-action tables                                                                      |
| spec-kit | Retired                                                                                   | Vectors, the code registry and the contract move into `apis/contract/`; ten pins go                                                                                            |

## 17. Cost

List prices are for europe-west1, before discounts [A]. Cloud Run instance-based billing costs $0.000018 per vCPU-second and $0.000002 per GiB-second, and a month is 2.63 million seconds.

| Core change                                        | Arithmetic                                                                                        | Prod, per month        | Dev, per month               |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ---------------------- | ---------------------------- |
| `api` CPU always allocated, 2 vCPU, 8 GiB, min 1   | (2 x 0.000018 + 8 x 0.000002) x 2.63 million = $137, less today's idle instance, about $30 to $45 | +$90 to +$110 [E]      | +$5 to +$10 [E], memory only |
| The same at 1 vCPU, if the sweep allows            | (0.000018 + 8 x 0.000002) x 2.63 million = $89, less today's                                      | +$45 to +$60 [E]       | as above                     |
| Worker, queue, background queue                    | Unchanged settings, and a queue under a million operations is free                                | $0                     | $0                           |
| New tables in the Datasets database                | A few GB at $0.17 per GB-month [A]                                                                | under $2 [E]           | under $1 [E]                 |
| Kept versions in the pinned bucket                 | Under 10 GB at $0.020 per GB-month [A]                                                            | under $1 [E]           | negligible                   |
| Public host: ALB host rule, NEG, Cloudflare rule   | Data processing only, and the rule merges into an existing one on Pro                             | under $1 [E]           | none                         |
| Model spend from anonymous answers (with the host) | Bounded by the breaker: the daily ceiling x 30, at $5 to $20 a day [A]                            | up to $150 to $600 [A] | none, IAM-only               |
| Retired tasks, reference gate, website relay       | Unmeasured                                                                                        | small saving           | small saving                 |
| **Total before model spend**                       |                                                                                                   | **+$50 to +$115 [E]**  | **+$5 to +$11 [E]**          |

Later items add the costs in section 2. A second warm instance adds +$90 to +$140, Cloud SQL HA +$90 to +$130 and the Cloudflare Business plan +$175 to +$225. Tracing is under $5, a nightly benchmark is $5 to $30 in model spend, and a dev worker at min 1 adds +$40 to +$60 [all E or A].

## 18. Decisions

**AD-1. Postgres memo, no Redis.** The existing instance stayed under 15% CPU in 99% of dev minutes (A17 §7). Memorystore needs private services access the applier lacks (A17 §8). Reverse it if memo lookup p95 goes above 20 ms or memo and count writes go above 30% of database CPU. The fallback is a per-instance cache in front of Postgres.

**AD-2. One `api` service and the existing worker.** Small builds stay inline and large ones go to the worker. A separate interpretation service would double the floor cost and split the graph cache. Reverse it on the every-build-on-the-worker trigger.

**AD-3. Existing databases and buckets.** A merge moves 36 tables and seven buckets for no scenario. Retention needs the two dataset buckets as they are. Reverse it when the cards rewrite moves cards into the Datasets database.

**AD-4. Files by redirect.** Storage serves bytes through a URL signed for 5 minutes, as today. `api` never streams a large file, so the 300 s timeout, Range and the 100 s edge timeout never bind.

**AD-5. One warm instance.** At under one origin request a minute [E, A15], a second warm instance buys only redundancy. Reverse it on the trigger in section 2.

**AD-6. The origin authenticates, with the public host.** Policy is set in `api`. Cloud Armor's edge header is the network gate. Before the host, IAM is the gate.

**AD-7. Guides as files, the model document from the release.** No request waits on a lazy build (C14).

## 19. Risks

| #   | Risk                                                             | Measurement                                                       | Trigger and response                                                                                           |
| --- | ---------------------------------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| 1   | Start time of 61 to 90 s leaves a gap after a crash or scale-out | Startup stages in prod, step 0                                    | Over 1% of requests on young instances: a second warm instance                                                 |
| 2   | Two resident releases exceed memory                              | Resident memory in the sweep, and the 80% alert                   | p99 over 80%: load swaps without a full second copy, or more memory                                            |
| 3   | Inline builds slow answers (C8)                                  | Answer p95 with and without a concurrent build, from the log line | More than 2 s worse: every build on the worker                                                                 |
| 4   | Postgres is one zonal instance shared with the website and ai    | Statement failures and latency in the log line                    | An outage longer than the RTO, or the owner's call: HA                                                         |
| 5   | Anonymous model spend after the host                             | The daily spend row                                               | The breaker trips on more than a few days a month: the owner resets the ceiling or requires tokens for answers |
| 6   | A stored wrong answer serves every caller until its key changes  | Replay of the corpus against stored answers                       | A reported wrong answer: `admin purge --question`, and for a class of them an answer-version bump              |
| 7   | The 15 s deadline changes answers                                | Corpus run under 15 s: share changed, share partial               | Partial over 2%: keep 45 s and ship the parallel passes first                                                  |
| 8   | Release flips empty the memo                                     | Flips a day and memo survival, step 0                             | Hit rate under half of repeats: narrow the key to the parts read                                               |
| 9   | A release swap blocks inline builds                              | Swap wait time in the log line                                    | Median wait over 5 s: frames keep a release reference                                                          |
| 10  | Identity version 2 merges two old ids into one                   | The snapshot rehearsal's collision report                         | Any collision without byte-equal frames: a named successor, or the spike reopens                               |
| 11  | The eval gate is green in 10 of 30 runs (A19 §5)                 | Replay bank runs per pull request                                 | Replay disagreement with no code change: the bank is re-recorded before any merge                              |
| 12  | Hedges add load on a mixer of one or two instances               | Hedge share and mixer p95 per endpoint                            | Hedges over 10% of reads: raise that endpoint's hedge delay                                                    |
| 13  | Paged member walks cut large-scope answers                       | Cut reads by class in the log line                                | Cuts above 1% of answers: raise that class's budget                                                            |
| 14  | The Pro plan cannot support a third edge rule                    | Edge tests behind Cloudflare Access                               | A rule that cannot merge: the Business plan                                                                    |
