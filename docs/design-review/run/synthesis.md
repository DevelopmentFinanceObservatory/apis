# Synthesis record (C2)

This file fixes the decisions the three target documents share. Writers of `05-target-contract.md`, `06-target-architecture.md` and `07-migration.md` treat it as authoritative. Where it is silent, the spine (proposal C) holds.

Proposals: `drafts/proposals/proposal-A-resource-model.md` (A), `proposal-B-job-first.md` (B), `proposal-C-subtraction.md` (C).

## What all three chose independently

These are settled. Three designers under different mandates reached them without seeing each other's work.

1. A new major version, `/v2`, on `api.developmentfinance.org`, built beside `/api/v1`. The contract is rewritten; the Search engine, the dataset build core, the analysis engine and the graph release builder are kept and refactored.
2. Three concepts reach data: what DFO understood from a question, a definition of data with a permanent computed id, and an immutable version of its data.
3. The server holds definitions. A refinement is an edit that returns a new id, with no model call. Clients stop re-sending whole answers and stop predicting ids.
4. Computed results (rank, share, growth) are definitions made of steps, with the same versions, files and citation as base data.
5. One call gets data: `POST .../versions` with `Prefer: wait=N` returns the rows, or one job resource when the wait runs out. One pending protocol, with cancel. No GET builds anything.
6. Every version is kept. Pins, tiers, the 30-day expiry and the export routes go.
7. File bytes come from one stable, immutable URL served through the Cloudflare edge. Signed URLs and the redirect hop go, with a size-threshold redirect kept as a fallback.
8. A new identity version whose id cannot change on a graph release, a new id prefix, and permanent redirects from old `spec_` ids. `cv_` ids are unchanged.
9. Per-series facts (first, latest, lowest, highest, change, coverage, citation) are computed once at build time and stored with the version.
10. RFC 9457 problems with a machine-readable action on every failure, used for HTTP errors, failed jobs and refusals inside an answer.
11. Public policy in the API: bearer keys, owners on every writable thing, `If-Match` on updates, one rate limiter, published limits. Write tokens and shared-secret principals go.
12. The MCP server becomes an adapter inside the API process, in the apis repo. The ai repo keeps the Studio harness only.
13. spec-kit folds into the apis repo. The SDK is generated from the released OpenAPI document with a thin hand-written layer.
14. Two warm API instances with CPU always allocated, 2 vCPU, an HTTP readiness probe, and everything a request can wait on loaded before ready. Builds leave the interactive process.
15. Performance fixes inside the engine: bound and hedge every graph read (O1), a shared durable answer and model memo (O2), an `accepted` event before any upstream call (O16), one request budget divided downstream.
16. Module boundaries enforced by import-linter; `oasdiff` breaking-change gate; a "GET changes nothing" test; a "stream result equals buffered body" test over the eval corpus; a cache-header matrix test.

## Spine

**Proposal C (subtraction) is the spine.** It meets every high-ranked scenario with the fewest concepts (6 against 14 in A and B), the fewest routes (24 against 46 and 44), no new infrastructure service, and the lowest added running cost (about $180 to $200 a month against about $190 to $270 for A and about $370 for B, all estimates at list prices). Its costs are stated and bounded. A is more predictable route by route but carries more surface than the needs require. B has the best agent journey and the most moving parts.

## Rubric

Scores against the scenarios: met, partly, not. Latency scenarios depend on the same engine fixes in all three, so they score alike.

| Scenario                          | Today        | A                              | B                                       | C                                        |
| --------------------------------- | ------------ | ------------------------------ | --------------------------------------- | ---------------------------------------- |
| Q-01 Interactive answer (high)    | not (tail)   | met with O1, O4                | met with O1, O4                         | met with O1, O4                          |
| Q-02 Small data, one step (high)  | not          | met                            | met                                     | met; small builds share the worker queue |
| Q-04 Cacheable reads (high)       | not          | met                            | met                                     | met; one named write on answer reads     |
| Q-05 Reproducible identity (high) | not          | met                            | met                                     | met                                      |
| Q-08 Actionable errors (high)     | not          | met                            | met                                     | met                                      |
| Q-15 Agent efficiency (high)      | not          | met, 2 calls                   | met, 1 call                             | met, 1 tool call                         |
| Q-03 Large data                   | partly       | met                            | met                                     | met                                      |
| Q-06 Contract evolution           | not          | met                            | met                                     | met                                      |
| Q-07 Learnability                 | not          | partly, 14 concepts, 46 routes | partly, 14 concepts, 44 routes          | met, 6 concepts, 24 routes               |
| Q-09 Overload                     | not          | met                            | met                                     | met                                      |
| Q-10 Modifiability                | not          | met                            | met                                     | met                                      |
| Q-12 Operability                  | not          | partly, adds Redis             | partly, three services plus legacy      | met, two services                        |
| Q-13 Identity and writes          | not          | met                            | met                                     | met                                      |
| Q-14 Cost per answer              | not          | recorded                       | recorded; speculative builds raise load | recorded                                 |
| Q-16 Upstream degradation         | not          | met                            | met                                     | met                                      |
| Q-17 Answer stability             | not          | met                            | met                                     | met                                      |
| N-07 Compute in one call          | 3 to 6 calls | 2                              | 1                                       | 2                                        |

## Grafts onto the spine

Each graft changes C. The reason is given once.

**G1. The concept is called a dataset, with ids `ds_` (from A and B).** C calls it a definition. "A version of a dataset" reads naturally in a URL and in speech, and two of three designers chose it. A dataset is defined as "a definition of data with a permanent id"; its `definition` is a field. Routes become `/v2/datasets/...`. The naming is listed as an owner decision because it is cheap to change on paper and expensive later.

**G2. Split the overloaded nodes route (from A).** C's single `GET /v2/nodes` carries nine query modes. The target has `GET /v2/nodes` (batch get by `id=`, name lookup by `name=`, search by `q=`, list by `kind=`), `GET /v2/nodes/{id}` (describe one, `view=full` adds source documentation), `GET /v2/nodes/{id}/members` (by `relation`, paged), and `GET /v2/datasets/{id}/options?role=` (choices for one role or facet of a dataset, with coverage). Three more routes, each with one job.

**G3. Browser and user identity by short-lived tokens the website issues (from A and B).** C has first-party keys plus an `On-Behalf-Of` header, which forces every browser write through a website relay. The target accepts `Authorization: Bearer` holding either an API key or a short-lived JWT signed by a trusted issuer (the website for signed-in and guest visitors, the Studio harness for its sessions), verified locally against the issuer's published keys. The browser calls the API directly and the website gateway can be deleted in full. `On-Behalf-Of` is dropped.

**G4. Agent guides stay reachable as an MCP tool (from A and B).** C makes guides static files and drops `get_skill`. MCP hosts differ in their support for resources, and agents are the primary audience. The target keeps a `get_skill` tool and lists guide ids in brief answers. Guides are static files in the image with no HTTP routes, no runtime index and no warm-up wait, as C has it. They are also published on the docs site.

**G5. The brief view is also served as `text/markdown` (from B).** One renderer in the API produces the agent-sized text for the MCP adapter, the SDK's printed form and any HTTP caller that sends `Accept: text/markdown`. The text is a representation of the brief JSON and never a second source.

**G6. `include=version` on the answer route for MCP only, at tool level (from B).** B lets one `ask` return facts for definite parts. The target keeps C's shape on HTTP (answer, then version) and lets the MCP `get_data` tool take a question and do both in process, which C already has. No `include` parameter is added to HTTP answers, so answer reads stay cacheable and trigger no build.

**G7. A release is addressable (from A).** `GET /v2/releases/current` redirects to `GET /v2/releases/{release}`, and the model document lives at `GET /v2/releases/{release}/model`, immutable. This replaces C's `/v2/model` with a 307. It gives the Graph Explorer and schema authors a fixed address per release and lets the model check name the release it ran against: `POST /v2/releases/{release}/checks`.

**G8. Two CI disciplines (from B).** A route budget (CI fails on a route absent from the contract's journey or disposition tables) and a count of API calls per MCP tool call on the eval corpus.

## Rejected from A and B, with reasons

- **Stored interpretation resources with their own ids (A `int_`, B `ans_`).** C's cacheable `GET /v2/answers?q=` gives cross-instance reuse and edge caching with no new stored resource, lifecycle or write per question. What callers hold and cite is the dataset and the version. A dropped stream is recovered by repeating the GET, which the shared memo answers. B's own first risk is that a stored answer makes a wrong answer durable.
- **Redis (A).** B and C meet the repeat-answer target from the existing Postgres. Memorystore needs network rights the infrastructure applier lacks (A17 section 8) and adds a failure mode. Flip condition kept from C: memo lookup p95 above 20 ms, or memo writes above 30% of database CPU.
- **A separate synchronous build service (B) and two queues (A).** C's one worker with one dispatch path is kept. The risk that small builds queue behind large ones is real and is carried as a measured gate in the migration: dispatch p95 above 1 s, or small builds waiting behind bulk ones, switches small builds to a direct call from the API to the worker.
- **A separate Share resource (A and B).** C's `page` card kind covers ordered sets of cards with the same owner, history and withdrawal rules.
- **HTTP routes for skills, coverage, catalogue and model search (A and B).** Covered by static guides, node reads and the release document.
- **`fields=` sparse selection and `embed=` (A).** Two named views cache better and are testable. C's rule holds.
- **Keeping the `spec_` prefix for the new identity (B).** A new prefix lets a reader tell old ids from new.
- **Custom verbs for cancel and revoke (B) and `PATCH state` for cancel (A).** Cancel is `DELETE /v2/jobs/{id}`. Takedown is an operator command, outside the public contract.

## Fixed names

| Concept                                                | Name    | Id                          |
| ------------------------------------------------------ | ------- | --------------------------- |
| What DFO understood from a question                    | answer  | none (a cacheable response) |
| A definition of data with a permanent id               | dataset | `ds_` + 32 hex              |
| Immutable data of a dataset                            | version | `cv_` + 32 hex (unchanged)  |
| Long work                                              | job     | `job_` + ULID               |
| Anything in the reference graph                        | node    | the Data Commons id         |
| A chart, table, key number, note, source block or page | card    | `card_` + ULID              |

Protocol terms that are not domain concepts: problem, key, owner, release.

## Fixed route list (27 public routes)

| #   | Method | Path                                   | Purpose                                                                                                                          |
| --- | ------ | -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| 1   | GET    | `/v2`                                  | Service document: release, limits per tier, formats, example questions, links                                                    |
| 2   | GET    | `/v2/openapi.json`                     | The contract                                                                                                                     |
| 3   | GET    | `/v2/answers?q=`                       | Interpret a question; JSON or SSE by `Accept`                                                                                    |
| 4   | POST   | `/v2/answers`                          | The same for parsed parts or long questions                                                                                      |
| 5   | POST   | `/v2/datasets`                         | Store a dataset from a definition, edit one (`base` + `set`, or `base` + `text`), or derive one from steps; replies as an answer |
| 6   | GET    | `/v2/datasets/{id}`                    | Definition, sentence, members, latest stored version                                                                             |
| 7   | GET    | `/v2/datasets/{id}/options`            | Choices for one role or facet, with coverage                                                                                     |
| 8   | POST   | `/v2/datasets/{id}/versions`           | Get the current version, building if needed; facts or rows by `Accept`; `Prefer: wait`                                           |
| 9   | GET    | `/v2/datasets/{id}/versions`           | List versions newest first; `since=`                                                                                             |
| 10  | GET    | `/v2/datasets/{id}/versions/{cv}`      | Version facts                                                                                                                    |
| 11  | GET    | `/v2/datasets/{id}/versions/{cv}/rows` | Bytes: format, layout, columns                                                                                                   |
| 12  | GET    | `/v2/jobs/{id}`                        | Job state, progress, result; long poll with `Prefer: wait`                                                                       |
| 13  | DELETE | `/v2/jobs/{id}`                        | Cancel                                                                                                                           |
| 14  | GET    | `/v2/nodes`                            | Batch get, name lookup, search, list by kind                                                                                     |
| 15  | GET    | `/v2/nodes/{id}`                       | Describe one node                                                                                                                |
| 16  | GET    | `/v2/nodes/{id}/members`               | Members by relation, paged                                                                                                       |
| 17  | GET    | `/v2/releases/{release}`               | Release document; `current` alias redirects                                                                                      |
| 18  | GET    | `/v2/releases/{release}/model`         | The graph model for a release                                                                                                    |
| 19  | POST   | `/v2/releases/{release}/checks`        | Check candidate variable definitions                                                                                             |
| 20  | POST   | `/v2/cards`                            | Create a card or page                                                                                                            |
| 21  | GET    | `/v2/cards`                            | List cards                                                                                                                       |
| 22  | GET    | `/v2/cards/{id}`                       | Read a card drawn on its data                                                                                                    |
| 23  | PATCH  | `/v2/cards/{id}`                       | Revise with `If-Match`                                                                                                           |
| 24  | DELETE | `/v2/cards/{id}`                       | Withdraw                                                                                                                         |
| 25  | POST   | `/v2/keys`                             | Issue a key                                                                                                                      |
| 26  | GET    | `/v2/keys`                             | List keys and usage                                                                                                              |
| 27  | DELETE | `/v2/keys/{id}`                        | Revoke                                                                                                                           |

Plus `POST /v2/mcp` (the MCP endpoint, counted separately) and, outside the contract, `/livez`, `/readyz` and the worker's task route.

MCP tools (seven): `search`, `refine`, `get_data`, `run_steps`, `chart`, `describe`, `get_skill`.

## Fixed architecture choices

- Deployable units: `api` (2 vCPU, 4 GiB, min 2, max 5, CPU always allocated, concurrency 40, readiness probe), `worker` (2 vCPU, 6 GiB, min 1, max 4), `release` job, `admin` job, one Cloud Tasks queue. The API never builds.
- Stores: one Postgres database with schemas for datasets, versions and jobs, cards, access, memo; two buckets (frames, releases).
- Caches: Cloudflare edge, Postgres memo, one in-process graph read cache shared by all modules.
- Modules: adapters (`http`, `mcp`) over domain (`interpret`, `datasets`, `build`, `compute`, `cards`, `access`) over `graph` over `platform`. C names the module `definitions`; with G1 it is `datasets`.
- Versioning: v2 ships as a preview and is declared stable after the website, SDK and MCP adapter have moved. Because no outside callers are believed to exist, `/api/v1` is removed soon after the first-party consumers move. The six-month notice in the proposals applies from v2 onwards. The absence of outside keys is to be confirmed from the website's key table before v1 is removed.

## Owner notes that shape the migration document

- A separate code reorganisation is in flight and changes file locations with no behaviour change. The migration is sequenced by capability and outcome. Paths are cited at commit `5ec3231f` and will move.
- The owner asked rewrite or refactor. All three proposals answer the same way per component; the migration document states it and uses the test classification (`evidence/A19-test-portability.md`) to say what proves equivalence.

## Open risks the documents must carry

1. Storage and egress volumes for keeping every version and streaming files are unmeasured (C risk 1). Measure in the first step.
2. Small builds behind one worker queue (C risk 2). Measured gate.
3. Identity version 2 touches every stored dataset, card and share (all three). Rehearse on a production snapshot.
4. The API becomes a public, authenticating service for the first time (A risk 2). Guest users are about half of Studio sessions.
5. A shared memo serves a wrong answer on every instance until its key changes (A risk 3, B risk 1). Store only complete answers whose samples agree; key on release and engine build; purge by engine build.
6. Data Commons mixer capacity is one or two instances in production (B risk 2). Background builds admitted only with headroom.
7. Per-step production latency was not readable. The first step adds the measurements.

## Rulings on points raised while writing the architecture

All eleven points raised by the architecture writer are accepted as written in `drafts/06-target-architecture.md`: an HTTP startup probe on `/readyz` and a liveness probe on `/livez`; ingress internal and load balancer with unauthenticated invocation and authentication in the application; edge caching regardless of `Authorization` for caller-independent routes, with key usage counted at the origin only; only JSON answers edge-cached; two named write exceptions on reads (dataset insert-if-absent, limiter count) plus memo fills; `GET .../rows` renders from stored data and builds nothing; the release job keeps a 2-minute tick and exits when nothing changed; six Postgres schemas; worker concurrency 4 under the byte ledger; interactive backlog cap 64 and background 20; `interpret` may import `build.elect`, `build.held_back` and `build.units`.

## Rulings on points raised while writing the contract

All ten points raised by the contract writer are accepted as written in `drafts/05-target-contract.md`: cancel is allowed to the credential that started a job and answers `409 job_shared` once another caller has joined; a `guest` claim on the website's token lets an owner move a guest's cards to their account; both issuers sign subjects in the website's account namespace; `ocv_` and `ops_` ids answer `308` from the mapping table like `spec_`; a check posted to `current` runs on the newest release and names it; `last_used_at` on a key is limiter bookkeeping under the same named exemption; `RateLimit-Policy` and `RateLimit` are sent on non-public responses with syntax defined in the contract; a fifth cache class (public, 60 s) covers dataset reads, version lists and live cards, and the architecture's cache matrix must list the same five; cached responses carry the producing request's trace id with `Age`; `GET /v2/mcp` answers `405`.

## Rulings on points raised while writing the migration

Accepted as written in `drafts/07-migration.md`: identity version 2 moves to the second phase so stored forms are mapped once; the SDK moves before the website and the gateway is deleted with v1; derived versions take `cv_` ids and recipes become `ds_` datasets, with `ocv_` and `ops_` in the id map; `/mcp` on the website host stays as a permanent edge route to `/v2/mcp`; the ai buckets may go 90 days after the agent data path ships, subject to the owner. To fix in the fix pass: `export_data` is kept as an alias tool for a stated period or dropped with a note in 05; the removed-v1 answer uses one of the contract's three actions (`stop`) with an upgrade link, not a fourth action; the public ingress change and the v1 end dates go to the owner as decisions.
