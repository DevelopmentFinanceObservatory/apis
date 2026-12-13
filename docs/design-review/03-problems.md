# Problem register

Scope: the five surfaces of the `apis` service (Search, Datasets, Graph, Presentation, Skills), the shared packages, and the consumers in `sdk`, `ai`, `website` and `spec-kit`. Paths are relative to the `apis` repo unless they start with a consumer name. `P/` means `packages/dfo-data-tools/src/dfo_platform`. Evidence ids (A1 to A16) name files in `evidence/`. Needs (N-), quality scenarios (Q-), invariants (I-, IW-) and constraints (K-) follow `drafts/02-needs.md`, `stage-b-skeleton.md` and A16. Two evidence claims are not used. The first is A11's claim that polls after the first have no pacing (`src/datasets_api/doors/meta.py:344,550` sends `retry_after_ms` and `Retry-After` on every poll). The second is A12's claim that the browser cannot pin. A18 (performance) was not in `evidence/` when this was written, so P-03 rests on A15, the `evidence/perf/` probes and the code-level counts in A3a and A3b.

This document describes the code at commit `5ec3231f`. On `dev` since then, pull requests #727, #799 and #802 have moved almost every module, and a fourth will move Search. Module names map onto `dev` at `426aaf5a` as follows.

| Module at `5ec3231f`   | On `dev` at `426aaf5a`                                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `search`               | `search`, in place until the fourth pull request                                                                    |
| `dfo_apis`             | `dfo_apis.app`                                                                                                      |
| `datasets_api`         | `dfo_apis.datasets`, and `dfo_apis.maintenance` for `maintenance.py`                                                |
| `dataset_store`        | `dfo_apis.stores.database` and `dfo_apis.stores.dataset_records`                                                    |
| `artifact_store`       | `dfo_apis.stores.artifacts`                                                                                         |
| `spec_registry`        | `dfo_apis.stores.specs`                                                                                             |
| `graph_api`            | `dfo_apis.graph`                                                                                                    |
| `skills_api`           | `dfo_apis.skills`                                                                                                   |
| `presentation_api`     | `dfo_apis.presentation`                                                                                             |
| `presentation_store`   | `dfo_apis.presentation.store` and `dfo_apis.presentation.frames`                                                    |
| `dfo_platform`         | `dfo_data_tools.platform`                                                                                           |
| `graph_generation`     | `dfo_data_tools.platform.generation`                                                                                |
| `artifact_publication` | `dfo_data_tools.platform.publication`                                                                               |
| `dc_graph`             | `dfo_data_tools.datacommons.graph`                                                                                  |
| `dc_sdmx`              | `dfo_data_tools.datacommons.sdmx`                                                                                   |
| `graph_release`        | `dfo_data_tools.release`                                                                                            |
| `materialise`          | `dfo_data_tools.materialise`, and four of its rule modules in `dfo_data_tools.indexes.source_facts`                 |
| `code_index`           | `dfo_data_tools.indexes.code_index`                                                                                 |
| `statvar_members`      | `dfo_data_tools.indexes.statvar_members`                                                                            |
| `entity_resolution`    | `dfo_data_tools.indexes.entity_resolution`                                                                          |
| `series_coverage`      | `dfo_data_tools.indexes.series_coverage`                                                                            |
| `origin_catalogue`     | `dfo_data_tools.indexes.origin_catalogue`                                                                           |
| `skills_index`         | `dfo_data_tools.indexes.skills_index`                                                                               |
| `unit_words`           | `dfo_data_tools.indexes.unit_words`                                                                                 |
| `assembler`            | `dfo_data_tools.assembler`                                                                                          |
| `description`          | `dfo_data_tools.description`                                                                                        |
| `dfo_analysis_engine`  | `dfo_analysis_engine`, regrouped into `verbs`, `paired_verbs`, `kernel`, `spec`, `vocabulary`, `run` and `identity` |

`dfo_apis` is `src/dfo_apis`, `dfo_data_tools` is `packages/dfo-data-tools/src/dfo_data_tools`, and `dfo_analysis_engine` is `packages/dfo-analysis-engine/src/dfo_analysis_engine`. Tests of the moved code are under `tests/apis` and `tests/data_tools`.

## 1. Diagnosis in one page

The service grew one consumer need at a time. Every need was met where the pain showed: a new door, a new header, a new retry loop in a client, a new copy of a rule. The team guarded domain correctness hard, with 488 conformance clauses, 67 domain invariants, a 671-case eval gate and invariant grids. Nobody decided which resources the API exposes, who owns its contract, or what the platform owns. So the essential core (identity, facet election, units, refusals) is careful, and most of what surrounds it is accidental. The Search engine's working state became the wire, a stateless resolve pushed state and orchestration into every client, every surface rebuilt its plumbing, and public policy settled in the website. Tests and comments that say "mirrors" guard correctness, and structure does not. That is why fixes outnumber features 3.5 to 1 (A9) and why one wire change touches four repos (A10, A13).

Root causes, ranked by harm to the high scenarios, reach and compounding:

1. P-01 No resource model or lifecycle for what callers have. High.
2. P-02 No single authoritative wire contract. High.
3. P-03 Latency has an unbounded tail and many serial remote steps, in the server and across calls. High.
4. P-04 The engine's working state is published as the answer. High.
5. P-05 Capacity limits are passed to callers without management. High.
6. P-06 Domain rules are implemented more than once and aligned by comment. High.
7. P-07 Public policy and caller identity live outside the service. High.
8. P-08 Outcome and error semantics are spread over many channels. High.
9. P-09 Producer and consumers form one release unit with no compatibility mechanism. High.
10. P-10 Identity and reproducibility depend on mutable inputs. High.
11. P-11 Cross-cutting concerns are opt-in per surface and per door. Medium.
12. P-12 Orchestration runs through god functions and shared mutable state. Medium.
13. P-13 Package and surface boundaries do not follow ownership. Medium.
14. P-14 Prose is the specification. Medium.
15. P-15 The service cannot see its traffic, latency or cost. Medium.
16. P-16 One-off, migration and single-consumer code is in the serving path and the contract. Low.

## 2. Root causes

### P-01 No resource model or lifecycle for what callers have

The API has no addressable resources with lifecycles for the things a caller works with: a resolved question, a definition, a version, a rendering with options, a derived frame, a job. Search is stateless by design, so its state rides in the body. Datasets builds on GET, aliases posted ids to served ids, and gives a rendering with options no name. Long work has three pending protocols. Because nothing is a resource, every consumer keeps its copy of state and chains several calls to finish one job.

Symptoms:

- A4 #2, A5 P15: GET `/{id}` and `/options` rebuild, record a version and advance the head. The docstring says "advances the head as a GET does" (`src/datasets_api/doors/definition.py:1250-1259`, checked).
- A2: "there is no spec registry" (`src/search/README.md:263`), so state is echoed back through `entry`, `origin`, `asked`, `restatement`, `reading_entries` and `excluded_sources`.
- A4 #6: three pending protocols: 202 with `retry_after_ms`, refresh 200 with `retry_after_s`, analysis 202 in seconds.
- A4 #7: no cancel, no DELETE, no `Idempotency-Key`. The `op_` id depends on the catalogue build.
- A4 #9: posted and served ids alias one another (`src/datasets_api/spec_id.py:498-532`).
- A11 5.6: `ai` keeps a second frame store (`frames/v5/{spec_id}/{cv}.parquet`), a definition store that expires at 30 days, mint records and a 288-line mint ledger. Options yield a frame "held under a pair of its own, which dfo-apis never stored" (`ai: services/data-mcp/src/data_mcp/get_data/mint.py:735-737`).
- A10 C2, C5, C6: the sentence is not in the dataset, so the SDK re-resolves through Search (`sdk: fetch.py:895-927`). A versions walk finds the newest plain build. A five-step ladder recovers a ref.
- A12 C15, C16, C23: the website pins from its server in a second call after every download to use the first-party budget (any caller may pin, `pin.py:4`). It builds a snapshot as mint, poll and pin, and stores write tokens per share (`website: db/schema.ts:159-188`).
- A7: PATCH does not take `If-Match` and merges onto the head without a check.

About 30 further symptoms, mainly in A10, A11 and A12 (StatVar list re-read, rendering lookups, sequential registration before a share).

- Harms: N-03a, N-03b, N-04, N-09, N-10, N-11, N-15. Q-02, Q-03, Q-04, Q-05, Q-13, Q-15. Reaches website, SDK, agent and operators.
- Force: A16 "Identity registry": ids are computed and the registry is written at first durable use to keep resolve free of writes. A16 "Response cache, part memo, head": a head is served at once because an in-request check took 10.7 s (PR #343). No recorded reason for three pending protocols or for GETs that build.
- Kind: accidental. I-01, I-11 and I-16 require content addressing and durable definitions, not echoed state or writing GETs.
- Visibility: both.
- Compounding: yes. Every consumer builds a store and call chain, and all of them must track every API change (four HTTP clients in `ai`, five retry loops in the website).
- Confidence: verified in code by more than one source (A4, A5, and checked here, A10, A11, A12 independently).
- Rank: high.

### P-02 No single authoritative wire contract

The contract exists in six partial forms: the FastAPI models and their OpenAPI, the spec-kit snapshot with `strict-fields.json`, the per-surface `json-schema` routes, conformance prose, the READMEs, and the website's rewrite of the OpenAPI. None is both complete and true. The OpenAPI omits error statuses, security and the SSE stream, and its required flags are wrong. Public facts such as `/api/v1` exist only in the website.

Symptoms:

- A9 §1: 87 operations and 526 schemas. Error responses documented only as `default` and 400 (404 once, 500 once). No `securitySchemes`, no `servers`.
- A10 C15: the SDK has `strict-fields.json` because the OpenAPI optional and required flags are untrue.
- A12 C1: the SSE union is hand-written "since the OpenAPI document does not describe the stream" (`website: src/lib/search/searchClient.ts:13-14`). The guide documents 3 of 14 event kinds (A2, `resolve-a-question.md:134`).
- A12 C21: the gateway rewrites paths, prose and security in `/openapi.json` (`website: src/lib/proxy/openapi.ts:1-18`).
- A13 W3, 7.3: a 1.3 MB OpenAPI snapshot committed in spec-kit. The test compares only the strict subset.
- A13 W4: the identity grammar is validated three ways (spec-kit `core.py`, `src/search/models/identity.py:523`, vectors).
- A11 5.6b: `ai` mirrors apis models by hand "since this service and apis do not share a schema package" (`ai: services/data-mcp/src/data_mcp/upstream/operations.py:6-8`).
- A4 #1: `docs/reference.md` lists 11 of 33 Datasets operations.
- A9 §1: schema names leak module paths (`datasets_api__capabilities__Capabilities`). On `dev` since #799 the 18 component classes have surface-prefixed names, and these keys have no module path.

About 25 further symptoms. Section 4 lists every doc and code disagreement.

- Harms: N-11, N-12, N-14. Q-06, Q-07, Q-08, Q-11, Q-17 (stream and buffered answers differ). Reaches SDK, website, agent and maintainers.
- Force: A16 "Spec-kit pins": the SDK and TypeScript clients share one contract, a reason stated only in the brief. Otherwise no recorded reason.
- Kind: accidental.
- Visibility: contract.
- Compounding: yes. Every consumer writes a guard layer (`strict-fields.json`, `Known<T>`, hand guards, mirrored models) and must update it on every change.
- Confidence: verified by more than one source (A9, A10, A12, A13).
- Rank: high.

### P-03 Latency has an unbounded tail and many serial remote steps

The median cold Search answer is close to its floor. Engine time is 2.7 s at p50 against a serial floor of 2.6 to 4.3 s for two dependent Gemini stages and three or four Data Commons reads (A18 §1). The time is lost in four other places: the tail, repeats, the calls around a dataset, and new instances. Graph reads have a 30 s timeout with no hedge. Every Search cache exists in one instance. A client makes six to nine serial calls to get one dataset with labels and a summary. A new instance makes requests wait for state it builds lazily. One process on one vCPU serves all five surfaces.

Symptoms:

- A15: production Search p50 3.1 s, p90 7.6 s, p99 23.5 s at the client. Engine p99 20.9 s. No-data answers p99 36 s in the engine and 88 s at the client against a 45 s deadline.
- A18 C1: Data Commons v2 reads time out at 30 s (`src/search/engine/config.py:300`) and only SDMX `/data` is hedged. Two of six recorded SDK fixtures spent 30.07 s and 30.01 s in `shape_probe`, while the mixer's p95 is 0.39 s (K-09).
- A18 C2: every Search cache is per process, and the first-layer key includes the UTC day (`src/search/engine/response_cache_keys.py:140-143`). About half of sourced website searches repeat a known wording (A15), and a cached answer costs 1 to 4 ms in the service.
- A18 C3 to C6: the Gemini quantity read waits for recall on the Gemini binder (`region/phase_rank_bind.py:436-447`). A part can run the pipeline up to six times in sequence (A3b P14). Speculative extraction is discarded and repeated when the exclusion read blanks text.
- A18 C7: the first stream event waits 1.0 to 1.4 s for the extraction.
- A18 C11, C12: `get_data` is about nine apis and storage calls, six to nine in sequence, adding 0.8 to 2 s to the build. The SDK fetch is about seven (A10 C1). Polling adds up to 25% of elapsed time, at most 8 s.
- A18 C14, §2g: an MCP Search with skills waits up to 22.5 s for the skills index on a new instance (`src/search/engine/app.py:565`). The Graph schema build is bounded at 20 s and stalls under idle CPU throttling. Instances added by scale-out do not get a warm probe.
- A18 C8: one process on one vCPU. Six concurrent heavy requests on two cores reached the 45 s timeout (`.github/workflows/eval-gate.yml:20-24`). A third of mint time is CSV parsing under the GIL.
- A17: apis runs one to five instances of 1 vCPU and 4 GiB with CPU throttled between requests and a TCP startup probe, so a new instance takes traffic before its indexes are built. There is no shared cache service. Postgres is one zonal instance with 300 connections in production, which is what caps apis at five instances.
- A18 C19: nine timeouts between 45 s and 180 s stack across the layers. No layer divides one budget.
- A16 K-02, K-07: 0.5 to 1 s per Data Commons request; 44 members fetched one by one take 10.2 s against 4.1 s batched.
- `evidence/perf/startup.json`: 3.3 s of imports, 6.65 s to a built app with its OpenAPI document, 484 MiB, measured offline on four cores. Production start time is not measured.
- A12 4.5, A6: Graph Explorer boots on six whole-document reads that expire every 300 s; `usage/base` is 3.9 MB.
- A18 §2e: a Studio turn takes 38 s at the median. Model calls in the harness are an estimated 60 to 80% of it. The API share is the search call (p90 8.4 s in recordings) and `get_data`.

Checked and found cheap. Serialising a Search response costs 1.3 ms at p50 and gzip under 2 ms (`evidence/perf/serialise.txt`). Graph's large documents are encoded once per build.

Causes by class (A18 §3 lists 24): architecture (C1 to C6, C8 to C10, C13 to C15, C20, C21). Contract causes are C7, C11, C12, C16 to C19, C23 and C24, and upstream causes are C5 and C22. C13 applies to dev only, since the production worker keeps one warm instance. The per-step numbers come from recorded fixtures and committed measurements. Production per-step timings sit in Cloud Logging, which this review could not read, so the frequency of 30 s graph reads in production is unknown.

- Harms: Q-01, Q-02, Q-14, Q-15. N-01, N-02, N-03a, N-03b, N-10. K-27 (45 s tool-call cap) makes every extra call count for agents. Reaches website, agent, SDK and operators through cost.
- Force: A16 "Response cache" (uncached p50 2.3 s, p99 12.7 s), "Graph release" (mixer cost) and "Search deadlines". No recorded reason for the number of model calls.
- Kind: mixed. Data Commons cost per request (K-02) and model latency (K-11) are constraints. Serial model calls, repeated pipeline runs and multi-call journeys are accidental.
- Visibility: both.
- Compounding: yes. Every new rule adds a pass or a call, and per-instance caches hide the cost until a key changes.
- Confidence: totals measured (A15, ai recordings). The attribution to causes is inferred from code counts.
- Rank: high.

### P-04 The engine's working state is published as the answer

The Search response is the engine's internal result graph. It reaches 159 models and 788 fields, 12 levels deep, and its schema is 389 KB, 264 KB of it prose. It includes private attributes, internal terms, ODA-specific axes, server-rendered English and fields nobody sets. Datasets does the same on a smaller scale. Every consumer writes a mapper to get back to a model it can use.

Symptoms:

- A2: 159 models, 788 fields, 12 levels; 16 private attributes on wire models (`src/search/models/spec.py:1115`).
- A2: `origin` has 4 meanings, `scope` 6, `entry` 5, `options` 7. StatVar, dcid and `jev_` keys leak.
- A2: `confidence` is always None, `door_not_implemented` is unreachable, 4 warnings are never emitted.
- A2: `render/` is 6,447 lines of English with no locale.
- A12 C3, C4: the website flattens every nested Spec (`searchClient.ts:346-411`) and maps it in `view.ts`, 2,897 lines.
- A11 5.4: `ai` renders about 5,000 lines of digests (`search/digest.py` 973 lines) and drops the structure.
- A10 C16, C17: role renames and column order are done client-side in two languages.
- A11 §8: frame, rendering, artefact, version, snapshot and manifest all name parts of one read.
- A4 #11: Datasets puts door, mint, ledger, tier, head, `replay_key` and `move_facts` on the wire.
- A12 §6: SSE events `place_options` and `slot_options` are named after a website menu.

About 15 further symptoms.

- Harms: N-01, N-02, N-03b, N-08, N-10. Q-01 through payload size, Q-07, Q-15. Reaches website, SDK and agent.
- Force: I-30 and I-14: every part restates its question and includes its resubmit entry so an edit reproduces the answer, without a spec registry. Otherwise no recorded reason.
- Kind: mixed. The facts (sentence, departures, assumptions, I-23, I-25) are essential. Exposing them as engine structure is accidental.
- Visibility: contract.
- Compounding: yes. Every internal refactor becomes a wire change, and every new engine field reaches three consumers.
- Confidence: verified by more than one source (A2, A10, A11, A12).
- Rank: high.

### P-05 Capacity limits are passed to callers

Every instance has small fixed pools and answers an immediate retryable 503 when they are full. A sync mint runs up to 120 s, cannot be cancelled and keeps its permit after the client leaves. No request has an idempotency key. So clients build admission control: ledgers, queues, sequential registration, wait loops.

Symptoms:

- A11 5.6: "a timed-out mint upstream refuses cancellation and holds one of four concurrency permits" (`ai: services/data-mcp/src/data_mcp/upstream/client.py:404-407`). `ai` keeps a per-process mint ledger.
- A5 P14: sync mint threads cannot be cancelled and are lost at shutdown (5 s budget).
- A12 C9: the website queues graph reads at two in flight because the pool "answers the rest 503 at once" (`website: src/lib/search/graphReads.ts:1-50`).
- A12 C14: definitions are registered one at a time because "write capacity is a few slots" (`registerDefinitions.ts:23-27`).
- A12 C10: Graph Explorer waits up to 60 s on 503 `schema_building`.
- A11 5.2: `ai` sends early mints with `X-DFO-Mint-Admission: background`.
- A1, A5 P7: about 14 `*Backpressure` classes and seven admission mechanisms. The caller class is implemented four times.
- A5 P16: `max_connections` = 50 shared by API, worker and jobs.

About 10 further symptoms.

- Harms: Q-09, Q-16, Q-02, Q-03, Q-15. N-03a, N-10. K-28 (CPU throttled after a response) makes the ai early-mint workaround fragile. Reaches website, agent, SDK and operators.
- Force: A16 "Admission and backpressure": the Cloud Run instance budget, and an immediate 503 so a queue of mints cannot delay a poll. No recorded reason for the numbers 8, 6 and 4.
- Kind: mixed. Capacity is a constraint (K-15, K-18, K-20). Handing it to callers without idempotency, cancellation or queueing is accidental.
- Visibility: both.
- Compounding: yes. Client retry loops add load at the moment of overload, and per-process ledgers multiply by instance count.
- Confidence: verified by more than one source (A5, A11, A12).
- Rank: high.

### P-06 Domain rules are implemented more than once and aligned by comment

Rules the invariants require to be single, such as members, facet election, windows, rolling periods, held-back years and absent readings, are computed in several places. Comments, conformance tests and the eval gate keep the copies aligned. Search re-implements the mint, Search has three assemblers of one result, `materialise` and `statvar_members` copy Search logic, and `ai` runs engine code in process. A9's detectors find little textual cloning (14 clone groups at 12 lines), so these are parallel re-implementations. Detectors miss them. Reviewers must catch them.

Symptoms:

- A3b P2: Search re-implements mint rules; 63 "Datasets mint" mentions in `src/search` Python files (counted here, A3b counted 46 in its slice).
- A3b: `_absent_readings` exists three times (`src/search/engine/options/population.py:93`, `src/search/engine/retrieval/read_plan.py:287`, `src/datasets_api/adapter.py:179`).
- A3b P1: three assemblers. Resubmit and promote are 4,784 lines, an estimated 60 to 80% re-expressing the fresh path; `_preview_reader` is identical in `phase_answer.py:895` and `promote_finalize.py:92`.
- A3b P7: three `FiveTuple` types and two converters.
- A8 P8: the rolling period is implemented three times plus once in `ai` (`materialise/window.py:4`, `recipes.py:46`).
- A3a: L2 cache correctness depends on `compute_layer2_signals` re-deriving every reader (`response_cache_flow.py:144`), guarded by one test.
- A9 §7: issues #734 and #748 report doors that disagree.
- A16 §6 lesson 1: facet election (PR #162), latest year (PR #575) and held-back years (PR #451) all drifted between readers.
- A11 §6: `ai` recomputes content hashes, replay keys and rolling periods in process.

About 20 further symptoms ("Mirrors ..." comments in A8, scope logic in 11 places in A3a).

- Harms: Q-11, Q-10, Q-05. N-09. I-12, I-33, I-37, I-51. Reaches every consumer through wrong answers, and maintainers.
- Force: A16 "Facet election" and lesson 1 show the team knows the fix (one function owns the rule). The repetition has no recorded reason.
- Kind: mixed. The rules are essential. The copies are accidental.
- Visibility: internal, reaching the contract as doors that disagree.
- Compounding: yes. Every new door copies the rule set, and 84 open issues report wrong Search answers (A9).
- Confidence: verified in code by more than one source (A3b, A8, A9, checked here).
- Rank: high.

### P-07 Public policy and caller identity live outside the service

The service has no notion of a client. API keys, rate limits, the `/api/v1` prefix, CORS for some surfaces, CDN cache policy, following the file redirect, gateway error codes and the published OpenAPI all live in the website's 6,131-line gateway. Inside, identity is five shared secrets, a vouching header and write tokens. There is no owner, so the website stores the write token of every share.

Symptoms:

- A1: `/api/v1` is a website rewrite (`website: next.config.ts:88-98`). The service accepts only `/api/<surface>` (`P/app.py:202-243`).
- A12 3.3: keys, limits, the 429 contract, CDN rules, CORS and the published OpenAPI are implemented only in `website: src/lib/proxy/`.
- A1: five shared-secret principals (`src/datasets_api/principals.py:131-160`) and the `x-dfo-caller-principal` vouch (`P/caller.py:345`).
- A12 C22: two uncoordinated limiters, website counters and apis daily limits.
- A12 C18: cache policy derived from the internal header `x-dfo-artifact-tier` (`website: datasetReads.ts:51-69`).
- A7: `Authorization` passes upstream unread. One refresh secret is shared by both the website and `ai`.
- A4 #4: `docs/reference.md:35` says pin requires a first-party principal. `src/datasets_api/doors/pin.py:4` says "Any caller may pin" (checked).
- A12 C26: first-party and public calls are told apart by client-claimed headers.

About 10 further symptoms (hand-copied `public_paths`, `proxy-codes.json`, caller digest rules).

- Harms: Q-13, Q-09, Q-04, Q-06. N-11, N-13, N-15 (saved work is listed only in the website database). Reaches SDK, agent, website and operators.
- Force: K-29 (the service is private behind the website gateway) and A16 "Write token and read-by-id": Presentation has no accounts. Why sessions gave way to tokens is not recorded. Otherwise no recorded reason.
- Kind: accidental.
- Visibility: contract.
- Compounding: yes. Every policy is copied by hand across repos and drifts.
- Confidence: verified by more than one source (A1, A4, A7, A12, checked here).
- Rank: high.

### P-08 Outcome and error semantics are spread over many channels

A caller cannot learn from one place what happened. Search has 17 overlapping outcome signals, and "partial" is not a state and `mixed` is missing from `StatusLiteral`. Refusals come inside 200s. A failed operation is a 500 with the real code nested. One code has different statuses on different endpoints, and `retryable` is true on errors a retry cannot fix.

Symptoms:

- A2: 17 outcome signals, and `degraded_leg` only as a header on buffered responses (`src/search/events.py:532-539`). Silent degradation (`degraded_reads.py:32-38`).
- A4 #5: a failed operation is `operation_failed` 500 with the code in `cause.code` (`src/datasets_api/doors/meta.py:10,161`, checked); `OperationResource.error` is never set (`schema.py:362-369`).
- A7: `binding_invalid` is 400 on one endpoint and 422 on another, and `edit_conflict` covers several cases.
- A2: `query_too_long` is 422 while an over-long parsed part is 400.
- A6: `node_not_held` 404 against `not_found` with a cause.
- A11 5.3: `ai` hard-codes `NON_RETRYABLE_CODES` and uses `retryable` to tell apis from a proxy (`ai: packages/common/src/common/http.py:9-33`). It probes `/healthz` to tell an unmounted surface from an unknown id.
- A11 5.7: about 5,000 lines of refusal mapping. The presentation client reads retry modes from `GET /api/presentation/release`.
- A10 C14: the SDK treats a problem document under 2xx as an error (`sdk: transport.py:1380-1414`) and handles three generations of error body.
- A9, A4 #14: 140 distinct codes, 76 in Datasets, five not-found codes. A2: 66 warning codes without a type URI.

About 15 further symptoms.

- Harms: Q-08, Q-15, Q-16, Q-11. N-02, N-10. Reaches every consumer.
- Force: IW-03 (every Search outcome is 200 with a semantic kind) and A16 lesson 7 (retry semantics must match the registry). No recorded reason for the 500 on async failure.
- Kind: mixed. Refusal as an outcome is essential (about 120 corpus cases accept `no_data` or `unsupported`). The number of channels is accidental.
- Visibility: contract.
- Compounding: yes. Every consumer adds a mapping per code and per channel.
- Confidence: verified by more than one source (A2, A4, A10, A11, checked here).
- Rank: high.

### P-09 Producer and consumers form one release unit with no compatibility mechanism

No mechanism lets a producer and a consumer change apart. There are three unrelated version axes, no deprecation policy and no tags. `apis` pins ten spec-kit revisions by SHA, `ai` pins `dfo-analysis-engine` by revision and imports its internals, and the website vendors an SDK tarball. Release order is a human rule.

Symptoms:

- A1: URL alias, body `schema_version` and hash `capability_version` are three unrelated axes. No deprecation policy.
- A13 W1, W2: a wire change costs three to four PRs over three repos. Pins are bare SHAs on a branch that may be force-pushed (`pyproject.toml:414`).
- A10: one wire change costs four repos, five generators and two hand ports.
- A11 5.10: a release pair check runs the prod `ai` commit against dev apis. A recipe cutover answers 422 until both ship.
- A12 C6: fallbacks for "a server that predates the field" (`website: searchClient.ts:110-114`). Ship-order rule in `docs/design/api-keys.md:386`.
- A16 lessons 14 and 15: one capability field moved 60 snapshot tests (PR #399).
- A11 §6: `ai` imports `place_type` 39 times, `hashed_fields` 20, `rolling` 18.
- A8 P9: ten spec-kit pins against six in `docs/development.md:84-87`.

About 10 further symptoms.

- Harms: Q-06, Q-10. N-11, N-14. Reaches maintainers, SDK, agent and website.
- Force: A16 "Spec-kit pins" and "Stored analysis recipes" (the engine moved in from `dfo-ai`). No recorded reason for per-surface capability versions.
- Kind: accidental.
- Visibility: both.
- Compounding: yes. Every new consumer adds pins and ship-order rules.
- Confidence: verified by more than one source (A1, A10, A11, A13).
- Rank: high.

### P-10 Identity and reproducibility depend on mutable inputs

Ids and versions are meant to name content (I-01, I-15) and answers are meant to repeat (I-33). Several inputs that change without the request changing feed into them: the graph release, model sampling, config tunables, the calendar day and the catalogue build. Rows called immutable are updated in place.

Symptoms:

- A2, A16 I-02: `spec_id` depends on the graph release (S-C73 divergent, issue #177).
- A2, A3a: the Studio router memo (`studio_router.py:1-13`), the LLM seed (CONF C47), and tunables that change answers without a build change (`response_cache_keys.py:140-143`).
- A4 #7: the `op_` id depends on the catalogue build.
- A5 P4: the "immutable" `version_record` is updated at eight sites (`version_store.py:559-1254`) and stored twice.
- A10, A11: a layout change kept the same `content_version` (SDK 0.9.0; `ai: register.py:20-24`).
- A15: the nightly eval on 2026-12-12 reports 167 unmarked failing checks.

About 5 further symptoms.

- Harms: Q-05, Q-17, Q-04. N-04, N-09. Reaches every consumer that cites or caches.
- Force: A16 "Facet election" makes the ranking a total order so `content_version` stays stable. Graph state in the identity has no recorded reason.
- Kind: mixed. Model variance is a constraint (K-11). Hashing graph state and mutating stored rows are accidental.
- Visibility: both.
- Compounding: yes. Cached and cited ids rotate, and consumers add recovery code (A10 C6).
- Confidence: verified by one source for every item (A2 from the conformance status, A5 in code).
- Rank: high. Q-05 and Q-17 are proposed high in `02-needs.md`. It stays tenth because its reach is narrower than P-01 to P-09.

### P-11 Cross-cutting concerns are opt-in per surface and per door

The platform owns little: no success envelope, auth, limits, deadlines, pagination or readiness. Every surface or door picks its timeout, ETag, conditional GET, gzip, discovery document and config loading.

Symptoms:

- A1: five timeout mechanisms, three ETag recipes, three gzip paths.
- A1: three If-None-Match matchers (`P/static_response.py:60`, `src/datasets_api/headers.py:44`, `src/presentation_api/doors/shares.py:1143`).
- A1, A9: five copies of `_render_body_exemplars` (`version.py` per surface).
- A1: `capabilities` on four surfaces in three shapes, and `json-schema` on three.
- A6, A9: two cursor semantics; `cursor` and `before`, `next_cursor` and `next`.
- A1: default CORS methods are GET, POST, OPTIONS (`P/app.py:1122`, checked), so PATCH and PUT fail cross-origin.
- A9: 289 env vars. Only Search reads `.env` (`src/search/config.py:42-58`).
- A1: the platform contains domain content (`roles.py`, `columns.py`) and `single_flight_cache.py:61` imports `graph_generation`.

About 15 further symptoms.

- Harms: Q-04, Q-07, Q-09, Q-10, Q-12. N-11, N-13. Reaches every consumer through inconsistency, and maintainers.
- Force: no recorded reason.
- Kind: accidental.
- Visibility: both.
- Compounding: yes. Every new door chooses again.
- Confidence: verified by more than one source (A1, A6, A9, checked here).
- Rank: medium.

### P-12 Orchestration runs through god functions and shared mutable state

The Search pipeline threads the same 8 to 12 dependencies through functions by hand and shares one large mutable state object. Datasets has god modules and a 61-module import cycle. Change is slow and risky.

Symptoms:

- A3a: `_run_variables_streaming` takes 56 parameters (`fanout.py:1134`), `build_spec` 47, `resolve_variable` 37 (`pipeline.py:229`).
- A3b P3: `ResolveState` has 207 fields and 367 mutation sites (`state.py:1012-2322`).
- A3a: 13 ContextVars. An 84-module strongly connected component with lazy imports.
- A5 P1: a 61-module cycle in Datasets (`recipe_store.py:1372` imports maintenance). On `dev` since #799 the cycle is gone, because `normalised_record` moved out of maintenance.
- A3b P4, A5 P2: `phase_rank_bind.py` 8,043 lines, `maintenance` 7,930, `analysis` 5,797.
- A9 §4: 265 functions above CC 20 (158 in Search); 115 modules over 1,000 lines.
- A3a: 354 private-name imports across 82 modules.
- A9 §6: fix to feature ratio 3.5 (Datasets 3.9, Search 3.6).

About 25 further symptoms.

- Harms: Q-10, Q-11, Q-14. N-14. Reaches maintainers, and every consumer through defects.
- Force: no recorded reason.
- Kind: mixed. A3b estimates the Search slice at 45% domain rules, 25% duplication and 20% plumbing.
- Visibility: internal.
- Compounding: yes. Every new rule adds parameters and state fields.
- Confidence: verified by more than one source (A3a, A3b, A5, A9).
- Rank: medium.

### P-13 Package and surface boundaries do not follow ownership

Packages and surfaces were cut by history, not by who owns a concept. Datasets hosts three products, Presentation reaches into Datasets, Search serves as a library for Datasets, and the shared packages form one cycle.

Symptoms:

- A7: 36 `datasets_api` imports in Presentation. Presentation writes `datasets.artifact_reference`.
- A9 §3: `datasets_api`, `presentation_api` and `presentation_store` form one strongly connected component. On `dev` since #799 and #802 they form no cycle, and `.importlinter` keeps the Presentation store from importing Datasets.
- A5 P6: Datasets hosts minting, analysis and Presentation administration.
- A2, A5 P19: Datasets imports Search rules.
- A8 P1, P7: a 12-package cycle. Search imports `materialise` facets 33 times. On `dev` since #727 the 12 packages are subpackages of `dfo_data_tools` with no cycle between them.
- A1, A7: Skills needs Search mounted first and depends on its index.
- A8 P2, P14, P17: 16 packages with no boundary rule. Build code ships in serving packages. The distribution is named `search`.

About 10 further symptoms.

- Harms: Q-10, Q-06, Q-12. N-14. Reaches maintainers and operators.
- Force: no recorded reason.
- Kind: accidental.
- Visibility: internal.
- Compounding: yes. Every cycle pulls new modules in.
- Confidence: verified by more than one source (A5, A7, A8, A9).
- Rank: medium.

### P-14 Prose is the specification

Behaviour is specified in long READMEs, conformance rows and docstrings, and numbers are restated in several places. Prose cannot be checked, so it drifts. Section 4 lists 33 disagreements.

Symptoms:

- A5 P5, A4 #23: the Datasets README is 276 KB in 424 lines, some 20 kB long.
- A2: Search README paragraphs reach 12,909 characters.
- A13 W11: conformance row C66g is about 5,000 characters.
- A6: a 1,750-line Graph README spec.
- A3b: docstrings are 20% of the code.
- A2, A16 lesson 18: the Search conformance document says "Last verified 2026-08-08" while PRs through #798 have landed.
- A16 K-16: worker memory is 4 GiB in one note and 6 GiB in another.
- A1: `docs/reference.md:116-185` documents about 45 env vars of 289.

About 25 further symptoms in section 4.

- Harms: Q-07, Q-11, Q-12. N-14. Reaches maintainers, SDK authors and operators.
- Force: conformance rows tie every clause to tests (A16 "Invariant grids"). Otherwise no recorded reason.
- Kind: accidental.
- Visibility: both.
- Compounding: yes. Every change must update code and up to four prose copies.
- Confidence: verified by more than one source.
- Rank: medium.

### P-15 The service cannot see its traffic, latency or cost

Nothing records per-route volume, status, latency or caller type for the API, nor model cost. Some surfaces' logs are dropped. Deploys and refreshes run as hand-built choreography.

Symptoms:

- A15: PostHog has no API, SDK or MCP events. Latency exists only for Search, from the browser.
- A16 K-14: no cost per model call is recorded.
- A1: `presentation_api`, `skills_api`, `dataset_store`, `assembler` and `materialise` are missing from `log-config.json`, so their INFO logs are dropped (checked: only `datasets_api`, `dfo_apis`, `graph_api` appear).
- A1: no `x-dfo-trace-id` on `Cache-Control: public` responses (`P/app.py:653`).
- A12 3.2: gateway and apis delivery logs must be joined by trace id.
- A1: deploy is a 20-step workflow of 9 to 12 minutes with a warm-up probe.
- A8: six refresh mechanisms, three refresh services.
- A15: the Datasets bench has never run.

About 5 further symptoms.

- Harms: Q-12, Q-14, Q-01 (latency cannot be attributed). N-13. Reaches operators and maintainers.
- Force: no recorded reason.
- Kind: accidental.
- Visibility: internal.
- Compounding: no. It stays at its current size and hides the size of P-03 and P-05.
- Confidence: verified by more than one source (A1, A15, checked here).
- Rank: medium.

### P-16 One-off, migration and single-consumer code in the serving path and the contract

Migration routes, experiments, dead paths and routes built for one page sit in the serving process and the public contract.

Symptoms:

- A12 §6, A7: `PUT /api/presentation/shares/{id}/import` exists for a one-off migration (`src/presentation_api/README.md:107`). Share-sample takes a 10 MiB payload.
- A4 #12: `publish` has no non-test caller.
- A5 P10: the `frame1` read path has 377 mentions and no writer.
- A3a: about 1,800 lines of dev or experiment code in the Search serving path.
- A1: `SCHEMA_ROUTE_LIVE = True` is a dead toggle (`src/datasets_api/doors/meta.py:230`).
- A6: eight Graph routes exist for the Explorer page.
- A7: compositions are unused.

About 10 further symptoms.

- Harms: Q-07, Q-10. Reaches maintainers and SDK authors.
- Force: A16 "Tiers" covers share migration. Otherwise no recorded reason.
- Kind: accidental.
- Visibility: both.
- Compounding: no.
- Confidence: verified by more than one source (A3a, A4, A5, A7, A12).
- Rank: low.

## 3. Patterns worth keeping

- G-01 Content-addressed identity. `spec_id` from JCS, NFC and SHA-256; `content_version` from the frame bytes; 138 vectors (A13 §9, I-01, I-15). Keep the split between the id, which identifies the request, and the version, which identifies the content.
- G-02 Problem details with a permanent code registry. RFC 9457, stable `code`, `retryable`, `pointer`, `/codes/{code}`, addition-only registry (A1, A12 §11, A13 §9, I-64). Keep one meaning per code forever.
- G-03 Closed request schemas that refuse unknown fields at a JSON pointer (IW-01, A2). Keep.
- G-04 Refusal, departure and assumption as typed outcomes, with a confirmation sentence of typed tokens (I-23, I-25, I-27, A2 `sentence_plan`). Keep the facts. The shape is P-04's problem.
- G-05 One function owns a rule: `status_rule.py` is pure (A3b), and `elect_probes` and `family_latest_year` serve every reader (A16 lesson 1). Keep as the pattern for P-06.
- G-06 A graph release built, gated and bound per request, with caches keyed on the release (A16 "Graph release", A8). Keep.
- G-07 Exact cost estimate before fetch, async worker with lease and fencing token, compare-and-set head (A5, A16 "Sync and async ceilings"). Keep.
- G-08 Stable links that sign nothing, late signing, working and pinned tiers (I-61, A4, A5). Keep.
- G-09 Conditional GET and `Server-Timing` where present (A1, A4, A6). Keep and extend.
- G-10 The eval gate with paired base and head runs, invariant grids, and conformance rows tied to tests (A3a, A16). Keep the tests. The prose form is P-14.
- G-11 A pure analysis engine with `HASHED_WHEN_SET`, stored recipes and a replay verdict (A8, A16). Keep the engine pure.
- G-12 Batch reads with per-entry status and stated limits (`POST /api/graph/nodes`, A6, A11 §14, A12 §11). Keep.
- G-13 Idempotent create keyed on RFC 8785, with only the write token's digest stored (A7, I-62). Keep the mechanism.
- G-14 HMAC caller digests, so no raw IP crosses the boundary (A1, A12 §11). Keep.
- G-15 Startup proves secrets without spending tokens, and freezes the heap (K-13, A1). Keep.
- G-16 One request clock (`RequestBudget`) and structured concurrency (`RequestScope`) in Search (A3a). Keep.

## 4. Documentation and contract drift

Every row is a place where docs and code disagree. Most rows point to P-14 (prose as spec) or P-02 (no authoritative contract).

| Docs say                                                                        | Code does                                        | Evidence       | Root cause |
| ------------------------------------------------------------------------------- | ------------------------------------------------ | -------------- | ---------- |
| `docs/reference.md:25-42` lists 11 Datasets routes                              | 33 operations                                    | A4 #1, A9      | P-02       |
| reference.md lists 8 Presentation routes                                        | 21                                               | A7             | P-02       |
| reference.md lacks heads, versions, analysis, derived, shares, options, members | served and used by clients                       | A10, A12 P6    | P-02       |
| `deploy/graph.md:7` lists 19 Graph routes                                       | 21                                               | A6             | P-14       |
| reference.md:35: pin needs a first-party principal                              | "Any caller may pin" (`pin.py:4`)                | A4 #4, checked | P-07       |
| spec-kit registry README:64: `/options` is write-free                           | advances the head (`definition.py:1250-1259`)    | A4 #3, checked | P-01       |
| reference.md:37: a file answers 302                                             | the public contract is a 200 through the gateway | A12 P5         | P-07       |
| reference.md: `.env` loads for every surface                                    | only Search (`config.py:42-58`)                  | A1             | P-11       |
| reference.md: about 45 env vars, `.env.example` 67                              | 289                                              | A1, A9         | P-14       |
| `src/dfo_apis/README.md:40`: `ARTIFACT_STORE_BUCKET`                            | `DATASETS_ARTIFACT_BUCKET_WORKING` and `_PINNED` | A1, checked    | P-14       |
| reference.md:133: no wildcard origins                                           | `public_paths` answer `*`                        | A1             | P-07       |
| `docs/guide/conventions.md:3`: three APIs                                       | five surfaces                                    | A1             | P-11       |
| OpenAPI optional and required flags                                             | SDK needs `strict-fields.json`                   | A10 C15        | P-02       |
| OpenAPI: no error statuses beyond 400                                           | 401 to 504 are raised                            | A9 §1          | P-02       |
| `src/search/events.py:222`: SSE is byte-identical to JSON                       | the two differ                                   | A2             | P-02       |
| `resolve-a-question.md:134`: 3 event kinds                                      | 14                                               | A2             | P-02       |
| CONF C50: 16 no-data codes                                                      | 22 `NoDataReason` values                         | A2             | P-02       |
| CONF C5 healthz fields                                                          | differ                                           | A2             | P-14       |
| CONF "Last verified 2026-08-08"                                                 | PRs through #798 landed since                    | A2, A16        | P-14       |
| Search README: "six stages"                                                     | names seven                                      | A2, A3a        | P-14       |
| README: `SEARCH_ENGINE_MODEL` = `gemini-flash-lite-latest`                      | `gemini-3.5-flash-lite` (`config.py:141`)        | A2             | P-14       |
| Search README config table                                                      | 52 of 102 settings missing                       | A2             | P-14       |
| `src/datasets_api/app.py:25`: four input kinds                                  | two                                              | A4 #19         | P-14       |
| `codes_core.py:31`: `operation_not_found` text                                  | stale                                            | A4             | P-14       |
| `postgres.md`                                                                   | stale                                            | A5             | P-14       |
| `deploy/graph.md:38`: 596                                                       | 599 (`config.py:36-37`)                          | A6             | P-14       |
| reference.md:44 on Graph, `dcp-api-usage.md`                                    | inaccurate, no Graph content                     | A6             | P-14       |
| Skills README: rebuilt on a timer, proxied                                      | neither                                          | A7             | P-14       |
| `list.py` Cache-Control docstring, `newest_frames.py:3`                         | wrong header, names a missing module             | A7             | P-14       |
| Presentation README formats, conformance doc                                    | lacks xlsx, no share clauses                     | A7             | P-02       |
| dfo-data-tools README: 11 packages, bare install                                | 16 packages, assembler pulls httpx               | A8 P2, P3      | P-13       |
| `docs/development.md:84-87`: six spec-kit pins                                  | ten                                              | A8 P9          | P-09       |
| `datasets-sync-ceiling.md`: worker 6 GiB                                        | `dcp-api-usage.md`: 4 GiB                        | A16 K-16       | P-14       |

## 5. Quick wins independent of any redesign

1. Add `presentation_api`, `skills_api`, `dataset_store`, `assembler` and `materialise` to `log-config.json` (A1).
2. Correct the pin row in `docs/reference.md:35` (A4 #4).
3. Correct `ARTIFACT_STORE_BUCKET` in `src/dfo_apis/README.md:40` (A1).
4. Add PATCH and PUT to the default CORS methods at `P/app.py:1122` (A1).
5. Send `x-dfo-trace-id` on `Cache-Control: public` responses (`P/app.py:653`, A1).
6. Add `mixed` to `StatusLiteral` so the status type covers every outcome Search returns (A2).
7. Fill `OperationResource.error` with the stored refusal (`schema.py:362-369`, A4 #5).
8. Answer a distinct code for an unmounted surface in place of `not_found` (A11 5.3).
9. Document the error statuses every route raises in the OpenAPI (A9 §1).
10. Remove `SCHEMA_ROUTE_LIVE`, `confidence`, `door_not_implemented`, the four unemitted warnings and the two codes with no raise site (A1, A2).
11. Fix Graph `capabilities`: `live` is always true and `recipe_classes` always empty (A6).
12. Make the bundle default agree between exports (`exports.py:213`) and mint (`mint_models.py:574`) (A4 #10).
13. Name schemas without module paths (`datasets_api__capabilities__Capabilities`, A9 §1). Done on `dev` since #799 for the keys A9 lists, and a regenerated document shows whether any other key keeps a module path.
14. Generate the route tables in `docs/reference.md` from the OpenAPI (A4 #1, A7).
15. Correct the `SEARCH_ENGINE_MODEL` default and the 596 and 599 constants (A2, A6).

## 6. Symptom coverage appendix

Counts are the problems a file lists in its "Problems observed" section, or its compensation list for consumer files.

| File                    | Problems                      | Mapped to                                                                                             | Unmapped, with reason                                                                                             |
| ----------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| A1 platform             | 19                            | P-07, P-09, P-11, P-13, P-14, P-15, P-16                                                              | none                                                                                                              |
| A2 Search contract      | 20                            | P-01, P-02, P-04, P-08, P-10, P-14, P-16                                                              | none                                                                                                              |
| A3a Search pipeline     | 24                            | P-03, P-05 (`to_thread` cancel leak), P-06, P-10, P-12, P-14, P-16                                    | none                                                                                                              |
| A3b region, retrieval   | 18                            | P-03, P-04 (ODA-specific rules), P-06, P-12, P-13, P15 broad `except` to P-08                         | P17 is a negative finding (no dead code at scale)                                                                 |
| A4 Datasets contract    | 23                            | P-01, P-02, P-04, P-07, P-08, P-10, P-11, P-14, P-16                                                  | none                                                                                                              |
| A5 Datasets internals   | 23                            | P-01, P-05, P-06, P-10, P-12, P-13, P-14, P-16                                                        | P8 `copy_claim` over-engineering: local, too small to be a root cause                                             |
| A6 Graph                | 26                            | P-02, P-03, P-04, P-08, P-11, P-13, P-14, P-16                                                        | none                                                                                                              |
| A7 Presentation, Skills | 21                            | P-01, P-07, P-08, P-11, P-13, P-14, P-16                                                              | none                                                                                                              |
| A8 shared libraries     | 18                            | P-06, P-09, P-12, P-13, P-14, P-15                                                                    | none                                                                                                              |
| A9 mechanical           | measures, not a list          | counts for P-02, P-11, P-12, P-13, issues #734, #748 to P-06, #604 to P-08                            | none                                                                                                              |
| A10 SDK                 | 24 (C1 to C24)                | P-01, P-02, P-03, P-04, P-08, P-09, P-10                                                              | C21 (friendly DSL) is a client design choice                                                                      |
| A11 ai                  | about 35 compensations        | P-01, P-03, P-04, P-05, P-06, P-07, P-08, P-09                                                        | conversation state and turn budgets belong to the harness, not the API                                            |
| A12 website             | 16 problems, 26 compensations | P-01 to P-05, P-07, P-09, P-15, P-16                                                                  | P11 Library denormalisation: website choice, P16 header trust is part of P-07                                     |
| A13 spec-kit            | 15 (W1 to W15)                | P-02, P-09, P-14                                                                                      | W6, W12 (single-person ownership, CI time) are governance, W14 (graph semantics vectors cannot test) is essential |
| A14 state of the art    | outside view                  | used to name what is missing                                                                          | not a symptom source                                                                                              |
| A15 usage               | no list                       | P-03 latency numbers, P-15                                                                            | none                                                                                                              |
| A16 rationale           | 18 lessons, recorded gaps     | lessons 1 to P-06; 3, 15 to P-10; 4, 14 to P-09; 5, 6, 7 to P-08 and P-01; 12, 16 to P-05; 18 to P-14 | D-C111 (90-day deletion not built) is a missing feature, not a design fault                                       |

Count disagreements, with A9 as the tiebreak where it measured:

- Datasets problem codes: A4 79, A9 76. Used 76.
- Env vars: A1 190 to 230, A9 289. Used 289.
- Test lines: brief 798,000, A9 779,214. Used 779,214.
- "Datasets mint" mentions in Search: A3b 46 in its slice, 63 across `src/search` Python files counted here. Both stated.
- Graph routes: A6 and A9 21, `deploy/graph.md` 19. Used 21.
- Conformance clauses: brief about 220, A16 488. Used 488.
- Duplication: A9's detectors find little textual cloning, while A3b, A5 and A8 report many copies. Both are true: the copies are parallel re-implementations that detectors cannot see (P-06).
