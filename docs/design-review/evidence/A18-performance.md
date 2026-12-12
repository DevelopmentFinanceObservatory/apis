# A18: Performance, a latency anatomy of the hot journeys

Slice: where the time goes in the five surfaces and their consumers, what causes the slow cases, and what would cut them. Repos read: `apis` (this one), and the consumer clones `ai`, `website`, `sdk` under `/home/user/developmentfinanceobservatory/`. Paths are relative to `apis` unless prefixed `ai:`, `website:` or `sdk:`. Evidence files A1 to A16 were treated as leads and the cited lines were re-read where this file cites them.

Labels used throughout:

- **[M]** measured, with the source named (production analytics, a committed measurement, a recorded fixture, or a probe I ran).
- **[E]** estimate from the structure of the code. The basis is stated.
- **[V]** verified by reading the cited lines. **[I]** inferred.

Probes I ran (read-only, offline, scratch files in `evidence/perf/`):

- `perf/probe_startup.py` -> `perf/startup.json`: import and construction time of the five-surface app, built offline as `evidence/mechanical/dump_openapi.py` does.
- `perf/importtime.txt`: `python -X importtime` over the five surface modules.
- `perf/probe_serialise.py` -> `perf/serialise.txt`: validate, dump and gzip 136 recorded Search envelopes.
- `perf/ai_recordings_search_timing.txt`: `diagnostics.timing_ms` and per-part `timing_ms` mined from 131 Search envelopes recorded by the `ai` repo's planner evals (`ai:evals/src/evals/planner_entry/cases/*/*/recording.json`, recorded 2026-10-24 to 2026-12-08 against a local apis on the dev graph).
- The SDK's recorded fixtures (`sdk:python/tests/data/search-*.json`, `probe-*.json`) carry real `timing_ms` blocks; I read them directly.

## 0. Headline

1. The median Search answer is already close to its serial floor. Production engine time is 2.7 s at p50 [M, A15], and the serial chain of two Gemini stages plus three or four Data Commons reads costs about 2.5 to 3 s on its own (section 5). The **tail** is where the time is lost: engine p90 6.8 s, p99 20.9 s, and 36 s p99 on no-result answers [M, A15]. The recorded fixtures show why: two of six cold raw-text questions spent **30 s in one graph read** (`shape_probe` 30,069 ms and 30,012 ms, the `graph_timeout_s` of 30 s, `src/search/engine/config.py:300`) [M, SDK fixtures `search-1.json`, `search-4.json`]. Graph reads are neither hedged nor given a short budget; only SDMX `/data` is hedged (`packages/dfo-data-tools/src/dc_sdmx/client.py:128`) [V].
2. About half of website searches are repeats of a known wording (example chips 136, permalinks 116, shares 39 of about 590 sourced searches, A15), yet every cache that could answer them is in-process, per Cloud Run instance, and keyed on the UTC day (`response_cache_keys`, A3a 5.1). A cached answer costs 1 to 4 ms in the service [M, SDK fixtures `search-oda-deu-ken.json` and others] against 1.8 s uncached at the median (K-12).
3. Studio, the highest-volume product (1,524 prompts against 838 searches in the A15 window), takes a median **38 s per turn** at the lowest thinking level [M, `ai:services/harness/src/harness/settings.py:24-26`, an 18-turn eval]. Most of that is the agent's own Gemini calls [E]; the API share is the Search call (1.7 s p50, 8.4 s p90 in the recordings [M]) and a `get_data` that makes about nine serial HTTP calls (A11, verified below).
4. The agent path pays for the contract in round trips: `get_data` needs graph resolve, mint, poll, manifest read, file 302, storage GET, then a second manifest read, file 302 and storage GET for the statistics artifact, a description read and a labels read (`ai:services/data-mcp/src/data_mcp/get_data/mint.py:738`, `frames/fetch.py:126-131`) [V]. Six to eight of these are serial.
5. Cold instances add waits that the request sees: an MCP Search with `include_skills` waits up to half the soft deadline (22.5 s) for the skills index's first build (`src/search/engine/app.py:565`) [V]; the Graph schema build runs after serving starts and stalls under Cloud Run's idle CPU throttling (`src/graph_api/app.py:620-625`) [V]; the Datasets worker scales to zero (`docs/dcp-api-usage.md`, "Service sizing") [V].

## 1. The upstream floor

What no design removes. Every number below is from the repo; where there are two, both are given.

| Upstream                                                         | Cost per call                                               | Source                                                                                             |
| ---------------------------------------------------------------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Gemini `gemini-3.5-flash-lite`, extraction (first sample served) | 1.0 to 1.4 s                                                | [M] `extract` step in 6 SDK fixtures (`search-1..4`, `search-top5`, `search-two-parts-candidates`) |
| Gemini parse (older measurement)                                 | about 0.79 s                                                | [M] K-12, PR #461                                                                                  |
| Gemini bind, cold                                                | 1.0 to 1.7 s                                                | [M] `bind` part step in the same SDK fixtures                                                      |
| Gemini decision model                                            | 0.29 s p50, 0.52 s p90, 0.72 s max                          | [M] `src/search/engine/deadline.py:10-12`                                                          |
| Jev (TypeSafe) binder                                            | 0.28 s p50, 0.62 s p95 per part; router 0.14 s              | [M] `src/search/engine/config.py:186-188`; K-12                                                    |
| Data Commons, any request                                        | 0.5 to 1 s whatever its size; no compression, no validators | [M] `docs/dcp-api-usage.md`, "Limits outside this repository" (K-02)                               |
| DC mixer `/data`, p95                                            | 0.39 s                                                      | [M] K-09                                                                                           |
| DC batched facet probe                                           | 0.3 to 0.6 s (44 members)                                   | [M] K-07                                                                                           |
| DC shape reads, batched                                          | 0.37 s (10 members), 0.82 s (44)                            | [M] K-07                                                                                           |
| UN Data Commons resolve                                          | 0.73 s p50, 0.98 s p95                                      | [M] `src/search/engine/config.py:397-399`                                                          |
| SDMX per pair                                                    | about 0.19 s; 60 sequential pairs 11.9 s                    | [M] `docs/sdmx-standard-coverage-probe.md` (K-08)                                                  |
| SDMX, 30,540 rows of one StatVar                                 | 1.53 s (TTFB 0.68 s)                                        | [M] `docs/dcp-api-usage.md`, route comparison                                                      |
| Federation hop to public Data Commons                            | on the critical path of every dev mixer query               | [V] K-03                                                                                           |
| IAM `signBlob` for a V4 URL                                      | not measured; reused 1 minute per process                   | [E] 50 to 200 ms, a Google API round trip; `src/artifact_store/signing.py:45`                      |
| GCS object GET TTFB                                              | not measured                                                | [E] 30 to 100 ms in region                                                                         |
| PostgreSQL round trip                                            | not measured; three or four transactions per mint           | [E] 2 to 10 ms each in region; `serve.py` docstring (A5 2.2 step 7)                                |

**Search floor, one part, cold, no cache [E from the table]:** exclusion read and extraction in parallel (1.0 to 1.4 s) then recall (one DC detect, about 0.3 to 0.6 s) then shape arcs and the place probe (0.3 to 0.6 s) then the Gemini quantity read and bind (about 1.0 to 1.7 s; the quantity read is serial before bind on the Gemini binder) then outcome. About **2.6 to 4.3 s** to a definite answer, and 0.6 to 1.5 s more for an observations preview. Production p50 of 2.7 s engine time sits at the bottom of that range, which says most medians run close to the floor and the API's own overhead at p50 is small.

**Datasets floor, 100,000 rows, cold:** member resolution (graph) then 16-way SDMX fetch then frame build, statistics, write. Measured at 7.16 s for 10 members and 15.11 s for 44 members after batching (`docs/dcp-api-usage.md`, door timings) [M]. A head hit is 0.02 to 0.10 s [M, same doc, "The head path"].

## 2. Journeys

Notation: `->` serial, `||` parallel, `[hop]` a network hop. Each step cites where it happens.

### 2a. Resolve a plain-language question

**Website, SSE, cold (no cache hit anywhere).**

1. Browser `POST /api/search/resolve` with `Accept: text/event-stream`, hand-parsed off `fetch` (`website:src/lib/search/searchClient.ts:1100-1200`) [hop: browser to Cloudflare edge to Next.js gateway].
2. Gateway: one Postgres admission statement for the rate-limit counters (`website:src/lib/proxy/rateLimit.ts:272-300`), cached Google ID token, forward unbuffered (`website:src/lib/proxy/forward.ts`) [hop: gateway to apis Cloud Run]. Serial.
3. apis platform middleware chain (`packages/dfo-data-tools/src/dfo_platform/app.py:1190-1221`, A1). Serial, sub-millisecond [E].
4. `resolve` route: `await deps.generation.refresh_if_stale()` (`src/search/engine/app.py:529`), a graph read only when the stamp is stale; its time is logged as `refresh_ms` [V]. Serial.
5. `resolve_events` takes one coverage snapshot (`core.py:556-557`, A3a) and opens the request scope. Serial, 0 to 1 ms [M, `coverage` step 0 to 1 ms in every recording].
6. L1 response cache lookup (`response_cache_flow.py:465`). Miss.
7. Exclusion read (Gemini, 2 samples) `||` speculative extraction (Gemini, 2 samples) (`entry/raw_text.py:752-786`) [V]. The first sample of each is served; second samples run off the critical path (`clients/llm.py:496-520`) [V]. If the read blanks text, the speculative parse is discarded and a **serial** re-extraction runs (`raw_text.py:775-781`) [V].
8. First SSE event, `step(extract)`, is yielded only now (`raw_text.py:2658`) [V]. Nothing but `: ping` heartbeats reaches the browser before this.
9. Door readers, then L2 cache lookup (`response_cache_flow.py:488`), then entity pre-resolution (`fanout.py:1422`, graph).
10. Fan-out: one task per part, semaphore 8 (`fanout.py:1134`, `concurrency.py:36`). Parts run `||`.
11. Per part, serial: recall (DC detect; the UN resolve runs `||` beside it, waited for at most 1.5 s, `config.py:401-409`) -> `_PHASES` in order (`region/pipeline.py:1921-1933`): places -> entities -> derive shapes (graph arcs, then the place probe, `retrieval/derive.py:1095`) -> prune and rank (**Gemini quantity read**, no early start on the Gemini binder, only Jev gets `start_quantity_read`, `region/phase_rank_bind.py:436-447`) -> bind (**Gemini**) -> settle -> place bindings -> facet requests -> unit hold -> materialise (SDMX/graph) -> outcome.
12. Per part, possibly serial again: the default-after-others pass and the UN gap-fill pass each run `_run_phases` a second or third time (`region/pipeline.py:1169`, `:1430`) [V], inside up to two attempts (with and without party words), so up to six pipeline runs per part (A3b 4.2 step 6) [V by A3b, I for frequency].
13. Combine, envelope, `response` event. Then trailing tasks: observations, slot options, place options and `late_departures` stream after the answer (`enrichment.py`, `events.py:305-321`) [V by A2].
14. `done` event with `elapsed_ms`. The Langfuse trace export waits in a separate task after the last frame (`core.py:165-240`, `resolve_trace.py:30-40`) [V].

**Website, SSE, warm caches.**

- L1 hit (same normalised wording, same scope, same UTC day, same instance): step 6 answers; service time 0 to 2 ms [M, SDK fixtures `search-oda-deu-ken.json` 4 ms, `search-debt-stock-ken.json` 2 ms, `search-two-places.json` 1 ms]. Client sees gateway plus transfer, about 0.3 to 0.5 s [E from A15's 350 to 450 ms transport share].
- Extraction store hit (same wording, agreed reading stored on this instance): step 7 costs nothing; the rest runs. Saves 1.0 to 1.4 s [M by the extract step].
- L2 hit (different wording, same extraction and reader signals): steps 7 to 9 run, the fan-out does not. About 1.0 to 1.5 s [E].
- LLM memo hit (same prompt text, 1-hour TTL): each memoised Gemini call returns at once (`clients/llm.py:924`) [V by A3a].
- Graph and SDMX caches (LRUs and single-flight, generation-keyed) cut DC reads that repeat (A3a 5.1).

**JSON (buffered), as `ai` data-mcp and the SDK call it.** Same chain, but the client gets nothing until the full response, including any observations preview when asked. Two extra waits sit inside the handler before the body is returned:

- `done` and so the buffered body may wait up to `llm_second_sample_settle_s` (1 s) after the extraction's first sample for the second sample, so layer 1 can store the answer (`clients/llm.py:505-515`, `config.py:340`) [V]. Usually already past by the time the pipeline ends [E].
- The route returns inside `async with resolve_line(...)` (`app.py:601-612`), whose exit queues the Langfuse trace and awaits its export for up to `EXPORT_WAIT_S` = 1.0 s (`resolve_trace.py:106`, `core.py:191-224`) for `website` and `mcp` surfaces when tracing is on [V]. Whether `SEARCH_TRACE_ENABLED` is set in production is not visible here.
- MCP adds `include_skills: true` (`ai:services/data-mcp/src/data_mcp/search/tool.py:314`), which on an instance whose skills index has not finished its first build waits up to (45 s) / 2 (`app.py:565`, `skills_index/shared.py:107-116`) [V].

Measurements for this journey:

| What                                                   |                              p50 |   p90 |        p99 | Source                                                           |
| ------------------------------------------------------ | -------------------------------: | ----: | ---------: | ---------------------------------------------------------------- |
| Website `search.query`, client                         |                            3.1 s | 7.6 s |     23.5 s | [M] A15                                                          |
| Same, engine `done.elapsed_ms`                         |                            2.7 s | 6.8 s |     20.9 s | [M] A15                                                          |
| Website `search.empty` (no result), engine             |                            3.0 s | 8.7 s |     36.2 s | [M] A15                                                          |
| Uncached resolve before PR #585                        |                            2.3 s |       |     12.7 s | [M] K-12                                                         |
| Cached resolve                                         |                      about 0.2 s |       |            | [M] K-12 (against 1.8 s uncached median)                         |
| MCP-style parsed searches (local apis, dev graph)      |                            1.7 s | 8.4 s | max 45.4 s | [M] `perf/ai_recordings_search_timing.txt`, n=131                |
| Golden timing cases, live, laptop, `core.resolve` cold |           19.2 to 34.1 s per run |       |            | [M] `baselines/eval-latency.json`, 2026-10-05; slow by selection |
| Raw-text SDK fixtures, cold                            | 1.6, 2.8, 4.4, 7.4, 31.6, 35.6 s |       |            | [M] `sdk:python/tests/data/search-*.json`                        |

Where the time goes (cold, p50) [E from the fixtures]: Gemini 45 to 60% (extraction 1.0 to 1.4 s plus bind 1.0 to 1.7 s), Data Commons 25 to 40% (recall, shapes, probe, materialise), gateway and transport about 12% (A15: engine is 88% of client time). In the tail: a single DC read stuck at the 30 s client timeout explains both 30 s+ fixtures (`shape_probe` 30,069 and 30,012 ms); multi-pass reruns and the no-data path explain the `search.empty` tail [I]. Confidence: medium for p50, medium for the tail cause (two fixtures and the shape of the production p99, no production per-step distribution).

### 2b. Refine or resubmit an answer

1. Browser re-runs `resolve` with `dataset_resubmit` (`website:src/lib/search/searchClient.ts:1256`), same hops as 2a.
2. `entry/dataset_resubmit.py:755` handle -> part memo lookup (`response_cache_memo.py:73`) -> on miss, the resubmit pipeline (`region/resubmit*.py`, `promote_*.py`) re-derives shape, places, materialisation and grounding from the posted identity, with **no model call** for a part whose refusal reads decide (I-14). A full member-set read gets a 90 s soft deadline (`core.py:454-468`) and heartbeats every 10 s (K-11).
3. Picker interactions in between: `POST /api/search/options` (place candidates) or the prefetched `place_options` events; `POST /api/datasets/{spec}/members`; batched `GET /api/graph/nodes` (`website` A12 4.1).

| What                                    |                                                                    p50 |   p90 |   p99 | Source                                                                   |
| --------------------------------------- | ---------------------------------------------------------------------: | ----: | ----: | ------------------------------------------------------------------------ |
| Website `search.edit`, client           |                                                                 0.80 s | 2.4 s | 8.7 s | [M] A15                                                                  |
| Same, engine                            |                                                                 0.65 s | 2.0 s | 8.6 s | [M] A15                                                                  |
| Resubmit fixtures                       |                        155, 498, 576, 696 ms; part-memo hits 1 to 5 ms |       |       | [M] `sdk:python/tests/data/probe-resubmit-*.json`                        |
| Options door, first read of an identity | 0.25 to 1.3 s with coverage, 0.01 to 1.1 s without; repeat about 10 ms |       |       | [M] `ai:services/harness/src/harness/cards/units/place_options.py:16-18` |

Where the time goes: graph and SDMX reads for the edited scope [E]. This journey is already fast at p50 because I-14 keeps the LLM off it. The p99 of 8.6 s is the full member-set read. Confidence: medium.

### 2c. Get data for a definition

**Small synchronous build, website download.**

1. Browser `POST /api/datasets` with `{input:{kind:'spec_id', spec_id, definition}, options:{format, bundle, columns}}` (`website:src/lib/search/searchClient.ts:894-913`) [hop x2 via gateway].
2. Mint door (`src/datasets_api/doors/mint.py:212-241`): checks options, copies 27 deps, runs on the **work executor** (6 threads, outside callers at most 4) under `asyncio.wait_for` 120 s. A full executor answers 503 at once (A5 2.2) [V by A5].
3. `mint_spec_id` (`kinds/spec_id.py:555-600`): `read_definition` (Postgres) then **resolve members from the graph and code index** and run role, window and kind checks, before any head lookup [V]. Serial.
4. `serve_mint` (`kinds/spec_id.py:634`): coverage snapshot -> `serve_current_head`. A current head (within 15 minutes of confirmation) answers with no fetch, 0.02 to 0.10 s [M]. Past 15 minutes, one graph read compares the dependency fingerprint (`current.py:1-60`) [V by A5].
5. Head miss: estimate (`admission.py:540`), byte-ledger reservation (wait up to 30 s), materialise with 16-way SDMX fetch and hedging, build, `content_version`, statistics, describe (graph label reads), then three or four Postgres transactions, then **render** of the requested format from the canonical frame in 8,192-row slices (`current.py:2959`, `render.py:3640`) [V by A5]. Serial.
6. 200 with the manifest. Links are stable relative paths, no signing at mint (A5 2.2 step 10).
7. Browser navigates to `artifacts[].url` [hop to gateway]. Gateway forwards to the Files door [hop], which reads version, revocation and location in one transaction, then signs with IAM `signBlob` (reused 1 minute per process) and answers 302 (`src/datasets_api/doors/files.py:203`, `src/datasets_api/config.py:1041`) [V]. Serial.
8. Gateway follows the 302 to `storage.googleapis.com` and streams the bytes back as a 200 so the edge can cache one stable URL; pinned files are cached a year at the edge, working files briefly (`website:src/lib/proxy/datasetReads.ts:36-80`) [V]. Serial.
9. After the download, `POST /api/download-pin` -> apis `POST .../pin` (DB writes), up to 3 retries of 55 s (`website` A12 4.2) [V by A12]. Off the user's critical path.

**Agent and SDK.** The same mint, then the client follows the 302 itself without its token (`ai:services/data-mcp/src/data_mcp/upstream/client.py:315-340`; `sdk:python/src/dfo/_http/transport.py:1681-1720`) and verifies the digest. The SDK then issues a second Search call to get the sentence (A10 C1).

**Asynchronous path (over 100,000 rows or 40 SDMX requests).**

1. Mint door submits: a row in `datasets.operation` under an advisory lock (backlog 20), commit, then a Cloud Tasks task created outside the transaction (`operations/submit.py`, `dispatch.py`) -> 202 with `Location` and `Retry-After` 1.5 s (`operations/submit.py:36`) [V].
2. Cloud Tasks dispatches to the worker service (concurrency 1, up to 4 instances, scales to zero unless `datasets_worker_min_instances` says otherwise, `docs/dcp-api-usage.md`) [V]. A worker at zero cold-starts the whole image [E: 10 to 30 s, see 2g]. A fifth concurrent operation waits for a free worker [I].
3. Worker claims the row with a fenced UPDATE and builds (up to 1,500 s), writing progress every 1.5 s (`operations/worker.py:183-186`) [V].
4. Client polls `GET /api/datasets/operations/{id}`. The poll door advertises `max(1.5 s, age/4)` capped at 8 s (`operations/submit.py:144-155`, `doors/meta.py:344, 550`) [V]. Clients: website honours `retry_after_ms` with x1.5 backoff and a 250 ms floor (`website:src/lib/search/operationPoll.ts:57-68`); data-mcp falls back to a fixed 2 s after the first answer (`ai:services/data-mcp/src/data_mcp/settings.py:123-128,185`); the SDK clamps 1 to 60 s (A10 C9).
5. Done: manifest, then steps 7 and 8 above.

| What                                      | Value                                               | Source                                                           |
| ----------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------- |
| Mint door as `ai` sees it                 | 0.65 s p50, 4.4 s p95; 15 of 13,090 past 22 s       | [M] `ai:services/data-mcp/src/data_mcp/get_data/mint.py:150-153` |
| Head hit                                  | 0.02 to 0.10 s                                      | [M] `docs/dcp-api-usage.md`, "The head path"                     |
| Definition GET, 100k rows, 10 members     | 7.16 s                                              | [M] same doc, door timings                                       |
| Definition GET, 250k rows, 44 members     | 15.11 s                                             | [M] same                                                         |
| Mint 100k on the old 1 vCPU, 512 MiB      | 12.8 s                                              | [M] same                                                         |
| 44-member SDMX fetch                      | 4.1 s in four chunks; 10.2 s one request per member | [M] same, K-07                                                   |
| Move facts                                | 15 to 19% of mint time at 2,000,000 rows            | [M] A5 8                                                         |
| Statistics and profile                    | at most 3.52 s over 2,000,000 rows                  | [M] A5 8                                                         |
| Files door plus signing plus storage TTFB | not measured                                        | [E] 0.1 to 0.4 s                                                 |
| Poll quantisation, async                  | up to 25% of elapsed time, at most 8 s per poll     | [V] `operations/submit.py:155`                                   |

Where the time goes: on a head hit, almost all of it is hops (two apis round trips, a signing call, a storage GET) [E]. On a build, SDMX fetch and CSV parse dominate; about a third of door time is CPU-bound CSV parsing under the GIL (`docs/dcp-api-usage.md`, "Measured before deciding") [M]. The 0.65 s median is low because Studio's `early_mint` starts the mint when the card is offered (`ai:services/harness/src/harness/pipeline/early_mint.py:1-40`), so `get_data` usually lands on a head [I]. Confidence: high for builds, low for the download hops.

### 2d. Agent `get_data` and `run_steps` through the MCP server

`get_data` (`ai:services/data-mcp/src/data_mcp/get_data/tool.py:317-562`, `mint.py:700-800`) [V]:

1. Load the definition from the local definition store (memory or GCS) (`tool.py:510`). Serial.
2. If `breakdown`: `GET /api/datasets/capabilities` (`tool.py:507`). Serial.
3. Entity names: `POST /api/graph/resolve`, batches in parallel (`upstream/resolution.py:231`). Serial against the mint.
4. Mint slot: per-process ledger, wait at most 5 s for a slot (`get_data/mint.py:150-160`). Serial.
5. `POST /api/datasets` (no retry, 125 s cap). Serial. If 202: poll every 2 s (`upstream/operations.py:46-250`).
6. If the served id differs: persist the definition (`POST /api/datasets/register`) (`mint.py:709-717`). Serial.
7. `materialise_and_register`: `GET /api/datasets/{id}/{cv}` for the artifact link -> files door 302 -> storage GET of the Parquet -> digest and frame-grammar verification -> write to the ai repo's own GCS frame store (`frames/register.py:416-542`, `frames/fetch.py:126-131`) [V]. Serial.
8. `asyncio.gather` of: statistics (manifest GET again -> files 302 -> storage GET, `frames/series_statistics.py:364-464`), `GET .../description`, `POST /api/graph/nodes` for labels (`mint.py:738-746`) [V]. Parallel among themselves, serial after step 7.
9. Cell labels: another `POST /api/graph/nodes` when the statistics name codes (`mint.py:794`) [V]. Serial.
10. Render the digest.

Critical path: 6 to 9 serial apis or storage round trips plus the mint itself. Budget [E]: each in-region apis round trip 40 to 150 ms (ID token cached, Cloud Run front end, platform middleware, one executor hop), each signed storage GET 50 to 150 ms; total overhead about **0.8 to 2 s on top of the mint**, so about 1.5 to 3 s for a head hit and 3 to 15 s for a build. Timeouts stack around it: 45 s outside-caller limit split into 25 s pre-mint, 32 s mint, 10 s post-mint (`ai:.../get_data/deadline.py:110-140`), a 180 s harness call timeout for Studio, and the advice that "an operation that takes 125 s finishes on the fourth call" (`deadline.py:118-123`) [V by A11].

`run_steps` (`ai:services/harness/src/harness/public_mcp/tools/steps/*`): validate the whole plan, then run steps in dependency order at `CONCURRENCY`, each verb one `POST /api/datasets/analysis` (`ai:services/analysis-mcp/src/analysis_mcp/runner/client.py:667`), with an anchor call for rolling periods (`:824`) and derived-frame reads (`runner/derived.py:23-26,176,197`) [V by A11]. On apis the analysis door reads root frames from stored canonical frames and caches 200 bodies in `analysis_answer` (A5 3). A derived frame's manifest read took 0.14 to 0.95 s [M, `ai:services/harness/src/harness/studio/translate/translator.py:170-173`]. Depth of the plan sets the serial count [E: a three-step plan is three to six serial calls].

Confidence: high on call counts and ordering, low on absolute times (no production spans read).

### 2e. Studio prompt to chart card

1. Browser -> website `/api/v1/studio/*` (SSE) -> dfo-ai harness (`website:src/app/api/v1/studio/[...path]/route.ts:5-7`) [hop x2]. One Postgres counter for the guest's daily prompt allowance (`website:src/lib/proxy/limitCounter.ts`).
2. Harness turn graph: `seed` -> `orchestrate` (Pydantic AI agent on `gemini-4-hydrogen`, thinking LOW) (`ai:services/harness/README.md:107-115`, `agents/models/surface.py:27`). Each agent step is one Gemini call [E: 2 to 8 s each at LOW].
3. Tool calls from the agent, each serial with the agent's next model call: `search` (data-mcp -> apis resolve, parsed door, JSON); `fetch`/`get_data` (2d); `plan` -> planner agent (a second Pydantic AI run, reads skills via `get_skill`) -> translate and compile -> plan card -> approval (a human pause unless approved by policy) -> `execute` node runs the plan through analysis verbs and `chart`.
4. `chart`: `GET /api/presentation/frames/...` -> `POST /api/presentation/components` (validates intent against the pinned catalogue, reads the frame, assembles the resolved payload) (`ai:services/presentation-mcp/src/presentation_mcp/assembler/client.py:494-639`). Local PNG render 39 to 105 ms (`ai:services/presentation-mcp/src/presentation_mcp/charts/chart_image.py:48`, `settings.py:154`) [M].
5. Card frame streamed to the browser, which draws the chart itself from `resolved_payload` (`website` A12 4.4).
6. Early mint: when a card is offered the harness fires `get_data` in the background so the head is ready by execute (`early_mint.py`).

| What                      | Value                      | Source                                                                |
| ------------------------- | -------------------------- | --------------------------------------------------------------------- |
| Median turn, thinking LOW | 38.0 s (79.9 s at default) | [M] `ai:services/harness/src/harness/settings.py:24-26`, 18-turn eval |
| Turn wall-clock bound     | 600 s                      | [V] `ai:services/harness/src/harness/turn/budget.py:12`               |
| Search tool, apis time    | 1.7 s p50, 8.4 s p90       | [M] `perf/ai_recordings_search_timing.txt`                            |
| Jev move ranking          | 0.17 s p50, 0.21 s p95     | [M] `ai:packages/common/src/common/moves/jev.py:40`                   |

Where the time goes [E]: agent and planner Gemini calls 60 to 80% of a turn, apis tools 15 to 30%, chart rendering under 1%. A Studio turn is the slowest journey and the API is a minority of it; the API levers here are fewer tool calls per answer and faster tool calls at p90. No per-turn breakdown was available; `studio.model_call` and `studio.turn` log lines hold it (`ai:services/harness/README.md:68-70`). Confidence: low on the split.

### 2f. Graph Explorer page load, Graph resolve and node read

Page load (`website:src/components/organisms/GraphExplorer/useExplorerData.tsx:179-201`) [V]:

1. `GET /api/graph/schema` `||` `GET /api/graph/schema/usage` (awaited together).
2. `||` `GET /api/graph/schema/usage/base` and `/usage/un_system` (started at mount).
3. `GET /api/graph/schema/terms` and `/terms/un_system` on demand.
4. Each wrapped in a loader that waits out 503 `schema_building` and 429 for up to 60 s, 30 s per request, 2 min per document (`website:src/lib/graphExplorer/load.ts:16-28`) [V].

Service side: each document is a `FrozenJSON` body encoded once per build key with a pre-gzipped representation, strong ETag, `public, max-age=300` (`src/graph_api/doors/schema.py:36-39`) [V]. A miss builds the whole document as one job on a one-worker executor; `GET /schema/usage/base` is 3.9 MB raw, 261 KB gzip (`src/graph_api/README.md:1267`, A6) [M]. The schema build is warmed after serving starts, bounded at 20 s (`src/graph_api/config.py:80`, `app.py:620-631`), and the code's own comment says idle CPU throttling can stall it so "the first request then builds again" [V]. The dataset usage document (`GET /schema/usage`) is not in the warm set (`app.py:182-190`); its first request builds it [V].

Node read: `GET /api/graph/node/{dcid}` reads allow-listed DCP arcs, the code index, membership policy, coverage and a live facet profile, cached in `NodeEntryCache`; timeout 10 s (`GRAPH_NODE_TIMEOUT_SECONDS`, README:1713). `GET /schema/node/{dcid}` makes up to eight reads plus one per narrower level (`doors/schema.py`, usage section). The DCP executor has `GRAPH_NODE_POOL_SIZE` workers, 4 by default and 16 deployed (`docs/dcp-api-usage.md`) [V]. `POST /api/graph/resolve` answers from the in-process resolvekit pack plus one thin DCP confirmation (A6 3) [V by A6].

Budget [E]: warm, the six documents are a few hundred KB of gzip from memory or the edge, under 1 s to usable. Cold instance: the first page load waits for the schema build (up to 20 s, possibly more under throttling) and the usage build, surfaced as "still building the schema" with 5 s retries. Node view: 0.5 to 2 s per cold node (up to eight 0.5 to 1 s DC reads, partly parallel), near zero cached. There is no measurement for any Graph route. Confidence: low. Usage is low (28 page views in 16 days, A15), but the owner said usage should not rank needs down.

### 2g. Cold start of an instance

Sequence (`src/dfo_apis/app.py:230-251`, `packages/dfo-data-tools/src/dfo_platform/app.py:799-872`, `src/search/engine/app.py:871-1160`) [V]:

1. Container start, `uvicorn --factory dfo_apis.app:create_app`, one process, uvloop and httptools present (`Dockerfile:120`) [V].
2. Imports. **3.3 s measured offline** on this 4-core box: `search.engine.app` 1.9 s, the other four surfaces 1.4 s; about 290,000 objects after import; the largest self-times are Pydantic model construction (`datasets_api.current` 123 ms, `dfo_analysis_engine.op_spec` 82 ms, `typesafe_sdk` schemas 76 ms, `search.engine.app` 71 ms) [M, `perf/startup.json`, `perf/importtime.txt`]. On 1 vCPU with startup boost, expect similar to 2x [E].
3. Construction: `all_surfaces()` 0.67 s offline with a fixture release; in production it also loads the origin catalogue and graph release and builds schema documents for Search, `get_index()` for Datasets and the catalogue for Presentation (A1 cold-start note) [V by A1]. OpenAPI generation is 1.1 s and 911 KB (259 KB gzip) but runs lazily on the first `/openapi.json` [M].
4. Lifespan, mostly serial awaits: Gemini key check `||` the rest (`app.py:904`), graph generation read (`:910`), code-index views and sources warm (`:927-928`), search catalogue (`:1063`), conversion catalogue wait (`:1158`, `:1248`), Datasets deps, Graph deps (6 executors), Presentation catalogue, then `freeze_heap()` over about 1.6 million objects (a full collection; 0.6 to 0.8 s per startup on a test worker, `packages/dfo-data-tools/src/dfo_platform/heap.py:26-28`) [V].
5. Uvicorn opens the port only after lifespan startup, so Cloud Run holds the first request until then [I from uvicorn behaviour].
6. After serving starts, in the background: Graph schema, UN terms and variables warm (20 s bound, CPU-throttled when idle), skills index first build, move-facts sweep thread (A5 2.3).
7. What the first requests see: empty L1/L2 caches, LLM memo, extraction store (memory by default, `config.py:604`), graph LRUs, SDMX caches, signed-URL reuse, head records still in Postgres (those survive). An MCP Search with skills waits up to 22.5 s for the skills index (`app.py:565`). A Graph schema read may answer 503 `schema_building`.

Deploy-time only: `deploy_warm.sh` probes `/api/skills`, `/api/graph/schema`, `/api/graph/schema/terms/un_system` and `POST /api/search/stated-scope` on the candidate revision for up to 300 s each before moving traffic (`deploy/README.md:146-147`) [V]. Instances started by scale-out (one to five instances, K-15) get no warm probe.

Measured in production: nothing I can read. `apis_startup_begin`, `apis_app_built` and a `request_received` timing line exist in the logs (A1) [V]. Budget [E]: 3 to 7 s import, 2 to 15 s artefact loads (production holds about 1.2 million more startup objects than my offline build), 1 s heap freeze; 6 to 25 s to ready. Confidence: low.

## 3. Causes

Class: C contract, A architecture, I implementation, U upstream. "Hits" names the journeys.

| #   | Cause                                                                                                                                                                                                                                                                         | Class | Evidence                                                                                                                                                                    | Hits             |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| C1  | Graph (DC v2) reads have a 30 s client timeout and no hedge; one stuck read holds a part for 30 s while DC's own p95 is 0.39 s                                                                                                                                                | A, U  | `config.py:300`; hedging exists only for SDMX `/data` (`dc_sdmx/client.py:128-142`); `shape_probe` 30,069 ms and 30,012 ms in `sdk:.../search-1.json`, `search-4.json` [M]  | a, b, c, f       |
| C2  | Every Search cache is per process and per Cloud Run instance; nothing is shared across one to five instances or survives a restart; L1 keys include the UTC day                                                                                                               | A     | A3a 5.1 table; `extract_store: "memory"` (`config.py:604`); about half of website searches repeat a known wording (A15 `source`)                                            | a, e             |
| C3  | Gemini stages are serial inside a part: the quantity read waits for recall and shapes on the Gemini binder; Jev gets an early start                                                                                                                                           | A     | `region/phase_rank_bind.py:436-447`; `_PHASES` order `pipeline.py:1921-1933`                                                                                                | a                |
| C4  | Up to six serial pipeline runs per part (two attempts, three passes), each with graph batches and a binder call                                                                                                                                                               | A     | `region/pipeline.py:1169`, `:1430`; A3b 4.2 step 6 and P14                                                                                                                  | a (no-data tail) |
| C5  | Two samples per reading double Gemini traffic; the buffered answer may wait for the second sample (bounded 1 s)                                                                                                                                                               | U, A  | `clients/llm.py:496-520`, `:632`; `config.py:340`                                                                                                                           | a                |
| C6  | Speculative extraction is thrown away when the exclusion read blanks text, then extraction runs again serially                                                                                                                                                                | A     | `entry/raw_text.py:775-781`                                                                                                                                                 | a                |
| C7  | No early SSE event: the first event waits for the extraction (1 to 1.4 s)                                                                                                                                                                                                     | C     | `entry/raw_text.py:2645-2658`                                                                                                                                               | a                |
| C8  | One process on 1 vCPU serves all five surfaces; CPU-bound frame builds, CSV parse (a third of door time) and gzip on the event loop share the GIL with Search's rule engine; all DC clients are synchronous httpx on thread pools                                             | A     | K-15, K-20, K-21; `.github/workflows/eval-gate.yml:20-24` (6 concurrent heavy requests on 2 cores stalled into the 45 s timeout); `compression.py:40-41` (gzip on the loop) | a, c, d          |
| C9  | Three graph clients with three caches in one process (Search, Datasets, Graph), so the same node, arc or member reads repeat across surfaces                                                                                                                                  | A     | `search/engine/app.py:969`; `datasets_api/deps.py:365`; `graph_api/app.py:393`                                                                                              | c, d, f          |
| C10 | Search previews and the Datasets mint read the same data twice: Search's `CachingMaterialiseSdmxClient` is not used by Datasets, and the mint re-resolves members from the identity before its head lookup                                                                    | A     | `search/engine/clients/materialise_bridge.py` (only Search imports it); `kinds/spec_id.py:555-600`                                                                          | c, d             |
| C11 | `get_data` is about nine HTTP calls, six to nine serial; statistics are a separate Parquet artifact behind a second manifest read and 302                                                                                                                                     | C     | `ai:.../get_data/mint.py:738-746`, `frames/fetch.py:126-131`, `frames/series_statistics.py:364-464`                                                                         | d, e             |
| C12 | Async work: 202 then polling with a floor of 1.5 s and `age/4` growth up to 8 s; clients each implement their own pacing (2 s fixed in data-mcp)                                                                                                                              | C     | `operations/submit.py:36-39,144-155`; `ai:.../settings.py:123-128`                                                                                                          | c, d             |
| C13 | Datasets worker scales to zero and has concurrency 1, up to 4 instances                                                                                                                                                                                                       | A     | `docs/dcp-api-usage.md`, "Service sizing"; K-16                                                                                                                             | c (async)        |
| C14 | Request-path waits on lazily built state after a cold start: skills index (up to 22.5 s), Graph schema and usage builds, throttled background warm                                                                                                                            | A     | `app.py:565`; `graph_api/app.py:620-625`                                                                                                                                    | a (MCP), f, g    |
| C15 | Cloud Run request-based CPU: background work stalls between requests, so code waits inside the request instead (task creates joined, trace export awaited up to 1 s)                                                                                                          | A     | `task_create_pool.py:1-40` (A5); `resolve_trace.py:30-40,106`; `ai:.../early_mint.py:27`                                                                                    | a (JSON), c      |
| C16 | File bytes take an extra hop: Files door (DB transaction plus IAM `signBlob`, reused 1 minute) then a 302 that the gateway or client follows                                                                                                                                  | C, U  | `doors/files.py:203`; `signing.py:45`; `website:src/lib/proxy/datasetReads.ts:36-47`                                                                                        | c, d             |
| C17 | SSE bodies go out uncompressed (gzip only buffers single-message responses); a `response` event is 58 KB p50, 134 KB p90, 410 KB max, about 5.8x smaller gzipped                                                                                                              | C, I  | `compression.py:14-18`; [M] `perf/serialise.txt`                                                                                                                            | a                |
| C18 | Agents receive full envelopes (64 KB p50) and full manifests, then digest them to under 1 KB                                                                                                                                                                                  | C     | [M] `perf/ai_recordings_search_timing.txt`; `ai:services/data-mcp/README.md`, `search`                                                                                      | a (MCP), d       |
| C19 | Timeouts stack instead of dividing one budget: 45 s Search soft deadline, 47 s hard, 50 s client read timeout, 60 s harness search budget, 120 s mint, 125 s mint cap, 165 s `get_data`, 180 s harness call, 45 s MCP transport cap; a slow call is retried by a model on top | C     | A11 5.3; `core.py:454-468`                                                                                                                                                  | a, c, d, e       |
| C20 | Synchronous mint cannot be cancelled; a client that gives up leaves the build holding a permit for up to about 90 s more, which queues the next caller                                                                                                                        | A     | `ai:.../upstream/client.py:404-407`, `ledger.py:5-8`; A5 8 (thread keeps its permit)                                                                                        | c, d             |
| C21 | Admission refuses at saturation instead of queueing: read executor 8, work executor 6, ledger wait 30 s; clients back off (0.5 s first) and retry                                                                                                                             | A     | `docs/dcp-api-usage.md`, "Concurrency"; `website:src/lib/search/datasetsFetch.ts:1-62`                                                                                      | c                |
| C22 | Data Commons sends no compression and no validators; every request costs 0.5 to 1 s regardless of size; a federation hop sits on the critical path                                                                                                                            | U     | K-02, K-03                                                                                                                                                                  | all              |
| C23 | Explorer documents expire every 300 s although they change only with the graph generation; six documents per page                                                                                                                                                             | C     | `doors/schema.py:36-39`; `useExplorerData.tsx:41-45`                                                                                                                        | f                |
| C24 | Website share of a search registers definitions sequentially per part, and a snapshot share mints and pins per part                                                                                                                                                           | C     | `website:src/lib/search/registerDefinitions.ts:23-27`, `website:src/lib/search/searchShare.ts:11-23` (A12 4.3)                                                                                      | share            |

Checked and **not** a cause: JSON serialisation of Search responses costs 1.3 ms p50, 4 ms p90, 26 ms max to dump and 0.3 to 1.8 ms to gzip at level 1 [M, `perf/serialise.txt`]; Graph's large documents are encoded once per build (`FrozenJSON`); the coverage snapshot is taken once per request (0 to 1 ms in every recording); the 389 KB resolve schema is not on any hot path (only `GET /json-schema`, `max-age=300`); the gateway's per-call Postgres admission is one statement [E: a few ms].

## 4. Opportunities, ranked

Gain sizes: large means it moves a p50 or p95 of a hot journey by a second or more, or a tail by ten seconds; medium is 0.3 to 1 s or a tail by several seconds; small is under 0.3 s. Ranks within each group are by expected gain times confidence over cost.

### 4.1 Gains available without changing the contract

**O1. Bound and hedge every graph read.** Give DC v2 reads (detect, arcs, observation probes, node reads) a per-read budget near their p99 (2 to 3 s, not 30 s), send one hedge after about 0.5 s as SDMX `/data` already does, and fail open through the existing degraded-read path (`degraded_reads.py`) so the answer is served and not cached.

- Journeys: a, b, c, f. Gain: large on the tail. The two 30 s fixtures would have answered in about 2 to 5 s; I expect engine p99 to fall from about 21 s towards 8 to 10 s [E].
- Confidence: medium (two fixtures plus the shape of the production p99; frequency of stuck reads not measured).
- Cost and risk: low cost; risk of more `no_data`/degraded answers if the budget is too tight, and more mixer load from hedges (cap as SDMX does with `_HEDGE_SLOTS`).
- Class: architecture. Measure: count of graph reads over 2 s and over 25 s per day from the `resolve` log line's per-step timings; p99 of `shape_probe` and `recall`.
- Invariants: a cut read already keeps the answer out of every cache (A3a 7), so I-33 holds for stored answers.

**O2. Make the Search caches shared and durable.** Back the extraction store and exclusion-read store with Postgres or GCS (a `FileExtractionStore` exists, `extraction_store.py:101`), and put L1/L2 and the LLM memo behind a shared store keyed exactly as today. Drop the UTC day from the L1 key where the query has no relative date (the day exists for "last year" and similar).

- Journeys: a (about half of website searches repeat a wording: example chips, permalinks, shares), e (Studio re-asks), refresh. Gain: large for repeats, from 2.7 s engine p50 to about 0.1 to 0.2 s (K-12, fixtures 1 to 4 ms) on every instance, not just the one that answered first.
- Confidence: medium-high on the per-hit gain; hit rate unknown.
- Cost: medium (a store adapter; key builders already canonical). Risk: stale answers across a release, already handled by the generation stamp in the key.
- Class: architecture (Postgres, no new infrastructure) or infrastructure (Redis, O17). Measure: L1/L2/extraction hit rate per instance today from the `response_cache_layer1`/`layer2` steps in `timing_ms`; after the change, the same across instances.

**O3. Start the Gemini quantity read before recall on the Gemini binder** as the Jev path does (`start_quantity_read`), and start the stated-words read beside bind where its inputs are known.

- Journeys: a. Gain: medium, one Gemini minimal call (about 0.3 to 0.8 s) off each part's critical path per pass [E].
- Confidence: medium. Cost: low; the request equality check (`_read_stated_quantity` takes the early answer only when the request is equal) already exists. Risk: wasted calls when denominators change the request.
- Class: architecture. Measure: `shape_quantity`/`shape_rank` and `bind` step times per part.

**O4. Run the extra passes speculatively and in parallel.** Start the UN gap-fill and default-after-others passes beside the first pass when their plan is decidable early, and take the result the existing rules choose. Keep the rules; change only when work starts.

- Journeys: a, the no-result tail (engine p99 36 s). Gain: medium to large on no-data answers [E].
- Confidence: low (no data on how often passes run). Cost: medium; more upstream load. Invariants: I-55 (superseded series) and the precedence rules decide the answer and stay unchanged; answers must be byte-identical, which the eval gate can check.
- Class: architecture. Measure: log which passes ran and their `un_ms` (the `_log_gap_fill` line exists).

**O5. Warm everything a request can wait on before the instance takes traffic, and stop request-path waits.** Build the skills index, Graph schema, usage documents and UN terms inside lifespan (or behind a startup probe), not after serving starts; answer `include_skills` without waiting (send `skills_index_unavailable` at once on a cold index).

- Journeys: g, a (MCP), f. Gain: medium for the requests that land on a new instance: removes waits up to 22.5 s (skills) and 20 s or more (schema).
- Confidence: high on mechanism, low on frequency. Cost: low; longer startup, which Cloud Run hides if a startup probe is set. Class: architecture. Measure: count of `skills_index.ready` waits over 100 ms and 503 `schema_building` answers.

**O6. One graph client and one read cache per process,** shared by Search, Datasets and Graph, generation-keyed as today, with request-level single flight.

- Journeys: c, d, f, and Search to Datasets handoffs. Gain: medium on a cold `get_data` after a search (member and label reads already made by Search) [E: 0.3 to 1.5 s].
- Confidence: medium. Cost: medium (three clients with different settings). Class: architecture. Measure: `graph_requests` in Datasets `Server-Timing` for a mint that follows a search.

**O7. Pass what Search resolved into the mint.** Datasets re-resolves members from the identity before its head lookup (`kinds/spec_id.py:570`). Look up the head first and resolve only on a miss, and seed the mint's SDMX reads from Search's materialise cache when the same plan was read in the same process.

- Journeys: c, d. Gain: small to medium on head hits (removes graph member walks from a 0.02 to 0.10 s path when the enumerator cache is cold) and medium on first builds [E].
- Confidence: medium. Risk: I-12 (members derived from the identity alone) must hold, so a cache hit has to be keyed on the identity and generation, not on Search's state. Class: architecture.

**O8. Take CPU-heavy work off the latency path inside the process.** Move CSV parsing to `pyarrow.csv` (C++, releases the GIL), move gzip of large bodies off the event loop, and make the DC clients async (httpx async) so they stop holding executor threads while waiting.

- Journeys: c, a under load. Gain: medium on contention tails [E]; the eval-gate note shows 6 concurrent heavy requests on 2 cores reaching the 45 s timeout.
- Confidence: medium. Cost: medium to high (all DC clients are sync, K-20). Class: implementation. Measure: the member-pool sweep `docs/dcp-api-usage.md` already specifies (wall and CPU-busy time at 4, 6, 8 workers).

**O9. Remove avoidable waits inside the buffered response.** Export the Langfuse trace after the response with CPU still allocated (or through a batch OTel exporter), not inside `resolve_line` before returning.

- Journeys: a (JSON, MCP surface). Gain: small, up to 1 s per traced request if tracing is on. Confidence: low (enablement unknown). Cost: low. Class: implementation.

**O10. Poll smarter on the server's advice.** Advertise `Retry-After` from the operation's own estimate and progress (rows written against rows estimated) instead of `age/4`, and make every client honour it (data-mcp's 2 s fallback ignores later hints).

- Journeys: c (async), d. Gain: small to medium: removes up to 25% quantisation, at most 8 s per operation. Confidence: high. Cost: low. Class: implementation.

**O11. Sign for longer, reuse longer.** Sign download URLs for the full 5 minutes I-61 allows and reuse them for 4 minutes instead of 1, and keep one shared signing cache per instance.

- Journeys: c, d. Gain: small (one `signBlob` round trip on most clicks) [E]. Confidence: medium. Invariant: I-61 (at most five minutes, no-store) is kept. Class: implementation.

**O12. Compress the SSE stream.** Gzip with a sync flush per event at level 1 (the client is `fetch`, which decodes), or trim the `response` event.

- Journeys: a (website). Gain: small to medium on slow connections: 58 KB p50 to about 10 KB, 410 KB max to 44 KB [M sizes]. Confidence: medium (Cloudflare and the Next gateway must pass `Content-Encoding` through unbuffered; `no-transform` is set today, `app.py:578-580`). Class: implementation.

### 4.2 Gains that need the contract or the consumer-service boundary to change

**O13. One "frame" read that returns data and summary together.** A single resource (or one `POST` with `Prefer: wait=N`) that accepts names or refs, returns the manifest with statistics, labels, description and links inline, and only falls back to an operation for the slow case. Retire the ai repo's second frame store, local hashing and definition store.

- Journeys: d, e, c (SDK). Gain: large for agents: from six to nine serial calls to one or two, about 0.8 to 2 s saved per `get_data` plus the poll quantisation [E]; it also lets Studio's planner skip a turn of tool calls.
- Confidence: medium. Cost: high (contract, ai and SDK rewrite). Class: contract. Measure: spans `upstream.request` per tool call in data-mcp, before and after.
- Invariants: I-43 (figures come from a server summary) is better served; I-16 and I-15 unchanged.

**O14. A cacheable, idempotent GET form of a resolved question.** `GET /search/answers/{query_hash}` (or a canonical permalink) scoped by generation, served `public, max-age` with an ETag, so the edge answers example chips, permalinks and shared searches. Requires the answer for a wording to be the same for every caller, which I-33 already demands.

- Journeys: a, share opens. Gain: large for repeats: about 3 s to under 0.2 s from the edge [E]. Confidence: medium. Cost: medium. Risk: relative dates ("last year") need the day in the key; personalised `carried_entries` from MCP must bypass. Class: contract.

**O15. Long poll and server-side single flight for builds.** `Prefer: wait=N` on the mint and on the operation resource, an `Idempotency-Key` that joins a running build, cancellation on disconnect, and `Retry-After` on every answer. Removes the mint ledger, early-mint settle and "finishes on the fourth call".

- Journeys: c, d, e. Gain: medium: completion seen within milliseconds instead of a poll interval; no duplicate builds holding permits (C20). Confidence: medium. Cost: medium. Class: contract.

**O16. An early event and an agent-sized answer.** Emit an `accepted` event at once and an `interpretation` event when the extraction lands; let callers ask for a compact answer (`fields=`, or a `summary` view) so the MCP server stops downloading 64 KB envelopes to render a 1 KB digest.

- Journeys: a, d, e. Gain: small for wall time, large for perceived latency (first event from 1 to 1.4 s to under 0.3 s) [E]. Confidence: high. Cost: low to medium. Class: contract.

Further, smaller boundary changes: persist definitions on resolve so the website's share flow does not register them one by one (C24); return a direct, short-lived storage or CDN link for agents and SDKs so they skip the Files door hop where the gateway is not in the path (small; I-61 holds if the link is the signed URL); serve the Graph Explorer as one document per generation at an immutable URL (`Cache-Control: immutable`) so the edge holds it (small to medium for page load; low traffic).

### 4.3 Gains that need different infrastructure

**O17. A shared in-memory cache (Memorystore Redis) for L1, L2, part memo, LLM memo and extraction store.** As O2 with lower latency (sub-millisecond) and no Postgres write load. Gain: large for repeats. Cost: new service and network path. Class: infrastructure.

**O18. Minimum instances and CPU allocation.** Keep at least two warm apis instances with CPU always allocated (instance-based billing), and one warm Datasets worker. Removes the cold-start waits (2g), lets warm-up, trace export and task creation run after the response, and removes worker cold start from every async build. Gain: medium. Confidence: medium. Cost: running cost. The infra repo holds the current values.

**O19. Split latency-sensitive Search from CPU-heavy Datasets builds** into separate Cloud Run services from the same image (the worker already shows the pattern), and size Search with 2 vCPU. Gain: medium on tails under mixed load (C8). Cost: medium; the in-process sharing (one resolver, one graph cache) is lost unless O17 replaces it.

**O20. Upstream asks.** Data Commons response compression and validators, removal of the federation hop from the dev mixer (K-02, K-03), and Gemini provisioned throughput or a nearer region. Gain: medium on every DC read if the federation hop is removed [E]. Confidence: low (owned by others).

**O21. Distributed tracing.** OpenTelemetry from the browser gateway through apis to Gemini and DC, exported to Cloud Trace (section 6). Not a gain by itself; it is what makes O1 to O8 measurable.

Changes I considered and do not recommend: serving the faster of the two Gemini samples (it breaks I-33, the same answer on every run, because the samples differ by seed); dropping the second sample (it removes the agreement gate on what is stored, A3a pattern 5, and saves no wall time since the second runs off the critical path); widening the member pool past its measured point without the CPU sweep (K-21, lesson 17 in A16).

## 5. Latency budgets for a target design

The floor is the minimum serial upstream time for each journey: the Gemini calls that must happen in sequence and the DC reads that depend on them, taken from section 1 at their medians. Budgets add the API's own overhead and leave the tail no more than three times the median.

| Journey                                       | Floor (derivation)                                                                                     | Today                                           | Target p50                                                       | Target p95                |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------- | ---------------------------------------------------------------- | ------------------------- | ----- | ----- |
| a. Question, cold, first event                | none needed                                                                                            | 1.0 to 1.4 s (after extraction)                 | 0.3 s                                                            | 0.5 s                     |
| a. Question, cold, interpretation shown       | exclusion read `                                                                                       |                                                 | ` extraction: 1.0 to 1.4 s                                       | 1.0 to 1.4 s              | 1.3 s | 2.5 s |
| a. Question, cold, first definite part        | extraction 1.2 + recall 0.4 + shapes and probe 0.4 + bind 1.2 (quantity read overlapped) = about 3.2 s | engine 2.7 s p50, 6.8 s p90                     | 3.0 s                                                            | 6 s                       |
| a. Question, cold, complete with observations | floor above + SDMX preview 0.6 to 1.5 s                                                                | engine p99 20.9 s, no-result p99 36 s           | 4 s                                                              | 10 s (hard deadline 15 s) |
| a. Question, repeat wording                   | shared cache read                                                                                      | 0.2 s on the same instance, full cost elsewhere | 0.2 s client                                                     | 0.5 s client              |
| b. Refine                                     | graph and SDMX reads of the edited scope, no model                                                     | 0.65 s p50, 2.0 s p90, 8.6 s p99                | 0.6 s                                                            | 2 s                       |
| c. Bytes of a stored version, browser         | edge or one storage GET                                                                                | mint 0.65 s p50 plus two hops [E]               | 0.3 s TTFB (edge 0.1 s)                                          | 1 s                       |
| c. Small build, under 100k rows               | member walk + SDMX in chunks (4.1 s for 44 members) + build                                            | 7.16 s (10 members), 15.11 s (44)               | 5 s                                                              | 15 s                      |
| c. Async build, completion seen               | worker start + build                                                                                   | build + worker cold start + up to 8 s poll      | build + 1 s                                                      | build + 3 s               |
| d. Agent `get_data`, stored head              | one apis call                                                                                          | about 1.5 to 3 s [E]                            | 0.6 s                                                            | 1.5 s                     |
| d. Agent `get_data`, small build              | as c                                                                                                   | 3 to 15 s [E]                                   | 5 s                                                              | 15 s                      |
| e. Studio turn to first card                  | agent model calls (not apis) + tool floor                                                              | 38 s median (eval)                              | apis tools under 20% of the turn; turn target set by the ai team |                           |
| f. Explorer page usable                       | edge read of one document                                                                              | not measured; cold up to 20 s or more           | 1 s                                                              | 2 s                       |
| f. Node read                                  | up to eight DC reads, parallel: about 1 s                                                              | not measured                                    | 0.3 s cached, 1.5 s cold                                         | 3 s                       |
| g. Instance ready                             | imports 3.3 s measured + artefact loads                                                                | not measured                                    | 10 s, all warm-up inside                                         | 20 s                      |
| g. Request on a new instance                  | none beyond the above                                                                                  | waits up to 22.5 s (skills), 20 s (schema)      | no extra wait                                                    | no extra wait             |

A design that meets these needs O1, O2 or O17, O3, O5, O13, O15 and O16 at least. The search floor is set by two dependent Gemini stages; going below about 2.5 s for a cold first answer would need one fewer model stage (for example folding the exclusion read into extraction), which is a behaviour change for the eval gate to judge, not a performance change.

## 6. Measurement plan

**What exists today.**

- `Server-Timing`: platform `total` on every non-SSE, non-public response (`dfo_platform/app.py:655-660`); Datasets adds named phases and counts (`db_transactions`, `sign_blob_calls`, `permit_wait_ms`, `sdmx_requests`, `graph_requests`) per door (`src/datasets_api/timings.py:1-11`, conformance C153).
- Search `diagnostics.timing_ms`: request `total` and `by_step` (`extract`, `exclusion_read`, `coverage`, `response_cache_layer1/2`, `sources`, `resolve_entities`), and per part `timing_ms.by_step` with every phase and sub-step (`recall`, `shape_probe`, `bind`, `materialise`, `answer`, `options`) (`src/search/engine/envelope.py:70-96`, `models/response.py:256`). SSE puts the total in `done.elapsed_ms`.
- Logs: the `resolve` line per request with `trace_id`, `refresh_ms`, `pre_ms`, transport and trace outcome (`core.py:165`, C181); `datasets.timings door=mint` and `datasets.delivery` lines; `un_derive`, gap-fill and default-after-others lines; Graph build lines with time and size; `apis_startup_begin`, `apis_app_built`, `request_received`; website `request` and `gateway.delivery` lines; harness `studio.turn` and `studio.model_call` lines; data-mcp `upstream.request`/`upstream.attempt` spans.
- Langfuse: one `search.resolve` trace per website or MCP resolve when `SEARCH_TRACE_ENABLED` is on (inputs and outputs, not per-call timing); harness turns as traces; nightly eval experiments. OpenTelemetry is used only as Langfuse's exporter (`resolve_trace.py`), not for service tracing.
- PostHog: `ms` and `engineMs` on website Search events only.
- Bench scripts: `scripts/measure_corpus_latency.py` (last run 2026-10-05, laptop, cold), `scripts/bench_datasets.py` (never run in CI, no stored results), `scripts/bench_paired.py`, `measure_writer_rss.py`, `measure_fold_rss.py`.

**What is missing to answer "where does the time go" in production.**

1. Per-upstream-call timing as data: each Gemini call (stage, model, sample, latency, memo hit) and each DC call (endpoint, latency, hedged, timed out), attached to the request's trace id. The `_CALL_TIMING` ContextVar collects some of this (`clients/llm.py`) but it does not reach a queryable store.
2. Trace propagation across hops: a `traceparent` from the browser gateway through apis into data-mcp, harness and back, so one Studio turn shows LLM time against tool time against apis time.
3. A cold-instance flag and instance age on every request log line, and Cloud Run CPU throttling and concurrency metrics joined to latency.
4. Cache metrics: hit and miss counts per layer (L1, L2, extraction store, LLM memo, part memo, graph LRUs, SDMX caches, head) as counters, not only inside `timing_ms`.
5. SSE time to first event and time to `response` event, recorded by the server and by the website.
6. Operation lifecycle timings: submit, dispatch, worker start, claim, build, done, first poll that saw done.
7. Pass and attempt counts per part (how often C4 happens).

**Benchmark protocol for the dev environment.**

1. Fixed sets, committed: 60 raw-text questions sampled to match the production outcome mix (64% definite, 25% no_data, 5% catalogue, A15), 20 parsed MCP-style requests from the `ai` recordings, 10 resubmits, 10 specs at 10k, 100k and 250k rows, the Graph explorer document set and 20 node ids.
2. Client in the same region as dev apis, calling apis directly and again through the website gateway, so the gateway's share is separate.
3. For each Search item: run with `skip_cache` (cold) three times, then three repeats (warm), as JSON and as SSE. Record client time to first byte, to first event, to `response`, to `done`; `timing_ms`; `Server-Timing`.
4. Concurrency sweep at 1, 4, 8 and 16 in flight against one instance (max instances pinned to one), with one 250k mint running in the background in half of the runs, to expose C8.
5. Datasets: `scripts/bench_datasets.py` cold and warm mint, definition GET, snapshot read, 20 concurrent warm GETs, plus the Files door 302 and the storage GET timed separately.
6. Agent: replay 20 `get_data` and 10 `run_steps` calls through the combined MCP server with data-mcp's spans on; count serial calls and time each.
7. Cold start: deploy a tagged revision with no traffic, then time first `/healthz`, first raw-text resolve, first MCP resolve with `include_skills`, and first explorer load.
8. Report p50, p90, p99 per step with the commit and the graph generation, and keep the JSON as a baseline like `baselines/eval-latency.json`, run nightly beside the eval.

**What the unavailable sources would have answered.**

- Cloud Logging (`dfo-apis` and website request logs): the production distribution of every per-step timing, how often a graph read hits 30 s (C1), cold-start frequency and duration, 503 backpressure counts, per-route latency for Datasets, Graph and Presentation, and the gateway's own share.
- Langfuse: per-turn split of Studio time between model calls and tools, Gemini calls per resolve, second-sample cut rates, and LLM latency by stage.
- The infra repo: Cloud Run concurrency, CPU allocation mode, minimum instances for apis and the worker, startup probes, the deployed `GRAPH_NODE_POOL_SIZE` and executor sizes, and whether a shared cache exists that O2 could use.

## 7. Not verified

- No production per-step latency distribution: the per-step numbers come from recorded fixtures (SDK, `ai` evals against a local apis) and committed docs. The fixtures' 30 s graph reads may be dev-environment artefacts; their frequency in production is unknown.
- Whether `SEARCH_TRACE_ENABLED` is on in production (O9), the production binder (`gemini` is the default, `config.py:148`), and the Jev traffic share.
- Cloud Run settings: service concurrency, CPU allocation mode, min and max instances (K-15 says one to five, from a doc), startup probe, the worker's min instances.
- Cold-start time in production: my 3.3 s import figure is offline on 4 cores with a fixture release; production artefact loads were not run.
- IAM `signBlob`, GCS, Postgres and gateway hop latencies: estimates only.
- Studio turn breakdown between model calls and tool calls: inferred from structure; only the 38 s median is measured.
- How often the second attempt, the UN pass and the default-after-others pass run (C4, O4).
- Hit rates of every cache layer, and the share of website searches that a shared cache would answer (A15's `source` counts are an upper-bound proxy).
- The A11 claim that polls after the first carry no `retry_after_ms`: the poll door now computes one (`doors/meta.py:344`), so the claim may describe an older apis; the data-mcp client still falls back to 2 s.
- The documents disagree on the member fetch pool width (16 in `DATASETS_MINT_MEMBER_MAX_CONCURRENCY`, "the current four" in the same doc's last section); I did not resolve which applies to the group fetch.
- Graph routes, Presentation routes and `run_steps` have no timing anywhere I could read.

## 8. Corrections from the infra repo (A17)

- C13: the Datasets worker keeps one warm instance in production (`infra:infra/dfo-prod/apis/env.auto.tfvars:36`). It scales to zero in dev only.
- K-15 confirmed: apis runs one to five instances, 1 vCPU and 4 GiB each, with request-based CPU and startup boost (`infra:infra/stacks/apis/main.tf:364-381`).
- The apis startup probe is the default TCP probe, so a new instance can take traffic before its lazy indexes are built (`infra:infra/modules/cloud-run-service/main.tf:127-143`).
- There is no Redis or Memorystore, no Cloud Trace and no SLO. Cloud Run request logs reach a BigQuery view in production only.
