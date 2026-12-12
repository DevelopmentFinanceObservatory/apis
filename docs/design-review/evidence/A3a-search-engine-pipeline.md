# A3a: Search engine, internal architecture of the main pipeline

Scope: `src/search/engine/*.py` (73 top-level modules, 38,106 lines) and the sub-packages `binders/` (5,596 lines, 17 files), `clients/` (4,867, 9), `entry/` (6,085, 8), `options/` (2,238, 6), `sources/` (1,846, 3), `unit/` (2,524, 9). `region/` (52,167 lines, 82 files) and `retrieval/` (16,333, 22) belong to another agent; I note how my modules depend on them and nothing more. All paths are relative to `/home/user/apis/src/search/engine/` unless they start with `src/` or another root.

Method: module docstrings and function lists for every file in scope; full reads of `core.py` (main flow), `deps.py`, `concurrency.py`, `deadline.py`, `clients/llm.py` (LLM core), `fanout.py` (the streaming fan-out), `entry/raw_text.py` (`handle` and `_read_and_extract`), `extract.py` (`_model_extraction`, `_read_extraction`), `app.py` (`resolve`, `_open_search_deps`), `config.py` (field list and validators), `response_cache_flow.py` and `response_cache_keys.py` (heads and layout). I did not read `same_shape.py`, `spec_build.py`, `assemble.py`, `conjoin.py`, `qualifier_match.py`, `departures.py`, `source_scan.py` or `bind.py` line by line. For those I read docstrings, signatures and AST metrics. An AST walk (script in the scratchpad, not in the repo) gave function lengths, parameter counts, nesting and the import graph. "Verified" below means I read the cited lines. "Inferred" means I derived it from signatures, docstrings or the AST.

## 1. Purpose

Search turns a question (raw text, a pre-parsed request, or a resubmitted spec identity) into one or more grounded `Spec` objects with a deterministic `spec_id`, or a typed refusal (`no_data`, `unsupported`, `candidates`, `declined`, `catalogue`). The engine reads a Data Commons graph, an origin catalogue, a release "code index" and a coverage snapshot, and calls Gemini (and optionally TypeSafe's "Jev" model) for reading and election. The engine is mounted as a FastAPI surface (`app.py:1367 search_surface`) with `POST /api/search/resolve` (JSON or SSE), `/options`, `/stated-scope`, `/catalogue`, `/capabilities`, `/json-schema`, `/healthz` (`app.py:1454-1467`). The HTTP contract belongs to another slice; I touch it only where it shapes the engine.

Headline judgement: the engine is a deterministic rules system wrapped around two to eight small LLM calls. Most of its size is hand-written post-processing of LLM output and of graph facts, with a large vocabulary of warning and refusal codes. It is carefully engineered (single-flight caches, request-scoped cancellation, an eval gate, invariant grids). It is also hard to change, because the pipeline's shape is spread over god-functions with 30 to 56 parameters, ambient `ContextVar` state, and cache keys that must mirror every reader of the query.

## 2. Contract inventory

Out of scope for this slice. The engine-level seams that matter to the contract: `RequestBudget` soft and hard deadlines (`core.py:439-468`), the `degraded_leg` flag that rides in header `DEGRADED_LEG_HEADER` while the body is unchanged (`app.py:608-611`), SSE frames built from typed `Event`s (`events.py`, `app.py:310`), and `x-dfo-trace-id`/`Server-Timing` (README line 70, not re-verified here).

## 3. Concepts and vocabulary (engine-internal)

| Term | Meaning in code | Notes |
|---|---|---|
| door | one of three `ResolveInput.kind` values: `raw_text`, `parsed`, `dataset_resubmit` (`config.py` `SEARCH_RESOLVE_DOORS`) | README says "doors" in some places and "entry path" in others (`QueryEcho.entry_path`, `EntryPath`) |
| leg / part / variable / region | one variable of a query: its resolution (`RegionResult`), its wire form (`Part`). "leg" is the task, "region" the result, "part" the wire shape | three words for one concept; `LegPhase` (`leg_phase.py`) and `RegionResult` (`region/result.py`) |
| phase vs stage vs step | `_PHASES` tuple (`region/pipeline.py:1921`), "stage" in README and `clients/llm.py` `for_stage`, "step" in `StepEvent`/`timing_ms.by_step` | `for_stage` names (`extract`, `bind`, `quantity`, `stated_words`, `exclusion_read`) do not match phase names (`prune_and_rank`, `bind`, `settle`) |
| shape / shape draft / five-tuple | `ShapeDraft` (`shape.py`) is the candidate structural reading of a variable; the "five-tuple" is its identity key (`same_shape.py:124 five_tuple_key`) | README names five slot axes `what, how, where, when, source` |
| binder | strategy object that reads the stated quantity and elects a shape: `GeminiBinder`, `JevBinder`, `FallbackBinder`, `ShadowBinder`, `DirectBinder` wrapper (`binders/__init__.py:25 configured_binder`) | "bind" is also the pipeline phase and the `bind.py` module, which holds the Gemini prompt |
| pool | the Data Commons a candidate comes from: ours (`dfo`/`base`) or `un_system`; `ShapeDraft.pool` | README describes "up to two passes" |
| generation | graph release stamp used as cache key and invalidation (`graph_generation.GenerationProvider`) | |
| scope | at least four senses: `stated_scope.py` (scope the user states in words), `source_scope.py` (datasets a part may answer from), `RequestScope` (`concurrency.py:36`, task ownership and semaphores), `CacheScope` (`response_cache_flow.py:262`), plus `PartScope`/`ScopeIntake` in `search/scope/` | most confusing term in the package |
| departure | a fact about how the answer differs from the request (`departures.py`, `heading/departure_fact`) | see section 12 for naming |

## 4. Internal structure

### 4.1 The pipeline as a sequence of stages (question 1)

Every stage below is one the code actually runs, in order, on a `raw_text` cache miss. Doors `parsed` and `dataset_resubmit` skip the first group (stages 3 to 5) and enter at the fan-out or the promote path.

```
HTTP  app.py:483 resolve()                          ResolveRequest -> (budget, record, deps)        [gen.refresh_if_stale: graph read]
 |   core.py:481 resolve_events()                    builds clients, one coverage snapshot, RequestScope
 |   core.py:733 _resolve_pipeline_events()          binder choice, Studio routing, CacheScope, EntryParams; dispatch on input kind
 v
S1  response cache layer 1   CacheScope.lookup_raw       raw query -> cached ResolveResponse          (no LLM)             response_cache_flow.py:465
S2  entry door               entry/raw_text.py:2597 handle | entry/parsed.py:623 | entry/dataset_resubmit.py:755
S3  exclusion read (LLM, 2 samples)  exclusion_read.py:311   query -> ExclusionRead -> blanked text     Gemini
    speculative extract in parallel  entry/raw_text.py:717 _read_and_extract; cancelled if text blanked
S4  extract (LLM, 2 samples) extract.py:2240 extract    text -> ExtractionResult (variables, entities, dates, operations, qualifiers)   Gemini
      + ~15 deterministic rewriters  extract.py:2199 _read_extraction (relative dates, kind, word order, unit peel, bound, forecast, role grounding, lost words, clamp)
S5  door-side readers        source_scan.py, stated_scope.py, source_scope.py, role_text.py, entry/raw_text.py:1512 _prepare_extraction (329 lines)   (no LLM)
S6  response cache layer 2   CacheScope.lookup_parsed*   extraction + reader signals -> cached response   response_cache_flow.py:488 (no LLM)
S7  entity pre-resolution    fanout.py:1422 _resolve_entities_bounded   names -> graph nodes     EntityResolver + Admission (graph, shared resolvekit)
S8  per-variable fan-out     fanout.py:1134 _run_variables_streaming -> _stream_one_variable (443)  one asyncio task per variable, shared semaphore
      -> region/pipeline.py resolve_variable(229)    [other slice]
        recall            interpret.py (graph.detect_svs, code phrases), indicator resolver on two Data Commons    graph
        _PHASES (region/pipeline.py:1921): resolve_places, check_entities, derive_shapes, prune_and_rank, bind, settle, place_bindings, facet_requests, unit_hold_shape, materialise, outcome
           prune_and_rank: quantity read   quantity_read.py / binders  Gemini or Jev
           bind:           elect shape + bind slots   bind.py:1177 / binders/jev.py                      Gemini or Jev
           materialise:    availability and observations   clients/graph*, clients/sdmx*, materialise   graph + SDMX
           outcome:        build Part inputs   assemble.py, spec_build.py (pure)
        UN pass           second pool, possibly a second run of _PHASES (region/pipeline.py:1168, 1430)
S9  trailing tasks           enrichment.py (slot options, observations, place options)               graph + SDMX, after the response event
S10 combine                  entry/multi.py -> conjoin.py:1009 combine_regions -> same_shape.py:663 collapse_same_shape -> assemble.py / spec_build.py   (pure, one merge preview read)
S11 envelope + events        envelope.py:188 make_response; events.py; core._with_* warnings; CacheScope.observe stores the answer
S12 SSE / JSON               app.py:310 _event_source / app.py:596
```

Stage ownership table (module that owns the stage, input type to output type, external service):

| # | Stage | Owner | Input to output | Calls |
|---|---|---|---|---|
| S1 | L1 cache | `response_cache_flow.CacheScope`, `response_cache.ResponseCache` | `RawTextInput` to `ResolveResponse | None` | none |
| S3 | exclusion read | `exclusion_read.py` | `str` to `ExclusionRead`, `QueryReading` | Gemini x2 samples |
| S4 | extract | `extract.py` | `str` to `ExtractionResult` | Gemini x2 samples |
| S5 | door readers | `entry/raw_text.py` + `source_scan.py`, `stated_scope.py`, `source_scope.py` | `Extraction` to `_ExtractionPrep` (many parallel lists) | none |
| S7 | entities | `fanout._resolve_entities_bounded`, `surface_resolution.py` | entity text to `Resolution` | graph |
| S8 | per variable | `region.pipeline.resolve_variable` (other slice) | frame to `RegionResult` | Gemini/Jev, graph, SDMX |
| S10 | combine | `conjoin.py`, `same_shape.py` | `list[RegionResult]` to `list[Part]` | graph (merge preview), none otherwise |
| S11 | envelope | `envelope.py` | parts to `ResolveResponse` | none |

Is the pipeline explicit? Partly. The per-variable core is explicit: a typed tuple `_PHASES` of 11 functions with signature `(ResolveState) -> RegionResult | None`, run by `_run_phases` (`region/pipeline.py:1656`, loop at 1676). That is a good pattern. Everything around it is implicit:
- The stage order above is not written down as a sequence anywhere. It is the call graph of three ~900 to 2,900 line door modules, `fanout.py`, and `core.py`. README says "six sequential stages: Query -> Extract -> Recall -> Shape -> Bind -> Materialise -> Ground -> Spec" (README line 7), which lists seven arrows and omits the exclusion read, the quantity read, the response caches, entity pre-resolution, the UN second pass, trailing tasks and the same-shape combine. Code and README differ materially. I verified by reading `entry/raw_text.py:717-800` and `region/pipeline.py:1921`.
- `ResolveState` (`region/state.py`, 2,322 lines, other slice) is the mutable bag every phase reads and writes, so the stage inputs and outputs are not typed per stage.
- Three doors build the same fan-out call by hand with different keyword sets (`raw_text.py:2295`, `:2476`, `parsed.py:711`, `:819`, `dataset_entries.py:463`).
- Resubmission has its own parallel pipeline (`region/resubmit*.py`, `region/promote_*.py`, 4,784 lines, other slice) beside `_PHASES` (`phase_*.py` + `pipeline.py`, 19,719 lines).

### 4.2 Trace: a raw-text miss through core

1. `app.py:483 resolve` checks door, length, `skip_cache`; awaits `deps.generation.refresh_if_stale()` (`:539`); builds `pipeline_deps` (14 entries, `:548-563`); builds `RequestBudget` (`core.py:454`: soft = start + 45 s, hard = soft + 2 s; 90 s for a resubmit that reads the whole member set).
2. `core.py:481 resolve_events` (173 lines, 20 params, nesting 7) builds missing clients, acquires the shared resolvekit, takes one coverage snapshot (`:556-557`), opens `scoped_concurrency()` and six context managers (`:561-570`), then wraps the inner generator and attaches coverage timing, stale-catalogue and pair-stale warnings to the response event (`:590-609`). Cleanup closes only clients it built (`:638-648`).
3. `core.py:733 _resolve_pipeline_events` (281 lines, 26 params) resolves the candidate cap, `seam_default` ("pac"), the binder (`:796`), Studio routing (`:799-803`), builds `CacheScope(…)` with 17 keyword arguments (`:808-830`) and `EntryParams` (`:832-847`), then branches three ways and passes about 14 identical dependency arguments to each door (`:862-879`, `:921-939`, `:945-959`).
4. `entry/raw_text.py:2597 handle` calls `_read_and_extract` (`:717`), which starts the exclusion read and a speculative extraction in parallel, awaits the read, keeps the speculative parse if no text was blanked, otherwise cancels it and re-extracts (`:765-790`). That is up to three extraction attempts' worth of LLM spend on a blanked query, with the discarded tokens summed back in (`_discarded_usage`, `:689`).
5. `_prepare_extraction` (`entry/raw_text.py:1512`, 329 lines, 66 branches, only 5 params) turns an `Extraction` into the per-variable lists that feed the fan-out.
6. `_handle_single_variable` (`:2269`) or `_handle_multi_variable` (`:2429`) calls `_run_variables_streaming` (`fanout.py:1134`). Single and multi are two copies of one setup; single skips the same-shape combiner.
7. `fanout._launch_variable_tasks` (`:979`) creates one task per variable; each runs `_stream_one_variable` (`:443`), which builds a `ResolveState` and calls `region.pipeline.resolve_variable`. Events interleave on an `asyncio.Queue`.
8. After all legs land, `entry/multi.py` calls `conjoin.combine_regions`, which collapses same-shape regions (`same_shape.collapse_same_shape`) and builds parts. `CacheScope.observe` (`response_cache_flow.py:716`) stores the response if it is storable.

## 5. Dependencies

### 5.1 State, caches and lifespan artefacts (question 2)

Dependency injection: `SearchDeps` (`deps.py:55`) is a frozen dataclass of 18 fields (graph, resolver, llm, sdmx, generation, documents, 8 optional caches/pools, skills index, catalogue, variable_breadth). It is stored in a `StateSlot` and read by routes via `SearchDepsDep` (`deps.py:134-136`). `app._open_search_deps` (`app.py:871`, 310 lines, 21 params) builds each missing dependency and registers cleanup on an `AsyncExitStack`; injected instances are not closed. The deps are then passed down by hand as keyword arguments through `resolve_events` (20 params), `_resolve_pipeline_events` (26), each `handle` (14 to 15), `_run_variables_streaming` (56), `_launch_variable_tasks` (30) and `_stream_one_variable` (52). The same 8 to 12 clients (`graph, resolver, admission, llm, sdmx, materialise_graph, materialise_sdmx, rate_cache, population_memo, place_options_pool, coverage`) are re-listed at every hop. This is the largest single source of plumbing noise.

Process-wide caches and memos (all in-process; none shared across instances, so each Cloud Run instance warms its own):

| Cache | Class / location | Key | Lifetime / bound | Invalidation |
|---|---|---|---|---|
| Response cache L1 | `ResponseCache` (`response_cache.py:82`), keyed in `response_cache_keys.layer1_key` | normalised query + scope (options, engine fingerprint, UTC day, graph generation, coverage stamp, conversion catalogue revision, binder, seed, routing) | 64 MiB LRU, 2 MiB/entry; TTL from generation provider (known vs unknown generation) | generation change clears (`app.py:823-847 _build_response_cache`, `_register`); key includes day and stamps |
| Response cache L2 | same `ResponseCache`, `layer2_key`, `parsed_key` | effective extraction + `Layer2Signals` (qualifier matches, ties, readings, role contradictions, declared defaults, written phrases) | same | same |
| Part memo | `PartMemo` (`response_cache_memo.py:73`) | whole resubmit payload + options + stamps (`part_memo_key`) | 64 MiB, 8 MiB/entry | generation clear |
| LLM memo | `LLMMemo = ResponseCache` (`clients/llm.py:1066`) | `_memo_key`: model, prompt, schema name + schema digest, full generation config incl. seed and thinking (`clients/llm.py:1091`) | 16 MiB, TTL 3600 s | TTL only; not registered with generation; single-flight with leader/follower leases |
| Extraction store | `MemoryExtractionStore` / `FileExtractionStore` (`extraction_store.py:65, :101`) | query + `EXTRACT_VERSION` + year + sampling identity + `AGREEMENT_SAMPLES` | `memory` default (`SEARCH_EXTRACT_STORE`), only readings the two samples agreed on | version hash of the prompt + schema (`extract.py:605-614`) |
| Exclusion-read store | same store type, `EXCLUSION_READ_VERSION` (`exclusion_read.py:146`) | as above | as above | prompt hash |
| Options response cache | `OptionsResponseCache` (`options/options_response_cache.py:255`) | resolved target after identity validation (`opt_` + sha256) | `options_response_cache_max_entries`; generation lifetime | generation clear |
| Options population memo | `OptionsPopulationMemo` (`options/population_memo.py:89`) | identity shape + slots + role keys + dataset | entries cap; own `ThreadPoolExecutor` (`:58`) | generation clear |
| SDMX role-series cache | `CachingSdmxClient` (`clients/sdmx_cache.py`) | `(variable, facet_id)` + role entities, periods | bounded, single-flight | generation |
| Materialise SDMX cache | `clients/materialise_sdmx_cache.py` | generation-keyed Arrow reads | 64 MiB, 8 MiB/entry | generation |
| Graph client LRUs | `LiveGraphClient` caches sized by `obs_cache_size`, `detect_cache_size`, `arcs_cache_size`, `obs_properties_cache_size` | various | fixed sizes | generation (`_register "search.graph_client"`) |
| Entity resolver / Admission | `EntityResolver`, `Admission` (external packages) | | | generation (`app.py:1076, 1087`) |
| Default place scope memo | `materialise.place_scope` | generation stamp | | generation |
| Conversion catalogue | `unit/conversion_catalogue.py`, `ConversionCatalogueService` | loaded once, swapped with the release | | release swap |
| Rate tables | `RateTableCache` with `for_request()` view | | | per-request snapshot view (`core.py:550`) |
| Studio verdict memo | `studio_router._VerdictMemo` (`:215`) | sha256 of the router document | | in-process |
| Request-scoped memos | `retrieval/bound_values.held_family_memo` (ContextVar), `asked.noting_left_out_once`, `place_scope.waiting_once`, `unit/base_year._years` (WeakKeyDictionary), `sources/mint._TARGET_ROWS` (WeakKeyDictionary on index), `functools.cache` in `source_scope.py:288`, `series_declarations.py:20`, `bind.py:286`, `resolve_trace.py:326`, `interpret.py:62` | | request or index lifetime | context exit or weakref |

So there are at least 14 distinct cache or memo mechanisms, three different key-hash dialects (RFC 8785 via `rfc8785` in `response_cache_keys.py:189`, `options_response_cache.py:223`, `population_memo.py:78`; `json.dumps(sort_keys=True, separators=…)` in `clients/llm.py:1116`, `extraction_store.py:53`, `studio_router.py:78`), and 12 `_register(...)` calls in `app.py` that tie generation refresh to cache clearing. Invalidation is by generation clear or TTL; the LLM memo and extraction store are not cleared on a release change (their keys exclude the graph, which is correct because the LLM calls are on query text and graph-sourced prompt text; the bind prompt does contain graph-derived menus, so its key moves with them).

Ambient `ContextVar` state (13 vars in the engine, 12 outside `region/` plus `region/reading._REFUSALS`): `concurrency._scope`, `degraded_reads._RECORD` and `_SCOPE`, `asked._LEFT_OUT`, `clients/llm._CALL_TIMING` and `_SPENT`, `clients/graph._force_full_facets`, `binders/fallback._RECORD`, `leg_phase._current`, `unit/conversion_catalogue._BOUND`, `retrieval/bound_values._held_family_memo`. Many functions silently depend on a scope bound by `core.resolve_events` (`MissingConcurrencyScope` is the fail-closed guard, `concurrency.py:100-107`). Cache-storability is decided by ambient records: `degraded_reads.py` explains a design in which any read that failed, timed out or was cut anywhere in the request marks the whole response unstorable.

Module-level singletons: Gemini client and detached client (`clients/llm.py:56-57`), loop-local Jev pools and semaphores (`binders/jev_client.py:256`, `clients/loop_local.py`), a one-worker `ThreadPoolExecutor` for tracing (`resolve_trace.py:115`), `_SETTINGS` (`config.py:1116`), `_load_dotenv()` at import (`config.py:60`), and the shared generation provider, resolvekit, release, catalogue and profile caches acquired through `acquire_shared*` functions (ref-counted singletons from external packages).

Lifespan-loaded artefacts (`app.py:871-1180`): Gemini key check (`llm.warm`), graph generation provider, code-index views (`prepare_index_views`) and the sources rows (`_warm_sources`), shared resolvekit entity pack (follows release swaps), materialise SDMX client, SDMX and graph clients, rate-table cache, conversion catalogue (loaded in parallel, awaited), response cache and memos, place-options pool (4 workers), search catalogue service, skills index (first build runs after serving starts), facet profile cache. A missing or rejected Gemini key fails startup (`app.py:1160-1168`). The Jev key is also checked at startup (`_require_jev_key`, `app.py:1295`).

### 5.2 External services and config

Graph (our Data Commons and UN System Data Commons) via `dc_graph`/`origin_catalogue`; SDMX via `dc_sdmx`; Gemini (`google-genai`, httpx transport, `v1beta`); Gemini Decisions API (`binders/gemini_decision.py`, model `gemini-decision-1`); TypeSafe Jev (`binders/jev_client.py`); Mistral (dev-only parser replay, `clients/llm.py:1424-1609`); Langfuse (`resolve_trace.py`, via OTEL and `os.environ`); Cloud Run env (`parser_replay.py:83`). Cross-package imports at engine top level: `code_index`, `origin_catalogue`, `entity_resolution`, `graph_generation`, `materialise`, `series_coverage`, `skills_index`, `dc_graph`, `dc_sdmx`, `dfo_platform`, `statvar_members`, `unit_words`, `dfo_spec_kit`. `core.py` alone imports 15 of them.

### 5.3 Module dependency picture (question 5 and 7)

AST import graph, engine-internal (`search.engine.*`), over all 228 modules in `engine/` including `region` and `retrieval`:

- Module-level (non-`TYPE_CHECKING`) imports form an acyclic graph (Tarjan SCC over module-level imports: no cycle). Cycles exist only through 56 function-level imports of engine modules (concentrated in `retrieval/standard.py` and `retrieval/role_resolve.py`, which import `retrieval.retrieve` types inside ~20 functions, e.g. `retrieval/standard.py:122, :433, :892, :957, :1316, :1385`) and 159 `TYPE_CHECKING` guards. Including those, one strongly connected component holds 84 modules: all of `region/*`, `asked`, `assemble`, `conjoin`, `same_shape`, `exclusion_read`, `source_scan`, `stated_scope`, `enrichment`, `facet_refusals`, `response_cache_*`, `sources.wire`, `options.surface`, `options.resolve`, `binders.{gemini,jev,jev_assemble,election,part_log}`. In plain terms, the "top-level" modules and `region/` are mutually dependent; there is no clean layer.
- Edges between groups (all engine modules): `region`→`region` 481, `region`→top-level 353, top-level→top-level 207, `region`→`retrieval` 183, top-level→`region` 41, `entry`→top-level 75, `binders`→top-level 54. Seventeen top-level modules import from `region` (`app, artifact_checks, asked, assemble, codes, conjoin, core, deps, enrichment, facet_refusals, fanout, frame, quantity, response_cache_flow, response_cache_keys, response_cache_memo, same_shape`).
- Most imported (in-degree, top-level modules): `errors` 69, `config` 60, `shape` 59, `degraded_reads` 39, `bind` 37, `extract` 35, `envelope` 34, `qualifier_match` 33, `departures` 26, `events` 23. Including `region`/`retrieval` importers, `clients.graph` is imported by 73 modules, `retrieval.bound_values` 69, `config` 60, `region.codes` 51.
- Most imports out (top-level modules): `app` 33, `core` 28, `fanout` 21, `spec_build` 20, `response_cache_flow` 20, `same_shape` 18, `conjoin` 14. In `region/`: `phase_place_materialise` 54, `phase_rank_bind` 53, `region.state` 48, `region.pipeline` 47.
- Leaf modules with no engine imports (20): `errors, resolve_trace, named_group, axis, deadline, role_text, spec_id, openapi_examples, interpretation, multilaterals, schema, reading_coverage, heap_weight, entity_text, written_phrase, function_words, leg_phase, skills, extracted_date, extraction_store`. `extracted_date.py` exists only to break an `extract`/`time_bind` import cycle (its docstring says so).
- Cross-module use of underscore-prefixed names: 354 `from search.engine.… import _name` statements in 82 modules (for example `response_cache_flow` imports `deadline._await_bounded` and `envelope._terminal_events`; `extract`, `assemble`, `entity_checks` import `qualifier_match._normalize`; `fanout._run_variables_streaming` and `_FanOutResult` are imported by three doors). The leading underscore carries no information about visibility.

Component groups (question 5). Approximate: I assigned each module by its docstring. Modules in two groups are marked.

| Group | Modules (top-level unless stated) | Lines |
|---|---|---|
| A. Orchestration and lifecycle | `app, core, deps, concurrency, deadline, leg_phase, fanout, entry/*, events, envelope, capabilities, schema, openapi_examples, parser_replay, resolve_trace, studio_router` | ~15,500 |
| B. LLM clients and prompts | `clients/llm, clients/loop_local, extract, exclusion_read, quantity_read, stated_words_read, bind (prompt half), binders/*` | ~17,000 |
| C. Query reading (deterministic NLP over the query) | `qualifier_match, function_words, role_text, time_bind, extracted_date, entity_text, written_phrase, source_spans, source_scan, source_scope, source_code, stated_scope, surface_resolution, entity_checks, named_group, place` | ~7,800 |
| D. Candidate shaping and election | `interpret, interpretation, shape, bind (election half), bind_repair, quantity, axis, frame, reading_coverage, measure_verdict, closest_match, facet_refusals, identity_edit` | ~7,500 |
| E. Answer assembly | `spec_build, assemble, conjoin, same_shape, spec_id, skills, related, multilaterals, series_declarations, sources/*, unit/*` | ~14,000 |
| F. Departures, warnings, errors, codes | `departures, asked, degraded_reads, errors, codes, region/codes` | ~4,300 |
| G. Caching | `response_cache, response_cache_keys, response_cache_flow, response_cache_memo, extraction_store, heap_weight, clients/sdmx_cache, clients/materialise_sdmx_cache, options/options_response_cache, options/population_memo` | ~4,200 |
| H. Graph, SDMX, artefact access | `clients/graph, clients/graph_client, clients/sdmx, clients/materialise_bridge, ground, artifact_checks, enrichment` | ~4,700 |
| I. Options door | `options/*` (3 of 6 files are caches or memos) | 2,238 |
| J. Config | `config` | 1,126 |

Belonging to none or several:
- `bind.py` (1,573) is two things: the Gemini election prompt and schema (`_build_universal_bind_prompt` at `:861`, 195 lines, 46 branches; `_MEASURING_BIND_SYSTEM_PROMPT` at `:474`) and the draft/taxonomy grounding rules (`ground_bind_output`, `grounded_drafts`, `PopulationKind`, `narrows_at`). The grounding half serves all binders (the Jev path imports it). It also sits in the 8-module cycle `bind, clients.llm, extract, frame, parser_replay, quantity, retrieval.bound_values, retrieval.derive` (TYPE_CHECKING-inclusive graph).
- `enrichment.py` (570) streams trailing options and reconciles after collapse, so it belongs to both A and E; it imports `region` heavily.
- `asked.py` (938), `frame.py` (512), `interpretation.py` (82), `departures.py` (1,351), `closest_match.py` (352), `measure_verdict.py` (396), `reading_coverage.py` (134) all describe "what was asked versus what was served". They straddle D, E and F.
- `response_cache_flow.py` (1,048) is cache coordination and also a query-reading module: it recomputes qualifier matches, ties, readings, declared defaults and written phrases (`response_cache_flow.py:144-218 compute_layer2_signals`) so the L2 key sees what the pipeline will read. It imports `qualifier_match`, `bind_repair`, `role_text`, `stated_scope`, `written_phrase`, `region.state`, `region.result`.
- `departures.py` and `facet_refusals.py` import deep into `retrieval` and `region`.
- `unit/` mixes pure text binding (`unit/bind.py`, `lexicon.py`, `refs.py`) with graph-backed catalogue and conversion (`conversion*.py`, `base_year.py`, `price_bases.py`).

Modules whose names do not say what they do:
- `asked.py`: records the requested measure and window and mints "other sources" facts (`PartAsked`), not "asked" in general.
- `frame.py`: "what one part of a question asks, each field with who stated it". Not a frame in any UI sense.
- `interpret.py` (recall stage: graph SV detection and entity resolution) versus `interpretation.py` (the readings of one part) versus `entry/parsed.interpret_parts` (compile a parsed door's parts): one root, three unrelated meanings.
- `axis.py` (classifies constraint properties as where/when), `ground.py` (confirm a graph node exists), `place.py` (expand continents to member countries), `related.py` (related measures from the smallest StatVarGroup), `skills.py` (match a Spec to the skills index), `shape.py` (shape drafts), `quantity.py` versus `quantity_read.py` (match versus LLM read), `enrichment.py` (trailing options), `departures.py` (answer differs from request), `multilaterals.py`, `leg_phase.py`, `named_group.py`.
- `codes.py` (search refusal and warning codes) versus `region/codes.py` (more warning codes) versus `errors.py` (exception types) versus `dfo_platform.codes`.
- `entry/multi.py` (N>=2 combine), `entry/params.py` (shared prologue values).
- `heap_weight.py` (heap size of object graphs for byte-bounded caches): fine name, wrong package depth: it serves `response_cache_memo` and `extraction_store`.

## 6. LLM use (question 3)

Calls per request, from code (inferred from call sites, not measured; no trace was run):

| Call | Where | Model | Samples | When |
|---|---|---|---|---|
| Exclusion read | `exclusion_read.py:311 read_exclusions` via `two_samples` | `engine_model` at thinking `minimal` (`clients/llm.py:250 _STAGE_THINKING_LEVELS`) | 2 (second reseeded) | every raw_text miss; skipped if stored |
| Extraction | `extract.py:2177` via `two_samples` | `engine_model`, default thinking | 2 | every raw_text miss; skipped if the extraction store has it |
| Extraction rerun | `entry/raw_text.py:775-781` | same | 2 | when the exclusion read blanks text, the speculative parse is thrown away |
| Quantity read | `quantity_read.py:121` or Jev `q|` | Gemini minimal, or Jev | 1 | per variable per pass; failure degrades to "names no form" (`quantity_read.py:128-131`) |
| Bind (election and slot binding) | `bind.py:1177` or Jev | Gemini minimal, or Jev | 1 | per variable per pass; sites at `region/phase_rank_bind.py:6466, :6602` |
| Stated-words read | `stated_words_read.py:247` | Gemini minimal | 1 per pass | when coverage readers leave measure words unread |
| House-move decision | `binders/gemini_decision.py` | `gemini-decision-1` (Decisions API) | 0 to 2 | when a `split|P`/`narrow|P` question applies |
| Studio router read | `studio_router.py` | Jev | 1 | when the request sets `studio_routing` |
| Shadow Jev | `binders/shadow.py` | Jev | sampled | under `SEARCH_BINDER=shadow` |

For a one-variable raw_text query with no cache hit this is at least 4 pre-pipeline Gemini calls (2 samples each of exclusion read and extraction), plus quantity and bind (6 minimum), plus optional stated-words and decision calls. With N variables (max 6, parsed max 6 or 32 with source codes) it is `4 + N x (2 to 5)`. A UN second pass can repeat bind and stated-words. A blanked query adds 2 more extraction calls. The second samples are agreement checks, not retries: they gate whether the extraction is stored and whether the response is cached (`response_cache_flow.py:658 _settle_extraction`, `_reading_agreed`). The README does not mention the second sample.

Prompts: five large system prompts live as module-level string constants inside Python modules: `extract.py:463 _EXTRACTION_SYSTEM_PROMPT` (about 140 lines), `exclusion_read.py:124`, `bind.py:322 _UNIVERSAL_BIND_SYSTEM_PROMPT` and `:474 _MEASURING_BIND_SYSTEM_PROMPT` (assembled by `_inserted(...)`), `quantity_read.py:56`, `stated_words_read.py:54`. User prompts are built by code (`bind._build_universal_bind_prompt`, 195 lines; `quantity_read.build_quantity_prompt`). The extraction prompt takes the current year as a parameter (`extract.py:617 _extraction_system`). Prompts are not in separate files and have no registry.

Versioning: only extraction and exclusion read have a version, which is a hash of the prompt text plus the schema (`extract.py:605-614`, `exclusion_read.py:146`) used as the extraction-store key. There is no version on the bind, quantity or stated-words prompts; their LLM-memo key hashes the whole prompt, so any edit changes the key (`clients/llm.py:1091-1119`). Behavioural versioning for the eval gate is the engine build stamp (`config.engine_build`) and the paired eval, not a prompt version. `unit/lexicon.py:15 LEXICON_VERSION = "unit_lexicon_v4"` versions the unit lexicon only.

Structured output: Gemini `response_mime_type=application/json` with a Pydantic `response_schema` (`clients/llm.py:1202-1223`); text is parsed after the fact (`_parse`, `:726`), schema refusal raises `LLMOutputRefused`, transport errors `LLMInfraError`. The bind schema is built per request to bound the menu (`bind_schema(len(shapes))`, `bind.py:1181`).

Retries: none for Gemini by design. `_build_client` passes a one-attempt httpx client to avoid the SDK's retry (`clients/llm.py:139-176`). Jev has one retry for 429/5xx within a per-call ceiling (`binders/jev_client.py:337-354`), a circuit breaker and a fallback to Gemini (`binders/fallback.py`). A failed quantity read is swallowed and noted as a degraded read; a failed extraction or exclusion read fails the request (`entry/raw_text.py:743-745` docstring).

Memoisation: single-flight LLM memo keyed on model+prompt+schema+config (see 5.1). The memo stores the model's raw text plus how long the live call took, so a hit still reports the latency a fresh call would have (`clients/llm.py:924`), which the second-sample settle window reads. Followers wait up to `llm_timeout_s` (30 s).

Cost and latency controls: `llm_timeout_s` 30; `llm_max_concurrency` 32 (a connection-pool cap per event loop, not a semaphore, `clients/llm.py:190`); thinking level `minimal` for four of five stages; temperature 0 for Gemini < 3.5 and omitted for 3.5+ (`:230-244`); seed 1 default; second sample settle bound 1.0 s (`llm_second_sample_settle_s`); `call_ceiling`/`MIN_CALL_S = 0.5` refuses to send a model call with under 0.5 s left (`deadline.py:12-28`); speculative extraction in parallel with the exclusion read; usage dicts summed through `sum_usage` and a `recording_llm_usage` ContextVar (`clients/llm.py:758-826`); `uncached(llm)` and `detached(llm)` wrappers for `skip_cache` and trailing calls. Default model `gemini-3.5-flash-lite` (`config.py:141`).

Doc/code differences: README says `SEARCH_ENGINE_MODEL` defaults to `gemini-flash-lite-latest` (README line 308); `config.py:141` and `clients/llm.py` docstring say `gemini-3.5-flash-lite`. README says the model is used for "extraction and disambiguation prompts"; the code uses it for five stages plus a separate decision model and Jev. README's configuration table lists 52 variables; `SearchSettings` has 102 fields. Four README rows (`SEARCH_CATALOGUE_URI`, `SEARCH_CATALOGUE_RECHECK_SECONDS`, `SEARCH_OBS_PREVIEW_POINTS`, `SEARCH_TRAILING_STALE_YEARS`) are not `SearchSettings` fields; they live in other settings classes (`search/observations.py`, `search/scope_window.py`, catalogue service). Checked by script, `README.md:299-360` versus `config.py`.

## 7. Concurrency and deadlines (question 4)

Async model: one asyncio event loop per worker; the pipeline is `async` with blocking graph calls pushed to threads via `asyncio.to_thread` (`interpret.py:268-275`, `entry/parsed.py:477-478`, `entry/dataset_entries.py:403`, `entry/multi.py:69`) and `submit_with_context` (`dfo_platform.executor`, `unit/conversion_catalogue.py:205-209`). The sync wrapper `core.resolve` (`core.py:1141`) runs `asyncio.run` in a one-worker pool for scripts and tests. Thread pools: `PlaceOptionsPool` (4 workers, `place_options_workers`), `options/population_memo._POPULATION_FLIGHTS`, one-worker trace executor, the conversion-catalogue load pool, plus the default executor behind `to_thread` (the eval-gate workflow comment says a 2-core runner has 6 workers and heavy requests stalled into the 45 s timeout, `.github/workflows/eval-gate.yml` header).

Per-request limits: `RequestScope` (`concurrency.py:36`) holds one `asyncio.Semaphore(max_variable_concurrency=8)` shared by fan-out and resubmit promotes, a `threading.BoundedSemaphore` for worker-thread reads, a second `BoundedSemaphore` for composite continuations (to avoid a leg waiting on its own permit), the set of owned trailing tasks and a one-shot "withheld read" claim. The scope is bound via ContextVar in `scoped_concurrency()` (`:70`) and cancels and awaits leftover tasks on exit. Process-wide bounds exist per integration: `jev_max_concurrency` 64 per loop, `studio_router_max_concurrency` 16, `sdmx_total_concurrency`, `obs_preview_total_concurrency` 32, `node_arc_total_concurrency`, `facet_probe_total_concurrency`, `place_options_workers` 4. 13 concurrency fields in config.

Fan-out: `_run_variables_streaming` (`fanout.py:1134`) launches one task per unique variable (cap 6; 32 for all-source-code parsed parts), each draws a permit, results interleave on a queue. It loops until all legs finish or the soft deadline passes, then drains the queue once, logs unfinished legs by `LegPhase`, cancels the rest and awaits them (`:1313-1386`). Any leg without a result becomes a placeholder `no_data` part with reason `timed_out` (`:1380-1395`). A leg failure raises the first failure after all legs settle (`first_failure`, `:1366-1369`), unless `degrade_on_error` is set, in which case the leg degrades (`_launch_variable_tasks`, `degrade_on_error` param).

Deadlines: `RequestBudget(start_ms, soft, hard)` (`core.py:439`). Soft = 45 s: the fan-out stops waiting and answers with what landed (`timed_out` placeholders). Hard = soft + `finalise_grace_s` (2 s) (or `resubmit_full_read_timeout_s` 90 s + 2 s for a resubmit). The hard value caps the buffered handler with `asyncio.timeout` and `request_deadline` (which bounds every graph and SDMX read, `app.py:603-605`) and the SSE producer. Helpers: `_await_bounded(coro, deadline)` (`deadline.py:31`) wraps `asyncio.wait_for` on an absolute monotonic deadline; `_gather_cancelling_siblings`, `_cancel_trailing_tasks` (two-pass cancel to survive pending cancellation, `deadline.py:82-92`). Inner budgets: `graph_timeout_s` 30, `fail_open_read_budget_s` 2, `nearest_real_budget_s` 3, `un_resolve_timeout_s` 3, `un_first_pass_wait_s` 1.5, `related_measures_timeout_s` 1, `llm_timeout_s` 30, `jev_ceiling_s` 2.5, `llm_second_sample_settle_s` 1. 13 time-budget fields. The graph timeout (30 s) and the LLM timeout (30 s) are each individually shorter than the soft deadline but several can chain (exclusion read, then extract, then per-leg quantity, bind), so the soft deadline is the only real bound. Inferred.

Degraded modes and how partial failure reaches the response (all verified by reading the named docs, not every call site):
1. Soft timeout: placeholder `no_data(reason=timed_out)` per unfinished variable; the response `status` can be `mixed` (README example). `DoneEvent.degraded_leg` becomes the `DEGRADED_LEG_HEADER` header for buffered responses (`app.py:608-611`).
2. Lost or cut reads (`degraded_reads.py`): recorded ambiently by `note_degraded_read`, `note_lost_read`, `fail_open_reads` (budgeted, `degraded_reads.py:237`). The answer is served; the response is kept out of every cache. No warning is added for a cut read (docstring says so explicitly), only for lost reads that map to warning codes (`ALTERNATES_UNEVALUATED`, `OBSERVATIONS_PROBE_FAILED`, `UN_SYSTEM_UNAVAILABLE`, listed at `response_cache_keys.py:70-90`).
3. Binder fallback: Jev failure falls back to Gemini, recorded in `Fallbacks`, which keeps the response out of the cache (`core.py` docstring on `binder`; `binders/fallback.py`).
4. Infrastructure errors (`EngineInfraError`, `LLMInfraError`, `GraphInfraError`) propagate to route-level classification as 502/503 (`app.py:246 classify_search_exception`).
5. Trailing enrichment (observations, slot options, place options) is separate: a streamed definite part ships before its observations are read; later reads may change its departures, sent as `late_departures` (`enrichment.py` docstring, `events.LateDepartures`).
6. Warnings: request-level on `diagnostics.warnings`, part-level on each part (README lines 91-93).

Smell: there are four distinct "this is partial" mechanisms (timeout placeholder, degraded flag, fallbacks, warnings) with different visibility, and the response cache's storability test is the union of all of them (`response_cache_keys.is_storable`, `_UNSTORABLE_WARNING_CODES`).

## 8. Patterns worth keeping

1. Explicit phase tuple per variable with a single runner (`region/pipeline.py:1921`, `:1656`). Each phase is a plain function over one state object, timed individually (`phase_timing.book_unbooked_time`) and tracked for the soft-deadline log (`leg_phase.py`). A redesign should keep "ordered, named, individually timed phases" and add typed stage inputs.
2. Request-scoped structured concurrency: `RequestScope` plus `create_owned_task` makes task leaks structurally unlikely; the fail-closed `MissingConcurrencyScope` catches misuse (`concurrency.py:93-129`). `_cancel_trailing_tasks` is careful about cancellation during unwind (`deadline.py:82-92`).
3. One clock for all deadlines: absolute monotonic soft and hard deadlines in one `RequestBudget`, threaded as a float and enforced at every await (`core.py:439-468`; `deadline.py`).
4. Single-flight caches with lease semantics: a leader runs the call, followers wait on the leader's published result, an orphaned flight is cancelled when the last lease is released (`clients/llm.py:838-1015`, `response_cache.py`). The LLM memo stores raw model text, so a hit re-validates through the same parser as a live call.
5. Agreement as the gate on trust: two seeded samples, and only agreeing readings are stored or cached (`clients/llm.py:632 two_samples`, `extraction_store.py`). The second sample runs off the request's critical path via `SecondSamples` (`:496`).
6. Stable content-addressed keys: canonical-JSON SHA-256 with explicit scope (day, generation, coverage stamp, engine fingerprint), separate prefixes `l1_`, `l2_`, `m_`, `opt_`, `llm_`, `extract_` (`response_cache_keys.py:1-14`).
7. Strategy interface for binders with Gemini default, Jev with fallback, and shadow comparison (`binders/base.py`, `binders/__init__.py:25`), routed by a stable query hash so a repeated query keeps its binder (`routes_to_jev`, `:48`). This is a clean A/B and rollout mechanism.
8. Pure assembly modules: `shape.py`, `spec_build.py`, `assemble.py`, `conjoin.py`, `envelope.py`, `spec_id.py`, `skills.py`, `reading_coverage.py` have no `await` and say so in their docstring. I checked `conjoin.py` (0 awaits), and `assemble.py`/`spec_build.py` (no graph or sdmx attribute calls, `grep` in section 4). `same_shape.py` has 3 awaits and a merge-preview read, so its "no LLM" claim holds but it is not pure.
9. Settings validated at import with cross-field invariants (`config.py:763 _validate_bounds`, 17 validators, split by theme), so a bad deploy fails at startup before the port binds.
10. Startup that fails the deploy on a bad Gemini key or missing artefact, so Cloud Run keeps the previous revision (`app.py:1160-1168`, `llm.warm`).
11. Eval gate: paired head-versus-base eval on a corpus of YAML cases with a regression rule, nightly runs, and Langfuse traces per resolve (`.github/workflows/eval-gate.yml`, `src/search/eval/`, `resolve_trace.py`). See section 11.

## 9. Duplication and near-duplication (question 6)

Concrete pairs, with the nature of the overlap. All verified by reading the cited lines unless marked inferred.

| # | Pair | Overlap |
|---|---|---|
| D1 | `entry/raw_text.py:1384 _holds_run` and `qualifier_match.py:865 _holds_run` | Same function, same name, same docstring ("Whether `run` occurs in `words` as consecutive words"). `entry/raw_text.py:266 _holds_words` is the same test on folded strings. |
| D2 | Five "fold the text" functions with different meanings: `extract.py:1493 _folded` (NFKC + casefold), `response_cache_flow.py:240 _folded` (whitespace collapse), `source_scan.py:170 _folded` (tuple of folded words), `departures.py:904 _folded` (merges two `DepartureFact`s; unrelated meaning), `entry/raw_text.py:262 _folded_words` (casefolded `word_tokens`), plus `region/phase_rank_bind.py:5968 _folded_words` and `bind_repair.py:638 _folded_tokens`, `qualifier_match.py:326 _normalize` (strip + casefold), `response_cache_keys.py:91 normalise_query` (NFKC + whitespace, case kept), `unit/bind.py:217 _normalise` (fold marks, dashes, punctuation, casefold). At least eight normalisation dialects. Some are intentional (the cache key must keep case), but nothing says which is canonical for matching. `casefold()` appears 123 times in 23 modules, `unicodedata.normalize` 7 times. `code_index.tokens` (`word_tokens`, `tokenize`) is imported by 13 modules and is the nearest to a shared tokenizer, yet `extract.py` defines its own `_WORD_RE`, `_VETO_WORD_RE`, `_PIECE_RE`, `role_text.py:23 _TOKEN_RE`, `binders/jev_request.py:65 _WORD_RE`, `region/party_aliases.py:36 _WORD_RE` and `unit/bind.py:232 _TOKEN_RE`.
| D3 | "Find a phrase in the query as whole words" is implemented in at least: `extract.py:1566 _occurs_in` with `_phrase_pieces`, `_edge_cuts_a_word`, `_end_of_whole_occurrence`; `extract.py:728 _occurrences`; `source_scan.py:228 _occurrences`; `exclusion_read.py:967 _occurrences`; `entry/raw_text.py:251 _whole_word_ranges`; `bind_repair.py:41 _label_named_in_text` and its negation helpers (`:60-130`); `qualifier_match.py` (1,746 lines: `_all_normalized_text_ranges`, `match_qualifiers`, `match_qualifier_ties`, `match_qualifier_readings`, `qualifier_occurrences`); `region/phase_rank_bind.py:4645 _occurrences`. Negation and exclusion awareness ("not from CRS") is separately implemented in `bind_repair._prefix_negated`/`_cut_at_interjection` (`:60-106`), `exclusion_read.py`, `source_scan.py`, `departures.py` and `entry/raw_text._exclusion_*`. Inferred beyond the cited lines that they could be unified; the cited ones are verified as parallel implementations.
| D4 | Scope readers: `stated_scope.py` (scope a user states in words), `source_scope.py` (datasets a part may answer from, from "source mentions"), `source_scan.py` (sources named in raw text), `source_spans.py` (where extracted variables sit in the query), `source_code.py` (publisher codes), `entry/dataset_resubmit.py:299 _stated_scope`, `:400 _compiled_scope`, `:486 _served_scope`, `region/scope.py`, `region/scope_decision.py`, `search/scope/` (package) and `search/scope_window.py`. Eleven or more places read or compile "scope", with `PartScope`, `ScopeIntake`, `ScopeFacts`, `SourceScope`, `SourceRefusal` as parallel types. |
| D5 | Cache-key builders: `response_cache_keys.py` (layers 1, 2, parsed, part memo, 816 lines), `extraction_store.extraction_key` (`:41-54`), `clients/llm._memo_key` (`:1091`), `options/options_response_cache.py:223`, `options/population_memo.py:66-79`, `studio_router.py:78`, `clients/sdmx_cache.py`, `clients/materialise_sdmx_cache.py`. Two canonicalisation dialects (RFC 8785 vs `json.dumps(sort_keys)`), and each builds its own scope of stamps. A shared "key builder with the standard scope" would remove four of them. |
| D6 | Cache implementations: `ResponseCache` is reused as `LLMMemo` (`clients/llm.py:1066`), but `OptionsResponseCache`, `OptionsPopulationMemo`, `PartMemo`, `CachingSdmxClient`, the materialise SDMX cache, `MemoryExtractionStore` and `FileExtractionStore` each have their own bookkeeping, byte or entry bound and stats. `heap_weight.py` is shared by some. Inferred from class lists. |
| D7 | Orchestration copy: `entry/raw_text._handle_single_variable` (`:2269`) and `_handle_multi_variable` (`:2429`) each build the large `_run_variables_streaming` call; `entry/parsed.py:711, :819` and `entry/dataset_entries.py:463` do again. `fanout._leg_*` helpers (`:820-973`, 17 one-line accessors over `_LegOverrides`) exist to index 20 parallel `per_variable_*` lists. Evidence of a missing per-variable record type. |
| D8 | Two per-variable pipelines: resolve (`region/phase_*.py`, `pipeline.py`) and resubmit (`region/resubmit*.py`, `promote_*.py`) re-derive shape, bindings, places, materialisation and ground with parallel code (`phase_place_materialise`, `promote_places`, `promote_materialise`, `promote_ground`; `candidate_grounding` and `promote_ground`). Other slice; noted because `entry/dataset_resubmit.handle` is 489 lines with 71 branches and exists to drive the second pipeline. |
| D9 | Warning and refusal code vocabularies: `codes.py` (352), `region/codes.py` (229, 50 constants), `errors.py` (298), `dfo_platform.codes.PLATFORM_CODE_CATALOGUE`, plus literal code strings in modules (`"skills_index_unavailable"` at `response_cache_keys.py:~72`). `codes.py` `merge_catalogues` rejects duplicate keys, which suggests collisions did occur. |
| D10 | Binder implementations: `binders/gemini.py`, `binders/jev.py`, both feeding `binders/assembly.py` and `bind.ground_bind_output`; `binders/jev_assemble.py` (1,221 lines) re-implements bind-output assembly as thresholds over Jev probabilities, with `binders/house_policy.py` (579) holding conventions that choose between shapes a phrase leaves open, and `region/phase_rank_bind` holding more (`_move_verdict`, `_judge_move`). The election policy is split across at least four modules. Inferred. |
| D11 | Dev/experiment code in the serving path: `parser_replay.py` (278), `MistralLLM` and `ReplayGeminiLLM` in `clients/llm.py:1287-1609` (about 320 lines), `binders/shadow.py` (360), `studio_router.py` (441), `resolve_trace.py` (405). All are mounted in production and gated by settings (`parser_replay_enabled`, `binder="shadow"`, `studio_router`). About 1,800 lines of non-serving machinery inside the engine package. |

## 10. Complexity hot spots (question 7)

Numbers come from my AST pass over `src/search/engine`. "Branches" counts `if/for/while/try/except/with-bool-op/if-exp/comprehension` nodes; depth counts nested control blocks. Engine-wide (including `region`, `retrieval`): 4,429 functions, 128 over 100 lines, 23 over 200 lines, 43 with 15 or more parameters. In my slice only: 2,087 functions, 50 over 100 lines, 11 over 200, 26 with 15 or more parameters, 9 with 25 or more.

Longest functions in scope:

| Lines | Params | Depth | Branches | Function |
|---|---|---|---|---|
| 489 | 14 | 4 | 71 | `entry/dataset_resubmit.py:755 handle` |
| 390 | 47 | 3 | 44 | `spec_build.py:1443 build_spec` |
| 333 | 52 | 3 | 29 | `fanout.py:443 _stream_one_variable` |
| 329 | 5 | 1 | 66 | `entry/raw_text.py:1512 _prepare_extraction` |
| 310 | 21 | 2 | 25 | `app.py:871 _open_search_deps` |
| 281 | 26 | 5 | 28 | `core.py:733 _resolve_pipeline_events` |
| 275 | 14 | 4 | 20 | `entry/parsed.py:623 handle` |
| 272 | 15 | 3 | 33 | `entry/raw_text.py:2597 handle` |
| 262 | 56 | 4 | 24 | `fanout.py:1134 _run_variables_streaming` |
| 241 | 37 | 2 | 35 | `assemble.py:587 build_no_data_part` |
| 228 | 8 | 3 | 27 | `conjoin.py:706 _status_part` |
| 195 | 10 | 4 | 46 | `bind.py:861 _build_universal_bind_prompt` |

Highest parameter counts in scope: 56 (`fanout._run_variables_streaming`), 52 (`fanout._stream_one_variable`), 47 (`spec_build.build_spec`), 37 (`assemble.build_no_data_part`), 30 (`response_cache_keys.layer2_key`; `fanout._launch_variable_tasks`), 29 (`assemble.build_definite_part`), 26 (`shape.shape_draft_from`; `core._resolve_pipeline_events`), 24 (`response_cache_flow.lookup_parsed`). In `region` (other slice): 38 (`region.pipeline.resolve_variable`). Deepest nesting: 8 (`unit/bind.py:323 _classify`, 79 lines), 7 (`core.resolve_events`), 6 (`enrichment._stream_slot_options`, `clients/llm._fetch_text`). Deepest in the whole engine: 11 (`region/phase_election.py:354 binding_provenance`), 9 (`region/requirements.py:293 judge`).

Largest modules (all engine): `region/phase_rank_bind.py` 8,043 lines (`_phase_bind` is a 268-line function at depth 7; the file is larger than any package outside Search's other modules); `retrieval/bound_values.py` 4,849; `region/phase_place_materialise.py` 3,732. In scope: `extract.py` 2,267; `entry/raw_text.py` 2,868; `same_shape.py` 1,999; `spec_build.py` 1,921; `qualifier_match.py` 1,746; `bind.py` 1,573; `app.py` 1,554; `fanout.py` 1,443; `departures.py` 1,351; `source_scan.py` 1,210. Fifteen top-level modules exceed 1,000 lines (mean 522 across the 73). A 38,000-line flat directory with 73 modules is itself a finding: groups A to J above are not visible in the file system.

Coupling hot spots: `errors` imported by 69 modules; `config` 60; `shape` 59; `clients.graph` 73 (including region); `degraded_reads` 39. Ten modules import 30 or more engine modules (`region.phase_place_materialise` 54, `phase_rank_bind` 53, `region.state` 48, `region.pipeline` 47, `entry/raw_text` 41, `region.phase_answer` 38).

Unusual complexity signals:
- `extract._read_extraction` (`extract.py:2199-2236`) chains about 15 rewriters over the model's output, each defined in the same file (extract.py is 2,267 lines; the LLM call and its schema are about 350 lines of it). The extraction result is effectively a second parser written in Python on top of the LLM parse.
- `response_cache_flow.compute_layer2_signals` (`:144`) reproduces what the pipeline will later read from the query (qualifier matches, ties, readings, role contradictions, defaults, written phrases) so the L2 key is sound. A guard test `test_query_text_and_role_query_reader_counts_are_covered` is named in a comment (`:~104`); it is the only thing that keeps a new reader from being missed in the key.

## 11. Configuration (question 8)

`SearchSettings` (`config.py:117`, `BaseSettings`, `env_prefix="SEARCH_"`, `extra="forbid"`) holds 102 fields and 17 validator methods (`_validate_bounds` and 4 thematic sub-validators, 763+), in 1,126 lines of which about 640 are comments. By category (my classification by name and default; rough):

| Category | Count | Examples |
|---|---|---|
| Caps and tuning thresholds | 29 | `unknown_score_threshold` 0.65, `un_unknown_score_threshold`, `relevance_threshold`, `weak_score_threshold`, `recall_score_floor`, `stated_word_bar`, `detect_k`, `bind_top_k`, `topic_expand_margin`, `max_candidates` 6, `max_variables` 6, `max_entities`, `max_dropped_qualifiers`, `jev_traffic_pct`, `jev_shadow_sample` |
| Cache sizes and byte limits | 19 | `response_cache_max_bytes` 64 MiB, `llm_memo_*`, `options_*_cache_*`, `obs_cache_size`, `arcs_cache_size`, `materialise_sdmx_cache_*` |
| Time budgets | 13 | listed in section 7 |
| Concurrency limits | 13 | `max_variable_concurrency` 8, `jev_max_concurrency` 64, `sdmx_*_concurrency`, `node_arc_*`, `obs_preview_*`, `facet_probe_total_concurrency` |
| Model, binder and feature switches, URLs | 20 | `engine_model`, `binder`, `jev_model`, `studio_router*`, `un_on_first_menu`, `extract_store`, `acronym_canonicalize`, `resolve_target`, `graph_base`, `un_graph_base_url` |
| Secrets and identity | 8 | `gemini_api_key`, `jev_api_key`, `mistral_api_key`, `graph_token`, `query_hmac_key`, `parser_replay_*` |

So roughly 60 of 102 (caps, thresholds, sizes, budgets, concurrency) are tuning constants; about 29 are score or count thresholds that shape answers rather than operations, and 29 more are cache or concurrency sizes. Only about 20 are real deployment switches. Beyond `SearchSettings`: 12 module-level constants in `config.py` (parsed-door caps duplicated in `search.models` as `Field(max_length=…)` literals to avoid an import cycle, `config.py` comments around `SEARCH_MAX_PARTS`), and 76 more numeric UPPER_CASE constants scattered in 40-odd engine modules (88 in total, my AST count of integer or float module constants), for example `resolve_trace.py` (7), `binders/gemini.py` (4), `deadline.MIN_CALL_S`, `extraction_store.AGREEMENT_SAMPLES = 2`, `extract.MAX_OPERATIONS = 8`, `unit/lexicon.LEXICON_VERSION`. A further settings class lives in each of `search/observations.py`, `search/scope_window.py` and `CatalogueSettings` (origin catalogue); `config.py` imports from the first two and re-exports cache sizes from `origin_catalogue.graph`. `config.py` reads `.env` itself at import (`:60 _load_dotenv`); `resolve_trace.py` and `parser_replay.py` read `os.environ` directly (6 sites).

Observations: (a) settings are read at use time through `config.settings()` (262 call sites), and tests replace the whole object (5 `monkeypatch.setattr(…_SETTINGS…)` sites found in `tests/`); (b) cross-field invariants are good practice but make it hard to change one number safely (for example Jev slots must stay below the pool size, `jev_max_concurrency` comment at `config.py:~190`); (c) `SEARCH_SEAM_DEFAULT` (`seam_default`, called "pac" in code at `core.py:788`) is an opaque name for a request-shaping flag that enters the cache key.

## 12. What makes this hard to change, and what protects it (question 9)

Judgement: what makes change risky.
1. The pipeline's shape lives in plumbing, not in types. Adding one request-level input (a new door field, a new reader) means editing the door's `_prepare_extraction`, the `per_variable_*` lists, `_LegOverrides` and its accessors, `_run_variables_streaming` (56 params), `_launch_variable_tasks` (30), `_stream_one_variable` (52), `resolve_variable` (38), the cache key (`layer2_key`, 30 params; `compute_layer2_signals`) and often `RegionResult`/`ResolveState`. There is no per-variable request object. `core._resolve_pipeline_events` repeats 14 dependencies in each of three branches.
2. Cache correctness is coupled to every reader of the query (`response_cache_flow.compute_layer2_signals`, `response_cache_keys`, `DegradedReads.words`, `Fallbacks`, `_UNSTORABLE_WARNING_CODES`). A new heuristic that reads query words and is not added to the L2 key serves stale answers across different queries. The protection is a guard test and an eval profile that turns caches off (`just eval-app`), not structure.
3. Ambient state: 13 ContextVars and request-scoped helpers that fail only at runtime outside a scope. Reading a function does not show which scopes it needs.
4. Three large "rule" bodies without a spec: `extract._read_extraction` (about 15 chained rewriters), `bind_repair` plus `binders/house_policy.py` plus `region/phase_rank_bind.py` (election and default policy across four modules, one of them 8,043 lines), and the departures vocabulary (`departures.py`, `asked.py`, `heading/departure_fact`). Each rule's justification is in docstrings, which are long, dense and written for people who already know the vocabulary. Docstring lines of 500+ characters are common (README paragraphs run to 1,000+ characters).
5. Cross-cutting private-name imports (354 across 82 modules), 56 function-level imports and 159 `TYPE_CHECKING` guards: moving code means chasing underscore names and import cycles.
6. Two parallel per-variable pipelines (resolve and resubmit).
7. LLM behaviour is the main nondeterministic input, yet five prompts are string constants in code modules with no per-prompt version, so a prompt change is a code change that needs the whole eval gate to judge.
8. Naming: the scope, departure, interpretation, frame and asked vocabulary (sections 3 and 5.3) requires reading several modules to separate meanings.
9. Documentation drift: README stage list, default model, and configuration table are out of step with code (section 6). The README's Architecture section is a lossy summary.

What protects it today:
- Paired eval gate: `.github/workflows/eval-gate.yml` runs every eligible case from `corpus/*.yaml` (15 case files, about 650 cases per `deadline.py:15` comment, README says 651) against a head and a base app with the eval profile (no caches, no LLM memo, no extraction store), in 4 shards of 6 to 11 minutes, on a non-draft PR open, or when the `run-eval` label is applied. The case model, 17 check modules and the paired rule are in `src/search/eval/` (23 check files, `gate.py`). Nightly runs write to Langfuse (`eval-nightly.yml`, `sync.py`). Every case calls Gemini.
- Invariant grids in `tests/engine/`: `test_answer_invariants.py` (2,014 lines, invariants I1 to I9, including `i9_latency`), `test_role_grid_search.py`, `test_read_plan_grid.py`, `test_dataset_election_grid.py`, `test_place_set_invariants.py`, `test_un_origin_invariants.py`. PRs run covering arrays (`tests/_covering_array.py`, `tests/engine/_grid_cells.py`), nightly `full-grids.yml` runs the full products and opens an issue on failure.
- Golden tests for the Jev path (`tests/engine/_jev_golden.py`, `test_jev_golden.py`) and role-scope (`test_role_scope_open_golden.py`).
- Volume: `tests/engine/` has 570 files and 318,286 lines for an engine of 135,000 lines (2.4 lines of test per line of code). Doubles and builders (`_fake_sdmx.py`, `_harness.py`, `_builders.py`, `_search_app.py`, `_virtual_clock.py`) make pipeline tests runnable without live services.
- Type checking (`ty` per `python-style`) and the ruff toolchain are in the repo; I did not look at the config.
- Startup validation (`config._validate_bounds`) and cache key stamps (build commit, schema digest) fail or invalidate loudly.

Gaps (inferred): the eval gate needs a live Gemini key and staged graph data, so it cannot run on every push (it runs when a PR is opened or marked ready, or on label). A tuning change to a threshold or prompt is judged by the corpus alone; there is no unit-level spec for extraction or election rules. The test-to-code ratio and many `_`-prefixed test helpers mean the test suite is itself a maintenance load (I did not measure runtime; the plan forbids running tests).

## 13. Problems observed

| ID | Problem | Evidence | Category | Who it hurts | Sev | Confidence |
|---|---|---|---|---|---|---|
| P1 | Per-variable pipeline inputs are carried as 20+ parallel lists and 50-parameter functions; no per-variable request record | `fanout.py:1134` (56 params), `:443` (52), `:979` (30), `_LegOverrides` and 17 `_leg_*` accessors `:779-973`; callers at `entry/raw_text.py:2295, :2476`, `entry/parsed.py:711, :819`, `entry/dataset_entries.py:463` | complexity, evolvability | engine maintainers | high | verified |
| P2 | The same 8 to 12 dependencies are threaded by hand through five levels (`resolve_events` 20 params, `_resolve_pipeline_events` 26, door `handle` 14-15, fan-out, leg) although a `SearchDeps` bundle and a ContextVar scope already exist | `core.py:481, :733, :862-879, :921-959`; `deps.py:55-88`; `entry/raw_text.py:2597-2617` | coupling, complexity | maintainers; test authors | high | verified |
| P3 | Pipeline stages are not an explicit typed sequence; README stage list omits exclusion read, quantity read, both caches, entity pre-resolution, UN pass, trailing tasks, combine | README line 7 vs `entry/raw_text.py:717-800`, `region/pipeline.py:1921`, `core.py:733-1015` | evolvability, docs drift | new engineers, design review | high | verified |
| P4 | Cache correctness depends on re-deriving every query reader in the L2 key; a missing signal serves wrong answers | `response_cache_flow.py:106-218`, `response_cache_keys.py` (`layer2_key` 30 params), `degraded_reads.py` words record; guarded by one named test | coupling, testing cost | correctness | high | verified |
| P5 | Ambient `ContextVar` state (13 vars) governs concurrency, degraded reads, usage, fallbacks, memos; misuse fails only at runtime | `concurrency.py:67`, `degraded_reads.py:107, :237`, `clients/llm.py:102, :765`, `binders/fallback.py:78`, `asked.py:708`, `retrieval/bound_values.py:2931` | coupling, operability | maintainers | medium | verified |
| P6 | Flat package: 73 top-level modules, 15 over 1,000 lines, 17 of them import `region`, and `region` imports 353 top-level edges; no layering; one 84-module SCC once lazy and type imports count | AST pass; 56 function-level imports; 159 `TYPE_CHECKING` | coupling, naming | maintainers | high | verified (AST) |
| P7 | 354 imports of underscore-prefixed names across 82 modules: privacy convention carries no information | AST pass; e.g. `response_cache_flow.py` imports `deadline._await_bounded`, `envelope._terminal_events` | naming, coupling | maintainers | medium | verified |
| P8 | Text matching and normalisation are re-implemented in at least 8 dialects; duplicate `_holds_run`; `_folded` has four meanings; negation handling in five modules | section 9 D1-D3 | duplication | maintainers; correctness across doors | high | verified for cited pairs |
| P9 | "Scope" is read or compiled in 11+ places with parallel types | section 9 D4 | duplication, naming | maintainers | medium | verified (names), inferred (equivalence) |
| P10 | `extract.py` wraps one LLM call in about 1,900 lines of hand rewriters; behaviour of "what the model returned" is not directly testable without the rewriters | `extract.py:2199-2236`, 2,267 lines | complexity | extraction quality work | medium | verified |
| P11 | Prompts are string constants inside Python modules; only two have a version hash; no prompt registry or per-prompt changelog | `extract.py:463`, `exclusion_read.py:124`, `bind.py:322, :474`, `quantity_read.py:56`, `stated_words_read.py:54`; `_extract_version` at `extract.py:605` | evolvability, operability | prompt iteration | medium | verified |
| P12 | LLM cost is higher than README says: 2 samples on exclusion read and extraction; speculative extraction discarded when text is blanked; up to 6 Gemini calls before any retrieval on one query | `clients/llm.py:632`, `entry/raw_text.py:717-800`, `extraction_store.py:32` | performance, cost | cost and latency | medium | inferred from call sites; not measured |
| P13 | No Gemini retry (single attempt by design) and only a 1-retry Jev path; a transient Gemini error fails extraction and therefore the request | `clients/llm.py:139-176`, `entry/raw_text.py` docstring `:743-745` | operability | availability | medium | verified |
| P14 | Four overlapping partial-result mechanisms (timeout placeholder, degraded flag/header, fallbacks, warnings) with different visibility; cut reads are silent by design | `fanout.py:1380-1395`, `degraded_reads.py` docstring, `app.py:608-611` | inconsistency, operability | API clients (cannot tell a cut read from a complete one) | medium | verified |
| P15 | 102 settings, about 60 of them tuning constants; 54 undocumented in README; settings scattered across at least four classes plus 76 module constants; default model in README is wrong | `config.py:117-760`; README lines 299-360 vs script | evolvability, docs drift | operators, maintainers | medium | verified |
| P16 | Dev and experiment machinery in the serving engine (parser replay with a Mistral client, shadow binder, Studio router, Langfuse tracing) about 1,800 lines | `parser_replay.py`, `clients/llm.py:1287-1609`, `binders/shadow.py`, `studio_router.py`, `resolve_trace.py` | complexity | maintainers; attack surface | low-medium | verified (line counts) |
| P17 | Two parallel per-variable pipelines (resolve vs resubmit) duplicate derive/ground/materialise steps | `region/resubmit*.py`, `promote_*.py` vs `phase_*.py`; `entry/dataset_resubmit.py:755` (489 lines, 71 branches) | duplication | maintainers | high | inferred (other slice owns detail) |
| P18 | Mega-modules and functions: `region/phase_rank_bind.py` 8,043 lines; 11 functions over 200 lines in scope; `_phase_bind` is 268 lines at depth 7 | AST pass | complexity | maintainers | high | verified |
| P19 | Warning and refusal codes defined in four places plus string literals | `codes.py`, `region/codes.py`, `errors.py`, `dfo_platform.codes`; `response_cache_keys.py` string `"skills_index_unavailable"` | duplication, inconsistency | API clients, maintainers | low-medium | verified |
| P20 | Blocking graph client driven through `to_thread`; cancelling a `to_thread` await only detaches it and leaves the worker running; thread permits exist to bound this | `deadline.py:33` docstring; `concurrency.py` `thread_permits`; `interpret.py:268-275` | performance, operability | tail latency under load | medium | verified (comment), inferred (impact) |
| P21 | Cache lifetime is per instance and in process; no shared cache; the LLM memo is TTL-only and not tied to generation | `app.py:823-1090`; `clients/llm.py:1066-1082` | performance | multi-instance cold start | low | verified |
| P22 | `core.resolve_events` (173 lines, depth 7) mixes client lifecycle, artefact snapshot, six context managers, event decoration and cleanup in one generator | `core.py:481-654` | complexity | maintainers | medium | verified |
| P23 | Naming: `asked`, `frame`, `interpret`/`interpretation`, `axis`, `ground`, `place`, `related`, `skills`, `enrichment`, `departures`; seam/pac; three words for one variable (leg/region/part) | section 5.3 | naming | newcomers | medium | verified |
| P24 | Documentation drift between README and code on the pipeline, model default, config table, and sub-package list (README omits `binders/`, `entry/`, `sources/`, `unit/` from the engine sub-package list at lines 33-41) | README lines 7-15, 33-41, 299-360 | docs drift | newcomers | medium | verified |

## 14. Not verified

- Actual LLM call counts, token usage and latency per request: I derived them from call sites. No trace, log or Langfuse data was read, and the plan forbids running the service or tests.
- `same_shape.py` (1,999 lines), `spec_build.py` (1,921), `assemble.py`, `conjoin.py`, `qualifier_match.py` (1,746), `departures.py`, `source_scan.py`, `bind.py` internals, `binders/jev_*.py` internals, `options/surface.py`, `sources/mint.py`, `unit/conversion.py`: read docstrings, signatures and metrics only. Duplication claims D3, D4, D9, D10 for these files rest on module docstrings and signatures; they may overlap less than the names suggest.
- `region/` and `retrieval/` internals (other slice): I used only their entry points and import counts. Statements about `ResolveState`, `_PHASES` ordering and the UN second pass come from `region/pipeline.py` lines I read (`:1656-1700`, `:1915-1960`, grep hits), not from a full read.
- Whether all 12 `_register(...)` caches clear on every generation refresh (read `_build_response_cache` and `_build_part_memo`; others I took from the `_register` call list).
- Whether the guard test `test_query_text_and_role_query_reader_counts_are_covered` exists and what it asserts (cited in a comment at `response_cache_flow.py:~104`; I did not open it).
- The number of eval cases (README and `deadline.py` say 651; I did not count the YAML) and the pass rate or flakiness of the gate.
- Whether `ty` and `ruff` rules limit function length or parameter counts (not checked; the 56-parameter function suggests no such rule is enforced).
- Runtime behaviour of the soft deadline across stages (how long a chain of timeouts can run before 45 s); the claim that chained budgets can exceed any single stage's bound is inferred from the settings.
- The git history is a 50-commit shallow clone, so I cannot say how the accretion happened or which functions grew recently.
