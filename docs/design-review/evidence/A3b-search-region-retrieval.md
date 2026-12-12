# A3b: Search engine `region/` and `retrieval/`

Slice: `src/search/engine/region/` (88 files, 57,298 lines) and `src/search/engine/retrieval/` (22 files, 16,333 lines). All paths below are relative to `src/search/engine/` unless they start with `src/`, `packages/` or `tests/`.

Method: module docstrings of all 110 files read (AST dump); public surface and callers by grep; internal import graph by AST walk (eager, lazy and `TYPE_CHECKING` imports separated); function lengths and nesting by AST; main flows read in `region/pipeline.py`, `region/phase_intake.py`, `region/grounding.py`, `retrieval/retrieve.py`, `retrieval/derive.py`, `retrieval/standard.py`, `retrieval/bound_values.py` (docstrings and skeleton, not every line). The big phase modules (`phase_rank_bind`, `phase_election`, `phase_place_materialise`, `phase_answer`) were NOT read line by line. Nothing was run.

## 1. Purpose

**region** is the per-variable resolution engine: given one parsed "part" (a variable phrase plus its entities, date request, qualifiers, source scope), it runs recall, shape derivation, ranking, LLM binding, election, place binding, materialisation, status decision and answer grounding, and returns one `RegionResult` (status `definite`, `candidates`, `no_data` or `unsupported`) (`region/pipeline.py:229`, `region/result.py`). It also has a second entry, `resolve_spec_resubmit`, which rebuilds the same result from a posted identity with no extract, recall or bind (`region/resubmit.py:90`). In plain words it is "resolve one requested measure into a graded answer"; one `RegionResult` is "the region of the response that belongs to one part" (`fanout.py:120-144` uses `_RegionDone` / `regions`).

Name check: the name does not match. It has nothing to do with geography. It collides with the domain meaning of region: `PlaceSetKind = Literal["place","region","group"]` (`region/place_set.py:23`), `entity_resolution.regions`, `place_roles._with_region_residuals`, and the "region" scope axis in `src/search/README.md:199`. `src/search/README.md:37` describes it only as "per-variable resolution" and the status rule; the package docstring (`region/__init__.py:1-12`) says its submodules "handle matching, grounding, observations, candidates, and resubmission", which omits place binding, election and the status rule (about 15k lines). A name like `part_resolution` or `variable_resolver` would be accurate.

**retrieval** is the read layer under region. It is not retrieval in the search sense (no embeddings, no ranking). Recall (the embedding resolve) lives in `interpret.py:357` (`recall`) and `clients/graph.py:689` (`recall_hits`), outside this slice. `retrieval/` starts after recall: it confirms recalled candidates against graph arcs and the release's code index, groups them into shapes (`derive.py`), elects the member family and facets (`bound_values.py`, `facet_election.py`, `statvar_members`), probes observations and coverage (`standard.py`, `role_resolve.py`, `role_scope.py`), and records what the preview reads as a `ReadPlan` (`read_plan.py`) with coverage, headline and download counts derived from it (`coverage.py`, `download.py`). Its docstring says "candidate discovery and materialisation" (`retrieval/__init__.py:1`); "discovery" is not here. The `__init__` docstring is also wrong in two other ways: it lists `shape.py` and `axis.py` as retrieval modules (they are `engine/shape.py`, `engine/axis.py`), and it says only `topics, derive, role_resolve, retrieve, standard` issue graph reads, while `facet_policy.py:55` (`graph.default_facet_policies`) and `bound_values.py:3818` (`node_arcs_batch`) also do.

## 2. Contract inventory

Neither package has HTTP routes. Both are internal. The wire contract they feed is owned by the Search surface (another agent: A3a). The only contract-like artefacts here:

| Artefact | Where | Note |
|---|---|---|
| Warning/refusal codes shared with the wire | `region/codes.py` (229 lines, 48 importers) | leaf module; `OBSERVATIONS_TIMED_OUT`, `RETRIEVAL_SCORE_WEAK`, `ONLY_ALTERNATE_HAS_DATA` and others |
| `equivalent_series.json` + schema | `region/equivalent_series.json:1` (3.7 KB), `.schema.json`, loader `region/equivalent_series.py` | curated twin clusters across vocabularies; already data |
| Env settings read here | `config.settings()` (`SEARCH_FAIL_OPEN_READ_BUDGET_S`, `SEARCH_UN_ON_FIRST_MENU`, trailing/stale years, caps) | documented in `src/search/README.md:325` |

## 3. Concepts and vocabulary

| Term | Meaning in this code | Conflict or synonym |
|---|---|---|
| part / variable / leg | one requested measure; "leg" in `fanout.py`, "variable" in `resolve_variable(variable=...)`, "part" in docs | three names, one thing |
| region | the result for one part | clashes with the geographic region (above) |
| door | an entry path: `parsed`, raw text, `dataset_resubmit` (`resolve_variable(door=...)`, `pipeline.py:~300`) | "door" is also used in `graph_api/doors`, `datasets_api/doors` for route modules (different meaning) |
| pass / pool | `ours` (our Data Commons) and `un_system` (UN System Data Commons) passes; plus a `default_after_others` pass (`pipeline.py:1090`) | |
| shape / ShapeDraft / five-tuple | a group of statistical variables sharing (population type, measured property, stat type, qualifier, denominator); `retrieval/facts.py:28` | three `FiveTuple` types: `retrieval/facts.py:28` (NamedTuple), `statvar_members/types.py:34` (dataclass), `code_index/export.py:1744` (tuple alias); two converters `retrieval/bound_values.py:433` and `options/population.py:106` |
| role-bearing vs standard (subject-only) shape | flow variables with origin/destination roles vs the rest; one dispatch fork `retrieve.py:350` | |
| read plan | `ReadPlan`, `PairPlan`, `BulkPlan` in `retrieval/read_plan.py`: what the preview reads; coverage, headline, download counts derive from it | |
| status rule | pure rule deciding `definite` vs `candidates` vs `no_data` (`region/status_rule.py`) | |
| materialise | used for (a) the `materialise` package, (b) `retrieval.retrieve.materialise`, (c) `region.materialise_step`, (d) the pipeline phase `_phase_materialise` (two copies, below) | one verb, four layers |
| promote | the resubmit path's name for "rebuild an answer from a posted identity" (`promote_*`) | |
| mint | the Datasets API's identity-to-definition operation; Search code says "as the Datasets mint does" about 46 times in these two packages, and "as a fresh request does" 17 times in region | parallel implementation kept in line by comment |

## 4. Internal structure

### 4.1 region: entry points called from the rest of the engine

`grep` of importers outside `region/` (about 20 engine modules):

| Entry | Caller | What |
|---|---|---|
| `resolve_variable` | `fanout.py:37`, call at `fanout.py:597` | one leg of a fresh resolve; fan-out under semaphore and deadline |
| `resolve_spec_resubmit` | `entry/dataset_entries.py:40,379`, `entry/dataset_resubmit.py:153` | identity resubmit |
| `RegionResult`, `any_degraded`, `with_entity_words` | `entry/parsed.py:63`, `entry/multi.py:21`, `response_cache_*.py`, `assemble.py:86` | result type crosses the whole engine |
| `region.codes.*` | `core.py:71`, `asked.py:36`, `assemble.py:26`, `artifact_checks.py:24`, `unit/conversion.py:64` | warning-code constants |
| `place_options.PlaceOptionsPool`, `replayed_place_options` | `core.py:72`, `fanout.py:38`, `entry/*` | trailing place-options events |
| `candidates/resubmit_request/convertibility/refs/un_system` helpers | `options/resolve.py:114-115`, `options/surface.py:51-62` | the `options` surface re-uses region internals |
| `equivalent_series.CLUSTER_BY_MEMBER` | `quantity.py:39` | engine core importing upward from region (layering inversion) |
| `phase_place_materialise.unit_alternatives` | `entry/placeholder_replay.py:47` | an entry module imports a phase module |

The package root exports 40-odd names, many underscore-private (`region/__init__.py:15-80`), and the docstring tells tests to patch `observations.fetch` directly because a root alias "would let a stale patch succeed" (`region/__init__.py:8-10`).

### 4.2 region: main flow (fresh resolve)

1. `fanout.py:597` calls `resolve_variable` (`region/pipeline.py:229-663`, 434 lines, 37 keyword-only parameters, a 150-line docstring).
2. It builds `new_state(...)` (`pipeline.py:~400`) which fills a `ResolveState` of 207 fields (`region/state.py:1012-2322`, 31 methods).
3. `attempt()` (`pipeline.py:470-613`) wraps one resolution: opens about eight context managers (`held_family_memo`, `place_scope.waiting_once`, `recording_degraded_reads`, `scoped_reads`, `unit_held_reads`, `recording_un_blocked_places`, ...), calls `_phase_recall` (`region/phase_intake.py:101`, which calls `interpret.recall`), then `_run_phases` (`pipeline.py:1656`), then `_fill_gap` (`pipeline.py:1337`, the UN pass) and `_default_after_others` (`pipeline.py:1090`, a third pass).
4. `_PHASES` (`pipeline.py:1921`), 11 phases, each `async (ResolveState) -> RegionResult | None`, first non-None result is terminal:
   `resolve_places` -> `check_entities` -> `derive_shapes` (`phase_intake.py:865`, calls `retrieval.derive.derive_shapes` at `phase_intake.py:746`) -> `prune_and_rank` (`phase_rank_bind.py:975`) -> `bind` (`phase_rank_bind.py:6469`, the LLM binder call) -> `settle` (`phase_election.py`) -> `place_bindings` (`phase_place_materialise.py:322`) -> `facet_requests` -> `unit_hold_shape` (`pipeline.py:724`) -> `materialise` (`phase_place_materialise.py:3236`, via `materialise_step.run_materialise` `materialise_step.py:57` -> `retrieval.retrieve.materialise`) -> `outcome` (`phase_answer.py`, status rule, candidates, grounding, Spec).
5. After a terminal result, `_run_phases` post-processes it in one 40-line `dataclasses.replace(...)` with 15 fields (`pipeline.py:1735-1768`), then composite preview, scope choices, noted words.
6. The outermost wrapper (`pipeline.py:~630-663`) runs `attempt` up to twice: once with party words read, and once without when the party reading is withdrawn or fails to bind every party (`PartyReadingWithdrawn`, `binds_each_party` `pipeline.py:665`). Worst case per part: 2 attempts x (our pass + UN pass + default-after-others pass) = up to six pipeline runs for one phrase. The README describes six sequential stages (`src/search/README.md:5-17`), which is the happy path only.

The `ResolveState` is mutable and shared by all phases; there are 367 `state.x = ...`/`state.x.append(...)` sites across 23 modules in region (grep). Forking and rewinding it is done by hand-kept field lists: `_COPIED_FIELDS` (172 names, `phase_rank_bind.py:1240`), `_SHARED_FIELDS` (34, `phase_rank_bind.py:1190`) and `_SHARED_ON_FORK` (20, `state.py:885`). `tests/engine/test_state_fork.py` guards them.

### 4.3 region: the other two ways to produce a result

- **Candidates fan-out** (`candidates.py` 611, `candidate_admission/collapse/grounding/measure_fold/options/unit_election.py`; about 3,970 lines together). Builds the `also_plausible` alternates, grounds each into its own Spec, collapses them.
- **Resubmit / "promote"** (`resubmit.py`, `resubmit_promote.py`, `resubmit_request.py`, `promote_*.py` x13; 4,784 lines). Same pipeline, re-implemented for a posted identity (`resubmit_promote.py:_PROMOTE_PHASES`, `promote_state.py`).

So there are three assemblers of a `RegionResult`: the phases, the candidates path and the promote path, plus the preview/observation machinery under all three.

### 4.4 retrieval: entry points called from the rest of the engine

57 modules import `retrieval.bound_values` (largest fan-in in the slice); callers outside the package: `bind.py:35`, `spec_build.py:32-64`, `same_shape.py:44-58`, `quantity.py:40`, `binders/*.py`, `sources/mint.py:42`, `options/{population,resolve,surface}.py`, `departures.py:52`, `asked.py:39`, `bind_repair.py:33`, `source_code.py:39`, `clients/graph.py:31` (`code_reads`), `unit/conversion.py:65`, `interpret.py:44` (`topics`), `app.py:169`/`:927` (`prepare_index_views`, startup warm-up), `scope_window.py:4`. Retrieval imports region nowhere (0 edges, eager or lazy); region imports retrieval through 162 module edges. That direction is clean.

### 4.5 retrieval: main flow

1. After recall, `phase_intake.py:746` -> `derive.derive_shapes` (`retrieval/derive.py:991-1222`, 232 lines): expand Topic roots (`topics.py`, `origin_catalogue.topic_walk`), read candidate arcs in one batch (`derive.py:315` `graph.node_arcs_batch`, catalogue tables first), probe place availability (`derive.py:497` `observation_facets_batch`), read constraint labels (`derive.py:548`), group into `ShapeDraft`s per five-tuple, role class and membership authority (`_build_group_shape` `derive.py:683`, 281 lines).
2. Election and binding helpers (`bound_values.py`, 4,849 lines) answer "which members does this identity/shape bind", by delegating to `code_index.members.index_family` "the function the mint resolves through" (`bound_values.py:1-20`) or to `statvar_members` for populations the index does not decide.
3. `retrieve.materialise` (`retrieve.py:312-389`) forks on `is_role_bearing(shape)` (`retrieve.py:350`): role-bearing -> `role_resolve.graph_confirm_resolve` (`role_resolve.py:962`, filters members, discovers role scope from the coverage snapshot via `role_scope.discover_role_scope` `role_scope.py:791`, confirms with `graph.node_observation_properties_batch` `role_resolve.py:309`); otherwise `standard.standard_resolve` (`standard.py:1518`, probes via `graph.observation_facets_batch` / `observation_read_groups` `standard.py:1094-1101`, elects the family `_elect_family`, builds `MemberPopulation`).
4. Both return `Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft` (`retrieve.py:312-330`). `read_plan.py` (2,405 lines) then decides what the preview reads (`PairPlan` per pair, `BulkPlan` when the product exceeds the per-pair cap); `coverage.py`, `download.py`, `held_back.py`, `rate_years.py`, `merged_plan.py` derive counts from the plan.
5. Observation fetches themselves are in `region/observations/*` (5,131 lines), not in retrieval, and use `sdmx.subject_observations` / `sdmx.role_series` (`clients/sdmx.py`). So the "read plan" is in retrieval but the read is in region.

### 4.6 What retrieval retrieves from, and how indices are built, loaded, refreshed

Sources (by import counts in retrieval: `materialise` 38, `code_index` 31, `series_coverage` 28, `origin_catalogue` 15, `statvar_members` 8, `dc_graph` 4):
- **Graph (Data Commons)** live reads through the injected `EngineGraphClient` (arcs, labels, observation facets/groups, default facet policies): 8 distinct client methods used in retrieval (`derive.py:315,497,548`, `standard.py:1094,1101`, `role_resolve.py:309`, `facet_policy.py:55`, `bound_values.py:3818`).
- **Code index and measure index** (in-memory tables from the graph release): `code_index.shared.get_index()` / `get_measure_index()` (`packages/dfo-data-tools/src/code_index/shared.py:22,35`) return the views of the release bound to the current context (`graph_release.context.current_views()`).
- **Origin catalogue** (`origin_catalogue.current_catalogue()`), which supplies arc tables and UN tables so some candidates need no live read (`retrieval/facts.py` docstring: `FrozenArcs`).
- **Coverage snapshot** (`series_coverage.CoverageSnapshot`, request-scoped, passed as `coverage`) for role scope and availability.
- **SDMX** only in region's observation reads, and in `role_resolve` through coverage.
- **Embeddings**: none in retrieval. Recall's scores arrive as `sv_scores` (`phase_intake.py:749`).

Lifecycle: indices are built outside the slice by `graph_release` (not read in depth). At service start, `app.py:927` runs `await asyncio.to_thread(prepare_index_views)` inside `bound_served_release(release)`; `prepare_index_views` (`retrieval/bound_values.py:4388`) loads the code and measure index and pre-builds five-tuple, ratio-twin and member views (comment: otherwise about 135 ms on first request). Derived views are memoised per index object with `code_index.shared.per_index` (weakref-finalised, `shared.py:~45-70`), so a swapped release gets fresh views. `release.before_serve(_warm_sources)` and `follow_swaps(...)` (`app.py:~930-940`) handle release swaps. Per-request memo: `held_family_memo()` (`bound_values.py`, opened in `pipeline.py:~490`). Not verified: how a swap interacts with requests in flight; the swap code is in `graph_release`.

## 5. Dependencies

Eager import graph (AST walk, `TYPE_CHECKING` excluded), 110 modules:
- region -> region: 442 eager edges plus 12 lazy ones. region -> retrieval: 162 edges. retrieval -> region: 0.
- No eager cycle. Cycles exist only through function-local imports: one 26-module strongly connected component in region (`state`, `phase_intake`, `phase_rank_bind`, `phase_election`, `grounding`, `alternate_guard`, `requirements`, all `promote_*`, `resubmit*`, ...) and one 9-module component (`candidates`, `candidate_*`, `phase_answer`, `phase_place_materialise`, `phase_shared`). In retrieval: `bound_values <-> derive` and `retrieve <-> role_resolve <-> role_scope <-> standard`. There are 55 function-local imports in the slice (for example `region/grounding.py:1336-1343`).
- Highest fan-in: `retrieval.bound_values` 57, `region.codes` 48, `region.result` 39, `region.state` 33, `retrieval.retrieve` 33, `retrieval.read_plan` 32, `retrieval.facts` 27, `retrieval.elected_dataset` 25.
- Highest fan-out: `phase_place_materialise` 35, `phase_answer` 31, `candidate_collapse` 27, `candidate_grounding` 26, `pipeline` 26, `promote_ground` 24.
- Cross-module use of private names: 272 of 2,990 `from search.engine.* import` names inside the slice start with `_` (for example 27 from `phase_rank_bind`, 21 from `grounding`, 17 from `option_coverage`). Tests import private names 165 times.
- Outside imports from region (counts of import lines): `code_index` 107, `materialise` 97, `series_coverage` 31, `origin_catalogue` 28, `entity_resolution` (9 modules), `dc_sdmx` 18, `dfo_platform` 33.
- Config: `search.engine.config.settings()` (22 import lines in region). Fail-open read budget, UN-on-first-menu flag, trailing stale years.
- Tests: 448 test files (285,204 lines) import `search.engine.region` or `.retrieval` (grep). Most imported modules: `region.state` 142 imports, `region.codes` 94, `retrieval.bound_values` 90, `region.pipeline` 75.

## 6. Patterns worth keeping

1. **Pure, documented decision modules.** `region/status_rule.py` (265 lines) states the rule in numbered prose and takes D(x) and nominations as inputs ("Pure module: the caller reads D", docstring end). `weak_score.py` (20 lines), `flow_governance.py` (21 lines), `admissibility.py`, `seating.py` are similar. This is the best-designed part of the slice and a template for the redesign.
2. **Data-driven curated knowledge where it exists.** `region/equivalent_series.json` + JSON schema + loader with an allowed-keys check (`equivalent_series.py:26`). Party kinds, ODA "official donor" membership, whole-total markers, composites and `default_after_others` come from the release's `code_index` declarations, not from code (`retrieval/whole_reading.py`, `region/whole_totals.py`).
3. **One-way package dependency.** retrieval never imports region (0 edges); eager imports have no cycles.
4. **Phase list as data.** `_PHASES` is an ordered tuple of uniformly typed phases with per-phase timing booked automatically (`pipeline.py:1921`, `phase_timing.py`). Easy to read, instrument and test one phase.
5. **Typed outcome unions** (`Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft`, `retrieve.py:312`; `RegionResult` status literal) rather than exceptions for no-data. Refusals have named reasons.
6. **Startup warm-up and per-release memoisation** (`prepare_index_views`, `per_index`) with the cost documented.
7. **Degraded-read accounting** (`degraded_reads.py` used at `pipeline.py:470-613`): fail-open reads are recorded and keep the response out of the cache (`un_system_unavailable`). A good operability pattern.
8. **Docstrings state the rule and cross-reference the sibling implementation.** Zero modules lack a module docstring. Docstrings are 20% of region lines (11,421 of 57,298) and 24% of retrieval. They are rule specifications, not boilerplate.

## 7. Problems observed

Severity (H/M/L); confidence V = verified in code, I = inferred.

| # | Problem | Evidence | Category | Hurts | Sev | Conf |
|---|---|---|---|---|---|---|
| P1 | **Three parallel assemblers of the same result**: fresh phases, candidates path, resubmit/"promote" path. Docstrings repeatedly say "as a fresh request does" (17 times in region). Same-named duplicate functions: `_over_conversion_period` (`phase_answer.py:291`, `promote_ground.py:297`), `_narrowed_to_period` (`phase_answer.py:392`, `promote_ground.py:326`), `_bound_unit_refusal` (`phase_answer.py:986`, `promote_finalize.py:121`), `_preview_reader` (`phase_answer.py:895`, `promote_finalize.py:92`, bodies identical apart from the state type), `_phase_materialise` (`phase_place_materialise.py:3236`, `promote_materialise.py:219`), `_elected_members` (`coverage_series.py:13`, `promote_reread.py:63`). 4,784 lines in resubmit/promote. | duplication | maintainers; any rule change must be made 2-3 times, drift gives different answers for the same identity | H | V |
| P2 | **Search re-implements the Datasets mint's rules and keeps them aligned by comment.** 46 "Datasets mint" mentions in the slice, for example `retrieval/bound_values.py:2118,4669`, `retrieval/member_facts.py:130`, `retrieval/held_back.py:141`, `region/composite_answer.py:16`; `src/search/observations.py:3`, `scope_window.py:5`. Only one conformance test is cited in code (`tests/conformance/test_absent_reading_call_sites.py`, `options/population.py:98`). Triplicated helper: `_absent_readings` at `options/population.py:93`, `retrieval/read_plan.py:287` and `src/datasets_api/adapter.py:179` (identical body). | duplication, coupling | consumers see different answers from Search and Datasets if rules drift | H | V (duplicate), I (drift risk) |
| P3 | **God state object.** `ResolveState` has 207 fields, 31 methods (`state.py:1012-2322`); 367 mutation sites in 23 modules; fork/rewind via three hand-maintained field lists (`phase_rank_bind.py:1190,1240`, `state.py:885`). Phase order dependencies are implicit (a field is read in a later phase). | complexity, evolvability | anyone adding a field or phase | H | V |
| P4 | **Extremely large modules and functions.** `phase_rank_bind.py` 8,043 lines, 237 top-level definitions, 19 classes; `bound_values.py` 4,849 lines, 197 definitions, fan-in 57; `phase_place_materialise.py` 3,732. 64 functions over 100 lines in region (14 in retrieval); longest: `resolve_variable` 434 lines, `_relaxed_binding_suggestion` 347 (`grounding.py:1318`), `_build_group_shape` 281 (`derive.py:683`), `standard_resolve` 264, `_phase_bind` 268 (`phase_rank_bind.py:6469`). | complexity | review, onboarding, merge conflicts | H | V |
| P5 | **Huge call signatures and docstrings as spec.** `resolve_variable` takes 37 keyword-only parameters (`pipeline.py:229`); its docstring is about 150 lines. `new_state` re-lists about 60 fields (`pipeline.py:~400-465`). Adding a request knob touches `fanout.py`, `resolve_variable`, `new_state`, `ResolveState`, and the `_COPIED_FIELDS` lists. | complexity, evolvability | | M | V |
| P4b | Deep nesting: `phase_election.binding_provenance` nesting 11 in 53 lines (`phase_election.py:354`); `requirements.judge` nesting 9 in 145 lines (`requirements.py:293`); `_phase_bind` 7; `resolve_variable` 6; `state._forked` 7. | complexity | | M | V |
| P6 | **Duplicated dispatch fork** that already exists in `retrieve.materialise`: `grounding.py:1359-1380` calls `graph_confirm_resolve` / `standard_resolve` directly under its own `is_role_bearing` check. It skips the `role_not_resolved` guard and the `RoleEntityUnplaced` -> `role_incompatible` mapping at `retrieve.py:351-373`, so a relaxed-suggestion read can behave differently from the main read. | duplication, inconsistency | | M | V |
| P7 | **Three `FiveTuple` types and two converters.** `retrieval/facts.py:28`, `statvar_members/types.py:34` (documented "field-for-field mirror"), `code_index/export.py:1744`; converters `bound_values.py:433` and `options/population.py:106`. | duplication, naming | | M | V |
| P8 | **Import cycles hidden by function-local imports**: 26-module and 9-module SCCs in region, 4- and 2-module SCCs in retrieval; 55 local imports. Eager graph is acyclic only because of this. | coupling | refactoring risk | M | V |
| P9 | **Layering inversions.** `quantity.py:39` (engine core) imports `region.equivalent_series`; `entry/placeholder_replay.py:47` imports `region.phase_place_materialise.unit_alternatives`; `options/{resolve,surface}.py` import `region.resubmit_request`, `region.convertibility`, `region.un_system`; `region.result` imports `engine.spec_build`, `engine.source_code`, `engine.departures`. Region is both below and above its callers. | coupling | | M | V |
| P10 | **Misnamed and mis-documented packages.** "region" (above); `retrieval/__init__.py:1-6` claims discovery, lists `shape.py`/`axis.py` as members, and names the wrong set of modules issuing graph reads. `region/__init__.py` docstring omits place binding, election, status. `src/search/README.md:5-17` shows six stages; code runs 11 phases, up to three passes, up to two attempts. | naming, docs/code drift | new engineers, the redesign | M | V |
| P11 | **Private API surface by convention.** `region/__init__.py` re-exports underscore names (`_materialise_alt_shapes`, `_build_entity`, `_ground_answer`, ...); 165 test imports of private names; docstring instructs tests to patch `observations.fetch` because a root alias would defeat the patch. | testing cost, evolvability | | M | V |
| P12 | **Observation preview machinery is split across packages.** The read plan is decided in `retrieval/read_plan.py` (2,405 lines), the read executed in `region/observations/fetch.py` (2,303), `bulk_role_series.py` (1,154), `bulk_scope.py`, `bulk_pair_reads.py`; `retrieval/coverage.py`, `download.py` and `held_back.py` derive counts from the plan. A change to plan shape touches both. | coupling | | M | I |
| P13 | **Source- and dataset-flavoured logic sits in the generic pipeline.** Identifiers and prose centre on ODA flows: "bilateral", "multilateral", "official donors", "total ODA", `oecd_read`, `oecd_headline` (`phase_election.py:2504`, `place_roles.py:2098`), UN pool special passes (`pipeline.py:1337`), `sdg_urbanisation` (`alternate_guard.py:101`). Fewer than 30 string literals name a source in code (see section 9), but the concepts (provider reading, whole totals, default-after-others) shape `reading.py` (882), `whole_totals.py` (627), `retrieval/whole_reading.py`, `scope_decision.py` (739), `source_choice.py` (1,022) and parts of `place_roles.py`. | complexity | adding a non-ODA source means touching generic phases | M | I |
| P14 | **Performance exposure from re-running passes.** Up to six pipeline runs per part (see 4.2 step 6) plus per-part LLM binder call(s); each run does graph batches and observation probes. Mitigated by memos (`held_family_memo`, `per_index`), caches and `fail_open_read_budget`. | performance | latency tail | M | I (not measured) |
| P15 | **Broad exception handling**: 19 `except Exception` in the slice (grep); `pipeline.py:~560` catches `Exception`, logs, and converts to `PartyReadingWithdrawn`. Partly deliberate (fail open) but hard to audit. | operability | | L | V |
| P16 | **Same-named private helpers across modules** suggesting copy/paste: `_folded` x4 (`response_cache_flow.py:3`, `extract.py:5`, `departures.py:22`, `source_scan.py:2`), `_content_words` x3 (`quantity.py:5`, `source_spans.py:6`, `phase_rank_bind.py:8`), `_occurrences` x4, `_measure_words` x2 (`fanout.py:9`, `phase_rank_bind.py:19`), `_family_rows` (`bound_values.py:2`, `option_coverage.py:13`), `_hull` (`related.py:3`, `read_plan.py:8`), `_union` (`pipeline.py:7`, `fetch.py:10`). Bodies differ (an AST hash found zero byte-identical functions of 7+ lines), so these are near-duplicates, not clones. | duplication | | L | V (names), I (semantics) |
| P17 | **Dead or doubtful code not found at scale.** No TODO/FIXME markers (grep: 0). 6 `type: ignore` / `ty: ignore`. I did not run a dead-code tool; public names in `region/__init__.py` with no non-test importer were not checked. | dead code | | L | not verified |

## 8. Why region is 57,000 lines

Line classes (AST + token walk, region): code 37,668 (66%), docstrings 11,421 (20%), comments 2,901 (5%), blank 5,308 (9%). Retrieval: code 10,189 (62%), docstrings 3,872, comments 354, blank 1,918. Whole `engine/`: code 87,661 of 134,893.

Size by concern (region, by file groups; lines):

| Concern | Lines | Modules | Domain logic that must exist? |
|---|---|---|---|
| Recall intake, shape ranking, qualifier admission, LLM bind, source choice, party aliases | 11,332 | 14 (of which `phase_rank_bind.py` 8,043) | Yes in kind: ranking, qualifier matching, bind. Size is not: one module holds quantity read, source readings, query qualifiers, house policy, basis moves, menu readings (19 classes) |
| Answer, status rule, candidates, scope decision, composite, withheld, UN notices, trailing, related reads | 8,991 | 18 | Yes (status, candidates, scope). `candidate_*` partly duplicates grounding (P1) |
| Place binding and place sets (role assignment, settle, options, availability) | 8,050 | 9 (`phase_place_materialise` 3,732, `place_roles` 2,255) | Yes. Flow roles and place sets are real domain |
| Election, reading, requirements, unrealisable, alternate guard, whole totals | 6,753 | 8 | Yes, but heavily ODA/flow-specific |
| Driver, state, result, codes, shared terminal results, timing, relaunch | 6,276 | 7 | `state.py` 2,322 and `pipeline.py` 1,953 are accidental complexity (P3, P5) |
| Grounding, option coverage, facets, unit convertibility, unit gate, refs | 5,868 | 6 | Yes (units, facets); 4 of 6 modules over 800 lines |
| Observation previews (per-pair, bulk role series, bulk scope, dispatch) | 5,131 | 9 | Needed, but a second preview path exists for bulk (`bulk_*`, 2,274 lines) |
| Resubmit / promote path | 4,784 | 16 | Largely duplication of the fresh path (P1). My estimate: 60-80% re-expresses fresh-path logic (inferred from docstrings and paired function names, not diffed line by line) |
| Candidates fan-out (counted inside "answer" above) | about 3,970 | 7 | needed once, not three times |

Retrieval by concern: `bound_values.py` 4,849 (election, families, measure partitions, expansion, memo views; grab-bag), `read_plan.py` 2,405, `standard.py` 1,985, `derive.py` 1,222, `role_resolve.py` 1,157, `role_scope.py` 951, `facet_election.py` 586, `coverage.py` 545, `download.py` 512; the other 13 files are 40-390 lines each.

Rough split of region (my judgement, inferred): about 45% domain rules that must exist in some form (rank, bind, elect, place roles, status, units, facets); about 25% duplication across fresh/candidates/promote paths plus per-path preview plumbing; about 20% orchestration, state threading and parameter plumbing; about 10% generic helpers and glue. The docstrings (11k lines) are a specification that currently lives only in code.

## 9. Domain knowledge in code that could be data

Measured, not guessed:
- Module-level collections with 3 or more string elements: 26 in the whole slice, 375 strings in total (`consts` AST walk); 206 of them are two field-name lists (`_COPIED_FIELDS` 172, `_SHARED_FIELDS` 34), which are code metadata, not domain data. The remainder: `_CAUSES` 26 and `_NOT_OFFERED_WHYS` 22 (`scope_decision.py:595,570`, reason vocabularies that match wire values), `_WITHHELD_REASONS`, `_JEV_UNSENT`, `_UNEVALUATED_MESSAGES`, `_SCHEMA_BASE_WORDS = {"person": "people", "area": "land area"}` (`phase_place_materialise.py:3375`), `_TRANSPARENT_NEIGHBOUR_GAPS = {"a","an","the","for","with"}` (`phase_rank_bind.py:3896`), `_RESIDENCE_PROPERTIES = ("sdg_urbanisation","placeOfResidenceClassification")` (`alternate_guard.py:101`), `_COVERAGE_ROLE_FOR_AXIS` (`role_scope.py:89`).
- Non-docstring string literals naming a source or place (`DAC2a`, `CRS`, `IDS`, `oecd`, `un_system`, `UN System`, `SDG`, `ODA`, country names): 25 in region, 1 in retrieval, mostly user-facing warning text about the UN System Data Commons (`phase_intake.py:88-96`, `un_system.py:70-74`, `pipeline.py:224`) and pool ids (`un_system` at `pipeline.py:525`, `seating.py:49`, `phase_rank_bind.py:1919`). `oecd_headline` at `phase_election.py:2504`. Mentions of DAC2a/CRS/ODA in docstrings and comments are far more numerous (region: ODA 156 lines, CRS 97, DAC2a 69, Kenya 62), which signals the rules are written around these examples.
- Regexes: 8 `re.compile` in the slice, small (`rate_head.py:13`, `alternate_guard.py:97-102`, `party_aliases.py:36-41`, `phase_rank_bind.py:3802-3805`).
- Word lists live outside the slice: `function_words.py:56-72` (`AMOUNT_WORDS`, `DATA_WORDS`, `FLOW_VERBS`) imported by `phase_rank_bind.py`.
- Already data: `equivalent_series.json` (3.7 KB), the code index (roles, party kinds, whole markers, composites, `default_after_others`, `absent_reading`), the origin catalogue.

Estimate (inferred): under 1% of the slice (well under 500 lines) is literal tables that could move to data; the bigger knowledge is in rules whose parameters are source concepts: the provider reading (`reading.py`), whole totals (`whole_totals.py`, `whole_reading.py`), scope decision causes and reasons (`scope_decision.py`), measure-basis and conversion rules (`convertibility.py` 1,350, which reads conversion tables, and `candidate_unit_election.py`), residence and denominator meaning (`alternate_guard.py`, `quantity.py`), and the equivalent-series cluster list. A rough 6,000 to 8,000 lines (10-14% of region plus the corresponding retrieval modules) are ODA/flow-specific rule code that a declarative "reading family" model driven by the code index could shrink. This number is my judgement from module docstrings, not a measurement.

## 10. Overlap with the Graph API and `dfo-data-tools`

Verified by grep:
- Search does **not** import `graph_api` (0 hits under `src/search`), and `graph_api` does not import `search`. The two surfaces are siblings over the shared packages.
- Both use `entity_resolution`. Search calls `EntityResolver`, `Admission`, `MembershipPolicy`, `shared_membership_policy`, `entity_resolution.regions.replacing_group_id` (`region/pipeline.py`, `state.py:29`, `phase_intake.py:17-18`, `place_roles.py:38`, `resubmit_request.py:17-19`, `party_aliases.py:16`). `src/search/role_kinds.py` states that an entity's kind is `entity_resolution.kinds.classify`, "the kind resolve and the Graph API's node route serve". So Search does not re-implement entity resolution or kind classification; it wraps it. Search adds place sets (`region/place_set.py`) and role admission on top (`role_kinds.check_role_kinds`, also used by `datasets_api`).
- Both use `code_index` (112 modules in `search/engine`, 31 in retrieval, 107 import lines in region; `graph_api` 15 modules). Search consumes `code_index.members.index_family`, `FamilyQuery`, `get_index` directly. Overlap with `graph_api/code_lookup.py` was not compared in detail.
- `statvar_members`: Search uses `antichain_minimal_ids`, `dominates_constraint_keys` (`retrieval/standard.py:62-63`), `constraints_resolve`, `elect_role_class`, `electing_role_keys` (`retrieval/role_resolve.py:66`) and the `FiveTuple` mirror. Member election for role classes is shared, not forked. But family election by FamilyQuery in `bound_values.py` (`identity_query` `:1838`, `shape_query` `:1974`, `elects_within` `:2153`, `member_family` `:4327`, `mint_sibling_identity` `:1403`) is Search's own layer on the same primitives, with a docstring that it matches the mint.
- `origin_catalogue` and `series_coverage`: consumed (`current_catalogue`, `scoped_reads`, `CoverageSnapshot`); no copy of their functions found by name. `origin_catalogue` is read in region for UN tables (`OriginGraphClient`) so the "UN pass" does not hit the UN deployment for node facts (`src/search/README.md:~20`).
- Function-name comparison (`read_five_tuple`, `read_constraints`, `read_declared_roles`, `read_slot_taxonomy`, `read_name`) with the packages: `materialise/recipes.py:363` has `read_declared_roles(graph, stat_var)` (similar name and purpose to `retrieval/facts.py:238`, different input); `statvar_members/enumerate.py:80` `five_tuple_from_identity` is the nearest peer to `facts.read_five_tuple`. No exact duplicate, but there are at least two parallel readers of five-tuple/constraints from raw arcs (Search's `facts.py`, and `statvar_members`/`materialise`). I did not diff the bodies.
- Datasets API: `src/datasets_api/{kinds/spec_id,doors/definition,doors/observations,doors/mint_inventory}.py` import `search.models`, `search.role_kinds`, `search.scope_window`, `search.observations`. So Datasets depends on Search leaf modules, and Search depends on Datasets only by comment and by the "same rule" convention (P2).
- Not verified: whether `graph_api/doors/resolve.py` and Search's recall/resolve paths duplicate the free-text retry rules (README `graph_api/README.md:51` documents a "the"-stripping retry); Search's equivalent is in `interpret.py`/`surface_resolution.py` which belong to another slice.

## 11. Complexity hot spots (numbers)

Longest functions (lines, nesting depth of control blocks):

| Function | Lines | Nest |
|---|---|---|
| `region/pipeline.py:229 resolve_variable` | 434 | 6 |
| `region/grounding.py:1318 _relaxed_binding_suggestion` | 347 | 5 |
| `retrieval/derive.py:683 _build_group_shape` | 281 | 4 |
| `region/phase_rank_bind.py:6469 _phase_bind` | 268 | 7 |
| `retrieval/standard.py:1518 standard_resolve` | 264 | 3 |
| `region/phase_rank_bind.py:1571 _prune_and_rank` | 242 | 2 |
| `region/observations/fetch.py:1254 _collect_pair_results` | 237 | 3 |
| `retrieval/derive.py:991 derive_shapes` | 232 | 3 |
| `region/phase_answer.py:519 _ground_elected_answer` | 222 | 2 |
| `region/observations/bulk_role_series.py:845 _read_and_assemble` | 218 | 6 |
| `region/candidate_collapse.py:562 _assemble_definite` | 218 | 3 |

Counts: region 1,732 functions, 193 over 50 lines, 64 over 100; retrieval 610 functions, 52 over 50, 14 over 100. Deepest nesting: `phase_election.py:354 binding_provenance` 11; `requirements.py:293 judge` 9.

Largest modules (lines): `phase_rank_bind` 8,043; `bound_values` 4,849; `phase_place_materialise` 3,732; `phase_election` 2,535; `read_plan` 2,405; `state` 2,322; `observations/fetch` 2,303; `place_roles` 2,255; `standard` 1,985; `pipeline` 1,953; `grounding` 1,851; `phase_answer` 1,764. 12 files exceed 1,700 lines. Median file in region is about 400 lines.

## 12. What makes this code hard to change safely

1. **No single place for a rule.** A rule such as "a bound unit must be served for every `StatVar`" exists in at least three call sites (`phase_answer`, `promote_finalize`, `candidate_unit_election`) kept equal by comments (P1). The shared helper `bound_unit_gate.py` (90 lines) shows the right shape, but the surrounding glue is duplicated.
2. **Shared mutable state with implicit phase coupling.** 207 fields, 367 mutation sites, hand-listed copy/share sets. A new field silently defaults to "shared by reference" or "deep-copied" depending on which list it is in; `test_state_fork.py` is the only guard.
3. **Docstring-as-spec.** 11,421 docstring lines describe behaviour in prose that nothing checks. Many docstrings reference `path::function` names of other modules, so renames silently stale them.
4. **Hidden cycles and private imports.** 26-module cycle through local imports; 272 private-name imports; tests import 165 private names and patch module-level attributes by dotted path. Moving a function breaks tests and sibling modules in ways the type checker does not see.
5. **Behavioural parity with Datasets by convention.** Changing a rule in Search needs the matching change in `datasets_api` (46 mentions), checked by one conformance test I found.
6. **Combinatorial paths.** 3 assemblers x (ours, UN, default-after-others) x (party reading on/off) x (role-bearing vs standard) x (bulk vs per-pair preview) x (streamed vs buffered events). The eval gate (`src/search/eval`, corpus) is the main safety net; unit-level isolation is weak because phases need a full `ResolveState`.
7. **God modules.** `phase_rank_bind.py` (8,043 lines) and `bound_values.py` (4,849 lines) are touched by almost every behavioural change; merge conflicts and review cost follow.
8. **Parameter plumbing.** Adding one request-scoped input touches 5+ places (P5).

## 13. Not verified

- Phase modules `phase_rank_bind`, `phase_election`, `phase_place_materialise`, `phase_answer`, `place_roles`, `grounding`, `option_coverage` were skimmed (docstrings, signatures, function lengths), not read line by line. The 60-80% duplication estimate for the resubmit path is inferred from docstrings and paired function names; I did not diff the two paths.
- The estimate of 6-8k ODA/flow-specific lines and the 45/25/20/10 split are judgements, not measurements.
- How `graph_release` builds and swaps the code/measure indexes, and whether requests in flight are safe across a swap, was not read (outside the slice).
- Recall (`interpret.recall`, `clients/graph.py`), the binders (`engine/binders`), `fanout.py` internals and the response caches belong to other slices.
- Whether the Graph API's resolve and node doors duplicate Search's retry and kind rules beyond the `entity_resolution` calls named above was not compared function by function.
- Runtime behaviour: no measurement of how often the second attempt or the UN and default-after-others passes actually run. The six-run worst case is from code reading only.
- Dead-code analysis (unused public names) was not run.
- Test-suite coverage per module was not measured; the figure of 448 files / 285,204 lines counts files that import the packages, not tests that exercise region specifically.
