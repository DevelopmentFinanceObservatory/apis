# A19 Test portability: what the test estate is coupled to

Labels: [M] measured by script, [V] verified by reading, [E] estimate. Script outputs are in `evidence/tests/` (abbreviated `T/` below). Repo state: no tracked file changed; `.venv/bin/python` ran the scripts; no test suite was run. `T/classify.py` parses with `ast` and imports nothing from the project.

## 0. Headline

- [M] 1,433 `test_*.py` files hold 21,369 test functions in 760,333 lines (`T/totals_by_surface.txt`). A further 179 helper, conftest and fixture-module files hold 37,225 lines. The whole of `tests/` plus `packages/*/tests` is 797,558 lines in 1,612 files. A9 counts 779,214 lines, 1,568 files and 20,785 functions (`evidence/A9-mechanical.md:464`); my counts differ by 2.8% in functions and I did not reconcile the rest (section 8).
- [M] By test function: internals 47.1%, public function 36.6%, wire 12.7%, data/golden 2.1%, meta 1.5%. Only 2,148 functions (10.1%, in 248 files) both drive an HTTP client and assert on status, headers or body (`T/portability.py`, column `wire_funcs`).
- [E] New contract over a kept core: about 63% of tests carry over unchanged (range 41 to 83), 32% need an adapter (12 to 54), 5% die. Rewriting one surface's orchestration: Search pipeline kills about 49% of the tests in its scope (4,401 tests, 21% of the estate); Datasets about 44% (2,214 tests, 10% of the estate).
- [M] Classifier agreement with hand reading: 78.6% pooled (44 of 56 files), after one adjustment; 82.5% on the tuned sample and 68.8% on a fresh hold-out (section 2).

## 1. Method and heuristics

Population: every `*.py` under `tests/` and `packages/*/tests/` (1,612). A file is a test file when it has a `test_*` function at module or class level (1,433). Helpers are listed as support.

Surface: by directory (`engine`, `scope`, `render`, `retrieval`, `heading`, `observations`, `models`, `search_catalogue` fold into Search; `eval` is "search-eval"; `ci`, `scripts`, `conformance`, `contract` are "repo-meta"), else by the directory name as a package, else for loose root files by the most imported package (`T/classify.py`, `DIR_ALIAS`).

Signals per file (`T/classified_v3.csv`, columns in brackets):

- Wire [`wire_flag`]: the file mentions `TestClient`, `RunningClient` or `ASGITransport`, or uses a fixture or helper whose body builds one (traced to a fixpoint through helper modules and relative imports, so `make_client` in `tests/datasets_api/_app_factories.py:198-223` and `search_app` in `tests/engine/_search_app.py:68` count), and asserts `.status_code`, `.json()` or `.headers` at least once. `wire_funcs` counts functions that do both.
- Internals [`internals_flag`]: A = imports of `_names` or `_modules` from project packages, plus `module._private` attribute access; B = `monkeypatch.setattr` or `patch` targets inside project packages, excluding ALL_CAPS constants and clock names (knobs); C = `call_count`/`assert_called*`/`caplog` hits. Internals when A >= 2, or B >= 3, or (A+B+C)/tests >= 0.5 with A+B+C >= 3. A file where at least half the functions are wire stays wire unless A >= 6.
- Golden [`golden`]: loads a data file (json, jsonl, parquet, yaml) and the file name or a string names golden, snapshot, vector, expected, recorded, replay or baseline, or loads from `fixtures`/`vectors` in a file of six tests or fewer, or reads `.jsonl`. Subtype from the path: identity vector, wire body (also wire), else internal structure.
- Meta [`meta`]: under `tests/ci`, `tests/conformance`, `tests/contract`, or one of three named infrastructure tests; or three or more tokens for `.github`, `docs/`, `pyproject.toml`, `ast.parse`, `subprocess` with at most two project imports; or no project import at all.
- Precedence: meta, internals, wire (if at least half the functions are wire and the path is not golden-named), golden, wire, public. Public means project imports with none of the above.
- Known error modes [V from section 2]: a tool or script test that uses the app (bench, eval_paired) reads as internals or public; resource tests (peak RSS) read as wire; live smoke tests read as public; constant-patching "knob" tests read as internals in v2 and mostly fixed in v3; tests of a public class that inject doubles still read as internals when they carry call-count asserts; a golden file loaded as an input reads as golden; file-level labels hide mixed files (769 of 1,433 files have at least one private, patch or call-count hit).
- Deep imports (module path of three or more parts, e.g. `search.engine.region.phase_rank_bind`) are recorded (`deep_imports`) but do not by themselves make a test internals. They matter for scenario (b).

## 2. Validation by hand

Files: `T/sample40.csv`, `T/holdout16.csv`, labels in `T/validation_labels.csv`. Sample: 40 files, seed 19, stratified over levels and spread over surfaces; I read the docstring, imports, patches and first tests of each.

- [V] First classifier (v1 count-only rule) agreed 23 of 40 (57.5%). Misses: constant and clock patches counted as internals; private access through `module._Name` missed; plain `client` fixtures treated as wire in a non-ASGI test (`tests/eval/test_apis_auth.py`); golden taking precedence over wire (`tests/presentation_api/test_render_door.py`, `tests/live_refresh/test_live_refresh_chain.py`); promptlab and scripts outside the package list.
- One adjustment made (`classify.py --v3`; v2 snapshot kept as `T/classify_v2_snapshot.py`): knob patches excluded, private attribute access counted, wire beats golden, wire-majority files stay wire, promptlab and scripts treated as project packages, plain `AsyncClient` no longer wire.
- [V] v3 on the same 40: 33 agree (82.5%). This is in-sample, because the adjustments came from those files' errors.
- [V] Fresh hold-out of 16 (seed 7, not seen before tuning): 11 agree (68.8%).
- Pooled 56: 78.6%. Precision by v3 label: wire 12/15 (80%), public 15/17 (88%), internals 6/10 (60%), golden 5/7 (71%), meta 6/7 (86%).
- Typical remaining misses: a wire-flagged file whose main assertion is a memory bound (`tests/datasets_api/test_build_peak_rss.py`) or a stored frame (`tests/presentation_store/test_frame_store_composition.py`); an internals-flagged file that exercises a public class with doubles (`tests/origin_catalogue/test_graph.py`, `tests/assembler/test_accept_card_descriptions.py`, `tests/skills_index/test_shared.py`); a script test (`tests/scripts/test_eval_paired.py`, `tests/datasets_api/test_bench_datasets_script.py`); a recorded-data check labelled meta (`tests/unit_words/test_per_n_units.py`).
- [E] Implication: the internals share is probably overstated by up to 40% of itself (precision 60%), so public function is understated. Section 6 numbers are therefore pessimistic about survival.

## 3. Totals

Tests are functions; levels are v3 labels (`T/totals_by_surface.txt` has files and lines per cell).

| surface or package                             | files |  tests |   lines |  wire | public | internals | golden | meta |
| ---------------------------------------------- | ----: | -----: | ------: | ----: | -----: | --------: | -----: | ---: |
| search                                         |   598 |  8,599 | 337,859 |   377 |  3,392 |     4,773 |     52 |    5 |
| datasets                                       |   245 |  3,660 | 154,578 | 1,373 |    584 |     1,605 |     92 |    6 |
| materialise                                    |    89 |  1,547 |  51,088 |     0 |    658 |       859 |     29 |    1 |
| assembler                                      |    39 |    598 |  22,217 |     0 |    441 |       156 |      1 |    0 |
| graph                                          |    35 |    622 |  18,428 |   348 |    100 |       174 |      0 |    0 |
| dfo_analysis_engine                            |    38 |    584 |  17,031 |     0 |    313 |        75 |    196 |    0 |
| code_index                                     |    34 |    535 |  14,470 |     0 |    287 |       248 |      0 |    0 |
| platform (shared envelope)                     |    53 |    520 |  12,628 |   237 |    173 |       102 |      0 |    8 |
| origin_catalogue                               |    21 |    437 |  11,259 |     0 |    160 |       275 |      2 |    0 |
| presentation_store                             |    13 |    311 |  11,181 |     2 |    117 |       164 |     28 |    0 |
| dc_graph                                       |    26 |    415 |  10,809 |     0 |     57 |       355 |      3 |    0 |
| repo-meta (ci, scripts, conformance, contract) |    31 |    412 |  10,210 |     1 |     16 |       190 |      3 |  202 |
| presentation                                   |    23 |    353 |  10,068 |   292 |     11 |        50 |      0 |    0 |
| search-eval (tests of the eval harness)        |    20 |    337 |   8,526 |     0 |    298 |        32 |      6 |    1 |
| skills                                         |    10 |     97 |   1,740 |    53 |     18 |        26 |      0 |    0 |
| other 18 packages                              |   158 |  2,342 |  68,241 |    36 |  1,196 |       982 |     38 |   90 |
| **total**                                      | 1,433 | 21,369 | 760,333 | 2,719 |  7,821 |    10,066 |    450 |  313 |

Overall split [M]: files wire 14.2, public 51.8, internals 28.9, golden 2.2, meta 2.9 per cent. Tests: 12.7, 36.6, 47.1, 2.1, 1.5. Lines: 13.0, 32.4, 51.6, 1.9, 1.1. The wire column counts whole files labelled wire (2,719 functions); the 2,148 figure in section 0 counts only functions that drive a client and assert on the response, wherever they sit.

Reading the table:

- [M] Search tests are in-process: 4.4% of its functions are in wire files, against 37.5% for Datasets and 82.7% for Presentation. Search tests build the app with fakes (`tests/engine/_search_app.py:68`, `FakeGraph`, `FakeLLM`, `FakeSdmxClient`) and mostly call engine functions.
- [M] Golden files labelled: 26 internal structure, 4 identity vector, 1 wire body (`T/classified_v3.csv`, `golden_type`). Wire-body goldens are rare: the main one is `tests/live_refresh/wire_pairs.json`, but the test that checks it reads as wire.
- [M] The doubles are a second coupling: `FakeGraph` appears in 365 test files (5,544 functions), `FakeSdmxClient` in 292 (4,511), `FakeLLM` in 95 (1,846), `search_app`/`set_search_deps` in 40 (769) (`T/doubles_usage.txt`). They implement internal client interfaces (`search.engine.clients.*`), not the wire.

Twenty largest test files (`T/top20_largest.txt`): all are labelled internals.

| #   | file                                             | lines | tests | level     |
| --- | ------------------------------------------------ | ----: | ----: | --------- |
| 1   | tests/presentation_store/test_frame_store.py     | 6,666 |   160 | internals |
| 2   | tests/engine/test_source_scan.py                 | 6,237 |    69 | internals |
| 3   | tests/dataset_store/test_live.py                 | 5,978 |   106 | internals |
| 4   | tests/code_index/test_export.py                  | 5,201 |   170 | internals |
| 5   | tests/scope/test_provider.py                     | 4,757 |   107 | internals |
| 6   | tests/engine/test_whole_total_bind_e2e.py        | 4,671 |    85 | internals |
| 7   | tests/datasets_api/test_normalise_recipes.py     | 4,607 |    93 | internals |
| 8   | tests/engine/test_dataset_election_grid.py       | 4,194 |    62 | internals |
| 9   | tests/engine/test_candidate_place_roles.py       | 3,571 |    60 | internals |
| 10  | tests/datasets_api/test_analysis_summed_roots.py | 3,488 |    78 | internals |
| 11  | tests/engine/test_qualifier_guard.py             | 3,460 |    54 | internals |
| 12  | tests/engine/test_standard_resolve.py            | 3,427 |    91 | internals |
| 13  | tests/engine/test_role_class_shapes.py           | 3,391 |    89 | internals |
| 14  | tests/assembler/test_accept_card_descriptions.py | 3,245 |    43 | internals |
| 15  | tests/engine/test_aid_dataset_bind_e2e.py        | 3,164 |    61 | internals |
| 16  | tests/engine/test_extract.py                     | 3,161 |   128 | internals |
| 17  | tests/datasets_api/test_refresh_door.py          | 3,114 |    64 | internals |
| 18  | tests/engine/test_admissibility_table.py         | 3,095 |    41 | internals |
| 19  | tests/dc_graph/test_graph_reader.py              | 3,007 |   133 | internals |
| 20  | tests/engine/test_source_code.py                 | 2,996 |    57 | internals |

[V] Two of these are doubtful: `test_accept_card_descriptions.py` (hand-read: public pipeline calls, 3 patches) and `test_whole_total_bind_e2e.py` (named end to end, drives engine entry points). The top 20 are 8.2% of the functions and 10.7% of the lines.

## 4. Conformance clauses

- [M] The three matrices hold 397 clause rows, not 488: Search 198 (ids C1 to C202, gaps in numbering), Datasets 172 (C1 to C192), Presentation 27 (`T/clause_test_links.json`; `docs/conformance-search-api-v1.md`, `-datasets-api-v1.md`, `-presentation-api-v1.md`). Ids repeat across documents (C1 exists in all three), so "C153" alone is ambiguous. A2 counted 250 for Search (`evidence/A2-search-contract.md:326`); I could not reproduce that. I did not find 488 anywhere.
- [M] Test code holds no clause marker, pytest mark or mapping file. `pyproject.toml:424-439` lists six markers, none for clauses. Clause ids appear in about nine distinct places in test code: `tests/render/test_compose_envelope.py:557,789,1418` (C129 to C131), `tests/render/test_render_sentence_plan.py:105` (C89), `tests/engine/test_dataset_resubmit.py:259` (C134), `tests/engine/test_choice_options.py:785` (C138), `tests/engine/test_resubmit_alternative_measure_axis_gap.py:3` (search C184, datasets C157), `tests/datasets_api/test_definition_door.py:333` and two others (C79), `tests/eval/test_gate.py:1` (a C3 that is the eval rule, not a matrix clause) (`T/clause_mentions_raw.txt`). That is about 2% of 397 clauses.
- [M] The tie runs the other way, in the matrices: rows name test files. 67 of 397 rows (17%) name at least one existing test file: Search 58 of 198, Datasets 9 of 172, Presentation 0 of 27. 330 rows (83%) name none. No named path is missing. The Search rows name 98 distinct files (45 internals, 43 public, 9 wire, 1 golden); Datasets 13 (5 wire, 5 internals, 2 public, 1 golden) (`T/clause_test_links_broad.json`).
- [M] Wire level: 5 Search clauses and 0 Datasets clauses are tied only to wire-level files; 12 Search and 7 Datasets rows name at least one. So at most 19 of 397 clauses (5%) have a test that drives HTTP and is tied to the clause by name. The other tied rows rest on in-process tests.
- [V] The docs are dated: Search "last verified" 2026-08-08, Datasets 2026-09-16, Presentation 2026-10-03 (line 3 or 4 of each). Presentation states it "has no versioned external contract text" (`docs/conformance-presentation-api-v1.md:14`).
- [V] The only machine-checked contract shape is the route metadata fixture: `tests/conformance/test_route_metadata.py:1-4` pins every route's surface, method, path, name, operation id and summary. A rewrite regenerates it by one command.

## 5. The eval gate and the other recorded suites

Eval gate (`.github/workflows/eval-gate.yml`):

- [M] A case is a YAML record: `query`, door (`raw_text` 590, `parsed` 71, `dataset_resubmit` 10), optional observation preview, slice (`main` 659, `holdout` 12), `activation`, `why`, `known_failure` (128 cases), `repeat` (9) and an `expect` block (`corpus/README.md:11-48`; counts from `corpus/*.yaml` by `yaml.safe_load`). Total 671 in 15 files, matching the review's figure. `scripts/eval_corpus.py check` reports 645 eligible to gate and 26 ineligible (`T/eval_corpus_check.txt`). `corpus/direction/` adds a separate 40-record harness.
- [V] Expectations are in domain terms: measure family id, bound slots, entity dcids and roles, window, unit, operations, warning codes, refusal reason (`corpus/README.md:49-77`). They do not name JSON paths.
- [V] Assertion level is the HTTP response body. The runner posts to `/api/search/resolve` and reads plain dicts (`src/search/eval/runner.py:1-10,118`); a check "reads named JSON paths from the raw response dict" (`src/search/eval/checks/base.py:1-12`).
- [M] Wire coupling lives in one layer: 64 `read_path` calls with 42 distinct literal field paths (`parts`, `status`, `spec.spec_id`, `binding.state`, `no_data.nearest_real`, `diagnostics.warnings` and so on) and 8 with computed paths, across `src/search/eval/checks/` (23 files, 2,968 lines). A path absent from the app's `GET /api/search/json-schema` scores UNVERIFIABLE, not pass (`checks/base.py:300-316`). The request side builds `ResolveRequest` (`runner.py:118`).
- [V] How it runs: live. Every case calls Gemini (`eval-gate.yml:29`, `GEMINI_API_KEY` at line 300); two trees are served with the deployed graph release and live SDMX reads through the graph service (lines 7-18, 314-327). It runs paired (base against head) on PR open and ready, 4 shards, advisory. The workflow says 6 to 11 minutes per shard (line 24); timeout 45 minutes per shard (line 196). [M] Recent runs in `T/eval_gate_runs.json`: 10 of 30 succeeded, those over 5 minutes took 8.3 to 18.0 minutes wall.
- Nightly (`eval-nightly.yml:1-4`): [V] one sample of every eligible case against the deployed dev service, pushed to Langfuse. [M] 13 successful runs took 10.7 to 14.0 minutes (`T/eval_nightly_runs.json`).
- Cost in money was not measured (section 8).
- [M] The nightly and gate need dev infrastructure and secrets. Nothing in them runs offline.

Invariant grids (`.github/workflows/full-grids.yml:1-12`):

- [V] Offline pytest, not the live eval. `tests/engine/test_answer_invariants.py:1-30` runs 11 invariants (I1 to I11) on cells of a grid; each cell runs the first door and the resubmit door over a fixture world and "compares two things the engine computed". The level is the engine's assembled part, in process, not HTTP.
- [M] The pull request run uses a strength-4 covering array of 1,073 cells (`tests/engine/_grid_cells.py:8`); the nightly runs every cell (`DFO_FULL_GRIDS=1`). I9 is a latency bound against recorded request counts (`tests/fixtures/answer_invariants_requests_c669cc874.json`).
- [V] The invariants are relational statements ("the answer and its unchanged resubmit state the same things") and are portable as ideas. The harness (`_answer_invariants_world.py`, 1,190 lines; `_grid_cells.py`, 3,520 lines) is coupled to engine internals.

Spec-kit identity vectors:

- [M] The pinned spec-kit revision d8ffbc5 holds 138 files in `vectors/identity/`: 137 JSON vectors plus a README, and 50 in `vectors/units/` (uv git checkout `d8ffbc5/vectors`; pin in `pyproject.toml:416`). The review's 138 counts the README.
- [V] Level: definition document in, `spec_id` out, no HTTP. They are run by `tests/engine/test_identity_vectors.py:1-35` and `tests/spec_registry/test_identity_vectors_cross_check.py:1-35`; CI checks the suite out separately (`.github/workflows/ci.yml:225-232`) and calls it "the normative conformance target". Fully portable to any rewrite that keeps identity.

Other recorded or replay suites [M unless marked]:

- `tests/fixtures/llm_responses.json`: 1,631 recorded model responses, 646 KB, each keyed `Schema@fingerprint:sha1(system+prompt)` (`tests/fixtures/keys.py:26-41`). Any change to an extraction or bind prompt or output schema moves the key and the bank misses; `tests/llm_miss_guard.py` fails a passing test that missed. 95 test files use `FakeLLM` (1,846 functions).
- `tests/live_refresh/wire_pairs.json`: recorded request and response pairs of the live-refresh routes, re-recorded by one command and checked by `test_live_refresh_chain.py` (`tests/live_refresh/wire_pairs.py:1-8`). A wire golden with a recorder: the best portability asset in the estate.
- `tests/fixtures/` totals 43 MB; `packages/dfo-analysis-engine/tests/differential/` replays recorded engine cases bit for bit; `baselines/eval-latency.json` holds recorded per-case latency.
- [M] 12 test files carry the `live` marker; `.github/workflows/sdmx-live.yml:1-5` runs `tests/dc_sdmx/test_live.py` against dev.

## 6. Portability verdict

Rules are in `T/portability.py`; outputs in `T/portability.txt`. All shares are by test function, with line shares in the file.

Assumptions:

1. Unit of survival is a test function. A file's functions are apportioned by `wire_funcs`; the rest follow the file's label. File-level labelling makes the internals bucket pessimistic (section 2).
2. (a) Routes, response and error envelopes change; domain modules and their private helpers stay. Unchanged: tests that touch no contract module. Adapter: wire functions (status, header, body paths), wire-body goldens, all of `tests/eval` (the eval reads field paths), and, depending on band, tests that import response models. Die: `tests/conformance` route-structure tests, and internals-level tests of route, door and app modules.
3. Bands for (a): LOW adapts only wire-level tests; MID adds tests importing response and envelope models (`ResolveResponse`, `DefinitePart`, `Warning`, `datasets_api.manifest*`, `dfo_platform.problem`); HIGH adds tests importing any wire model, including requests and `Spec`. 414 files import `search.models` (`T/classified_v3.csv`, `mods`), so whether `Spec` and request models change is the largest swing.
4. (b) The surface's orchestration modules are rebuilt; its wire contract, the domain packages and the double seams (`SEARCH_DEPS_SLOT`, `FakeGraph`, `FakeLLM`, `FakeSdmxClient`) are kept. Scope is test files in the surface plus any file importing its orchestration modules. Unchanged: tests that import none. Wire functions: unchanged when the file has no private access or patches, else adapter. Other functions: die when internals or internal-structure golden; adapter (re-point imports) otherwise.
5. Search orchestration is taken two ways: `search.engine.*` whole (pessimistic), or the phase and plumbing modules only (`core`, `entry`, `region`, `retrieval`, `fanout`, `deadline`, `concurrency`, `response_cache*`, `deps`, `app` and similar).

(a) New contract over the kept core, all 21,369 tests [E]:

| band          |              unchanged | adapter |  die |
| ------------- | ---------------------: | ------: | ---: |
| LOW           | 82.9% (81.3% of lines) |   11.7% | 5.4% |
| MID (central) |          63.0% (58.1%) |   31.6% | 5.4% |
| HIGH          |          40.7% (34.4%) |   53.9% | 5.4% |

By surface, MID: Search 65 / 32 / 3 (unchanged / adapter / die per cent); Datasets 25 / 61 / 14; Graph 14 / 70 / 15; Presentation 15 / 71 / 14; Skills 33 / 55 / 12; platform 35 / 58 / 8; the shared packages (materialise, code_index, origin_catalogue, dc_graph, statvar_members, description, dfo_analysis_engine) 91 to 100 unchanged. The eval harness tests (337) are 100% adapter.

(b) Rewrite of one surface's orchestration, DI seams kept [E]:

| surface                       | files in scope | tests in scope (% of estate) | unchanged | adapter | die | tests that die |
| ----------------------------- | -------------: | ---------------------------: | --------: | ------: | --: | -------------: |
| Search, all `search.engine`   |            649 |                9,558 (44.7%) |        6% |     39% | 56% |          5,314 |
| Search, pipeline modules only |            624 |                8,994 (42.1%) |       23% |     28% | 49% |          4,401 |
| Datasets                      |            304 |                5,010 (23.4%) |        5% |     51% | 44% |          2,214 |
| Graph                         |             45 |                   703 (3.3%) |        4% |     72% | 24% |            167 |
| Presentation                  |             38 |                   736 (3.4%) |        9% |     59% | 32% |            232 |
| Skills                        |             13 |                   110 (0.5%) |        0% |     79% | 21% |             23 |

If the double seams are not kept, wire functions in scope move from unchanged to adapter: Search falls to 5% unchanged, Datasets to 2%, Graph and Skills to 0 (`T/portability.txt`).

Reading the two scenarios together [E]: a new contract over the kept core leaves about two thirds of the estate untouched and costs a mechanical rewrite of a third, mostly assertions on response models, with the eval corpus (671 cases, domain-level expectations) surviving behind one adapter of 42 field paths. A rewrite of the Search pipeline would discard about half the tests in its scope, because they import pipeline modules, private helpers or patch pipeline collaborators; the survivors are the wire tests, the rule-module tests and the identity vectors. Because the internals share is probably overstated (section 2), treat the die figures as upper bounds, perhaps 30% lower.

## 7. Cheap changes that would make the estate more portable (five)

1. Wire-field assertion helper layer. Only 2,148 functions assert on a response, but they repeat paths and status checks; `tests/skills_api/test_list.py` has 38 `status_code`/`.json()` hits in one file. One helper module (`wire.part(resp)`, `wire.problem(resp)`) turns an envelope change into a one-place edit. Evidence: wire hits per file in `T/classified_v3.csv` (`wire_asserts`); the eval already does this in `checks/base.py:300`.
2. Clause markers. Add `@pytest.mark.clause("search:C73")` and fail CI when a clause row in `docs/conformance-*.md` names no test. Today 330 of 397 rows name none, ids collide across documents, and only 19 rows reach a wire test (section 4). The doc-to-test links already exist for 67 rows and can be converted mechanically.
3. Lift eval assertions to a stable intermediate form. The 42 literal paths in `src/search/eval/checks/` are the only response-shape coupling in the 671 cases. A neutral "answer view" (status, parts, specs, warnings) built from the response, with the checks reading the view, lets a new contract change one mapper. The schema-verified `read_path` is already the seam.
4. Move the recorded-model bank behind the stage contract. `llm_responses.json` keys depend on each prompt and schema (`tests/fixtures/keys.py:35-41`), tying 1,846 functions to prompt text. Keying by stage name and a hand-assigned contract version, or replaying via `corpus` cases, would let the pipeline be rebuilt without losing the bank.
5. Convert wire goldens to the recorder pattern in `tests/live_refresh/wire_pairs.py`. One recorder, a numbered-stand-in scrubber and a freshness test. Apply it to the Search resolve, Datasets mint and Graph routes, and the 2,148 wire functions can compare to recorded bodies. Evidence: only one wire-body golden exists today (section 3).

## 8. Not verified

- The 488 clause count: I found 397 rows. I did not find another document or list that yields 488.
- Whether A9's 20,785 test functions differ from my 21,369 because of nested or parametrised cases; I counted `def test_*` at module and class level and did not reconcile.
- The classifier's hold-out sample is 16 files; the 80% target was met only in-sample. Surface-level shares are not validated.
- Whether Search or Datasets tests labelled internals are in fact public tests with doubles; my hand sample suggests up to 40% of them are.
- The eval's money cost, per-case latency distribution and Gemini token use were not measured; only wall times from `gh run list` were read. Eligible-case count (645) comes from the corpus check, not from a gate run.
- The pinned spec-kit identity vectors were counted from the local uv cache, not run, and the pass state is not known.
- (a) and (b) shares rest on my module patterns for "contract" and "orchestration" (`T/portability.py`), not on a reviewed boundary. Which Search modules are "rules" and which "pipeline" needs the owner's call.
- No test was executed, so flaky or skipped tests (A9 reports issues #518, #736) are counted as ordinary tests.
- Support-file lines (37,225) are excluded from every share but would travel or die with the tests that use them.

## Correction on the clause count

The three conformance documents hold 488 clause rows (Search 250, Datasets 198, Presentation 40), counted as table rows whose first cell is a clause id, including ids with a letter suffix such as `C12a`. The 397 in section 4 counts ids without suffixes. The findings stand with the larger denominator: 67 of 488 rows (14%) name a test file, and at most 19 (4%) reach a wire-level test.
