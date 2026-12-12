# E6 Eval replay

## Verdict

`fails`. The offline replay that exists today is stable. Across five full runs with four hash seeds and two concurrency settings, no corpus answer differed once trace and timing fields were removed. Two of the plan's fail conditions still hold. Upstream request arguments carry set-ordering artefacts in 152 of 675 cases, and the live recorder keys every extraction call with the current year, so a bank keyed on raw requests or on the recorder's keys would miss. A wall-clock deadline that no bank can fix decides 51 of the 72 definite answers. The live gate's 10 green runs in 30 come from staging and credential failures, not from sampling, and a bank of answer-time reads as the plan words it removes none of them.

## The claim

- `07-migration.md` section 4, item 5: record a full-corpus bank of every model response and every SDMX and graph read for the 645 eligible cases, keyed by stage name, a hand-assigned answer version and the request digest. Replay it offline on every pull request. "Replay is deterministic, so its output can be compared exactly." Bank and replay are sized at 1.5 to 2 engineer-weeks inside a step 0 of 3 to 5.
- `07-migration.md` section 13, first risk: no step that deletes a v1 path merges until replay is stable.
- `06-target-architecture.md` section 12: a bank "recorded once and replayed offline for byte-identity on every pull request". Risk 11: the gate is green in 10 of 30 runs.
- `evidence/A19-test-portability.md` section 5: the gate is live Gemini plus live SDMX and passed 10 of 30 recent runs.

## Method

I read the model, graph, SDMX and materialise clients, the fakes and the recorders. I ran `tests/eval/test_corpus_offline.py` (671 corpus cases and 4 other tests) six times through a pytest plugin. Per case, the plugin captures every streamed event, every `FakeLLM` key, and a digest of every `FakeGraph` and `FakeSdmxClient` call (raw arguments, and with every list sorted). No source or test file was edited.

| run | `PYTHONHASHSEED` | settings |
| --- | ---: | --- |
| A, E | 0 | defaults |
| C | 987654 | defaults |
| F | 4242 | defaults |
| B | 12345 | every concurrency setting at its floor (`variant_b.env`) |
| D | 0 | every engine budget at 1 ms (`variant_d_tight_deadlines.env`) |

I also ran the request-log replay tests (`tests/engine/test_dataset_resubmit.py`, `tests/engine/test_standard_multi_place_resubmit.py`) under three seeds. I classified the 30 gate runs A19 counted from their GitHub job logs (`gh run view --log`). The machine had 4 cores shared with other agents.

```bash
cd /home/user/apis/docs/design-review/experiments/eval-replay
./run_corpus.sh runA 0                       # writes to the scratch dir, SCRATCH overrides it
./run_corpus.sh runB 12345 variant_b.env
./run_corpus.sh runD 0 variant_d_tight_deadlines.env
S=/tmp/claude-0/s/798083557427/scratchpad/eval-replay
/home/user/apis/.venv/bin/python compare_runs.py out.json $S/runA.jsonl $S/runB.jsonl $S/runC.jsonl
/home/user/apis/.venv/bin/python check_keys.py $S/runB.prompts.jsonl $S/runC.prompts.jsonl
```

Outputs:
- `results.json`: comparisons, run times and key checks.
- `gate_runs.json` and `gate_runs_classified.json`: the gate runs.
- `seams.md`: the offline dataset build for E2.

## Results

### Seams today

| call class | one seam | recorder | replayer | key |
| --- | --- | --- | --- | --- |
| Gemini, 5 stages (extract, exclusion read, bind, quantity, stated words) | yes, `SupportsLLM` (`src/search/engine/clients/llm.py:746`) | `_RecordingLLM` (`tests/fixtures/record.py:198-213`), `scripts/harvest_llm_fixtures.py`, promptlab `LadderLLM` | `FakeLLM` (`tests/fixtures/__init__.py:319-372`), miss guard `tests/llm_miss_guard.py` | `Schema@fingerprint:sha1(system + "\x01" + prompt)` (`tests/fixtures/keys.py:35-41`), year put back to `[[YEAR]]` (`tests/fixtures/__init__.py:307-316`) |
| Data Commons graph and UN resolve | yes, `EngineGraphClient` | `_RecordingGraph` (`record.py:227`), promptlab `GraphCache` keyed by method plus JSON args (`promptlab/graphcache.py:64-65`) | `FakeGraph` (`tests/fixtures/__init__.py:546`) | per item: query, dcid, indicator and place. No miss guard: an unrecorded query resolves to nothing (`__init__.py:823-832`) |
| SDMX, engine reads | yes, `EngineSdmxClient` | `_RecordingSdmx` (`record.py:673`) | `FakeSdmxClient` (`tests/engine/_fake_sdmx.py:240`) | sorted role tuple and canonical availability key (`record.py:650-671`). Unknown variables are skipped silently (`_fake_sdmx.py:333-335`) |
| Materialise graph and SDMX (previews, Datasets builds) | yes, `materialise_graph` and `materialise_sdmx` (`src/search/engine/core.py:491-492`) | none for Search: the recorder calls `resolve_async` without them (`record.py:931-937`) | `build_materialise_double` from hand-built pairs (`tests/engine/_harness.py:554`) | the offline corpus passes `{}`, so 0 materialise requests in 675 cases |
| App path (resolver cache, skills index, rate tables, release, catalogue) | yes, `SEARCH_DEPS_SLOT` (`src/search/engine/deps.py:133`) | none | session fixtures in `tests/conftest.py` | none. Offline, 622 of 651 answers carry `skills_index_unavailable` |

The recorder and the replayer disagree on the extraction key:
- `record.py:211` hashes the system prompt as sent, with the year filled in. `FakeLLM` hashes the template.
- Of 1,248 extraction calls in run B, all 1,248 replay keys are in the bank and 0 recorder keys are.
- Today's bank is built by the harvest script, which replays offline and calls Gemini only on a miss (`scripts/harvest_llm_fixtures.py:1-10`). Live recording through `record.py` is not the path that works.

### Stability of the offline replay

- **Answer body** (the `ResponseEvent`, as the gate reads it): identical in 675 of 675 cases across runs A, B, C, E and F once `trace_id` and `timing_ms` are removed. Raw bodies differ in 655 cases, through `diagnostics.trace_id` (655) and `timing_ms` (618). The other 20 cases refuse and stream no response.
- **Event stream:** identical per part. The interleaving of parts differs in up to 21 multi-part cases, and `StepEvent.ms` differs everywhere. The gate posts buffered requests (`src/search/eval/runner.py:1-10`), so neither reaches it.
- **Model calls:** 0 misses in every run. Each case's multiset of keys is identical across runs. Call order differs in 2 to 4 multi-part cases (`conj-01`, `conj-03`).
- **Request-log replay tests:** 66 passed under each of three seeds. They sort every collection before comparing (`tests/engine/_request_log.py:5-9,52-70`).
- **Run time of the offline corpus**, wall clock: 117.1, 117.4, 108.8 and 112.7 s for the four default runs, median 114.9 s. Pytest reports 107 to 111 s. With concurrency at its floor, 138.5 s.

### Request keys between runs

- **Model keys:** a scan of 2,764 calls (`check_keys.py`) found no timestamp, uuid, epoch or clock time in any prompt or system prompt.
  - The only date is the year in the extraction system prompt. The replayer pins the date (`tests/engine/_harness.py:1181-1196`) and normalises the year. The recorder does not (above).
  - Seed and temperature do not enter `fixture_key`. They enter the live memo key (`llm.py:1091-1119`).
- **Graph requests:** `node_labels_batch` receives its dcid list in hash-seed order in 152 of 675 cases (453 calls between runs E and F). With lists sorted the difference disappears. A key over the raw request or URL would miss in those cases.
- **The set of graph calls itself** changes in 6 cases between runs E and F (21 calls):
  - Parts of a multi-part answer race on a shared read (`node_arcs_many`, `conj-01` to `conj-05`).
  - A related-measures read is made in one run and not in another (`dq-weo-015`, `dq-weo-032`).
  - So a bank recorded in one run can lack a read that another run makes, and a graph miss is silent.
- **SDMX:** call order differs in 5 cases, the set never.

### Nondeterminism in the engine

| source | where | reaches output | fixed by a bank |
| --- | --- | --- | --- |
| Gemini sampling: no temperature on 3.5 models, best-effort seed 1 | `llm.py:230-239`, `config.py:141,152` | yes, live | yes |
| Two samples per extraction and exclusion read, the second with seed + 1, judged within 1 s | `llm.py:632-684`, `config.py:340` | storage only (`response_cache_flow.py:658-672`) | yes, the bank serves both the same answer |
| Related-measures reads on a thread with a 1 s wall-clock deadline | `src/search/engine/region/related_read.py:21-28`, `config.py:426` | yes: with every budget at 1 ms, 51 of 72 definite answers change `related_measures` or `related_group` (run D) | no. `tests/engine/conftest.py:139-146` runs them inline because GC pauses already flake them, and the eval tests do not get that fixture |
| UN leg wait 1.5 s, fail-open reads 2 s, nearest-real probe 3 s | `phase_intake.py:815`, `config.py:313,323,411` | no case changed in run D | no, wall clock |
| Soft deadline 45 s, partial answer with `timed_out` | `config.py:348`, `same_shape.py:1719` | yes on a loaded runner: the gate already cut posts per app from 6 to 3 to stay clear of it (`eval-gate.yml:18-24`) | no |
| Current year and today | `stated_scope.py:200-201`, `phase_rank_bind.py:4041`, `materialise/window.py:37-39`, `entity_resolution/membership.py:320-322`, `scope/provider.py:1276` | yes from 2027: the harness patches only `search.engine.extract.date`, so these are unpinned | no |
| Extraction store and exclusion-read keys hold the year | `extraction_store.py:39-54`, `exclusion_read.py:256-263` | cache only, off in the gate (`eval-gate.yml:308-310`) | not needed |
| UN availability cache per UTC day | `origin_catalogue/graph.py:560` | live only | yes |
| Trailing SSE events in completion order | `enrichment.py:237-238` | SSE only | not needed |
| `random.random` | `binders/shadow.py:109` | only with `binder=shadow`, not in the gate | not needed |

No `uuid` and no set iteration reached an answer body in these runs.

### Size of the bank

From run A, for the 78 cases whose recall the bank covers and which answer:
- Model calls: median 6, mean 6.3, max 9 (both samples counted).
- Graph calls at the client interface: median 74.5, mean 156, max 4,332.
- SDMX calls: mean 1.7, max 54.
- A model response is 182 bytes on average (2,740 calls).

Coverage is the larger gap:
- 518 of 671 cases find no recorded recall and answer `no_data`.
- Offline, the corpus gives 562 no-data parts (445 `variable_not_resolved`), 76 definite and 9 candidates.
- The bank holds 1,631 model responses (646 KB) and 96 recall queries. Graph and SDMX fixtures total 16.2 MB.

For 645 eligible cases [E, scaled from the 78]:
- About 4,100 model calls and 100,000 graph reads, or 40 to 70 MB of upstream responses.
- The recorder sleeps 0.3 s per graph read (`record.py:42`). That is about 8 hours per pass on one thread, before model time.
- Harvesting repeats to a fixed point, because extraction answers change bind prompts.
- Recording needs `GEMINI_API_KEY`, `SEARCH_GRAPH_BASE` with its token, `GRAPH_RELEASE_URI` and `ORIGIN_CATALOGUE_URI` (`justfile:525-528`), and a healthy dev graph.

### Why the live gate is green in 10 of 30

These are the same 30 runs as A19 (8.3 to 18.0 minutes for the long ones):

- 4 skipped. 4 green with no eval, because the change filter found nothing the eval reads.
- 12 failed with every shard exiting 3 before any case ran. `stage_eval_data` could not rebuild the release's DFO layer because "the graph could not answer its base parties". All 12 fall between 7 December 19:37 and 8 December 17:27 UTC.
- 3 failed at Google Cloud authentication on Dependabot pull requests, and 1 at the resolvekit cache step.
- 6 judged the pull request. Two reported failing cases: a regression on `DACPrivateDonors` in a pull request that removes private donors, and new-case failures on new `dq-ext` cases. The verdict passes either way (`eval-gate.yml:43-56`).

No failure in the window came from sampling or answer comparison. A bank of answer-time model, graph and SDMX reads removes none of the 16 failures. It removes 15 only if the replay also uses a pinned release, catalogue and DFO layer and needs no cloud credential. A19 and these logs do not show how often sampling flips a case.

## What changes in the design

1. `07-migration.md` section 4, item 5. Replace "It cannot tell a regression from sampling, data movement or a flaky shard." with "In those 30 runs it never failed on an answer: 12 failed while staging data from the dev graph, 4 on credentials or caches, and 4 were skipped. It also cannot tell a regression from sampling or data movement."
2. Same item. Replace "Record a full-corpus bank of every model response and every SDMX and graph read for the 645 eligible cases. Key it by stage name, a hand-assigned answer version and the request digest, not by prompt text." with "Record a full-corpus bank for the 645 eligible cases through the app's dependency slot: every model response, every graph, SDMX and materialise read, the rate tables, the skills index, and the staged release and catalogue with their DFO layer. Key model calls by stage, a stage version derived from the prompt template and output schema (as `EXTRACT_VERSION` is), and the prompt digest, with the year normalised as the replayer does. Key upstream reads per item or by a request digest with every list sorted. A replay that misses the bank fails."
3. Same item. Replace "Replay is deterministic, so its output can be compared exactly." with "Replay pins the date and joins the related-measures, UN, fail-open and nearest-real reads instead of timing them. It needs no cloud credential. Its output is compared through the neutral answer view, without `trace_id` and `timing_ms`."
4. Same section, size. Replace "and bank and replay 1.5 to 2" with "and bank and replay 3 to 4". Replace "Size: 3 to 5 engineer-weeks [E]" with "Size: 5 to 7 engineer-weeks [E]". Replace "With two engineers, about two to three weeks." with "With two engineers, about three to four weeks."
5. `06-target-architecture.md` section 12. Replace "a full-corpus model and SDMX bank recorded once and replayed offline for byte-identity on every pull request" with "a full-corpus bank of model, graph, SDMX and staged-data reads, replayed offline on every pull request with a pinned clock and joined reads, compared through the neutral answer view, failing on any bank miss".
6. `06-target-architecture.md` risk 11, measurement. Replace "Replay bank runs per pull request" with "Bank misses and answer differences per replay, and gate runs that fail before judging".
7. `07-migration.md` section 13, first risk. Replace "Two offline replays of the same head differ." with "Two offline replays of the same head differ, or a replay misses the bank."

My view of the estimate: 1.5 to 2 engineer-weeks covers recording and a replay job over the seams as they are. The work this experiment found adds about two weeks [E]:
- A recorder for the app path and the staged data: 2 to 3 days.
- Upstream miss guards and sorted keys: 2 to 3 days.
- A replay mode for deadlines and clocks across about ten call sites: 3 to 5 days.
- Recording from 22% recall coverage to the full corpus, against a dev graph that was down for 22 hours in the sample window: 2 to 4 days elapsed.

## Limits

- No model keys, graph token or cloud access here, so no bank was recorded and no live case was run. Keying was proved only on the cases already recorded. The 78 covered, answering cases are the basis for every per-case size.
- `FakeGraph` call counts are client-interface calls, not HTTP requests. The live client batches and caches, so HTTP counts are lower.
- This experiment does not show how often live sampling flips a case. Per-case pass rates from the nightly runs in Langfuse would close that gap.
- Run D shows which answers depend on timing, not how often a loaded CI runner misses the 1 s related-read deadline. Repeated replays of the 72 definite cases on a 2-core runner at 3 posts per app would measure it.
- The clock reads were found by reading the code. No run was made with the clock set to 2027.
