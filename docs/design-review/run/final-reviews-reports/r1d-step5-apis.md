VERDICT: Step 5's counts and test-seam claims reproduce, but its central deletion claim is partly false. The "resubmit and promote assemblers" are not resubmit-only. The fresh path calls them. Deleting them as written either breaks the fresh path or needs extra work the step does not size. Step 5 also deletes code that a cache layer kept until step 6 still imports.

FINDINGS

1. Promote assembler is called by the fresh path. Severity: changes size (the step's size and its deletable lines). Confidence: high.

- Bears on: 07 §5 Step 5 "Deleted" and §10 row "Result assembly".
- `region/composite_answer.py:91,594` imports `resolve_spec_resubmit` from `region/resubmit.py`, which calls `resubmit_promote._resolve_standard_promote` and all the `promote_*` modules. Its doc says it builds composite component previews with it.
- Raw_text and parsed reach it: `entry/raw_text.py:2571` and `entry/parsed.py:882` build `ComponentReads`, and `region/pipeline.py:867` (`_with_composite_preview`) launches the composite preview.
- `entry/dataset_entries.py:379` also calls `resolve_spec_resubmit`. That module serves the kept parsed door and `placeholder_replay.py`, and is where the "one dataset per reading" candidates would be built.
- Effect: the promote chain cannot go until composite previews and candidate entries have another builder.

2. Live imports from outside the delete set. Severity: changes size (the 4,800 to 6,900 line figure). Confidence: high.

- `region/resubmit_request.py` (944 lines) is imported by `options/resolve.py:115`, `options/surface.py:58`, `sources/mint.py:36` and `dataset_entries.py:42`.
- `region/resubmit.py` `composite_mint` is imported by `sources/mint.py:35` and `region/reading.py:556`.
- `app.py:171` imports `sources/mint`, which is fresh-path code.
- `region/promote_relaunch.py` is imported by `response_cache_flow.py:44` and `region/result.py:75,451`.
- `region/promote_state.py` `_PromoteState` is imported by `region/unrealisable.py:38` and `region/requirements.py:56`.
- By my AST count, about 450 of resubmit_request's 778 top-level def lines are named outside the delete set. Name-matching overcounts, so treat this as an upper bound.
- The per-file line counts are true. Recount: `wc -l region/promote_*.py` is 3,414, `region/resubmit*.py` is 1,370, `dataset_resubmit.py` is 1,243, total 6,027.
- Realistic range: only `dataset_resubmit.py` and part of `resubmit_request.py` can go without work the plan does not size. That is roughly 1,500 to 2,500 lines, not 4,800 to 6,900. Deleting the rest means moving composite previews and candidate entries onto the fresh-path builder first. That belongs inside step 5's 8 to 12 weeks, or before it.

3. Order conflict with the caches. Severity: changes order. Confidence: high.

- Step 1 and Step 6 say the L2 and part-memo layers are "measured and go in step 6".
- Step 5 deletes `promote_relaunch.py`, but `response_cache_flow.py:1048` (`without_relaunches`), `response_cache_memo.py` and the `RegionResult.promote_relaunch` field (`result.py:451`) depend on it.
- `response_cache_keys.py:546` keys the part memo on resubmit payloads.
- Either those layers are edited in step 5, or the cache removal moves up from step 6.

4. Telemetry and other readers of answer fields are not in the step. Severity: correction of fact. Confidence: high.

- The Langfuse trace in `search/engine/resolve_trace.py:243-257` reads `response.status`, `parts[].status` and `spec_id`, and skips `dataset_resubmit`.
- `engine/artifact_checks.py:121-145` walks `ResolveResponse` specs. `core.py:46` uses it.
- `scripts/sentence_golden.py`, `scripts/eval_paired.py` and `scripts/closest_match_confusion.py` read `parts`.
- These are small, but "42 paths become one mapper" is not the only response coupling.

5. Eval runner and CI also hit the v1 route. Severity: minor. Confidence: medium.

- `src/search/eval/runner.py:118` posts to `/api/search/resolve`. The eval gate's request side is v1-shaped: 71 parsed and 10 `dataset_resubmit` cases.
- The first PR (neutral answer view) covers only the response side. The request side changes when v1 resolve is deleted.
- `/api/search/resolve` is one route serving three doors (`app.py:1454`, `config.py:90`). "Resolve and resubmit routes" is one route, and deleting it also removes the raw_text door.

6. "Name with more than one reading comes back as `candidates`" is true as a gap. Confidence: high.

- `corpus/standard.yaml:2047` (`ent-congo-ambiguous`) expects `no_data` with reason `entity_ambiguous`. `conjoin.py:260,334,341` and `region/phase_intake.py:446` produce it.
- `assemble.py:899` builds `CandidatesPart` only from competing Specs, 14 of 947 recorded envelopes.
- E4 (`experiments/answer-projection/report.md:156`) offered a second option, an `ask` re-ask on the alternative. The plan chose engine work and did not size it. Its verdict was "fails", yet the 8 to 12 week figure rests on it.

7. 788 fields is a snapshot figure. Severity: minor. Confidence: medium.

- Walking `openapi.json` for the resolve 200 response gives 169 schemas and 789 properties. 788 is within one.
- Today's stream is 14 event models (`events.py`), not five.

CLAIMS CHECKED AND TRUE

- Corpus 671 cases, 645 eligible: `SEARCH_GRAPH_BASE=https://graph.offline.invalid .venv/bin/python scripts/eval_corpus.py check` prints "671 cases, 645 eligible, 26 ineligible".
- Door split 590 raw_text, 71 parsed, 10 `dataset_resubmit`: YAML count.
- 42 literal paths: `grep -rhoE 'read_path\(...' src/search/eval | sort -u | wc -l` gives 42 distinct. 72 call sites in `checks/`. Other eval modules read no response fields.
- FakeGraph 365 files and 5,544 functions, FakeSdmxClient 292 and 4,511: `grep -rlw NAME --include=test_*.py tests` then count `def test_`.
- FakeLLM 95 files: confirmed. Functions 1,859 against 1,846, a gap of 13.
- `search.models` importers: 415 `test_*` files against 414 (431 files counting helpers).
- Total test functions 21,382 against 21,369 (`grep -rE "def test_" tests packages`).
- Fakes defined at `tests/fixtures/__init__.py:319,546` and `tests/engine/_fake_sdmx.py:240`.
- Assembler files exist with the stated sizes. The 10 resubmit corpus cases are confirmed.
- §10 citations `phase_answer.py:895` and `promote_finalize.py:92` are both `_preview_reader`.
- Resolve response is 159 models: not re-derived. I recounted 169 reachable schemas.

NOT CHECKED

- The 65/32/3 test split (A19 §6) and the 1,603 test functions touching the deleted modules (a grep only, not classified).
- The 15 s deadline, the 2% partial rate and the daily limit and spend breaker.
- Consumer line counts (`view.ts` 2,897, the 973-line digest) and the "about 5,000 lines" in `ai`.
- Whether "edits read stored definitions" is delivered by steps 3 and 4.
- I did not run the engine.
