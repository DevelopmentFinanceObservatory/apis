# Answer projection

## Verdict

Fails. The consumers read 401 distinct members of today's resolve response and stream. 34 of them neither map to the v2 answer nor appear on the dropped list. A mapper written here projects all 947 recorded responses, but only 36 (3.8%) project with no loss. With 17 small optional members added, 73% do. The rest need six shape changes and two stream decisions. 05 states no cut rule for MCP text. One is proposed and tested here, and it holds every recorded answer and a synthetic six-part answer under 2,000 characters.

## The claim

05 section 5 (`05-target-contract.md:212-243`) says the v2 answer has "about 70 fields in five levels, against 788 fields and 12 levels today" (line 220). The answer holds a status and one part per thing asked. Each part names a dataset, candidates or a refusal, with a sentence, assumptions and warnings. 07 step 5 (`07-migration.md:129-135`) says a mapper over the kept engine produces it. It also says the stream has five events whose `result` equals the buffered body (05 line 635). Nothing a consumer needs is lost beyond section 10 (05 lines 690-716). The MCP adapter renders an answer in at most 2,000 characters (05 line 196). 07 line 89 estimates step 5 at 4 to 7 engineer-weeks.

## Method

Consumer reads were extracted from the read-only clones in three ways.

- Website and the TypeScript SDK: `ts_reads.mjs` uses the TypeScript 5.9 compiler. It records every property read whose declared type is a generated OpenAPI schema or a hand-written search type (`lib/search/types.ts`, `lib/search/searchClient.ts`). TypeScript was installed in the scratchpad, not in any repository.
- Python SDK, TypeScript SDK (untyped parsing) and `ai`: `grep_reads.py` parses Python with `ast` and TypeScript by pattern, in files that read resolve envelopes. A name is matched to every model of today's response with a field of that name. Twelve ambiguous names were settled by reading the line. 17 names were excluded as not resolve reads. Both lists are in `build_consumer_fields.py`.
- Every member was then classified by hand in `fields.py` as one of:
  - A: maps to a v2 answer field.
  - R: maps to another v2 route or header.
  - D: dropped on purpose, with a section 10 line.
  - G: neither, needs a shape change.
  - g: neither, one small optional member fixes it.

Today's response was measured with `v1_paths.py`. It walks the JSON Schema of `ResolveResponse` and the 14 event models.

Recorded responses came from four places. `collect_corpus.py` collected them and de-duplicated them on canonical JSON, ignoring timing and trace fields.

- The eval corpus (`corpus/`, 671 cases), replayed offline through the engine's own test harness (`tests.engine._harness.offline_events`) by `dump_offline_test.py`. 651 gave a response and 20 were refused before an answer.
- Website fixtures (`website/src/lib/search/test/fixtures/*.ts`), printed by `website_fixtures.ts`.
- `ai` recordings and answer metadata (`evals/.../recording.json` `searches[].envelope`, `answers/*.json`).
- SDK test data (`sdk/python/tests/data/*.json` and the TypeScript equivalents).

`/home/user/apis/tests` holds no recorded resolve response. The answer-invariants request files hold requests and outcomes only.

The scripts that do the work:

- `mapper.py` maps one v1 envelope to the v2 answer and records what it could not carry.
- `run_projection.py` runs the mapper over every envelope. It finds every non-empty member present in each envelope and classifies it.
- `stress_mcp.py` builds a six-part answer from the six longest corpus parts.

The mapper uses placeholders. `release` and `read_on` are null. A dataset id is `ds_` plus the hex of the v1 `spec_id`.

The machine was shared with other agents. No timing is reported, so this did not affect the results.

Commands, from `/home/user/apis`:

```sh
D=docs/design-review/experiments/answer-projection
S=/tmp/claude-0/s/798083557427/scratchpad/answer-projection
SEARCH_GRAPH_BASE=https://graph.offline.invalid .venv/bin/python $D/v1_paths.py
.venv/bin/python -m pytest -q -p tests.conftest -p no:cacheprovider $D/dump_offline_test.py
bun $D/website_fixtures.ts > $S/website_envelopes.jsonl
NODE_PATH=$S/tsx/node_modules SITE_TYPES='lib/search/(types|searchClient)\.ts$' \
  node $D/ts_reads.mjs /home/user/developmentfinanceobservatory/website/src \
  $S/tsx/client/package/dist $S/website_ts_reads.json
.venv/bin/python $D/grep_reads.py
.venv/bin/python $D/collect_corpus.py
.venv/bin/python $D/build_consumer_fields.py
.venv/bin/python $D/run_projection.py
.venv/bin/python $D/stress_mcp.py
```

## Results

### Today's response

`v1_paths.py` counts 6,184 distinct paths, 690 distinct model fields and 12 levels in the response schema. The schema is 388,771 bytes with 169 definitions. 05's 788 fields comes from Pydantic introspection over 159 models (`evidence/A2-search-contract.md:78`). The two counts differ by method, and both support "about ten times the answer".

### Consumer reads

`consumer-fields.csv` lists 978 consumer and member pairs with file and line: website 331, `ai` 238, Python SDK 214, TypeScript SDK 195. They cover 401 distinct members. `field-classification.csv` gives each member its class and target.

| Class | Members | Meaning |
| --- | --- | --- |
| A | 195 | A v2 answer field |
| R | 95 | Another v2 route or header, one more call |
| D | 77 | Dropped on purpose, section 10 line cited |
| G | 17 | Neither, needs a shape change |
| g | 17 | Neither, one optional member fixes it |

The 34 gaps, with a reading line and the smallest change:

| Gap | Read at | Smallest change |
| --- | --- | --- |
| `Assumption.text`, `Departure.text` | `website/src/lib/search/view.ts:1264`, `website/.../SearchSentence.tsx:2260`, `sdk/typescript/src/search/answer-text.ts:55` | `detail` on assumption and departure |
| `Part.operations`, `ParsedPart.operations`, `Operation.verb`, `.phrase`, `.over`, `.target_year` | `website/src/lib/search/studioHandoff.ts:105`, `sdk/typescript/src/search/answer-text.ts:51`, `sdk/python/src/dfo/_core/parse.py:442` | `steps` on a part: verb, phrase, over, period |
| `ResolvedStatVars.source_codes`, `SourceCode.code`, `SourceCode.exact` | `website/src/lib/search/view.ts:1357`, `sdk/python/src/dfo/_search/structured.py:193`, `sdk/typescript/src/search/structured.ts:179` | Tokens of kind `code` for publisher series codes |
| `EntityGroup.left_out`, `.sum_differs`, `.total` | `ai/services/harness/src/harness/plan/search/groups.py:72-77` | Warnings `members_left_out` and `group_total_differs`, and the total as a token node |
| Stream `step` and `ran` | `website/.../useSearchRun.ts:657-671`, `website/src/lib/search/resultNotes.ts:275-308` | Say the progress phrase reads `accepted`, `interpretation` and `part` only |
| Stream `observations` | `website/src/lib/search/hydrate.ts:29,44` | Decide how the website draws its preview chart (see Stream) |
| `Warning.params` | `website/src/lib/search/view.ts:1712`, `sdk/typescript/src/core/parse.ts:235` | `params` on a warning |
| `Warning.spec_id`, `Part.reading_assumptions` | `website/src/lib/search/searchClient.ts:498`, `sdk/typescript/src/core/parse.ts:95` | `assumptions` and `warnings` on a candidate |
| `CandidateSet.truncated` | `sdk/python/src/dfo/_core/parse.py:547` | `candidates_total` on a part |
| `SentenceToken.segment`, `.binding_ref` | `website/src/lib/search/unitLabel.ts:66`, `website/src/lib/search/view.ts:2721` | `segment` and `about` on a token |
| `DownloadFacts.rows_exact`, `ResolvedStatVars.member_count_exact` | `website/src/lib/search/view.ts:2788`, `:899` | `rows_exact` on coverage, `exact` on members |
| `Shape.member_digest` | `website/src/lib/search/definitionMembers.ts:37` | `digest` on members |
| `ResolvedFacet.selection`, `.account` | `website/src/lib/search/view.ts:1319`, `ai/.../plan/search/envelope.py:472` | Warning `unit_per_series`, and a source token origin |
| `ResolvedStatVars.sums_components`, `.splices_components` | `ai/.../plan/search/envelope.py:454-455` | Warnings with those codes |
| `Slot.expansion`, `SlotExpansion.added` | `ai/services/data-mcp/src/data_mcp/search/answer.py:234` | Assumption code `expanded_to_children` |
| `ParsedSource.polarity` | `ai/services/data-mcp/src/data_mcp/search/digest.py:215` | Source token origin `excluded` |
| `NoData.elected_count` | `ai/services/data-mcp/src/data_mcp/search/digest.py:741` | State it in the refusal `detail` |

Name-matched rows in `consumer-fields.csv` can attribute a read to the wrong model. Each gap above was checked at a typed read or by reading the line.

### Corpus

947 unique envelopes: 651 offline replays, 248 from `ai`, 26 from the website, 22 from the SDK.

| Answer kind | Envelopes |
| --- | --- |
| Has a definite part | 342 |
| Has a candidates part | 14 |
| Has a no_data part | 567 |
| Has an unsupported part | 3 |
| Multi-part (2 to 4 parts) | 79 |
| A part asks a computation | 44 |
| Declined, requires analysis | 7 |
| Declined, out of scope | 13 |
| Catalogue question | 13 |

By door: raw text 622, parsed parts 255, dataset resubmit (edits) 66, unknown 4.

The offline replays are skewed. 539 of 651 are all no_data, and 445 parts fail with `variable_not_resolved`, because the offline graph holds few measures. No envelope has more than four parts or more than six candidates.

### Projection

Measured by `run_projection.py` (`projection-results.json`, per case in `projection-cases.csv`).

- No loss beyond the dropped list: 36 of 947 (3.8%). Excluding offline replays: 1.4%.
- No loss once the 17 small (g) members exist: 691 of 947 (73.0%). By source:
  - offline 565 of 651
  - website 17 of 26
  - `ai` 97 of 248
  - SDK 12 of 22
- The member lost most often is the token `segment` (95.5% of envelopes), because the v2 tokens carry only the heading. Next come `binding_ref` (42.8%), `rows_exact` (32.6%) and `member_digest` (30.1%).

| Size | v1 median | v1 max | v2 median | v2 max |
| --- | --- | --- | --- | --- |
| Bytes (compact JSON) | 4,430 | 409,534 | 1,486 | 11,074 |
| Object keys | 178 | 19,606 | 42 | 262 |

Case classes v2 cannot express, with the count of envelopes and one example:

| Case | Envelopes | Example | Smallest change |
| --- | --- | --- | --- |
| Departure display text | 145 | `corpus/dataset-top-donors-imputed-aid-kenya` | `detail` on departure |
| Assumption display text | 95 | `corpus/carbon-emissions-per-capita` | `detail` on assumption |
| A part asks a computation | 44 | `corpus/dataset-top-donors-imputed-aid-kenya` (rank) | `steps` on a part |
| Publisher series codes | 28 | `ai: aggregate-cumulative-debt-flows-china-kenya` | Tokens of kind `code` |
| A name is ambiguous and the choices are new questions, not datasets | 11 | `corpus/ent-congo-ambiguous` | `ask` on an alternative, the body of `POST /v2/answers` |
| An alternative has no base | 12 | `corpus/ent-congo-ambiguous` | The same `ask` |
| Candidates with their own assumptions | 10 | `corpus/cand-r3` | `assumptions` on a candidate |
| Candidates whose sentences are identical | 2 | `corpus/cand-r3` ("Ethiopia's GDP, 1960 to 2024." twice) | Require distinct candidate sentences, an engine change |
| Group left-out members or a differing sum | 2 | `ai: growth-dac-countries-cut-oda-2020-2024` | Two warning codes |

The Congo case matters most. 05 says "Ambiguity, of a name or of a measure, is `candidates`: every candidate names its dataset" (line 214). Today the engine answers a name ambiguity as `no_data` with reason `entity_ambiguous`, and it offers re-asks, not datasets. The mapper cannot produce candidates from it. Either the engine resolves each choice to a dataset (engine work inside step 5), or the alternative carries the re-ask.

Two `ai` recordings hold a definite part without a sentence. They are older wire versions and break I-23. This is not a problem with the v2 shape.

### MCP text

05 line 196 states what an answer shows. It states no cut rule. `mapper.render_mcp` implements the rule, with data text fenced in `«»`.

- Stated rule, warnings in full: median 728 characters, 90th percentile 961, maximum 6,157 (`ai: share-nigeria-education-health-of-total-aid`, three parts). 3 answers exceed 2,000.
- With the proposed cut: maximum 1,948, none over. 944 need no cut, and 3 need only warnings as codes.
- Synthetic six-part answer from the six longest corpus parts: 6,872 characters under the stated rule, 1,891 after the cut (`stress-mcp-six-parts.txt`). It needs the last step, so one part keeps only its status, dataset id and assumption count.
- Adding the proposed `detail` raises the largest corpus answer to 6,675 characters before the cut.

The proposed cut rule, applied in order until the text fits:

1. Warnings as codes.
2. Assumption and departure details left to `structuredContent`.
3. Candidates as dataset ids.
4. Departures as one line of codes.
5. Sentences cut at 160 characters.
6. Assumptions capped at three per part, the rest counted.
7. Later parts that do not fit become one line: status, dataset id, and candidate and assumption counts.

Step 7 breaks the promise that every part shows its sentence and assumptions. Six long parts cannot fit in 2,000 characters otherwise.

### Stream

Today's engine has 14 event types (`src/search/engine/events.py`). What the website does with each is in `website/src/components/organisms/DataSearch/useSearchRun.ts:559-760`.

| v1 event | Line | Website draws | v2 carrier |
| --- | --- | --- | --- |
| `interpretation` | 62 | The part skeleton from `variables` (:648) | `interpretation`, payload undefined in 05 |
| `frame`, `shape` | 78, 105 | Nothing, a deliberate no-op (:674-676) | None needed |
| `sentence` | 147 | Early heading per part (:677, `DataSearch.tsx:1321`) | `part` |
| `step` | 170 | "N of M parts resolved" and the single-part phrase (:657, `resultNotes.ts:275-308`) | Count of `part` events. The phrase has no carrier |
| `response` | 221 | The answer (:684) | `result` |
| `route` | 192 | The Studio offer (:645) | Dropped, 05 line 714 |
| `slot_options`, `entity_options`, `facet_options`, `place_options` | 229, 265, 322, 359 | Picker counts, and the source list that replaces each part's `sources` (:562-610) | Dropped, 05 line 708. Route 7 on picker open |
| `observations` | 426 | The preview chart rows (`hydrate.ts:29,44`) | None |
| `done` | 525 | Late warnings and departures merged into parts, phase done (:729) | `result`, which must wait for them |
| `error` | 570 | The error (:754) | `error` |

Five events carry the skeleton, each part's sentence, the answer and errors. They do not carry the preview chart rows or the step phrase, and section 10 drops neither.

"`result` equals the buffered body" does not hold today. On the stream, `response` leaves `observations` empty. `done` later carries `late_departures` (modelled values, places refused) and warnings (`events.py:426-446`, `498-560`). For v2 to keep the equality, `result` must be sent after the observation read.

The offline replays do not request observations, so the cost to time-to-`result` is not testable here. Testing it needs the eval corpus run against the live graph with observations on, timing `response` against `done`.

### The 4 to 7 engineer-week estimate

The mapper is small. `to_v2` is about 300 lines and was written and run in one session. That part of the estimate is sound. The rest of step 5 is larger than the mapper.

- The 34 gaps need design decisions before the consumers can move. The Congo case needs engine work.
- Consumers read 978 member sites, and 95 of the members move to other routes. Each R read in the website becomes a call to routes 6, 7, 8 or 14. The website alone reads 331 members across 21 files.
- Stream equals buffer needs `result` to wait for the observation read. The website needs another source for its preview chart.

The estimate covers the server side. With four consumer codebases moving in the same step, 8 to 12 engineer-weeks is more likely. This is an estimate from the counts above, not a measurement.

## What changes in the design

05 section 5, table row 3. Replace "id, href; kind, text, node, origin; code, about, value, edit; code, about, asked, served, edit" with "id, href; kind, text, node, origin, about, segment; code, about, value, detail, edit; code, about, asked, served, detail, edit".

05 section 5, table row "coverage, candidate, preview". Replace "places, from, to, series, rows, held_back, gaps_known; dataset, sentence, reason; label, period, value, unit" with "places, from, to, series, rows, rows_exact, held_back, gaps_known; dataset, sentence, reason, assumptions, warnings; label, period, value, unit".

05 section 5, table row "refusal, warning, next". Replace "code, action, detail, pointer, retry_after, alternatives, next; code, detail; action, method, href, body" with "code, action, detail, pointer, retry_after, alternatives, next; code, detail, params; action, method, href, body". Add to the part: `steps` (verb, phrase, over, period), `candidates_total`, and members `exact` and `digest`. Add `ask` to the alternative.

05 section 5. Replace "`alternatives` appear only inside a refusal, and every alternative that edits has its `base`." with "`alternatives` appear only inside a refusal. Every alternative that edits has its `base`. An alternative that is a new question, such as one reading of an ambiguous name, carries `ask`, the body of `POST /v2/answers`."

05 section 5. Replace "The answer has about 70 fields in five levels, against 788 fields and 12 levels today (P-04)." with "The answer has about 90 fields in five levels, against 788 fields and 12 levels today (P-04)."

05 section 4. After "An answer shows the sentence, dataset id and assumptions of every part, and counts candidates beyond three per part." add "If the text is still over 2,000 characters, the adapter cuts in this order until it fits: warnings to codes, assumption and departure details, candidate sentences, departures to one line of codes, sentences to 160 characters, assumptions to three per part, then later parts to one line with status, dataset id and counts. `structuredContent` keeps everything."

05 section 7, line 635. Replace "The buffered body is built by draining the same event sequence, so `result` equals it." with "The buffered body is built by draining the same event sequence, so `result` equals it. `result` is sent after the observation read, because the preview and some departures depend on it. `interpretation` carries each part's question."

05 section 10. Add "**Observation rows and step progress in the answer stream.** The website draws its preview chart from the version's facts after the answer, and shows progress by counting `part` events." The owner should confirm the chart source, because it means a build for every definite answer the website shows.

07 step 5 estimate (line 89). Replace "4 to 7" with "8 to 12". Add to its "Check that can fail" the line "Every member in `consumer-fields.csv` maps to v2 or a section 10 line."

## Limits

- Name-based extraction for the Python SDK and `ai` can attribute a read to the wrong model. Gaps were checked by hand, but A, R and D rows for those consumers were not.
- The `ai` scan covers its core search readers, not every file in `ai`. Those readers are data-mcp `search/`, harness `plan/search/`, planner run and source reads, discovery, and the Studio resolver.
- The corpus has no answer over four parts, no candidates part over six, and few candidates parts (14). 539 of 651 offline replays are no_data.
- The mapper's edits name the v1 binding they clear, and its dataset ids are placeholders. Coverage, preview and tokens follow the mapper's reading of 05, which defines no token kinds or coverage rules.
- Recorded `ai` envelopes include older wire fields. Paths not in today's schema were ignored.
- Time to `result` under the stream-equals-buffer rule is not testable here.
