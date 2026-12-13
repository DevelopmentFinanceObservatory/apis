# Answer projection

## Verdict

Partly holds. The consumers read 401 distinct members of today's resolve response and stream. 386 map to the v2 answer or to another v2 route, 1 is dropped on purpose and 14 have no place. A mapper written here projects all 947 recorded responses, and 649 (68.5%) project with no loss. With the 8 small members added, 858 (90.6%) do. What blocks the rest is two shape decisions (series codes, group facts) and two engine changes (distinct candidate sentences, datasets for an ambiguous name). 05 states a cut rule for MCP text. It holds every recorded answer and a synthetic six-part answer under 2,000 characters.

## The claim

05 section 5 (`05-target-contract.md:291-379`) says the v2 answer has "about 120 fields in five levels, against 788 fields and 12 levels today" (line 339). The answer holds a status and one part per thing asked. Each part names a dataset, candidates or a refusal, with a sentence, assumptions, warnings, alternatives, open axes and a licence. 07 step 5 (`07-migration.md:156-161`) says a mapper over the kept engine produces it. It also says the stream has five events whose `result` equals the buffered body (05 lines 293 and 858). Nothing a consumer needs is lost beyond section 10 (05 lines 970-1028). The MCP adapter renders an answer in at most 2,000 characters (05 line 229). 07 line 101 sizes step 5 at 12.5 to 17.5 engineer-weeks.

## Method

Consumer reads were extracted from the read-only clones in three ways.

- Website and the TypeScript SDK: `ts_reads.mjs` uses the TypeScript 5.9 compiler. It records every property read whose declared type is a generated OpenAPI schema or a hand-written search type (`lib/search/types.ts`, `lib/search/searchClient.ts`). TypeScript was installed in the scratchpad, not in any repository.
- Python SDK, TypeScript SDK (untyped parsing) and `ai`: `grep_reads.py` parses Python with `ast` and TypeScript by pattern, in files that read resolve envelopes. A name is matched to every model of today's response with a field of that name. Twelve ambiguous names were settled by reading the line. 17 names were excluded as not resolve reads. Both lists are in `build_consumer_fields.py`.
- Every member was then classified by hand in `fields.py` as one of:
  - A: maps to a v2 answer member, named in `field-classification.csv`.
  - R: maps to another v2 route or header, one more call.
  - D: dropped on purpose, with the section 10 "Gone" entry.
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

- `mapper.py` maps one v1 envelope to the v2 answer and records what it could not carry. It fills the alternatives, open axes, licence, steps, details, severity, params and route, and caps each relation as 05 does.
- `run_projection.py` runs the mapper over every envelope. It finds every non-empty member present in each envelope and classifies it.
- `stress_mcp.py` builds a six-part answer from the six longest corpus parts.

The mapper uses placeholders. `release` and `as_of` are null. A dataset id is the v1 `spec_id`. An `ask` carries the v1 `data_query`. A scope `edit` names the v1 option id it applies.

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

`consumer-fields.csv` lists 978 consumer and member pairs with file and line: website 331, `ai` 238, Python SDK 214, TypeScript SDK 195. They cover 401 distinct members. `field-classification.csv` gives each member its class and its v2 target.

| Class | Members | Meaning                                               |
| ----- | ------- | ----------------------------------------------------- |
| A     | 266     | A v2 answer member                                    |
| R     | 120     | Another v2 route or header, one more call             |
| D     | 1       | Dropped on purpose, section 10 entry cited            |
| G     | 6       | Neither, needs a shape change                         |
| g     | 8       | Neither, one optional member or warning code fixes it |

By consumer, counting each pair:

| Consumer       | Pairs | A   | R   | D   | G   | g   |
| -------------- | ----- | --- | --- | --- | --- | --- |
| website        | 331   | 219 | 110 | 0   | 1   | 1   |
| `ai`           | 238   | 169 | 54  | 1   | 6   | 8   |
| Python SDK     | 214   | 155 | 55  | 0   | 4   | 0   |
| TypeScript SDK | 195   | 151 | 41  | 0   | 3   | 0   |

Of the 120 R members, 37 go to route 6 (the definition), 35 to route 7 (options), 28 to version facts (routes 8 and 10) and 12 to route 14 (node details). The other 8 go to headers, routes 1, 5, 10 and 15, and `get_skill`.

One member is dropped.

| Member                    | Read by | Section 10 entry                       |
| ------------------------- | ------- | -------------------------------------- |
| `ResolvedSpec.confidence` | `ai`    | Gone: Answer confidence (part of I-27) |

`ai` prints it in its text (`ai/services/data-mcp/src/data_mcp/search/digest.py:720`). `ResolvedSpec.equivalent_readings` has no reader and goes under Gone: Equivalent readings in the answer.

The 14 gaps, with a reading line and the smallest change:

| Gap                                                          | Read at                                                                                                                              | Smallest change                                                                      |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `EntityGroup.left_out`, `.sum_differs`, `.total`             | `ai/services/harness/src/harness/plan/search/groups.py:72-77`, `sdk/python/src/dfo/_datasets/dataset.py:1783`                        | Warnings `members_left_out` and `group_total_differs`, and the total as a token node |
| `ResolvedStatVars.source_codes`, `SourceCode.code`, `.exact` | `website/src/lib/search/view.ts:1357`, `sdk/python/src/dfo/_search/structured.py:193`, `sdk/typescript/src/search/structured.ts:179` | Tokens of kind `code` for publisher series codes                                     |
| `ResolvedFacet.selection`, `.account`                        | `website/src/lib/search/view.ts:1319`, `ai/services/harness/src/harness/plan/search/envelope.py:472`                                 | Warning `unit_per_series`, and a source token origin                                 |
| `ResolvedStatVars.sums_components`, `.splices_components`    | `ai/services/harness/src/harness/plan/search/envelope.py:454-455`                                                                    | Warnings with those codes                                                            |
| `Slot.expansion`, `SlotExpansion.added`                      | `ai/services/data-mcp/src/data_mcp/search/answer.py:234`                                                                             | Assumption code `expanded_to_children`                                               |
| `ParsedSource.polarity`                                      | `ai/services/data-mcp/src/data_mcp/search/digest.py:215`                                                                             | Source token origin `excluded`                                                       |
| `NoData.elected_count`                                       | `ai/services/data-mcp/src/data_mcp/search/digest.py:741`                                                                             | State it in the refusal `detail`                                                     |

Name-matched rows in `consumer-fields.csv` can attribute a read to the wrong model. Every gap above was checked at a typed read or by reading the line.

### Corpus

947 unique envelopes: 651 offline replays, 248 from `ai`, 26 from the website, 22 from the SDK.

| Answer kind                 | Envelopes |
| --------------------------- | --------- |
| Has a definite part         | 342       |
| Has a candidates part       | 14        |
| Has a no_data part          | 567       |
| Has an unsupported part     | 3         |
| Multi-part (2 to 4 parts)   | 79        |
| A part asks a computation   | 44        |
| Declined, requires analysis | 7         |
| Declined, out of scope      | 13        |
| Catalogue question          | 13        |

By door: raw text 622, parsed parts 255, dataset resubmit (edits) 66, unknown 4.

The offline replays are skewed. 539 of 651 are all no_data, and 445 parts fail with `variable_not_resolved`, because the offline graph has few measures. No envelope has more than four parts or more than three candidates in a part.

### Projection

Measured by `run_projection.py` (`projection-results.json`, per case in `projection-cases.csv`).

- No loss beyond the dropped list: 649 of 947 (68.5%). Excluding offline replays: 24.7%.
- No loss once the 8 small (g) members exist: 858 of 947 (90.6%). By source:
  - offline 649 of 651
  - website 26 of 26
  - `ai` 168 of 248
  - SDK 15 of 22
- The member lost most often is `ResolvedFacet.account` (20.3% of envelopes). Next come `NoData.elected_count` (6.7%), `EntityGroup.total` (5.9%) and `ResolvedStatVars.sums_components` (4.5%).
- The mapper fills the restored members. 376 parts have alternatives (1,530 entries: scope 1,211, measure 178, related 139, nearest 2). 67 parts have open axes, 312 a licence, 44 steps and 393 members with `exact` and `digest`. 871 parts have a warning with a severity. 4 parts have `alternatives_truncated`. No recorded envelope has a `route`, so the mapper fills the Studio offer and no case exercises it.

| Size                 | v1 median | v1 max  | v2 median | v2 max |
| -------------------- | --------- | ------- | --------- | ------ |
| Bytes (compact JSON) | 4,430     | 409,534 | 1,857     | 25,816 |
| Object keys          | 178       | 19,606  | 57        | 926    |

Case classes v2 cannot express, with the count of envelopes and one example:

| Case                                               | Envelopes | Example                                                  | Smallest change                                        |
| -------------------------------------------------- | --------- | -------------------------------------------------------- | ------------------------------------------------------ |
| A `no_data` reading has an elected count           | 63        | `corpus/agricultural-land-kenya`                         | State it in the refusal `detail`                       |
| Group left-out members, a differing sum or a total | 58        | `ai: aggregate-average-oda-kenya`                        | Two warning codes and the total as a token node        |
| Publisher series codes                             | 28        | `ai: aggregate-cumulative-debt-flows-china-kenya`        | Tokens of kind `code`                                  |
| A name is ambiguous and the engine gives no re-ask | 3         | `sdk/python/tests/data/search-two-places.json`           | The engine resolves each choice to a dataset           |
| Candidates whose sentences are identical           | 2         | `corpus/cand-r3` ("Ethiopia's GDP, 1960 to 2024." twice) | Require distinct candidate sentences, an engine change |

The Congo case maps. 05 says "Ambiguity, of a name or of a measure, is `candidates`: every candidate names its dataset" (line 295). Today the engine answers a name ambiguity as `no_data` with reason `entity_ambiguous`, and it offers re-asks, not datasets. The mapper maps each re-ask to an `edit` alternative with `ask` (`corpus/ent-congo-ambiguous`). It cannot produce candidates from it. Three SDK test envelopes name an ambiguity with no re-ask, so no member has the choices. Either the engine resolves each choice to a dataset (engine work inside step 5), or the refusal carries one `ask` per choice.

Two `ai` recordings have a definite part without a sentence. They are older wire versions and break I-23. This is not a problem with the v2 shape.

### MCP text

05 line 229 states what an answer shows and the order of the cut. 05 line 223 says the page keeps the first alternative of every relation and the active option of every scope axis. `mapper.render_mcp` implements both, with data text fenced in `«»`.

- Stated rule, warnings in full: median 734 characters, 90th percentile 1,104, maximum 7,317 (`ai: share-nigeria-education-health-of-total-aid`, three parts). 6 answers exceed 2,000.
- With the cut: maximum 1,997, none over. 941 need no cut, 4 need only warnings as codes and 2 also need the assumption and departure details left out.
- Synthetic six-part answer from the six longest corpus parts: 7,406 characters under the stated rule, 1,820 after the cut (`stress-mcp-six-parts.txt`). It needs the last step, so one part keeps only its status, dataset id and counts.

The cut, applied in order until the text fits:

1. Warnings as codes.
2. Assumption and departure details left to `structuredContent`.
3. Candidate sentences as dataset ids.
4. Departures as one line of codes.
5. Sentences cut at 160 characters.
6. Assumptions capped at three per part.
7. Later parts that do not fit become one line: status, dataset id and counts.

The mapper also reduces alternative labels to a count at step 3. 05 does not place alternatives in the order. Step 7 breaks the promise that every part shows its sentence and assumptions. Six long parts cannot fit in 2,000 characters otherwise.

### Stream

Today's engine has 14 event types (`src/search/engine/events.py`). The website's handling of every event is in `website/src/components/organisms/DataSearch/useSearchRun.ts:559-760`.

| v1 event                                                           | Line               | Website draws                                                                       | v2 carrier                                                           |
| ------------------------------------------------------------------ | ------------------ | ----------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `interpretation`                                                   | 62                 | The part skeleton from `variables` (:648)                                           | `interpretation`, with every part's question                         |
| `frame`, `shape`                                                   | 78, 105            | Nothing, a deliberate no-op (:674-676)                                              | None needed                                                          |
| `sentence`                                                         | 147                | Early heading per part (:677, `DataSearch.tsx:1321`)                                | `part`                                                               |
| `step`                                                             | 170                | "N of M parts resolved" and the single-part phrase (:657, `resultNotes.ts:275-308`) | Count of `part` events (section 10, Changed)                         |
| `response`                                                         | 221                | The answer (:684)                                                                   | `result`                                                             |
| `route`                                                            | 192                | The Studio offer (:645)                                                             | `route` on the answer and on `interpretation`                        |
| `slot_options`, `entity_options`, `facet_options`, `place_options` | 229, 265, 322, 359 | Picker counts, and the source list that replaces the `sources` of a part (:562-610) | Route 7 on picker open (section 10, Changed)                         |
| `observations`                                                     | 426                | The preview chart rows (`hydrate.ts:29,44`)                                         | The version's `preview`, read after the answer (section 10, Changed) |
| `done`                                                             | 525                | Late warnings and departures merged into parts, phase done (:729)                   | `result`, which must wait for them                                   |
| `error`                                                            | 570                | The error (:754)                                                                    | `error`                                                              |

Five events send the skeleton, the sentence of every part, the answer and errors. Section 10 names the replacement for the preview rows, the step phrase and the prefetched options: the version's facts after the answer, the count of `part` events and route 7.

"`result` equals the buffered body" does not hold on today's stream. `response` leaves `observations` empty. `done` later carries `late_departures` (modelled values, places refused) and warnings (`events.py:426-446`, `498-560`). 05 line 858 sends `result` after the observation read, so the equality holds when `result` waits for them.

The offline replays do not request observations, so the cost to time-to-`result` is not testable here. Testing it needs the eval corpus run against the live graph with observations on, timing `response` against `done`.

### The step 5 estimate

07 line 101 sizes step 5 at 12.5 to 17.5 engineer-weeks. The mapper is 541 lines up to its MCP renderer, and it maps all 947 envelopes. The rest of step 5 is larger than the mapper.

- The 14 gaps need design decisions before the consumers can move. The ambiguous-name case needs engine work.
- Consumers read 978 member sites, and 120 of the members move to other routes. Every R read in the website becomes a call to routes 6, 7, 8 or 14. The website alone reads 331 members.
- Stream equals buffer needs `result` to wait for the observation read. The website draws its preview chart from the version.

These are counts from the files, not a measurement of effort.

## What changes in the design

05 has every member the consumers read except the 14 gaps. These changes close them.

05 section 5, table row "token". Add the kind `code` for a publisher series code, and the origin `excluded` for a source the words excluded.

05 section 5, warning codes. Add `members_left_out`, `group_total_differs`, `unit_per_series`, `sums_components` and `splices_components`, with the members left out in `params`. Add the group's published total as a token node.

05 section 5, assumption codes. Add `expanded_to_children`, with the children added in `value`.

05 section 5, refusal. A `no_data` refusal states the count of readings DFO elected in `detail`.

Engine, inside step 5. A name ambiguity returns `candidates` with a dataset each, and candidate sentences are distinct.

## Limits

- Name-based extraction for the Python SDK and `ai` can attribute a read to the wrong model. Gaps were checked by hand, but A, R and D rows for those consumers were not.
- The `ai` scan covers its core search readers, not every file in `ai`. Those readers are data-mcp `search/`, harness `plan/search/`, planner run and source reads, discovery, and the Studio resolver.
- The corpus has no answer over four parts and few candidates parts (14). 539 of 651 offline replays are no_data.
- R rows follow 05 and were not run against a v2 service, because none exists. The mapper produces no route 7 item and no node detail.
- The mapper's edits name the v1 binding or option id they apply, its dataset ids are v1 ids and its `ask` is the v1 `data_query`. Its licence has a label and no `url`, because v1 has none. Coverage, preview and tokens follow the mapper's reading of 05, which defines no token kinds or coverage rules.
- The `about` of a measure alternative is the labels of its defining axis values, and the `about` of a related measure is the measure's graph id. Both are the mapper's reading, because v1 has no definition text.
- Recorded `ai` envelopes include older wire fields. Paths not in today's schema were ignored.
- Time to `result` under the stream-equals-buffer rule is not testable here.
