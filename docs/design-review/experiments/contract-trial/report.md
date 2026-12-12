# OpenAPI document for /v2 (C1)

## Verdict

`fails`. Three of the four fail conditions tripped, and the fourth is half met.

- **(a) tripped.** The document passes OpenAPI 3.1 validation, but only after 66 guesses about shapes 05 does not define.
- **(b) tripped.** Four examples in 05 contradict its own field tables or rules.
- **(c) tripped.** `next` has two shapes. The 304 rule clashes with the no-store class. A dataset reference has two shapes.
- **(d) did not trip as worded.** All 48 problem codes that 05 names are in appendix C, and none has a different status or action. But appendix C gives no action for 7 of them, and neither status nor action for 2.

Every fix is a sentence-level edit to 05 or appendix C. The six concepts and 20 routes need no change.

## The claim

05 section 1 says "One OpenAPI 3.1 document at `/v2/openapi.json` describes every route, stream and problem code". Section 7 says "Every route declares its codes in OpenAPI" and "Request schemas are closed". Section 4 gives the 20 core routes and their cache classes. Section 5 gives the field tables and examples. Section 7 says "The code table in `appendix-c-codes.md` lists every code with its status and action."

## Method

I read 05 in full, appendix C, and the agent rules. I read no other design document.

I wrote the OpenAPI 3.1 document `openapi.yaml`:
- It has the 20 core routes, `POST /v2/mcp` with its seven tools, and a `GET /v2/mcp` that answers 405.
- Every operation has `x-route`, `x-cache-class`, `x-caller`, `x-reads-headers` and `x-problem-codes`.
- It has a code registry (`x-problem-registry`) and closed component schemas.
- Every guess carries `x-undefined-in-05: true` and an `x-note`.

`check_examples.py` does the rest:
- It extracts every `{...}` span from the fenced blocks of 05, plus the JSON in inline code spans.
- It turns elisions into recorded empty objects and arrays. Errors that fall on an elided part count as elision, not failure.
- It pads elided ids such as `spec_5b0e...` with zeros so the id patterns still apply.
- It validates each example with `jsonschema` 4.26.0 (Draft 2020-12) against the schema of the route it illustrates.
- It also audits the codes: the registry against appendix C, the codes 05 names, and whether every route declares the status of each code it lists.
- It writes `example-results.json`.

Run from `/home/user/apis`:

```
/home/user/apis/.venv/bin/python docs/design-review/experiments/contract-trial/check_examples.py
/home/user/apis/.venv/bin/python docs/design-review/experiments/contract-trial/check_examples.py --list
uvx --from openapi-spec-validator openapi-spec-validator docs/design-review/experiments/contract-trial/openapi.yaml
```

`openapi-spec-validator` is not installed in the repository interpreter. It ran through `uvx` (version 0.9.0).

Start 2026-12-12T21:25:30Z, end 2026-12-12T21:36:17Z, about 11 minutes wall clock. The machine was shared.

A file `tasks.md` also sits in the output directory, dated 21:28. I did not write it.

## Results

### The document

`openapi.yaml: OK` under openapi-spec-validator 0.9.0. It has 20 `x-route` operations plus MCP. Each of the 22 operations declares a status for every code it lists, so the route audit in `example-results.json` shows none uncovered.

There are 66 `x-undefined-in-05` marks:
- 17 whole schemas: Token, AnswerStep, NextRequest, DeriveStep, DefinitionDerived, Citation, CardSelect, CardPatch, ServiceDocument, NodeDetail, NodeBatch, NameLookup, MemberPage, SseAccepted, SseInterpretation, McpToolCallParams, McpGetDataResult.
- 32 members.
- 15 route-level items: statuses, parameters, file forms.
- 2 code assignments.

### Examples

47 example checks ran over 45 extracted JSON values. The MCP result and the inline page were each checked twice.

- 43 valid.
- 3 invalid.
- 1 skipped: the stream `result` event at line 421 is elided whole.
- 0 unparseable. The definition grammar at line 270 parses once its trailing annotations are stripped.

| 05 line | Route | Result | Fault in |
| --- | --- | --- | --- |
| 75 | 3, quickstart answer | invalid: `/parts/0` has no `sentence`, but section 5 says "A definite part always has a sentence (I-23)" | example |
| 126 | MCP `get_data` structuredContent against the version facts | invalid: `version`, `expires_at` and `assumptions` are not facts members, and `files.csv` is a string, not `{href,...}` | rule: section 4 says structuredContent "contains the JSON the text was rendered from" |
| 547 | 19, 412 problem | invalid: member `current` is not in the problem member list of section 7 | field list |
| 255 | 6, dataset | valid by schema, but contradicts Retention rule 1 (see B4 below) | example |

All other examples are valid. They are listed in `example-results.json` and come from sections 3, 5 and 6, journeys (a) to (i), plus the inline input forms, node, page, job result and page-list body.

### Codes

- 05 names 48 problem codes. All 48 are in appendix C, and none has a different status or action there.
- Appendix C "New in v2" gives no action for `version_replaced`, `card_withdrawn`, `route_removed`, `precondition_required`, `capacity_exhausted`, `model_unavailable` and `upstream_unavailable`.
- It gives neither status nor action for `edit_changes_shape` and `select_limit_exceeded`.
- So 05's sentence "lists every code with its status and action" is untrue for these 9.
- 44 appendix-only codes have no route in 05: 20 derive rules decidable from the definition, 15 found by the build, 3 role rules, 3 card rules and 3 others. I assigned them to routes by guess (`x-problem-codes-guessed`).

### Gaps and contradictions, worst first

1. **`next` has two shapes (c).**
   - Where: section 5, "`next` is the one list of follow-ups", and the level-3 row `action, method, href, body`. Against section 7, "`next` (a ready request)", and the 410 example in section 6 (h), `"next":{"method":"POST",...}`.
   - The problem: a list in answers and facts, one object in problems. The refusal shares problem members "so one parser reads both", so its shape is undecidable. `next.action` also holds tool names (`get_data`, `run_steps`) while `action` everywhere else is `retry|fix|stop`.
   - Smallest edit: make `next` a list everywhere and rename the member to `tool`.
2. **Presence of members is undefined (a).**
   - Where: section 5 tables.
   - The problem: 05 never says which members are always present, or whether an empty value is omitted, `null` or `[]`. Only I-23, I-25, "code and action" and "Every node names its origin" fix any of it. An SDK cannot tell "absent" from "none".
   - Smallest edit: one presence rule in section 7.
3. **`get_data` structuredContent is a shape of its own (b, c).**
   - Where: section 3, line 126. Against section 4, "`structuredContent` contains the JSON the text was rendered from", and section 5, "The facts never change, so they have neither" (`kept`, `expires_at`).
   - The problem: hosts and agent authors get an undocumented shape.
   - Smallest edit: define it as the facts plus `kept` and `expires_at`, and fix the example.
4. **Derive step grammar (a).**
   - Where: section 5, "Operations are seven ... `compare` takes `operation` ... `share` takes `operation`".
   - The problem: only `rank` and `share` have arguments, and only by example. `aggregate`, `growth`, `compare`, `join` and `filter` have none. Request schemas are closed, so every guess becomes `request_invalid`.
   - Smallest edit: a table of arguments per operation.
5. **Card request schema (a).**
   - Where: section 5 Card, "`select` order and the limits of I-66 apply".
   - The problem: undefined are the writable members, the `select` grammar, and what `line`, `table`, `key_number` and `note` need. So are whether `published` and `listed` can be set on create, and where `expand=items` puts drawn items.
   - Smallest edit: a writable-members sentence and a `select` table.
6. **The text edit's echoed `set` has no member (a).**
   - Where: section 6 (b), "returns an answer of one part that echoes the `set`".
   - The problem: the part row has no `set` or `edit` member. Also undefined is whether an impossible text edit is a `200` refusal or a `422`, when section 9 says "refusals of dataset writes are a `422`".
   - Smallest edit: add `edit` to the part, and state the status.
7. **The quickstart curl may be refused (a).**
   - Where: section 3, "The body is empty or `{}`", and `curl -L -d '{}'`.
   - The problem: `curl -d` labels the body `application/x-www-form-urlencoded`. Section 7 says request schemas are closed. 05 does not say route 8 ignores the body's type.
   - Smallest edit: "The body is ignored whatever its Content-Type."
8. **304 against no validator (c).**
   - Where: section 4, "Every `GET` answers `304` on `If-None-Match`". Against the cache table, no-store "Validator: none".
   - The problem: routes 3, 12, 11 (file), 17 (`owner=me`) and 18 (unpublished) are GETs with no validator.
   - Smallest edit: limit the rule to the stored and short classes.
9. **Service document shape (a).**
   - Where: section 3, "`GET /v2` returns the current release, counts, example questions, the formats, the part caps and the limits per tier".
   - The problem: no member names. `catalogue_question` sends clients there.
   - Smallest edit: list the members.
10. **Version facts members (a).**
    - Where: section 5 Version, `"dimensions":[...],"trace":{...}` and "paged with `page_token`".
    - The problem: undefined are the preview row shape, `dimensions` (needed to build cards), `trace`, `inputs`, `resolved_periods` and the `citation.level` values. So are the member carrying the next series page token, and whether `changed` is part of the stored facts.
    - Smallest edit: a facts field table like the answer's.
11. **Node routes 13 to 15 (a).**
    - Where: section 5 Node, "every mode has a fixed item shape".
    - The problem: none is given. Missing are the name-lookup entry members, the browse-root count, the detail members, the members-by-relation item, and the count for `relation=variable`.
    - Smallest edit: a node field table.
12. **Dataset `expires_at` (b).**
    - Where: section 5 Dataset example, `"expires_at":"2027-01-01T03:10:00Z"` (30 days after the build). Against Retention rule 1, the definition "expires 12 months [A] after its last version request".
    - Smallest edit: define the member and correct the example.
13. **Dataset reference shape (c).**
    - Where: section 5, `"dataset":{"id":...,"href":...}` in a part. Against section 6 (i), `"candidates":[{"dataset":"spec_31c0..."}]`.
    - Smallest edit: say candidate `dataset` is a ref.
14. **PATCH and DELETE success (a).**
    - Where: routes 19 and 20.
    - The problem: no success status or body. For PATCH it is also unclear whether a new `ETag` comes back.
    - Smallest edit: one sentence.
15. **Problem member `current` (b).**
    - Where: section 6 (g), `"current":"\"r2\""`, against the section 7 member list.
    - Smallest edit: add it to section 7.
16. **Per-route codes (a).**
    - Where: section 7, "Every route declares its codes in OpenAPI".
    - The problem: 05 assigns codes to routes only in prose, and 44 appendix codes have no route.
    - Smallest edit: a route column in appendix C.
17. **File forms on 13 and 18 (a, c).**
    - Where: route 18 `format=png` and route 13 `kind=indicator&format=parquet`.
    - The problem: undefined whether these are bytes in a short or stored class, or a `302` that is no-store under I-61.
    - Smallest edit: state the status and class.
18. **Versions list item (a).**
    - Where: route 9, "with `since=cv_`, `kept` and `expires_at`".
    - The problem: the item shape is undefined, including whether its key is `version` or `id`.
19. **Anonymous build ceiling (c).**
    - Where: section 6 (c), "synchronous estimate (100,000 rows, 40 requests)". Against section 7, "An anonymous build stops at the synchronous estimate of 100,000 rows".
    - The problem: one says the ceiling is rows or requests, the other rows alone.
20. **`priority=background` (a).**
    - Where: section 7.
    - The problem: undefined whether it is a query parameter or a `Prefer` token.
21. **Old version id 308 (c).**
    - Where: section 4, "An old version id of a pinned version answers `308`". Against section 7, "An id that fails its grammar answers `404 not_found`".
    - The problem: the old id grammar is not given.
22. **MCP hints (c).**
    - Where: section 4 MCP tools.
    - The problem: `refine` and `get_data` are `read-only` but call routes 5 and 8, which store. `run_steps` calls the same routes and is `idempotent`.
23. **Smaller gaps (a).** These are:
    - stream `accepted` and `interpretation` payloads
    - types of `segment`, `value`, `asked`, `served` and the step members
    - the edge flood guard's code
    - where `deadline_exceeded` is raised
    - a 404 or 403 for another caller reading an unpublished card
    - `based_on` and the `kind` values
    - `warning.params`, which section 7 omits
    - section 5 Card naming only PATCH for `428`
    - coverage `from` and `to` as integers while series periods are strings

## What changes in the design

1. Section 5 Answer: replace "`next` is the one list of follow-ups." with "`next` is the one list of follow-ups, in an answer, a refusal, a problem and version facts. Each item is `{tool, method, href, body}`, where `tool` names the MCP tool that makes the same request." In the level-3 table, replace `action, method, href, body` with `tool, method, href, body`. In section 7, replace "`next` (a ready request)" with "`next` (a list of ready requests, as in the answer)". In section 6 (h), write `"next":[{"method":"POST","href":"/v2/datasets/spec_c13e.../versions"}]`.
2. Section 7, new paragraph after Naming: "**Presence.** A response omits a member that has no value. These are always present: answer `release`, `question`, `status`, `parts`; part `index`, `status`; refusal and problem `code`, `action`; version `id`, `dataset`, `built_at`, `coverage`, `series`, `series_total`, `files`; job `id`, `status`; card `id`, `kind`, `revision`."
3. Section 3 example: add `"sentence":"Official development assistance from Germany to Kenya, 2022, in current US dollars, from OECD DAC2a.",` to part 0.
4. Section 4 MCP tools: replace "`structuredContent` contains the JSON the text was rendered from." with "`structuredContent` is the body of the last route the tool called. For `get_data` on a version that is the version facts, with `kept` and `expires_at` added from the versions list." Rewrite the section 3 example to that shape (`id`, `dataset`, `files.csv.href` as an absolute URL).
5. Section 5 Dataset: add after the dataset example "A dataset's `expires_at` is when its definition expires." In the example, change the dataset-level value to `"2027-12-02T03:10:00Z"`.
6. Section 5 Dataset: after "Operations are seven ...", add a table "Operation | Arguments | Types and defaults" with one row per operation. 05 supplies only `rank: input, by, order, limit, period` and `share: input, of, by, operation`. The other five rows are for the owner to write.
7. Section 5 Card: add "A card's writable members are `kind`, `title`, `text`, `source`, `select` and `items`. `published` is set by the owner and `listed` by a first-party token. Any other member in a create or patch refuses `request_invalid`." Then add a `select` table with its members, types and limits.
8. Section 5 Card: add "A revise answers `200` with the card and its new `ETag`. A withdraw answers `204`." Replace "A `PATCH` without it answers `428 precondition_required`." with "A `PATCH` or `DELETE` without it answers `428 precondition_required`."
9. Section 6 (b): replace "returns an answer of one part that echoes the `set`." with "returns an answer of one part whose `edit` holds the `set` it applied. A text edit the dataset cannot serve is a `200` answer whose part has a `refusal` with the code and alternatives the `422` would carry." Add `edit` to the part row.
10. Section 3: replace "The body is empty or `{}`." with "The body is ignored whatever its `Content-Type`, so `curl -d '{}'` works."
11. Section 4 cache classes: replace "Every `GET` answers `304` on `If-None-Match`." with "Every `GET` in the stored and short classes answers `304` on `If-None-Match`. A no-store response carries no validator."
12. Section 5 table: replace the candidate fields "dataset, sentence, reason, assumptions, warnings" with "dataset (a dataset ref), sentence, reason, assumptions, warnings". In section 6 (i), write `"dataset":{"id":"spec_31c0..."}`.
13. Section 7 Problems: replace "`next` (a ready request) and `trace_id`" with "`next`, `current` (the current `ETag`, on `412`) and `trace_id`".
14. Section 3: replace "`GET /v2` returns the current release, counts, example questions, the formats, the part caps and the limits per tier." with "`GET /v2` returns `{release, stability, counts, examples, formats, caps, limits}`. `caps` has `question_chars`, `parts` and `candidates`, and `limits` has one object per tier with the four figures of section 7."
15. Section 5: give the version facts and nodes field tables in the form of the answer table, covering `preview`, `dimensions`, `trace`, `citation`, `inputs`, `resolved_periods`, `changed`, `next_page_token`, the name-lookup entry, the browse root, node detail and the member item. Add "Each item of the versions list has the members of `newest_version`."
16. Section 4: add "`format=png` on route 18 and `kind=indicator&format=parquet` on route 13 answer `302` to a stored object and are `no-store`, as for files."
17. Section 7 Limits: replace "An anonymous build stops at the synchronous estimate of 100,000 rows" with "An anonymous build stops at the synchronous estimate of 100,000 rows or 40 source requests". Replace "`priority=background` on the version request" with "the query parameter `priority=background` on the version request".
18. Section 4 MCP tools: change the hints of `refine` and `get_data` from `read-only` to `idempotent`.
19. Appendix C, New in v2: give every entry its status and action, for example "`edit_changes_shape`: 422, fix" and "`select_limit_exceeded`: 422, fix". Add the action to the 7 entries that have only a status. Add a "Routes" column, so that "Every route declares its codes" has a source.

## Limits

- Requiredness and closure were set from 05's wording. An implementer could read "about 90 fields" as open objects. In that case the 3 strict failures would fall to 1, the missing sentence.
- I assigned codes to routes by reading prose. The assignment is not checked against code.
- The MCP JSON-RPC layer is not modelled beyond tool names and the one example result.
- Ten statements in the prose (`expires_at` and the like) cannot be caught by schema checks, and I checked them by reading. A semantic check would need fixtures from a running service.
- Files: `/home/user/apis/docs/design-review/experiments/contract-trial/openapi.yaml`, `/home/user/apis/docs/design-review/experiments/contract-trial/check_examples.py`, `/home/user/apis/docs/design-review/experiments/contract-trial/example-results.json`.
