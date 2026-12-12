# Proposal B: job-first, consumer-led

Labels on latency figures: [M] measured (source named), [E] estimated from structure, [A] assumed. Evidence ids follow `02-needs.md`, `03-problems.md`, A16, A17 and A18.

## 0. Thesis

1. Design from four jobs: an agent answers a data question, a developer fetches a table in a script, the website shows an interpretation and a chart, and a reader opens a shared result a year later. Each job gets one round trip on its happy path.
2. Everything a caller holds is a server-held, immutable, content-addressed resource that works on any instance: answer (`ans_`), dataset (`spec_`, `ops_`), version (`cv_`, `ocv_`), job (`job_`), card, share. The MCP server and the SDK keep no state of their own.
3. Task shape comes from three mechanisms on a small set of nouns, never from new nouns: `include=` expansions on creates, `Prefer: wait=N` on anything that may build, and `Accept` to pick a table format or an agent-sized text view.
4. A refinement is a new answer made from an old one (`POST /v2/answers` with `from`). A computation is a dataset made of steps (`POST /v2/datasets` with `steps`). Rebuilding either on newer data is `POST .../versions`. One build verb serves base and computed data.
5. Every version's canonical table is kept. There is no pin, no tier and no expiry for callers to manage; only takedown removes data, and it answers 410 with the replacement.
6. The agent is the first-class caller. The MCP adapter lives inside the API process (six tools, each one application call). Every resource has a `brief` view of at most 2,000 characters, served as JSON or `text/markdown` from one renderer.
7. Public policy (keys, owners, limits, cache headers, problems) lives in the API, which the load balancer exposes directly at `api.developmentfinance.org/v2`. The website gateway is deleted.
8. 44 routes replace 87. A caller learns three concepts (answer, dataset, version) to go from a question to rows.
9. Latency comes from: an `accepted` event before any upstream call, answers shared across instances through Postgres and the edge, bounded and hedged graph reads, facts computed once at build time, long polls in place of poll loops, warm instances with CPU always allocated, and builds on their own service.
10. Rewrite or refactor: rewrite the contract, the edge and policy layer, the answer projection, the MCP adapter and the SDK core. Refactor the Search engine, materialisation, facet election, units, the analysis engine, Graph, Presentation storage and the shared libraries. Delete the website gateway, the ai repo's data, analysis and presentation MCP services, and spec-kit as a separate repository. Section 9 (D14) gives the reasons and what would change my mind.

## 1. Quickstart

### A new developer, ten minutes, plain HTTP

```
$ export DFO_KEY=dfo_live_...        # created at developmentfinance.org/account, or POST /v2/me/keys
$ curl -s https://api.developmentfinance.org/v2/answers \
    -H "Authorization: Bearer $DFO_KEY" -H "Content-Type: application/json" \
    -d '{"question":"ODA from Germany to Kenya since 2015"}'
```

```
{"id": "ans_7c1e04b2a9d34f0e8b6a1c55e0f2d913", "status": "definite",
 "sentence": "Official development assistance from Germany to Kenya, 2015 to latest, current US dollars, OECD DAC2a.",
 "parts": [{"n": 1, "status": "definite", "dataset": "spec_3f0a9c1e7b2d48a6905e1f4c2b7d8e60",
   "assumptions": [{"code": "unit_default", "text": "Current US dollars, the source's own unit."}],
   "next": [{"title": "Get the table", "method": "POST",
             "href": "/v2/datasets/spec_3f0a9c1e7b2d48a6905e1f4c2b7d8e60/versions"}]}],
 "links": {"self": "/v2/answers/ans_7c1e04b2a9d34f0e8b6a1c55e0f2d913"}}
```

```
$ curl -s -X POST https://api.developmentfinance.org/v2/datasets/spec_3f0a9c1e7b2d48a6905e1f4c2b7d8e60/versions \
    -H "Authorization: Bearer $DFO_KEY" -H "Accept: text/csv" -H "Prefer: wait=30"

HTTP/1.1 200 OK
Content-Type: text/csv; charset=utf-8; header=present
Content-Location: /v2/datasets/spec_3f0a.../versions/cv_91d2.../table?format=csv
Content-Digest: sha-256=:q3Jw...=:
Link: </v2/datasets/spec_3f0a.../versions/cv_91d2...>; rel="describedby"

year,provider,recipient,indicator,value,unit,source,status
2015,Germany,Kenya,Official development assistance,301.2,USD millions current,OECD DAC2a,
...
```

Two calls, three concepts. The `Content-Location` is the citable, immutable address of those bytes. With the Python SDK the same job is `dfo.ask("ODA from Germany to Kenya since 2015").table()`.

### A new agent, first tool calls

The MCP server is at `https://api.developmentfinance.org/v2/mcp`. Its instructions load the `dfo` skill on demand. The first call most agents make:

```
{"jsonrpc":"2.0","id":1,"method":"tools/call",
 "params":{"name":"ask","arguments":{"question":"latest ODA from Germany to Kenya"}}}
```

```text
ODA from Germany to Kenya, current US dollars, OECD DAC2a.
Version spec_3f0a9c1e7b2d48a6905e1f4c2b7d8e60/cv_91d27a40c3e64e1b8f0d2a6c5e9b4f17 (kept; cite this).
1 series, 2015 to 2023. 2024 is held back as partly reported.
Latest: 2023, 412.6 million. First: 2015, 301.2. Lowest: 2016, 288.0. Highest: 2022, 455.1. Change since 2015: +37.0%.
Cite: OECD (2026), Creditor Reporting System, via DFO, cv_91d2.... Table: /v2/datasets/spec_3f0a.../versions/cv_91d2.../table?format=csv
Next: compute (growth, rank, share), chart, ask to change places, years or unit.
```

One tool call, one application call underneath, about 1,000 characters. The structured result carries the same facts as JSON.

## 2. Concept model and glossary

Fourteen concepts in all. A caller who goes from a question to rows learns three: answer, dataset, version.

| Concept   | What it is                                                                                                                                                                         | Id                                                                                        | Old names (given once)                                                |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| answer    | DFO's interpretation of one question at one release: status, sentence, parts, assumptions, departures. Immutable.                                                                  | `ans_` + 32 hex of SHA-256 over the canonical request, the release and the engine version | resolution, search response, envelope                                 |
| part      | One variable of a question inside an answer, with its own status (definite, candidates, no_data, unsupported)                                                                      | `n` within the answer                                                                     | part                                                                  |
| dataset   | A definition of data (what is measured, for whom, when, in what unit, from which source) with a computed id. A computed dataset is a definition made of steps over other datasets. | `spec_` (base), `ops_` (computed)                                                         | spec, definition, identity, derived frame, recipe                     |
| version   | The bytes a dataset held when built: a content-addressed table plus its facts, citation, licence and trace. Never expires.                                                         | `cv_` (base), `ocv_` (computed)                                                           | content version, snapshot, manifest, frame, rendering, artifact, head |
| table     | A representation of a version in one format and layout (CSV, Excel, Parquet, JSON, bundle)                                                                                         | URL of the version plus query                                                             | file, export, artefact, bundle, observations                          |
| facts     | What a version holds without its rows: coverage, unit in words, source, and per series first, latest, lowest, highest and change                                                   | part of the version                                                                       | series statistics, description, digest, summary                       |
| step      | One operation in a computed dataset: rank, aggregate, growth, share, compare, join, filter, sum, ratio                                                                             | `n` within the dataset                                                                    | verb, op, op-spec, analysis tree                                      |
| job       | Work that outlives a request: a large build, a long computation, a large model check                                                                                               | `job_` + 32 hex over the work's input identity                                            | operation                                                             |
| card      | A chart, table, key number, note or source block drawn from a version, with revisions                                                                                              | `cmp_` ULID                                                                               | component, intent                                                     |
| share     | A published set of cards under a short id, live (follows new versions) or fixed                                                                                                    | 8 characters                                                                              | share, slot, snapshot share                                           |
| entity    | Any node of the reference graph: place, organisation, group, indicator, source, code                                                                                               | its graph id (dcid)                                                                       | node, ref, dcid, StatVar (as a node)                                  |
| skill     | A guide for agents, matched to answers                                                                                                                                             | slug                                                                                      | skill                                                                 |
| problem   | Why a request failed or a part was refused, with an action: retry, fix or stop                                                                                                     | `code`                                                                                    | refusal, error, no_data reason, retry_mode                            |
| principal | Who is calling: a key, a signed-in user, a visitor, or anonymous. Owns cards and shares.                                                                                           | `key_`, `usr_`, `vis_`                                                                    | principal, caller, write token, API key                               |

Two smaller terms appear in bodies: a **note** is a non-fatal remark (old: warning), and a **release** (`rel_`) names the graph import an answer or version was made from. Neither has its own route.

Renames inside steps, so the wire vocabulary is the friendly one (A10 C21): `share_of` becomes `share`, `sum_of` becomes `sum`, `quotient_of` becomes `ratio`. Roles on the wire are `provider`, `recipient`, `place` (A10 C16; A11 section 8), with the graph property kept in the full view.

## 3. Route table

Base URL `https://api.developmentfinance.org/v2`. The load balancer also routes `https://developmentfinance.org/api/v2/*` to the same service so the website's pages stay same-origin; it is the same contract and is not documented separately.

Cacheability keys: **imm** `public, max-age=31536000, immutable` with strong `ETag`; **ptr** `public, max-age=60, stale-while-revalidate=600` with `ETag`; **rel** `public, max-age=300, stale-while-revalidate=86400`, `ETag` is the release; **priv** `private, no-store`; **none** not cacheable (writes).

| #   | Method | Path                                     | Purpose                                                                                                         | Cache                  | Sync or async                          |
| --- | ------ | ---------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------- | -------------------------------------- |
| 1   | GET    | `/v2`                                    | Capabilities and limits: formats, steps, ceilings, tiers, deprecations                                          | rel                    | sync                                   |
| 2   | GET    | `/v2/openapi.json`                       | The contract, including the event stream and the MCP tool schemas                                               | rel                    | sync                                   |
| 3   | GET    | `/v2/problems/{code}`                    | One problem code: meaning, action, statuses it can take                                                         | imm                    | sync                                   |
| 4   | GET    | `/v2/me`                                 | Principal, tier, limits and usage today                                                                         | priv                   | sync                                   |
| 5   | POST   | `/v2/me/keys`                            | Create an API key (signed-in user)                                                                              | none                   | sync                                   |
| 6   | DELETE | `/v2/me/keys/{key_id}`                   | Revoke a key                                                                                                    | none                   | sync                                   |
| 7   | GET    | `/v2/me/items`                           | My cards and shares; filter by kind, source, date, text                                                         | priv                   | sync                                   |
| 8   | POST   | `/v2/answers`                            | Ask, refine or choose: question, parts, dataset, or `from` an answer; JSON or SSE; `include=facts,preview`      | none                   | sync, streamed                         |
| 9   | GET    | `/v2/answers/{id}`                       | Read an answer                                                                                                  | imm                    | sync                                   |
| 10  | GET    | `/v2/answers/{id}/parts/{n}/options`     | Options for one slot (places, sources, units, years) with coverage                                              | imm                    | sync                                   |
| 11  | POST   | `/v2/datasets`                           | Make a dataset from a definition (names allowed), an edit of another dataset, or steps; `include=version,facts` | none                   | sync, or 202 job                       |
| 12  | GET    | `/v2/datasets/{id}`                      | Definition, sentence, citation, latest version, steps for computed datasets                                     | ptr                    | sync                                   |
| 13  | GET    | `/v2/datasets/{id}/members`              | Indicator members behind a definition, paged                                                                    | rel                    | sync                                   |
| 14  | POST   | `/v2/datasets/{id}/versions`             | Build or reuse the newest version; `Accept` a table format to get rows; `include=facts`                         | none                   | sync with `Prefer: wait`, else 202 job |
| 15  | GET    | `/v2/datasets/{id}/versions`             | Versions newest first; `after=cv_...` answers "is there newer, what changed"                                    | ptr                    | sync                                   |
| 16  | GET    | `/v2/datasets/{id}/versions/{cv}`        | One version: facts (brief) or everything (full). `{cv}` may be `latest`                                         | imm (ptr for `latest`) | sync                                   |
| 17  | GET    | `/v2/datasets/{id}/versions/{cv}/table`  | Rows: `format`, `layout`, `columns`, `totals`, `bundle`. `{cv}` may be `latest`                                 | imm (ptr for `latest`) | sync, streamed                         |
| 18  | POST   | `/v2/datasets/{id}/versions/{cv}:revoke` | Take down a version (operator scope)                                                                            | none                   | sync                                   |
| 19  | GET    | `/v2/jobs/{id}`                          | Job state and progress; `Prefer: wait=N` long poll                                                              | priv                   | sync                                   |
| 20  | POST   | `/v2/jobs/{id}:cancel`                   | Cancel                                                                                                          | none                   | sync                                   |
| 21  | POST   | `/v2/cards`                              | Create a card from a version or a dataset (live)                                                                | none                   | sync                                   |
| 22  | GET    | `/v2/cards/{id}`                         | Current revision                                                                                                | ptr                    | sync                                   |
| 23  | PATCH  | `/v2/cards/{id}`                         | Revise with `If-Match`; `{"data":"latest"}` redraws on newer data                                               | none                   | sync                                   |
| 24  | DELETE | `/v2/cards/{id}`                         | Withdraw                                                                                                        | none                   | sync                                   |
| 25  | GET    | `/v2/cards/{id}/revisions/{n}`           | One revision                                                                                                    | imm                    | sync                                   |
| 26  | GET    | `/v2/cards/{id}/revisions/{n}/table`     | The rows a revision shows, one per value drawn                                                                  | imm                    | sync                                   |
| 27  | POST   | `/v2/shares`                             | Publish cards, live or fixed                                                                                    | none                   | sync                                   |
| 28  | GET    | `/v2/shares/{id}`                        | Everything a share page needs in one read; `as_of=date` for history                                             | ptr (fixed: rel)       | sync                                   |
| 29  | PUT    | `/v2/shares/{id}`                        | Replace cards or mode with `If-Match`                                                                           | none                   | sync                                   |
| 30  | DELETE | `/v2/shares/{id}`                        | Withdraw                                                                                                        | none                   | sync                                   |
| 31  | POST   | `/v2/entities:resolve`                   | Names or a free text to ids, in batches; ambiguous names return choices                                         | none (safe)            | sync                                   |
| 32  | GET    | `/v2/entities`                           | Describe up to 100 ids (`ids=`)                                                                                 | rel                    | sync                                   |
| 33  | GET    | `/v2/entities/{id}`                      | One entity, with source documentation for sources                                                               | rel                    | sync                                   |
| 34  | GET    | `/v2/entities/{id}/related`              | Members, children, codes, datasets or indicators by `relation`, paged                                           | rel                    | sync                                   |
| 35  | GET    | `/v2/catalogue`                          | Counts, sources, browse roots, example questions; last good copy during a build                                 | rel                    | sync                                   |
| 36  | GET    | `/v2/catalogue/indicators`               | Every indicator as one file (Parquet, CSV) or paged JSON                                                        | rel                    | sync                                   |
| 37  | GET    | `/v2/coverage`                           | Years and places held for an indicator, place and year selection                                                | rel                    | sync                                   |
| 38  | GET    | `/v2/model`                              | The whole graph model for the current release in one document                                                   | rel                    | sync                                   |
| 39  | GET    | `/v2/model/search`                       | Search terms of the model                                                                                       | rel                    | sync                                   |
| 40  | GET    | `/v2/model/terms/{id}`                   | One term and its neighbours                                                                                     | rel                    | sync                                   |
| 41  | POST   | `/v2/model:check`                        | Check candidate definitions (up to 2,000 rows sync, more as a job)                                              | none (safe)            | sync, or 202 job                       |
| 42  | GET    | `/v2/skills`                             | Skills with front matter                                                                                        | rel                    | sync                                   |
| 43  | GET    | `/v2/skills/{id}`                        | One skill; `resource=path`, paged by `page_token`                                                               | rel                    | sync                                   |
| 44  | POST   | `/v2/mcp`                                | MCP endpoint (streamable HTTP) for the six tools below                                                          | none                   | sync, streamed                         |

Count: 44 routes. `GET /healthz` (liveness) and `GET /readyz` (readiness) sit outside `/v2` and outside the count.

### MCP tools and their mapping

Each tool is one application call in process. The description is the text the model reads.

| Tool        | Description given to the model                                                                                                                                                                                                                             | Application call (same as route)                               |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `ask`       | "Ask DFO a data question in the user's words, or pass parts you have split. Returns what DFO understood, each dataset's id, and for definite parts the facts of the newest version. Change one thing with `from` and `set`; pick a reading with `choose`." | #8 with `include=facts`, `Prefer: wait=25`                     |
| `get_data`  | "Get the facts of a dataset or version: coverage, unit, source, latest and other per-series figures, and table links. Pass a `job` to rejoin a build."                                                                                                     | #14 with `include=facts`, or #11 for an edit, or #19 for a job |
| `compute`   | "Rank, total, share, growth, compare, join or filter datasets. Pass all steps of a plan at once; refer to an earlier step as `#n`. Returns a new dataset you can chart or compute on."                                                                     | #11 with `steps`, `include=facts`                              |
| `chart`     | "Draw a line, bar, key number, table, note or source card from a version, or revise a card you made."                                                                                                                                                      | #21 or #23                                                     |
| `describe`  | "Explain any id a result printed: an entity, a dataset, a version, a problem code, or the catalogue."                                                                                                                                                      | #32, #12, #16, #3 or #35                                       |
| `get_skill` | "Load a guide. Start with `dfo`; answers name the source skills to load."                                                                                                                                                                                  | #43                                                            |

Tool results carry `text/markdown` from the brief view as text content and the brief JSON as `structuredContent`, with tool annotations `readOnlyHint` on `describe` and `get_skill` and `idempotentHint` on all six. The old tool names `search`, `run_steps` and `export_data` stay as aliases for six months; `export_data` maps to the table links already in every `get_data` result.

### Discipline that keeps a task-shaped surface small

1. **Fixed nouns.** Nine collections: me, answers, datasets, jobs, cards, shares, entities, catalogue and model, skills. A new collection needs a need id and the owner's agreement.
2. **Task shape only through three mechanisms.** `include=` (a closed list per create: answers `facts`, `preview`; datasets `version`, `facts`; versions `facts`), `Prefer: wait=N`, and `Accept`. An `include` calls the same application service as the separate route, and a CI test asserts that the embedded body equals the separate route's body.
3. **Two views per resource.** `brief` (default for agents and the SDK's printed form, at most 2,000 characters as markdown) and `full`. No free field masks.
4. **A route budget of 48.** Every route appears in the journey table (section 4) or the disposition table (section 6). CI fails on an undocumented route.
5. **One application call per MCP tool.** CI counts application calls per tool call on the eval corpus.

## 4. Journeys

Round trips count client-visible HTTP requests. Targets come from Q-01, Q-02, Q-15 and A18 section 5.

### Journey summary

| Job                                     | Round trips today                             | Round trips here                | Latency here (p50 / p95)                     | Target                          | Mechanism                                                                                                                         | Label                                             |
| --------------------------------------- | --------------------------------------------- | ------------------------------- | -------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| a. Ask, first event                     | 1                                             | 1                               | 0.15 s / 0.4 s                               | 0.3 / 0.5 s                     | `accepted` event sent after the cache lookup, before any upstream call; no gateway hop                                            | E                                                 |
| a. Ask, interpretation shown            | 1                                             | 1                               | 1.3 s / 2.3 s                                | 1.3 / 2.5 s                     | `interpretation` event when extraction lands (1.0 to 1.4 s [M])                                                                   | E                                                 |
| a. Ask, complete                        | 1                                             | 1                               | 3.5 s / 9 s                                  | 4 / 10 s                        | Jev binder in prod (A17); graph reads bounded at 2.5 s and hedged at 0.5 s (O1); extra passes started in parallel (O4)            | E                                                 |
| a. Ask, repeated wording                | 1                                             | 1                               | 0.15 s / 0.4 s                               | 0.2 / 0.5 s                     | answer stored in Postgres by content id, shared by every instance; permalinks served by the edge                                  | E                                                 |
| b. Refine                               | 1 to 3                                        | 1                               | 0.6 s / 2 s                                  | 0.6 / 2 s                       | `POST /v2/answers` with `from`; no model call (I-13, I-14); unchanged parts reused from the stored answer                         | E (today 0.65 / 2.0 s [M, A15])                   |
| c. Small table from a dataset           | 5 plus polls, 2 hosts                         | 1                               | stored: 0.3 s / 1.2 s; new build: 5 s / 15 s | 0.6 / 1.5 s; 5 / 15 s           | `POST .../versions` with `Accept: text/csv`, `Prefer: wait`; head served without a graph read when checked in the last 15 minutes | E                                                 |
| c. Small table from a question          | 6 plus polls                                  | 2                               | 3.8 s / 10 s                                 | none set                        | ask, then build                                                                                                                   | E                                                 |
| d. Large table (2 million rows)         | 5 plus polls                                  | 2 plus one per minute of build  | completion seen within 0.2 s                 | build + 1 s / + 3 s             | 202 job; long poll wakes on Postgres `NOTIFY`                                                                                     | E                                                 |
| e. Agent states a latest value          | 9 API calls in one tool call                  | 1 tool call, 1 application call | stored: 0.25 s / 1.2 s                       | 0.6 / 1.5 s                     | facts stored at build time; MCP adapter in process                                                                                | E                                                 |
| e'. Agent answers a question end to end | search + get_data: 2 tool calls, 10 API calls | 1 tool call                     | 4 s / 11 s (stored version)                  | Q-15: 2 calls                   | `ask` with `include=facts`; the build starts the moment a part is definite                                                        | E                                                 |
| f. Compute a three-step plan            | 3 to 6 plus polls                             | 1                               | 0.8 s / 3 s                                  | none set                        | whole plan in one `POST /v2/datasets`; inputs read from stored canonical tables                                                   | E (derived read 0.14 to 0.95 s today [M, A18 2d]) |
| g. Create a card                        | 2                                             | 1                               | 0.3 s / 1 s                                  | none set                        | one create, owner from principal                                                                                                  | E                                                 |
| g. Open a share                         | 1 + 2 per card                                | 1                               | edge 0.1 s; origin 0.4 s / 1 s               | one cacheable read (N-08)       | one document per share with every card's payload                                                                                  | E                                                 |
| h. Reopen a cited result a year later   | 1 to 6 (recovery ladder)                      | 1                               | edge 0.1 s; origin 0.3 s                     | zero unexplained changes (Q-05) | every version kept; ids stable; old ids alias                                                                                     | E                                                 |
| i. Act on a failure                     | client tables                                 | 0 extra                         | not applicable                               | Q-08: 100%                      | every problem carries `action` and `Retry-After` where relevant                                                                   | design                                            |

### a. Ask and get an interpretation, streamed and buffered

Streamed (the website):

```
POST /v2/answers HTTP/1.1
Host: developmentfinance.org            (path /api/v2/answers, same-origin)
Authorization: Bearer eyJhbGciOiJFUzI1NiJ9...   (visitor or user token from the website, 10 minutes)
Accept: text/event-stream
Content-Type: application/json

{"question":"ODA from Germany to Kenya since 2015 in constant euros","include":["preview"]}
```

```
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-store
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01

id: 1
event: accepted
data: {"answer":"ans_7c1e04b2...","href":"/v2/answers/ans_7c1e04b2..."}

id: 2
event: interpretation
data: {"parts":[{"n":1,"variable":"ODA","provider":["Germany"],"recipient":["Kenya"],"years":"2015 to latest","unit":"constant euros"}]}

id: 3
event: part
data: {"n":1,"status":"definite","dataset":"spec_5d71...","sentence":"Official development assistance from Germany to Kenya, 2015 to latest, constant 2024 euros, OECD DAC2a."}

id: 4
event: answer
data: { ...byte-equal to GET /v2/answers/ans_7c1e04b2... ... }

id: 5
event: done
data: {"elapsed_ms":3410}
```

Five event kinds replace fourteen: `accepted`, `interpretation`, `part`, `answer`, `done`, plus `error` (a problem document) and `: ping` every 15 s. The `answer` event equals the buffered body and the later `GET`; picker options and previews do not trail the answer as patches. A dropped stream is resumed by `GET /v2/answers/{id}` (the id arrived in the first event); if the answer is still being made, that GET takes `Prefer: wait=N` and returns when it is stored.

Buffered (SDK, scripts, agents): the same request with `Accept: application/json` returns `200` with the answer body and `Content-Location: /v2/answers/ans_7c1e04b2...`. A repeated wording returns the stored body in about 0.1 s of server time [E] with `x-dfo-cache: hit`. Example chips, permalinks and shares link to `GET /v2/answers/{id}`, which the edge serves.

Answer body, brief view, trimmed:

```
{"id": "ans_7c1e04b2...", "status": "definite", "release": "rel_20261212a",
 "question": "ODA from Germany to Kenya since 2015 in constant euros",
 "sentence": "Official development assistance from Germany to Kenya, 2015 to latest, constant 2024 euros, OECD DAC2a.",
 "parts": [{"n": 1, "status": "definite", "dataset": "spec_5d71...",
   "assumptions": [{"code": "base_year_default", "text": "Base year 2024, the newest the rates cover.",
                    "change": {"set": {"base_year": 2022}}}],
   "departures": [],
   "coverage": {"years": "2015 to 2023", "held_back": ["2024"], "rows": 9},
   "preview": {"latest": {"period": "2023", "value": 381.9, "unit": "EUR millions, constant 2024 prices"}},
   "next": [{"title": "Get the table", "method": "POST", "href": "/v2/datasets/spec_5d71.../versions"}]}],
 "skills": ["dfo", "oecd-dac"]}
```

The full view adds sentence tokens (I-23), the definition, entity ids with origin (I-59), the trace, member counts (I-35) and option coverage. Today's 788 fields and 12 levels become about 60 fields and 4 levels in the full view [E from the fields above].

Client code implied:

```python
a = dfo.ask("ODA from Germany to Kenya since 2015 in constant euros")   # buffered
print(a)                                    # the brief markdown
```

```ts
for await (const ev of dfo.answers.stream({ question })) render(ev); // generated event union
```

Round trips 1. Latency: first event p50 0.15 s, p95 0.4 s [E]: one TLS hop through Cloudflare and the load balancer (no Next.js gateway), JWT check in process, one Postgres lookup on the answer id, then flush. Interpretation 1.3 s [E]: extraction 1.0 to 1.4 s [M, A18 section 1]. Complete 3.5 s p50 [E]: prod uses the Jev binder (0.28 s p50 [M]; A17 `SEARCH_BINDER = jev`), so the cold floor is extraction 1.2 + recall 0.45 + shapes and probe 0.45 + bind 0.3 + preview 0.6 to 1.5 = 3.0 to 3.9 s. p95 9 s [E] needs O1 (bounded, hedged graph reads; the two recorded 30 s reads would end near 3 s) and O4 (extra passes in parallel).

### b. Refine an interpretation

```
POST /v2/answers
{"from":"ans_7c1e04b2...","part":1,"set":{"recipient":["Kenya","Uganda"],"years":{"from":2018}}}

200 OK
Content-Location: /v2/answers/ans_9d2b5f10...
{"id":"ans_9d2b5f10...","from":"ans_7c1e04b2...","status":"definite",
 "parts":[{"n":1,"status":"definite","dataset":"spec_8b44...","changed":["recipient","years"],
           "sentence":"Official development assistance from Germany to Kenya and Uganda, 2018 to latest, constant 2024 euros, OECD DAC2a."}]}
```

Choosing a reading is the same call with `{"from":"ans_...","part":1,"choose":2}`. An edit the data cannot meet returns the part as `no_data` with `choices` that have data (F-07, I-08). A shape change (I-06) refuses `edit_changes_shape` with `action: fix` and a `next` that asks the question afresh. The client holds one id; it sends no restatements, entries or entity groups (A10 C22).

```python
b = a.refine(part=1, recipient=["Kenya", "Uganda"], years=(2018, None))
```

Round trips 1. Latency 0.6 s p50, 2 s p95 [E]: today's resubmit path is 0.65 s p50 and 2.0 s p90 [M, A15]; the stored answer supplies the unchanged parts, so only the edited part runs, with no model call (I-13, I-14).

### c. Get a small table in one step

From a dataset id (an answer, a citation, a saved script):

```
POST /v2/datasets/spec_5d71.../versions
Accept: text/csv
Prefer: wait=30

200 OK
Content-Type: text/csv; charset=utf-8; header=present
Content-Location: /v2/datasets/spec_5d71.../versions/cv_91d2.../table?format=csv
Content-Digest: sha-256=:q3Jw...=:
Preference-Applied: wait=30
Link: </v2/datasets/spec_5d71.../versions/cv_91d2...>; rel="describedby"

year,provider,recipient,indicator,value,unit,price_basis,base_year,source,status
2015,Germany,Kenya,Official development assistance,262.1,EUR millions,constant,2024,OECD DAC2a,
```

With `Accept: application/json` the same call returns the version (facts in brief view) and table links. With no definition in hand, a developer can send names: `POST /v2/datasets` with `{"definition":{"indicator":"ODA","provider":["Germany"],"recipient":["Kenya"],"years":{"from":2015}},"include":["version"]}`; names resolve server-side (N-06 gap) and the reply echoes the ids they resolved to.

Column order, member stacking and the default that drops group and total rows are server rules (`totals=include` to keep them; F-16, F-17).

```python
df = dfo.dataset("spec_5d71...").table()          # pandas; Parquet underneath
```

Round trips 1 (Q-02). Latency: stored version 0.3 s p50, 1.2 s p95 [E]; a new build under 100,000 rows 5 s p50, 15 s p95 [E, against 7.16 s for 10 members today, M]. Mechanisms: the head is served without a graph read when it was checked in the last 15 minutes, and a `heads-refresh` job re-checks every head read in the last seven days every 15 minutes, so most calls skip the fingerprint read; the dataset's members are resolved only on a head miss (O7); builds run on the build service with Arrow's CSV reader off the GIL (O8); the stored version's table streams from GCS through the service, so there is no 302 and no second host.

### d. Get a large table

```
POST /v2/datasets/spec_c802.../versions
Accept: application/vnd.apache.parquet
Prefer: wait=30

202 Accepted
Location: /v2/jobs/job_5e0c...
Retry-After: 0
{"id":"job_5e0c...","status":"running","kind":"build",
 "progress":{"rows_written":0,"rows_estimated":1840000},"estimate_s":140,
 "links":{"cancel":"/v2/jobs/job_5e0c...:cancel"}}
```

The estimate (A16 forces, "Sync and async ceilings") decides before any fetch that this cannot finish within the wait, so the 202 arrives at once. `Retry-After: 0` means "call again now with `Prefer: wait`".

```
GET /v2/jobs/job_5e0c...
Prefer: wait=60

200 OK
{"status":"running","progress":{"rows_written":910000,"rows_estimated":1840000},"estimate_s":70}

GET /v2/jobs/job_5e0c...
Prefer: wait=60

200 OK
{"status":"succeeded","result":"/v2/datasets/spec_c802.../versions/cv_44ab..."}

GET /v2/datasets/spec_c802.../versions/cv_44ab.../table?format=parquet
200 OK  (streamed; Content-Digest)
```

An identical submit from anyone joins the job: the job id is the hash of its input identity and release. Cancel is `POST /v2/jobs/job_5e0c...:cancel` (F-14). A failed job answers `200` with `"status":"failed","error":{...}` holding the same problem document the synchronous call would have returned (I-22, P-08). Over the async ceiling, the submit refuses `over_ceiling` 422 with the ceiling kind and narrower alternatives.

Client code: `dfo.dataset("spec_...").table(wait=True)` in the SDK shows progress from the job and hides the loop; a script without the SDK holds one `GET` with `Prefer: wait=60` per minute.

Round trips: 1 submit, one long poll per minute of build, 1 fetch. Completion is seen within 0.2 s [E] because the worker's commit sends a Postgres `NOTIFY` that wakes the held poll; today's polling loses up to 25% of elapsed time [M, A18 C12]. Tables larger than Cloud Run's response limit are served by a 307 to a five-minute signed URL (I-61); I assume the limit is 32 MiB for a buffered HTTP/1 response and that a streamed response may exceed it [A, to be checked on the deployed revision before the 307 rule is final].

### e. An agent fetches a series and states its latest value

Tool call `get_data` with `{"dataset":"spec_3f0a..."}`. In process it runs route 14 with `include=facts` and `Prefer: wait=25`. The HTTP equivalent:

```
POST /v2/datasets/spec_3f0a.../versions?include=facts
Accept: application/json
Prefer: wait=25

200 OK
{"version":"spec_3f0a.../cv_91d2...","kept":true,"built_at":"2026-12-10T04:12:09Z",
 "facts":{"unit":"US dollars, millions, current prices","source":"OECD DAC2a","series_total":1,
   "years":"2015 to 2023","held_back":["2024"],
   "series":[{"label":"Germany to Kenya","first":{"period":"2015","value":301.2},
     "latest":{"period":"2023","value":412.6},"lowest":{"period":"2016","value":288.0},
     "highest":{"period":"2022","value":455.1},"change":{"absolute":111.4,"percent":37.0}}],
   "citation":"OECD (2026), Creditor Reporting System (DAC2a), via Development Finance Observatory, cv_91d2...",
   "licence":"CC-BY-4.0",
   "notes":[],
   "next":["compute","chart"]},
 "tables":{"csv":"/v2/datasets/spec_3f0a.../versions/cv_91d2.../table?format=csv"}}
```

The agent reads `facts.series[0].latest` and states "412.6 million US dollars in 2023 (OECD DAC2a)". It never computes the figure (I-43). Facts list at most ten series in the brief view, chosen in select order, then by latest value; `series_total` and a `next_page_token` say how to get the rest (F-56). Labels from data are marked untrusted in the schema and escaped in the markdown (F-59).

If the build passes 25 s, the tool returns the job id and the line "Building, about 40 s left. Call get_data with job job_5e0c... to continue." The next call long-polls the same job (Q-15: no repeated build).

Round trips: 1 tool call and 1 application call (today 9 API and storage calls, 6 to 9 serial [M, A18 2d]). Latency on a stored version: 0.25 s p50, 1.2 s p95 at the MCP host [E]: server work is two Postgres reads (head, facts JSON) and a render, about 20 to 40 ms; the p95 case is a head older than 15 minutes, which needs one hedged graph read of 0.5 to 1 s.

### e'. An agent answers a question end to end

`ask` with `{"question":"latest ODA from Germany to Kenya"}` runs route 8 with `include=facts`. As soon as a part is definite the server starts that dataset's build at background priority, beside the preview read, so facts arrive with or shortly after the answer. One tool call. 4 s p50 when a version is stored, 5 to 8 s when it must be built [E]. This removes Studio's early-build workaround (A11 5.2).

### f. Run an analysis step over data

```
POST /v2/datasets?include=facts
Prefer: wait=25
{"steps":[
  {"step":"filter","input":"spec_a9e1.../cv_0f3d...","where":{"year":{"from":2015}}},
  {"step":"growth","input":"#1","from":2015,"to":"latest"},
  {"step":"rank","input":"#2","by":"recipient","top":10}]}

201 Created
Location: /v2/datasets/ops_b31c...
{"dataset":"ops_b31c...","version":"ops_b31c.../ocv_77e0...",
 "steps":[{"n":1,"text":"Rows from 2015"},{"n":2,"text":"Growth from 2015 to 2023, the newest year every series holds"},
          {"n":3,"text":"Top 10 recipients by growth"}],
 "facts":{...}}
```

`"to":"latest"` is resolved on the server from the data (I-38, I-39); the resolved period is written into the step text and the dataset, so no anchor call, replay key or engine import exists in a client (A11 section 6). An input given as a version is fixed; an input given as a dataset follows its newest version. Recompute on newer data is `POST /v2/datasets/ops_b31c.../versions` (F-29), which replays the stored steps on the inputs' newest versions and returns the same `ocv_` if nothing moved. A rule that fails refuses with its code: `rollup_not_summable` 422, `action: fix`, pointer `/steps/1`, and alternatives.

Client code: `dfo.compute(ds.filter(year_from=2015).growth(2015, "latest").rank("recipient", top=10))` builds the step list locally and sends it once.

Round trips 1 for the whole plan (today 2 to 3 per step plus polls [A11 section 4]). Latency 0.8 s p50, 3 s p95 [E].

### g. Create and read a card and a share

```
POST /v2/cards
Idempotency-Key: 0f3c8a2e-6d1b-4c55-9a77-3e1f0c2b9d41
{"type":"line","data":"ops_b31c.../ocv_77e0...","select":{"series":"top 5"},"title":"Fastest growth in ODA from Germany"}

201 Created
Location: /v2/cards/cmp_01JF8Q2W3E4R5T6Y7U8I9O0P1A
ETag: "r1"
{"id":"cmp_01JF8Q...","revision":1,"owner":"usr_8c2f...","payload":{...},"table":"/v2/cards/cmp_01JF8Q.../revisions/1/table"}

PATCH /v2/cards/cmp_01JF8Q...
If-Match: "r1"
{"title":"Fastest growth in German ODA, 2015 to 2023"}
200 OK  ETag: "r2"      (a stale If-Match answers 412 edit_conflict, action fix, with the current ETag)

POST /v2/shares
{"cards":["cmp_01JF8Q..."],"mode":"live"}
201 Created   {"id":"aB3dE9kQ","url":"https://developmentfinance.org/s/aB3dE9kQ"}

GET /v2/shares/aB3dE9kQ
200 OK  ETag: "s1.cv_91d2.ocv_77e0"   Cache-Control: public, max-age=60, stale-while-revalidate=600
{"id":"aB3dE9kQ","mode":"live","cards":[{"id":"cmp_01JF8Q...","revision":2,"payload":{...},"version":"ops_b31c.../ocv_77e0...","facts":{...}}]}
```

A live share's read never builds: the `heads-refresh` job keeps referenced datasets current and records which version each card served, so the history read (`as_of`) is a lookup (F-46) and Q-04's "no read writes" holds. Drawing stays in the client: the website draws from `payload`; the MCP adapter returns the payload and the host or the harness draws it (A18 2e: 39 to 105 ms local render [M]).

Client code: the website's share page is one server-side `fetch` of route 28 with `next: { revalidate: 60 }`; the SDK's `card.revise(title=...)` sends the `ETag` it holds and raises on `412`.

Round trips: 1 to create, 1 to open a share of any size (today 1 plus 2 per card). Latency: edge hit about 0.1 s; origin 0.4 s p50 [E].

### h. Share or cite a result reproducibly a year later

```
GET /v2/datasets/spec_3f0a.../versions/cv_91d2.../table?format=csv&bundle=true
200 OK
Cache-Control: public, max-age=31536000, immutable
Content-Digest: sha-256=:...:            (the same bytes as in 2026)
Content-Type: application/zip            (CSV, CITATION.cff, SOURCES.md, datapackage.json, the reproducing request)

GET /v2/shares/aB3dE9kQ?as_of=2026-12-12
200 OK   (each card with the version it served that day)

GET /v2/datasets/spec_3f0a...           (an identity version 1 id after the canonical-form change, D3)
200 OK
{"id":"spec_3f0a...","canonical":"spec_e41b...","note":"Same request; id recomputed under identity version 2 on 2027-02-01."}

GET /v2/datasets/spec_77aa.../versions/cv_1b0e.../table   (taken down)
410 Gone
{"code":"version_revoked","action":"stop","replacement":"/v2/datasets/spec_77aa.../versions/cv_4c9f...","detail":"Withdrawn by the source on 2027-03-02."}
```

Client code: none beyond a GET; the SDK's `dfo.version("spec_.../cv_...").table()` checks `Content-Digest` against the id it was given.

Round trips 1. No pin, keep or export call exists to forget. Every version carries its citation, licence and trace (I-56 to I-58).

### i. A failure the caller can act on

Refusal inside an answer (a valid outcome, so 200, IW-03 kept):

```
{"n": 1, "status": "no_data", "problem": {"code": "entity_ambiguous", "action": "fix",
  "detail": "\"Congo\" names two countries.",
  "fix": {"pointer": "/question", "choices": [
    {"label": "Congo (Brazzaville)", "id": "country/COG",
     "next": {"method": "POST", "href": "/v2/answers",
              "body": {"from": "ans_...", "part": 1, "set": {"recipient": ["country/COG"]}}}},
    {"label": "Democratic Republic of the Congo", "id": "country/COD", "next": {"...": "..."}}]}}}
```

Overload:

```
503 Service Unavailable
Retry-After: 4
Content-Type: application/problem+json
{"type":"https://api.developmentfinance.org/v2/problems/overloaded","code":"overloaded","status":503,
 "action":"retry","retry_after_s":4,"detail":"Builds are queued; your place would be 9th.","trace_id":"4bf92f35..."}
```

Upstream down: with Gemini failing, `POST /v2/answers` for a new wording answers `503 model_unavailable`, `action: retry`, `Retry-After: 30`, while stored answers, all dataset reads and builds of known datasets keep working (Q-16, K-13). With Data Commons failing, builds answer `503 upstream_unavailable`, while every stored version, the catalogue (last good copy) and the model document keep answering. An answer cut by a deadline marks the part `partial: true` and is not stored.

The client logic implied is one rule: `retry` waits `Retry-After` and repeats, `fix` follows `fix.next` or asks the user, `stop` reports. No code tables in any client (Q-08).

## 5. Cross-cutting conventions

**Resource naming.** Plural nouns, snake_case fields, AIP-style custom methods (`:resolve`, `:check`, `:cancel`, `:revoke`) only where no noun fits. Every id in a body is also a path segment, and a version is written `dataset/version` (`spec_3f0a.../cv_91d2...`) everywhere it is an input, so an agent copies one string.

**Identifiers and their stability.**

| Id               | Computed from                                                                                          | Stable across                                                      |
| ---------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `spec_`          | SHA-256 over the RFC 8785 canonical identity (I-01, I-03); identity version 2 removes graph state (D3) | releases, instances, years; version 1 ids resolve through an alias |
| `ops_`           | canonical steps plus the input references                                                              | as `spec_`                                                         |
| `cv_`, `ocv_`    | canonical table bytes only (I-15)                                                                      | everything; same bytes, same id                                    |
| `ans_`           | canonical request, release id and engine version                                                       | one release and engine version; old answers stay readable          |
| `job_`           | the work's input identity and release                                                                  | the job's life; identical work joins                               |
| `cmp_`, share id | random (ULID, 8 characters)                                                                            | for ever; read grants by id (I-62)                                 |

The engine version is bumped by the release pipeline when the eval gate's paired run shows any changed answer, not on every commit, so answer ids survive deploys that do not change answers.

**Errors.** RFC 9457 with `type` `https://api.developmentfinance.org/v2/problems/{code}`, `code`, `status`, `detail`, `action` (`retry`, `fix`, `stop`), `retry_after_s`, `fix` (`pointer`, `alternatives` or `choices`, `next` as a ready request), `trace_id`. One code has one status everywhere. A part refusal uses the same object inside the answer. Old `retry_mode` values map once: `correct_and_retry` to `fix`, `do_not_retry` to `stop`, `retry_after_delay` to `retry`, `refresh_then_retry` to `fix` with `next`. Every route declares its codes in OpenAPI.

**Versioning and deprecation.** One major in the path (`/v2`), additive change inside it, tolerant readers for new enum members (OpenAPI marks enums open where they grow). Removal: `Deprecation` (RFC 9745) and `Sunset` (RFC 8594) headers, `Link: rel="deprecation"`, at least six months (Q-06). `oasdiff breaking` against the last tag is a required check. Stored artefacts keep their own `format_version`.

**Pagination.** `page_size`, `page_token`, `next_page_token` in one list envelope `{items, next_page_token}`, plus `Link: rel="next"`. Tokens are opaque and bound to the query.

**Field selection.** `view=brief|full` only. Brief is the default for agents and the SDK's printed form; the website asks for `full` where it needs tokens.

**Caching and validators.** The cache key column in section 3. Strong `ETag` on every GET; `If-None-Match` answers 304 through one platform function. `Cache-Tag` (version id, share id) lets a takedown purge the edge. The Cloudflare cache rule extends to every `imm`, `ptr` and `rel` route without credentials headers; first-party browser calls carry the visitor token in a cookie-free `Authorization` only on writes and asks, so reads stay cacheable. Trace ids appear on cacheable responses through `Server-Timing` only.

**Long-running work.** `Prefer: wait=N` (RFC 7240, N up to 60) on routes 8, 11, 14, 19, 41; `Prefer: respond-async` for fire and forget. Past the wait: 202, `Location` of the job, `Retry-After`. One job shape for builds, computations and model checks.

**Idempotency.** Answers, datasets, versions and jobs are idempotent by construction (content ids). Card, share and key creates take `Idempotency-Key`, stored 24 hours with a request fingerprint; our semantics do not depend on the IETF draft's final form (status unverified in 04).

**Streaming.** One URL, `Accept` chooses. Event ids allow `Last-Event-ID` resume for 60 s; past that, the client reads the answer by id. The final event equals the buffered body (test in CI). Gzip with a flush per event (O12).

**Rate limits and overload.** One policy, declared in `GET /v2` and enforced in the API. Tiers: anonymous (by IP digest, G-14), visitor, key, first-party user, operator. Each tier has per-minute request limits and daily allowances for builds, computations, cards and shares (I-63). Admission classes: interactive (asks, reads), build, compute, write; each has a concurrency cap and a short queue (up to 2 s) before `503 overloaded` with `Retry-After` computed from the queue's drain rate. Background priority (`Priority: u=7`, RFC 9218) is admitted only with headroom (A16 lesson 16). `429` and `503` always carry `Retry-After`. `RateLimit` fields from the IETF draft are emitted as information only, pinned to one revision.

**Authentication and keys.** `Authorization: Bearer` carries one of: an API key (`dfo_live_...`, verified against the API's own key table); a first-party token (ES256 JWT, ten minutes, issued by the website for a signed-in user or a consenting visitor, verified with the website's published JWKS; the ai harness uses the same for a Studio user); or nothing (anonymous tier). The MCP endpoint takes the same bearer. Owners of cards and shares are principals. Write tokens, the six shared-secret principals and the caller-vouching headers retire with v1.

**Observability headers.** `traceparent` in and out (W3C), `x-dfo-trace-id` equal to the trace id, `Server-Timing` with named phases and counts (`gemini`, `graph`, `sdmx`, `db`, `queue`), `x-dfo-commit`, `x-dfo-cache: hit|miss`. Each request writes one log line with principal tier, route, status, latency, model tokens, upstream calls and CPU seconds (F-72).

## 6. Disposition of today's 87 routes

| Disposition                           | Count | Rows (01-current-system section 3)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Kept (renamed to v2, same capability) | 23    | 7 catalogue; 18 members; 28 versions list; 30 version; 44 resolve names; 53 model term; 54 model check; 55 model search; 56 related; 59 indicator table; 60 entity; 61 batch entities; 64 to 67 cards; 73 to 76 shares; 84, 85 skills; 87 problems                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Replaced by a different mechanism     | 14    | 1 resolve and 2 options by answers (8, 10); 11 operation poll by jobs; 13 mint, 15 GET that builds, 19 frame refresh by `POST versions`; 14 heads by `versions/latest`; 20 analysis by `POST datasets` with steps; 34 file redirect, 35 file selector, 39 and 40 exports by the table route; 68, 69 render on another frame by live cards and `PATCH data: latest`                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Merged into another route             | 39    | 3 stated scope into `entities:resolve`; 4, 8, 41, 62, 83 health into `/healthz`; 6, 10, 42, 63, 72 capabilities and release into `GET /v2`; 12 register, 16 and 17 options into `POST datasets` and `GET /v2`; 22 to 24 derived reads into versions; 26 recipe read into `GET datasets/{ops}`; 31 to 33 definition, description and values into the version's full view; 36 observations into `table?format=json`; 45 documentation into entity; 46 sources and 57 roots into catalogue; 47 to 52 six schema documents into `GET /v2/model`; 58 paged indicators into `catalogue/indicators`; 70, 71 frame views into the version's full view; 77 snapshot into `PUT share`; 80 history into `GET share?as_of`; 81 slot and 82 slot data into `GET share` and card tables; 86 skill resources into `GET skills/{id}?resource=` |
| Dropped                               | 10    | 5, 9, 43 json-schema; 21 anchor; 25 recipe write; 27 replay by key; 29 renderings; 37 pin; 38 publish; 78 share import                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Moved out of the contract             | 1     | 79 share sample, to an operator command in the maintenance job                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |

87 in total. Every dropped capability, with the need that shows it is safe:

- json-schema routes (5, 9, 43): N-11 is served by one OpenAPI document with every schema (F-61).
- Anchor (21) and replay by key (27): N-07 and F-29 are served on the server inside `POST /v2/datasets` and `POST .../versions`; the only callers computed keys from engine code (A11 section 6).
- Recipe write (25): no caller (A4 row 25); recipes are written only by computations.
- Renderings (29): listed under "capabilities with no identified need" in 02-needs section 7; a view is now a URL.
- Pin (37): N-04 and F-25 are met more strongly because every version is kept (D5).
- Publish (38) and share import (78): listed with no need in 02-needs section 7.
- Share sample (79): an operator need with no public caller (02-needs section 7).

Also dropped, from the same list: compositions (no consumer), parser-replay headers on resolve (evaluation moves into the eval harness, which calls the engine in process), unemitted warning codes, unraised refusal codes and always-constant Graph capability fields.

Conformance clause families (A16 section 3):

| Family                                                                    | Clauses   | Disposition                                                                                                                                                     |
| ------------------------------------------------------------------------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Search domain rules (D)                                                   | about 120 | Kept as tests on the engine and the answer service, unchanged                                                                                                   |
| Search wire rules (W) on envelope, doors, events, resubmit entries        | about 110 | Rewritten against the answer resource; the event clauses shrink to five kinds; resubmit-entry clauses (S-C134 to S-C141c) replaced by `from` refinement clauses |
| Search operational (O)                                                    | about 20  | Kept; cache clauses rewritten for the shared answer store                                                                                                       |
| Datasets domain (identity, versions, units, election, safety, provenance) | about 130 | Kept unchanged on the build and version services                                                                                                                |
| Datasets wire (doors, 202 envelope, 302, tiers, pin)                      | about 68  | Rewritten for versions, tables and jobs; tier and pin clauses retired with D5                                                                                   |
| Presentation                                                              | 40        | Domain clauses (I-42, I-65 to I-67) kept; token clauses (P-C8 to P-C9) replaced by owner clauses                                                                |

Counts per family are my reading of A16's class column, which A16 marks as unreviewed.

## 7. Where invariants and essential complexity live

| Family                            | Invariants                           | Home                                                                                                          | Pre-merge test                                                  |
| --------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| 1 One computed id                 | I-01 to I-07, I-09 to I-11           | `domain.identity` (one canonicaliser, used by answers, datasets and the SDK's offline check)                  | 138 vectors plus v2 vectors; registry byte-compare              |
| 2 Deterministic edits and replays | I-08, I-12 to I-14, I-29, I-30, I-33 | `application.answers.refine` calls `domain.identity.edit`; no model client is injected into it                | invariant grids; refine has no Gemini port in its constructor   |
| 3 Immutable version bytes         | I-15 to I-22                         | `domain.materialise` (frame hash before reshape), `application.versions`, `application.jobs` (lease, fencing) | content-version vectors; "GET never writes" test                |
| 4 Sentence and honest outcomes    | I-23 to I-28, I-31, I-32, I-34, I-35 | Search engine (refactored), projected by `application.answers.view`                                           | eval gate (671 cases), answer invariant grid                    |
| 5 When a number may be stated     | I-36 to I-43                         | `domain.materialise.held_back`, `domain.facts` (one function computes facts at build)                         | read-plan grid; facts equal a table row (property test)         |
| 6 Units and price bases           | I-24, I-44 to I-48                   | `domain.units` (conversion), `unit_words` (unit in words, moved from the ai repo)                             | conversion vectors; unit-words table tests                      |
| 7 One facet election              | I-49 to I-55                         | `domain.election` called by Search, build and coverage                                                        | election grid across all three callers                          |
| 8 Provenance and citation         | I-56 to I-59                         | `domain.provenance`, rendered into facts and bundles                                                          | bundle contract tests                                           |
| 9 Safe files and links            | I-60, I-61                           | `domain.materialise.cell_safety`; platform streaming and the 307 fallback                                     | cell-safety corpus; no signed URL in any body                   |
| 10 Access and refusals            | I-62 to I-64                         | `platform.auth`, `platform.admission`, `platform.problems` (one registry in the repo)                         | every code raised is registered; every route declares its codes |
| 11 Cards trace to data            | I-42, I-65 to I-67                   | `domain.presentation` (unchanged rules)                                                                       | card-trace tests                                                |

Essential complexity and where it sits: model interpretation and its deadlines (Search engine, behind an `Interpreter` port); facet election and members (one function each, G-05); units and conversion formulas; content addressing; async builds with leases (G-07); provenance; cell safety; card tracing. The Search engine keeps its own internal complexity (P-12) behind the port; this design does not claim to reduce it.

Invariants this design changes:

- **I-02 (graph state out of identity).** Identity version 2 derives slot keys from the request alone, closing S-C73 and issue #177. Version 1 ids keep resolving; their datasets name the canonical v2 id. Versions do not change, since `cv_` hashes bytes only (I-15). Reason: Q-05 targets zero unexplained id changes, and a one-time, named re-canonicalisation is explained; a release-dependent id is not.
- **I-11 and the "resolve stays free of writes" rationale (I-01).** An answer is stored, and its definitions become durable when it is stored, written after the `answer` event and off the critical path. Reason: agents and the website need every id on every instance (A11 5.6 `definition_not_held`; A12 C14 sequential registration). I-01 itself holds: ids are still computed, never looked up.
- **I-18 and the tier half of I-20.** There is no working tier. Every version's canonical table is kept, so "pin" disappears; takedown (I-19) is the only removal. Reason: N-04 and the year-later job; storage is cheap (D5).
- **I-30.** The mechanism changes: the restatement and entries are stored in the answer, and a refinement names the answer instead of re-sending them. The purpose (an edit keeps the question's facts) holds.
- **I-62.** Write tokens give way to owners; read by unguessable id stays. **I-63** counts per principal instead of per vouched caller.
- **Wire rules.** IW-02 (path major replaces `schema_version` on the wire), IW-07 (five event kinds), IW-08 (one create route per noun with an input union), IW-09 (one discovery document), IW-10 (200 with bytes, 307 only above the response limit) are replaced. IW-01, IW-03, IW-04 (with `action`), IW-05 (now with pagination everywhere) and IW-06 (plus `ans_`, `job_`, `ops_` in paths) are kept.

## 8. Internal architecture

### Deployable units

| Unit                | What runs                                                                                                                         | Size                          | Min / max | CPU              | Running cost added [E, list prices assumed]                                    |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | --------- | ---------------- | ------------------------------------------------------------------------------ |
| `dfo-api`           | v2 routes, MCP adapter, answers (Search engine), reads of versions and tables, cards, shares, entities, catalogue, model, skills  | 2 vCPU, 4 GiB, concurrency 40 | 2 / 6     | always allocated | about $230 a month at the floor (2 × 2 vCPU and 4 GiB for 2.6 million seconds) |
| `dfo-build`         | builds under the sync budget, computations, model checks under 2,000 rows; internal ingress, called by `dfo-api` with an ID token | 2 vCPU, 6 GiB, concurrency 3  | 1 / 6     | always allocated | about $125 a month                                                             |
| `dfo-worker`        | today's worker: jobs from Cloud Tasks                                                                                             | 2 vCPU, 6 GiB, concurrency 1  | 1 / 4     | request-based    | unchanged                                                                      |
| `dfo-apis` (legacy) | today's service, serving `/api/v1` until sunset                                                                                   | as today                      | 1 / 5     | as today         | removed after sunset                                                           |
| Jobs                | today's jobs plus `heads-refresh` (every 15 minutes)                                                                              | 1 vCPU, 2 GiB                 | scheduled |                  | under $10 a month                                                              |

Postgres stays the one shared instance (prod `db-custom-2-7680`, `max_connections` 300, CPU under 15% in 99% of dev minutes, A17). Connection budget after the change: `dfo-api` 6 × 10, `dfo-build` 6 × 6, worker 4 × 10, legacy 5 × 12 during migration, website 5 × 5, ai 2 × 10: 241 of 300. A connection pooler is not needed until the legacy service goes.

No Redis. Answers must be durable anyway, and Postgres in region answers a keyed lookup in a few milliseconds [E], well inside the 0.2 s repeat target. Memorystore would need network permissions the applier lacks (A17 section 8). Evidence that would flip this: answer-store lookups above 20 ms at p95, or Postgres CPU above 60% from the memo tables.

Storage added by keeping every version: unknown volume. Assuming 300 new versions a day at 5 MB of canonical Parquet [A], 550 GB after a year, about $11 a month in Standard storage. Renderings (CSV, Excel, bundles) go to a cache bucket with 30-day deletion, since they are regenerated from the canonical table. Evidence that would flip D5: measured growth that puts year-one storage above $500 a month.

Edge: the load balancer gains path rules for `/api/v2/*` and the host `api.developmentfinance.org` (the wildcard certificate covers it, A17 section 8), both to a serverless NEG for `dfo-api`, whose ingress becomes internal and load balancer, with IAM invocation open and authentication in the app. Cloud Armor keeps admitting only Cloudflare traffic. The Cloudflare cache rule extends to the cacheable v2 routes, with Logpush extended so cached hits are counted. `mcp.developmentfinance.org/mcp` points at `/v2/mcp`.

Total added running cost: about $370 a month [E], mostly warm instances with CPU always allocated; offset in part by the website no longer relaying API traffic.

### Module boundaries and the dependency rule

```
contract   (FastAPI routes, MCP adapter, views, markdown renderer, OpenAPI)
   |  imports
application (answers, datasets, versions, jobs, cards, shares, entities, catalogue, model, skills)
   |  imports                         \  imports
domain      (identity, interpretation   platform (auth, admission, problems, cache headers,
             engine, materialise,                  tracing, config, clock)
             election, units, facts,
             analysis engine, presentation rules)
   |  defines ports implemented by
adapters    (gemini, jev, dc_graph, dc_sdmx, postgres, gcs, cloud_tasks)
```

Rules: `contract` imports `application` and `platform` only. `application` never imports FastAPI. `domain` imports nothing outside `domain` and its port definitions (no httpx, no Google SDKs, no FastAPI). Adapters import their SDKs and implement ports. One graph client and one read cache per process, keyed on the release (O6). Today's 12-package cycle and the Datasets and Presentation cycle are broken by this rule; the analysis engine stays pure (G-11).

Enforcement in CI: import-linter contracts for the rule above; oasdiff against the last tag; Schemathesis on all routes with links; tests that GETs make no database writes (a write counter on the connection), that streamed equals buffered, that an `include` equals the separate call, that brief views stay under 2,000 characters on the corpus, that every route appears in the journey or disposition table, and that each MCP tool makes one application call.

### State and stores

| State                                                  | Store                                                                          | Keyed by                                                                   | Lifetime                                          |
| ------------------------------------------------------ | ------------------------------------------------------------------------------ | -------------------------------------------------------------------------- | ------------------------------------------------- |
| Answers                                                | Postgres `answer` (JSONB, gzip above 8 KB) plus a 2,000-entry LRU per instance | `ans_` id; day added to the key only when extraction finds a relative date | kept                                              |
| Extraction and model memo                              | Postgres `model_memo`                                                          | prompt hash, model, release                                                | 30 days                                           |
| Definitions (registry)                                 | Postgres, as today                                                             | `spec_`, `ops_`                                                            | kept                                              |
| Heads, versions, facts                                 | Postgres (facts as JSONB written at build)                                     | dataset id, `cv_`                                                          | kept                                              |
| Canonical tables                                       | GCS `versions` bucket, content-addressed                                       | digest                                                                     | kept; lifecycle to Nearline after 180 days unread |
| Renderings                                             | GCS `renderings` bucket                                                        | `cv_`, view, renderer version                                              | 30 days, regenerated                              |
| Jobs                                                   | Postgres `job` with lease and fencing (G-07)                                   | `job_`                                                                     | 30 days after end                                 |
| Cards, revisions, shares, served versions              | Postgres `presentation`, with owner columns                                    | ids                                                                        | kept until withdrawn                              |
| Principals, keys, counters                             | Postgres `platform`                                                            | principal                                                                  | kept; counters daily                              |
| Graph release, catalogue, model document, skills index | GCS artefacts loaded at start; in memory                                       | release id                                                                 | per release                                       |

### Caches

| Cache        | Where                          | Key                         | Invalidated                                                                                                                   |
| ------------ | ------------------------------ | --------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Answer store | Postgres plus per-instance LRU | `ans_`                      | never; a new release or engine version makes new ids. Only complete answers whose two samples agree are stored (A16 lesson 6) |
| Model memo   | Postgres                       | prompt hash, model, release | by key                                                                                                                        |
| Graph reads  | in process, one client         | request, release            | release swap                                                                                                                  |
| Facts        | Postgres, immutable            | `cv_`                       | never                                                                                                                         |
| Edge         | Cloudflare                     | URL                         | `imm` never; `ptr` 60 s; takedown purges by `Cache-Tag`                                                                       |

### Async execution model

Long work is a job row plus a Cloud Tasks task to `dfo-worker`, as today (lease 1,620 s, fencing by attempt, A16 forces). Changes: the job id is content-derived so repeats join; progress is written every 1.5 s; completion sends `NOTIFY job_done, '<id>'`, which each `dfo-api` instance listens on through one dedicated connection and uses to release held long polls; cancel sets a flag the worker checks between chunks; a failure stores the problem document the sync path would raise. Sync builds go from `dfo-api` to `dfo-build` over one internal hop; if the caller's wait runs out, the build carries on and its result becomes a job, so a client that leaves never holds a permit (C20).

### Request path for the two hottest journeys

Ask, cold wording, streamed (website):

| Hop                                                                     | Budget p50  | Basis            |
| ----------------------------------------------------------------------- | ----------- | ---------------- |
| Browser to Cloudflare to load balancer to `dfo-api`                     | 40 ms       | E                |
| JWT check, admission (in-process counter), canonical request, answer id | 2 ms        | E                |
| Answer store lookup (Postgres, miss)                                    | 5 ms        | E                |
| `accepted` flushed (client sees it at about 0.1 to 0.15 s)              | 1 ms        | E                |
| Exclusion read and extraction in parallel (Gemini)                      | 1,200 ms    | M (1.0 to 1.4 s) |
| `interpretation` flushed                                                | 1 ms        | E                |
| Recall (Data Commons, hedged at 0.5 s, cut at 2.5 s)                    | 450 ms      | M (0.3 to 0.6 s) |
| Shapes and place probe                                                  | 450 ms      | M (0.3 to 0.6 s) |
| Bind (Jev)                                                              | 300 ms      | M (0.28 s p50)   |
| `part` flushed; build started at background priority                    | 1 ms        | E                |
| Preview (SDMX, hedged)                                                  | 700 ms      | M (0.6 to 1.5 s) |
| `answer` and `done` flushed; answer stored after the flush              | 5 ms        | E                |
| Total to `answer`                                                       | about 3.2 s | E                |

Agent `get_data` on a stored version:

| Hop                                                                              | Budget p50                    | Basis |
| -------------------------------------------------------------------------------- | ----------------------------- | ----- |
| MCP host to Cloudflare to `dfo-api`                                              | 60 ms (host location unknown) | A     |
| JSON-RPC dispatch, auth, admission                                               | 2 ms                          | E     |
| Head lookup (Postgres)                                                           | 5 ms                          | E     |
| Head checked within 15 minutes: no graph read (else one hedged read, 0.5 to 1 s) | 0 ms                          | E     |
| Facts read (Postgres JSONB)                                                      | 5 ms                          | E     |
| Labels from the in-memory release; markdown render                               | 3 ms                          | E     |
| Return                                                                           | 60 ms                         | A     |
| Total                                                                            | about 0.14 s                  | E     |

### Cold start, configuration

Startup loads the release, catalogue, skills index, unit words and model document inside the lifespan, and `/readyz` (an HTTP startup probe, replacing today's TCP probe, A17 section 2) passes only when they are loaded (O5). With CPU always allocated, refresh loops and log export run between requests (C15). Minimum two instances means a scale-out instance is rarely the only one; the load balancer sends it traffic only after `/readyz`. Target: ready in 10 s p50, 20 s p95 [E, A18 2g]; no request waits on lazy state.

Configuration: one typed settings class per deployable, generated into the documentation; unknown or invalid settings stop startup and name the setting (Q-12). Today's 289 names shrink as the five surfaces' copies merge [E, no count claimed].

### The new boundary with each consumer

**SDK (Python, TypeScript).** Owns: transport (retry by `action` and `Retry-After`, `Prefer: wait` loops, deadlines, key redaction), dataframe conversion, a local cache keyed by `cv_`, the ergonomic layer (`ask`, `refine`, `dataset`, `table`, `refresh`, `compute`, `card`, `share`), notebook rendering of the brief markdown, the CLI and the credentials file. Generated: wire types, request builders, the problem-code constants and the event union, from `/v2/openapi.json` of a tagged apis release. Deletes: fetch orchestration (`fetch.py` 1,182 lines), the operation client, the four error tables, `strict-fields.json`, identity prediction (`scoped_identity`), the version walk and recovery ladder, three answer-JSON formats, role renames, column stacking.

**MCP server.** Moves into apis as the `contract.mcp` adapter: six tools, each one application call, markdown from the shared renderer. The ai repo deletes the data, analysis and presentation MCP services, the definition store and frame store buckets, the mint ledger, the four HTTP clients, about 5,000 lines of refusal mapping, about 4,500 lines of digests, and every import of `dfo-analysis-engine` and spec-kit.

**Studio harness.** Keeps the agent loop, planner, plan cards, approvals, conversation store, turn budgets and move ranking. Calls `/v2/mcp` (or the Python SDK) with the user's first-party token. Early builds become `POST .../versions` with `Prefer: respond-async` and `Priority: u=7`. Cost of the move: one in-region hop per tool call, about 20 to 60 ms [E], against a 38 s median turn [M].

**Website.** Keeps: pages, Better Auth sign-in and sessions, issuing first-party tokens (JWKS), the visitor cookie and consent, chart drawing, Library editorial topics, roadmap, feedback, events, the Studio relay to ai. Deletes: the gateway (`src/lib/proxy`, 6,131 lines), `share_token` and `share_cleanup`, the Library's copied card fields (it reads `GET /v2/me/items` and share facts), `download-pin`, the hand-written SSE types, `proxy-codes.json`, the OpenAPI rewrite. `view.ts` shrinks to formatting of the flat answer.

**spec-kit.** Its registries (codes, units, limit names), identity vectors, frame grammar and client contract scenarios move into `apis/contract/`, published as release assets. The repository is archived once the SDK builds from apis tags (N-14: one repository, one pull request).

## 9. Decisions

**D1. Task shape through `include`, `Prefer: wait` and `Accept`, not task routes.** Alternatives: a dedicated `GET /v2/facts?q=` or `POST /v2/fetch` per job (fewest characters per call, but each new job adds a route and a second copy of the rule); a generic resource API with client orchestration (smallest surface, but today's 9-call `get_data` shows where that ends). Chosen because each mechanism is a published standard or a closed list, and the include-equals-separate test keeps one rule in one place. Would flip if agents fail to use `include` (measured in tool-call logs) and need named tools anyway; the MCP tools already give them names.

**D2. Answers are stored, immutable and content-addressed.** Alternatives: stateless resolve with client-carried state (today; P-01, A10 C22); a mutable session per conversation (A11 12.3 suggests one; adds a concept and instance affinity). Chosen because one id serves refine, permalinks, edge caching, resume after a dropped stream, and the year-later reader. Hardest point: it turns the in-process cache into a shared, durable store, so a wrong answer persists for a release on every instance instead of one instance for a day. Mitigation in risk 1. Would flip to stateless if store writes push Postgres past its budget or if the stored-answer error rate (from the nightly eval run against stored answers) exceeds the uncached rate.

**D3. Identity version 2, with aliases.** Alternatives: keep graph state in the id (an id can rotate on a release, Q-05 fails); freeze the slot-key taxonomy at today's values (no rotation now, but the taxonomy then cannot change without the same problem). Chosen because a single explained recomputation beats recurring silent ones. Hardest decision: it touches every stored definition, and the engine must derive slot keys without the queried place. Would flip if the eval gate shows slot keys cannot be derived from the request alone without changing answers; then freeze the taxonomy instead.

**D4. A refinement is a new answer made `from` an old one; a computation is a dataset made of steps.** Alternatives: separate `refinements`, `analyses` and `recipes` resources (more nouns, the same rules). Chosen because it gives "recompute on newer data" and "rebuild a base dataset" one verb, and makes computed results ordinary datasets (N-07 "usable like any other data").

**D5. Keep every version.** Alternatives: today's 30-day working tier plus pins (a second call after every download, A12 C15; a five-step recovery ladder, A10 C6); keep only referenced versions (still needs reference tracking and a "gone" path for citations made outside DFO, which DFO cannot see). Chosen because a citation in a paper is a reference DFO cannot count. Answers owner question 6. Would flip on the storage evidence in section 8.

**D6. The MCP adapter in the API process.** Alternatives: a separate thin service generated from OpenAPI (independent release of wording, one hop per call, a generated client to keep in step); keep it in ai (today: release pairing checks, mirrored models, a second store). Chosen because the wording lives in the API's shared markdown renderer anyway, the hop and auth layer disappear, and release coupling (P-09) goes. Cost: tool-description changes ship with an apis release; the eval corpus for tools moves into apis. Would flip if tool wording needs to change more often than apis deploys, measured over a quarter.

**D7. The API renders the agent-sized text.** Alternatives: JSON only, with each client rendering (today's 4,500 lines of digests in ai, and nothing for the SDK). Chosen because facts in words (units, held-back years, citations) are domain knowledge (I-43, `unit_words`), and three clients need the same text. The text is a representation of the brief JSON, never a separate source.

**D8. Facts computed once at build and stored.** Alternative: compute on read from the Parquet statistics artefact (today, through the client). The statistics schema already holds first, latest, minimum, maximum and change per series (`materialise/statistics.py:98-117`, checked). Storing them as JSON turns `get_data` into two keyed reads.

**D9. One build verb that may answer with rows.** `POST .../versions` returns the table when `Accept` asks for one. Alternatives: build then GET (two calls), or a GET that builds (today; violates Q-04). The `Content-Location` names the immutable GET for the same bytes, so caches and citations still have a pure read.

**D10. Postgres, not Redis, for the shared answer store and memo.** See section 8.

**D11. Separate `dfo-build` from `dfo-api`.** Alternatives: one service with more CPU (C8 stays: CSV parsing contends with Search); builds only on the async worker (small builds would pay worker scheduling, and K-27's 45 s cap needs sync builds). Chosen for Q-01 tails under build load. Cost: one internal hop (10 to 30 ms [E]) and about $125 a month. Would flip if the concurrency sweep (A18 section 6, step 4) shows no Search tail effect from builds on 2 vCPU after O8.

**D12. A new major, `/v2`, on its own host, served beside the old service.** Alternatives: reuse `/api/v1` with the new shapes (breaks every current caller at once); a translation layer from v1 to the new internals (keeps two contracts on one code path and drags old shapes into new modules). Chosen because it is a strangler fig: v1 keeps running unchanged until sunset.

**D13. The API owns keys and owners; the website issues short-lived first-party tokens.** Alternatives: the website keeps keys and vouches every call (today; P-07); the API also runs sign-in (moves a browser concern into the API). Chosen to follow the owner's split: policy in the API, browser concerns in the website. Would flip if an OAuth provider for MCP clients becomes required (the MCP auth revision is unverified in 04); then the API becomes the resource server for it.

**D14. Rewrite or refactor, per component.**

| Component                                     | Position                                                            | Reason                                                                                     | Evidence that would change it                         |
| --------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------- |
| Contract                                      | Rewrite beside v1                                                   | P-02, P-04: the wire is the engine's state; no shape survives                              | none plausible                                        |
| Edge and policy                               | Rewrite in the API                                                  | P-07, P-11: nothing to refactor in the API; the gateway code is TypeScript in another repo | third-party traffic needing gateway features we drop  |
| Answer projection and stream                  | Rewrite                                                             | P-04                                                                                       | none                                                  |
| Search engine pipeline                        | Refactor in place behind a port                                     | 45% domain rules (A3b); the eval gate guards behaviour; O1 and O4 are local changes        | eval regressions on every refactor step for a quarter |
| Materialise, election, units, analysis engine | Refactor (move, do not rewrite)                                     | G-05, G-11; correctness is held by grids and vectors                                       | none                                                  |
| Datasets doors and operations                 | Rewrite as version and job services, reusing lease and fencing code | three pending protocols, GETs that write                                                   | none                                                  |
| Presentation                                  | Refactor store, rewrite routes                                      | rules are sound (I-65 to I-67); identity model is not                                      | none                                                  |
| Graph                                         | Refactor                                                            | read-only and separate today                                                               | none                                                  |
| Shared libraries                              | Refactor under import contracts                                     | P-13                                                                                       | none                                                  |
| ai MCP services                               | Delete, replaced by the adapter                                     | A11 12.2                                                                                   | D6 flips                                              |
| SDK                                           | Regenerate the core, rewrite the thin layer                         | A10 9.3                                                                                    | none                                                  |
| Website                                       | Delete the gateway, refactor the search UI                          | A12 15.3                                                                                   | none                                                  |
| spec-kit                                      | Retire into apis                                                    | P-09                                                                                       | an outside consumer of spec-kit appears               |

## 10. Trace table

| Decision                           | Problems         | Needs                  | Scenarios              |
| ---------------------------------- | ---------------- | ---------------------- | ---------------------- |
| D1 include, wait, Accept           | P-01, P-03       | N-03a, N-03b, N-10     | Q-02, Q-15             |
| D2 stored answers                  | P-01, P-03, P-04 | N-01, N-02, N-10, N-04 | Q-01, Q-04, Q-15, Q-17 |
| D3 identity version 2              | P-10             | N-04, N-09             | Q-05                   |
| D4 refine from, steps as datasets  | P-01, P-06       | N-02, N-07, N-04       | Q-07, Q-15             |
| D5 keep every version              | P-01, P-05       | N-04, N-08, N-09       | Q-04, Q-05             |
| D6 MCP in process                  | P-09, P-08       | N-10, N-14             | Q-06, Q-15             |
| D7 API renders brief text          | P-04, P-06       | N-03b, N-09, N-10      | Q-08, Q-15             |
| D8 facts at build                  | P-03, P-04       | N-03b, N-10            | Q-02, Q-15             |
| D9 build verb returns rows         | P-01, P-03       | N-03a                  | Q-02, Q-04, Q-07       |
| D10 Postgres store                 | P-03             | N-01, N-13             | Q-01, Q-14             |
| D11 build service                  | P-03, P-05       | N-01, N-03a            | Q-01, Q-02, Q-09       |
| D12 v2 beside v1                   | P-09             | N-11, N-14             | Q-06                   |
| D13 keys and owners in the API     | P-07             | N-08, N-11, N-15       | Q-09, Q-13             |
| Problems with `action`             | P-08             | N-09, N-10             | Q-08                   |
| One admission policy with queues   | P-05, P-07       | N-13                   | Q-09, Q-16             |
| Bounded, hedged graph reads (O1)   | P-03             | N-01                   | Q-01                   |
| Import contracts, CI fitness tests | P-11, P-13, P-14 | N-14                   | Q-10, Q-11             |
| Traces, cost log line              | P-15             | N-13                   | Q-12, Q-14             |
| Last good catalogue and model      | P-05             | N-05, N-12             | Q-16                   |

Left unaddressed or made worse:

- P-12 (god functions, `ResolveState` with 207 fields): the engine is refactored behind a port but not restructured by this design.
- Q-14: cost is recorded per request; no ceiling is set, and `include=facts` on `ask` plus speculative builds raise model-free compute and Data Commons load per question. Worse until measured.
- N-12 gets one document per release and the same check route; Explorer-specific needs beyond that are untouched.
- Engine accuracy (the 167 failing nightly checks, A15) is out of scope; a stored answer makes an inaccurate answer more durable (risk 1).
- Model-facing wording now ships with apis releases (D6), which is slower for the ai team.
- Storage grows without bound by design (D5); cheap on the assumption stated, unmeasured.
- P-14 (prose as the specification) improves only where OpenAPI and tests replace prose; the long READMEs remain until rewritten.

## 11. Migration

### Size per component

| Component                                                          | Size            |
| ------------------------------------------------------------------ | --------------- |
| Platform (auth, keys, admission, problems, cache headers, tracing) | medium          |
| Answers (store, projection, stream, refine)                        | large           |
| Search engine changes (O1, O4, identity version 2)                 | large           |
| Datasets: versions, tables, jobs, facts, `dfo-build`               | medium          |
| Computations as datasets                                           | small to medium |
| Cards and shares with owners                                       | medium          |
| Entities, catalogue, model, skills                                 | small           |
| MCP adapter and markdown renderer                                  | medium          |
| SDK regeneration and thin layer                                    | medium          |
| Website migration and gateway removal                              | medium          |
| ai deletions and harness changes                                   | medium          |
| spec-kit fold-in                                                   | small           |
| Infra (services, load balancer rules, edge rule, probes)           | small           |

### Order of work

1. **Weeks 1 to 4, first value.** Bound and hedge every graph read (O1; no contract change; aims at the 21 s p99). Stand up `dfo-api` with the platform layer accepting Cloud Run ID tokens from first-party services only, and ship routes 14, 16, 17 and 19 with facts assembled from today's statistics artefact, description and labels, wrapping today's build and operation code. Switch the ai repo's `get_data` to one call. Result: Q-15's agent path goes from about 9 serial calls to 1 for every MCP and Studio user.
2. **Months 2 to 3.** Answers (store, stream, refine), the MCP adapter with six tools and the old names as aliases, keys and first-party tokens, load balancer and edge rules, minimum instances with CPU always allocated, readiness probe.
3. **Months 3 to 4.** Computations as datasets, cards and shares with owners, `heads-refresh`, the website's search and share pages on v2, gateway removal. Existing shares and cards are migrated with owners taken from the website's `share_token` table.
4. **Months 4 to 5.** Entities, catalogue, model, skills; SDK 1.0 generated from v2; spec-kit folded in; `dfo-build` split.
5. **Month 5 onwards.** Identity version 2 behind the eval gate, with the alias table filled for every stored definition before the switch.
6. **At v2 general availability.** `Deprecation` and `Sunset` headers on every `/api/v1` response; sunset six months later; then the legacy service and its jobs go.

### How `/api/v1` callers keep working

Today's service keeps serving `/api/v1` and `/api/*` unchanged during the window, from the same database and buckets, so a version built by either path is the same version. The website's gateway stays in front of v1 only until v1 sunsets. Usage per v1 route is counted from the Cloud Run request logs already exported to BigQuery (A17 section 5); a route is retired only after its count reaches zero or its sunset date passes. MCP tool aliases keep old agent prompts working.

### What proves equivalence

- The eval gate (671 cases) runs against v2 answers through a projection that compares status, dataset ids, sentence and assumptions with v1 on the same release.
- Invariant grids and the 138 identity vectors run unchanged against the domain modules; v2 adds vectors and alias tests.
- Datasets domain clauses (about 130) run against the version and job services.
- The SDK's recorded scenarios (141 plus 21 Parquet) replay through v1 and v2 and compare `cv_` and bytes.
- For two weeks, v1 resolve requests are mirrored to v2 in the background and the dataset ids compared (Q-17).
- The ai repo's planner evals and digest baselines run against the new tools; the release pairing check retires when the MCP adapter ships in apis.

### Three biggest risks

1. **A stored answer makes a wrong answer durable.** Today a bad answer lives in one instance's memory for a day; here it lives for a release on every instance and at the edge. Mitigation: store only complete answers whose two samples agree (today's rule), purge by engine version, run the nightly eval against stored answers, and give operators a purge by answer id.
2. **Data Commons capacity.** Single-call expansions and builds started when a part turns definite multiply mixer load, and the prod mixer has at most two instances (A17). Mitigation: background priority admitted only with headroom, a per-release cap on speculative builds, and `heads-refresh` limited to datasets read in the last seven days; measure before raising the cap.
3. **Breadth of the change.** Every consumer moves, the website loses its gateway, the MCP tools move repositories and identity version 2 recomputes every definition. Mitigation: the strangler order above, v1 untouched until sunset, aliases for ids and tool names, and the first month shipping the agent path alone so value arrives before the large pieces.
