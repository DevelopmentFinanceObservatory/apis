# Target contract: DFO API v2

This is the contract a developer or agent author is handed. Needs (N-, F-), scenarios (Q-) and problems (P-, G-) are defined in `02-needs.md` and `03-problems.md`. Invariants (I-) and constraints (K-) are defined in `evidence/A16-rationale-invariants.md`. Latency targets come from `evidence/A18-performance.md` section 5. Labels on figures are [M] measured, with the source, [E] estimated and [A] assumed.

## 1. The contract in one page

Base URL `https://api.developmentfinance.org/v2`. One OpenAPI 3.1 document at `/v2/openapi.json` describes every route, stream and problem code. The MCP endpoint is `/v2/mcp`.

A caller learns six concepts. Three reach data.

| Concept | What it is                                                      | Needed for          |
| ------- | --------------------------------------------------------------- | ------------------- |
| answer  | What DFO understood from a question, as a cacheable response    | first data          |
| dataset | A definition of data with a permanent computed id               | first data          |
| version | The immutable data of a dataset, with its facts                 | first data          |
| job     | Work that outlives a request, such as building a large version  | large tables        |
| node    | Anything in the reference graph: place, indicator, source       | looking names up    |
| card    | A chart, table, key number, note, source block or page of cards | showing and sharing |

```text
question --> answer --names--> dataset --builds--> version --rows--> file bytes
                                 ^  |                  ^
               edit or derive ---'  '---- job (while building)
node: places, organisations, indicators, sources, model terms (used inside definitions)
card: draws on a dataset (live) or a version (fixed), and a page card lists cards
```

From a question to rows takes two calls.

```http
GET /v2/answers?q=ODA+from+Germany+to+Kenya+in+2022           -> 200, names ds_5b0e...
POST /v2/datasets/ds_5b0e.../versions  (Accept: text/csv)     -> 200, the rows
```

Rules that hold on every route:

1. Every failure is an RFC 9457 problem with `code` and `action` (`retry`, `fix` or `stop`). A question DFO declines is a `200` answer whose part carries a `refusal` with the same members.
2. No read builds a version or moves a pointer. Rendering stored rows in another format is a representation, not a build. Reads make three named writes: storing a dataset an answer names, memo fills, and the rate limiter's count of each origin request.
3. Ids are permanent. A dataset id hashes its definition and a version id hashes its bytes. A version URL returns the same bytes for ever, or `410` naming what replaces it.
4. Anything that may run long takes `Prefer: wait=N` and answers with the result or one job resource.
5. Every read has two views, `brief` (the default, at most 2,000 characters) and `full`. The brief view is also served as `text/markdown`.
6. Reads need no credential. Writes need a bearer credential, and the caller becomes the owner of what it writes.

## 2. Glossary

| Name    | What it is                                                                                                               | Id                                   | Old names it replaces                                                                  |
| ------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ | -------------------------------------------------------------------------------------- |
| answer  | The reply to a question or an edit: a status and one part per thing asked, each naming a dataset or a refusal            | none, addressed by its URL           | resolution, envelope, resolve response, part kinds, outcome signals, interpretation    |
| dataset | A definition of data (measure, parties, years, unit, source facets), or of steps over other datasets, with a computed id | `ds_` + 32 hex                       | spec, `spec_id`, definition id, identity, recipe, op-spec, `ops_`, replay key, subject |
| version | The immutable data of one dataset with its facts: coverage, per-series summary, citation, licence, trace                 | `cv_` + 32 hex, unchanged            | content version, `ocv_`, manifest, frame, artefact, rendering, snapshot, head          |
| job     | Work that outlives a request                                                                                             | `job_` + ULID                        | operation, `op_`, pending refresh, analysis 202                                        |
| node    | Anything in the reference graph: place, group, organisation, indicator, source, class, property                          | the Data Commons id                  | dcid, ref, entity, StatVar, variable, provenance, schema term                          |
| card    | A chart, table, key number, note or source block over a dataset or version. A `page` card orders cards                   | `card_` + ULID                       | component, share, composition, slot, revision (now an attribute)                       |
| problem | Any failure or refusal, with code, action, retry time and alternatives                                                   | a registry code                      | error, refusal, no_data reason, `retry_mode`                                           |
| key     | A bearer credential naming an owner and a tier                                                                           | `key_` + ULID, secret `dfo_live_...` | API key, principal, write token, caller vouching                                       |
| owner   | The account a credential acts for                                                                                        | `user_...` or `guest_...`            | caller, principal                                                                      |
| release | One gated build of the reference graph, catalogue and model that answers are computed from                               | `rel-` + date + letter               | graph release, generation, catalogue version, search catalogue                         |

Terms that leave the wire: pin, tier (as storage), mint, door, ledger, rendering name, frame pair, served and posted ids, `capability_version`, `schema_version`, write token, slot, composition.

## 3. Quickstart

The quickstart is a page in the repository whose requests run in CI against the dev service (Q-07).

**A developer, first ten minutes.** `GET /v2` lists the release, the limits per tier, the formats and example questions. Then ask, and get rows. Reading needs no key.

```http
GET /v2/answers?q=ODA+from+Germany+to+Kenya+in+2022
Accept: application/json

HTTP/1.1 200 OK
Cache-Control: public, max-age=300, stale-while-revalidate=3600
ETag: "rel-20261212a.e41f"
{"release":"rel-20261212a","question":"ODA from Germany to Kenya in 2022","status":"definite",
 "sentence":"Official development assistance from Germany to Kenya, 2022, in current US dollars, from OECD DAC2a.",
 "parts":[{"index":0,"status":"definite",
   "dataset":{"id":"ds_5b0e2c9a7f3d41c2a6e81b77d0c9f312","href":"/v2/datasets/ds_5b0e2c9a7f3d41c2a6e81b77d0c9f312"},
   "assumptions":[{"code":"unit_default","about":"unit","value":"current US dollars",
                   "edit":{"set":{"unit":{"currency":"EUR","prices":"current"}}}}],
   "departures":[],"coverage":{"places":1,"from":2022,"to":2022,"series":1,"rows":1}}],
 "guides":["dfo","oecd-dac"],
 "next":[{"action":"get_data","method":"POST","href":"/v2/datasets/ds_5b0e.../versions"}]}
```

```http
POST /v2/datasets/ds_5b0e2c9a7f3d41c2a6e81b77d0c9f312/versions
Accept: text/csv
Prefer: wait=25

HTTP/1.1 200 OK
Content-Type: text/csv; charset=utf-8; header=present
Content-Location: /v2/datasets/ds_5b0e.../versions/cv_9d2a.../rows?format=csv
Link: </v2/datasets/ds_5b0e.../versions/cv_9d2a...>; rel="describedby"
Repr-Digest: sha-256=:q1V...=:

period,provider,provider_id,recipient,recipient_id,measure,unit,value,source
2022,Germany,country/DEU,Kenya,country/KEN,Official development assistance,USD current,301250000,OECD DAC2a
```

To create cards or read at a higher rate, sign in on developmentfinance.org and create a key on the account page, which calls `POST /v2/keys`. Send it as `Authorization: Bearer dfo_live_...`. In Python the two calls above are `dfo.ask("...").data()`.

**An agent, first tool calls.** Connect an MCP client to `https://api.developmentfinance.org/v2/mcp`. `tools/list` returns seven tools, and the server instructions tell the model to load the `dfo` guide first.

```text
{"method":"tools/call","params":{"name":"get_skill","arguments":{"id":"dfo"}}}
{"method":"tools/call","params":{"name":"get_data","arguments":{"question":"latest under-five mortality in Chad"}}}

{"result":{"structuredContent":{"dataset":"ds_0c41...","version":"cv_77ab...",
   "sentence":"Under-five mortality rate in Chad, per 1,000 live births, from UN IGME.",
   "series":[{"label":"Chad","unit":"deaths per 1,000 live births","first":{"period":"1990","value":214.8},
              "latest":{"period":"2023","value":103.3},"change":-0.519}],
   "cite":"https://api.developmentfinance.org/v2/datasets/ds_0c41.../versions/cv_77ab...",
   "files":{"csv":".../versions/cv_77ab.../rows?format=csv"}},
 "content":[{"type":"text","text":"Under-five mortality in Chad was 103.3 deaths per 1,000 live births in 2023 (UN IGME). Cite ds_0c41.../cv_77ab..."}]}}
```

One tool call. Inside the process it is one answer read and one version request.

## 4. Routes

27 public routes plus the MCP endpoint. Outside the contract sit `GET /readyz` (the startup probe), `GET /livez` (the liveness probe) and the worker's task route (Cloud Tasks with OIDC). The service accepts unauthenticated invocations behind the load balancer and authenticates in the application.

Cache classes are set by route class in one place. **I** immutable (`public, max-age=31536000, immutable`, strong ETag). **R** release-scoped (`public, max-age=300, stale-while-revalidate=3600`, ETag carries the release). **S** short (`public, max-age=60, stale-while-revalidate=600`, ETag). **P** private (`private, no-cache`, ETag). **N** `no-store`. Callers are **any** (anonymous allowed), **bearer** (an API key or an issuer token) and **owner** (the owner's credential).

| #   | Method | Path                                   | Purpose                                                                                   | Cache                    | Mode                          | Caller                      |
| --- | ------ | -------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------ | ----------------------------- | --------------------------- |
| 1   | GET    | `/v2`                                  | Service document with release, stability, limits per tier, formats, example questions     | R                        | sync                          | any                         |
| 2   | GET    | `/v2/openapi.json`                     | The contract                                                                              | R                        | sync                          | any                         |
| 3   | GET    | `/v2/answers?q=`                       | Interpret a question, as JSON, markdown or SSE by `Accept`                                | R, or N for SSE          | sync or stream                | any                         |
| 4   | POST   | `/v2/answers`                          | The same for a question split into parts or longer than a URL                             | N                        | sync or stream                | any                         |
| 5   | POST   | `/v2/datasets`                         | Store a definition, edit a dataset (`base` + `set` or `text`) or derive one from steps    | N                        | sync                          | any                         |
| 6   | GET    | `/v2/datasets/{id}`                    | Definition, sentence, members, latest stored version                                      | S                        | sync                          | any                         |
| 7   | GET    | `/v2/datasets/{id}/options?role=`      | Choices for one role or facet, with coverage                                              | R                        | sync                          | any                         |
| 8   | POST   | `/v2/datasets/{id}/versions`           | Get the current version, building if needed, as facts or rows by `Accept`                 | N                        | sync up to the wait, then job | any                         |
| 9   | GET    | `/v2/datasets/{id}/versions`           | Versions newest first, `since=cv_` for what changed                                       | S                        | sync                          | any                         |
| 10  | GET    | `/v2/datasets/{id}/versions/{cv}`      | Version facts                                                                             | I                        | sync                          | any                         |
| 11  | GET    | `/v2/datasets/{id}/versions/{cv}/rows` | Bytes by `format`, `layout`, `columns`, `group_by`, `totals`                              | I                        | sync, streamed                | any                         |
| 12  | GET    | `/v2/jobs/{id}`                        | Job state, progress, result or problem, long poll with `Prefer: wait`                     | N                        | sync, long poll               | any                         |
| 13  | DELETE | `/v2/jobs/{id}`                        | Cancel                                                                                    | N                        | sync                          | bearer that started it      |
| 14  | GET    | `/v2/nodes`                            | Batch get (`id=`), name lookup (`name=`), search (`q=`), list by `kind=`                  | R                        | sync                          | any                         |
| 15  | GET    | `/v2/nodes/{id}`                       | Describe one node, with source documentation and coverage in `view=full`                  | R                        | sync                          | any                         |
| 16  | GET    | `/v2/nodes/{id}/members?relation=`     | Members by relation, paged                                                                | R                        | sync                          | any                         |
| 17  | GET    | `/v2/releases/{release}`               | Release document. `current` answers `307` to the release id                               | I, or S for `current`    | sync                          | any                         |
| 18  | GET    | `/v2/releases/{release}/model`         | The graph model for a release                                                             | I                        | sync                          | any                         |
| 19  | POST   | `/v2/releases/{release}/checks`        | Check up to 2,000 candidate variable definitions                                          | N                        | sync                          | any                         |
| 20  | POST   | `/v2/cards`                            | Create a card or page                                                                     | N                        | sync                          | bearer                      |
| 21  | GET    | `/v2/cards`                            | List cards by `owner=me` or `published=true`, with `kind`, `source`, `since`, `q`         | P for `owner=me`, else S | sync                          | owner, or any for published |
| 22  | GET    | `/v2/cards/{id}`                       | A card drawn on its data, with `revision=`, `as_of=`, `expand=items`, `Accept: image/png` | S, or I with `revision=` | sync                          | any holding the id          |
| 23  | PATCH  | `/v2/cards/{id}`                       | Revise with `If-Match`                                                                    | N                        | sync                          | owner                       |
| 24  | DELETE | `/v2/cards/{id}`                       | Withdraw                                                                                  | N                        | sync                          | owner                       |
| 25  | POST   | `/v2/keys`                             | Issue a key to the signed-in user                                                         | N                        | sync                          | owner (user token)          |
| 26  | GET    | `/v2/keys`                             | List the owner's keys and usage                                                           | P                        | sync                          | owner                       |
| 27  | DELETE | `/v2/keys/{id}`                        | Revoke                                                                                    | N                        | sync                          | owner                       |
| MCP | POST   | `/v2/mcp`                              | MCP over Streamable HTTP. `GET` answers `405`, so the server opens no standing stream     | N                        | sync or stream                | any                         |

`GET /v2/datasets/spec_...` or `ops_...` with an `/api/v1` id answers `308` to its `ds_` id. An old `ocv_` id answers `308` to the `cv_` of the same bytes.

### MCP tools

Each tool runs in process over the routes above. A result carries the brief view as `structuredContent` and its markdown rendering as text content, at most 2,000 characters. Text taken from data, such as labels and titles, is fenced and marked as data (F-59). Annotations mark `describe` and `get_skill` as `readOnlyHint` and every tool as `idempotentHint`. CI counts API calls per tool call over the eval corpus.

| Tool        | Routes it calls                                                           | Description the model reads                                                                                                                                                                                                                                                                                  |
| ----------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `search`    | 3, or 4 for parts                                                         | "Ask DFO a data question in the user's words, or pass parts you have split. Returns what DFO understood: a sentence per part to check against the question, each dataset's id, assumptions you can change, and refusals with ready alternatives. Use get_data next."                                         |
| `refine`    | 7 when asked for choices, then 5                                          | "Change one thing about a dataset without asking again: places, groups, source, unit, price basis, years or measure. Pass `set` with the new values or `text` with the change in words. Pass `role` alone to list the choices that have data. Returns the new dataset id and its sentence."                  |
| `get_data`  | 3 when given a question, then 8 with `Prefer: wait=25`, or 12 given a job | "Get the facts of a dataset: coverage, unit, source, and for each series its first, latest, lowest and highest value and change, with file links and a citation. Pass a question, a dataset id, a version id, or a job id to rejoin a build. State figures from these facts and never compute them by hand." |
| `run_steps` | 5 (derive), then 8                                                        | "Rank, total, share, growth, compare, join or filter datasets. Pass every step of a plan at once and name each step to refer to it later. Returns a new dataset with its facts, usable like any other."                                                                                                      |
| `chart`     | 20 or 23, then 22 with `Accept: image/png`                                | "Draw a line, bar, key number, table, note or source card from a dataset (live) or a version (fixed), or list cards into a page. Revise a card you made by passing its id. Returns the card id, its link and the image."                                                                                     |
| `describe`  | 15 or 14, 6, 10 or 12, and the code registry in process for problem codes | "Explain any id a result printed: a place, indicator or source, a dataset, a version, a job, or a problem code."                                                                                                                                                                                             |
| `get_skill` | none, it reads a guide file in the image                                  | "Load a guide. Start with `dfo`. Answers list the source guides that apply."                                                                                                                                                                                                                                 |

Guides are static files in the image, published on the docs site and also listed as MCP resources.

## 5. Resources

### Answer

An answer is a response, not a stored resource. The same question under the same release and engine build gives the same body, whether from the edge, the shared memo or a fresh run. Callers keep the dataset and version ids it names.

A part is `definite`, `candidates`, `no_data` or `unsupported` (I-27). The answer takes the part status when all parts agree and `mixed` when they differ. A question that is not a data lookup is `declined`, with a `refusal` at answer level whose code is `out_of_scope`, `requires_analysis` or `catalogue_question` (I-34, F-04). A part cut by the 15 s budget sets `partial: true`, and the answer is not memoised (Q-16).

The brief view (default, at most 2,000 characters) is the quickstart body. The full view adds these members to each part.

```text
{"tokens":[{"kind":"measure","text":"Official development assistance","node":"dc/topic/ODA","origin":"dfo"},
           {"kind":"provider","text":"Germany","node":"country/DEU","origin":"base"}],
 "members":44,"preview":{"label":"Kenya","period":"2022","value":301250000,"unit":"USD current"},
 "candidates":[],"warnings":[{"code":"binding_folded","detail":"Two parts named the same series."}],"partial":false}
```

The answer has 72 fields in 5 levels, against 788 fields and 12 levels today (P-04).

| Level | Object                                    | Fields                                                                                                                                          | Count |
| ----- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ----: |
| 1     | answer                                    | release, question, status, sentence, parts, refusal, warnings, guides, next, as_of                                                              |    10 |
| 2     | part                                      | index, question, status, dataset, sentence, tokens, assumptions, departures, coverage, members, candidates, preview, refusal, warnings, partial |    15 |
| 3     | dataset ref, token, assumption, departure | id, href; kind, text, node, origin; code, about, value, edit; code, about, asked, served, edit                                                  |    15 |
| 3     | coverage, candidate, preview              | places, from, to, series, rows, held_back, gaps_known; dataset, sentence, reason; label, period, value, unit                                    |    14 |
| 3     | refusal, warning, next                    | code, action, detail, pointer, retry_after, alternatives, next; code, detail; action, method, href, body                                        |    13 |
| 4, 5  | alternative, edit                         | label, node, edit; set, text                                                                                                                    |     5 |

Repeated names count once. A `set` value is a definition fragment, defined once in the dataset schema. `as_of` is the UTC day a relative date such as "last year" was read against.

A definite part always has a sentence (I-23). Every departure and assumption names the edit that clears it (I-25). Direction comes only from the question's words (I-31). An ambiguous name refuses `entity_ambiguous` with choices (I-32). Every dataset an answer names, candidates included, is stored, so choosing a candidate costs no call.

### Dataset

```text
{"id":"ds_c13e...","kind":"base","based_on":"ds_8e41...",
 "sentence":"Aid from Germany to Kenya and Uganda by sector, 2022, in current US dollars, from OECD CRS.",
 "members":{"count":12},
 "latest":{"version":"cv_51ab...","created_at":"2026-12-02T03:10:00Z","href":"/v2/datasets/ds_c13e.../versions/cv_51ab..."},
 "links":{"versions":"/v2/datasets/ds_c13e.../versions","options":"/v2/datasets/ds_c13e.../options"}}
```

The full view adds `definition` (or `derive`), `members.items` (node ids, I-12) and `created_at`.

The base definition grammar, with the invariant each member carries:

```text
{"identity_version":2,
 "shape":{"measure":"dc/topic/ODA","slots":{"sector":null}},        or {"variable":"<node id>"}         (I-06, I-07)
 "roles":{"provider":["country/DEU"],"recipient":["country/KEN","country/UGA"]}, OR within, AND across (I-09)
 "open_roles":["sector"],                                             one series per member with data
 "window":{"kind":"range","from":2015,"to":null,"include":[]},        all, latest or range              (I-04, I-37)
 "unit":{"currency":"USD","prices":"current"},                        base_year exactly when constant   (I-45)
 "facets":{"provenance":"dc/s/OECD_CRS","measurement_method":null,"unit":null}}   null is a binding (I-10)
```

A derived definition names inputs and steps. An input that names a dataset follows its newest version, and one that names a version is fixed. Steps run in order, each names itself with `as`, and the last step is the output. Operations are `rank`, `aggregate`, `share`, `growth`, `compare`, `join`, `filter`, `sum` and `ratio` (F-38). Periods may be relative (`"latest"`, `{"last":3}`) and resolve at build time.

```text
{"derive":{"inputs":{"aid":"ds_c13e...","total":{"dataset":"ds_dac0...","version":"cv_2f10..."}},
           "steps":[{"as":"s","op":"share","input":"aid","of":"total","by":"recipient"},
                    {"as":"top","op":"rank","input":"s","by":"value","order":"desc","limit":10,"period":"latest"}]}}
```

The forms of `POST /v2/datasets`:

| Body                                    | Effect                                                                                                                                       |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `{"definition":{...}}`                  | Canonicalise, hash, store if absent                                                                                                          |
| `{"base":"ds_...","set":{...}}`         | Replace each named member whole, `null` clears, other members stay. No model call (I-13). A shape change refuses `edit_changes_shape` (I-06) |
| `{"base":"ds_...","text":"only Kenya"}` | Read the stated scope once (F-08), apply it as a `set`, and echo the `set` so the edit can be replayed                                       |
| `{"derive":{...}}`                      | Check the steps against their rules and store. A failed rule refuses with its code, such as `rollup_not_summable` (I-41)                     |

Every form replies `200` with an answer of one part. The id is `ds_` plus the first 32 hex of SHA-256 over the RFC 8785 form of the NFC-normalised definition (I-01, I-03). Identity version 2 keys slots by property from a fixed taxonomy, so no graph state enters the id (I-02, Q-05). The server recomputes the id and byte-compares on store (I-11).

A dataset is never deleted (F-28). `latest` is the newest stored version, and reading it never builds. Options (route 7) take `role=recipient|provider|place|source|unit|<facet>`, are paged, and list only choices with data, each with node id, label and coverage (F-07).

### Version

The facts block, in the brief view:

```text
{"id":"cv_77ab...","dataset":"ds_0c41...","created_at":"2026-12-02T03:10:00Z",
 "sentence":"Under-five mortality rate in Chad, per 1,000 live births, from UN IGME.",
 "coverage":{"places":1,"from":1990,"to":2023,"series":1,"rows":34,"held_back":["2024 (projected)"],"gaps_known":true},
 "series":[{"label":"Chad","unit":"deaths per 1,000 live births","first":{"period":"1990","value":214.8},
            "latest":{"period":"2023","value":103.3},"lowest":{"period":"2023","value":103.3},
            "highest":{"period":"1990","value":214.8},"change":-0.519}],
 "series_total":1,"citation":[{"source":"UN IGME","level":"compiled","licence":"CC-BY-4.0"}],
 "files":{"csv":".../rows?format=csv","parquet":".../rows?format=parquet","bundle":".../rows?format=bundle"},
 "warnings":[],"next":[{"action":"run_steps","method":"POST","href":"/v2/datasets"}]}
```

The full view adds `dimensions` for building cards (F-41), `digest`, and `trace` with graph revision, source revisions, window and its origin, elected facet per axis and conversions (I-58). A derived version adds `inputs` (the input versions read) and `resolved_periods`.

The id hashes the canonical frame bytes alone (I-15). Facts are computed once at build time and stored, and every figure equals a row (I-43). The brief view lists at most ten series, then `series_total` and a `next` link. Partial and projected years are held back unless the definition asks for them (I-37). A `latest` read serves one period for the whole frame (I-38).

Rows (route 11) take `format=csv|xlsx|parquet|json|bundle`, `layout=long|wide`, `columns=`, `group_by=` and `totals=include|exclude` (default exclude, F-16). `group_by` regroups within the version and never sums across variables, which is a derive step (I-17). A multi-member dataset has one stacked layout and one column order (F-17). Every response carries `Repr-Digest` (F-18). A bundle adds `CITATION.cff`, `SOURCES.md`, `datapackage.json`, the definition and the reproducing request (I-57). Spreadsheet cells cannot execute (I-60).

A version is `available` or `withdrawn`, and while building it is visible only through its job. Every version is kept. A withdrawn version answers `410 version_withdrawn` with `replaced_by` (I-19, F-27).

### Job

```text
{"id":"job_01JF3...","kind":"build","dataset":"ds_44d0...","status":"running",
 "progress":{"rows_written":910000,"rows_estimated":1840000},"created_at":"2026-12-12T10:02:11Z","result":null,"error":null}
```

Statuses are `queued`, `running`, `cancelling`, `succeeded`, `failed` and `cancelled`. `result` holds `{"version":"cv_...","href":"..."}` once the version can be served, never before (I-22). `error` is the problem the synchronous call would have returned. An identical request joins the running job, whose key is the dataset plus its upstream fingerprint (F-13). Progress updates every 1.5 s. A job survives a worker restart through its lease and fencing token (G-07). A finished job is readable for 30 days, then answers `410 job_expired` naming the version it produced.

Cancel (route 13) is open to the credential that started the job. The job moves to `cancelling` and stops at its next slice (F-14). Once another caller has joined, cancel answers `409 job_shared` with action `stop`, and the build runs on.

### Node

```text
{"id":"country/KEN","kind":"place","label":"Kenya","origin":"base","links":{"members":"/v2/nodes/country/KEN/members"}}
```

Kinds are `place`, `group`, `organisation`, `indicator`, `source`, `code`, `class` and `property`. The full view adds source documentation for sources (F-31), coverage by place and year for indicators, narrowed by `place=` (F-33), and model neighbours for classes and properties. Every node names its origin (I-59).

Route 14 takes one query mode per call:

- `id=`, up to 50 (F-35)
- `name=`, up to 25, each entry `found`, `ambiguous` with choices, or `not_held` (F-34, G-12)
- `q=`, a search that includes model terms (F-65)
- `kind=`, a paged list, giving browse roots for `group` and `source` (F-37), and the full indicator list as one file with `format=parquet` (F-32)

Route 16 relations are `member`, `child`, `code`, `variable` and `dataset` (F-36). Node ids stay the same across releases.

### Release

```text
{"id":"rel-20261212a","created_at":"2026-12-12T06:00:00Z","graph_revision":"dc-2026-12-11",
 "counts":{"sources":31,"indicators":18402,"places":312},
 "sources":[{"id":"dc/s/OECD_CRS","label":"OECD CRS","indicators":2204}],
 "examples":["ODA from Germany to Kenya since 2015"],"previous":"rel-20261211c",
 "links":{"model":"/v2/releases/rel-20261212a/model","checks":"/v2/releases/rel-20261212a/checks"}}
```

A release document is immutable (F-30). `current` answers `307` to the newest release. The model document (route 18) holds classes, properties and their usage by origin in one read, and `origin=` narrows it (F-65, N-12). A release being built never blocks a read, because the previous release serves (Q-16). Checks (route 19) take up to 2,000 candidate rows and return findings per row (F-66). More rows answer `413 too_many_rows` with action `fix`. A check posted to `current` runs on the newest release and names it in the report.

### Card

Kinds are `line`, `bar`, `key_number`, `table`, `note`, `source` and `page`, which orders other cards with text (F-42, F-45).

```text
{"id":"card_01JF4...","kind":"bar","revision":2,"owner":"user_9f2c","title":"German aid by sector",
 "source":{"dataset":"ds_c13e..."},"select":{"series":"sector","limit":10},"drawn_on":{"version":"cv_51ab..."},
 "published":false,"created_at":"2026-12-12T10:20:00Z","payload":{"...":"resolved values, one per frame row"},
 "links":{"rows":"/v2/datasets/ds_c13e.../versions/cv_51ab.../rows?format=csv"}}
```

A page is `{"kind":"page","items":["card_01JF4...","card_01JF5..."],"text":"..."}`, and `expand=items` draws every item in the same response.

A source naming only a dataset is live and draws on its latest stored version when read. A source naming a version is fixed. Every value shown matches exactly one frame row (I-42). `select` order and the limits of I-66 hold. A live card whose latest version fails I-67 draws on the last compatible version and says so. `as_of=2026-03-03` shows the revision and version that were current that day, from stored timestamps (F-46). `revision=n` is immutable. The card id grants read (I-62). Revise and withdraw need the owner and `If-Match`. Each owner may create 500 cards a day (I-63).

A card is `active`, with numbered revisions, until `withdrawn`, after which it answers `410` and is purged from the edge (F-48). A guest's cards move to the user on sign-in by a `PATCH` of `owner` to `"me"`, sent with a user token whose `guest` claim names the current owner.

### Key

```text
{"id":"key_01JF6...","name":"laptop script","prefix":"dfo_live_3Hq","owner":"user_9f2c","tier":"user",
 "created_at":"2026-12-12T10:30:00Z","last_used_at":"2026-12-12T11:02:40Z",
 "usage":{"today":{"answer":41,"build":7,"write":3}},"revoked_at":null}
```

The secret `dfo_live_...` is returned once at creation, and only its hash is stored. `usage` counts origin requests only, because edge hits are not counted per key. A key is `active` until `revoked`. A user may hold 10 keys and issue 10 a day. First-party keys (`tier: first_party`, exempt from daily allowances, I-63) are issued by an operator command, not by this route.

## 6. Journeys

Hop costs used below are client to Cloudflare to the API 30 to 80 ms [E], a Postgres statement 2 to 10 ms [E, A18 §1], a token check in process under 1 ms [E], and Cloud Tasks dispatch to a warm worker 0.1 to 0.5 s [A].

### (a) Ask, streamed and buffered

```http
GET /v2/answers?q=aid+from+Germany+to+Kenya+by+sector+2022
Accept: text/event-stream

HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-store

id: 1
event: accepted
data: {"release":"rel-20261212a","trace_id":"4bf92f3577b34da6a3ce929d0e0e4736"}

id: 2
event: interpretation
data: {"parts":[{"question":"aid from Germany to Kenya by sector in 2022"}]}

id: 3
event: part
data: {"index":0,"status":"definite","dataset":{"id":"ds_8e41..."},"sentence":"..."}

id: 4
event: result
data: { ...the whole answer, byte-equal to the buffered body... }
```

Buffered, the same URL with `Accept: application/json` returns the `result` payload as the body, with `200`, `ETag` and class R caching. Only this JSON form is cached at the edge. SSE and markdown repeats are served from the shared memo at the origin. A client keeps the last `part` per index and the `result`. A dropped stream is recovered by repeating the GET, which the shared memo answers. One round trip.

| Step                         | Mechanism                                                                                     | Expected                                                    | Target p50 / p95 |
| ---------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ---------------- |
| First event                  | `accepted` flushed before any model call                                                      | 0.1 to 0.3 s [E]                                            | 0.3 / 0.5 s      |
| Repeat wording, any instance | Edge hit for JSON, else a Postgres memo replay                                                | 0.05 to 0.3 s [E], memo service time 1 to 4 ms [M, A18 §2a] | 0.2 / 0.5 s      |
| Interpretation shown         | Extraction                                                                                    | 1.0 to 1.4 s [M, A18 §1]                                    | 1.3 / 2.5 s      |
| Complete, cold               | Graph reads bounded at 2.5 s and hedged at 0.5 s, extra passes started early, one 15 s budget | p50 about 3 s [E, floor 2.6 to 4.3 s M], p95 under 10 s [E] | 4 / 10 s         |

The cold p95 depends on the bounded reads removing the tail. Today's engine p99 is 20.9 s [M, A15].

### (b) Refine

Choosing a candidate costs nothing, because each candidate already has a dataset id. Changing one thing takes an edit, and a picker reads options first.

```http
GET /v2/datasets/ds_8e41.../options?role=recipient&page_size=20

HTTP/1.1 200 OK
Cache-Control: public, max-age=300, stale-while-revalidate=3600
{"items":[{"id":"country/KEN","label":"Kenya","coverage":{"from":1995,"to":2023,"rows":2911}},
          {"id":"country/UGA","label":"Uganda","coverage":{"from":1995,"to":2023,"rows":2804}}],
 "next_page_token":"c2Vj..."}
```

```http
POST /v2/datasets
Content-Type: application/json
{"base":"ds_8e41...","set":{"roles":{"recipient":["country/KEN","country/UGA"]}}}

HTTP/1.1 200 OK
{"status":"definite","parts":[{"index":0,"status":"definite",
  "dataset":{"id":"ds_c13e...","href":"/v2/datasets/ds_c13e..."},
  "sentence":"Aid from Germany to Kenya and Uganda by sector, 2022, in current US dollars, from OECD CRS.",
  "assumptions":[],"departures":[]}]}
```

An impossible edit is a part with `status: no_data` and a refusal whose `alternatives` are ready edits (F-07). One round trip per change, plus one cacheable options read when a picker opens.

| Step                | Mechanism                                             | Expected                             | Target p50 / p95 |
| ------------------- | ----------------------------------------------------- | ------------------------------------ | ---------------- |
| Options, first read | Graph reads of one role                               | 0.25 to 1.3 s [M, A18 §2b]           | none set         |
| Options, repeat     | Edge or graph cache                                   | about 10 ms server [M, A18 §2b]      | none set         |
| Edit                | Document surgery, reads of the edited scope, no model | 0.65 s p50, 2.0 s p90 today [M, A15] | 0.6 / 2 s        |

### (c) A small table in one step

This is the quickstart's second request. When a version is current, the reply is `200` with the bytes and a `Content-Location` naming the immutable rows URL. When none is stored, the API enqueues a build and waits on the job row up to the wait. A build that finishes in time answers `201 Created` with the version's `Location` and the bytes. Otherwise the reply is a job.

```http
HTTP/1.1 202 Accepted
Location: /v2/jobs/job_01JF2...
Retry-After: 3
Preference-Applied: wait=25
{"id":"job_01JF2...","status":"running","progress":{"rows_written":0,"rows_estimated":84000}}
```

One round trip for a stored version and for builds inside the wait.

| Case                           | Mechanism                                                                              | Expected                                                                                | Target p50 / p95 |
| ------------------------------ | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------- |
| Stored version, agent          | Two Postgres reads, and a fingerprint read only when the last check is over 15 min old | 0.3 / 1.2 s [E]                                                                         | 0.6 / 1.5 s      |
| Stored version, browser bytes  | Edge hit on the rows URL                                                               | 0.05 to 0.15 s [E]                                                                      | 0.3 s TTFB       |
| First build under 100,000 rows | Dispatch, then the build on the worker                                                 | 7.2 s at 10 members and 15.1 s at 44 today [M, A18 §2c], plus 0.1 to 0.5 s dispatch [A] | 5 / 15 s         |

The first-build p50 needs the member walk after the head lookup and Arrow CSV parsing on the worker. Small builds share one worker queue with large ones. If dispatch p95 passes 1 s, small builds move to a direct call to the worker with no contract change.

### (d) A large table

```http
POST /v2/datasets/ds_44d0.../versions
Accept: application/vnd.apache.parquet
Prefer: wait=25

HTTP/1.1 202 Accepted
Location: /v2/jobs/job_01JF3...
Retry-After: 8
{"id":"job_01JF3...","status":"running","progress":{"rows_written":0,"rows_estimated":1840000}}
```

```http
GET /v2/jobs/job_01JF3...
Prefer: wait=60

HTTP/1.1 200 OK
Preference-Applied: wait=60
{"id":"job_01JF3...","status":"succeeded","progress":{"rows_written":1838412,"rows_estimated":1840000},
 "result":{"version":"cv_a0f1...","href":"/v2/datasets/ds_44d0.../versions/cv_a0f1..."}}
```

```http
GET /v2/datasets/ds_44d0.../versions/cv_a0f1.../rows?format=parquet

HTTP/1.1 200 OK
Content-Type: application/vnd.apache.parquet
Cache-Control: public, max-age=31536000, immutable
ETag: "sha256-7f3c..."
Repr-Digest: sha-256=:fzw...=:
Cache-Tag: cv_a0f1...,ds_44d0...
```

Cancel is `DELETE /v2/jobs/job_01JF3...`, which answers `200` with `status: cancelling`. A failed build reads `"status":"failed","error":{...}` with `200` on the job read. Round trips are three plus one long poll per minute of build. The waiting request checks the job row every 250 ms, so completion is seen within about 0.25 s [E], against up to 8 s of poll quantisation today [M, A18 C12]. The target is build + 1 s at p50 and build + 3 s at p95. If first reads of files over 100 MB pass 5% of reads, files above a size threshold answer `307` to a short-lived signed URL, with no other change to the contract.

### (e) An agent states a latest value

The agent makes one `get_data` call with a question (section 3). In process, and over plain HTTP, it is two calls.

```http
GET /v2/answers?q=latest+under-five+mortality+in+Chad     -> 200, names ds_0c41...

POST /v2/datasets/ds_0c41.../versions
Accept: text/markdown
Prefer: wait=25

HTTP/1.1 200 OK
Content-Type: text/markdown; charset=utf-8

**Under-five mortality rate in Chad**, per 1,000 live births, from UN IGME.
Version `ds_0c41.../cv_77ab...`, kept, cite this. 1 series, 1990 to 2023. 2024 is held back as projected.
Latest 2023: 103.3. First 1990: 214.8. Lowest 2023: 103.3. Highest 1990: 214.8. Change -51.9%.
Files: csv, parquet. Next: run_steps, chart.
```

With `Accept: application/json` the same request returns the facts block. The agent reads `series[0].latest` and states it (I-43). If the build passes 25 s, the tool returns the job id and the line "Building. Call get_data with job job_01JF... to continue." Two HTTP calls, one tool call (Q-15).

| Step                             | Mechanism                                            | Expected                                                   | Target p50 / p95 |
| -------------------------------- | ---------------------------------------------------- | ---------------------------------------------------------- | ---------------- |
| Answer                           | Memo or edge for a repeat, else as (a)               | 0.1 to 0.3 s repeat, about 3 s cold [E]                    | as (a)           |
| Facts of a stored version        | Stored facts JSON, labels from the release in memory | 0.1 to 0.3 s [E]                                           | 0.6 / 1.5 s      |
| Whole tool call, repeat question | Both steps in process                                | under 0.6 s p50 [E], against 1.5 to 3 s today [E, A18 §2d] | 2 API calls      |

### (f) Analysis steps

```http
POST /v2/datasets
{"derive":{"inputs":{"aid":"ds_c13e..."},
  "steps":[{"as":"top","op":"rank","input":"aid","by":"value","order":"desc","limit":10,"period":"latest"}]}}

HTTP/1.1 200 OK
{"status":"definite","parts":[{"index":0,"status":"definite","dataset":{"id":"ds_d9a2..."},
  "sentence":"Top 10 sectors of aid from Germany to Kenya and Uganda by value, latest year with data."}]}
```

```http
POST /v2/datasets/ds_d9a2.../versions
Prefer: wait=25
-> 201 Created, Location: /v2/datasets/ds_d9a2.../versions/cv_e7c0..., with the facts block
```

The version records the input versions it read and the period `latest` resolved to (I-58, F-39). Recomputing on newer data is another `POST .../versions` (F-29). Two round trips per plan of any depth.

| Step   | Mechanism                                          | Expected                                             | Target   |
| ------ | -------------------------------------------------- | ---------------------------------------------------- | -------- |
| Derive | Canonicalise, check rules, one insert              | 0.05 to 0.2 s [E]                                    | none set |
| Build  | Stored input frames, the pure engine on the worker | 0.14 to 0.95 s today [M, A18 §2d], plus dispatch [A] | none set |

### (g) Card and page

```http
POST /v2/cards
Authorization: Bearer eyJhbGciOiJFUzI1NiIs...    (website token, sub user_9f2c, 10 minutes)
Idempotency-Key: 6c3b8f0e-1f7a-4b39-9d39-1a2b3c4d5e6f
{"kind":"bar","title":"German aid to Kenya and Uganda by sector",
 "source":{"dataset":"ds_c13e..."},"select":{"series":"sector","limit":10}}

HTTP/1.1 201 Created
Location: /v2/cards/card_01JF4...
ETag: "r1"
{"id":"card_01JF4...","revision":1,"owner":"user_9f2c","kind":"bar","drawn_on":{"version":"cv_51ab..."},"payload":{...}}
```

```http
PATCH /v2/cards/card_01JF4...
If-Match: "r1"
{"title":"German aid by sector"}

HTTP/1.1 412 Precondition Failed
Content-Type: application/problem+json
{"type":"https://docs.developmentfinance.org/codes/edit_conflict","code":"edit_conflict","status":412,
 "action":"fix","detail":"The card is at revision 2. Read it again and reapply the change.","current":"\"r2\""}
```

A `PATCH` without `If-Match` answers `428`. A page is created the same way with `"kind":"page","items":[...]`, and opening a shared page is one read, `GET /v2/cards/card_01JF5...?expand=items`. One round trip to create, one to open.

| Step              | Mechanism                           | Expected          | Target                    |
| ----------------- | ----------------------------------- | ----------------- | ------------------------- |
| Create            | Frame read, validation, two inserts | 0.1 to 0.4 s [E]  | none set                  |
| Open a fixed page | Edge                                | 0.05 to 0.2 s [E] | one cacheable read (N-08) |
| Open a live page  | Origin, latest version per card     | 0.1 to 0.5 s [E]  | one cacheable read        |

### (h) Cite, and reopen a year later

The citation is the version URL `https://api.developmentfinance.org/v2/datasets/ds_c13e.../versions/cv_51ab...`. A year later it returns the same facts, and its rows URL the same bytes, because every version is kept and both ids are content hashes. Newer data is one read, and a withdrawn version names its replacement.

```http
GET /v2/datasets/ds_c13e.../versions?since=cv_51ab...

HTTP/1.1 200 OK
{"items":[{"version":"cv_b2d7...","created_at":"2027-11-30T03:00:00Z",
           "changes":{"series_changed":3,"latest_period":{"was":"2022","now":"2023"}}}]}

GET /v2/datasets/ds_c13e.../versions/cv_9a01...      (a withdrawn version)

HTTP/1.1 410 Gone
Content-Type: application/problem+json
{"code":"version_withdrawn","action":"stop","status":410,"detail":"Withdrawn at the source's request on 2027-03-02.",
 "replaced_by":"/v2/datasets/ds_c13e.../versions/cv_b2d7..."}
```

A citation made under `/api/v1` with a `spec_` id answers `308` to its `ds_` id. One round trip, an edge hit at 0.05 to 0.2 s [E].

### (i) Failures a caller can act on

Every failure carries `action`. A client switches on it and needs no code table (Q-08). A refusal inside an answer is a `200`.

```text
{"status":"no_data","parts":[{"index":0,"status":"no_data","refusal":{"code":"entity_ambiguous","action":"fix",
  "detail":"\"Congo\" names two countries.","pointer":"/q",
  "alternatives":[{"label":"Republic of the Congo","node":"country/COG","edit":{"set":{"roles":{"recipient":["country/COG"]}}}},
                  {"label":"Democratic Republic of the Congo","node":"country/COD","edit":{"set":{"roles":{"recipient":["country/COD"]}}}}]}}]}
```

Overload and a rate limit:

```http
HTTP/1.1 503 Service Unavailable
Retry-After: 4
Content-Type: application/problem+json
{"code":"capacity_exhausted","action":"retry","retry_after":4,"status":503,"detail":"Interpretation capacity is full."}

HTTP/1.1 429 Too Many Requests
Retry-After: 21
RateLimit-Policy: "answer";q=60;w=60
RateLimit: "answer";r=0;t=21
{"code":"rate_limited","action":"retry","retry_after":21,"status":429}
```

With Gemini failing, a new wording answers `503 model_unavailable` with action `retry`, and every other route keeps working (K-13). With Data Commons failing, a version request serves the last stored version with a warning `upstream_unavailable` ("Not checked for newer data since 2026-12-11"). With no stored version it answers `503 upstream_unavailable` with action `retry`. A failure after a stream has started is an `error` event holding the problem, and the stream ends.

## 7. Conventions

**Naming.** Plural nouns, snake_case fields, no surface prefixes, no custom verbs. Roles on the wire are `provider`, `recipient` and `place`. Request schemas are closed, and an unknown field refuses `request_invalid` at its JSON pointer (IW-01, G-03).

**Identifiers and stability.** `ds_` and `cv_` are content hashes anyone can recompute from published test vectors. `job_`, `card_` and `key_` are ULIDs. Node ids are Data Commons ids. Releases are `rel-` plus date and letter. No id is reused, and a removed thing answers `410`. Old `spec_`, `ops_` and `ocv_` ids answer `308` from a mapping table written once.

**Problems.** RFC 9457, `application/problem+json`, `no-store`. The members are `type` (`https://docs.developmentfinance.org/codes/{code}`, a static page per code, F-54), `title`, `status`, `detail`, `code`, `action`, `retry_after` (seconds, beside `Retry-After`), `pointer`, `alternatives` (ready edits or nodes), `next` (a ready request) and `trace_id`. One code has one status everywhere. Each route declares its codes in OpenAPI, and the registry only grows (G-02).

The three actions:

- `retry`, the same request after `retry_after`
- `fix`, a changed request, guided by `pointer`, `alternatives` or `next`
- `stop`, do not repeat the request

Statuses used:

- 400 `request_invalid`, 401 `unauthenticated`, 403 `forbidden`, 404 `not_found`
- 409 `job_shared` and `idempotency_key_in_use`, 410 `version_withdrawn`, `card_withdrawn`, `job_expired` and `sunset`
- 412 `edit_conflict`, 413 `too_many_rows`, 415 `unsupported_media_type`, 422 card and request rules such as `select_limit_exceeded` and `idempotency_key_reused`, 428 `precondition_required`
- 429 `rate_limited`, 500 `internal_error`, 502 `upstream_error`, 503 `capacity_exhausted`, `model_unavailable` and `upstream_unavailable`, 504 `deadline_exceeded`

A refusal of a question or an edit stays inside a `200` answer as a `refusal` object with the members `code`, `action`, `detail`, `pointer`, `retry_after`, `alternatives` and `next`, so one parser reads both (IW-03 kept).

**Versioning and deprecation.** The major is in the path. `/v2` ships as a preview, and `GET /v2` says `"stability":"preview"`. During the preview a breaking change needs the owner's approval, a changelog entry and the first-party consumers moved in the same release. v2 is declared stable once the website, the SDK and the MCP adapter run on it. From then on, change within `/v2` is additive only, and clients must accept unknown fields and enum members, as the conventions page states and the SDK tests check. A removal is announced at least six months ahead with `deprecated: true` in OpenAPI, `Deprecation` (RFC 9745) and `Sunset` (RFC 8594) headers, and `Link: rel="deprecation"`. `oasdiff breaking` against the last released document is a required check, and a breaking change after stability means `/v3`. `/api/v1` carries `Deprecation` and `Sunset` from the day v2 ships. It is removed soon after the first-party consumers move, once the website's key table confirms there are no outside keys.

**Pagination.** `page_size` (default 50, maximum 500) and an opaque `page_token` bound to the query. The body is `{"items":[...],"next_page_token":"..."}`, with `Link: rel="next"`.

**Views.** `view=brief` (default) or `view=full`. Brief answers and versions are capped at 2,000 characters, tested in CI. `Accept: text/markdown` returns the brief view through one renderer in the API, which also feeds the MCP adapter and the SDK's printed form. The markdown represents the brief JSON and is never a second source. `view=full` with markdown answers `406`. There are no field masks and no embedding.

**Caching and validators.** Five classes (section 4), set by route class and checked by a CI test of every route. Every GET has a strong `ETag` and answers `304` on `If-None-Match`. Release-scoped ETags carry the release and the engine build. An answer with a relative date takes `max-age` up to the next UTC midnight. Routes 3, 8 and 10 send `Vary: Accept`, but the edge is assumed not to vary on `Accept`, so for route 3 only the JSON form is edge-cached and SSE and markdown repeats come from the shared memo. Takedown purges by `Cache-Tag`. A route whose bytes are the same for every caller is cached at the edge whatever `Authorization` holds, and the origin marks caller-dependent responses `private`. Edge hits are not counted per key.

**Reads change nothing.** No read creates a version or job, moves a latest pointer or changes a resource. `GET .../rows` renders formats and layouts from the stored canonical table as a stream, a representation of stored data that builds no version. Two exceptions are named: the answer route inserts, if absent, the content-addressed datasets it names, and the rate limiter counts every origin request. Memo fills are cache writes and are named too. The CI test runs every GET and exempts these writes by name.

**Long-running work.** One protocol. Route 8 and the job read take `Prefer: wait=N` (RFC 7240, default 25, maximum 60), and `Preference-Applied` echoes it. `Prefer: respond-async` returns `202` at once. A `202` always carries `Location` and `Retry-After`. `priority=background` admits a build only when the worker has spare slots (F-60).

**Idempotency.** Datasets and versions are idempotent by construction. `POST /v2/cards` and `POST /v2/keys` take `Idempotency-Key`. The header name comes from an IETF draft whose status is unverified, and its behaviour is the one defined here. The key and an RFC 8785 fingerprint of the body are kept 24 hours (G-13). A repeat with the same body returns the first response. A different body answers `422 idempotency_key_reused`. A repeat while the first request runs answers `409 idempotency_key_in_use` with action `retry`.

**Streaming.** Routes 3 and 4 stream on `Accept: text/event-stream`. There are five events, `accepted`, `interpretation`, `part`, `result` and `error`, each with an `id`, and a comment every 15 s. `result` equals the buffered body. OpenAPI 3.1 describes the events with an `x-sse-events` extension.

**Rate limits and overload.** One policy file maps tier (`anonymous`, `guest`, `user`, `first_party`) and request class (`answer`, `build`, `read`, `write`) to a rate per minute, with daily allowances for writes (cards 500, keys 10). `GET /v2` publishes the limits. Anonymous callers are counted by an HMAC of the client address (G-14). Each instance caps concurrency per class with a queue of up to 2 s, then answers `503` with `Retry-After`. Every `429` and `503` carries `Retry-After` and a problem body. Responses that are not `public` carry `RateLimit-Policy` and `RateLimit` (F-62). These names come from an IETF draft whose syntax changed between revisions and whose status is unverified, so their syntax and meaning are those shown in journey (i) and defined here: `q` is the quota, `w` the window in seconds, `r` what remains and `t` the seconds until reset. Cloudflare's per-IP rule stays as a flood guard at ten times the anonymous rate.

**Authentication.** `Authorization: Bearer` holds an API key or an issuer token. An API key (`dfo_live_...`) is checked against the API's own table of hashes. An issuer token is a JWT (RFC 7519, ES256, at most 10 minutes, audience `api.developmentfinance.org`) signed by a trusted issuer and verified in process against the issuer's published keys. The issuers are the website, for signed-in users and guests, and the Studio harness, for its sessions. Both sign subjects in the website's account namespace (`user_...`, `guest_...`), so a person's cards have one owner wherever they were made. With no credential a caller is in the anonymous tier, which may call every route except card writes and keys. The owner of a card or key is the subject of the credential that created it. Shared-secret principals, write tokens and caller-vouching headers do not exist in v2.

**Observability.** W3C `traceparent` is accepted and passed to the worker, Gemini and Data Commons calls. Every response carries `Trace-Id` and `Server-Timing` (`db`, `llm`, `dc`, `queue`, `total`). An edge copy keeps the trace id of the origin request that produced it, and `Age` shows it is a copy. Each request writes one log line with route, status, tier, cache result, model calls, tokens, Data Commons calls and compute milliseconds (F-72, Q-14).

## 8. What the contract guarantees

| Promise                                                                    | Test that enforces it                                                                                             |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| The stream's `result` event equals the buffered body                       | Every eval corpus case is run both ways in CI and compared byte for byte (Q-17)                                   |
| A version URL returns the same bytes for ever, or `410` with a replacement | A nightly job re-hashes stored rows against `cv_`, and a takedown test checks `410` and `replaced_by`             |
| The same definition gives the same `ds_` on any instance and release       | Published identity vectors for version 2, and a test that every old vector maps to exactly one new id             |
| Every failure names an action                                              | Schemathesis over the committed OpenAPI, and a registry test that every code has one status and one action        |
| No GET changes a resource                                                  | Every GET in the suite runs against a snapshot of the resource tables, exempting only the named writes         |
| Brief views fit 2,000 characters, and markdown renders the brief JSON      | A size test on every brief example and corpus answer, and a test that the markdown shows only brief fields        |
| Every route sends the headers of its cache class                           | The cache-header matrix test                                                                                      |
| No change breaks a v2 caller after stability                               | `oasdiff breaking` against the last released document, as a required check                                        |
| Every route is served, documented and needed                               | A route-budget test fails on a route missing from the journey or disposition tables, and examples run against dev |
| An agent task costs few API calls                                          | API calls per MCP tool call counted over the eval corpus, with a ceiling per tool                                 |
| Figures an agent states equal rows                                         | A test that every fact in a version's facts block matches a frame row (I-43)                                      |

## 9. Decisions and the alternatives considered

**Answers are cacheable reads with no stored id.** The alternative was a stored interpretation resource with its own id, created by `POST` and read back. It gives a permalink and stream resumption, at the cost of a new stored resource, a write per question and a lifecycle, and it makes a wrong answer durable. A `GET` keyed on the question gives the edge and the shared memo the same reuse, and what callers hold and cite is the dataset and the version. Reverse if callers need to cite an interpretation itself, or if the memo cannot keep repeats under 0.5 s p95 on every instance.

**The concept is called a dataset.** The alternatives were "definition", exact but colliding with the `definition` field and awkward in "a version of a definition", and "spec", which carries the old id meaning. "A version of a dataset" reads naturally in a URL and in speech. Reverse before v2 is declared stable if testing of the docs shows readers take "dataset" to mean a file.

**Every version is kept.** The alternatives were today's 30-day working tier with pins, which needs a pin call, tier headers and `410` without a replacement, and a move to an archive storage class, which is deferred. A citation in a paper is a reference DFO cannot count. Storage volume is unmeasured. At 5 MB a version and 10,000 versions a month it would be about 600 GB a year, about $12 a month [A]. Reverse to an archive class after 180 days without a read, never deletion, if stored bytes grow past 2 TB a year.

**Bytes are streamed through the edge from one URL.** The alternatives were a `302` to a five-minute signed URL, which adds a hop and redirect handling in every client and defeats the edge, and a public bucket behind a CDN, which splits takedown and access policy. First reads of large files hold an API connection and egress through Cloud Run. Reverse with a size-threshold `307` if files over 100 MB pass 5% of first reads or streams raise memory alerts.

**One job protocol.** The alternatives were a separate synchronous build service with its own path, and separate queues for small and large builds. One worker and one dispatch path keep one protocol, with cancel and join. Builds run only on the worker, because inline builds share a CPU with interpretation (A18 C8), and the API waits on the job row. Reverse to a direct API-to-worker call for small builds if dispatch p95 passes 1 s or small builds wait behind bulk ones.

**Refusals are a `200` with a refusal object.** The alternative was a `422` for every refusal of a question. A declined or ambiguous question is a correct answer about the data, a stream has already sent its status, and a multi-part question can be partly answered. The refusal has the members of a problem document, so one parser reads both. Reverse if generated clients or agents measurably miss refusals that a `4xx` would surface.

**Users act through short-lived issuer tokens.** The alternatives were first-party keys with an on-behalf-of header, which routes every browser write through a website relay, and OAuth run by the API, which moves sign-in into the API. A token signed by the website or the Studio harness and checked locally lets the browser call the API directly. Guests are about half of Studio sessions, so guest tokens carry ownership too. Reverse to an OAuth resource-server model if MCP clients outside DFO need delegated user access.

**Guides are static files with a tool.** The alternatives were HTTP routes with a runtime index, which cost a 22.5 s cold wait [M, A18 §2g], and MCP resources alone, which some hosts do not support. Guides change only with commits. Reverse to an HTTP route if a consumer outside MCP needs guide text by API.

**Two views and no field masks.** The alternatives were `fields=` selection and `embed=`. Named views cache well and can be tested for size. Reverse if a consumer's full-view payload measurably costs it more than an extra call would.

**Nodes have four routes.** The alternative was one route with nine query modes. One job per route keeps each response shape fixed and each cache key simple. Options for a dataset sit under the dataset because they depend on its definition. Reverse to fewer routes if two of them go uncalled for a quarter.

**Derived data is a dataset.** The alternative was a separate analysis resource with its own ids and recipes. One identity scheme gives computed results the same versions, files and citation. N-07 then takes two HTTP calls. Reverse by accepting `build: true` on derive if HTTP callers of compute need one call.

## 10. Needs not fully met and costs accepted

- **N-07 takes two HTTP calls per plan**, derive and then build. MCP `run_steps` is one tool call. Accepted to keep one build verb for base and derived data.
- **The batch "latest version" read for up to 64 ids is gone.** An SDK refreshing many datasets makes one cacheable `GET /v2/datasets/{id}` each. Accepted because each read is an edge hit and the batch route served one client loop (N-04).
- **The website picker loses prefetched options.** It calls route 7 when a picker opens, 0.25 to 1.3 s on a first read [M] and cached after. Accepted to keep the answer stream to five events and equal to the buffered body (N-02).
- **A data request cannot take names.** A caller resolves names through an answer or `GET /v2/nodes?name=` first (N-06 gap). Accepted to keep one input form for datasets.
- **Small first builds pay a dispatch hop** of 0.1 to 0.5 s [A] and can queue behind large builds (Q-02). Carried as a measured gate.
- **One joiner cannot cancel a shared job.** Accepted because its cancel would fail another caller's request.
- **Answers are not citable.** The dataset and version are, and an answer under one release may differ under the next.
- **First reads of large files egress through Cloud Run** and cost more than direct storage reads. Repeats hit the edge.
- **MCP protocol changes need an API release**, because the adapter runs in the API.
- **During the preview, v2 can change without six months' notice.** Accepted because no outside callers are believed to exist.
- **Cost is recorded per request but has no ceiling** (Q-14).
- **The rate limiter writes on every origin request**, reads included. The "reads change nothing" test exempts it by name. Edge hits are not counted, so key usage covers origin requests only.

## 11. Trace

| Contract decision                                    | Problems         | Needs and features              | Scenarios        |
| ---------------------------------------------------- | ---------------- | ------------------------------- | ---------------- |
| Answers as cacheable reads, no stored id             | P-01, P-03, P-04 | N-01, F-01 to F-04, F-11        | Q-01, Q-04, Q-17 |
| Five-event stream equal to the buffered body         | P-02, P-04       | N-01, F-03                      | Q-01, Q-17       |
| 72-field answer in two views                         | P-04             | N-01, N-10, F-56                | Q-07, Q-15       |
| Dataset with a computed `ds_` id, identity version 2 | P-01, P-10       | N-02, N-04, F-06, F-28          | Q-05             |
| Edits as `base` + `set` or `text`, no model call     | P-01, P-06       | N-02, F-05 to F-08              | Q-15, Q-17       |
| Derived data is a dataset                            | P-01, P-06, P-09 | N-07, F-29, F-38, F-39          | Q-03, Q-05       |
| Every version kept, `410` with a replacement         | P-01, P-10       | N-04, N-09, F-22 to F-27        | Q-04, Q-05       |
| Facts stored with each version                       | P-01, P-03       | N-03b, N-10, F-20, F-21         | Q-15             |
| One build verb with `Prefer: wait`, one job protocol | P-01, P-05       | N-03a, N-10, F-12 to F-14, F-60 | Q-02, Q-03, Q-15 |
| Bytes streamed through the edge                      | P-07, P-11       | N-03a, F-15 to F-19, F-71       | Q-02, Q-04       |
| Reads change nothing, named exceptions                | P-01             | N-04, F-71                      | Q-04             |
| Nodes in four routes, options under datasets         | P-11, P-16       | N-05, N-06, F-07, F-30 to F-37  | Q-07             |
| Addressable releases and an immutable model          | P-03, P-16       | N-05, N-12, F-65, F-66          | Q-16             |
| Cards with owners, `If-Match` and the `page` kind    | P-01, P-07       | N-08, N-15, F-41 to F-50        | Q-04, Q-13       |
| Problems with `action`, refusals as `200`            | P-08             | N-09, N-10, F-53 to F-55        | Q-08             |
| Keys and issuer tokens, owners, anonymous tier       | P-07             | N-08, N-11, N-15, F-49, F-62    | Q-09, Q-13       |
| One policy, one limiter, `Retry-After` everywhere    | P-05, P-07       | N-11, N-13, F-62, F-69          | Q-09             |
| Idempotency by content and by `Idempotency-Key`      | P-01             | N-08, N-11, F-51                | Q-13             |
| Preview then stable, deprecation headers, `oasdiff`  | P-02, P-09       | N-11, N-14, F-61, F-64          | Q-06             |
| MCP adapter with seven tools, markdown brief view    | P-01, P-04, P-09 | N-10, F-56 to F-59              | Q-08, Q-15       |
| Guides as static files with `get_skill`              | P-03, P-16       | N-10, F-58                      | Q-01             |
| Trace ids and one log line per request               | P-15             | N-13, F-68, F-72                | Q-12, Q-14       |

## Points for the coordinator

1. **Cancel on a joined job.** Identical requests join one job, so a `DELETE` by one caller would fail another's request. The contract allows cancel to the credential that started the job and answers `409 job_shared` once another caller has joined.
2. **Guest to user ownership.** With the on-behalf-of header dropped, nothing moved a guest's cards to the user on sign-in. The contract adds a `guest` claim to the website's user token and lets the owner `PATCH` `owner` to `"me"` when the claim matches.
3. **Owner namespace across two issuers.** The fixed decisions name the website and the Studio harness as issuers but not whose accounts they sign. The contract has both sign subjects in the website's account namespace.
4. **`ocv_` and `ops_` ids.** The fixed decisions keep `cv_` and redirect `spec_`, and say nothing of today's derived ids. The contract answers `308` for both from the mapping table.
5. **Checks against `current`.** A `307` on a `POST` makes the client resend the body. The contract runs a check posted to `current` on the newest release and names it in the report.
6. **Usage counters.** Besides the rate limiter's count, `last_used_at` on a key also moves on reads. The contract treats it as part of the limiter's bookkeeping, so the same named exemption covers it.
7. **Rate-limit headers.** F-62 lists rate-limit headers, and the published-limits decision does not say whether they are sent. The contract sends `RateLimit-Policy` and `RateLimit` on responses that are not `public`, with syntax defined in the contract.
8. **A fifth cache class.** Dataset reads, version lists and live cards change when a version is built but are the same for every caller. The contract gives them a short public class (60 s) beside immutable, release-scoped, private and no-store. The architecture document's cache matrix needs the same five.
9. **Trace ids on cached responses.** `04-state-of-the-art.md` advises keeping trace ids off shared-cacheable responses, and Q-12 counts their absence as a fault. The contract sends the producing request's trace id with `Age`.
10. **MCP over `GET`.** Streamable HTTP lets a client open a `GET` stream on the endpoint. Only `POST /v2/mcp` is in the route list, so `GET` answers `405`, which the transport allows.
