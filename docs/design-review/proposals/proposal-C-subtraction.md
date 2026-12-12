# Proposal C: subtraction

## 0. Thesis

1. The API has six things a caller learns: an **answer** (what DFO understood), a **definition** (named, content-addressed description of data), a **version** (immutable data of a definition), a **job** (long work), a **node** (anything in the reference graph) and a **card** (a chart, table, number, note or page). First data needs only the first three.
2. Definitions live on the server, so refinement is an edit that returns a new definition, never a resubmission of the whole answer. Derived data from analysis steps is also a definition, so building, versioning, caching and citing work the same for raw and computed data.
3. Every version is kept for ever. Pins, tiers, renewal, exports and the 30-day expiry go.
4. One build path: all builds run on the worker; the API never builds. A caller states patience with `Prefer: wait=N` and gets either the result or one job resource. One pending protocol, with cancel.
5. Every read is a pure read with a validator. Version-addressed reads are `immutable` and served by the Cloudflare edge that already exists. File bytes are streamed by the API and cached at the edge; signed URLs and the redirect hop go.
6. One shared cache for answers and model calls, in the Postgres that already exists, plus the edge and one in-process graph cache. No Redis.
7. Public policy (keys, owners, limits, cache rules, versioning) lives in the API. Every caller, first-party included, uses an API key. Write tokens and the six shared-secret principals go.
8. The MCP server is a thin in-process adapter in the API service: six tools over the same routes. The ai repo keeps only the Studio harness.
9. 24 public routes replace 87. The main answer has about 72 fields, 5 levels deep, against 788 and 12.
10. The contract lives in the apis repo and spec-kit retires. `/api/v1` is served by an adapter for at least six months after `/v2` is generally available.

Rewrite or refactor, per component:

| Component                                                              | Position                                                                                                                                        | Reason                                                                                                                           | Evidence that would change it                                                      |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Contract                                                               | Rewrite as `/v2`                                                                                                                                | Today's shapes are the engine's working state (P-04); no field-level evolution can cut 788 fields to 72                          | Cloud Logging shows heavy third-party `/api/v1` use that cannot move in six months |
| Edge and public policy                                                 | Rewrite inside the API, small                                                                                                                   | Keys, limits and cache rules are 6,131 lines in the website (P-07); the API version is a few hundred lines on Postgres           | None expected                                                                      |
| Interpretation (Search engine)                                         | Refactor                                                                                                                                        | 171,000 lines hold most of I-23 to I-35 and are guarded by a 671-case eval gate; the gate is the safety net a rewrite would lack | Eval gate cannot hold parity while the resubmit and promote assemblers are deleted |
| Build (Datasets core: materialise, election, convert, content version) | Refactor                                                                                                                                        | The rules (I-15 to I-22, I-36 to I-55) are right; the 33 doors around them are not                                               | None expected                                                                      |
| Build doors, tiers, pins, signing, exports                             | Delete and rewrite as two handlers                                                                                                              | No need requires them once every version is kept                                                                                 | Storage growth past the flip point in D2                                           |
| Compute (analysis engine)                                              | Keep the engine, rewrite its binding                                                                                                            | Pure and tested (G-11); only its wire vocabulary changes                                                                         | None expected                                                                      |
| Graph                                                                  | Refactor; routes rewritten                                                                                                                      | Release mechanism is right (G-06); 21 routes become 3                                                                            | None expected                                                                      |
| Cards (Presentation)                                                   | Rewrite the resource layer, keep validation and assembly                                                                                        | Owners, `If-Match` and the page kind change the resource model; I-42 and I-65 to I-67 code is reused                             | None expected                                                                      |
| Shared libraries and platform                                          | Refactor into one platform module                                                                                                               | Three ETag recipes, five timeout mechanisms, three recheck loops (P-11)                                                          | None expected                                                                      |
| Consumers                                                              | SDK rewritten thin on generated types; ai deletes its data services; website deletes its gateway and rewrites its data client; spec-kit retires | Most consumer code exists to compensate for the API (A10, A11, A12)                                                              | A consumer need the six resources cannot meet                                      |

### Before and after

| Measure                        |                                                                                                               Today |                                                          This design | Budget (half) |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------: | -------------------------------------------------------------------: | ------------: |
| Public routes                  |                                                                   87 (plus 57 outside OpenAPI and the worker route) |                                              24 (plus 3 operational) |            43 |
| Caller-facing concepts         |                                                                                      about 12 for first data (Q-07) |                                                  6; 3 for first data |             6 |
| Fields in the main answer      |                                                                                                      788, 12 levels |                                                   about 72, 5 levels |           394 |
| Configuration settings         |                                                                                                        289 env vars |     at most 50 env vars [E] plus one policy file of about 20 entries |           144 |
| Caches                         |                        about 30 mechanisms (Search 14, Graph 14, gateway CDN rules, ai frame and definition stores) |                        3 (edge, Postgres memo, one graph read cache) |            15 |
| Stores                         | 4 Postgres databases or table groups (datasets, presentation, website shares and keys, ai GCS stores) and 7 buckets |                                       1 Postgres database, 2 buckets |       2 and 3 |
| Timeout mechanisms             |                                                                                       9 stacked deadlines (A18 C19) |                       1 budget per request class, divided downstream |             4 |
| Deployable moving parts (apis) |                                                              2 services, 8 jobs, 6 scheduler triggers, 1 queue = 17 |                           2 services, 2 jobs, 1 trigger, 1 queue = 6 |             8 |
| Authentication mechanisms      |                                                    6 principals, 3 write-token kinds, caller vouching, website keys |                                API keys (one model) plus worker OIDC |               |
| Rate limiters                  |                                                                                                            3 layers | 1 policy in the API; Cloudflare kept as a denial-of-service backstop |               |
| Pending protocols              |                                                                                                                   3 |                                                                    1 |               |
| Stream event kinds             |                                                                                                                  14 |                                                                    5 |               |

## 1. Quickstart

Base URL `https://api.developmentfinance.org/v2`. Reads work without a key at the anonymous rate; writes need one. The quickstart is a page in the repo whose requests run in CI against dev (Q-07).

**A developer, first ten minutes.** Ask, then get the rows.

```http
GET /v2/answers?q=ODA+from+Germany+to+Kenya+in+2022
Accept: application/json

HTTP/1.1 200 OK
Content-Type: application/json
Cache-Control: public, max-age=300, stale-while-revalidate=3600
ETag: "rel-20261212a.e41f"

{
  "release": "rel-20261212a",
  "question": "ODA from Germany to Kenya in 2022",
  "status": "definite",
  "sentence": "Official development assistance from Germany to Kenya, 2022, in current US dollars, from OECD DAC2a.",
  "parts": [{
    "status": "definite",
    "definition": {"id": "def_5b0e2c9a7f3d41c2a6e81b77d0c9f312",
                   "href": "/v2/definitions/def_5b0e2c9a7f3d41c2a6e81b77d0c9f312"},
    "sentence": "Official development assistance from Germany to Kenya, 2022, in current US dollars, from OECD DAC2a.",
    "assumptions": [{"code": "unit_default", "about": "unit", "value": "current US dollars",
                     "edit": {"set": {"unit": {"currency": "EUR", "prices": "current"}}}}],
    "departures": [],
    "coverage": {"places": 1, "from": 2022, "to": 2022, "series": 1, "rows": 1}
  }],
  "next": [{"action": "get_data", "method": "POST",
            "href": "/v2/definitions/def_5b0e2c9a7f3d41c2a6e81b77d0c9f312/versions"}]
}
```

```http
POST /v2/definitions/def_5b0e2c9a7f3d41c2a6e81b77d0c9f312/versions
Accept: text/csv
Prefer: wait=25

HTTP/1.1 200 OK
Content-Type: text/csv
Content-Location: /v2/definitions/def_5b0e.../versions/cv_9d2a.../rows?format=csv
Link: </v2/definitions/def_5b0e.../versions/cv_9d2a...>; rel="describedby"
Repr-Digest: sha-256=:q1V...=:

period,donor,donor_id,recipient,recipient_id,measure,unit,value,source
2022,Germany,country/DEU,Kenya,country/KEN,Official development assistance,USD current,301250000,OECD DAC2a
```

Two calls, three concepts. A Python user writes `dfo.ask("...").data()`; the SDK makes the same two calls.

**An agent, first ten minutes.** Connect an MCP client to `https://api.developmentfinance.org/v2/mcp`. The server lists six tools and its guides as MCP resources.

```json
{
  "method": "tools/call",
  "params": {
    "name": "get_data",
    "arguments": { "question": "latest under-five mortality in Chad" }
  }
}
```

```json
{
  "result": {
    "structuredContent": {
      "definition": "def_0c41...",
      "version": "cv_77ab...",
      "sentence": "Under-five mortality rate in Chad, per 1,000 live births, from UN IGME.",
      "series": [
        {
          "label": "Chad",
          "unit": "deaths per 1,000 live births",
          "latest": { "period": "2023", "value": 103.3 },
          "first": { "period": "1990", "value": 214.8 },
          "change": -0.519
        }
      ],
      "cite": "https://api.developmentfinance.org/v2/definitions/def_0c41.../versions/cv_77ab...",
      "files": {
        "csv": "https://api.developmentfinance.org/v2/definitions/def_0c41.../versions/cv_77ab.../rows?format=csv"
      }
    },
    "content": [
      {
        "type": "text",
        "text": "Under-five mortality in Chad: 103.3 deaths per 1,000 live births in 2023 (UN IGME). Cite def_0c41.../cv_77ab..."
      }
    ]
  }
}
```

One tool call. Inside the process it is one answer read and one version request.

## 2. Concept model and glossary

Six concepts. A caller learns three (answer, definition, version) to get data; jobs only when data is large; nodes only to look names up; cards only to show.

```
question --> Answer --parts--> Definition --builds--> Version --rows--> file bytes
                                  ^  |                    ^
               edit / derive -----'  '--- Job (while building)
Node: places, organisations, indicators, sources, model terms (used inside definitions)
Card: draws a Definition (live) or a Version (fixed); a page card lists cards
```

Protocol conventions that are not domain concepts: problem documents (RFC 9457) and bearer API keys.

| Name       | What it is                                                                                                             | Id                                   | Old names (given once)                                                                                           |
| ---------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| answer     | The reply to a question or an edit: a status and one part per thing asked; each part names a definition or a refusal   | none (a response; cacheable by URL)  | resolution, envelope, response, part kinds, outcome signals                                                      |
| definition | A content-addressed description of data: measure, parties, years, unit, source facets, or steps over other definitions | `def_` + 32 hex                      | spec, spec*id, identity, recipe, op-spec, `ops*`, replay key, subject                                            |
| version    | The immutable data of one definition, with its facts (coverage, per-series summary, citation, licence, trace)          | `cv_` + 32 hex, unchanged from today | content version, `ocv_`, manifest, frame, artefact, rendering, snapshot, description, head (as "latest version") |
| job        | Work that outlives a request: building a version                                                                       | `job_` + ULID                        | operation, `op_`, pending refresh, analysis 202                                                                  |
| node       | Anything in the reference graph: place, group, organisation, indicator, source, class, property                        | the Data Commons id                  | dcid, ref, entity, StatVar, variable, indicator, provenance, schema term                                         |
| card       | A chart, table, key number, note or source block over a definition or version; a `page` card lists cards               | `card_` + ULID                       | component, share, composition, slot, revision (now an attribute)                                                 |
| problem    | Any failure or refusal: code, action (`retry`, `fix`, `stop`), retry time, alternatives                                | registry code                        | refusal, error, no_data reason                                                                                   |
| key        | A bearer credential naming an owner and a tier                                                                         | `key_` + ULID                        | API key, principal, write token, caller                                                                          |
| owner      | The account a key acts for; first-party keys may act for a named user                                                  | string                               | caller, principal                                                                                                |
| release    | The graph and catalogue build that answers are computed from                                                           | `rel-` + date and letter             | graph release, generation, catalogue version                                                                     |

Terms dropped with no replacement: tier, pin, mint, door, ledger, rendering name, frame pair, served and posted ids, `capability_version`, `schema_version` on the wire, write token, slot, composition.

## 3. Route table

24 public routes. Cacheability: **I** immutable (`public, max-age=31536000, immutable`, strong ETag); **R** release-scoped (`public, max-age=300, stale-while-revalidate=3600`, ETag carries the release); **P** private (`private, no-cache`, ETag); **N** no-store.

| #   | Method | Path                                       | Purpose                                                                                                                                                                                                            | Cache                                                      | Sync or async                   |
| --- | ------ | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------- | ------------------------------- | ---- | -------------------------------------------------- | --- | -------------- |
| 1   | GET    | `/v2`                                      | Service document: release, limits per tier, example questions, links                                                                                                                                               | R                                                          | sync                            |
| 2   | GET    | `/v2/openapi.json`                         | The contract                                                                                                                                                                                                       | R                                                          | sync                            |
| 3   | GET    | `/v2/answers?q=`                           | Interpret a question; JSON or SSE by `Accept`                                                                                                                                                                      | R                                                          | sync or stream                  |
| 4   | POST   | `/v2/answers`                              | Same, for a question split into parts or longer than a URL                                                                                                                                                         | N                                                          | sync or stream                  |
| 5   | POST   | `/v2/definitions`                          | Store a definition, edit one (`base` + `set`, or `base` + `text`), or derive one from steps; replies as an answer                                                                                                  | N                                                          | sync                            |
| 6   | GET    | `/v2/definitions/{def}`                    | The definition, its sentence, members, latest stored version                                                                                                                                                       | P (`max-age=60`)                                           | sync                            |
| 7   | POST   | `/v2/definitions/{def}/versions`           | Get the current version, building if needed; JSON facts or rows by `Accept`                                                                                                                                        | N                                                          | sync up to `wait`, then 202 job |
| 8   | GET    | `/v2/definitions/{def}/versions`           | List versions newest first; `since=cv_` for what changed                                                                                                                                                           | P                                                          | sync                            |
| 9   | GET    | `/v2/definitions/{def}/versions/{cv}`      | Version facts: coverage, series summary, dimensions, citation, licence, trace                                                                                                                                      | I                                                          | sync                            |
| 10  | GET    | `/v2/definitions/{def}/versions/{cv}/rows` | Bytes: `format=csv                                                                                                                                                                                                 | xlsx                                                       | parquet                         | json | bundle`, `layout`, `columns`, `group_by`, `totals` | I   | sync, streamed |
| 11  | GET    | `/v2/jobs/{job}`                           | Job state, progress, result link, failure as a problem; long poll with `Prefer: wait`                                                                                                                              | P                                                          | sync                            |
| 12  | DELETE | `/v2/jobs/{job}`                           | Cancel                                                                                                                                                                                                             | N                                                          | sync                            |
| 13  | GET    | `/v2/nodes`                                | Look up and list nodes: `id=` (batch, up to 50), `name=` (batch, up to 25), `q=`, `kind=`, `member_of=` with `relation=`, `applicable_to=def` with `role=` (refine options), `source=`, `place=`, `format=parquet` | R                                                          | sync                            |
| 14  | GET    | `/v2/model`                                | The graph model: classes, properties, usage by origin, one document per release                                                                                                                                    | I (URL carries the release after a 307 from the bare path) | sync                            |
| 15  | POST   | `/v2/model:check`                          | Check up to 2,000 candidate variable definitions                                                                                                                                                                   | N                                                          | sync                            |
| 16  | POST   | `/v2/cards`                                | Create a card or page                                                                                                                                                                                              | N                                                          | sync                            |
| 17  | GET    | `/v2/cards`                                | List cards: `owner=me`, `kind`, `source`, `since`, `q`, `published`                                                                                                                                                | P                                                          | sync                            |
| 18  | GET    | `/v2/cards/{card}`                         | Read a card drawn on its data; `revision=`, `as_of=`, `expand=items`; `Accept: image/png`                                                                                                                          | P for live, I with `revision=`                             | sync                            |
| 19  | PATCH  | `/v2/cards/{card}`                         | Revise with `If-Match`; change source, owner (first-party), publish state                                                                                                                                          | N                                                          | sync                            |
| 20  | DELETE | `/v2/cards/{card}`                         | Withdraw                                                                                                                                                                                                           | N                                                          | sync                            |
| 21  | POST   | `/v2/keys`                                 | Issue a key (first-party key, on behalf of a user)                                                                                                                                                                 | N                                                          | sync                            |
| 22  | GET    | `/v2/keys`                                 | List an owner's keys and usage                                                                                                                                                                                     | P                                                          | sync                            |
| 23  | DELETE | `/v2/keys/{key}`                           | Revoke                                                                                                                                                                                                             | N                                                          | sync                            |
| 24  | POST   | `/v2/mcp`                                  | MCP over Streamable HTTP                                                                                                                                                                                           | N                                                          | stream                          |

Operational, not in the public contract: `GET /livez`, `GET /readyz`, and the worker's `POST /internal/jobs/{job}:run` (Cloud Tasks with OIDC).

MCP tools, all in process over the routes above, default view `brief` and at most 2,000 characters of text:

| Tool        | Routes it calls                                                                     | Replaces                                                  |
| ----------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `search`    | 3 or 4                                                                              | `search`                                                  |
| `refine`    | 13 (`applicable_to`) then 5                                                         | part of `search`, Studio `stated-scope` and options calls |
| `get_data`  | 3 when given a question, then 7 with `Prefer: wait=25`; on 202, 11 on the next call | `get_data`, `export_data` (links come back with the data) |
| `run_steps` | 5 (derive) then 7                                                                   | `run_steps`                                               |
| `chart`     | 16 or 19, then 18 with `Accept: image/png`                                          | `chart`                                                   |
| `describe`  | 13, 6 or 9                                                                          | `describe`                                                |

Guides are MCP resources served from static files; `get_skill` is gone.

## 4. Journeys

Latency labels: [M] measured (source named), [E] estimated, [A] assumed. Hop costs used below: client to Cloudflare to API in region 30 to 80 ms [E]; Postgres statement 2 to 10 ms [E, A18 §1]; Cloud Tasks dispatch to a warm worker 0.1 to 0.5 s [A].

### (a) Ask a question, streamed and buffered

Streamed:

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
data: {"index":0,"status":"definite","definition":{"id":"def_8e..."},"sentence":"...", "departures":[], ...}

id: 4
event: result
data: { ...the whole answer, byte-equal to the buffered body... }
```

Buffered: the same URL with `Accept: application/json` returns the `result` payload as the body (quickstart shape), `200`, `ETag`, `Cache-Control` as in route 3. A part DFO declines is a `200` with `status: no_data` and a `refusal`; a machine fault is a problem document with a non-2xx status, or an `error` event once the stream has started.

Client code: an `EventSource`-compatible parser reading five event kinds and keeping only the last `part` per index and the `result`. No patch logic, no stall timer beyond the server's 15 s heartbeat.

Round trips: 1. Latency:

| Step                         | Mechanism                                                                                                                                                    | Time                                                                                                                           |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| First event                  | `accepted` is written before any model call                                                                                                                  | 0.1 to 0.3 s at the client [E]; target p95 0.5 s                                                                               |
| Repeat wording, any instance | Edge hit for JSON, else Postgres memo hit replayed                                                                                                           | 0.05 to 0.2 s edge [E]; 0.1 to 0.3 s memo [E, cached service time 1 to 4 ms M, A18 §2a]; target p50 0.2 s                      |
| Interpretation shown         | Extraction, unchanged                                                                                                                                        | 1.0 to 1.4 s [M, A18 §1]; target p50 1.3 s                                                                                     |
| Complete, cold               | Floor of model and graph reads, with every graph read bounded at 2.5 s and hedged after 0.5 s (O1), extra passes started early (O4), one 15 s request budget | p50 about 3 s [E from floor 2.6 to 4.3 s, M]; p95 under 10 s [E, falls from 20.9 s p99 engine M as 30 s graph reads disappear] |

Prod runs the Jev binder (A17 §2), so the Gemini quantity-read wait (A18 C3) is off the prod path already; O3 matters only for the Gemini binder.

### (b) Refine an interpretation

```http
GET /v2/nodes?applicable_to=def_8e...&role=recipient&page_size=20

HTTP/1.1 200 OK
Cache-Control: public, max-age=300, stale-while-revalidate=3600
{"items":[{"id":"country/KEN","label":"Kenya","kind":"place","coverage":{"from":1995,"to":2023,"rows":2911}},
          {"id":"country/UGA","label":"Uganda","kind":"place","coverage":{"from":1995,"to":2023,"rows":2804}}],
 "next_page_token":"c2Vj..."}
```

```http
POST /v2/definitions
Content-Type: application/json

{"base":"def_8e...","set":{"recipient":["country/KEN","country/UGA"]}}

HTTP/1.1 200 OK
{"status":"definite","parts":[{"status":"definite",
  "definition":{"id":"def_c13...","href":"/v2/definitions/def_c13..."},
  "sentence":"Aid from Germany to Kenya and Uganda by sector, 2022, in current US dollars, from OECD CRS.",
  "departures":[],"assumptions":[...]}]}
```

The edit is document surgery on the stored identity, with no model call (I-13). Parts not named in `set` stay. An impossible edit is `status: no_data` with a refusal whose `alternatives` are ready edits. Text edits (`{"base":..., "text":"only for Kenya and Ghana"}`) run the stated-scope reader once and echo the structured `set` it applied, so the result can be replayed.

Client code: hold one definition id. No answer formats, no resubmit entries, no client-side identity prediction (A10 C3 deleted).

Round trips: 1 per change, plus 1 cacheable options read when a picker opens. Latency: options 0.25 to 1.3 s first read, about 10 ms repeated [M, A18 §2b], edge-cached after; edit 0.6 s p50, 2 s p95 [M today 0.65 s p50 and 2.0 s p90 engine for the same reads; target A18 §5].

### (c) A small table in one step

Quickstart second request. When the version is stored: `200` with the bytes; the API reads the definition and latest version rows from Postgres, checks the dependency fingerprint only when the last check is older than 15 minutes (as today), then streams the canonical frame rendered in the asked format from GCS or from the edge-cached rows URL.

When no version is stored: the API enqueues a build job and waits on the job row (250 ms poll of one indexed row) up to `wait` seconds. If the build finishes, `201 Created` with the bytes; if not, `202`:

```http
HTTP/1.1 202 Accepted
Location: /v2/jobs/job_01JF2...
Retry-After: 3
Content-Type: application/json

{"id":"job_01JF2...","status":"running","progress":{"rows_written":0,"rows_estimated":84000},"href":"/v2/jobs/job_01JF2..."}
```

Client code: one POST; if 202, one long poll (journey d). The SDK hides both.

Round trips: 1 for a stored version and for builds that finish inside `wait`. Latency: stored version p50 0.3 s, p95 1 s [E: two Postgres reads, edge or one GCS read, occasional 0.5 to 1 s fingerprint read]; target 0.6 s and 1.5 s for agents, 0.3 s TTFB for browsers. First build under 100,000 rows: dispatch 0.1 to 0.5 s [A] plus build 7.2 s at 10 members and 15.1 s at 44 [M, A18 §2c]; target p50 5 s, p95 15 s needs O6, O7 and `pyarrow` CSV parsing (O8) on the 2-vCPU worker [E]. The build moving from API to worker adds the dispatch only.

### (d) A large table

```http
POST /v2/definitions/def_44.../versions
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
 "result":{"href":"/v2/definitions/def_44.../versions/cv_a0...","version":"cv_a0..."}}
```

```http
GET /v2/definitions/def_44.../versions/cv_a0.../rows?format=parquet

HTTP/1.1 200 OK
Content-Type: application/vnd.apache.parquet
Cache-Control: public, max-age=31536000, immutable
ETag: "sha256-7f3c..."
Repr-Digest: sha-256=:fzw...=:
Cache-Tag: cv_a0...,def_44...
Transfer-Encoding: chunked
```

Six properties (Q-03): runs outside the request (worker); progress (`rows_written` every 1.5 s, kept from today); survives a restart (lease and fencing token, kept); cancel (`DELETE /v2/jobs/{job}` sets `cancelling`, the worker checks between slices and stops); an identical request joins (the job key is the definition plus its dependency fingerprint, so a second POST finds the running job and returns the same `Location`); a failure is `status: failed` with the same problem document a synchronous call would return, `200` on the job read.

Client code: POST, then a loop of `GET` with `Prefer: wait=60`. No pacing logic: the server returns when the state changes or the wait ends.

Round trips: 3 plus one long poll per minute of build. Completion is seen within one poll tick of 250 ms inside the waiting API request [E], against up to 8 s quantisation today [V, A18 C12]; target build + 1 s p50.

### (e) An agent fetches a series and states its latest value

MCP: one `get_data` call (section 1). HTTP equivalent:

```http
GET /v2/answers?q=latest+under-five+mortality+in+Chad&view=brief
```

```http
POST /v2/definitions/def_0c41.../versions?view=brief
Prefer: wait=25

HTTP/1.1 200 OK
{"definition":"def_0c41...","version":"cv_77ab...","created_at":"2026-12-02T03:10:00Z",
 "sentence":"Under-five mortality rate in Chad, per 1,000 live births, from UN IGME.",
 "coverage":{"places":1,"from":1990,"to":2023,"series":1,"rows":34,"held_back":["2024 (projected)"]},
 "series":[{"label":"Chad","unit":"deaths per 1,000 live births",
            "first":{"period":"1990","value":214.8},"latest":{"period":"2023","value":103.3},
            "lowest":{"period":"2023","value":103.3},"highest":{"period":"1990","value":214.8},"change":-0.519}],
 "citation":[{"source":"UN IGME","level":"compiled","licence":"CC-BY-4.0"}],
 "files":{"csv":".../rows?format=csv","parquet":".../rows?format=parquet"},
 "next":[{"action":"run_steps","method":"POST","href":"/v2/definitions"}]}
```

The series summary is computed once at build time from the frame and stored with the version (I-43: figures come from a server summary; every value equals a row). Labels and units in words come from the release held in memory.

Round trips: 2 HTTP calls, 1 tool call (Q-15 target 2). Characters: the brief view is capped at 2,000 characters by a contract test; series beyond the cap are counted with a `next` link. Latency: answer memo hit 0.1 to 0.3 s or cold 3 s [as a]; version request on a stored version 0.1 to 0.3 s [E]; total for a repeat question under 0.6 s p50 [E], against 1.5 to 3 s today for `get_data` alone [E, A18 §2d]. Text from the data (labels, titles) is marked `x-untrusted` in the contract and the MCP adapter wraps it so it cannot read as instructions (F-59).

### (f) Run an analysis step over data

```http
POST /v2/definitions
{"derive":{"inputs":{"aid":"def_c13..."},
           "steps":[{"op":"rank","input":"aid","by":"value","order":"desc","limit":10,"period":"latest"}]}}

HTTP/1.1 200 OK
{"status":"definite","parts":[{"status":"definite","definition":{"id":"def_d9..."},
  "sentence":"Top 10 sectors of aid from Germany to Kenya and Uganda by value, latest year with data."}]}
```

```http
POST /v2/definitions/def_d9.../versions
Prefer: wait=25
```

A derived definition is the recipe: canonical, hashed (I-01), stored. Its versions record which input versions they read and the anchor a relative period resolved to (trace, I-58). A rule that fails (`rollup_not_summable`, I-41) is a refusal in the part with the rule named. Recomputing on newer data is another `POST .../versions` (F-29). Analysis over exact input versions names them: `"inputs":{"aid":{"definition":"def_c13...","version":"cv_51..."}}`.

Round trips: 2 per plan, of any depth. Latency: derive 0.05 to 0.2 s (canonicalise, check, one insert) [E]; version build reads stored input frames and runs the pure engine on the worker, 0.14 to 0.95 s today for a derived read [M, A18 §2d] plus dispatch.

### (g) Create and read a card

```http
POST /v2/cards
Authorization: Bearer dfo_live_...
Idempotency-Key: 6c3b8f0e-1f7a-4b39-9d39-1a2b3c4d5e6f
{"kind":"bar","title":"German aid to Kenya and Uganda by sector",
 "source":{"definition":"def_c13..."},"select":{"series":"sector","limit":10}}

HTTP/1.1 201 Created
Location: /v2/cards/card_01JF4...
ETag: "r1"
{"id":"card_01JF4...","revision":1,"owner":"user:9f2c...","kind":"bar","source":{"definition":"def_c13..."},
 "drawn_on":{"version":"cv_51..."},"payload":{ ...resolved values, one per frame row (I-42)... }}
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

A page is `{"kind":"page","items":["card_01JF4...","card_01JF5..."],"text":"..."}`. Opening a shared page is one read: `GET /v2/cards/{page}?expand=items` returns every card drawn. A live card draws on the latest stored version of its definition; a fixed card names a version. Converting live to fixed is a PATCH of `source`. "What did this show on 3 March" is `as_of=2026-03-03`: the version that was latest then, from stored version timestamps, so no read records what it served.

Round trips: 1 to create, 1 to open a page. Latency: create 0.1 to 0.4 s [E: frame read, validation, two inserts]; page open from the edge for fixed pages, 0.1 to 0.5 s for live pages [E].

### (h) Cite a result and fetch it a year later

The citation is the version URL `https://api.developmentfinance.org/v2/definitions/def_c13.../versions/cv_51...`. A year later the same URL returns the same bytes and facts: every version is kept, the version id hashes the frame bytes (I-15), and the definition id hashes the identity alone with no graph state (I-02 repaired, section 7). Newer data is one read:

```http
GET /v2/definitions/def_c13.../versions?since=cv_51...
{"items":[{"version":"cv_b2...","created_at":"2027-11-30T03:00:00Z",
           "changes":{"series_changed":3,"latest_period":{"was":"2022","now":"2023"}}}]}
```

If a version was taken down: `410 Gone`, problem `version_withdrawn`, action `stop`, with `replaced_by` naming the newest servable version (F-27). An old `/api/v1` id (`spec_...`) answers `308` to its `def_` id from a mapping table written once at migration.

Round trips: 1. Latency: edge hit [E 0.05 to 0.2 s].

### (i) Failures the caller can act on

Every failure carries `action`: `retry` (with `retry_after` seconds), `fix` (with `pointer` and, where grounded, `alternatives`), or `stop`.

Refusal inside an answer (a domain outcome, so `200`):

```json
{
  "status": "no_data",
  "parts": [
    {
      "status": "no_data",
      "refusal": {
        "code": "entity_ambiguous",
        "action": "fix",
        "detail": "\"Congo\" names two countries.",
        "alternatives": [
          {
            "label": "Republic of the Congo",
            "edit": { "set": { "recipient": ["country/COG"] } }
          },
          {
            "label": "Democratic Republic of the Congo",
            "edit": { "set": { "recipient": ["country/COD"] } }
          }
        ]
      }
    }
  ]
}
```

Overload:

```http
HTTP/1.1 503 Service Unavailable
Retry-After: 4
Content-Type: application/problem+json
{"code":"capacity_exhausted","action":"retry","retry_after":4,"status":503,"detail":"Interpretation capacity is full."}
```

Upstream down: Gemini down gives `503 model_unavailable`, `action: retry`, and leaves every other route working (K-13). Data Commons down during a version request serves the last stored version with `"warnings":[{"code":"upstream_unavailable","detail":"Not checked for newer data since 2026-12-11."}]`; with no stored version, `503 upstream_unavailable`, `action: retry`. A build in progress never answers 503 (Q-16): discovery and the model come from the release, built offline.

Client code: one switch on `action`. The SDK maps it to three exception classes; no code tables (Q-08).

## 5. Conventions

**Resource naming.** Plural nouns, snake_case fields, custom methods as `noun:verb` only where no resource fits (`model:check`). No surface prefixes.

**Identifiers.** `def_` hashes the canonical identity (RFC 8785, NFC, SHA-256, first 32 hex; identity version 2). `cv_` hashes frame bytes, unchanged, so today's version ids stay valid. `card_`, `job_`, `key_` are ULIDs. Node ids are Data Commons ids. Ids are permanent; withdrawal answers 410, never reuse.

**Errors.** RFC 9457 with extension members `code`, `action`, `retry_after`, `pointer`, `alternatives`, `next`, `trace_id`. `type` is `https://docs.developmentfinance.org/codes/{code}`, a static page generated from `contract/codes.yaml`. Each operation declares its codes in OpenAPI. One code, one status, everywhere. Domain refusals of a question stay inside a `200` answer as `refusal` objects with the same fields, so one parser reads both.

**Versioning and deprecation.** Path major `/v2`. Additive changes only within it; clients must tolerate unknown fields and enum members (written in the conventions page and tested in the SDKs). Removal: `Deprecation` (RFC 9745) and `Sunset` (RFC 8594) headers plus `deprecated: true`, at least six months ahead. `oasdiff breaking` against the last released document is a required check.

**Pagination.** `page_size`, `page_token`; body `{"items": [...], "next_page_token": "..."}` and `Link: rel="next"`. Tokens are opaque and bound to the query.

**Field selection.** `view=brief|full`, nothing else. Brief is the default and is capped at 2,000 characters of JSON for answers and versions; full carries every field. Named views cache well; field masks do not.

**Caching and validators.** Three classes (I, R, P in section 3) set in one place by route class, not per handler; a CI test checks every route's headers. Strong ETags everywhere, `304` on `If-None-Match`. Release-scoped ETags carry the release, so a new release changes them. Answers to questions with a relative date ("last year") get `max-age` up to the next UTC midnight. Takedown purges by `Cache-Tag`, which the website already uses at the edge (A12). The Cloudflare cache rule is extended to `/v2` GETs and honours origin `Cache-Control` whether or not `Authorization` is present; the origin marks caller-dependent responses `private`. Logpush is extended to `/v2` so edge hits are counted (A17 §8).

**Reads never change state.** No read moves a latest pointer, creates a version or job, or updates a mutable row. Two writes are allowed on reads and named: memo fills, and insert-if-absent of a content-addressed definition when an answer names one (section 9, D11). A CI test runs every GET and checks the mutable tables.

**Long-running work.** One protocol: `202`, `Location`, `Retry-After`, a job resource with `status` (`queued`, `running`, `cancelling`, `succeeded`, `failed`, `cancelled`), progress, `result`, `error`. `Prefer: wait=N` (RFC 7240) on the request that starts work and on the job read; `Preference-Applied` echoes it. `Prefer: respond-async` returns at once. `priority=background` admits a job only when the worker has spare slots (F-60, lesson 16).

**Idempotency.** Natural for definitions (content-addressed) and versions (job key = definition plus fingerprint). `Idempotency-Key` on `POST /v2/cards` and `POST /v2/keys`: same key and same body within 24 hours return the first result, a different body returns `422 idempotency_key_reused`. The IETF draft's final form is not relied on (status unverified).

**Streaming.** Routes 3 and 4 by `Accept: text/event-stream`. Events `accepted`, `interpretation`, `part`, `result`, `error`; `id` on each; heartbeat comment every 15 s. `result` equals the buffered body, proved by a test over the eval corpus (Q-17). Described in OpenAPI 3.1 with an `x-sse-events` extension (3.2 `itemSchema` not relied on; status unverified).

**Rate limits and overload.** One policy file (`policy.yaml`) maps tier (anonymous, key, first-party) and request class (answer, build, read, write) to a per-minute rate and a daily allowance for writes (cards 500, keys 10). Counters are one Postgres upsert per non-edge request. Per-instance concurrency per class with a queue of up to 2 s before `503` with `Retry-After`; `429` and `503` always carry `Retry-After` and a problem body. Draft `RateLimit` headers are not sent; limits are published in `GET /v2`. Cloudflare's per-IP rule stays as a denial-of-service backstop set at ten times the anonymous rate.

**Authentication.** `Authorization: Bearer dfo_live_...`. No key: anonymous tier, read and answer routes only, counted per HMAC of the client address Cloudflare reports (G-14); the origin accepts only requests carrying the edge header Cloud Armor checks today (A17 §1). Keys name an owner and a tier. First-party keys (website, Studio) may send `On-Behalf-Of: user:<id>` to act for a signed-in or guest user; other keys may not. Card writes require the owner's key or a first-party key acting for the owner.

**Observability.** W3C `traceparent` accepted and propagated to the worker, Gemini and Data Commons calls; every response, cached ones included, carries `Trace-Id` (a cached response shows the trace that produced it, with `Age`). `Server-Timing` on every response. One structured log line per request with route, status, owner tier, cache result, model calls, tokens, Data Commons calls and compute milliseconds (F-72, Q-14).

## 6. Disposition of today's routes and clauses

Counts: kept 6, replaced 13, merged 49, dropped 15, moved out of the API 4. Total 87.

| Today (rows from 01-current-system §3)                                                                                                                                            | Disposition                                              | Where it goes                                                            |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------ |
| Search resolve (1)                                                                                                                                                                | replaced                                                 | `GET` and `POST /v2/answers`                                             |
| Search options (2), stated-scope (3)                                                                                                                                              | merged                                                   | `GET /v2/nodes?applicable_to=`; `POST /v2/definitions` with `text`       |
| Search catalogue (7), capabilities (6)                                                                                                                                            | merged                                                   | `GET /v2` (examples, limits) and `GET /v2/nodes` totals and coverage     |
| All five `healthz` (4, 8, 41, 62, 83)                                                                                                                                             | replaced (4) or dropped (83, Skills)                     | `/livez`, `/readyz`                                                      |
| `json-schema` on three surfaces (5, 9, 43)                                                                                                                                        | dropped                                                  | `/v2/openapi.json`                                                       |
| Datasets capabilities (10), Graph capabilities (42), Presentation capabilities (63) and release (72)                                                                              | merged                                                   | `GET /v2` and the OpenAPI document                                       |
| Operations poll (11)                                                                                                                                                              | replaced                                                 | `GET /v2/jobs/{job}`                                                     |
| Register (12), definition (31), recipe read (26), members (18), heads (14)                                                                                                        | merged                                                   | `POST /v2/definitions`; `GET /v2/definitions/{def}`                      |
| Mint (13), refresh (19), analysis (20), latest `GET /{id}` (15)                                                                                                                   | replaced                                                 | `POST /v2/definitions/{def}/versions`; derive via `POST /v2/definitions` |
| Versions list (28), snapshot manifest (30)                                                                                                                                        | kept                                                     | routes 8 and 9                                                           |
| Derived manifest (22), description (32), observations (36), exports (39, 40), derived files (23, 24), files (34), file selector (35)                                              | merged (22, 23, 24, 32, 36, 39, 40) or replaced (34, 35) | routes 9 and 10                                                          |
| Output options (16, 17), anchor (21), recipe PUT (25), replays (27), renderings (29), description values (33), pin (37), publish (38)                                             | dropped                                                  | see below                                                                |
| Graph resolve (44), nodes (61), node (60), members (56), roots (57), variables (58), variables table (59), sources (46), documentation (45), schema node (53), schema search (55) | merged                                                   | `GET /v2/nodes`                                                          |
| Six schema documents (47 to 52)                                                                                                                                                   | merged                                                   | `GET /v2/model`                                                          |
| Schema check (54)                                                                                                                                                                 | kept                                                     | `POST /v2/model:check`                                                   |
| Components create, revise, read (64, 65, 66)                                                                                                                                      | kept                                                     | routes 16, 19, 18                                                        |
| Revision data (67), render data (69), frames views (70, 71)                                                                                                                       | merged                                                   | card payload links to route 10; dimensions on route 9                    |
| Render (68)                                                                                                                                                                       | replaced                                                 | live cards draw on the latest version when read                          |
| Shares create, read, replace, delete, snapshot, history, slot, slot data (73 to 77, 80 to 82)                                                                                     | merged                                                   | cards with `kind: page`, `expand`, `as_of`, PATCH, DELETE                |
| Share import (78), share sample (79)                                                                                                                                              | dropped                                                  | see below                                                                |
| Skills list, skill, resource (84 to 86); codes (87)                                                                                                                               | moved                                                    | static docs pages and MCP resources                                      |

Dropped capabilities and why each is safe:

- Output options `GET`/`POST /{id}/options` (16, 17): formats and reshapes are query parameters of route 10, listed in the contract (F-15, F-16 kept).
- Analysis anchor (21): a relative period resolves at build and is recorded on the version trace (F-38 kept).
- Recipe PUT (25), replays (27): a derived definition is the recipe and its id replaces the replay key (F-29, F-39 kept).
- Renderings (29): listed under "no identified need" (02-needs §7); frames with options now have definition ids.
- Description values (33): no consumer found (01-current-system row 33).
- Pin (37): every version is kept (N-04 "keeping a version is a stated property, not a second request"; F-25, F-26 met by default).
- Publish (38), share import (78), share sample (79): listed under "no identified need". Share sample becomes an operator query on the database.
- Search `json-schema` (5): the OpenAPI document carries the same schemas (F-61).
- Compositions, parser-replay headers, unemitted warning codes, always-empty capability fields: listed under "no identified need". Parser replay moves to the eval harness as a dev-only setting.

Conformance clauses (488): 201 domain clauses (Search 102, Datasets 87, Presentation 12) carry over unchanged in meaning and are re-pointed to the module function that owns each rule; their tests move with them. 242 wire clauses (Search 133, Datasets 82, Presentation 27) retire with `/api/v1` and are replaced by the OpenAPI document, Schemathesis runs, the cache-header matrix test and the stream-equals-buffer test; the v1 adapter keeps them green until sunset. 45 operational clauses (Search 15, Datasets 29, Presentation 1) become operational tests on the job queue, memo, deadlines and logs. The per-code refusal tables (Search C112, Datasets C139, Presentation C13) become `contract/codes.yaml` with one status and one action per code.

## 7. Invariants and essential complexity

| Family (02-needs §4)                                                      | Where it lives                                                                                                                             | Change                                                                                                                                                                                                                                                                                                                            |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. One computed id (I-01 to I-07, I-09 to I-11)                           | `definitions.identity`: canonicalise and hash; `definitions.registry`: insert-if-absent with server-side recompute and byte compare (I-11) | I-02 repaired: identity version 2 keys slots by property from a fixed taxonomy, not by graph state, so ids no longer rotate on a refresh (issue #177). New prefix `def_` so old and new ids never collide. I-11's stated reason ("keep resolve free of writes") no longer holds: an answer inserts the definitions it names (D11) |
| 2. Deterministic edits and replays (I-08, I-12 to I-14, I-29, I-30, I-33) | `definitions.edit` (surgery, no model); `interpret` part folding; memo stores only complete answers                                        | I-14 and I-30 change form: replay is "read the stored definition", so parts no longer carry resubmit entries or a full restatement; each part keeps the question text it answers. Determinism is kept and simpler to test                                                                                                         |
| 3. Immutable versions (I-15 to I-22)                                      | `build.content_version`, `build.store` (append-only `version` table, facts written once), `platform.jobs` (fencing, honest terminal I-22)  | I-18 and I-20 simplify: no tiers, every version permanent; "pin" means nothing. I-19 takedown is immediate at the origin and reaches the edge within the purge latency (seconds [A])                                                                                                                                              |
| 4. Sentence and honest outcomes (I-23 to I-28, I-31, I-32, I-34, I-35)    | `interpret` (unchanged rules), `interpret.sentence` reused by edits and derived definitions                                                | None. Statuses keep `definite`, `candidates`, `no_data`, `unsupported`, `mixed`; `declined` and `catalogue` answers keep their reasons                                                                                                                                                                                            |
| 5. When a number may be stated (I-36 to I-43)                             | `build.held_back`, `build.elect` (one latest-period rule), `compute` (summable axes), `build.facts` (series summary from the frame)        | I-43 strengthened: the summary is a server fact on every version                                                                                                                                                                                                                                                                  |
| 6. Units (I-24, I-44 to I-48)                                             | `build.convert`, unit binder in `interpret`                                                                                                | None                                                                                                                                                                                                                                                                                                                              |
| 7. One facet election (I-49 to I-55)                                      | `build.elect`, the only implementation; `interpret` previews call it                                                                       | The second and third copies are deleted (P-06)                                                                                                                                                                                                                                                                                    |
| 8. Provenance and citation (I-56 to I-59)                                 | `build.facts` (citation, licence, trace); bundle format of route 10                                                                        | None                                                                                                                                                                                                                                                                                                                              |
| 9. Safe files and links (I-60, I-61)                                      | `build.render`                                                                                                                             | I-61 changes: no signed URL exists, so the bearer-URL clause is moot. The link stays stable and signs nothing                                                                                                                                                                                                                     |
| 10. Access and refusals (I-62 to I-64)                                    | `access` (keys, owners, policy); `contract/codes.yaml`                                                                                     | I-62 changes: a card id still grants read; write needs the owner's key, not a write token. I-63 keeps per-caller daily rationing in one policy; first-party keys take the exempt tier                                                                                                                                             |
| 11. Cards trace to data (I-42, I-65 to I-67)                              | `cards.assemble` (kept code)                                                                                                               | None. A live card whose latest version fails I-67 draws on the last compatible version and says so                                                                                                                                                                                                                                |

IW-01 (closed request schemas) is kept as a convention; IW-02 to IW-10 describe today's wire and are replaced.

Essential complexity and its one home: the interpretation pipeline and its eval gate (`interpret`); facet election, held-back years, conversion and content versions (`build`); the analysis engine (`compute`); release building and gating (`release` job); async fencing and leases (`platform.jobs`); I-42 card tracing (`cards`).

## 8. Internal architecture

### Deployable units

| Unit              | Kind                                                                                         | Size                                                                                               | Why                                                                                                                                                                                             |
| ----------------- | -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `api`             | Cloud Run service, public behind Cloudflare and the existing ALB with a new `api.` host rule | 2 vCPU, 4 GiB, min 2, max 5, CPU always allocated, concurrency 40, HTTP startup probe on `/readyz` | Serves every route and MCP. Never builds, so Search no longer shares a CPU with CSV parsing (C8)                                                                                                |
| `worker`          | Cloud Run service, internal, Cloud Tasks target                                              | 2 vCPU, 6 GiB, min 1, max 4, concurrency 4 under the existing byte ledger                          | Every build and derived computation                                                                                                                                                             |
| `release`         | Cloud Run job, one scheduler trigger every 15 min                                            | 2 vCPU, 8 GiB                                                                                      | Builds the graph release, origin catalogue and model document as one gated release; rebuilds only parts whose upstream changed; then enqueues refresh jobs for definitions that live cards draw |
| `admin`           | Cloud Run job, run by hand or by deploy                                                      | 1 vCPU, 2 GiB                                                                                      | `migrate`, `takedown`, `backfill`, `purge` subcommands                                                                                                                                          |
| Cloud Tasks queue | one                                                                                          | max concurrent dispatches 16                                                                       | Build dispatch, retries                                                                                                                                                                         |

Removed: `datasets-maintenance` and its four schedules (render-ahead and export claims have nothing to do; sweeps are `admin` subcommands; live-card refresh moves to `release`), `datasets-reference-gate` (it exists so ai can replay recipes; the engine is no longer in ai), `presentation-migrate` (one database), `origin-catalogue`, `origin-catalogue-candidate`, `search-catalogue` (folded into `release`; example questions are checked in CI and baked into the image).

Running cost of the additions, at assumed list prices for europe-west1 before discounts [A]: `api` with always-allocated CPU at 2 vCPU and 4 GiB is about $114 per instance-month (vCPU $0.000018/s, memory $0.000002/GiB-s), so two warm instances are about $230 a month against one idle-billed instance today, an increase of roughly $180 to $200 a month [E]. The new ALB host rule and serverless NEG add data processing charges only [A]. No Redis, so no Memorystore cost.

### Modules and the dependency rule

One Python distribution, `dfo`, from one image.

```
http, mcp            (adapters: routes, policy middleware, SSE, MCP tools)
   |
   v
interpret   definitions   build   compute   cards   access     (domain)
   \            |           |        |        |       /
    `-----------+-----------+--------+--------+------'
                v
            graph (release, nodes, model, one Data Commons client and cache)
                v
            platform (settings, request budget, memo, jobs, storage, telemetry)
```

Rules, enforced by import-linter on every pull request: adapters depend on domain, never the reverse; domain modules import FastAPI, Gemini SDKs and storage SDKs never (only through `platform` and `graph` ports); `cards` reads frames only through `build.read_frame`; `interpret` calls `build.elect` and `build.held_back` and nothing else in `build`; `compute` imports nothing but `platform`. The 12-package cycle and the Datasets to Presentation cycle (P-13) end because `presentation_store` and `datasets_api` stop existing as separate packages.

### State and stores

One Postgres database `dfo` on the shared instance, five schemas: `defs` (definition, v1 id map), `data` (version with facts JSON, job), `cards` (card, revision), `access` (key, usage counter), `memo` (key, kind, release, value, expires). About 10 tables against 27 plus 9 today plus the website's share and key tables. One connection pool per process (api 10, worker 6), inside today's 165-connection budget.

GCS: `frames` (canonical Parquet and rendered files, content-addressed, no lifecycle, soft delete 90 days) and `releases` (release parts and a `current` pointer). The working and pinned buckets merge into `frames` once (an `admin backfill` copy). The ai `definition_store` and `materialisation_store` buckets are deleted.

### Caches

| Cache       | Where                                                                         | Keyed by                                                                                                                                                                                        | Invalidated                                                                                                                                |
| ----------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| Edge        | Cloudflare                                                                    | URL, as today                                                                                                                                                                                   | Immutable: never; release-scoped: ETag changes with the release, TTL 300 s; takedown: purge by `Cache-Tag`                                 |
| Memo        | Postgres `memo`                                                               | Answers: normalised input, release, engine build, view, and the UTC day only for relative dates. Model calls: prompt hash, model, sample. Extraction readings: normalised text and engine build | Release or engine build change makes old keys unreachable; rows expire after 7 days; only complete, non-degraded answers stored (lesson 6) |
| Graph reads | in process, one per instance, shared by `interpret`, `build` and `graph` (O6) | Request and release                                                                                                                                                                             | Release change                                                                                                                             |

Today's L1, L2, part memo, LLM memo, extraction store, exclusion store and the 14 Graph caches collapse into these three. The part memo goes because edits read stored definitions.

### Async execution

`POST .../versions`: read the definition; if a version is current, answer. Otherwise insert or find the job row keyed by definition and fingerprint (advisory lock, backlog cap 20 kept), create the Cloud Task, then wait on the row up to `wait`. The worker claims the row with a fenced update (lease 1,620 s, attempts as fencing token, kept from today), builds in 8,192-row slices, writes progress every 1.5 s, checks `cancelling` between slices, writes the version and facts, marks the job `succeeded` only after the version is readable (I-22). The 1,680 s queue backoff is kept only for a dead worker; transient retries at 60 s and 900 s are kept (A16 §4).

### Request path budgets for the two hottest journeys

Question, cold, streamed (journey a), one 15 s budget divided down:

| Hop                                                        | Budget                                                           | Basis                         |
| ---------------------------------------------------------- | ---------------------------------------------------------------- | ----------------------------- |
| Client to Cloudflare to ALB to `api`                       | 30 to 80 ms                                                      | [E]                           |
| Key check, limit upsert, memo lookup                       | 10 to 20 ms                                                      | [E] three Postgres statements |
| `accepted` event flushed                                   | by 0.1 s server time                                             | [E]                           |
| Exclusion read and extraction (Gemini, in parallel)        | 1.0 to 1.4 s                                                     | [M] A18 §1                    |
| Per part: recall, shapes, probe, bind, settle, materialise | 1.5 to 2.9 s; each graph read 2.5 s cap, hedge at 0.5 s          | [M] floor; caps from O1       |
| Definition inserts, memo write                             | 10 to 20 ms; memo write after the response, CPU always allocated | [E]                           |
| Total                                                      | p50 about 3 s, p95 under 10 s, hard stop 15 s                    | [E]                           |

Agent data on a stored version (journey e, second call):

| Hop                                                            | Budget                      | Basis                              |
| -------------------------------------------------------------- | --------------------------- | ---------------------------------- |
| Network                                                        | 30 to 80 ms                 | [E]                                |
| Key check and limit                                            | 5 to 10 ms                  | [E]                                |
| Definition and latest version rows                             | 5 to 10 ms                  | [E]                                |
| Fingerprint check, only when last check is over 15 minutes old | 0 or 0.5 to 1 s             | [M] K-02 per request               |
| Facts are stored JSON; labels from memory                      | under 5 ms                  | [E]                                |
| Total                                                          | p50 0.1 to 0.2 s, p95 1.2 s | [E] against target 0.6 s and 1.5 s |

### Cold start

Everything a request can wait on is loaded in lifespan before `/readyz` answers: the release (graph, catalogue, model document, entity pack), the Gemini key probe (G-15), the heap freeze. Skills and the schema build no longer exist at runtime: guides are static files and the model document is a release artefact. The OpenAPI document is a committed file, not generated at runtime (1.1 s today [M, A18 §2g]). Startup probe on `/readyz`, so scale-out instances take traffic only when warm. Two warm instances with CPU always allocated remove throttled background work (K-28, A17 §2). Target: instance ready in 10 s, no request waits on warm-up [A18 §5].

### Configuration

One `Settings` object validated at start; an unknown or missing setting stops start-up and names itself (Q-12). Environment variables are limited to deployment facts: upstream URLs and model names, secrets, store locations, the five request budgets, worker slots, telemetry. Estimate 40 to 50 [E]. Everything else is a constant with a test, or an entry in `policy.yaml` in the repo (limits per tier and class, list caps, card limits of I-66). The six principal secrets, the share-import, verify and live-refresh secrets, and all per-surface flags (`DFO_*_SURFACE`) go.

### Boundaries in CI

import-linter contracts; `oasdiff breaking`; Schemathesis over the committed document; "GET changes nothing mutable"; cache-header matrix; "stream result equals buffered body" over the eval corpus; brief views under 2,000 characters; every quickstart and route example runs against dev; invariant grids and the eval gate as today.

### New boundary with each consumer

| Consumer                 | Owns afterwards                                                                                                                                                          | Deletes                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SDK (Python, TypeScript) | Types generated from the released OpenAPI document; `ask`, `edit`, `data` (to a dataframe), `compute`, `cards`; one job wait helper; three exception classes by `action` | `strict-fields.json`, the version walk and five-step recovery ladder (A10 C5, C6), redirect and storage handling (C12), identity prediction (C3), code-to-action tables (C14), second Search call for the sentence (C2), hand ports of member stacking and column order (C17)                                                                             |
| MCP server               | Nothing: it is `dfo.mcp` in the API                                                                                                                                      | ai `data-mcp`, `analysis-mcp`, `presentation-mcp` services, four HTTP clients and retry loops, frame store, definition store, mint ledger, refusal grammar (about 5,000 lines), digests (about 4,500 lines), engine imports (A11 §6)                                                                                                                      |
| Studio harness (ai)      | Agent loop, plans, approvals, conversation store; calls `/v2` with a first-party key and `On-Behalf-Of`, or the in-process MCP tools over HTTP                           | Early-mint settle and ledger (uses `priority=background`), live-refresh principal, recipe replay and the release pairing check                                                                                                                                                                                                                            |
| Website                  | Pages, sign-in (Better Auth for website users), its first-party key, drawing cards from `payload`, embed pages, Graph Explorer on `/v2/model` and `/v2/nodes`, analytics | The 6,131-line gateway after `/api/v1` sunset, rate-limit counters, the OpenAPI rewrite, `proxy-codes.json`, share and Library tables (the Library lists `GET /v2/cards?kind=page&published=true`), write-token storage, the share clean-up job, the 2,897-line view mapper (replaced by a small one over about 72 fields), the hand-written stream union |
| spec-kit                 | Retired                                                                                                                                                                  | Its registries, vectors and client contract move into `apis/contract/` (codes, identity vectors for version 2, scenarios); the SDK pulls the OpenAPI document and vectors from tagged apis releases                                                                                                                                                       |

## 9. Decisions

**D1. Server-held definitions replace resubmission.** Alternatives: keep stateless resolve and resubmit (rejected: P-01, P-04; clients carry and re-send state and predict ids); a stateful conversation resource on the server (rejected: a new store, lifecycle and expiry for something the definition already captures). Flip: if editing from a stored identity cannot reproduce today's resubmit answers on the 10 resubmit eval cases and the grid.

**D2. Keep every version for ever (hardest).** Alternatives: today's 30-day working tier plus pins (rejected: pin, renewal, renders-ahead, tier headers, 410s without replacement and a website pin call exist only for it; N-04 asks that keeping be a property, not a request); a lifecycle to Archive storage class (deferred: add only if needed, reads stay possible). The cost is unknown: no recorded volume. Assumed 5 MB per version and 10,000 new versions a month gives 600 GB after a year, about $12 a month at $0.02 per GB-month [A]. Flip: stored bytes growing past 2 TB a year, then add an Archive-class rule after 180 days without a read, never deletion.

**D3. Stream file bytes from the API; no signed URLs (hard).** Alternatives: keep the Files door and 302 to a 5-minute signed URL (rejected: the extra hop, `signBlob`, client redirect handling in two repos, and the website re-serving bytes so the edge can cache, A12 C17); a public bucket behind Cloud CDN (rejected: takedown and access policy then live in two places). Streaming keeps one URL, one cache rule and one takedown path. Cost: first reads of large files hold an `api` connection and egress through Cloud Run; repeats hit the edge. Flip: files over 100 MB above 5% of first reads, or `api` memory alerts during streams; then add a 307 to a signed URL for files above a size threshold.

**D4. All builds on the worker; the API waits.** Alternatives: inline small builds in the API as today (rejected: C8, the CPU-bound parse shares the GIL with Search); a separate Datasets service (O19; rejected: a third service when the worker already exists). Cost: dispatch latency on every first build, assumed 0.1 to 0.5 s. Flip: measured dispatch p95 above 1 s, then call the worker directly over HTTP for builds under the sync estimate and keep Cloud Tasks for retries.

**D5. Postgres memo, no Redis.** Alternatives: Memorystore (O17; rejected: a new network path needing private services access the applier lacks, A17 §8, and a running cost); per-instance caches (rejected: C2). Postgres CPU in dev stayed under 15% in 99% of minutes (A17 §7). Flip: memo lookup p95 above 20 ms or memo writes above 30% of database CPU.

**D6. One API service.** Alternative: split Search from the rest (O19). Rejected: once builds leave the API, the remaining contention is Search with itself; a second service doubles warm-instance cost and splits the graph cache. Flip: interactive p95 above Q-01 targets under load with builds absent.

**D7. MCP in the API process.** Alternatives: keep MCP in ai as a thin HTTP client (reasonable, but keeps a hop, a deploy and a contract mirror); generate tools from OpenAPI (rejected: poor agent ergonomics, 04-state-of-the-art). Cost: MCP specification churn lands in the API repo; the adapter is small and pinned to features, not revision dates. Flip: a second MCP product with different tools.

**D8. Shares and compositions become cards.** Alternatives: keep a share resource with slots (rejected: slot reads write, a second history mechanism, three token kinds); a separate page resource (rejected: one more concept for an ordered list). Flip: pages needing permissions or history different from cards.

**D9. Derived data is a definition.** Alternatives: keep an analysis resource with `ops_` and `ocv_` ids and recipes (rejected: a second identity scheme, replay keys computed by clients, three pending protocols). Cost: N-07 takes two HTTP calls per plan (derive, build) where the need asks for one; MCP `run_steps` is one tool call. Flip: HTTP users of compute who need one call, then accept `build: true` on derive.

**D10. API keys for every caller, owners on every write.** Alternatives: OAuth with user tokens (rejected for now: the website already signs users in; delegation by a first-party key is enough for N-15 and Q-13); keep write tokens (rejected: no owner, clients store tokens). Cost: guest ownership needs the website to transfer cards to a user on sign-in (PATCH by first-party key).

**D11. Answers register the definitions they name.** Alternatives: answers write nothing and clients send the identity with the first build (rejected: a second input form on route 7 and on every MCP call); answers only by POST (rejected: no edge caching of repeated questions, O14). This is the one write on a read route; it inserts immutable content-addressed rows, idempotently. A database failure does not fail the answer; the part carries a `definition_not_stored` warning.

**D12. Identity version 2 with a `def_` prefix.** Alternative: keep `spec_` and fix #177 in place (rejected: two id meanings under one prefix). Cost: one mapping table and 308s for old ids.

**D13. Guides and code pages are static.** Alternative: keep Skills routes (rejected: an in-memory index, a 22.5 s cold wait, C14; the content changes only with commits).

**D14. spec-kit retires.** Alternative: keep it as the contract home (rejected: four repos per field, P-09). Flip: a second producer service sharing the contract.

**D15. Views, not field masks.** Alternative: `fields=` (rejected: poorer caching, larger testing surface).

## 10. Trace

| Decision                                | Problems               | Needs              | Scenarios              |
| --------------------------------------- | ---------------------- | ------------------ | ---------------------- |
| D1 definitions on the server            | P-01, P-04, P-06       | N-02, N-04, N-10   | Q-05, Q-15, Q-17       |
| D2 keep every version                   | P-01, P-10             | N-04, N-08, N-09   | Q-04, Q-05             |
| D3 stream bytes, edge cache             | P-07, P-11             | N-03a, N-04        | Q-02, Q-04             |
| D4 builds on the worker, `Prefer: wait` | P-03, P-05             | N-03a, N-03b, N-10 | Q-02, Q-03, Q-09, Q-15 |
| D5 Postgres memo                        | P-03                   | N-01, N-10         | Q-01, Q-14             |
| D6 one API service                      | P-11, P-15             | N-13               | Q-12                   |
| D7 MCP in process                       | P-01, P-04, P-08, P-09 | N-10               | Q-15, Q-08             |
| D8 cards absorb shares                  | P-01, P-07, P-16       | N-08, N-15         | Q-04, Q-13             |
| D9 derived data is a definition         | P-01, P-06, P-09       | N-07, N-04         | Q-03, Q-05             |
| D10 keys and owners                     | P-07                   | N-08, N-11, N-15   | Q-09, Q-13             |
| D11 answers register definitions        | P-01                   | N-01, N-02         | Q-01, Q-02             |
| D12 identity version 2                  | P-10                   | N-04, N-09         | Q-05                   |
| D13 static guides                       | P-03, P-13, P-16       | N-10               | Q-01 (cold)            |
| D14 retire spec-kit                     | P-02, P-09, P-14       | N-11, N-14         | Q-06, Q-10             |
| Bounded, hedged graph reads; one budget | P-03                   | N-01               | Q-01                   |
| One problem shape with `action`         | P-08                   | N-09, N-10         | Q-08                   |
| Five-event stream equal to buffer       | P-02, P-04             | N-01               | Q-01, Q-17             |
| One policy file, one limiter            | P-05, P-07             | N-11, N-13         | Q-09                   |

High-ranked scenarios, checked:

| Scenario | Met by                                                                           | Status                                                                                                        |
| -------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Q-01     | `accepted` event, memo and edge for repeats, bounded graph reads, warm instances | First event and repeats met by mechanism [E]; cold p95 depends on O1 and O4 taking the tail, not yet measured |
| Q-02     | Route 7 with content negotiation                                                 | 1 round trip; built version p95 1.5 s [E]; first small build p95 15 s needs O6 to O8                          |
| Q-04     | Pure reads, three cache classes, immutable version URLs, edge streaming          | Met; file hit ratio unmeasured until Logpush covers `/v2`                                                     |
| Q-05     | Identity version 2, `cv_` unchanged, every version kept                          | Met for new ids; old `spec_` ids map once                                                                     |
| Q-08     | `action` on every problem and refusal                                            | Met                                                                                                           |
| Q-15     | One tool call, two route calls, 2,000-character brief                            | Met                                                                                                           |

Left unaddressed or made worse:

- N-07 takes two HTTP requests per plan (D9). Medium.
- Batch "latest version" for up to 64 definitions (`heads`) is gone; an SDK refreshing many definitions makes one cacheable read each. N-04, medium.
- The website picker loses prefetched `place_options` events; it calls route 13 on demand (0.25 to 1.3 s first read [M], cached after). N-02, perceived latency.
- P-12 (god functions in the Search pipeline) is only reduced by deleting the resubmit and promote assemblers; the 207-field state object stays.
- Search accuracy and the 167 failing nightly checks are out of scope.
- Q-14 records cost per request but sets no ceiling.
- Large-file egress through Cloud Run costs more than direct GCS reads on first access (D3).
- MCP protocol changes now need an API release (D7).
- Problem code count is not reduced by this design beyond retiring unraised codes.

## 11. Migration

Sizes: contract S to M; policy in the API M; interpretation refactor L; build refactor and door deletion L; graph routes M; cards M; compute binding S; platform consolidation M; MCP adapter M; SDK M; ai deletion M; website migration L; spec-kit retirement S.

Order:

1. **Under a month, no contract change.** Bound and hedge every graph read at 2.5 s with a hedge at 0.5 s (O1); move the extraction store, L1 and L2 and the model memo to a Postgres memo table (O2); emit an `accepted` stream event at once (O16); set `api` to min 2 with CPU always allocated and an HTTP startup probe (O18, O5); build the skills index and schema in lifespan. Ships Q-01 tail and repeat gains to every current client. Also add the "GET changes nothing mutable" test as a ratchet listing today's seven offenders.
2. Add `/v2` beside `/api` in the same service: definitions, versions, jobs, rows and the MCP adapter first, because the agent journey gains most. The worker gains the job protocol and cancel. Point ai `get_data` and `run_steps` at it and delete its stores.
3. Answers, nodes, model, cards, keys. Copy website key hashes and share records into `access` and `cards` with an `admin backfill`. Merge the working and pinned buckets into `frames`. Website moves to `/v2` and its first-party key.
4. `/api/v1` becomes an adapter module inside the API that maps each old route to `/v2` internals, with `Deprecation` and `Sunset` headers and per-route counts. The website gateway keeps forwarding `/api/v1` until sunset, at least six months after `/v2` is generally available, then is deleted.
5. Delete old doors, Presentation and Datasets packages, the surface flags, the retired jobs and spec-kit.

How `/api/v1` keeps working: the adapter serves today's shapes from the new modules. Old `spec_` ids resolve through the mapping table; `cv_` ids are unchanged; old file links answer `308` to route 10; old share and component ids map to card ids.

What proves equivalence: the eval gate (671 cases, paired base and head) runs against both `/api/v1` through the adapter and `/v2` through an adapter that maps statuses back; the stream-equals-buffer test over the corpus; the invariant grids and read-plan grid unchanged; the 201 domain clauses re-pointed; identity vectors regenerated for version 2 with a test that every old vector maps to exactly one new id; recorded SDK fixtures and ai recordings replayed through the v1 adapter with response diffs reviewed; `content_version` equality for every stored version after the bucket merge.

Risks:

1. **Streaming files and keeping everything (D2, D3).** Storage volume and large-file egress are unmeasured. Mitigation: measure version count and bytes in phase 1; the size-threshold redirect and Archive class are ready fallbacks that do not change the contract.
2. **Builds behind a queue (D4).** Small builds gain a dispatch hop and can queue behind large ones on four worker instances. Mitigation: `priority=background`, worker concurrency 4 under the byte ledger, dispatch latency measured in phase 2 before the API stops building inline.
3. **Identity version 2 and derived definitions (D9, D12).** Stored recipes, replay keys, cards and shares all point at old ids, and lesson 3 says stored forms outlive code. Mitigation: a mapping table written once, old readers kept in the v1 adapter until sunset, and the migration rehearsed on a production snapshot with every reference checked, as the reference gate does today.
