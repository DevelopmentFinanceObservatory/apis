# Proposal A: one resource model for the DFO API

Latency labels: [M] measured (source named), [E] estimated from structure, [A] assumed and to be checked. Ids follow `docs/design-review/02-needs.md`, `03-problems.md`, A16 and A18. Infrastructure facts come from A17 and were checked in `infra/stacks/apis/main.tf:364-381` and `datasets_worker.tf`.

## 0. Thesis

1. The API exposes six resource types that carry state, all with the same shape, lifecycle field, methods and cache rules: Interpretation, Dataset, Version, Operation, Card and Share. Read-only reference resources (Node, Release, Skill) follow the same conventions.
2. A question creates an Interpretation; every definition it names is persisted at once as a Dataset with a permanent computed id. Choosing a candidate costs no call, and editing one creates a new Dataset by merge patch, with no model call.
3. Data is a Version: immutable bytes under a content-addressed id, created by `POST .../versions`, read by `GET`, never built by `GET`. Derived results (rank, share, growth) are Datasets whose definition is a recipe, so they have the same versions, files and citation.
4. One Operation resource carries every piece of long work. `Prefer: wait=N` lets a client hold one request until the result is ready or the wait runs out. There is no blind polling and no second pending protocol.
5. Every canonical frame is kept for good, so "pin", "working tier" and "export" disappear. A version's data URL is stable, signs nothing, and is served `immutable` from Cloudflare.
6. One error vocabulary: RFC 9457 problems with `code`, `retry.mode` (retry, fix, choose, stop) and `Retry-After`, used for HTTP failures, failed operations and refusals inside an interpretation alike.
7. One versioning policy: path major `/v2` on a new host `api.developmentfinance.org`, additive change inside a major, `Deprecation` and `Sunset` headers, six months' notice, and an oasdiff gate in CI.
8. Policy lives in the API: bearer API keys or JWTs from trusted issuers, owners on every writable resource, one rate limiter, `If-Match` on every update. Write tokens and shared-secret principals go.
9. The MCP server becomes a thin adapter in the apis repo; each of its seven tools maps to one or two routes. The website and Studio are ordinary clients.
10. Performance comes from fewer round trips (Q-15: 9 calls to 1 for `get_data`), a shared cache (Redis), edge caching of immutable reads, a split between interactive and build services, and the A18 engine fixes O1, O3, O4 and O5.

Rewrite or refactor, per component:

| Component               | Position                                                                                                      | Reason                                                                      | Evidence that would change it                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Contract                | Rewrite as `/v2`                                                                                              | P-01, P-02, P-04: the shape is the problem, not the code                    | None expected                                                                 |
| Edge and gateway policy | Rewrite into the API                                                                                          | P-07: keys, limits and cache rules belong where the data is                 | A third party needing a vendor gateway                                        |
| Search engine internals | Refactor behind an `interpretation` facade                                                                    | 45% of the slice is domain rules (A3b); the eval gate protects behaviour    | Two months without shrinking `ResolveState` or the 56-parameter functions     |
| Datasets internals      | Refactor (materialise, facet election, version store kept); rewrite the HTTP doors and operation layer        | G-01, G-07 are sound; GET writes and three pending protocols are door-level | Version-store mutation sites (eight, A5 P4) proving entangled with build code |
| Graph serving           | Refactor; release builder kept                                                                                | G-06 is sound; route sprawl is serving-only                                 | None                                                                          |
| Presentation            | Rewrite store and HTTP layers; keep the assembler                                                             | Owners, `If-Match` and history-by-version change the store model            | None                                                                          |
| Skills                  | Refactor (small)                                                                                              | Works; only paths and paging change                                         | None                                                                          |
| Shared libraries        | Rewrite `dfo_platform` as one HTTP platform; refactor the 16 `dfo-data-tools` packages into module boundaries | P-11: cross-cutting concerns are opt-in today                               | None                                                                          |
| SDK                     | Rewrite transport and core as generated code; keep the ergonomic layer                                        | A10 9.3: thin hand-written layer over generated code                        | None                                                                          |
| `ai` MCP services       | Rewrite as a thin adapter; delete most of data-mcp                                                            | A11 12.2: the API should own state and summaries                            | MCP hosts needing a tool shape the HTTP API cannot express                    |
| Website                 | Refactor pages; delete gateway policy code                                                                    | A12 15.3                                                                    | None                                                                          |
| spec-kit                | Fold into apis; archive                                                                                       | Q-06: one repository, one pull request                                      | A third party implementing identity hashing needs a separate package          |

## 1. Quickstart

What a developer reads first, on one page of the docs. No SDK, no key for reads.

```http
POST /v2/interpretations HTTP/1.1
Host: api.developmentfinance.org
Content-Type: application/json
Prefer: wait=15

{"question": "aid from Germany to Kenya since 2015"}
```

```http
HTTP/1.1 201 Created
Location: /v2/interpretations/int_4c1e9a0b77d2
Content-Type: application/json
Preference-Applied: wait=15

{
  "id": "int_4c1e9a0b77d2",
  "state": "complete",
  "kind": "data",
  "parts": [{
    "outcome": "definite",
    "dataset": {
      "id": "ds_9f3c2a71e0b84d55a1c0f2e6b7d91a40",
      "sentence": "Official development assistance from Germany to Kenya, 2015 to 2024, gross disbursements in current US dollars, OECD DAC2a."
    },
    "departures": [{"code": "year_unavailable", "text": "2025 is not reported yet.", "clears": "/window/end"}]
  }],
  "links": {"next": [{"rel": "data", "method": "POST", "href": "/v2/datasets/ds_9f3c2a71e0b84d55a1c0f2e6b7d91a40/versions"}]}
}
```

```http
POST /v2/datasets/ds_9f3c2a71e0b84d55a1c0f2e6b7d91a40/versions HTTP/1.1
Accept: text/csv
Prefer: wait=15
```

```http
HTTP/1.1 200 OK
Content-Type: text/csv; charset=utf-8
Content-Location: /v2/datasets/ds_9f3c.../versions/cv_51ab07c3e9d24f6a8b11c0de9f2a7e44/data?format=csv&rv=3
Repr-Digest: sha-256=:q5V0...=:
Link: </v2/datasets/ds_9f3c.../versions/cv_51ab...>; rel="describedby"

year,provider,recipient,value,unit,source
2015,Germany,Kenya,152340000,USD current,OECD DAC2a
...
```

Three concepts (Interpretation, Dataset, Version) and two calls reach data with a citation (Q-07). The CSV header block and the `describedby` version carry the sentence, citation and licence. The answer was 200, not 201, because a fresh version already existed.

What an agent sees first: the MCP server at `https://api.developmentfinance.org/mcp` lists seven tools. The `dfo` skill opens with the same three concepts and the rule "copy ids, never compute them". A first task is two tool calls:

```text
search({"question": "aid from Germany to Kenya since 2015"})
  -> definite: ds_9f3c2a71... "Official development assistance from Germany to Kenya, 2015 to 2024, ..."
     next: get_data(dataset="ds_9f3c2a71...")
get_data({"dataset": "ds_9f3c2a71..."})
  -> version cv_51ab07c3...; 10 rows; latest 2024: 187.6 million US dollars (current); lowest 2016; cite: OECD DAC2a, version cv_51ab07c3
```

Each tool call is one HTTP request with `view=brief` (at most 2,000 characters, Q-15).

## 2. Concept model and glossary

A caller learns 14 concepts in all and 3 to reach data. Today's count is about 73 (`01-current-system.md` section 2).

```
Release --publishes--> Node (places, organisations, variables, sources, model terms)
Interpretation --names--> Dataset (definition, permanent id) --has many--> Version (immutable bytes)
Dataset --derives from--> Dataset(s)            Version --rendered as--> data (csv, xlsx, parquet, json)
Card --draws--> Version (fixed) or Dataset (live)      Share --orders--> Cards
Operation --produces--> Version | Check             Problem: any failure or refusal
Key: who is calling; owner of Cards, Shares, Keys      Skill: guidance text for agents
```

| #   | Concept         | Definition                                                                                                                              | Old names                                                                                  |
| --- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 1   | Interpretation  | What DFO understood from a question or parsed parts: parts, outcomes, the stated scope, datasets named. Immutable once complete.        | resolution, answer, resolve response, stated scope                                         |
| 2   | Part            | One measure asked within an interpretation, with an outcome: `definite`, `candidates`, `no_data`, `unsupported`                         | part (unchanged)                                                                           |
| 3   | Dataset         | A definition with a permanent computed id `ds_`. Kind `query` (what was asked of the graph) or `derived` (a recipe over other datasets) | spec, definition, spec*id, op-spec, `ops*`, recipe, frame (derived)                        |
| 4   | Version         | One immutable materialisation of a dataset, `cv_` hash of the frame bytes, with summary, sentence, citation, licence and data links     | content version, manifest, snapshot, head, `ocv_`, frame, rendering, artefact, export, pin |
| 5   | Operation       | A unit of long work with state, progress, a result link and a problem on failure                                                        | operation, pending, refresh, early mint                                                    |
| 6   | Problem         | An RFC 9457 document with `code` and `retry.mode`, in HTTP errors, operations and parts                                                 | refusal, no_data reason, warning (when fatal), unsupported                                 |
| 7   | Node            | Any graph entity: place, organisation, variable, source, code, class, property                                                          | dcid, ref, entity, StatVar, indicator, variable, provenance, source, schema term           |
| 8   | Release         | One published build of reference data with its catalogue, variable list and model                                                       | graph release, generation, origin catalogue build, search catalogue                        |
| 9   | Check           | A report on candidate variable definitions tested against a release's model                                                             | schema check, findings                                                                     |
| 10  | Card            | A chart, table or key number drawn from data, with revisions                                                                            | component, intent, envelope, draft                                                         |
| 11  | Share           | An ordered, published set of cards, `live` or `fixed`                                                                                   | share, slot, snapshot share                                                                |
| 12  | Skill           | A guidance document for agents, with files                                                                                              | skill (unchanged)                                                                          |
| 13  | Key             | A caller credential and the account that owns resources                                                                                 | API key, principal, caller, write token                                                    |
| 14  | Field selection | `view` (`brief`, `full`) and `fields` on every read                                                                                     | digest, frame view, `response_options`                                                     |

Words dropped from the wire: mint, door, head, tier, pin, ledger, rendering name, replay key, move facts, capability version, schema version, catalogue release.

## 3. Route table

Host `api.developmentfinance.org`. 46 routes. Cache classes are defined in section 5.

| #   | Method | Path                                        | Purpose                                                                                     | Cache                        | Sync or async                |
| --- | ------ | ------------------------------------------- | ------------------------------------------------------------------------------------------- | ---------------------------- | ---------------------------- |
| 1   | GET    | `/v2`                                       | Service document: links, limits, tiers, formats, card types                                 | public 300 s, ETag           | sync                         |
| 2   | GET    | `/v2/openapi.json`                          | The contract, including the SSE event schema                                                | public 300 s, ETag           | sync                         |
| 3   | GET    | `/codes/{code}`                             | Problem type documentation (unversioned, permanent)                                         | immutable                    | sync                         |
| 4   | POST   | `/v2/interpretations`                       | Interpret a question, parsed parts or a scope text; JSON or SSE                             | no-store                     | sync, `202` past wait        |
| 5   | GET    | `/v2/interpretations/{id}`                  | Read; SSE replay while running                                                              | immutable when complete      | sync                         |
| 6   | POST   | `/v2/datasets`                              | Create a definition: from identity, by merge patch on a base, or a derivation               | no-store                     | sync                         |
| 7   | GET    | `/v2/datasets/{id}`                         | Definition, sentence, departures, resolution under the current release, latest version link | release-scoped               | sync                         |
| 8   | GET    | `/v2/datasets/{id}/options`                 | Choices for one role or facet, with coverage (`?role=`)                                     | release-scoped               | sync                         |
| 9   | GET    | `/v2/datasets/{id}/members`                 | Variable members derived from the identity, paged                                           | release-scoped               | sync                         |
| 10  | POST   | `/v2/datasets/{id}/versions`                | Get the newest version, building it if needed                                               | no-store                     | sync within wait, else `202` |
| 11  | GET    | `/v2/datasets/{id}/versions`                | Versions, newest first, `?after=cv_`                                                        | 60 s, ETag                   | sync                         |
| 12  | GET    | `/v2/datasets/{id}/versions/{version}`      | One version; `latest` alias with `?as_of=`                                                  | immutable (alias 60 s)       | sync                         |
| 13  | PATCH  | `/v2/datasets/{id}/versions/{version}`      | Withdraw (operator scope only)                                                              | no-store                     | sync                         |
| 14  | GET    | `/v2/datasets/{id}/versions/{version}/data` | Rows as csv, xlsx, parquet, json (paged) or bundle; `layout`, `columns`                     | immutable                    | sync                         |
| 15  | GET    | `/v2/operations/{id}`                       | State, progress, result link, problem; long poll with `Prefer: wait`                        | no-store                     | sync                         |
| 16  | PATCH  | `/v2/operations/{id}`                       | Cancel (`{"state": "cancelled"}`)                                                           | no-store                     | sync                         |
| 17  | GET    | `/v2/nodes`                                 | Batch get (`id=`, up to 50), name lookup (`name=`, up to 25), list by `kind`, search `q=`   | release-scoped               | sync                         |
| 18  | GET    | `/v2/nodes/{id}`                            | Describe a node; `view=full` adds source documentation, `view=model` the model neighbours   | release-scoped               | sync                         |
| 19  | GET    | `/v2/nodes/{id}/members`                    | Members by `relation`, paged                                                                | release-scoped               | sync                         |
| 20  | GET    | `/v2/nodes/{id}/coverage`                   | Places and years a variable holds (`?place=`)                                               | release-scoped               | sync                         |
| 21  | GET    | `/v2/releases/{release}`                    | Release document; `current` alias                                                           | immutable (alias 60 s)       | sync                         |
| 22  | GET    | `/v2/releases/{release}/catalogue`          | Counts by source, indicator and place; example questions                                    | immutable                    | sync                         |
| 23  | GET    | `/v2/releases/{release}/variables`          | Full variable list (parquet, csv, json paged)                                               | immutable                    | sync                         |
| 24  | GET    | `/v2/releases/{release}/model`              | Model: terms and usage, `?origin=`, `?part=`                                                | immutable                    | sync                         |
| 25  | POST   | `/v2/releases/{release}/checks`             | Check up to 2,000 candidate definitions; more becomes an operation                          | no-store                     | sync, `202` past 2,000 rows  |
| 26  | GET    | `/v2/releases/{release}/checks/{id}`        | Read a check report                                                                         | immutable                    | sync                         |
| 27  | POST   | `/v2/cards`                                 | Create a card from data (`Idempotency-Key`)                                                 | no-store                     | sync                         |
| 28  | GET    | `/v2/cards`                                 | List one's cards (`owner=me`, `dataset=`, `source=`, `updated_after=`)                      | private                      | sync                         |
| 29  | GET    | `/v2/cards/{id}`                            | Latest revision drawn on its data; `?as_of=`                                                | 60 s, ETag                   | sync                         |
| 30  | PATCH  | `/v2/cards/{id}`                            | Revise; `If-Match` required                                                                 | no-store                     | sync                         |
| 31  | DELETE | `/v2/cards/{id}`                            | Withdraw                                                                                    | no-store                     | sync                         |
| 32  | GET    | `/v2/cards/{id}/revisions`                  | Revision history, paged                                                                     | 60 s, ETag                   | sync                         |
| 33  | GET    | `/v2/cards/{id}/revisions/{n}`              | One revision; `?version=` redraws on another version                                        | immutable                    | sync                         |
| 34  | GET    | `/v2/cards/{id}/revisions/{n}/data`         | The rows behind every value shown                                                           | immutable                    | sync                         |
| 35  | POST   | `/v2/shares`                                | Publish cards, `live` or `fixed` (`Idempotency-Key`)                                        | no-store                     | sync                         |
| 36  | GET    | `/v2/shares`                                | List one's shares                                                                           | private                      | sync                         |
| 37  | GET    | `/v2/shares/{id}`                           | Read; `embed=cards` draws every card in one response; `?as_of=`                             | fixed: immutable; live: 60 s | sync                         |
| 38  | PATCH  | `/v2/shares/{id}`                           | Replace cards or switch to `fixed`; `If-Match` required                                     | no-store                     | sync                         |
| 39  | DELETE | `/v2/shares/{id}`                           | Withdraw                                                                                    | no-store                     | sync                         |
| 40  | GET    | `/v2/skills`                                | List; `?interpretation=` matches skills to an answer                                        | 300 s                        | sync                         |
| 41  | GET    | `/v2/skills/{id}`                           | One skill, paged by `page_token`                                                            | release-scoped               | sync                         |
| 42  | GET    | `/v2/skills/{id}/files/{path}`              | One reference file                                                                          | release-scoped               | sync                         |
| 43  | POST   | `/v2/keys`                                  | Create an API key for the signed-in account                                                 | no-store                     | sync                         |
| 44  | GET    | `/v2/keys`                                  | List one's keys                                                                             | private                      | sync                         |
| 45  | GET    | `/v2/keys/{id}`                             | Key with limits and today's use                                                             | private                      | sync                         |
| 46  | DELETE | `/v2/keys/{id}`                             | Revoke                                                                                      | no-store                     | sync                         |

Not in the public contract: `GET /livez`, `GET /readyz` (operator probes) and `POST /internal/tasks/{operation}` (Cloud Tasks target, OIDC only).

MCP tools (served at `/mcp` by the adapter in section 8):

| Tool          | Routes, in order                                                                                             | API calls          |
| ------------- | ------------------------------------------------------------------------------------------------------------ | ------------------ |
| `search`      | `POST /v2/interpretations?view=brief`                                                                        | 1                  |
| `get_data`    | `POST /v2/datasets/{id}/versions?view=brief` with `Prefer: wait=40`; with an edit, `POST /v2/datasets` first | 1 (2 with an edit) |
| `run_steps`   | `POST /v2/datasets` (derive), then `POST .../versions?view=brief`                                            | 2 per plan         |
| `chart`       | `POST /v2/cards`, or `PATCH /v2/cards/{id}` with `If-Match`                                                  | 1                  |
| `export_data` | `GET /v2/datasets/{id}/versions/{v}?fields=data` (returns the link)                                          | 1                  |
| `describe`    | one of `GET /v2/nodes/{id}`, `/v2/datasets/{id}`, `.../versions/{v}`, `/codes/{code}`, `/v2/operations/{id}` | 1                  |
| `get_skill`   | `GET /v2/skills/{id}` or `.../files/{path}`                                                                  | 1                  |

## 4. Journeys

Round trips count client requests to the API. Every exchange is trimmed. Times are client-side unless marked.

### (a) Ask a question, streamed and buffered

```http
POST /v2/interpretations HTTP/1.1
Accept: text/event-stream
Authorization: Bearer eyJhbGciOi...   (website session JWT; optional)
Content-Type: application/json

{"question": "aid from Germany to Kenya since 2015"}
```

```http
HTTP/1.1 201 Created
Location: /v2/interpretations/int_4c1e9a0b77d2
Content-Type: text/event-stream
Cache-Control: no-store

id: 1
event: created
data: {"id": "int_4c1e9a0b77d2", "state": "running"}

id: 2
event: progress
data: {"stage": "understood", "parts": [{"text": "aid", "parties": {"provider": "Germany", "recipient": "Kenya"}, "years": "2015 to now"}]}

id: 3
event: progress
data: {"stage": "part", "index": 0, "outcome": "definite", "dataset": {"id": "ds_9f3c...", "sentence": "Official development assistance ..."}}

id: 4
event: result
data: { ...exactly the body of GET /v2/interpretations/int_4c1e9a0b77d2... }
```

`result` is the last event and equals the `GET` body byte for byte (Q-17). Earlier events are advisory and never patch the result. A dropped connection resumes with `GET /v2/interpretations/{id}` and `Last-Event-ID: 2`, on any instance, because progress events sit in a Redis stream for ten minutes. Options coverage and previews do not trail the stream: they are separate cacheable reads (route 8 and `embed=latest_version`).

Buffered, as the SDK calls it: the same `POST` with `Prefer: wait=15` and `Accept: application/json` returns `201` with the full body. If the interpretation is still running at 15 s, it returns `202` with `Location` and `Retry-After: 2`, and a `GET` with `Prefer: wait=30` collects it.

Client code:

```python
r = http.post("/v2/interpretations", json={"question": q}, headers={"Prefer": "wait=15"})
interp = r.json() if r.status_code == 201 else http.get(r.headers["Location"], headers={"Prefer": "wait=30"}).json()
```

Round trips: 1. Latency against Q-01 and A18 section 5:

| Milestone                           | Target p50 / p95 | Expected                                                     | Mechanism                                                                                                                                                         |
| ----------------------------------- | ---------------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| First event (`created`)             | 0.3 / 0.5 s      | 0.1 to 0.25 s [E]                                            | Sent after validation and one Redis lookup, before any model call (fixes C7)                                                                                      |
| Interpretation shown (`understood`) | 1.3 / 2.5 s      | 1.0 to 1.4 s at p50 [M extract step, A18 section 1]          | Unchanged extraction; O3 and O6 cut what follows it                                                                                                               |
| First definite part                 | 3 / 6 s          | about 3 s p50 [E floor]; p95 needs O1                        | O1 bounds every graph read at 2 to 3 s with a hedge at 0.5 s; O3 overlaps the quantity read                                                                       |
| Complete                            | 4 / 10 s         | p50 about 3.2 s [E]; p95 within 10 s once O1 and O4 land [E] | Hard deadline lowered from 45 s to 15 s only after the eval gate shows no regression                                                                              |
| Repeat wording                      | 0.2 / 0.5 s      | 0.05 to 0.2 s [E]                                            | Shared Redis store keyed on normalised question, `as_of` for relative dates and engine release; permalinks are `GET` on an immutable URL and come from Cloudflare |

The first-definite and complete p95 targets are not met by the contract alone; they depend on O1 and O4 inside the engine. Stating this plainly: the resource model removes trailing patches and repeats, not model latency.

### (b) Refine an interpretation

Choosing among candidates costs nothing: every candidate in a `candidates` part is already a persisted Dataset with its own id and sentence, so the client takes `parts[0].candidates[1].id` and goes on.

Changing one part (place, unit, years) is a merge patch over the base definition. No model call (I-13).

```http
POST /v2/datasets HTTP/1.1
Content-Type: application/json

{"base": "ds_9f3c2a71e0b84d55a1c0f2e6b7d91a40",
 "patch": {"parties": {"recipient": ["country/NGA"]}, "unit": {"currency": "EUR", "prices": "constant", "base_year": 2022}}}
```

```http
HTTP/1.1 201 Created
Location: /v2/datasets/ds_0b77e4c5d1f94a2a8e3b6c9d0f1a2b3c

{"id": "ds_0b77e4c5...", "kind": "query", "based_on": "ds_9f3c2a71...",
 "sentence": "Official development assistance from Germany to Nigeria, 2015 to 2024, gross disbursements in constant 2022 euros, OECD DAC2a.",
 "assumptions": [], "departures": []}
```

`patch` is an RFC 7396 merge patch: an array replaces the old one whole, `null` clears a binding. The new id is computed on the server and echoed (fixes A10 C3, C4). A second identical request returns `200` with the same id. An impossible change is `422` with `retry.mode: choose` and alternatives drawn from route 8. Pickers read options with `GET /v2/datasets/{id}/options?role=recipient`, which is cacheable per release.

Round trips: 0 for a choice, 1 for an edit. Latency: p50 0.6 s, p95 2 s target; today's engine time for an edit is 0.65 s p50, 2.0 s p90 [M, A15]. Mechanism: graph and SDMX reads of the edited scope only, with O1 bounding the tail (today p99 8.6 s).

### (c) A small table in one step

```http
POST /v2/datasets/ds_0b77e4c5.../versions HTTP/1.1
Accept: application/vnd.apache.parquet
Prefer: wait=15
Authorization: Bearer dfo_live_3Hq...
```

Built version found fresh:

```http
HTTP/1.1 200 OK
Content-Type: application/vnd.apache.parquet
Content-Location: /v2/datasets/ds_0b77.../versions/cv_8e21.../data?format=parquet&rv=3
Repr-Digest: sha-256=:Z2v...=:
Link: </v2/datasets/ds_0b77.../versions/cv_8e21...>; rel="describedby"
```

New version built inside the wait: `201 Created` with `Location: /v2/datasets/ds_0b77.../versions/cv_8e21...` and the same body. The Parquet footer carries the sentence, citation, licence, units and the reproducing request; the CSV carries them in `bundle` form. The table has one stacked layout and a fixed column order (fixes A10 C17).

```python
r = http.post(f"/v2/datasets/{ds}/versions", headers={"Accept": PARQUET, "Prefer": "wait=15"})
if r.status_code == 202:
    r = follow_operation(r)          # section 4(d), one helper in the SDK
df = pq.read_table(io.BytesIO(r.content)).to_pandas()
```

Round trips: 1 (Q-02). Latency:

| Case                           | Target               | Expected                                                                             | Mechanism                                                                                                                         |
| ------------------------------ | -------------------- | ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| Fresh version, agent           | p50 0.6 s, p95 1.5 s | 0.1 to 0.3 s server [E]                                                              | One Postgres read of dataset, latest version and stored summary; head freshness kept by the scheduler, not checked in the request |
| Fresh version, browser bytes   | 0.3 s first byte     | 0.05 to 0.15 s from Cloudflare [E]                                                   | Immutable data URL, edge hit                                                                                                      |
| First build under 100,000 rows | p50 5 s, p95 15 s    | 7.2 s for 10 members, 15.1 s for 44 today [M, A18 2c]; 4 to 6 s p50 after O7, O8 [E] | Build service with 2 vCPU, `pyarrow` CSV parse, head looked up before members (O7)                                                |

The first-build p50 of 5 s is not reached by the contract; it needs O7 and O8 and a smaller median member count. Studio's early builds keep using `Prefer: respond-async` with `priority=background` (F-60), so most agent reads land on a fresh version.

### (d) A large table

```http
POST /v2/datasets/ds_77aa.../versions HTTP/1.1
Prefer: respond-async
```

```http
HTTP/1.1 202 Accepted
Location: /v2/operations/op_2f9c61d0
Retry-After: 5

{"id": "op_2f9c61d0", "state": "running", "target": "/v2/datasets/ds_77aa.../versions",
 "progress": {"rows": 0, "rows_estimate": 1840000}}
```

```http
GET /v2/operations/op_2f9c61d0 HTTP/1.1
Prefer: wait=60
```

```http
HTTP/1.1 200 OK

{"id": "op_2f9c61d0", "state": "succeeded", "progress": {"rows": 1838114, "rows_estimate": 1840000},
 "result": {"href": "/v2/datasets/ds_77aa.../versions/cv_c0d4..."}}
```

Then `GET .../versions/cv_c0d4.../data?format=parquet&rv=3` from Cloudflare. Cancel: `PATCH /v2/operations/op_2f9c61d0` with `{"state": "cancelled"}` returns `200` and the build stops at its next checkpoint (F-14). An identical `POST` while it runs returns `202` with the same `Location` (joins, single flight on dataset id and release). A failed build reads `"state": "failed", "problem": {...}` with the same problem the synchronous call would have returned (fixes A4 4.2). Q-03's six properties: progress, restart (lease and fencing kept, G-07), cancel, join, failure shape, one protocol: all yes.

Round trips: 1 + ceil(build seconds / 60) + 1. Completion is seen within about 0.1 s [E] of the worker's commit, because the long poll waits on a Redis notification instead of a sleep; today the poll interval adds up to 25% of elapsed time, at most 8 s [V, A18 C12]. Target "build + 1 s" p50 is met by mechanism.

### (e) An agent fetches a series and states its latest value

```http
POST /v2/interpretations?view=brief HTTP/1.1
Prefer: wait=40
{"parts": [{"measure": "external debt service", "parties": {"debtor": "Kenya"}, "window": "latest"}]}
```

`201` with a definite part naming `ds_31e0...` (about 600 characters).

```http
POST /v2/datasets/ds_31e0.../versions?view=brief HTTP/1.1
Prefer: wait=40
```

```http
HTTP/1.1 200 OK

{"id": "cv_7d2e...", "dataset": "ds_31e0...",
 "sentence": "External debt service paid by Kenya, 2023, in current US dollars, World Bank IDS.",
 "summary": {"rows": 1, "series": [{"label": "Kenya", "unit": "US dollars, current prices",
   "latest": {"period": "2023", "value": 5216000000}}], "held_back": ["2024 (projected)"]},
 "cite": "World Bank, International Debt Statistics, via DFO, version cv_7d2e..., retrieved 2026-12-12."}
```

Round trips: 2 (Q-15 target 2), or 1 when the interpretation is asked with `embed=latest_version` and a fresh version is already stored (no build happens inside an interpretation). Default response 2,000 characters or fewer. Latency: interpretation as (a), parsed door p50 1.7 s today [M, A18 2e]; version read 0.1 to 0.3 s [E]. Data text in `summary` is marked `x-dfo-text: data` in the schema and bounded, so the MCP adapter can quote it safely (F-59).

### (f) Run an analysis step over data

```http
POST /v2/datasets HTTP/1.1
Content-Type: application/json

{"derive": {"steps": {
   "share": {"op": "share_of", "input": "ds_9f3c...", "of": "provider", "within": "ds_dac_total..."},
   "top":   {"op": "rank", "input": "share", "by": "value", "top": 10}},
 "output": "top", "inputs_follow": "latest"}}
```

```http
HTTP/1.1 201 Created
Location: /v2/datasets/ds_d4e5...

{"id": "ds_d4e5...", "kind": "derived", "sentence": "Top 10 recipients of German ODA by share of ...", "steps": [...]}
```

A refusal is decided here, before any data moves: `422` `rollup_not_summable` with `pointer: /derive/steps/share` and `retry.mode: fix`. Then `POST /v2/datasets/ds_d4e5.../versions` returns the version, with each step and the input versions it read recorded on the version's trace (F-39). `inputs_follow: "latest"` means a later `POST .../versions` recomputes on newer inputs (F-29); naming input versions instead fixes them for good. Rolling periods are written as `{"window": {"last": 3, "anchor": "latest"}}` and the resolved period is recorded on the version, so the anchor route and the client's engine import go (A11 section 6).

Round trips: 2 per plan, whatever the number of steps (today 2 to 3 per step plus polls). Latency: definition create 0.05 to 0.2 s [E]; version 0.14 to 0.95 s, measured for today's derived reads [M, A18 2d].

### (g) Create and read a card; open a share

```http
POST /v2/cards HTTP/1.1
Authorization: Bearer eyJ... (subject mcp-session:8f21)
Idempotency-Key: 6b0c3c2e-1f6d-4c1e-9d8a-3b7e1a2f4c5d

{"type": "line_chart", "data": {"dataset": "ds_9f3c...", "version": "latest"},
 "select": {"recipient": ["country/KEN"]}, "title": "German aid to Kenya"}
```

```http
HTTP/1.1 201 Created
Location: /v2/cards/crd_01JF8Q3T9V4K2M
ETag: "r1"

{"id": "crd_01JF8Q3T9V4K2M", "revision": 1, "owner": "acct_mcp-session:8f21", "drawn_on": "cv_51ab...", "payload": {...}}
```

Revise from a stale copy:

```http
PATCH /v2/cards/crd_01JF8Q3T9V4K2M HTTP/1.1
If-Match: "r1"
Content-Type: application/merge-patch+json

{"title": "German ODA to Kenya, 2015 to 2024"}
```

`200` with `ETag: "r2"`, or `412 Precondition Failed` (`code: edit_conflict`, `retry.mode: fix`, `links.current`) if someone else wrote r2 first; a `PATCH` without `If-Match` is `428` (Q-13, F-43). Opening a share page:

```http
GET /v2/shares/Hk3pQ9xZ?embed=cards HTTP/1.1
```

`200`, `Cache-Control: public, max-age=60, stale-while-revalidate=600`, `ETag` over share revision, card revisions and versions drawn. One cacheable read replaces 1 + 2 per card today (A12 4.4). A `fixed` share answers `immutable`. "What did this share show on 1 March" is `?as_of=2027-03-01`, computed from immutable records (card revision current then, latest version then); no read records anything (fixes the slot read's writes, A4 4.3). Round trips: 1 to create, 1 to open. Latency: create 0.2 to 0.5 s [E: frame load plus validation, today's assembler]; open p50 under 0.1 s at the edge [E].

### (h) Cite a result a year later

```http
GET /v2/datasets/ds_9f3c.../versions/cv_51ab... HTTP/1.1
```

`200`, `Cache-Control: public, max-age=31536000, immutable`, the same sentence, citation and data links, and the data URL returns the same bytes because every canonical frame is kept and rendering is versioned by `rv`. A citation made today under `spec_` ids still works:

```http
GET /v2/datasets/spec_5e0c7a... HTTP/1.1

HTTP/1.1 301 Moved Permanently
Location: /v2/datasets/ds_9f3c...
Link: </codes/identity_version_2>; rel="describedby"
```

A withdrawn version answers `410 Gone` with `code: version_withdrawn`, the reason, and `Link: </v2/datasets/ds_9f3c.../versions/cv_9a01...>; rel="successor-version"` (F-27). "Has it changed?" is `GET .../versions?after=cv_51ab...` (one read, N-04). Round trips: 1. Latency: edge hit [E 0.05 s].

### (i) Failures the caller can act on

Refusal inside an answer (`201`, the interpretation exists and says no):

```json
{
  "outcome": "no_data",
  "problem": {
    "type": "https://api.developmentfinance.org/codes/entity_ambiguous",
    "code": "entity_ambiguous",
    "detail": "\"Congo\" names two countries.",
    "retry": { "mode": "choose" },
    "alternatives": [
      { "node": "country/COG", "label": "Republic of the Congo" },
      { "node": "country/COD", "label": "Democratic Republic of the Congo" }
    ],
    "links": {
      "next": [
        {
          "method": "POST",
          "href": "/v2/datasets",
          "body": {
            "base": "ds_...",
            "patch": { "parties": { "recipient": ["country/COG"] } }
          }
        }
      ]
    }
  }
}
```

Overload, the same everywhere:

```http
HTTP/1.1 503 Service Unavailable
Retry-After: 4
Content-Type: application/problem+json

{"type": ".../codes/capacity_exhausted", "code": "capacity_exhausted", "status": 503,
 "retry": {"mode": "retry", "after": 4}, "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736"}
```

Rate limit: `429`, `Retry-After`, `RateLimit-Policy` and `RateLimit` headers, `code: rate_limited`, `retry.mode: retry`. Upstream down: if Gemini fails, `POST /v2/interpretations` answers `503 interpreter_unavailable` (`retry`, 30 s) while dataset, version, card and node reads carry on. If Data Commons fails during a build, the operation fails with `upstream_unavailable` (`retry`, 60 s) and `GET .../versions/latest` still serves the last version with `"freshness": {"stale": true, "checked_at": ...}`. A release build in progress never blocks a read: the previous release serves (Q-16). Every failure carries code, mode and, for `retry`, a time (Q-08). Client code needs no table: `if p.retry.mode == "retry": sleep(p.retry.after)`.

## 5. Cross-cutting conventions

**Resource naming.** Plural nouns, `snake_case` fields, ids in the path. Collections take `POST` (create) and `GET` (list); items take `GET`, `PATCH` (merge patch, RFC 7396) and `DELETE`. No custom verbs. A lifecycle change is a `PATCH` of `state`. Each resource has `id`, `state` where it has a lifecycle, `created_at`, `links`.

**Lifecycles.** Interpretation: `running`, `complete`, `failed`. Dataset: `active` (never deleted; an id resolves for ever, F-28). Version: `building`, `available`, `withdrawn`. Operation: `queued`, `running`, `succeeded`, `failed`, `cancelled`. Card and Share: `active`, `withdrawn`. Key: `active`, `revoked`.

**Identifiers and stability.** `ds_` plus 32 hex of SHA-256 over the RFC 8785 form of the identity projection, `identity_version` 2, computable by anyone (I-01, test vectors published in the repo). `cv_` plus 32 hex of the frame bytes (I-15, unchanged). `int_` is a hash of the normalised request, the `as_of` date when the question has a relative date, and the engine release, so the same question under the same engine is one resource. `op_`, `crd_`, `shr_` (8 characters, as today), `key_` are random. Releases are `rel_` plus the build date and sequence. Old `spec_` ids redirect with `301` for ever.

**Errors.** RFC 9457 with absolute `type` (`https://api.developmentfinance.org/codes/{code}`), `code`, `status`, `detail`, `pointer`, `alternatives`, `retry {mode, after}`, `links.next`, `trace_id`. One permanent registry, addition only (G-02). Modes: `retry` (same request later), `fix` (change the request), `choose` (pick an alternative), `stop`. Statuses: 400 malformed, 401, 403, 404, 409 identity conflict, 410 withdrawn or sunset, 412, 413, 415, 422 semantic refusal, 428, 429, 500, 502, 503, 504. The OpenAPI lists every code a route can return. A refusal that is a correct answer to a question (no data, unsupported, declined) is a `201` interpretation whose part carries a problem object; a refusal of a request (bad body, impossible edit, unsummable step) is a 4xx. Same document shape in both places.

**Versioning and deprecation.** Major in the path (`/v2`); inside it, only additions, and clients must ignore unknown fields and enum members (stated in the contract). A field or route due to go gets `deprecated: true` in OpenAPI, `Deprecation` (RFC 9745) and `Sunset` (RFC 8594) headers with `Link: rel="deprecation"` at least six months before removal (Q-06). oasdiff `breaking` against the last release is a required check. Stored formats keep their own version field (frame grammar, recipe form) and readers accept old forms (A16 lesson 3). `schema_version` and `capability_version` leave the wire.

**Pagination.** `page_size` (default 50, maximum 500), opaque `page_token` bound to the query, `next_page_token` in the body and `Link: rel="next"`. Every list uses it, including members, versions, revisions and skill pages.

**Field selection and embedding.** `view=brief|full` on every read (brief default for MCP, full for HTTP), `fields=` for sparse selection, `embed=` one level deep where a second call is the common case: `latest_version` on interpretations and datasets, `cards` on shares, `definition` on versions. Embedding never triggers work: it includes a resource that exists or a link to it.

**Caching and validators.** Classes, enforced by a CI test of every route:

| Class                       | Cache-Control                                       | Validator                                          | Purge                                             |
| --------------------------- | --------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------- |
| immutable                   | `public, max-age=31536000, immutable`               | strong `ETag`, `Repr-Digest` on data               | `Cache-Tag: cv_..., ds_...`, purged on withdrawal |
| release-scoped              | `public, max-age=300, stale-while-revalidate=86400` | `ETag` = release id plus resource hash             | new release changes the ETag                      |
| alias (`latest`, `current`) | `public, max-age=60, stale-while-revalidate=600`    | `ETag`; `Content-Location` names the canonical URL | none needed                                       |
| private                     | `private, no-cache`                                 | `ETag`                                             | n/a                                               |
| no-store                    | `no-store`                                          | none                                               | n/a                                               |

Cloudflare's cache rule widens from dataset paths to every `public` response on the API host, including requests with `Authorization`, which RFC 9111 allows for `public` responses. Responses that depend on the caller are `private`. Trace ids are not sent on `public` responses; the edge's Logpush (extended to the API host) counts and traces hits.

**Long-running work.** One Operation resource. `Prefer: wait=N` (RFC 7240; N up to 60) on every `POST` that may run long and on `GET /v2/operations/{id}`; `Prefer: respond-async` to return at once. `202` always carries `Location` and `Retry-After`. Operations are kept 30 days, then `410`. A done operation always links to a servable result (I-22).

**Idempotency.** Content-addressed creates are idempotent by construction: interpretations, datasets, versions (single flight per dataset and release) and checks return the existing resource with `200`. Owned creates (cards, shares, keys) take an `Idempotency-Key` header: the request fingerprint (RFC 8785, G-13) is stored for 24 hours, a repeat replays the first answer, a different body under the same key is `422 idempotency_key_reused`. The header follows the IETF draft's syntax, but its behaviour is defined in our contract, since the draft's status is unverified.

**Streaming.** SSE only on `POST /v2/interpretations` and its `GET`, selected by `Accept`. Four event types: `created`, `progress`, `result`, `error`; `id` on each, `Last-Event-ID` replay for ten minutes, a comment every 15 s. Described in OpenAPI 3.1 with an `x-dfo-events` schema (OpenAPI 3.2 `itemSchema` adopted when its status is confirmed). A CI test asserts that `result` equals the buffered body for the whole eval corpus.

**Rate limits and overload.** One limiter in the API, token buckets in Redis per key or per anonymous IP digest (HMAC, G-14), tiers `anonymous`, `key`, `first_party`, published in `GET /v2`. Costly routes (interpretations, version builds, checks) also draw from a per-caller concurrency share. Daily allowances for cards and shares stay (I-63) and are charged to the account. `429` and `503` always carry `Retry-After` (Q-09). `RateLimit` headers follow one pinned draft revision and are informational. Background work (`priority=background`) is admitted only with spare build capacity. The Cloudflare per-IP limit stays as a coarse flood guard set above the API's own tiers.

**Authentication and keys.** One model: `Authorization: Bearer <token>`, where the token is an API key (`dfo_live_...`, verified against the API's own table, hashed) or a JWT from a trusted issuer (the website for signed-in and guest visitors; the `ai` harness for MCP sessions), verified locally against the issuer's JWKS. Both resolve to an account and a tier. Reads and computation need no token. Creating cards, shares and keys needs one, and the account becomes the owner. Scopes: `read`, `write`, `operator`. Shared-secret principals, `x-dfo-caller`, write tokens and Cloud Run IAM as the outer boundary go.

**Observability headers.** W3C `traceparent` accepted and propagated to the worker, Gemini and Data Commons calls; `DFO-Trace-Id` on every non-public response and in every problem; `Server-Timing` with `total`, `db`, `llm`, `dc`, `cache` phases; `DFO-Release` naming the reference release that served the response.

## 6. Disposition of today's routes and clauses

Of today's 87 operations: kept 10, replaced 18, merged 46, moved to operator probes or jobs 6, dropped 7.

| Today (row numbers from `01-current-system.md`)            | Disposition | Where in v2                                                                                                   |
| ---------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------- |
| 1 `POST search/resolve`                                    | replaced    | `POST /v2/interpretations`                                                                                    |
| 2 `POST search/options`                                    | merged      | `GET /v2/datasets/{id}/options`                                                                               |
| 3 `POST search/stated-scope`                               | merged      | `POST /v2/interpretations` with `{"scope_only": true}`; result in `stated_scope`                              |
| 5, 9, 43 `json-schema`                                     | merged      | `/v2/openapi.json`                                                                                            |
| 6, 10, 42, 63, 72 `capabilities`, `presentation/release`   | merged      | `GET /v2` and OpenAPI                                                                                         |
| 7 `GET search/catalogue`                                   | replaced    | `GET /v2/releases/{r}/catalogue`                                                                              |
| 11 `GET operations/{id}`                                   | replaced    | `GET /v2/operations/{id}`                                                                                     |
| 12 `POST register`                                         | merged      | datasets persist on interpretation create and `POST /v2/datasets`                                             |
| 13 `POST datasets` (mint)                                  | replaced    | `POST /v2/datasets/{id}/versions`                                                                             |
| 14 `GET heads`                                             | merged      | `GET .../versions/latest`                                                                                     |
| 15 `GET datasets/{id}`                                     | replaced    | `GET /v2/datasets/{id}` (pure) plus `POST .../versions`                                                       |
| 16, 17 `{id}/options`                                      | merged      | output formats in the version and `GET /v2`                                                                   |
| 18 `POST {id}/members`                                     | replaced    | `GET /v2/datasets/{id}/members`                                                                               |
| 19 `POST frames/refresh`                                   | replaced    | `GET .../versions/latest` and `POST .../versions`                                                             |
| 20 `POST analysis`                                         | replaced    | `POST /v2/datasets` (derive) plus `POST .../versions`                                                         |
| 22 to 24 `derived/...`                                     | merged      | derived datasets use the version and data routes                                                              |
| 26 `GET .../recipe`                                        | merged      | a derived dataset's definition is its recipe                                                                  |
| 28 `GET {id}/versions`                                     | kept        | route 11                                                                                                      |
| 30 `GET {id}/{cv}`                                         | kept        | route 12                                                                                                      |
| 31 to 33 `definition`, `description`, `description/values` | merged      | route 12 (`view=full`, `embed=definition`, `dimensions`)                                                      |
| 34 `files/{digest}`                                        | replaced    | route 14                                                                                                      |
| 35, 36 `file`, `observations`                              | merged      | route 14 (`format=json` pages rows)                                                                           |
| 39, 40 `exports`                                           | merged      | route 14 with `bundle=true`; every version is kept                                                            |
| 44 `POST graph/resolve`                                    | replaced    | `GET /v2/nodes?name=`                                                                                         |
| 45, 46 `documentation`, `sources`                          | merged      | `GET /v2/nodes?kind=source`, `GET /v2/nodes/{id}?view=full`                                                   |
| 47 to 52 schema documents                                  | merged      | `GET /v2/releases/{r}/model`                                                                                  |
| 53 `schema/node/{dcid}`                                    | merged      | `GET /v2/nodes/{id}?view=model`                                                                               |
| 54 `POST schema/check`                                     | replaced    | `POST /v2/releases/{r}/checks`                                                                                |
| 55 `schema/search`                                         | merged      | `GET /v2/nodes?q=&kind=class`                                                                                 |
| 56 `node/{dcid}/members`                                   | kept        | route 19                                                                                                      |
| 57 `roots`                                                 | merged      | `GET /v2/nodes?kind=...&root=true`                                                                            |
| 58, 59 `variables`, `variables/table`                      | merged      | `GET /v2/releases/{r}/variables`                                                                              |
| 60 `node/{dcid}`                                           | kept        | route 18                                                                                                      |
| 61 `POST nodes`                                            | replaced    | `GET /v2/nodes?id=`                                                                                           |
| 64 to 66 components                                        | replaced    | `/v2/cards` routes 27, 29, 30                                                                                 |
| 67 `revisions/{n}/data`                                    | kept        | route 34                                                                                                      |
| 68, 69 `render`, `render/data`                             | merged      | `GET /v2/cards/{id}` (live) and route 33 `?version=`                                                          |
| 70, 71 `presentation/frames`                               | merged      | route 12 (`dimensions`)                                                                                       |
| 73 to 75 shares create, read, replace                      | replaced    | routes 35, 37, 38                                                                                             |
| 76 `DELETE shares/{id}`                                    | kept        | route 39                                                                                                      |
| 77 `shares/{id}/snapshot`                                  | merged      | `PATCH /v2/shares/{id}` `{"mode": "fixed"}`                                                                   |
| 80 to 82 history, slots, slot data                         | merged      | `GET /v2/shares/{id}?embed=cards&as_of=`, route 34                                                            |
| 84 to 86 skills                                            | kept        | routes 40 to 42                                                                                               |
| 87 `/codes/{code}`                                         | kept        | route 3                                                                                                       |
| 4, 8, 41, 62, 83 `healthz`                                 | moved       | `/livez`, `/readyz` (operator, not public)                                                                    |
| 79 `share-sample`                                          | moved       | a scheduled replay job reads the store directly                                                               |
| 21 `analysis/anchor`                                       | dropped     | relative periods resolve inside a derivation; F-38 still met                                                  |
| 25 `PUT .../recipe`                                        | dropped     | recipes are created by derivation; F-29 met by route 10 on a derived dataset                                  |
| 27 `recipes/replays/{key}`                                 | dropped     | replay is `POST .../versions` on the derived dataset; F-29 met                                                |
| 29 `renderings/{cv}`                                       | dropped     | listed in `02-needs.md` section 7 as a consumer workaround; options that change rows are derivations with ids |
| 37 `POST .../pin`                                          | dropped     | every canonical frame is kept (decision D5); F-25 met by retention as a property                              |
| 38 `POST frames/publish`                                   | dropped     | no need, no non-test caller (`02-needs.md` section 7)                                                         |
| 78 `shares/{id}/import`                                    | dropped     | one-off migration, no need                                                                                    |

Other capabilities dropped: compositions (no need, `02-needs.md` section 7); parser-replay headers on resolve (an eval concern, moved to the eval harness, which calls the engine module directly); unemitted warning codes and constant capability fields (no need); the share `payload` of up to 10 MiB (website-owned conversation data moves to the website's database, which A12 15.3 places there; shares keep a 64 KiB `annotations` field); the `X-DFO-Mint-Admission` header (replaced by `priority=background`, F-60).

Conformance clauses (488, counted from A16 section 3): 201 domain clauses (S 102, D 87, P 12) carry over as tests against the domain modules, unchanged except those under the invariants changed in section 7. 242 wire clauses (S 133, D 82, P 27) stay in force on the `/api/v1` compatibility adapter until sunset and are replaced for `/v2` by contract tests generated from OpenAPI plus the fitness tests in section 8. 45 operational clauses (S 15, D 29, P 1) are rewritten under the single admission, deadline and retention policies; the 30-day working tier clauses are retired with D5. The per-code refusal tables (Search C112, Datasets C139, Presentation C13) become the problem registry with a declared `retry.mode` per code.

## 7. Invariants and essential complexity

| Family (`02-needs.md` section 4)  | Where it lives                                                                                       | Change                                                                                                                                                                                                                                                                                                                                       |
| --------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 Definition id                   | `datasets.identity` (pure, no I/O), vectors in `contract/vectors/`                                   | I-02 met by design: identity_version 2 hashes the slot keys of a frozen, versioned taxonomy, not ones derived from the graph at query time (fixes S-C73, #177). I-11 changed: a definition becomes durable when an interpretation or `POST /v2/datasets` names it, not at first build; the write still recomputes, verifies and fails closed |
| 2 Deterministic edits and replays | `datasets.edit` (merge patch, re-canonicalise, hash); `interpretation` replays                       | I-13 kept, now on the server only. I-14 kept. I-33 strengthened: the shared store returns the first agreed answer for a wording and engine release on every instance                                                                                                                                                                         |
| 3 Immutable versions              | `datasets.versions`, append-only table, no `UPDATE` grants on version rows                           | I-15, I-16, I-17, I-19, I-21, I-22 kept. I-18 and I-20 changed: every canonical frame is kept, so a pin is a no-op and retention is a stated property (`retention: "permanent"`). Rendered files are a cache and re-render to the same bytes for the same `rv`                                                                               |
| 4 Sentence and honest outcomes    | `interpretation.outcome` and `datasets.sentence`                                                     | Kept. The sentence moves onto the Dataset and Version, so it travels with the data (A10 C2)                                                                                                                                                                                                                                                  |
| 5 When a number may be stated     | `datasets.rules` (held-back years, latest period, absent rows, summable axes) called by every reader | Kept; one function per rule (G-05), import rule in CI forbids copies in `interpretation`                                                                                                                                                                                                                                                     |
| 6 Units and conversion            | `datasets.convert`                                                                                   | Kept unchanged (I-44 formula)                                                                                                                                                                                                                                                                                                                |
| 7 Facet election                  | `datasets.rules.elect`, the only caller of the ranking                                               | Kept; `interpretation` calls the same function through the facade (fixes P-06 for I-49 to I-55)                                                                                                                                                                                                                                              |
| 8 Provenance and citation         | `datasets.provenance`, written into the version and the Parquet footer                               | Kept; citation also in `view=brief`                                                                                                                                                                                                                                                                                                          |
| 9 Safe files and links            | `datasets.render`                                                                                    | I-60 kept. I-61 changed: the stable link now serves the bytes itself through the edge; no signed URL exists on the public path, so no bearer URL can leak                                                                                                                                                                                    |
| 10 Access and refusals            | `access` module (keys, JWT, limits, allowances); `platform.problems`                                 | I-62 changed: ownership by account replaces per-resource write tokens; read-by-id stays for cards and shares. I-63 kept, keyed on account or anonymous digest. I-64 kept and extended to every route                                                                                                                                         |
| 11 Cards trace to data            | `cards.assembler` (today's assembler, kept)                                                          | Kept: I-42, I-65 to I-67                                                                                                                                                                                                                                                                                                                     |

IW-01 (closed request schemas) is kept as a convention. IW-02 to IW-10 are retired with the old wire. IW-03 is changed in spirit and kept in effect: refusals that answer a question stay inside a successful response.

Essential complexity and its home: the cost estimate before fetch and the sync and async ceilings (`datasets.admission`, G-07); lease, fencing and attempts (`operations`, G-07); graph release gating (`reference.release`, G-06); the 45 s soft deadline and fail-open reads (`interpretation`, G-16); the two Gemini samples and their agreement gate (`interpretation`, kept, A18 section 4 advises against removing them); the eval gate and invariant grids (`tests/`, G-10).

## 8. Internal architecture

**Deployable units** (one image; settings from A17 and `infra/stacks/apis/main.tf`):

| Unit                          | Serves                                                                                             | Size and scaling                                                                                   | Running cost change                                                                                                |
| ----------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `api` Cloud Run service       | every public route, `/mcp`, SSE                                                                    | 2 vCPU, 4 GiB, concurrency 40, min 2, max 6, CPU always allocated, HTTP startup probe on `/readyz` | about +150 to +230 USD a month over today's min-1 request-based instance [E from list prices; verify with billing] |
| `build` Cloud Run service     | Cloud Tasks target: builds, derivations, renders, checks                                           | 2 vCPU, 6 GiB, concurrency 1, min 1 (prod already 1), max 8                                        | max instances 4 to 8; cost only under load                                                                         |
| Jobs                          | release build, origin and search catalogues, maintenance (head rechecks on a schedule), migrations | as today (A17 section 2)                                                                           | none                                                                                                               |
| Memorystore Redis, Basic 1 GB | interpretation store, progress streams, rate buckets, single-flight locks                          | private IP on the apis PSC network                                                                 | about 35 to 40 USD a month [E]; needs `servicenetworking` rights the applier lacks today (A17 section 8)           |
| Edge                          | `api.developmentfinance.org` on Cloudflare, ALB host rule, Cloud Armor                             | existing wildcard certificate, new serverless NEG                                                  | none expected; Cloudflare purge by tag on the current plan is unverified                                           |
| Cloud SQL, GCS                | as today; frames bucket loses its 30-day rule                                                      |                                                                                                    | frames storage grows; at an assumed 50 GB a year, about 1 USD a month per year of growth [A]                       |

The `api` service moves from IAM-only ingress to "internal and load balancer", with application authentication; Cloud Armor admits only traffic carrying Cloudflare's header (A17 section 1). Postgres budget: `api` 6 x 10 plus `build` 8 x 5 plus jobs 30 stays under prod's 300 (A17 section 3).

**Modules and the dependency rule.** One repository, one distribution. Modules: `platform` (HTTP, problems, caching, auth middleware, tracing, config), `access`, `interpretation`, `datasets` (identity, rules, admission, build, versions, render, derive), `operations`, `reference` (release, nodes, model, checks), `cards`, `skills`, `contract` (generated models and OpenAPI), `mcp` (adapter). Rule: HTTP routes call application services; services call domain modules and ports; domain modules import no FastAPI, Gemini, httpx or storage SDK. `interpretation` and `cards` call `datasets` only through `datasets.facade`; nothing imports `interpretation`; `reference` imports no other domain module. Enforced by import-linter contracts in CI, with a forbidden list for each domain module (Q-10).

**State and stores.** Postgres: `interpretation` (id, request hash, body, release), `dataset` (id, definition, based_on), `version` (append-only), `version_head` (latest per dataset, compare-and-set), `operation`, `card`, `card_revision`, `share`, `share_revision`, `account`, `api_key`, `idempotency`, `allowance`. GCS: one frames bucket (canonical Parquet, permanent, content-addressed), one renders bucket (30-day lifecycle; a cache), release artefacts. Redis holds nothing that cannot be rebuilt.

**Caches.**

| Cache                   | Where                                                              | Key                                                     | Invalidated when                                                                                                                                        |
| ----------------------- | ------------------------------------------------------------------ | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Interpretation store    | Redis, then Postgres                                               | normalised request, `as_of` if relative, engine release | engine release changes (CI derives it from a hash of the eval corpus outputs, so any commit that changes an answer changes it); 7-day TTL as a backstop |
| Extraction and LLM memo | Redis                                                              | prompt text, model, engine release                      | same                                                                                                                                                    |
| Graph read cache        | Redis plus a small in-process LRU, one client for all modules (O6) | endpoint, arguments, release                            | release changes                                                                                                                                         |
| Version summary         | Postgres row, written at build                                     | `cv_`                                                   | never (immutable)                                                                                                                                       |
| Edge                    | Cloudflare                                                         | URL                                                     | ETag changes; purge by `Cache-Tag` on withdrawal                                                                                                        |
| Rendered files          | renders bucket                                                     | `cv_`, format, layout, columns, `rv`                    | 30 days idle; re-rendered on demand to the same bytes                                                                                                   |

**Async execution.** Every build is an Operation row (fenced lease, attempts, as today), dispatched by Cloud Tasks to `build`, raised from 4 to 8 concurrent dispatches. Two queues: `interactive` (estimated under 100,000 rows) and `bulk`. The `api` request that started it waits on a Redis channel for `Prefer: wait` and answers when the worker commits. A client disconnect does not cancel a build others may join; `PATCH state=cancelled` does. Head freshness checks run as maintenance tasks, never in a request.

**Request path, hot journey 1: interpretation, cold, warm instance.**

| Hop                                                                   | Budget p50                            | Basis             |
| --------------------------------------------------------------------- | ------------------------------------- | ----------------- |
| Client to Cloudflare to ALB to `api`                                  | 40 ms                                 | [E] same region   |
| Auth (key LRU or local JWT check), rate bucket, store lookup in Redis | 5 ms                                  | [E]               |
| `created` event sent                                                  | at 50 ms server, 0.1 to 0.25 s client | [E]               |
| Exclusion read and extraction (Gemini, parallel)                      | 1.0 to 1.4 s                          | [M] A18 section 1 |
| Recall, shapes and probe (graph, bounded 2.5 s, hedged at 0.5 s)      | 0.6 to 1.0 s                          | [M] K-07, K-09    |
| Bind (Gemini; quantity read overlapped, O3)                           | 1.0 to 1.2 s                          | [M] A18 section 1 |
| Persist datasets and interpretation (Postgres, one transaction)       | 10 ms                                 | [E]               |
| `result`                                                              | about 3.0 to 3.6 s                    | sum               |

**Request path, hot journey 2: version read for an agent (fresh head).** MCP adapter to the route in process (no network), auth 1 ms, Postgres one query for dataset, head and version summary 3 to 8 ms, `view=brief` serialisation 1 ms: 10 to 20 ms server [E]; 0.1 to 0.3 s for a remote MCP client [E].

**Cold start.** Lifespan loads the release, the skills index and the model documents, which the release job now builds ahead as artefacts, then freezes the heap (G-15). `/readyz` answers 200 only after that; Cloud Run's startup probe uses it, so no request waits on a lazy build (fixes C14). Target ready in 10 s p50, 20 s p95 (A18 section 5); with min 2 and always-allocated CPU, scale-out is the only cold path. Gemini key check stays token-free (K-13).

**Configuration.** One typed settings tree, prefix `DFO_`, loaded once at start, validated, and failing start with the setting's name. The reference page is generated from the settings classes in CI, so every setting is documented (Q-12). Secrets from Secret Manager.

**Boundaries in CI.** import-linter contracts; oasdiff breaking check; Spectral rules (plural nouns, problem responses declared, cache class declared per route); Schemathesis against a test instance; a "GET never writes" test that fails if any `GET` route issues a write statement or a task; an SSE-equals-JSON test over the eval corpus; a cache-header matrix test; the docs examples in section 1 and 4 run as tests (Q-07).

**Consumers afterwards.**

| Consumer                               | Owns                                                                                                                                                                        | Deletes                                                                                                                                                                                                  |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SDK (Python, TypeScript)               | generated types, request builders and error constants from `/v2/openapi.json`; hand-written `ask`, `dataset`, `refresh`, `cite`, dataframe conversion, progress, cache, CLI | `strict-fields.json`, the version walk, the recovery ladder, re-asking for the sentence, identity prediction, unit orchestration, its poll loop (one `follow_operation` helper stays), four error tables |
| MCP adapter (moves into apis as `mcp`) | tool schemas and descriptions, digest wording over `view=brief`, the 45 s budget as `Prefer: wait=40`                                                                       | from `ai`: data-mcp frame store, definition store, mint ledger, early-mint settle, four HTTP clients, about 5,000 lines of refusal mapping, statistics digest maths, engine imports                      |
| Studio harness (`ai`)                  | conversation, plans, approvals, turn budgets; calls MCP tools or the SDK                                                                                                    | presentation-mcp assembler client, analysis-mcp runner client, spec-kit and engine pins                                                                                                                  |
| Website                                | sign-in and sessions (issues JWTs), pages, Studio UI, Library index, analytics, conversation share bodies                                                                   | gateway keys, limits, CDN rules, redirect following, OpenAPI surgery, proxy codes, share token and cleanup tables, pin after download, graph read queue, schema wait loops                               |
| spec-kit                               | archived; identity vectors and the code registry move into apis `contract/`                                                                                                 | client-contract snapshot, ten pins                                                                                                                                                                       |

## 9. Decisions

**D1. Interpretation is a stored resource.** Alternatives: stateless resolve with state echoed by the client (today, P-01, A10 C22); a session resource holding a conversation's working set (A11 12.3). Chosen because it gives one id to resume a stream, to cache across instances, to link a permalink and to cite "what DFO understood". A session resource was rejected: the conversation belongs to the harness (`02-needs.md` section 6), and persisted datasets already give state that survives across instances (F-57). Would flip if interpretations turn out to need per-user context that defeats the shared key.

**D2. Refinement acts on the Dataset.** Alternatives: `PATCH` the interpretation; a `dataset_resubmit` door re-posting every part. A refinement changes what is measured, which is the definition, so it creates a new Dataset, leaving the old one valid and citable. `PATCH` on an interpretation would make an immutable, cached answer mutable.

**D3. Derived results are Datasets.** Alternatives: a separate Analysis resource with its own ids (`ops_`, `ocv_` today). One model means versions, data, citation, cards and refresh work the same way for derived data, which is the predictability test of this mandate. Cost: the derivation grammar lives in the dataset create body. Would flip if derivations need a lifecycle datasets lack (for example, user deletion).

**D4. No GET builds; `POST .../versions` gets the newest.** Alternatives: `GET /datasets/{id}` that builds (today, P-01, Q-04); a separate "refresh" action. "Get me data now" is a create of a version that may already exist, so `POST` on the collection with content-addressed results is the honest standard method. Freshness checks move to scheduled tasks; `GET .../latest` reports `checked_at` and `stale`.

**D5. Keep every canonical frame; drop pin, tier and export.** Hardest decision. Alternatives: today's 30-day working tier plus pin (K-22, no recorded reason for 30 days); keep only cited versions. Keeping all frames makes "an exact version returns the same bytes" (N-04) unconditional, removes the pin call after every download (A12 C15), the SDK recovery ladder (A10 C6) and F-27's main "gone" case. Cost is storage of content-addressed Parquet, deduplicated by `cv_`, which I estimate as small [A]. Evidence that would flip it: frames growing faster than about 1 TB a year, or a source licence that forbids indefinite storage (K-26 records none). The owner's question 6 is answered "keep every version".

**D6. Data served from the version URL through the edge.** Alternatives: 302 to a five-minute signed URL (today, I-61); a direct public bucket. Serving through Cloud Run and Cloudflare gives one stable, cacheable URL, no credential crossing hosts (A10 C12) and a 90% hit target (Q-04). Cost: origin egress on misses and Cloud Run time streaming large files. Would flip if misses on files above 500 MB dominate; then those files alone redirect to a signed URL.

**D7. One Operation with `Prefer: wait` and cancel by `PATCH`.** Alternatives: webhooks (deferred, SSRF risk, `04-state-of-the-art.md`); MCP tasks (status unverified); a `:cancel` custom method (AIP-151). `PATCH state` keeps the "no custom verbs" rule.

**D8. Refusals that answer a question are 201 with a problem object.** Hardest with D5. Alternative: a 4xx for `no_data` and `unsupported`. Rejected because about 120 corpus cases accept a refusal as the correct answer (A16 section 5), a question with one definite part and one refused part has no single status, and caches and the SSE `result` must hold refusals as results. The shape is the same problem document, so there is still one vocabulary (Q-08).

**D9. New identity version and `ds_` prefix.** Alternatives: keep `spec_` and fix #177 in place, rotating ids silently; never fix. A bump with a permanent `301` from every old id makes every change explained (Q-05). The new prefix lets a reader tell old from new.

**D10. Bearer keys and JWTs; owners; no write tokens.** Hardest of the contract decisions. Alternatives: keep capability tokens (I-62) and add keys beside them; let the website vouch with a shared secret (today). One bearer model gives owners, lists of "my items" (N-15) and one place for limits. JWTs from the website and the harness keep sign-in where the browser is. Risk: guests (48% of Studio sessions, A15) need guest subjects; the website issues them. Would flip if MCP hosts cannot carry a bearer token for anonymous outside clients; then anonymous creates fall back to the harness's own account with a session subject.

**D11. `/v2` on a new host.** Alternatives: `/v1` on the new host (collides in speech, logs and SDK versions with today's `/api/v1`); date-header versions (rejected by `04-state-of-the-art.md`). `/v2` is the next major of one policy.

**D12. Split `api` and `build`; Redis; min 2 with CPU always allocated.** Alternatives: one service (C8: builds share the GIL with Search); Postgres as the shared cache (O2, cheaper, slower, adds write load). Redis is chosen for progress streams and long-poll notification, which Postgres `LISTEN` could also do. Would flip to Postgres-only if Redis cannot be attached to the PSC network.

**D13. MCP adapter in the apis repo, in process.** Alternatives: a separate service generated from OpenAPI; keep it in `ai`. In process over an ASGI transport keeps HTTP semantics (it is an ordinary client) without a network hop, and one pull request changes route and tool together.

**D14. Releases as resources with immutable sub-documents.** Alternatives: live documents that answer 503 while building (today). Built ahead by the release job, served `immutable`, with a `current` alias (fixes C23, Q-16, the Explorer's six reads).

## 10. Trace table

| Decision                                    | Problems               | Needs            | Scenarios              |
| ------------------------------------------- | ---------------------- | ---------------- | ---------------------- |
| D1 Interpretation resource                  | P-01, P-03, P-04, P-10 | N-01, N-10       | Q-01, Q-15, Q-17       |
| D2 Refine on Dataset                        | P-01, P-06             | N-02             | Q-02, Q-05             |
| D3 Derived are Datasets                     | P-01, P-09             | N-07, N-04       | Q-07, Q-15             |
| D4 POST versions, pure GET                  | P-01, P-05             | N-03a, N-04      | Q-02, Q-04             |
| D5 Keep every frame                         | P-01, P-10             | N-04, N-09       | Q-04, Q-05             |
| D6 Edge-served data                         | P-07, P-03             | N-03a, N-08      | Q-04, Q-02             |
| D7 One Operation                            | P-01, P-05, P-08       | N-03a, N-10      | Q-03, Q-15             |
| D8 Refusal as outcome                       | P-08                   | N-09, N-01       | Q-08, Q-17             |
| D9 Identity version 2                       | P-10                   | N-04             | Q-05                   |
| D10 One auth model                          | P-07                   | N-08, N-11, N-15 | Q-13, Q-09             |
| D11 `/v2` and policy                        | P-09, P-02             | N-11, N-14       | Q-06                   |
| D12 Split, Redis, warm                      | P-03, P-05, P-15       | N-13             | Q-01, Q-09, Q-12, Q-14 |
| D13 MCP in repo                             | P-09, P-06             | N-10, N-14       | Q-15, Q-06             |
| D14 Releases                                | P-03, P-16             | N-05, N-12       | Q-16, Q-04             |
| Conventions (problems, pagination, caching) | P-02, P-08, P-11, P-14 | N-11             | Q-07, Q-08, Q-10       |
| Module rule and CI                          | P-06, P-12, P-13       | N-14             | Q-10, Q-11             |

Left unaddressed or made worse:

- Studio turn time (38 s median) is mostly the agent's own model calls; this design cuts the API share only (A18 2e).
- Search accuracy and the 167 failing nightly checks: out of scope; the design must not make them worse, and D1's shared store makes any wrong first answer sticky for one engine release.
- P-12 (god functions) is reduced only as the engine is refactored behind its facade; the contract does not fix it.
- Q-14: cost is recorded per request (`Server-Timing` and logs into the BigQuery log link) but no ceiling is set until a month of data exists.
- Worse: every interpretation now writes to Postgres; a new dependency (Redis) with its own failure mode (the API falls back to compute and in-process limits when Redis is down); the API host is public and carries its own authentication; storage grows without an expiry.
- N-12 is served, but the Explorer still downloads large model documents; their size is unchanged.

## 11. Migration

Size per component: contract and platform medium; interpretations facade medium; datasets and versions large; identity version 2 medium; operations small; cards and shares medium; reference small; access medium; MCP adapter medium; SDK medium; website medium; spec-kit fold small.

Order:

1. Weeks 0 to 4, the first step that ships value: the `platform` layer (problems with `retry.mode`, cache classes, `Prefer: wait`, the Operation resource), and a preview slice `POST /v2/datasets/{id}/versions`, `GET .../versions/{v}` and `.../data`, built as a facade over today's mint, head, manifest, statistics and description code and keyed by today's `spec_` ids. The MCP `get_data` tool switches to it: 9 calls become 1 (Q-15) and 0.8 to 2 s leave each call [E, A18 2d]. In parallel, with no contract change: O1 (bound and hedge graph reads) and O5 (warm before ready).
2. Months 1 to 3: API host, edge rule, `access` (keys, JWT, limits), Redis and the shared interpretation store, `POST /v2/interpretations` with SSE, `POST /v2/datasets` (edit and derive), the `build` service, permanent frames. The website switches downloads and search to `/v2`.
3. Months 3 to 5: identity version 2 with `301` from `spec_`; cards and shares with owners (existing shares and components are assigned to the website's or the harness's account from the website's `share_token` table, then tokens are retired); releases, nodes, skills; SDK 1.0 on `/v2`; `ai` thin MCP and harness cut-over; v2 general availability.
4. From general availability: `/api/v1` carries `Deprecation` and a `Sunset` at least six months later, served by a compatibility adapter that maps old routes onto the new services; use per old route is counted from the log link; removal when the sunset passes or use reaches zero.

How `/api/v1` callers keep working: the website keeps forwarding `/api/v1/*` to the adapter, which answers in today's shapes (including the 302 file door and the 202 mint envelope) from the new modules. The adapter is the one place old wire rules live, and the 242 wire clauses test it.

What proves equivalence: the 671-case eval gate run through both `/api/v1` resolve and `/v2/interpretations`, with outcomes, members and definitions compared under the `spec_` to `ds_` map; the invariant grids and the 138 identity vectors, plus new vectors for identity version 2 with the mapping; the SDK's 141 recorded scenarios replayed through the adapter; the frame bytes of a sample of stored versions re-read through `/v2` and compared by `cv_`; the A18 section 6 benchmark run nightly before and after each step, with the Q targets as gates.

Three biggest risks:

1. Identity version 2. Changing the hash input touches every stored definition, card and share and every citation. Mitigation: dual-write the map before any switch, `301` for ever, the vectors and the eval gate as gates. If the frozen taxonomy cannot express what the graph-derived keys did, some definitions may need a successor that differs in meaning, which would be an explained but real change.
2. Moving identity and policy into the API. The API becomes a public, authenticating service for the first time, guest subjects must work for 48% of Studio sessions, and existing owner-less shares need owners assigned. A mistake here is a security or availability fault, not a latency one.
3. The shared interpretation store and the engine release key. If the key misses a behaviour change outside the eval corpus, a stale answer is served on every instance for up to seven days instead of on one instance for a day. Mitigation: the corpus-derived release, a 7-day TTL, `skip_cache` for keyed callers and a purge by engine release.
