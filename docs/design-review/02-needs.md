# Needs statement

This document says who the DFO data APIs serve, what they are trying to get done, and the quality attributes a design is tested against. It states needs, not solutions. Three designers design against it, and the frozen feature list in section 7 bounds what they may offer.

Reading guide. Evidence files are cited by id (`A10 C3` is compensation item C3 in `evidence/A10-consumer-sdk.md`). Invariants `I-xx`, wire rules `IW-xx` and constraints `K-xx` are defined in `evidence/A16-rationale-invariants.md`. Usage numbers from A15 are context only: the platform is about ten weeks old, and no need is ranked down because its current use is low. Latency numbers and targets for Q-01, Q-02 and Q-15 come from the performance analysis (A18). Estimates are marked there.

Two corrections to the evidence, checked in code. The ai repo says a pending poll has no pacing after the first answer (A11 5.2). The service today sends `retry_after_ms` and `Retry-After` on every pending poll (`src/datasets_api/doors/meta.py:344,550`), so that comment describes an older server. A12 says the browser cannot pin. Any caller may pin (`src/datasets_api/doors/pin.py:4`). The website pins from its server so the pin draws on the first-party budget.

## 1. Who the system serves

**Visitor.** A person on developmentfinance.org: journalist, policy analyst, campaigner, ministry or provider official. They ask a question on `/data` or in Studio, check what DFO understood, read a chart, share or download it. They arrive through the website's pages, which call the API through the website gateway (A12 §1). **Known.** 838 answered searches and 1,524 Studio prompts between 24 October and 12 December, 48% of Studio sessions by guests, shared conversations the main reuse path (A15). **Unknown.** Who they are, and whether they come back (visitor ids are random without consent). ONE staff who publish citable Library pages are visitors with an editor role (A12 §7).

**Agent.** An LLM agent and the person behind it. It reaches DFO through the public MCP server at `/mcp/` (seven tools: `search`, `get_data`, `run_steps`, `chart`, `export_data`, `describe`, `get_skill`) or through Studio, whose harness calls the same tools in process (A11 §2). **Known.** Studio is the heaviest consumer of the API by code volume. **Unknown.** How many outside MCP clients exist and what they call. Nothing records MCP tool calls (A15 §7).

**Analyst.** A person in Python (and, the SDK hopes, later R) who wants a dataframe they can trust and reproduce. They arrive through the Python SDK `development-finance`, status Alpha (A10 §1). **Unknown.** Adoption. No download or call numbers were read (A15 §8).

**Developer.** A person building an application or integration on the HTTP API or the TypeScript SDK. Today the known developers are the website and the ai repo, both first-party. They reach the API at `/api/v1` on the website host with an API key the website issues (A12 3.1). **Unknown.** Whether any third party calls the API today. The answer sits in Cloud Logging, which this review could not read (A15 §7).

**Data engineer.** A person at ONE or a partner who models data into the Data Commons graph and checks candidate variable definitions against the model. They use the website's Graph Explorer and its check sheet (A6 §5). **Known.** The Explorer had 28 page views from 7 visitors in 16 days (A15). **Unknown.** Whether partners outside ONE do this work.

**Operator.** A person who deploys, observes and scales the service: one image, eight deployables, Cloud Run, Cloud Tasks, Postgres, GCS (A1 §10). Team size is not recorded (K-26).

**Maintainer.** A person who changes the service and the repositories around it (apis, spec-kit, sdk, ai, website). The apis repo is ten weeks old with 200 open issues (A9 §7). GitHub's count of 216 includes open pull requests.

## 2. Jobs

Every need is stated from the actor's side. "Today's journey" is the literal sequence of calls a client makes now. Paths are the service's (`/api/...`, with the public alias `/api/v1/...`).

### N-01 ask

- **Need.** State a data question in plain language and get back the precise data definition DFO will use. The definition is in a form the actor can check (what is measured, for whom, when, in what unit, from which source) before trusting any number.
- **Actors.** Visitor, Agent, Analyst, Developer.
- **Done well.** A first sign of the interpretation within about a second. One sentence names measure, parties, years, unit and source. Every assumption and departure from the question is listed. A question DFO cannot answer is declined with the reason. The same question gives the same answer every time and in every delivery mode.
- **Today's journey.** Website (A12 4.1): `GET /api/search/catalogue` (server render, cached 300 s), then `POST /api/search/resolve` with `Accept: text/event-stream`: 14 event kinds, a `response` event, up to five kinds of trailing patch event, then `done` (A2 2.5). SDK and MCP: one buffered `POST /api/search/resolve`; MCP adds `GET /api/search/catalogue` for counts (A10 §2, A11 §4). Round trips: 1. Concepts: `kind` (3), `status` (5), part, spec, definition, identity, `sentence_plan`, departures (20 codes), assumptions (4 kinds), warnings (66 codes), no_data reasons (22), stream events (14) (A2 2.4, 2.6). Client logic: an SSE parser over `fetch` with a 45 s stall timer and synthetic error events (A12 C1, C2). Patch logic to rebuild the final answer from trailing events (A2 2.5). Flattening of nested specs and a 2,897-line view mapper (A12 C3, C4). A 973-line text digest and a local store of every returned definition in MCP (A11 §4).
- **Gap.** The interpretation is rich, but a client reads the outcome from 17 overlapping signals in a response of 788 fields nested 12 levels deep (A2 2.3, 2.4). The client must also build the display facts itself.

### N-02 Refine

- **Need.** Having seen the interpretation, choose among readings or change one part (place, group, source, unit, price basis, years, measure) and see the new interpretation, without restating the question and without a model reinterpreting it.
- **Actors.** Visitor, Agent, Analyst.
- **Done well.** One action per change. The reply names the new definition and its sentence. The options offered are ones with data. The parts not changed stay as they were. An impossible change is refused with alternatives.
- **Today's journey.** Website picker: `POST /api/search/options` (or prefetched `place_options` events), `POST /api/datasets/{spec}/members`, `POST /api/graph/nodes` for info icons, then `POST /api/search/resolve` with `dataset_resubmit`, which has one entry per part (A12 4.1). SDK `answer.choose(i)`: `POST /search/resolve` re-sending every entry, restatement, assumption, entity group and series code (A10 C22). SDK narrowing: the client computes the narrowed identity itself, then `POST /datasets` with `scope` (A10 C3). Unit change: `POST /search/resolve` then `POST /datasets` (A10 C4). Studio: `POST /api/search/stated-scope`, `POST /api/search/options` (A11 §3). Round trips: 1 to 3 per change, across three surfaces. Concepts: resubmit entries (4 kinds), `reading_entries`, restatement, entity groups, placeholder, replace-whole scope semantics, served and posted ids. Client logic: keeps and re-sends the whole answer (answer JSON formats 1 to 3, A10 C24). Predicts the canonical identity the server will compute (A10 C3). Validates years 1000 to 2200 because the server accepts any integer (A10 C19).
- **Gap.** The server is stateless, so every client stores the interpretation and re-sends it. Edits are spread over three surfaces and the resulting identity is not echoed. Two SDK releases shipped wrong-unit bugs from this (A10 C4).

### N-03a get the rows

- **Need.** Obtain the data for a definition as a table in the actor's tool or as a file (CSV, Excel, Parquet), with labels, units, source and citation attached. The time is predictable whether the table has 50 rows or 2 million.
- **Actors.** Analyst, Developer, Visitor, Agent (a file for its user).
- **Done well.** One request from a definition to rows for a small table. A large table runs as a visible job with progress. The file contains citation, licence, units and sources. Columns keep one order and type across versions and languages. The bytes can be verified. The file is safe to open in a spreadsheet.
- **Today's journey.** SDK `answer.fetch()` (A10 C1): optional `POST /search/resolve` (conversion), `POST /datasets` (200 manifest or 202 operation), `GET /datasets/operations/{id}` polled, `GET /datasets/{id}/{cv}/file?format=` (302), `GET` the signed URL on `storage.googleapis.com` without credentials and check sha256, then `POST /search/resolve` with `dataset_resubmit` to recover the sentence. Round trips: 5 plus polls, on two hosts. Website: `POST /api/datasets`, polls, `GET artifacts[].url` (the gateway follows the 302 and streams), `POST /api/download-pin`, which runs `POST /api/datasets/{spec}/{cv}/pin` (A12 4.2). Concepts: mint, operation, manifest, artefact, rendering, format, bundle, layout, tier, digest, groupby, party totals, sync budget (A4 3.2). Client logic: a long-running-operation client with a 150 s read against the server's 120 s cut-off (A10 C9). Redirect handling so no credential reaches the storage host (A10 C12, A11 5.9). Member stacking and column order in both languages (A10 C17). A default that drops group and total rows (A10 C18).
- **Gap.** A table takes five or more calls over two hosts and two surfaces. Table size decides whether the reply is data or a job. The dataset does not contain its sentence (A10 C2).

### N-03b Get the facts without the rows

- **Need.** Learn what a dataset contains without moving its rows. This covers coverage by place and year, unit in words, source, and for every indicator its first, latest, lowest and highest value and its change, in a bounded size.
- **Actors.** Agent (first), Visitor (headline, "data through"), Developer.
- **Done well.** One read once the definition is known. Size bounded and stated. Every figure equals a row in the data. Units and labels in words. Caveats capped and ordered.
- **Today's journey.** MCP `get_data` (A11 §4): `POST /api/graph/resolve` (names to ids), `POST /api/datasets`, `GET /api/datasets/operations/{id}` polled, `GET /api/datasets/{id}/{cv}` (link lookup), artefact `GET` (Parquet), series-statistics artefact `GET`, `GET /api/datasets/{id}/{cv}/description`, `POST /api/graph/nodes` (labels). Round trips: 8 plus polls. Concepts: series-statistics schema, description document, frame grammar. Client logic: Parquet decode and content-hash check in process, a 465-line statistics digest, 812 lines of unit wording, a five-warning budget (A11 5.4, 5.5, §6).
- **Gap.** The facts exist on the server as separate artefacts. No single read returns them, so the MCP server reassembles and words them.

### N-04 get it again

- **Need.** Return later to the same data by a stable name, learn whether newer data exists and what changed, fetch exactly the version cited before, and keep a version for as long as it is cited.
- **Actors.** Analyst, Visitor (saved and shared links), Agent (live cards), Developer (pages that must not break).
- **Done well.** An id saved today resolves next year. Asking for "newest" or for "changed since version X" is one read. An exact version returns the same bytes, or a clear "gone" naming what replaces it. Keeping a version is a stated property of it, not a second request.
- **Today's journey.** Refresh: `GET /datasets/{spec_id}` (which may rebuild and write) or `GET /datasets/{spec}/versions` walked at 100 a page, up to 20 pages, to find the newest version that is not derived (A10 C5). Exact: `GET /datasets/{spec}/{cv}`, then the file. If expired, a five-step fallback ladder (A10 C6). Keep: `POST /datasets/{spec}/{cv}/pin` after a download (A12 C15). Live cards: `GET /datasets/frames/{id}/{cv}/recipe`, `GET /datasets/recipes/replays/{key}` with a key the client computes from engine code, `POST /datasets/frames/refresh` (200 `pending`), poll (A11 §3, §6). Concepts: head, `x-dfo-freshness`, versions, `base_content_version`, working and pinned tiers, `held_until`, served and posted ids, replay key. Client logic: version walk, recovery ladder, digest-changed warning, a cache keyed on digest and layout because a layout changed under a stable version (A10 §7).
- **Gap.** "Latest" means "build now" on one route and "last stored" on another (A10 §9.4). Versions expire after 30 days unless pinned (K-22). A `spec_id` can change when the graph is refreshed (I-02 recorded gap, issue #177).

### N-05 discover

- **Need.** Find out what data DFO has before asking: sources and datasets, indicators, coverage by place and year, what is not available, and examples of questions that work.
- **Actors.** Visitor, Agent, Analyst, Developer.
- **Done well.** Counts and lists agree with what a question can reach. "What exists for this place, measure and years" is one read. The full list is one bulk file. Discovery works while a build is running.
- **Today's journey.** Website: `GET /api/search/catalogue` (counts and example sentences), `GET /api/graph/sources`, `GET /api/graph/documentation/{dcid}` (A12 4.6). SDK: `GET /search/catalogue`, `GET /graph/variables/table` (Parquet with ETag) (A10 §2). MCP: `describe` with `ref: "sources"` calls `GET /api/graph/sources` (A11 §4). A catalogue question to `POST /api/search/resolve` returns `kind: catalogue` (A2 2.3). Round trips: 1 to 3. Concepts: indicator, variable and StatVar (one thing, three names), source, dataset, provenance, origin (four spellings) (A6 §3). Client logic: a cache with remembered failure, because the catalogue answers 503 until a build exists (A12 C13).
- **Gap.** The same counts are computed in two places (A6 §6). Coverage for a selection exists only inside a resolution.

### N-06 look up

- **Need.** Resolve names to stable identifiers (countries, groups, providers, organisations, indicators, codes, sources), describe them and list their members, in batches.
- **Actors.** Analyst, Agent, Visitor, Developer.
- **Done well.** One call per batch. An ambiguous name returns its choices. One spelling for "not held". No client-side queueing to protect the server.
- **Today's journey.** SDK: `POST /graph/resolve`, `GET /graph/node/{dcid}`, `GET /graph/node/{dcid}/members?relation=` (A10 §2). MCP: `POST /api/graph/resolve` before every build, because the build takes ids, not names (A11 5.1). Website: `POST /api/graph/nodes` in batches of 50 with at most 2 in flight, because the graph pool answers the rest 503 (A12 C9). Round trips: 1 to 2. Concepts: dcid and ref (one thing), 16 kinds of which 10 resolve, 7 relations, three spellings of "not held" (A6 §3, 4.2).
- **Gap.** Small. Clients shield the server from its pool size, and a data request cannot take names.

### N-07 compute

- **Need.** Derive rankings, totals, shares, growth, comparisons and joins over places and periods, including "latest" defined relative to the data, without arithmetic by hand, with every step recorded and the result usable like any other data.
- **Actors.** Agent, Analyst, Visitor (through Studio).
- **Done well.** One request per computation or per plan. Verbs in plain words. A refusal gives the rule that failed (for example, not summable). The result has a stable id and a description of every step, and can be recomputed on newer data.
- **Today's journey.** SDK `dfo.analysis` and MCP `run_steps`: `POST /api/datasets/analysis` (200, or 202 and a loop), `GET /api/datasets/derived/{ops}/{ocv}`, `GET .../file` (A10 §2, A11 §4). Rolling periods add `POST /api/datasets/analysis/anchor`. Round trips: 2 to 3 per step plus polls. Concepts: tree, verb (9), arguments, op-spec, `ops_` and `ocv_` ids, recipe, anchor, `half1`, three-valued `latest`, execution identity (A4 §6). Client logic: the SDK translates friendly names to engine names (A10 C21). Ai imports engine code for rolling periods, hashed fields and place levels (A11 §6) and runs a plan scheduler (A11 §4).
- **Gap.** Missing from the reference and guides (A4 §6). The wire vocabulary is the engine's. Clients import engine code to build requests.

### N-08 show

- **Need.** Turn a result into a chart, table or key number. Save it. Share it by link, live (following new data) or fixed. Embed it. Download the data behind it. And revise it later without losing someone else's change.
- **Actors.** Visitor, Agent, Analyst, Developer.
- **Done well.** One call makes a card from data. A shared page opens with one cacheable read. A revise made from a stale copy is refused, not merged. The system knows who owns what. Every value shown traces to one data row (I-42).
- **Today's journey.** MCP `chart`: `GET /api/presentation/frames/{id}/{cv}`, `POST /api/presentation/components` with a client-minted `cmw_` token, `PATCH /api/presentation/components/{id}` with `x-dfo-write-token` to revise. The image is drawn in the MCP process (A11 §4, A7 §4). Website share: `POST /api/presentation/shares` with a website-minted `shw_` token kept in the website database (A12 C23). Opening `/s/{id}`: `GET /api/presentation/shares/{id}`, then per card `GET .../slots/{n}` and `GET .../slots/{n}/data` (A12 4.4). Live redraw: `POST .../revisions/{rev}/render` with a shared-secret principal (A7 §2.1 row 10). Round trips: 2 to create, and 1 plus 2 per card to open a share. Concepts: intent (6 types), select, frame view, component, revision, composition, share, slot, live and snapshot, write tokens (3 prefixes), catalogue release (A7 §3). Client logic: token minting and storage, an orphan clean-up table (A12 §7), a share read cache (A12 C24).
- **Gap.** The API has no owner concept. Edits have no client precondition (A7 5.2). Opening a share costs several calls.

### N-09 trust and cite

- **Need.** For every figure, see the source, dataset, version, licence and method. Cite it with a stable reference. And when DFO cannot answer, get a refusal that says why and what to try.
- **Actors.** Visitor, Agent, Analyst, Developer.
- **Done well.** Citation, licence and sentence travel with the data. One vocabulary for "cannot" across surfaces and delivery modes. Every refusal gives the next step. Partial and projected years are never shown as actuals (I-37).
- **Today's journey.** Data: the manifest contains a citation per source and processing level, the licence and a trace (I-56 to I-58). Bundles add `CITATION.cff`, `SOURCES.md`, `datapackage.json` (I-57). The sentence is not in the manifest, so the SDK sends the question to Search again (A10 C2). Refusals: Search returns `no_data` and `unsupported` inside a 200 (22 reasons). Other routes return problem documents. Five codes mean "that id does not resolve" (A4 §7). A failed operation is a 500 with the real code in `cause.code` (A4 4.2). `retry_mode` is set only by Presentation (A1 §6). Client logic: the SDK maps codes to 12 actions through four tables (A10 C14). Ai maps refusals in about 5,000 lines (A11 5.7). The website copies gateway codes from spec-kit (A12 3.2).
- **Gap.** Provenance is strong. Refusal is not one vocabulary, and every client builds the next step itself.

### N-10 Work as an agent

- **Need.** Do N-01 to N-09 within a model's context and time limits. That means few calls, small responses, stable ids to copy, self-describing next steps and errors, guidance on how to use the system, and state that survives across turns and instances.
- **Actors.** Agent.
- **Done well.** One tool call maps to one or two API calls. Default responses are bounded in characters. Every result ends with an id to cite. Long work is submitted once and joined later. Any instance can serve the next call. Guidance loads on demand. Text from the data cannot steer the model.
- **Today's journey.** `get_data` is 9 calls (A11 §4). Outside calls are capped at 45 s, so a long build spans several tool calls, rejoined by a per-process mint ledger (A11 5.6). A second frame store in GCS and a local definition store exist because frames built with options have no server name. A definition registered on one instance is also unknown to the others (A11 5.6). Four HTTP clients all have a retry loop (A11 5.3). Guidance: `GET /api/skills`, `GET /api/skills/{id}`, `GET /api/skills/{id}/resources/{path}`, paged at 32,000 characters (A11 §4). Concepts: everything above plus frame pair, `Next:` line, refusal grammar. Client logic: text digests and summaries (about 4,500 lines), refusal mapping (about 5,000) and a deadline budget class. A probe on 404 tells a missing surface from a missing id (A11 5.3, 5.4).
- **Gap.** The agent experience is built in the ai repo on an API that has none of it. This is the largest body of compensation code in any consumer.

### N-11 integrate

- **Need.** Build an application or integration on a typed, documented, versioned contract with predictable errors, keys and limits, and a stated policy for change.
- **Actors.** Developer, and Analyst through the SDK.
- **Done well.** Every route and stream in one published description that matches the service. Generated types for every response. One base path and one version. Keys and limits visible to the caller. Changes announced before they break.
- **Today's journey.** Sign in on the website and create a key. Read `/openapi.json`, which is the website's filtered rewrite of the service's document (A12 C21). Call `/api/v1/<surface>/...` with `Authorization: Bearer dfo_...`. The gateway checks the key, applies limits and forwards to `/api/<surface>/...` (A12 3.1). Types reach the SDK from a spec-kit snapshot and the website as a vendored tarball (A13 5.3, A12 §8). Concepts: two base paths, `schema_version`, `capability_version`, three auth header families (A1 §5, A7 5.3). Observed: `docs/reference.md` lists 11 of 33 Datasets routes and no share route (A4 2.1, A12 §2). The stream is not in OpenAPI (A12 C1). There is no deprecation mechanism (A1 §5). Keys, limits, CORS and cache rules exist only in the website (A12 3.3).
- **Gap.** The public contract is assembled by the gateway and differs from the service's.

### N-12 model and validate

- **Need.** Read the graph's model (classes, properties, how every source uses them) and check candidate variable definitions against it before publishing data.
- **Actors.** Data engineer.
- **Done well.** The model opens with one read. Search within it is interactive. A sheet of candidate definitions is checked in one request or one tracked job. A build in progress never blocks the model.
- **Today's journey.** Graph Explorer (A12 4.5): six whole-document reads (`GET /api/graph/schema`, `/schema/terms`, `/schema/terms/un_system`, `/schema/usage`, `/schema/usage/base`, `/schema/usage/un_system`), all with a 30 s limit and a wait on 503 `schema_building`. Then `GET /api/graph/schema/node/{dcid}`, `GET /api/graph/schema/search` (350 ms debounce) and `POST /api/graph/schema/check` (up to 2,000 rows, resumed by `rows_checked`). Round trips: 6 to open, then 1 per action. Concepts: schema term, usage, origin (a path segment here, a query parameter elsewhere), generation, findings (12 codes) (A6 §3, 4.3). Client logic: wait-and-retry loops and `cause.code` mapping (A12 C10, C11).
- **Gap.** Medium. The routes are shaped for one page, and a build in progress blocks it.

### N-13 operate

- **Need.** Deploy, observe and scale the service: follow one request across every hop, know when an instance is ready, see configuration errors at start-up, and control load and cost.
- **Actors.** Operator.
- **Done well.** One trace id from gateway to worker and model call. Readiness separate from liveness. One documented configuration. One place to set limits. Cost per journey visible.
- **Today's journey.** Not an HTTP journey. Eight deployables from one image (A1 §10). 190 to 230 environment variables, about 45 documented (A1 §7). `healthz` returns a constant and there is no readiness route (A1 §8). Two trace ids, and none on public-cacheable responses (A1 §3, P-A1-15). Website and service log separately and are joined by trace id (A12 3.2). The worker has no problem envelope or trace id (A1 P-A1-13). Presentation INFO logs are dropped (A1 P-A1-12). Limits are split across website, service and Cloudflare (A12 §12 P2).
- **Gap.** Medium.

### N-14 change

- **Need.** Add a source, rule, field or route in one place, with a test that fails when the change is wrong, and ship it without coordinating releases across repositories.
- **Actors.** Maintainer.
- **Done well.** One rule is implemented in one function. Adding a field is one pull request in one repository. Clients regenerate. A tool detects a breaking change.
- **Today's journey.** One wire field: change apis. Capture and commit in spec-kit. Move about 20 pins in apis. In the SDK, sync, run five generators and port by hand to two languages. Release and check production (A10 §5, A13 5.3). ai pins engine code and runs a release pairing check against dev (A11 5.10). The website waits for apis to ship first (A12 §5). A rule implemented in several readers has drifted more than once (A16 §6 lesson 1).
- **Gap.** Large.

### N-15 Keep and find saved work (added)

- **Need.** Find again the cards, shares and pages one has made or published. List and filter them by source, date and topic. See what a share showed on a given date. And withdraw them.
- **Actors.** Visitor (signed in), ONE staff who publish Library pages, Agent (for its user).
- **Done well.** "My items" is one read. Filters by source and date. A share's history on a date is one read. A withdrawal reaches embeds and derived data.
- **Today's journey.** No list route exists. The website keeps share tokens and owners in its tables. It copies card sources, steps and dates into a Library table "so the Library's list, filters and pages read this table alone" (A12 §7). The SDK walks a share's history page by page to find what a slot showed on a date (A10 C7). `GET /api/presentation/share-sample` exists for a verification job only (A7 §2.1 row 18).
- **Gap.** Medium. The capability is in the website's database.

## 3. Quality-attribute scenarios

Every scenario gives source, stimulus, artefact, environment, response and measure, then the current value, a proposed target and a proposed rank for the owner to confirm. Latency scenarios rank high by the owner's instruction.

**Q-01 Interactive answer.** **Source.** A visitor or an agent. **Stimulus.** Submits a question not seen before. **Artefact.** The path from question to interpretation (gateway, service, model, graph). **Environment.** Normal load, warm instance. **Response.** Shows a first useful sign of the interpretation, then the complete one. **Measure.** Time to first useful output and to complete answer at the client, p50 and p95.
**Current.** Complete answer p50 3.1 s, p90 7.6 s, p99 23.5 s at the website client. Engine p50 2.7 s, p99 20.9 s. No-result answers p99 36 s in the engine and 87.6 s at the client (A15, since 21 October). First stream event after 1.0 to 1.4 s (A18 C7). A repeated wording costs about 0.2 s on the instance that answered it and the full time on any other (A18 C2). **Target (A18 §5).** First event p50 0.3 s, p95 0.5 s. Interpretation shown p50 1.3 s, p95 2.5 s. First definite part p50 3 s, p95 6 s. Complete with observations p50 4 s, p95 10 s, hard deadline 15 s. A repeated wording p50 0.2 s, p95 0.5 s on every instance. **Why.** Pages need a first result in a few seconds (A12 15.2). The cold floor is 2.6 to 4.3 s for two dependent Gemini stages and the graph reads between them (A18 §1). The median is therefore near its floor, and the targets cut the tail and the repeats. **Rank.** High.

**Q-02 Small data, one step.** **Source.** A client that has a definition. **Stimulus.** Asks for a table of up to 10,000 rows. **Artefact.** The data path. **Environment.** Warm instance, version not yet built. **Response.** Returns rows with labels, units and citation. **Measure.** Round trips and time to last byte, p50 and p95.
**Current.** Build door p50 0.65 s, p95 4.4 s from service logs (quoted at `ai/services/data-mcp/src/data_mcp/get_data/mint.py:150`). The median is low because Studio starts builds early, so most calls find a built version (A18 §2c). A first build of 100,000 rows takes 7.2 s for 10 members and 15.1 s for 44. 5 round trips on two hosts for the SDK. Six to nine serial calls for MCP `get_data`, an estimated 1.5 to 3 s for a built version and 3 to 15 s for a build (A18 §2d). **Target (A18 §5).** 1 round trip. A built version p50 0.6 s, p95 1.5 s for an agent and 0.3 s to first byte for a browser. A first build under 100,000 rows p50 5 s, p95 15 s. Completion of a background build seen within 1 s at p50. **Why.** Calls cost more than bytes upstream (K-02), and round trips multiply the tail. **Rank.** High.

**Q-03 Large data.** **Source.** An analyst or agent. **Stimulus.** Asks for 2 million rows. **Artefact.** Background build. **Environment.** Normal load, one instance restarts mid-build. **Response.** Runs outside the request, reports progress, survives the restart, can be cancelled, an identical repeat joins it, a failure reads like the synchronous failure. **Measure.** Yes or no for every one of those six.
**Current.** Progress yes (`rows_written`). Restart yes (lease and fencing, K-16). Repeat joins yes, but the id changes with a catalogue build (A4 §5). Cancel no (A4 §5). A client that leaves a synchronous build leaves it running about 90 s (A11 5.6). Failure is a 500 with the code nested (A4 4.2). Three pending protocols (A4 §5). **Target.** All six yes, one protocol for every long job. **Why.** Three clients wrote separate poll loops (A10 C9, A11 5.2, A12 C8). **Rank.** Medium.

**Q-04 Cacheable reads.** **Source.** Any client or a CDN. **Stimulus.** Reads an immutable version, file or card revision again. **Artefact.** Read routes. **Environment.** Normal. **Response.** Served from a shared cache. No read changes state. **Measure.** Share of version-addressed reads with validators and long-lived cache headers. Count of read routes that write.
**Current.** 7 read routes can write or enqueue work (A4 4.3). Files are 5-minute signed redirects that no cache can store, so the gateway re-serves them (A12 C17). File cache policy is set in the gateway (A12 C18). Component reads have no `ETag` (A7 5.2). **CDN hit ratio.** Not measured. **Target.** Zero read routes write. Every version-addressed read has a validator and immutable caching. File hit ratio 90%. **Why.** Repeat reads and share pages are the cheapest latency win. **Rank.** High.

**Q-05 Reproducible identity.** **Source.** An analyst citing data. **Stimulus.** Repeats a request a year later, on another instance, after graph and data releases. **Artefact.** Definition id, version id, file bytes. **Environment.** Across releases. **Response.** Same definition id. Same version id for the same bytes. Any change named. **Measure.** Id changes per release with no change in what was asked.
**Current.** `spec_id` hashes graph state and can rotate on a refresh (I-02, S-C73 divergent). A file layout changed under a stable version (A10 §7). Posted and served ids can differ (A4 3.2). **Count per release.** Not measured. **Target.** Zero. **Why.** Citation is the product's promise (I-01). **Rank.** High.

**Q-06 Contract evolution.** **Source.** A maintainer. **Stimulus.** Adds a field or retires a route. **Artefact.** The published contract and generated clients. **Environment.** Consumers on older versions. **Response.** No consumer breaks. The change is described once. Clients regenerate. **Measure.** Repositories and pull requests per additive change. Notice before a removal.
**Current.** 4 repositories, 5 generators, 2 hand ports (A10 §5); 3 to 4 pull requests and about 20 pins (A13 5.3). No deprecation headers (A1 §5). **Target.** 1 repository and 1 pull request. Removal announced at least 6 months ahead. **Why.** A ten-week-old platform will change often. **Rank.** Medium (high if third parties exist).

**Q-07 Learnability.** **Source.** A new developer or agent. **Stimulus.** Wants first data from a question with plain HTTP. **Artefact.** Docs and contract. **Environment.** No SDK. **Response.** Reaches data. **Measure.** Concepts to learn, calls to make, routes documented.
**Current.** About 12 concepts and 4 or more calls (A4 4.1, N-03a). Reference lists 11 of 33 Datasets routes (A4 2.1). The guide names 3 of 14 stream events (A2 2.5). **Target.** 3 concepts, 2 calls, every route documented and its examples run in CI. **Why.** The SDK hides today's concepts only by implementing them. **Rank.** Medium.

**Q-08 Actionable errors.** **Source.** Any program. **Stimulus.** A request fails in a synchronous call, a background job or a stream. **Artefact.** Problem documents and refusals. **Environment.** Any surface, including the gateway. **Response.** Says retry, fix or stop, and when to retry, in one vocabulary. **Measure.** Share of failures that include code, retry mode and retry time where relevant. Client-side code-to-action tables.
**Current.** `retry_mode` only on Presentation (A1 §6). Failed jobs nest the code (A4 4.2). Search refuses inside 200 (A2 2.4). Gateway codes live outside the registry (A12 3.2). Client tables: four in the SDK, about 5,000 lines in ai. **Target.** 100%. Zero client tables. **Why.** Every consumer pays for this today. **Rank.** High.

**Q-09 Overload.** **Source.** Many callers. **Stimulus.** Demand exceeds capacity. **Artefact.** Admission control. **Environment.** Peak. **Response.** Sheds load under one policy, tells the client when to return, keeps interactive work responsive. **Measure.** Number of limiters and policies. Share of 429 and 503 with `Retry-After`. Interactive p95 under background saturation.
**Current.** Three uncoordinated layers (website windows, service limits, Cloudflare) (A12 P2). Immediate 503 with `Retry-After: 1` per door (A16 §4). Clients queue to protect the graph pool (A12 C9). **Interactive p95 under load.** Not measured. **Target.** One declared policy. 100% `Retry-After`. Interactive p95 within Q-01. **Rank.** Medium.

**Q-10 Modifiability.** **Source.** A maintainer. **Stimulus.** Changes one domain rule. **Artefact.** Code. **Environment.** Development. **Response.** Edits one place. A tool enforces module boundaries. **Measure.** Places edited. Boundary checks in CI.
**Current.** Rules implemented in several readers drifted (A16 §6 lesson 1). Presentation imports 36 Datasets modules (A7 §6). No import contract in CI (A14 §14). **Target.** 1 place. Boundaries checked on every pull request. **Rank.** Medium.

**Q-11 Correctness assurance.** **Source.** A maintainer. **Stimulus.** A change breaks a domain rule or a client-visible behaviour. **Artefact.** Test suites and gates. **Environment.** Pre-merge. **Response.** A test fails before merge. **Measure.** Invariants with a pre-merge test. Behaviour changes caught only after merge.
**Current.** Invariant grids and a 671-case eval gate (A16 §4). The client contract checks shape only, and behaviour changes are caught after merge by the SDK's daily end-to-end run (A13 5.2). **Target.** Every I-xx has a pre-merge test. No client-visible behaviour change found after merge. **Rank.** Medium.

**Q-12 Operability.** **Source.** An operator. **Stimulus.** Traces one slow request. Starts a revision with a bad setting. **Artefact.** Logs, traces, start-up. **Environment.** Production. **Response.** One trace across gateway, service, worker and model call. Start-up fails naming the setting. Readiness reported. **Measure.** Hops sharing one id. Settings documented. Readiness route present.
**Current.** Two trace ids, none on cacheable responses (A1 §3). Worker without trace id (A1 P-A1-13). About 45 of 190 to 230 settings documented (A1 §7). No readiness (A1 §8). **Target.** All hops. All settings. Readiness yes. **Rank.** Medium.

**Q-13 Identity and writes.** **Source.** A signed-in visitor or an agent's user. **Stimulus.** Two people edit one card, or one person retries a create. **Artefact.** Writable resources. **Environment.** Concurrent use. **Response.** The owner is known. One authentication model covers every surface. A stale edit is refused, a retried create is not duplicated. **Measure.** Resources with an owner. Authentication models. Silent merges.
**Current.** No owner in the API (A7 5.3). Three mechanisms (tokens, shared-secret principals, caller headers) (A7 5.3). No client precondition, a stale edit merges (A7 5.2). Idempotent create through client-minted tokens (A7 5.1). **Target.** Every writable resource, 1 model, zero silent merges. **Rank.** Medium.

**Q-14 Cost per answer.** **Source.** The owner. **Stimulus.** One question answered. One large build. **Artefact.** Model calls and compute. **Environment.** Production. **Response.** Cost recorded per request. **Measure.** Model calls, tokens and compute seconds per answer and per build.
**Current.** Not measured. No cost per call is recorded (K-14). Every reading takes two Gemini samples, which doubles model traffic (A18 C5); PostHog has no LLM traces (A15 §5). **Target.** Recorded for every request. A ceiling set after one month of data. **Rank.** Medium.

**Q-15 Agent efficiency.** **Source.** An agent. **Stimulus.** One task (fetch an indicator and state its latest value). **Artefact.** MCP tools over the API. **Environment.** The 45 s cap that `ai` sets on one tool call (K-27). **Response.** Done in one tool call. **Measure.** API calls behind one tool call. Characters per default response. Tool calls repeated because of a wait.
**Current.** About 9 API and storage calls behind `get_data`, six to nine in sequence (A18 C11). A search envelope of 64 KB at p50 is fetched to render a digest under 1 KB (A18 C18). A single-part search digest under 1 KB, lists capped at 32,000 characters (A11 5.4). Builds over about 32 s span several tool calls (A11 5.6). **Target.** 2 calls; 2,000 characters default. Zero repeats for tables within the synchronous budget. **Why.** Every call adds tail latency and tokens. **Rank.** High.

**Q-16 Upstream degradation (added).** **Source.** Data Commons, Gemini or a build job. **Stimulus.** An upstream is slow, down, or rebuilding. **Artefact.** Every journey. **Environment.** Partial outage. **Response.** Unaffected journeys continue. Last good documents are served. Partial answers say so in one field. **Measure.** Journeys that fail when one upstream fails. Responses that are 503 while a build runs.
**Current.** The catalogue answers 503 until a build loads (A2 2.1). The schema answers 503 `schema_building` (A6 §2). A bad Gemini key once took every resolve (K-13). Budget-cut reads degrade silently (A2 2.4). **Target.** Zero 503 for a build in progress. Every partial answer flagged. **Rank.** Medium.

**Q-17 Answer stability (added).** **Source.** A visitor or agent. **Stimulus.** The same question twice, or through two delivery modes. **Artefact.** Resolution. **Environment.** Same data release. **Response.** The same interpretation and the same definition. **Measure.** Share of repeat corpus cases that agree. Streamed and buffered answers equal.
**Current.** The corpus has `repeat` cases (I-33). The nightly run on 12 December reported 167 unmarked failing checks over 645 cases (A15 §6). Streamed and buffered answers differ in five ways (A2 2.5). **Target.** 100% repeat agreement. Streamed equals buffered. Engine accuracy itself is out of scope (section 6). **Rank.** Medium.

## 4. Invariants the design must keep

The 67 domain invariants in A16 group into eleven commitments. The ten wire rules (IW-01 to IW-10) describe today's HTTP shape and bind no design.

1. **A definition has one computed id.** The id is a hash of the canonical form of what was asked. Anyone can compute it, it does not depend on how the interpretation was reached, it is anchored on the scope as asked, and it is recorded at first durable use and verified where stored. I-01 to I-07, I-09 to I-11.
2. **Edits and replays are deterministic.** A scope edit is document surgery with no model call. Members follow from the identity alone. A replay reproduces the first answer. Parts with the same meaning fold. I-08, I-12 to I-14, I-29, I-30, I-33.
3. **Versions are immutable bytes.** A version id hashes the frame bytes alone. A snapshot read serves stored bytes. Reshaping never changes identity. A pin means these exact bytes. Takedown is immediate and permanent. A job reports done only when the result can be served. I-15 to I-22.
4. **The confirmation sentence and honest outcomes.** Every definite answer includes a sentence naming measure, parties, dates, source and unit. Every departure and assumption is typed. A pinned qualifier is applied or refused. Outcomes are definite, candidates, no data or unsupported. Direction comes only from the question's words. Ambiguous names refuse with choices. Non-data questions are declined. Scope is stated honestly. I-23 to I-28, I-31, I-32, I-34, I-35.
5. **When a number may be stated.** Values are raw as loaded. Partial and projected years are withheld by default. A latest read uses one period. Missing years are absent rows, not zero. Sums only on declared summable axes. Numbers for users come from server summaries or computed steps. I-36 to I-43.
6. **Units, currencies and price bases.** Conversion only through a declared recipe with one formula. Underspecified asks are completed and recorded. A missing rate refuses. A price basis is met only by that basis. A measure that cannot be a currency is unsupported. I-24, I-44 to I-48.
7. **One facet election for every reader.** One total ranking chooses the indicator, the same in answer, bulk read and build. An empty result is stored only after a complete check. Superseded indicators are excluded. I-49 to I-55.
8. **Provenance, citation and licences.** One citation per source and processing level. The licence comes from the provenance. Bundles include citation files and the reproducing call. The trace records graph revision, sources and conversions. Every entity names its origin. I-56 to I-59.
9. **Safe files and links.** Spreadsheet cells cannot execute. A download link is stable and signs nothing, and the signed URL behind it is short-lived and single-object. I-60, I-61.
10. **Access, rationing and machine-actionable refusals.** Read and write rights are explicit. Shared capacity is rationed per caller. Every refusal has a permanent code, a pointer, grounded alternatives and a retry mode. I-62 to I-64.
11. **Cards trace to data.** A card stores intent and resolved payload, follows `select` order within published limits, draws only on a compatible frame, and every value shown matches one row. I-42, I-65 to I-67.

## 5. Constraints

"Fixed" means a design inherits it unless the owner changes it. "Open" means the owner can change it, or it is a parameter of today's design.

| Id                       | Constraint                                                                                                                                                                                                    | Status                                          |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| K-01, K-04, K-06         | Data comes from the Data Commons Platform: SDMX for role-bearing frames, `/v2/observation` for facets, `/v2/node` for shape; agent RPCs cannot serve frames; one SDMX URL fails past about 70 to 80 variables | Fixed                                           |
| K-02, K-03, K-07 to K-09 | Upstream has no compression or validators. Every request costs 0.5 to 1 s whatever its size. Dev queries also reach public Data Commons. Batch and chunk timings are measured                                      | Fixed                                           |
| K-05, K-10               | Refresh dates exist only where an import wrote them. A WAF blocks some graph queries                                                                                                                          | Fixed                                           |
| K-11 to K-13             | Search uses Gemini (flash-lite) with a 45 s deadline and a Jev lane. Resolve latency is measured. A bad key must not stop other surfaces                                                                         | Open to the owner (model choice), deadline open |
| K-14                     | No model cost per call is recorded                                                                                                                                                                            | Open (measurement gap)                          |
| K-15, K-16, K-19         | Cloud Run service 1 vCPU, 4 GiB, 1 to 5 instances; worker concurrency 1, up to 4 instances; memory measured per build                                                                                         | Open to the owner (platform), sizes open        |
| K-17                     | Cloud Run caps an HTTP/1 request at 32 MiB                                                                                                                                                                    | Fixed while on Cloud Run                        |
| K-18                     | Postgres connection budget: 165 of 200 (dev) or 300 (prod)                                                                                                                                                    | Open                                            |
| K-20, K-21, K-25         | Concurrency caps, sync budget (100,000 rows, 40 requests) and async ceiling (2 million rows, 800 requests)                                                                                                    | Open (parameters of today's design)             |
| K-22                     | Working tier 30 days, pinned tier permanent, signed URLs 5 minutes; no recorded reason for 30 days                                                                                                            | Open to the owner                               |
| K-23                     | Graph-derived caches live at most one day. Releases tick every two minutes                                                                                                                                    | Open                                            |
| K-24                     | Deploy order: migrations before readers, readers before writers; dev then production with approval                                                                                                            | Fixed as practice                               |
| K-26                     | No source-specific licence restriction is recorded. Licence and processing-level conventions are an open graph gap (#198)                                                                                     | Fixed (licences), convention open               |
| K-27 (added)             | `ai` caps one tool call at 45 s (`ai/packages/common/src/common/service/call_limit.py:22`, A11 5.3). Claude documents 240 s for a host                                                                                                 | A DFO setting                             |
| K-28 (added)             | Cloud Run throttles CPU once a response ends unless CPU is always allocated (A11 5.2, A1 §10)                                                                                                                 | Open to the owner                               |
| K-29 (added)             | The service is a private Cloud Run service; the website is the only public entry and adds keys, limits, CORS and CDN rules (A12 §3)                                                                           | Open to the owner                               |
| K-30 (added)             | Every repository is owned by the same team and may change. `/api/v1` clients need a migration path (brief)                                                                                                    | Fixed                                           |

## 6. Non-goals and open questions for the owner

Out of scope for this review:

- The Studio harness's agent loop, plans, approvals and conversation store (A11 12.3). The API may store saved cards and shares that the harness references.
- Search engine accuracy: prompts, models and ranking. The design must not make it worse (Q-17). It does not set its targets.
- Data modelling and import into the graph, and Data Commons itself.
- The website's page design, analytics (PostHog) and the roadmap, feedback and visitor tables (A12 §7).
- Billing and paid tiers.
- The `infra` repository, except where a constraint above names it.

Questions only the owner can answer:

1. **Who is the primary audience in a year: visitors, agents, analysts, or third-party developers?** It decides which journeys get the fewest round trips and whether page-shaped reads belong in the public API or behind the website.
2. **Do you confirm the proposed ranks in section 3?** In particular, does agent efficiency (Q-15) rank with interactive latency, and does cost per answer (Q-14) cap the latency targets?
3. **Which upstream services are fixed: Data Commons, Gemini, Cloud Run, Cloud Tasks, Postgres, GCS, Cloudflare?** It decides whether the design may move background work, file delivery or caching to other services.
4. **Do third parties call the API today, and how long must `/api/v1` keep working?** It sets the compatibility window and the migration order. Cloud Logging has the traffic answer.
5. **Should the API manage user identity (owners, keys, limits), or should the website keep it and vouch for users?** It decides the authentication model and Q-13.
6. **Should every built version be kept, or does a working tier with expiry stay?** It decides N-04's "gone" cases and storage cost (K-22).
7. **Are the Graph Explorer routes, the schema check and Skills part of the public API or back ends for one page and one client?** It changes the surface count and who the routes are designed for.
8. **Is there a ceiling on model cost per question?** It decides how far caching and smaller models must go before latency targets.

## 7. Feature inventory

Status: **existing** (offered and documented), **hidden** (offered but undocumented, unpublished or first-party only), **consumer** (done by a consumer of the API), **missing**. Designers may add nothing outside this list.

| Id   | Capability                                                                                                 | Needs             | Status                                                                            |
| ---- | ---------------------------------------------------------------------------------------------------------- | ----------------- | --------------------------------------------------------------------------------- |
| F-01 | Interpret a plain-language question into one or more definitions with sentence, departures and assumptions | N-01              | existing                                                                          |
| F-02 | Interpret a question already split into parts                                                              | N-01, N-10        | existing                                                                          |
| F-03 | Deliver an interpretation progressively, then the final answer                                             | N-01              | hidden (stream undocumented, A2 2.5)                                              |
| F-04 | Decline out-of-scope and analytical questions with a reason and an offer to hand over to Studio            | N-01, N-09        | existing                                                                          |
| F-05 | Offer candidate readings with reasons, and choose one                                                      | N-02              | existing (state re-sent by client, A10 C22)                                       |
| F-06 | Edit a definition's scope without a model call and return the new id and sentence                          | N-02              | consumer (SDK predicts the id, A10 C3)                                            |
| F-07 | List options for a role or slot (places, sources, units) with coverage                                     | N-02              | existing                                                                          |
| F-08 | Read the scope a text states                                                                               | N-02, N-10        | existing                                                                          |
| F-09 | Convert currency and price basis when getting data                                                         | N-02, N-03a       | consumer (orchestrated through Search, A10 C4)                                    |
| F-10 | Withhold partial and projected years by default, with opt-in                                              | N-03a, N-09       | existing                                                                          |
| F-11 | Preview observations inside an interpretation                                                              | N-01              | existing                                                                          |
| F-12 | Build the data for a definition, inline when small and as a background job when large                      | N-03a             | existing                                                                          |
| F-13 | Report job progress and join an identical running job                                                      | N-03a, N-10       | existing                                                                          |
| F-14 | Cancel a background job                                                                                    | N-03a             | missing                                                                           |
| F-15 | Deliver CSV, Excel, Parquet or JSON, with a bundle of citation, sources and data package                   | N-03a, N-09       | existing                                                                          |
| F-16 | Reshape: long or wide, column choice, group-by, drop group and total rows                                  | N-03a             | hidden (query options, A4 row 8)                                                  |
| F-17 | Deliver one stacked table for a multi-member definition in a stable column order                           | N-03a             | consumer (A10 C17)                                                                |
| F-18 | Integrity digest for every file                                                                            | N-03a, N-09       | existing                                                                          |
| F-19 | Export a kept file with facts and a licence check                                                          | N-03a, N-09       | existing                                                                          |
| F-20 | Summarise data without rows: coverage, per-indicator first, latest, lowest, highest, change, unit in words    | N-03b, N-10       | consumer (statistics artefact hidden; wording in ai, A11 5.4)                     |
| F-21 | Describe a version or derived result for a reader                                                          | N-03b, N-07, N-09 | hidden (A4 row 16)                                                                |
| F-22 | Fetch an exact version again by id                                                                         | N-04              | existing                                                                          |
| F-23 | Say the newest version and whether it changed since a given version                                        | N-04              | hidden (`heads`, freshness header) and consumer (A10 C5)                          |
| F-24 | List a definition's versions                                                                               | N-04              | hidden (A4 row 12)                                                                |
| F-25 | Keep a version beyond the working tier                                                                     | N-04, N-08        | existing                                                                          |
| F-26 | Make a durable, citable snapshot in one step                                                               | N-04, N-08        | consumer (website, A12 C16)                                                       |
| F-27 | Answer "gone" for an expired or revoked version, naming the replacement                                    | N-04              | missing (410 without replacement)                                                 |
| F-28 | Resolve any stored definition id for ever                                                                  | N-04, N-10        | existing (registry), consumer keeps a second store (A11 5.6)                      |
| F-29 | Recompute a stored derivation on newer data                                                                | N-04, N-07, N-08  | hidden (first-party grants, A4 rows 25 to 28)                                     |
| F-30 | Catalogue counts by source, indicator and place, with example questions                                    | N-05              | existing                                                                          |
| F-31 | List sources with their documentation                                                                      | N-05, N-09        | existing                                                                          |
| F-32 | Full indicator list as one bulk file                                                                       | N-05              | existing                                                                          |
| F-33 | Coverage by place and year for a selection                                                                 | N-05              | existing only inside an interpretation                                            |
| F-34 | Resolve names to ids in batches                                                                            | N-06              | existing                                                                          |
| F-35 | Describe any node by id, singly and in batches                                                             | N-06              | existing                                                                          |
| F-36 | List members, children, codes, datasets or variables of a node, paged                                      | N-06              | existing                                                                          |
| F-37 | Entry points for browsing (code systems, groups, regions, sources)                                         | N-06              | existing                                                                          |
| F-38 | Compute rank, aggregate, share, growth, compare, join, filter, sum and quotient, with relative periods     | N-07              | hidden (A4 §6)                                                                    |
| F-39 | Record every computation step for citation                                                                  | N-07, N-09        | hidden (recipes, descriptions)                                                    |
| F-40 | Say which operations a dataset admits and the likely next step                                             | N-07, N-10        | consumer (move facts on the server; next steps in ai, A11 §7)                     |
| F-41 | Inspect a dataset's dimensions to build a card                                                             | N-08              | existing                                                                          |
| F-42 | Create a validated card (line, bar, key number, table, note, source) from data                             | N-08              | existing                                                                          |
| F-43 | Revise a card with history, refusing an edit made from a stale copy                                        | N-08              | existing (history); missing (client precondition, A7 5.2)                         |
| F-44 | Redraw a card on newer data                                                                                | N-08, N-04        | hidden (principal-gated, A7 row 10)                                               |
| F-45 | Share cards by link, live or fixed; embed                                                                  | N-08              | existing                                                                          |
| F-46 | Read what a share showed on a date                                                                         | N-08, N-15        | consumer (A10 C7)                                                                 |
| F-47 | Download the data behind a card                                                                            | N-08, N-09        | existing                                                                          |
| F-48 | Withdraw a share or card                                                                                   | N-08, N-15        | existing                                                                          |
| F-49 | Owners for saved work                                                                                      | N-08, N-15        | consumer (website tables, A12 §7)                                                 |
| F-50 | List and filter personal and published cards and shares                                                   | N-15              | consumer (Library table, A12 §7)                                                  |
| F-51 | Idempotent create for every write                                                                          | N-08, N-11        | existing (client tokens, Presentation only)                                       |
| F-52 | Citation per source and level, licence and trace with every version                                        | N-09              | existing                                                                          |
| F-53 | Problem documents with code, pointer, alternatives, retry mode and retry time                              | N-09, N-11        | existing (partial, A1 §6)                                                         |
| F-54 | Explain any error code                                                                                     | N-09, N-11        | existing                                                                          |
| F-55 | Next-step hints naming the exact next request, in results and refusals                                     | N-09, N-10        | consumer (ai refusal grammar, A11 5.7)                                            |
| F-56 | Agent-sized responses with size and field controls                                                         | N-10              | consumer (A11 5.4)                                                                |
| F-57 | Server-side working set valid on any instance across calls                                                 | N-10              | consumer (A11 5.6)                                                                |
| F-58 | Agent guidance: list, read and page skills, matched to an interpretation                                   | N-10              | hidden (not on the public host, A12 2.5)                                          |
| F-59 | Mark free text from data so it cannot steer a model                                                        | N-10              | consumer (A11 5.4)                                                                |
| F-60 | Prepare a build ahead of need at low priority                                                              | N-10, Q-01        | hidden (background admission header, A4 2.3) and consumer (early builds, A11 5.2) |
| F-61 | One published description of every route and stream, with generated types                                  | N-11              | existing (partial: stream missing, snapshot in spec-kit)                          |
| F-62 | Keys, limits and rate-limit headers                                                                        | N-11, N-13        | consumer (website gateway, A12 3.2)                                               |
| F-63 | Capabilities and limits document                                                                           | N-11              | existing (inconsistent, A1 §8)                                                    |
| F-64 | Change policy with deprecation notice                                                                      | N-11, N-14        | missing                                                                           |
| F-65 | Read the model: schema, terms and usage by origin, node view, model search                                 | N-12              | existing                                                                          |
| F-66 | Check candidate definitions against the model                                                              | N-12              | existing                                                                          |
| F-67 | Liveness and readiness                                                                                     | N-13              | existing (liveness), missing (readiness)                                          |
| F-68 | One trace across gateway, service, worker and model calls                                                  | N-13              | existing (partial, A1 §3)                                                         |
| F-69 | Admission control: per-caller shares, background admission, daily limits                               | N-13              | existing (several mechanisms, A16 §4)                                             |
| F-70 | Takedown and revocation of served data                                                                     | N-09, N-13        | hidden (operator action, A4 2.2)                                                  |
| F-71 | Validators and long-lived caching on version-addressed reads                                               | N-04, N-08        | existing (partial); consumer (gateway CDN rules, A12 C18)                         |
| F-72 | Cost record per request                                                                                    | N-13              | missing                                                                           |
| F-73 | Conformance tests, invariant grids and eval gate                                                           | N-14              | existing                                                                          |

Capabilities with no identified need, for the owner to rule on:

- `POST /api/datasets/frames/publish`: stores rows a client computed under ids the client chose. No non-test caller found (A4 §6).
- `PUT /api/presentation/shares/{id}/import`: a one-off migration of website shares, registered (A7 §2.1 row 17).
- `GET /api/presentation/share-sample`: a random sample for a verification job (A7 row 18). An operator need, served on a public surface.
- Compositions (`composition_id`, `cps_` ids, `cpw_` tokens): no consumer sends them (A7 §3).
- Parser-replay headers on `POST /api/search/resolve`: swap the extraction model for evaluation (A2 2.1.1).
- `GET /api/datasets/{id}/renderings/{cv}`: exists so ai can map its frame names back to versions (A11 5.6). A consumer workaround.
- Search warning codes no stage emits and refusal codes no route raises (A2 §3). Graph capability fields that are always `[]` or always `true` (A6 §2).
