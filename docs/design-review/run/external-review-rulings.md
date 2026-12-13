# Rulings: external review round, 13 December 2026

These are the agreed changes to the design after an independent review of commit `225f7f7`. Every ruling is settled. Editors write the current design as plain fact. The documents carry no history of this review, no "previously", no "now", no reviewer names.

Tags: [05] contract, [06] architecture, [07] migration plan, [C] appendix C codes, [T] contract-trial files, [I] identity experiment, [R] README.

Route numbers stay as they are. Route 3 is retired and its number is not reused, so every other number keeps its meaning. The core has 19 routes plus `POST /v2/mcp`.

## 1. Identity (the `spec_` id)

1.1 [05][07][I] Two functions, kept apart.

- The **canonicaliser** is pure and reads only the checked-in taxonomy and alias table. For a version 2 definition, a family property the definition omits is unbound, and exclusion is an explicit `absent` slot. Canonicalising a canonical document returns the same bytes: `C(C(x)) == C(x)`.
- The **v1 importer** turns a version 1 definition into version 2 once. Only the importer infers `absent` from omission (today's code admits only rows whose properties the slots name). It reads one frozen import taxonomy, the snapshot named at cutover, for good. A v1 definition that arrives later (an old SDK, a saved JSON) goes through the same importer and the same snapshot, so it gets the id it would have got on cutover day. A definition the importer cannot place in one family is quarantined for review with its reason.

  1.2 [05][07][I] `family` is stated and hashed in every definition whose five-tuple is in the taxonomy, whether or not the choice was ambiguous. A family added later to that five-tuple therefore changes no existing id.

  1.3 [05][I] The taxonomy is append-only. A property added to a family reads as unbound in every stored definition, so an addition changes no existing id.

  1.4 [05][07][I] The node-alias table points every later name of a node at the first id DFO hashed for it. The first id stays canonical for good. A rename upstream adds one row and changes no `spec_` id. (The text that says the table maps a renamed id "to its successor" is reversed.)

  1.5 [05][07] The canonical byte form is one grammar, frozen in step 3 with published vectors: how the identity version, the slot list, `family` and `absent` become the hashed JSON. The OpenAPI definition schema and the canonicaliser read the same grammar.

  1.6 [07] Step 3's checks that can fail, added to the existing ones:

- Every stored definition, imported and canonicalised, satisfies `C(C(x)) == C(x)` byte for byte.
- A definition read from `GET /v2/datasets/{id}`, from a bundle, and posted back through each SDK returns the same id.
- With a property appended to a family, with a family appended to a five-tuple, and with an alias row added, every stored id is unchanged.
- The importer run on the frozen snapshot twice, the second time after the working taxonomy has grown, returns the same ids.
- The merge and collision report is produced by the corrected rules.

  1.7 [I] Fix the prototype `experiments/identity-v2/idv2.py` to rules 1.1 to 1.4, add the round-trip and growth checks to the experiment, re-run it, and update `report.md` and the identity entry of `experiments/README.md` with the measured results. Coordinator's scratch results on the 151 fixture ids: prototype as written 85 stable, 63 changed, 3 raised on a second pass. With omission read as unbound on version 2 input and `family` always stated, 151 of 151 stable on a second pass, and 86 of 86 ids with a family unchanged when a property or a family is appended. A v1 definition imported after a property is appended changes id in 86 of 86, which is why the importer reads one frozen snapshot.

## 2. Version identity (the `cv_` id) and freshness

2.1 [05][06] A base version's id is unchanged: `cv_` plus 32 hex of SHA-256 over the dataset id and the canonical row bytes. The canonical rows include the `provenance` column, so a change of elected source changes the id. A source that republishes identical rows keeps the id.

2.2 [05][06] A derived version's id also hashes the `cv_` id of every input by input name, and `resolved_periods`. Input ids are content hashes, so a rebuild from unchanged data still returns the same id. Two derived versions can have identical rows and different ids, when their inputs differed. Say so plainly.

2.3 [05] The facts gain `rows_sha256`, the SHA-256 of the canonical row bytes alone. It answers "did the rows change" across versions and across a rebuild.

2.4 [05] Add a short table to the Version resource that names the authority for five questions. What was asked for: the definition and its `spec_` id. Whether the rows changed: `rows_sha256`. What supports a citation: the `cv_` id and its frozen facts and trace, with the input versions of a derived version. Whether the data are current: the dataset's `checked_at` and `stale` state. Whether a file is byte-identical: the file's `sha256`.

2.5 [05][06] The dataset head has `checked_at`. A build of a stale dataset that returns the `cv_` the dataset already has sets `checked_at` and clears the stale mark. It changes nothing in the version: `built_at`, facts, trace, files and expiry stay. The 24-hour and 7-day staleness windows run from `checked_at`. `checked_at` is on the dataset body beside `newest_version`.

2.6 [05][06] A `rebuild=cv_...` never becomes the dataset's newest version by being built, and never touches `checked_at` or the stale mark.

## 3. Jobs and builds

3.1 [05][06][T] A succeeded job's `result` names the exact version. Every continuation reads that version: HTTP clients follow `result.href`, the SDKs do the same, and MCP `get_data` on a job id reads route 9 with `version=` and then route 10 for that version, the path it already uses for a dataset with a version. Nothing calls route 8 again after a job, so a version published in between cannot be returned in its place. A `page_token` is bound to one version.

3.2 [05][06] The join key is the resolved build request: the dataset, the mode (newest, or rebuild of a named version with its recorded window end and resolved periods), the input versions it resolved and the build-rule revision. `Prefer: wait`, `format=` and `priority` shape the reply and are outside the key. Two callers of the same work can get `202` and `201`.

3.3 [05] A rebuild of an expired version that returns another `cv_` answers with `requested` (the id asked for), the new version, `rows_changed` (true, false, or absent when the old digest is unknown) and the existing `changed` list. A job that ends such a rebuild carries the same members in its `result`. `rows_changed: true` says the canonical rows differ. It does not say which figure moved, and an upstream identifier rename alone can cause it.

3.4 [05][06] A derive whose fixed input (`{dataset, version}`) has expired rebuilds that input under its recorded window. If the rebuild returns another `cv_`, the derive fails with `410 version_expired` for that input, action `fix`, with `next` naming the rebuilt version to use. A fixed input is never replaced silently.

3.5 [06] Inline and worker builds share one job state machine: the claim, the 120 s lease renewed with every progress write, and the attempt count checked as a fencing token when the version is published. An inline build takes the lease when it inserts its job row. A job read or a join that finds a running job whose lease has lapsed re-dispatches it to the worker queue, by the existing `claim_dispatch_retry` extended to that state. The maintenance sweep does the same for jobs nobody is reading. Publishing a version is idempotent on its `cv_`, so a recovered build and a slow original end as one version and one terminal job state.

3.6 [06][05][C] A lapsed lease is lost progress, and its cause is unknown. `oom_attempts` counts only an attempt whose last progress write recorded memory over 85% of the instance limit [A]. Any other lapse is retried up to the queue's three attempts and then fails with `503 service_unavailable`, cause `build_interrupted`, action `retry`. Only two counted memory attempts give the 24-hour `422 too_many_rows`.

3.7 [06] Crash tests for step 4: kill the process after the `202`, after the upload, and before the version row. Every case ends with one terminal job state and one version.

3.8 [06] The reserved inline slot needs at least two slots. With one vCPU an instance has one slot, open to every tier, and no reservation. Prod starts at 2 vCPU [A]. Tests: a guest build on an idle instance succeeds, and a signed-in build succeeds under guest load.

## 4. Retention and cards

4.1 [05][06] A live card holds the version it draws on. When a held dataset builds a new version, the build job checks every live card on the dataset against it (I-42, I-66, I-67). For a card that passes, the job holds the new version, switches the card's `drawn_on`, then releases the old hold, in that order. A card that fails keeps its hold on the version it draws and reports the reason in `drawn_on.fallback`. No read writes. Two cards on one dataset can draw on different versions.

4.2 [06] A keep is acknowledged only once the version's objects are in the pinned bucket and `kept_at` is set. A hold row with no `kept_at` after 10 minutes [A] is retried by the maintenance task. A copy whose source object has gone answers `410 version_expired`. An xlsx or bundle written after the keep goes to the pinned bucket. Expiry is decided by the database (`expires_at` against the database clock). The working bucket's lifecycle rule is cleanup and runs a day later, at 31 days [A]. A read past `expires_at` answers `410` whatever the bucket still has. The narrow repair (holds without objects, objects without holds) stays in the maintenance task until the crash tests of 3.7 and an interrupted-copy test pass.

4.3 [05] The SDK's `keep()` creates an unpublished `source` card (`published: false`). Publishing it is a separate, explicit call. Cards made any other way keep the default.

4.4 [05][06] A card's `ETag` is a strong validator of the representation: the revision, plus the version drawn for a live card. Every card read returns it, an owner's read of an unpublished card included (`no-store` responses carry it too). `If-Match` takes it unchanged. An edit made after a live card's data moved can meet `412 edit_conflict`, and the client reads the card again. MCP `chart` still takes `card` and `revision`: the adapter reads the card (route 18), refuses with `edit_conflict` when the revision differs, and otherwise sends the `ETag` it read.

4.5 [05] Card create de-duplication stays as written (owner or address plus canonical body, 24 hours). No operation id.

## 5. Withdrawal

5.1 [05][06] Takedown walks references. From the withdrawn version it finds every derived version that names it in `inputs`, recursively, then every card whose source or `drawn_on` names any of them (fixed cards, live cards on a fallback, guest cards and cards without an owner), then every page that lists such a card. Holds play no part.

5.2 [06][05] Every cached response drawn from a version has `Cache-Tag: cv_...` for every version it drew on: facts, the JSON rows preview, a card, its image, and an expanded page (one tag per item's version). Takedown purges by those tags, so no cached copy needs enumerating.

5.3 [06] Publication check. A build publishes its version in a transaction that locks the rows of its input versions and confirms none is withdrawn. Takedown locks the same rows. Whichever commits first, the derived version ends withdrawn or is never published. The same transaction compares the source revisions the build read with the current release, and marks the dataset stale when one has moved, so a build that finishes just after a release flip is not left looking fresh.

5.4 [06] Tests: both commit orders, a chain base, derived, derived with a fixed sibling, a guest card, and an expanded page.

## 6. Answers, spend and privacy

6.1 [05][06][T][C][R] `GET /v2/answers?q=` (route 3) is removed. `POST /v2/answers` is the one entry point for a model call. Its body is one of `{"question":"..."}`, `{"parts":[...]}` or `{"base":"spec_...","text":"..."}`. `Accept: text/event-stream` asks for the stream. No question text travels in a URL. The quickstart's first example is the `POST`. The website's own `?q=` and `?s=` permalinks are website URLs and are untouched. MCP `search` calls route 4. `get_data` with a question calls route 4, then route 8.

6.2 [05][06][T] Request checks are two. A `POST` to routes 4 or 8 or to `/v2/mcp` sends `Content-Type: application/json`, and a plain version request sends the body `{}`. A request to those routes whose `Origin` header is present and outside the first-party allow-list answers `403 forbidden`. The `Sec-Fetch-Dest` and `Sec-Fetch-Site` checks and the `DFO-Client` header go, because a cross-site page cannot send JSON without a preflight and an `Origin`. The body, depth, compression and input bounds stay.

6.3 [05][06] Order in an answer. A definition row is written before any event or body names its dataset id. That holds for candidates, for streamed parts and for partial answers. If the write fails, the answer fails with `503 upstream_unavailable`, action `retry`. A partial answer skips only the answer row. Naming a dataset again restarts its 7 days.

6.4 [05][06] After `accepted` has been sent on a stream, every refusal is the `error` event, which carries the problem and its `retry_after`. A buffered response answers with the status and the `Retry-After` header.

6.5 [06][05] Spend is written before it is spent. The memo is looked up first, and a hit costs nothing. On a miss, one statement adds the estimated cost of the answer to the caller's tier rows (daily, and hourly for anonymous) only if the total stays under the ceiling. It is the statement that already writes the daily count. After the run the row is corrected once to the actual cost, retries included. An outcome that is unknown keeps the estimate. If the statement fails or times out, a request that would call a model answers `503 model_unavailable`, action `retry`. A model call never runs without its spend write. Reads that need no row, and the edge, keep serving.

6.6 [05][06] A limit counts the caller at the end of the chain. The first-party tier covers a service's own work: scheduled jobs, evals and operator commands. A request that the website or Studio relays for a visitor carries the visitor's token, guest or signed-in, and counts in the visitor's tier and spend share. Before the public host the visitor is known by the website's `x-dfo-caller` digest and counts as anonymous unless a signed-in token is relayed.

6.7 [06] The memo holds two kinds of row. Definition rows are needed by the contract. Answer rows are a saving, kept as one layer of complete answers. Step 0 measures the repeat rate across instances and the model calls a memo would have saved, and the L2 and part-memo layers go unless that measurement keeps them. An answer echoes the caller's own question, never the stored spelling of an earlier caller.

6.8 [06] A graph read that the answer needs in order to decide, and that is cut by its cap, makes the part `partial`. It never becomes `no_data`. Enrichment reads may be dropped.

6.9 [06][05] Logs. Request-log exclusion filters drop whole entries, not fields. The application log line is the record and never contains question text, bodies, MCP arguments or `name=` values. Cloud Run request-log entries for routes that carry caller text in the query string (the node `name=` lookup) are excluded whole from every retained sink, and Cloudflare Logpush omits the query string field. Check: a synthetic marker sent as a question, in a body, as an MCP argument and as `name=` appears in no retained sink.

6.10 [05][06] File redirects are metered by the bytes of the files they authorise, which is distinct from bytes downloaded. The pooled key for hosted MCP clients has the same 50 cards a day as one address [A], and that number is set with the MCP sign-in decision.

## 7. Edits and MCP text

7.1 [05][T] Edit semantics (`POST /v2/datasets` with `base`). In `set`, `roles` and `facets` merge by key: a named role or facet axis is replaced whole and every other one stays. `window`, `unit` and `open_roles` are replaced whole. `null` inside `facets` is a binding, as in a definition. Removal is a separate member, `clear`, a list of paths such as `["roles.recipient","facets.provenance"]`, which returns a role or axis to unstated. `refine` takes `clear` beside `set`. The journey (b) example is then correct as written: setting recipients keeps Germany as provider. A test asserts it.

7.2 [05] MCP texts.

- The multi-part line that names one `run_steps` call with a `compare` step is removed. A multi-part answer's text ends: "Read every part with get_data and its dataset id."
- `get_data` description: "Pass a question, a dataset id (add `version` for one fixed version), or a job id to rejoin a build."
- `chart` description: "Revise a card you own by passing its id." The text of a card made without a token says that it cannot be revised and gives the date its version expires.
- For facts, `structuredContent` is the same page the text shows: five `series`, `series_total`, the page token, coverage, unit, citation, warnings, ids, file links and a `next` bound to the version. It leaves out `preview` and `trace`, which are at the facts link. A CI test renders the 44-series version and checks the text cap and a `structuredContent` cap of 6,000 characters [A]. For an answer, `structuredContent` is the answer.
- The list of texts agents have yet to try gains the new multi-part line, the two reworded descriptions and the tokenless card text. Step 2's trial re-runs on the final adapter with three added cases: a version with 501 series, a job that finishes after the wait, and a citation rebuilt to a different version.

  7.3 [05] Facts wording. Observed figures (`first`, `latest`, `lowest`, `highest` and every `preview` value) equal a row (I-43). `change_value` is `latest` minus `first` and `change` is `change_value` divided by `first`, both computed in decimal arithmetic on the row values, `change` rounded to three decimal places. A missing end leaves both out.

## 8. Schemas and the trial files

8.1 [05][07][T] Types are closed and split wherever fields differ: a derive step by `op` with that op's required arguments, a part by `status`, a job by `status` (a succeeded job has `result`, a failed one has `problem`), the members of `set` typed, and the version request body closed. One set of definitions feeds validation, OpenAPI and the MCP tool inputs, and the SDK wrappers stay hand-written. Every journey has one failing example beside its working one. Step 2 ships this.

8.2 [T] In `experiments/contract-trial/openapi.yaml`, close the five shapes the review probed so that each of these is refused: `DefinitionSet` `{"roles":42}`, `DeriveStep` `{"as":"x","op":"rank"}` and a `rank` with `operation:"quotient"`, `Part` `{"index":0,"status":"candidates"}`, `Job` with `status:"succeeded"` and no result, and a version request body `{"typo":1}`. Add those as negative cases to `check_examples.py`. Bring the file into line with rulings 3.1, 3.3, 6.1, 6.2, 7.1 and 2.3. Move the mock and the tool client from the `GET` answer route to the `POST`. Re-run `check_examples.py` and `validate_mock.py` and record the results.

8.3 [07] One policy table as data (route, cache class, limits, problem codes) from which the documentation tables are rendered is a step 2 deliverable.

## 9. Performance

9.1 [06][07] Step 0 measures journeys as a client sees them, each as its own distribution: time to interpretation, to the first definite part, to the complete answer and to a usable chart, with empty results and first builds included. It measures time to file for a CSV (the `POST`, the `303`, the `302` and the storage read). It runs one warm worker against inline builds on the same workload: queue to claim, cold start, whole build, first and last byte, memory during a release swap and the concurrent answer p95. It measures the share of builds whose xlsx or bundle is ever requested.

9.2 [06] The sums of component medians in the performance section are planning figures. A target is met only by a measured end-to-end distribution.

9.3 [06] xlsx and bundle stay written by the worker after every build. If step 0 shows that under 5% [A] of builds have either file requested, they become prepared on request through the version request with `format=`, written once by the worker. No `GET` ever enqueues.

9.4 [06] The website builds a preview only for the part on screen. A definite part over the anonymous build ceiling shows its answer without a preview and with the sign-in prompt.

9.5 [06] File reads are signed redirects and cannot be edge hits. The measure for files is time to file and origin work avoided. Where `06` restates a file edge-hit target from Q-04, replace it with that measure and say why. Leave `02-needs.md` alone.

## 10. Migration plan

10.1 [07] Section 1's release rule gains: additive releases and retirement are separate tracks. A step's additive work ships and the next step starts while the earlier step's observation week or notice period runs. Deletion waits for its own check and blocks nothing additive.

10.2 [07] Step 4 opens with one journey, end to end, behind a rollout flag, on today's engine: a v1 search answer, the server resolving its version 2 id, the version request (inline, with the shared lease), a job resumed, a file downloaded, and the version kept through today's presentation path. v1 search stores a definition row for every dataset it names from the moment version 2 ids are served, so route 8 finds any id a v1 answer returned. That write goes with v1 search. The journey's gate, which must pass before the remaining routes of step 4 and before any backing table or bucket is removed:

- the last published SDK, the new SDK, the website and Studio run against the same deployment,
- a consumer is rolled back after it has stored a new id, and still works,
- a definition nothing had cited, a snapshot download found by its stored digest, a rebuild with relative periods and a withdrawn input all behave as the contract says,
- the crash tests of 3.7 pass.

The plan is re-forecast from the journey's elapsed time, with implementation, release coordination and observation counted apart.

10.3 [07] Step 3 keeps its place before the journey, as the rules and the rehearsal. Its consumer line is corrected: `ai`'s window and unit edits move to the server's edit route inside step 4, after route 5 ships and before the flag serves version 2 ids.

10.4 [07] Tier limits ship in step 4 with test tokens. They bind real callers from step 6, when the website issues tokens. Until then relayed visitors count as anonymous by their digest (6.6).

10.5 [07] Step 5's parity check compares v1 and v2 answers against a written list of approved differences (the first entry is a name with several readings, `no_data` under v1 and `candidates` under v2). Everything outside the list must be identical.

10.6 [07] Deletions: D6 moves into step 4's freshness work, and D8 goes with the consumer move of the guides. D1 to D4 proceed where their prerequisites hold. D5 stays deferred and D7 stays dropped.

10.7 [07][05][R][06] One register of owner decisions, `07-migration.md` section 14. `05` section 12, the README and `06` point to it by name and state no count of their own. References by number to another document's decision list become references by name. Section 14's open decisions each gain a recommended starting value, marked [A]: daily model spend 10 US dollars a day for a limited pilot, with the 40/60 split and the hourly sixth. Hosted MCP clients: anonymous reads and small builds, delegated sign-in for keeping, editing and large builds, OAuth when a named integration needs it. Postgres: a restore drill early, the 4-hour and 5-minute targets for a private pilot, HA before the public depends on it. v1 freeze: announced after the traffic inventory and a working replacement for the first group, bug and security fixes continue. Graph Explorer: internal until an outside workflow has an owner. Account deletion: withdraw the owner's cards and release their holds, keep other owners' holds, 30 days' grace, published. Takedown: a named data steward and a backup, an operator can suspend at once, reason and authority recorded. Anonymous answers: 200 parts per address per day for the pilot. Installed SDKs: six months' notice for published interfaces from the day a working replacement exists, shorter for routes shown to be internal.

10.8 [07][R] Estimates are left as they are. Section 15 and the README gain one sentence: the sizes predate the changes of this section and are re-forecast from the first journey. Do not recompute any figure. Remove nothing.

10.9 [07] Section 13 gains a risk row: an id that changes under a round trip, a taxonomy addition or a later import. Its check is 1.6.

10.10 [07] Step 7's go needs, beside what it lists: the spend tests of 6.5 (simultaneous requests with one call's worth left, a database timeout, a guest relayed by Studio), the log marker check of 6.9 and the withdrawal tests of 5.4.

## Writing rules for every editor

Plain British English, sentence-case headings, Oxford comma only where the document already uses it. No em dashes, no semicolons, no "not X but Y" constructions, no "now", "previously", "no longer", "replaced" or other words that recount an edit. State what the design is. Keep each document's existing terms, tags ([A], [M], [E]) and structure. Change only what a ruling requires, and every place it requires: search the whole document for each thing you change, since most facts are stated in two or three places (the one-page summary, the resource section, the journeys, the guarantees, the decisions). Keep tables valid Markdown. After editing run `npx -y prettier@3 --write <file>` and the prose linter `cd /home/user/apis && uvx -q --from git+https://github.com/ONEcampaign/ci-tools@abcbb7fc60062afc7aebaa6bdd0571b603043310 prose-vale run vale --output=line <file>` and fix every hit your edit introduced. Do not commit, do not create branches or worktrees, and touch no file outside your list. Nothing under `src/`, `packages/` or `tests/` may change. Do not open any path containing `apis-reorg-run`.
