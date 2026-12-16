# Step 5 · The answer projection and the five-event stream

Jorge Rivera claimed implementation with Claude Code on 14 December 2026 and the step 5 review with Codex on 15 December 2026. The [implementation review](../reviews/step-5.md) covers each of the 17 open pull requests and the four repositories together. The fixes it led to are built, with their results under "Review fixes, 16 December 2026" below; [the review handoff](../run/step-5-review/HANDOFF.md) gives the state of each repository. The step 5 gate has yet to run on the v2 environment and follows the step 4 gate.

The first two offline comparisons found 43 and then 16 differences outside the list. The zero below comes from the revised list. The review found that a wrong candidate ID still passed. It also reproduced a 404 when applying an edit and loss of sibling parts when choosing an option. The owner needs to review the changed approvals and agree the remaining work before implementation resumes. Keep the switches off and the v1 routes in service.

## Brief

Step 5 ships routes 4 and 7 of `05-target-contract.md`. `POST /v2/search/resolve` is the one entry point for a model call. It takes a question, parts, or a base dataset with optional text, and answers with the v2 answer, buffered or as a stream of five events (`accepted`, `interpretation`, `part`, `result`, `error`). Route 7, `GET /v2/datasets/{id}/options`, gives the choices for one role, each entity with the edit that picks it. A name with several readings comes back as `candidates`, one dataset per reading. A definition row is written before any event or body names its dataset id. Every model call reserves its maximum spend first, against a daily ceiling split by tier, with an hourly cap for anonymous callers. The stated-scope read stays as a first-party operation. The SDK, the website and `ai` move to the v2 answer behind their switches.

The check that can fail, the point of no return and the back-out are in `07-migration.md` section 5, step 5. The settings the step adds are in `08-implementation.md` section 3: `DFO_V2_MOUNT_SEARCH`, off in production, and `DFO_SEARCH_CACHE_LAYERS`, production-changing, at today's layers.

## Owner answers, 14 December 2026

- Open decision 1, the daily model-spend ceiling: the code ships the register's starting value as setting defaults, US$10 a day, an anonymous share of 40% and an anonymous hourly cap of a sixth of that share. The decision stays open for the turning-on release.
- Open decision 3, Postgres high availability: step 5 builds the fail-closed path the contract describes. High availability is a precondition of step 5's turning-on release and stays open.

## Implementation results, 15 December 2026

Step 5 is built in `apis`, the SDK, `ai` and the website. The `apis` pull requests form one stack on step 4's last pull request, apis#844. Each slice passes the import contracts, collects the whole test tree and passes its own tests on its own. Every new setting is off by default, and `DFO_SEARCH_CACHE_LAYERS` defaults to `all`, today's layers.

### Pull requests

| Pull request | Branch | What it ships | Kind and setting |
| --- | --- | --- | --- |
| [apis#853](https://github.com/DevelopmentFinanceObservatory/apis/pull/853) | `feat/step-5-eval-view` | The eval checks read literal answer paths through one view, and the step brief | Dark-additive |
| [apis#854](https://github.com/DevelopmentFinanceObservatory/apis/pull/854) | `feat/step-5-engine` | The extraction-keyed cache layers behind a setting read once at startup, and the stated-scope read as a first-party operation | Production-changing; `DFO_SEARCH_CACHE_LAYERS`, default `all` |
| [apis#855](https://github.com/DevelopmentFinanceObservatory/apis/pull/855) | `feat/step-5-spend` | Migration 1006 `daily_count`, the spend ledger, and a reservation before every model call on a v2 request | Dark-additive |
| [apis#856](https://github.com/DevelopmentFinanceObservatory/apis/pull/856) | `feat/step-5-contract` | Route 4's answer, its five events, route 7's options and every refusal code route 4 sends | Dark-additive |
| [apis#857](https://github.com/DevelopmentFinanceObservatory/apis/pull/857) | `feat/step-5-projection` | The projection of the engine's answer onto the v2 answer, candidates, edits, and the consumer-equality register | Dark-additive |
| [apis#858](https://github.com/DevelopmentFinanceObservatory/apis/pull/858) | `feat/step-5-routes` | Routes 4 and 7, buffered and streamed, with base and text edits | Dark-additive; `DFO_V2_MOUNT_SEARCH` |
| [apis#859](https://github.com/DevelopmentFinanceObservatory/apis/pull/859) | `feat/step-5-equality` | The v1 and v2 replay against the approved list, and consumer fixtures with their approvals | Dark-additive (scripts and tests) |
| [sdk#93](https://github.com/DevelopmentFinanceObservatory/sdk/pull/93) | `cc/step-5-sdk-route` | Search through route 4 in Python and TypeScript | Opt-in; `search_api="v2"`, `searchApi: "v2"` |
| [sdk#94](https://github.com/DevelopmentFinanceObservatory/sdk/pull/94) | `cc/step-5-sdk-int` | Choose, follow and fetch on a v2 answer | Opt-in, as sdk#93 |
| [ai#501](https://github.com/DevelopmentFinanceObservatory/ai/pull/501) | `cc/step-5-ai-int` | The search tool answers through route 4, and its digest reads the v2 answer | Deploy setting `SEARCH_READS_V2_ANSWER`, off |
| [website#427](https://github.com/DevelopmentFinanceObservatory/website/pull/427) to [website#433](https://github.com/DevelopmentFinanceObservatory/website/pull/433) | `cc/step-5-website-*` | Types and fixtures, the stream reader, the hook, display models, the container, route 7 pickers, and the equality tests | Server setting `V2_SEARCH_ENABLED`, off |

### Decisions

- Definition rows are step 4's memo rows of kind `definition`. Route 4 writes each part's rows before it emits the part. A dataset an answer names is promoted into the registry on a registry miss, for `spec1` and identity version 2 definitions alike.
- Route 4 replaces a base the id map has moved with its new id, with no redirect.
- A part's `open_roles` take the v2 words `provider` and `recipient`.
- A no-data part's readings sit in the part's `alternatives`, and its refusal holds edits and options only. Its refusal code is the gate only where the gate refines `no_observations`. Route 4 lists every code a part can carry.
- Every Gemini call on a v2 request sends its output limit and reserves it in full, so no call costs more than its reservation. The engine model's limit is 16,384 tokens, eight times the largest finished output in the recorded bank. A decision call reserves its price, and a Jev chunk settles every attempt it sent.
- Route 4 with no Datasets runtime answers `503 service_unavailable` before any work. A failed definition-row write answers `503 upstream_unavailable`.
- Adding a member to a role the base leaves unbound or open changes nothing.
- Words that name a group's members, such as "the 7 Group of Seven members", make a token holding the group's published total, else the group, else no node, and each member gets a token of its own.
- Consumers hold no exceptions of their own. Each consumer's `equality.json` records every difference with the approved-list entry behind it, and the generator writes nothing when a difference has no entry.

### Check results

- Replay against the approved list, over the pinned bank with recorded options: 645 cases, 30 identical, 607 approved, 0 unapproved, 1 problem both sides answer as `facet_binding_unsupported`, and 7 unreplayable cases named in the command (cand-r2, dq-crs-057, dq-ids-012, dq-mls-018, ent-congo-ambiguous, rep-congo-aid-belgium, rep-two-questions). Each misses the re-ask reads of an ambiguous name. All 628 mapped route 4 bodies give v1's engine request, and 10 dataset resubmits skip that check.
- The first entry, a name with several readings, judges no bank pair offline. A pair built through `expand_candidates` and `project_named` from a recorded answer is judged approved in `tests/scripts/test_replay_v1_v2.py`.
- Stream and buffer: every streamed `part` equals the buffered `result.parts[i]` byte for byte. A mixed answer and a declined answer end with `result`. A failed second-part row write ends the stream with `error`, answers the buffered request with 503, and sends no id of that part.
- Spend: live ledger tests against PostgreSQL 18 cover a call costing more than an average answer, a retry, an unknown outcome and a call spanning midnight, each staying within the ceiling. Route tests refuse an anonymous question while a signed-in question and a memo hit are answered. The hourly cap trips, a six-part answer counts six, and two addresses in one /56 share a count.
- Consumer members: all 401 members in `consumer-fields.csv` have a register row with a v2 home, and `field-classification.csv` has no class D member.
- Consumer surfaces: the website's four surfaces and the SDK's facts match the differences their `equality.json` records, exactly. `ai`'s digest tests read the register's verdict for each row: a row the register states as different, blocked or homed outside the answer passes with that reason, and any other difference fails.

### Not yet measured

These run with the gate on the v2 environment:

- The replay with observations on both sides, over a re-recorded bank, with `--require-entry name_readings_as_candidates`.
- The 15 s answer deadline over the corpus, the share of changed answers, and partial answers under 2%.
- The time from `response` to `done`.
- A picker opened on route 7 against today's prefetched options, the Studio offer moving on `route`, and `ai`'s Studio planner on recorded turns.

### Open for the owner

- The spend ceiling and Postgres high availability, as above.
- Jev calls take no output cap on the wire, so a Jev answer longer than its reservation settles above it.
- The recorded bank holds no thinking-token counts. Recording `thoughts_token_count` confirms the engine's 16,384-token limit.
- Register homes that state the value loosely: the resubmit entries' members, `Resolution.diagnostics`, `ResolvedSpec.trace`, `Spec.resolved`, `NoData.unbound_qualifiers`, `ScopeChoices.dropped_entries` and `EntityGroup.total`.
- The approved entry `parse_entity_group_has_no_home` has no check that bounds it.
- `ai`'s digest held to its `equality.json` exactly fails on rows the register cannot yet judge for it: the digest model keys assumptions and departures the digest does not print, `ParsedSource.polarity` and `ScopeChoices.dropped_entries` have no v1 path, `MissingYear` reads the stream event, `ResolvedEntity` reads only a definite part, and `Coverage.window` reads as not evidenced where v1 states no window.
- A source the question asks for without excluding it has no token on 26 recorded `ai` answers, since a source token names the served facet's provenance. Whether an asked source needs a token of its own is a contract question.
- The website renders an excluded source's and an unresolved unit's token text in the part sentence without a label.
- The website has no share or download panel and no permalink on v2, and holds no Studio turn. `ai`'s scoped `get_data` answers `definition_not_held`, and its v2 search drops the conversation context.

## Owner answers, 16 December 2026

- Slice 4 is the next piece of work. It closes sums, growth, shares and rolling anchors over /v2 versions, including a share over a DAC composite.
- Planner-entry task sum-net-flows-aid-debt-ghana stays a strict xfail until slice 4.
- Studio keeps a default's series off every surface the model reads. A unit change on a card a places pick made posts two route 5 edits, and that card has no provider chip.

## Review fixes, 16 December 2026

The review's fixes are built. ai#501 now reads and edits every dataset through the /v2 routes, and its head is `cc/step-5-ai-int` at 0ceec289b. The apis fixes sit on apis#858 and are merged up through apis#859 to `cc/step-5-int`. No contract change came with them: `contract_sha256` is unchanged, and the served v1 schema changed only in the options door's description.

### What changed

- Route 7 lists a bound role's same-type peers with data, with coverage over the dataset's window and the route 5 edit that picks each one. A role the dataset's variables do not declare answers 400 `request_invalid`.
- Route 5 checks every role member and facet value against the graph. A member that is no node, or a node of a kind the role cannot take, refuses with 422 `invalid_role_ref` at the member. A facet value that is no node and no provenance the code index declares refuses with 422 `requested_option_unavailable` at its axis. A value the base already binds always passes.
- A Studio card stores the dataset it draws beside the search block it was admitted from. Every change is a route 5 edit with the drawn dataset as its base, so a places pick, then a unit change, then a years change keep each earlier edit.
- The places picker reads route 7 and posts the picked item's edit. Studio sends a converted unit, such as constant 2024 US dollars, as `set.unit`. It had been sending it as a facet value, which stored a dataset the engine could not answer.
- A plan dividing a group total by the whole, over a dataset that keeps party totals, splits into a kept copy and a left-out copy.
- A stored v1 conversation converts at load. Each reading takes the scope options of its own dataset, and its scope choice carries into the next search.
- data-mcp relays /v2 problems by code and follows redirects. `describe`, `chart` and `export_data` accept the frame pair `get_data` prints. About 4,500 lines of v1 code are deleted.

### Check results

- ai full suite at 83764dea0: 27,387 passed, 48 xfailed and 1 failure, the in-flight cap test in `public_mcp/test_combined.py`. It fails only under full-suite load and passed four reruns of its file. The files changed after that commit pass, 1,362 tests. ruff, ty and lint-imports are clean. Planner-entry validation passes 105 of 106, the 106th being the strict xfail on sum-net-flows-aid-debt-ghana.
- apis: the route 5 and route 7 test files pass, with 245 live route 5 tests on PostgreSQL 18 and 195 identity version 2 tests.
- End to end, Studio and the public tools against a local dfo-apis at `cc/step-5-int` 3b205f6c6, with live Gemini, each pass:
  - route 7 currency and base year, and a provider switch;
  - a v1 conversation converting at load, with its scope choice carried into the next search;
  - `get_data`, then `describe`, `chart` and `export_data` on the printed pair;
  - current dollars, and a stored-version `get_data`;
  - `derived_dataset_unavailable` for a sum and for a share;
  - a spoken place name refused, naming the member;
  - on one card with a defaulted unit, a places pick, a unit change and a years change.

### Not yet measured

- Route 7's entity lists against v1's menus. Route 7 now reads them from the options door over the dataset's coverage, which a recorded part cannot answer, so the offline projection counts the 43 entity pairs as not evidenced. They are judged on the v2 environment.

### Open for the owner

- A share over a DAC composite such as `ONEDAC2aBilateralAndImputedMultilateral` needs its two series summed, so Studio shows the two series and says the share could not be calculated. Sums, growth, shares and rolling anchors over /v2 versions wait for slice 4.
- Route 5 stores a facet binding to a real node the dataset holds no data under, and route 7 answers 404 on such a dataset: [apis#935](https://github.com/DevelopmentFinanceObservatory/apis/issues/935).
- A unit change on a card that a places pick made posts two route 5 edits, and that card offers no provider chip. Both follow from keeping a default's series off every surface the model reads.
- A converted frame that no pin holds answers 404 with `next` once /api/v1 is removed, so its readers need to rebuild on that answer first.
