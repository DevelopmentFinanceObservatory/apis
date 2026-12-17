# DFO API design review

This review describes the original Development Finance Observatory APIs, the target design and the migration plan. The gate records track implementation separately from that baseline.

**17 December 2026.** [Step 5½](gates/step-5-half.md) checks that readers can reopen a saved result after rollback. Work starts on the open Step 5 branches. The earlier gates remain in order.

**18 December 2026.** Jorge Rivera and Codex have started [Step 6](gates/step-6.md) as a [draft stack](https://github.com/DevelopmentFinanceObservatory/apis/stack/957). The [implementation plan](run/step-6/implementation.md) records the changes after review. Merging waits for the Step 4 and Step 5 gates and Step 5½ checks.

**15 December 2026.** [Step 0](gates/step-0.md) records the measurements and fixture rehearsal. [Step 1](gates/step-1.md) merged into v2. The [fifth comparison](gates/step-1.md#fifth-comparison) reduced reported tokens but increased successful-answer p95 by 574 ms. The owner deferred the memo after the failed gate. It stays off and later gates can proceed independently of it. All five [Step 2](gates/step-2.md) implementation PRs merged into v2. The promotion gate remains open. [Step 3](gates/step-3.md) awaits an owner decision about the analytics consumer. The [15 December step 4 review](reviews/step-4.md) found migration and rollback failures. The [step 4 journey gate](gates/step-4.md) has yet to run. The [step 5 review](reviews/step-5.md) found that replay can accept a wrong dataset. [Step 5](gates/step-5.md) is stopped for owner review. The remaining gates stay in order.

## The short version

The API works and its domain rules are sound. It has three kinds of weight that slow every change and some requests.

- **The contract grew route by route.** 87 operations across five surfaces, three ways to wait for a job, answers that expose 788 fields of engine state, and ids that move when the graph is rebuilt. The consumers compensate, with about 10,000 lines in `ai`, a 6,131-line gateway in the website and recovery ladders in the SDK. One wire change touches four repositories.
- **Latency has an unbounded tail.** The median answer (2.7 s in the engine) sits near its floor. The slow cases have four causes. Graph reads have no bound (30 s recorded). Caches are kept per instance. A new instance does work lazily. An agent makes six to nine serial calls to fetch one dataset.
- **Code that has served its purpose sits in the path.** A publish route with no caller, backfills that have run, about 150 settings nothing sets [measured, 147 to 151], three copies of several rules.

The target keeps the engine and rewrites what callers see:

- **Six concepts under `/v2`:** answer, dataset, version, job, node, component. 19 routes and one agent endpoint, against 87 today. Every question goes to one `POST` route, so no question text travels in a URL. Three more routes wait for a named trigger.
- **One call for data.** A version request returns stored facts in the reply, or a job to wait on. An agent's `get_data` becomes one call.
- **Stable ids.** A dataset id is a hash of its definition and stops moving with graph releases. A version id is a hash of its content, and a derived version's id also hashes the versions it was built from. A definition read back and posted through any SDK gets the same id.
- **Temporary by default.** A built version lasts 30 days. A signed-in caller's component keeps it, and citing it, an explicit act of a signed-in caller, makes it permanent. An expired version returns the request that rebuilds it, and a rebuild of unchanged data returns the same id.
- **Errors that say what to do.** Every failure has one action: `retry`, `fix` or `stop`.
- **API keys as shipped.** The website issues keys from the account panel, and a key is its account's credential on the signed-in tier.
- **What readers use stays.** A feature a consumer acts on today stays in v2's shape. That brings back the answer's alternatives, open axes and licence, party totals and roll-up by level, enrichment columns in files, component history, stated scope and redirects from old ids. `05-target-contract.md` section 10 lists what goes, and why.
- **Bounded cost.** Anonymous callers and guests get small builds, a daily limit and a separate share of the daily ceiling on model spend, so they cannot spend the share of signed-in callers.

The plan is about 63 to 91 conventional engineer-weeks [estimate]. At the measured pace of the team that built today's service it is about eight to twelve weeks of full-time work [estimate], roughly three times the first build. The plan states no calendar time, and has no floor and no launch date. The plan measures elapsed implementation, the lag between an `apis` release and every consumer's release, and the observation windows. The first three to five working days of step 0 go to a thin rehearsal of one question to one chart. Typing is close to free at that pace. Landing every piece on a running service with four consumers is the cost. `07-migration.md` section 15 has the sizes by step. The work is built through pull requests into a `v2` branch in `apis`, `ai`, `website` and `sdk` and read on a separate v2 environment. `v2` merges into `dev` at every passed gate with its settings off, and `/v2` turns on in production once the done checklist is true (`08-implementation.md`).

| Part           | What                                                                                                                                                                                        | Engineer-weeks [estimate] |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| Deletions      | Six removals that pay whatever is decided about `/v2`. One of them goes with step 4's freshness work                                                                                        | 7 to 11                   |
| Step 0         | Bound and hedge graph reads, warm before ready, per-call timings, and an eval gate that can be trusted                                                                                      | 5 to 7                    |
| Core programme | Durable memo, one repository for the contract, identity, the data path with retention starting from one journey end to end, the answer shape, clean-up, then a go or no-go on a public host | 50 to 72                  |

Everything else waits for a trigger that the plan names: OAuth for hosted agents, a rewrite of the component store, generated SDKs, tracing, and a refactor of the Search internals.

## The options

| Option                                      | Engineer-weeks [estimate]     | What it leaves                                                                                   | Risk                                                                       |
| ------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| Do nothing                                  | 0                             | All sixteen problems. Engine p99 stays near 21 s and a wire change costs four repositories       | Consumers keep compensating                                                |
| Deletions and step 0 only                   | 12 to 18                      | The contract, identity, the data path and the answer shape as they are                           | Low. Later fixes land on 87 routes and 788 answer fields                   |
| Core programme (recommended)                | 63 to 91                      | Access policy outside the API (P-07), Search internals (P-12), package boundaries in part (P-13) | Medium. Identity and the eval gate are the hard parts                      |
| Core programme, public host and later items | 63 to 91, plus 30 to 55 later | Search accuracy, which is out of scope                                                           | Medium to high. The API becomes a public trust boundary for the first time |

The recommendation is the deletions, step 0 and the core programme, with the public host at the owner's call and every later item on its trigger. The deletions and step 0 are worth doing whatever is decided about `/v2`. `07-migration.md` section 11 lists the problems and scenarios that every option closes.

## What to read

| If you have        | Read                                                                                    |
| ------------------ | --------------------------------------------------------------------------------------- |
| Ten minutes        | This page, then `02-needs-one-page.md` and `03-problems-one-page.md`                    |
| An hour            | `05-target-contract.md` sections 1 to 4, and `07-migration.md` sections 1, 5, 11 and 14 |
| The build to run   | `08-implementation.md` in full. The owner reads all of it                               |
| A decision to make | The decisions below, with the section that argues every one                             |

| File                        | What it is                                                                                                                                              |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01-current-system.md`      | The system as built: surfaces, stores, jobs, consumers, deployment                                                                                      |
| `02-needs.md`               | Who calls the API and what they need (N-01 to N-15), quality scenarios with current values and targets (Q-01 to Q-17), invariants to preserve, features |
| `03-problems.md`            | Sixteen problems (P-01 to P-16) with evidence, cost and cause. Patterns worth keeping (G-01 to G-16)                                                    |
| `04-state-of-the-art.md`    | The standards the design uses, and which are drafts                                                                                                     |
| `05-target-contract.md`     | The `/v2` contract: rules, routes, shapes, worked journeys, limits, errors, what is dropped from today                                                  |
| `06-target-architecture.md` | Units, stores, retention, builds, answers, limits, edge, modules, performance budgets with arithmetic, cost, risks                                      |
| `07-migration.md`           | Deletions, step 0, the core programme step by step, later items with triggers, options appraisal, the first four weeks                                  |
| `08-implementation.md`      | How v2 is built: the `v2` branch, the v2 environment, the two kinds of change, gate merges into `dev`, the done checklist, and the turning-on releases  |
| `appendix-a-disposition.md` | Where today's 87 routes, 73 features, 488 conformance clauses and invariants go                                                                         |
| `appendix-c-codes.md`       | The `/v2` code, status and action for all 140 of today's problem codes                                                                                  |
| `experiments/`              | Eight experiments on the target's riskiest assumptions, with scripts and results. Start with its `README.md`                                            |
| `evidence/`                 | Nineteen evidence notes (A1 to A19) and the mechanical measures behind them                                                                             |
| `proposals/`                | Three independent designs the target was drawn from. They predate the review round                                                                      |
| `reviews/`                  | Nine reviews of the target and the rulings on them                                                                                                      |
| `run/`                      | Working notes: the brief with the owner's decisions verbatim, the plan, consultant records. The `derisk-` files are the same for the experiments        |

## How far to trust it

**Evidence.** Code, tests, git history, the infrastructure repository and the four consumer repositories were read directly. Product analytics were read but weighed lightly, because the platform is about ten weeks old. Cloud Logging and Langfuse could not be read, so production latency by stage is inferred from code paths and recorded measurements. Three questions rest on that gap and are flagged where they matter. Do 30 s graph reads happen in production or only in dev? How long does a new instance take to start? The 61 to 90 s on record for dev is a code comment with no method. Does anyone outside the team call the API?

**Numbers.** Every number in 05 to 07 is marked [M] measured, [E] estimated or [A] assumed. Latency targets are provisional until step 0 records per-call timings. Effort ranges are sums of estimated parts and are no firmer than the parts.

**Checks on the design.** `reviews/` has nine reviews of the target and the rulings on them, and `reviews/threat-model.md` lists the hardening items the public host is checked against. `experiments/README.md` gives the results of eight experiments on identity, rebuilds, inline builds, the answer shape, the platform, the eval gate, start time and freshness, and what needs production data to settle. In the contract trial, agents used the seven tools against a mock of the contract on sixteen tasks. Eleven tasks passed on every scored run, and the faults in the other five were in the tool text. Developer-role agents reached the pass line on all three quickstart tasks. Every step and deletion in the plan was checked against the code of `apis` and the four consumers.

**How it is built.** The file format is named in the URL. Answers are served from a memo at the origin, shared by every instance. Small builds run in the API process and share one job state machine and one recovery with worker builds. The website is the one issuer of tokens and keys. Today's databases and buckets stay as they are. Every live component has a `hold` row on the version it draws, takedown walks references from the withdrawn version, and spend is reserved before every model call. Consumers release one at a time, in the order their pins force.

**What stays open.** The core programme leaves three problems for later items. Access policy stays outside the API (P-07) until the public host. The Search orchestration functions keep their size (P-12) until the trigger or review date. Package boundaries (P-13) are fixed in part. `appendix-a-disposition.md` traces all 87 of today's routes and 73 features to the target. None is left without a home, and it ends with the list of what goes, what changes and what waits, as in `05-target-contract.md` section 10.

## Decisions for the owner

The one register of owner decisions, decided and open, is `07-migration.md` section 14. It has 48 decided and 8 open, and gives every open decision the step that needs it and a recommended starting value. Among those decided on 12 and 13 December 2026:

- **The public host** opens as the last core step, in a light form: anonymous callers, website-issued tokens for writes, and API keys verified by `api`. A go or no-go check sits in front of it.
- **The id prefix stays `spec_`**, with a new identity version that is recorded with the definition. The concept is called a dataset. A version 1 id redirects to its version 2 id where one maps.
- **Keeping a version needs a signed-in caller.** The periods are 30 days for versions and 12 months for definitions.
- **The edge serves cached routes to every caller,** with or without a token. A cached route returns the same body to everyone, and an edge hit is neither authenticated nor counted.
- **Freshness windows.** A dataset from base Data Commons or UN System sources goes stale 24 hours after it was last checked. A DFO dataset goes stale 7 days after it was last checked, which catches edits made to the graph without an import.
- **The website draws its preview chart from the version**, after the answer. That means a build for every definite answer it shows.
- **The work is built on a `v2` branch and merges into `dev` at every passed gate, with its settings off.** Every `/v2` route group is unreachable in production until its setting turns on. The deletions and step 0's measurement land on `dev` as today. `08-implementation.md` gives the rules.
- **A new definition leaves party totals out,** the website cites every bundle a visitor downloads, and the v2 environment runs on a production clone scrubbed of sessions, OAuth tokens and key secrets.
- **Search's answer state freezes from the `v2` cut,** so the recorded eval bank stays valid on both branches.
- **The design documents stay on the design branch.** A gate's record and the done checklist are pull request descriptions.
- **Reuse a passing check when its inputs are unchanged.** Authors run focused tests as they work. The final implementation needs full CI coverage before merge. Section 7 of `08-implementation.md` sets the schedule for replay, live evals and rehearsals.

The open decisions, with what every one covers and when it is needed, are in the same register, `07-migration.md` section 14.

## The first four weeks

- **Week 1.** Run the day-one queries: keys by account, 30 days of requests by route and caller, slow graph reads. Delete the publish route and lift the FastAPI cap.
- **Weeks 2 and 3.** The remaining deletions, apart from the guides and `graph_generation`. In week 2 the nightly eval's records become step 0's trend. Step 0 starts in week 3 with the thin rehearsal, the per-call log line and the recording of a full model and data bank for the eval gate.
- **Week 4.** Guides as files. `graph_generation` goes with step 4's freshness work.

`07-migration.md` section 12 gives the split between two engineers.

## Terms

| Term        | Meaning                                                                                                                                        |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Answer      | What a question returns: one or more parts that name a dataset or give the reason there is none                                                |
| Dataset     | A definition of data (measure, places, periods, breakdowns). It has no rows                                                                    |
| Version     | The rows a dataset produced at one build, with stored facts                                                                                    |
| Job         | A build that outlived its request                                                                                                              |
| Node        | An entry in the knowledge graph: a place, source, indicator or grouping                                                                        |
| Component   | A saved chart, table, source block or page. Saving one keeps the version it shows. A citation is a `source` component made with `"cite": true` |
| Core, later | In the first programme, or waiting for a named trigger                                                                                         |
| Step 0      | Latency and eval-gate work on today's contract, before any `/v2` route                                                                         |
| Memo        | Stored answers in Postgres, shared by every instance                                                                                           |
| Eval gate   | The corpus of questions (671 at commit `5ec3231f`) that checks Search behaviour before a merge                                                 |
