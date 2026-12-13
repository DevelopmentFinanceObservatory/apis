# DFO API design review

A review of the Development Finance Observatory APIs as they stand, and a target design with a plan to reach it. Nothing in the service was changed. This folder is the whole output.

## The short version

The API works and its domain rules are sound. It has three kinds of weight that slow every change and some requests.

- **The contract grew route by route.** 87 operations across five surfaces, three ways to wait for a job, answers that expose 788 fields of engine state, and ids that move when the graph is rebuilt. The consumers compensate, with about 10,000 lines in `ai`, a 6,131-line gateway in the website and recovery ladders in the SDK. One wire change touches four repositories.
- **Latency has an unbounded tail.** The median answer (2.7 s in the engine) sits near its floor. The slow cases have four causes. Graph reads have no bound (30 s recorded). Caches are kept per instance. A new instance does work lazily. An agent makes six to nine serial calls to fetch one dataset.
- **Code that has served its purpose sits in the path.** A publish route with no caller, backfills that have run, 156 settings nothing sets, three copies of several rules.

The target keeps the engine and rewrites what callers see:

- **Six concepts under `/v2`:** answer, dataset, version, job, node, component. 19 routes and one agent endpoint, against 87 today. Every question goes to one `POST` route, so no question text travels in a URL. Six more routes wait for a named trigger.
- **One call for data.** A version request returns stored facts in the reply, or a job to wait on. An agent's `get_data` becomes one call.
- **Stable ids.** A dataset id is a hash of its definition and stops moving with graph releases. A version id is a hash of its content, and a derived version's id also hashes the versions it was built from.
- **Temporary by default.** A built version lasts 30 days. A signed-in caller's component keeps it, and citing it, an explicit act of a signed-in caller, makes it permanent. An expired version returns the request that rebuilds it, and a rebuild of unchanged data returns the same id.
- **Errors that say what to do.** Every failure has one action: `retry`, `fix` or `stop`.
- **API keys as shipped.** The website issues keys from the account panel, and a key is its account's credential on the signed-in tier.
- **What readers use stays.** A feature a consumer acts on today stays in v2's shape. That brings back the answer's alternatives, open axes and licence, party totals and roll-up by level, enrichment columns in files, component history, stated scope and redirects from old ids. `05-target-contract.md` section 10 lists what goes, and why.
- **Bounded cost.** Anonymous callers and guests get small builds, a daily limit and a separate share of the daily ceiling on model spend, so they cannot spend the share of signed-in callers.

The plan is about 63 to 91 conventional engineer-weeks [estimate], nine to thirteen months for two engineers. At the measured pace of the team that built today's service it is about eight to twelve weeks of full-time work [estimate], roughly three times the first build. Calendar time is an unmeasured estimate, with no floor and no launch date. The plan measures elapsed implementation, the lag between an `apis` release and every consumer's release, and the observation windows. The first three to five working days of step 0 go to a thin rehearsal of one question to one chart. Typing is close to free at that pace. Landing every piece on a running service with four consumers is the cost. `07-migration.md` section 15 has the sizes by step. The sizes predate the journey-first order of the data path and the design changes that came with it, and are re-forecast from the first journey.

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

**Review.** The target was reviewed nine ways before this version. A consultant who knew the design history reviewed it. A disposition traced everything the API does today, row by row. A walkthrough tested every quality scenario. Two reviews were adversarial and two looked for over-engineering. Two used the ponytail method, one on the design and one on today's code. `reviews/rulings.md` records the findings, where the reviews disagreed, what was taken and what was left, with reasons. The review round cut the plan from 40 to 90 engineer-weeks to 30 to 50 and the contract from 27 routes to 20. It also changed the design in substance: format in the URL, answers served from an origin memo, small builds kept in the API process, one token issuer, and no database or bucket merge.

**Experiments.** Eight experiments then tested the assumptions most likely to force a change once building starts: identity, rebuilds, inline builds, the answer shape, the platform, the eval gate, start time and freshness. The shape of the design survived. Three mechanisms failed as written and were replaced: how a stored version is known to be out of date, how the eval gate replays, and which fields the answer has. The estimate rose from 30 to 50 engineer-weeks to 40 to 62. `experiments/README.md` has the results, and what needs production data to settle.

**Trial.** An OpenAPI document and a mock of the contract were then built, and agents tried the seven tools on sixteen tasks. Eleven tasks passed on every scored run. The faults in the other five were in the tool text, and reworded text fixed the four that were retried. Developer-role agents reached the pass line on all three quickstart tasks. The contract kept its six concepts and twenty routes and gained the tested wording, tool input schemas and a fuller quickstart.

**Claim check.** Every step and deletion in the plan was then checked against the code of `apis` and the four consumers. Most steps had dependants the plan had not named. Consumers release one at a time in the order their pins force, one deletion was deferred and one dropped. A cold read of the contract against its sibling documents removed thirteen contradictions. A threat model of the public surface found fifteen threats, and the design adopts its hardening list, a spend ceiling split by tier and guests on the anonymous tier (`reviews/threat-model.md`). The estimate rose from 40 to 62 engineer-weeks to 63 to 91.

**Independent review.** An independent review of the design led to seven changes. They are the identity round-trip rule, the derived version id that hashes its inputs, shared recovery for inline builds, and a `hold` row for every live component. They are also withdrawal by reference, spend written before a model call, and the single `POST` entry point for answers, which leaves 19 routes.

**What stays open.** The core programme leaves three problems for later items. Access policy stays outside the API (P-07) until the public host. The Search orchestration functions keep their size (P-12) until the trigger or review date. Package boundaries (P-13) are fixed in part. `appendix-a-disposition.md` traces all 87 of today's routes and 73 features to the target. None is left without a home, and it ends with the list of what goes, what changes and what waits, as in `05-target-contract.md` section 10.

## Decisions for the owner

The one register of owner decisions, decided and open, is `07-migration.md` section 14. It gives every open decision the step that needs it and a recommended starting value. Among those decided on 12 December 2026:

- **The public host** opens as the last core step, in a light form: anonymous callers, website-issued tokens for writes, and API keys verified by `api`. A go or no-go check sits in front of it.
- **The id prefix stays `spec_`**, with a new identity version that is recorded with the definition. The concept is called a dataset. A version 1 id redirects to its version 2 id where one maps.
- **Keeping a version needs a signed-in caller.** The periods are 30 days for versions and 12 months for definitions.
- **The edge serves cached routes to every caller,** with or without a token. A cached route returns the same body to everyone, and an edge hit is neither authenticated nor counted.
- **Freshness windows.** A dataset from base Data Commons or UN System sources goes stale 24 hours after it was last checked. A DFO dataset goes stale 7 days after it was last checked, which catches edits made to the graph without an import.
- **The website draws its preview chart from the version**, after the answer. That means a build for every definite answer it shows.

The open decisions, with what every one covers and when it is needed, are in the same register, `07-migration.md` section 14.

## The first four weeks

- **Week 1.** Run the day-one queries: keys by account, 30 days of requests by route and caller, slow graph reads. Delete the publish route and lift the FastAPI cap.
- **Weeks 2 and 3.** The remaining deletions, apart from the guides and `graph_generation`. The nightly gate starts as a trend in week 2. Step 0 starts in week 3 with the thin rehearsal, the per-call log line and the recording of a full model and data bank for the eval gate.
- **Week 4.** Guides as files. `graph_generation` goes with step 4's freshness work.

`07-migration.md` section 12 gives the split between two engineers.

## Terms

| Term        | Meaning                                                                                         |
| ----------- | ----------------------------------------------------------------------------------------------- |
| Answer      | What a question returns: one or more parts that name a dataset or give the reason there is none |
| Dataset     | A definition of data (measure, places, periods, breakdowns). It has no rows                     |
| Version     | The rows a dataset produced at one build, with stored facts                                     |
| Job         | A build that outlived its request                                                               |
| Node        | An entry in the knowledge graph: a place, source, indicator or grouping                         |
| Component   | A saved chart, table, source citation or page. Saving one keeps the version it shows            |
| Core, later | In the first programme, or waiting for a named trigger                                          |
| Step 0      | Latency and eval-gate work on today's contract, before any `/v2` route                          |
| Memo        | Stored answers in Postgres, shared by every instance                                            |
| Eval gate   | The corpus of 671 questions that checks Search behaviour before a merge                         |
