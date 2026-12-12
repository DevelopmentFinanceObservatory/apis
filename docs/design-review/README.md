# DFO API design review

A review of the Development Finance Observatory APIs as they stand, and a target design with a plan to reach it. Nothing in the service was changed. This folder is the whole output.

## The short version

The API works and its domain rules are sound. It has three kinds of weight that slow every change and some requests.

- **The contract grew route by route.** 87 operations across five surfaces, three ways to wait for a job, answers that expose 788 fields of engine state, and ids that move when the graph is rebuilt. The consumers compensate, with about 10,000 lines in `ai`, a 6,131-line gateway in the website and recovery ladders in the SDK. One wire change touches four repositories.
- **Latency has an unbounded tail.** The median answer (2.7 s in the engine) sits near its floor. The slow cases have four causes. Graph reads have no bound (30 s recorded). Caches are kept per instance. A new instance does work lazily. An agent makes six to nine serial calls to fetch one dataset.
- **Code that has served its purpose sits in the path.** A publish route with no caller, backfills that have run, 156 settings nothing sets, three copies of several rules.

The target keeps the engine and rewrites what callers see:

- **Six concepts under `/v2`:** answer, dataset, version, job, node, card. 20 routes and one agent endpoint, against 87 today. Six more routes wait for a named trigger.
- **One call for data.** A version request returns stored facts in the reply, or a job to wait on. An agent's `get_data` becomes one call.
- **Stable ids.** A dataset id is a hash of its definition and stops moving with graph releases. A version id is a hash of its content.
- **Temporary by default.** A built version lasts 30 days. Saving a card on it keeps it. An expired version returns the request that rebuilds it, and a rebuild of unchanged data returns the same id.
- **Errors that say what to do.** Every failure has one action: `retry`, `fix` or `stop`.
- **Bounded cost.** Anonymous callers get small builds, a daily limit and a global ceiling on model spend.

The plan is about 30 to 50 engineer-weeks [estimate], four to seven months for two engineers:

| Part           | What                                                                                                                                                   | Engineer-weeks [estimate] |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------- |
| Deletions      | Eight removals that pay whatever is decided about `/v2`                                                                                                | 6 to 9                    |
| Step 0         | Bound and hedge graph reads, warm before ready, per-call timings, and an eval gate that can be trusted                                                 | 3 to 5                    |
| Core programme | Durable memo, one repository for the contract, identity, the data path with retention, the answer shape, clean-up, then a go or no-go on a public host | 21 to 36                  |

Everything else waits for a trigger that the plan names: API keys, OAuth for hosted agents, a rewrite of the card store, generated SDKs, tracing, and a refactor of the Search internals.

## The options

| Option                                      | Engineer-weeks [estimate]     | What it leaves                                                                                   | Risk                                                                   |
| ------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| Do nothing                                  | 0                             | All sixteen problems. Engine p99 stays near 21 s and a wire change costs four repositories       | Consumers keep compensating                                            |
| Deletions and step 0 only                   | 9 to 15                       | The contract, identity, the data path and the answer shape as they are                           | Low. Later fixes land on 87 routes and 788 answer fields               |
| Core programme (recommended)                | 30 to 50                      | Access policy outside the API (P-07), Search internals (P-12), package boundaries in part (P-13) | Medium. Identity and the eval gate are the hard parts                  |
| Core programme, public host and later items | 30 to 50, plus 30 to 55 later | Search accuracy, which is out of scope                                                           | Medium to high. The API becomes a public trust boundary for the first time |

The recommendation is the deletions, step 0 and the core programme, with the public host at the owner's call and every later item on its trigger. The deletions and step 0 are worth doing whatever is decided about `/v2`. `07-migration.md` section 11 lists the problems and scenarios that every option closes.

## What to read

| If you have        | Read                                                                                    |
| ------------------ | --------------------------------------------------------------------------------------- |
| Ten minutes        | This page, then `02-needs-one-page.md` and `03-problems-one-page.md`                    |
| An hour            | `05-target-contract.md` sections 1 to 4, and `07-migration.md` sections 1, 5, 11 and 14 |
| A decision to make | The decisions below, with the section that argues every one                               |

| File                        | What it is                                                                                                                                              |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01-current-system.md`      | The system as built: surfaces, stores, jobs, consumers, deployment                                                                                      |
| `02-needs.md`               | Who calls the API and what they need (N-01 to N-15), quality scenarios with current values and targets (Q-01 to Q-17), invariants to preserve, features |
| `03-problems.md`            | Sixteen problems (P-01 to P-16) with evidence, cost and cause. Patterns worth keeping (G-01 to G-16)                                              |
| `04-state-of-the-art.md`    | The standards the design uses, and which are drafts                                                                                                     |
| `05-target-contract.md`     | The `/v2` contract: rules, routes, shapes, worked journeys, limits, errors, what is dropped from today                                                  |
| `06-target-architecture.md` | Units, stores, retention, builds, answers, limits, edge, modules, performance budgets with arithmetic, cost, risks                                      |
| `07-migration.md`           | Deletions, step 0, the core programme step by step, later items with triggers, options appraisal, the first four weeks                                  |
| `appendix-a-disposition.md` | Where today's 87 routes, 73 features, 488 conformance clauses and invariants go                                                               |
| `appendix-c-codes.md`       | The `/v2` code, status and action for all 140 of today's problem codes                                                                                 |
| `evidence/`                 | Nineteen evidence notes (A1 to A19) and the mechanical measures behind them                                                                             |
| `proposals/`                | Three independent designs the target was drawn from. They predate the review round                                                                      |
| `reviews/`                  | Nine reviews of the target and the rulings on them                                                                                                      |
| `run/`                      | Working notes: the brief with the owner's decisions verbatim, the plan, consultant records                                                              |

## How far to trust it

**Evidence.** Code, tests, git history, the infrastructure repository and the four consumer repositories were read directly. Product analytics were read but weighed lightly, because the platform is about ten weeks old. Cloud Logging and Langfuse could not be read, so production latency by stage is inferred from code paths and recorded measurements. Three questions rest on that gap and are flagged where they matter. Do 30 s graph reads happen in production or only in dev? Why does a new instance take 61 to 90 s to start in dev? Does anyone outside the team call the API?

**Numbers.** Every number in 05 to 07 is marked [M] measured, [E] estimated or [A] assumed. Latency targets are provisional until step 0 records per-call timings. Effort ranges are sums of estimated parts and are no firmer than the parts.

**Review.** The target was reviewed nine ways before this version. A consultant who knew the design history reviewed it. A disposition traced everything the API does today, row by row. A walkthrough tested every quality scenario. Two reviews were adversarial and two looked for over-engineering. Two used the ponytail method, one on the design and one on today's code. `reviews/rulings.md` records the findings, where the reviews disagreed, what was taken and what was left, with reasons. The review round cut the plan from 40 to 90 engineer-weeks to 30 to 50 and the contract from 27 routes to 20. It also changed the design in substance: format in the URL, answers served from an origin memo, small builds kept in the API process, one token issuer, and no database or bucket merge.

**What stays open.** The core programme leaves three problems for later items. Access policy stays outside the API (P-07) until the public host. The Search orchestration functions keep their size (P-12) until the trigger or review date. Package boundaries (P-13) are fixed in part. `appendix-a-disposition.md` traces all 87 of today's routes and 73 features to the target. None is left without a home, and it ends with the list of what the design drops on purpose.

## Decisions for the owner

`07-migration.md` section 14 argues all nine, and the section named adds detail.

1. **The public host.** Open `api.developmentfinance.org` as the last core step, in a light form (anonymous callers, website-issued tokens for writes, no keys), or defer it until an outside caller appears. With it, the agent tools move into the API and about 20,000 lines leave `ai`. Without it, the API stays private behind the website. (`06-target-architecture.md` section 9)
2. **The name.** `dataset` with a `ds_` prefix, or keep `spec_` with a new identity version. Recommendation: `ds_`. Every id changes with the identity fix, and a new prefix makes old and new ids impossible to confuse. Data Commons uses "dataset" for a different thing. (`05-target-contract.md` section 11)
3. **Retention.** The periods (30 days for versions, 12 months for definitions) and whether keeping needs a signed-in caller. Recommendation: it does. (`05-target-contract.md`, Retention)
4. **Model spend.** The daily ceiling, and whether answering from the memo alone is the right behaviour once it is reached.
5. **Hosted agent clients.** Anonymous with a small card limit per address, or OAuth once a hosted client needs to act as a user.
6. **Postgres.** Whether to pay for high availability (about double the instance) before the memo sits on the answer path, and the recovery targets.
7. **The v1 freeze date**, once the day-one queries are in.
8. **The Graph Explorer's model and checks.** Whether they are ever public.
9. **Takedown and account deletion.** Who may order a takedown, and what happens to a deleted account's cards.

## The first four weeks

- **Week 1.** Run the day-one queries: keys by account, 30 days of requests by route and caller, slow graph reads. Delete the publish route and lift the FastAPI cap.
- **Weeks 2 and 3.** The remaining deletions.
- **Week 4.** Guides as files. Start step 0 with the per-call log line and the recording of a full model and data bank for the eval gate.

`07-migration.md` section 12 gives the split between two engineers.

## Terms

| Term        | Meaning                                                                                   |
| ----------- | ----------------------------------------------------------------------------------------- |
| Answer      | What a question returns: one or more parts that name a dataset or give the reason there is none |
| Dataset     | A definition of data (measure, places, periods, breakdowns). It has no rows             |
| Version     | The rows a dataset produced at one build, with stored facts                               |
| Job         | A build that outlived its request                                                         |
| Node        | An entry in the knowledge graph: a place, source, indicator or grouping                   |
| Card        | A saved chart, table, source citation or page. Saving one keeps the version it shows      |
| Core, later | In the first programme, or waiting for a named trigger                                    |
| Step 0      | Latency and eval-gate work on today's contract, before any `/v2` route                    |
| Memo        | Stored answers in Postgres, shared by every instance                                      |
| Eval gate   | The corpus of 671 questions that checks Search behaviour before a merge                   |
