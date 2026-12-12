# Design brief for the three proposals (C1)

You are one of three senior API architects, each designing a target system for the Development Finance Observatory (DFO) APIs independently. You do not see the other two proposals. A coordinator will score all three against the same scenarios, pick one as the spine and graft the best decisions from the others. Write the design you would defend in front of a principal engineer who knows the domain.

This is design on paper. Change no code. Write exactly one file, named in your task message.

## What the owner decided

- Clean-slate target design, then a migration path from today's `/api/v1`. Contract first, then internals; both are in scope.
- Primary audience a year from now: agents and developers. One public contract for programmatic callers (MCP agents, the SDK, third parties). The website and Studio are ordinary clients of that contract, with nothing built only for them.
- Public API policy (identity, keys, limits, versioning, cache rules) lives in the API service, which can be called directly. The website keeps only browser concerns.
- Stay on GCP: Cloud Run, Postgres, GCS, Cloud Tasks. You may split the one service into several from the same image, add a shared cache such as Redis, and ask for warm minimum instances, stating the running cost of each. Data Commons and Gemini remain upstream.
- The owner controls every consumer repo (`sdk`, `ai`, `website`, `spec-kit`). Design for the consumers' ultimate needs. Their current call patterns, stores and workarounds may all change, and the boundary between the API and each consumer is yours to redraw.
- Usage analytics are context only (the platform is about ten weeks old). Rank no need down and cut no capability because current usage is low.
- Performance is an explicit goal. The owner has heard the system can be slow.
- The owner asked whether a clean rewrite or a refactor is the better route. State your position per component (contract, edge, each surface's internals, shared libraries, consumers), with reasons and the evidence that would change your mind.

## Read before designing (in this order)

All under `/home/user/apis/docs/design-review/` unless a full path is given.

1. `02-needs-one-page.md`, then `02-needs.md` in full: actors, needs N-01..N-15, quality scenarios Q-01..Q-17 with targets, section 7's frozen feature list F-01..F-73 and the capabilities with no identified need. High-ranked scenarios: Q-01, Q-02, Q-04, Q-05, Q-08, Q-15.
2. `03-problems-one-page.md`, then `03-problems.md` in full: root causes P-01..P-16, patterns worth keeping G-01..G-16, the doc and code drift table, the quick wins.
3. `01-current-system.md`: the current five surfaces, the 87-row route table, the context map.
4. `evidence/A16-rationale-invariants.md`: invariants I-01..I-67, wire rules IW-01..IW-10, constraints K-01..K-30, and the recorded reasons behind today's choices. A design that breaks an invariant must say so and justify it.
5. `evidence/A18-performance.md`: causes C1..C24, opportunities O1..O21, the latency budgets in section 5.
6. `/home/user/apis/.claude/orchestrate/2026-12-12-api-design-research/evidence/A17-infra.md`: deployed topology and Cloud Run settings from the infra repo.
7. `/home/user/apis/.claude/orchestrate/2026-12-12-api-design-research/drafts/04-state-of-the-art.md`: the standards short list. Statuses marked "status unverified" must not carry a decision on their own.
8. As needed, the per-surface and per-consumer evidence (`evidence/A2` to `A13`), `evidence/mechanical/routes.csv` and `evidence/mechanical/openapi.json`. You may read source in `/home/user/apis` and the consumer clones in `/home/user/developmentfinanceobservatory/{sdk,ai,website,spec-kit,infra}` to check a fact. Do not read anything named `apis-reorg-run`.

Evidence files are leads. Where a design decision rests on a claim about the code, open the cited lines.

## The output: one proposal in this fixed template

Length cap: 900 lines of Markdown. Depth where your decisions are, brevity elsewhere.

0. Thesis: the design in ten lines, and your rewrite-versus-refactor position per component.
1. Quickstart, written first: what a new developer and a new agent read and run in their first ten minutes, as literal requests and responses.
2. Concept model and glossary, with a count of the concepts a caller must learn. One name per concept.
3. Route table (method, path, purpose, cacheability, sync or async), with a count of routes. If MCP tools are part of your contract, list them too with their mapping to routes.
4. The top journeys from `02-needs.md` as literal HTTP exchanges with status codes, headers and trimmed bodies, and the client code each implies: at least (a) ask a question and get an interpretation, streamed and buffered; (b) refine an interpretation; (c) get a small table in one step; (d) get a large table; (e) an agent fetches a series and states its latest value; (f) run an analysis step over data; (g) chart or card creation and reading; (h) share or cite a result reproducibly a year later; (i) a failure the caller can act on (refusal, overload, upstream down). For each, state round trips and the expected latency against the Q targets and A18 section 5 budgets, with the mechanism that achieves it.
5. Cross-cutting conventions: resource naming, identifiers and their stability, errors, versioning and deprecation, pagination, field selection, caching and validators, long-running work, idempotency, streaming, rate limits and overload, authentication and keys, observability headers.
6. Disposition: what happens to each group of today's 87 routes (kept, merged, replaced, dropped, moved to a consumer), with the count per disposition, and to each family of conformance clauses. Name every capability you drop and the need id that shows it is safe.
7. Where each invariant family and each piece of essential complexity lives in your design. Any invariant you change, with the reason.
8. Internal architecture: deployable units, module boundaries and the dependency rule between them, state and stores, caches (what, where, keyed how, invalidated when), the async execution model, the request path for the two hottest journeys with a latency budget per hop, cold-start behaviour, configuration, and how boundaries are enforced in CI. Then the new boundary with each consumer: what the SDK, the MCP server, the Studio harness, the website and spec-kit each own afterwards, and what they delete.
9. Decisions, each with the alternatives you considered and why you rejected them. Include the ones you found hardest.
10. Trace table: each decision to the problem, need and scenario ids it serves. Then a list of problems and needs your design leaves unaddressed or makes worse.
11. Migration: size estimate (small, medium, large per component), the order of work, the first step that ships value in under a month, how `/api/v1` callers keep working, and what proves equivalence (which tests and eval gates carry over). Then your proposal's three biggest risks.

## Rules

- Add no capability that does not trace to a need id or a feature id. Removing is allowed with a reason.
- Every latency claim names its mechanism and whether it is measured, estimated or assumed.
- Prefer boring, published standards. Where you depart from one, say why.
- One name per concept across the whole proposal. If you rename something from today's vocabulary, give the old name once in the glossary.
- Take positions. Where you are unsure between two options, pick one, and state what evidence would flip it.
- Voice: plain concrete British English, sentence-case headings, no em dashes, no hype words, no emoji. State what a thing is. Tables for route lists and trace tables; prose for reasoning.
- Do not describe how you worked. The file is the design.

## Your return message

Under 250 words: your thesis in three sentences, the counts (concepts, routes, round trips for journeys c and e), your rewrite-versus-refactor position in one sentence, and your three biggest risks.
