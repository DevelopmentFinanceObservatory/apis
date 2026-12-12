# Brief: API design and architecture research

## Request (verbatim)

> I would like you to /one-data-coding:orchestrate research, using the right and best methodologies you can come up with, to consider the overall design and architecture of all our APIs.
> They developed quite orgnically based on need, rather than first having designed the system, understanding the problems and needs, and then coming up with the solutions. They may have some good patterns and designs in them, but they may also have confusing, duplicated logic, hard to mantain patterns, and may generally not reflect the absolutely best designs for APIs and the state of the art.
> So I would like you to think through how you'd organise this project. The goal isn't for you to lead the execution (at least not yet). It really is for you to first work on definition the problems, needs, features that are needed, and then - in the spririt of how the best software engineering should be done - work carefully to design the best, most performant, most intuitive, most elegantily and seniorly designed system on the other side.

## Answers the user gave before the run

- Scope: design the five HTTP surfaces in `DevelopmentFinanceObservatory/apis`. Read `sdk`, `ai`, `website` and `spec-kit` as evidence of what consumers need.
- Compatibility: clean slate. Design the best system as if starting today, then map a migration path from `/api/v1`.
- Depth: contract first (the API as clients see it), then the internal architecture that serves it. Both are in scope.
- Consumers can change (added by the user mid-run, verbatim): "Also to note as you see the other repos as consumers. We should be open to the ideas that there may be better ways for them to consume things. So we should think about their ultimate needs, not about how they consume it now. We're in control of all repos, so modifying things is certainly a possibility". Consequence: the needs statement describes what each consumer's own users are trying to do, independent of today's routes. How a consumer calls the API today is evidence of friction, and is no constraint on the design. The design may move logic across repo boundaries (into or out of the SDK, the MCP server, the website gateway, spec-kit) and may propose changes to those repos.
- Usage analytics carry little weight (added by the user mid-run, verbatim): "also keep in mind that the platform is quite new, so don't over index on what analytics are showing us. It's important context, so good that you're studying, but do keep in mind that right now it's not the most informative". Consequence: the A15 numbers are context. No need is ranked down and no capability is cut because its current usage is low (for example the 17 downloads). Latency measurements stay usable as measurements. Needs rank on what each consumer is for, the owner's priorities and the structural evidence.
- Performance is an explicit goal (added by the user mid-run, verbatim): "yes and in the process you may discover how to make the APIs more performant and reduce that latency, that would be great, we have heard in some cases the system can be quite slow". Consequence: slice A18 builds a latency anatomy of the hot journeys and a ranked list of causes and opportunities. Latency scenarios (Q-01, Q-02, Q-15) rank high unless the owner says otherwise. The design states its latency budget per journey.
- `apis-reorg-run` is an unrelated behaviour-preserving refactor. Do not read it.

## Dials in force

- This is a research and design run. No production code changes. The "build" slices are research and writing slices.
- Research agents: Sonnet (`Explore` or `general-purpose` with `model: "sonnet"`).
- Design proposals: Opus at medium.
- Consultant: default (Opus).
- Plan gate: show the plan, then proceed.
- Commits: commit the deliverables on `cc/festive-bardeen-ga77ab` and push. No pull request unless asked.
- Review depth: no code diff, so `/code-review` does not apply. The review step is an adversarial read of the design by the consultant, and `writing-editor` on the deliverables.

## What scoping established

- Repo `apis` at `/home/user/apis` (branch `cc/festive-bardeen-ga77ab`, cut from `dev` at `5ec3231`). Created 2026-10-02, so about ten weeks old. 216 open issues. The local clone is shallow (50 commits).
- One FastAPI service, one container image, five surfaces mounted on a shared platform (`packages/dfo-data-tools/src/dfo_platform`), composed in `src/dfo_apis/app.py`.
- Size in Python lines: `src/search` 171,000 (of which `engine` 135,000), `src/datasets_api` 85,000 (66,000 in 100-odd top-level modules), `src/graph_api` 14,000, `src/presentation_api` 7,400, `src/skills_api` 1,100, stores and registry about 10,000, `packages/dfo-data-tools` 120,000 across 16 packages, `packages/dfo-analysis-engine` 21,000. Tests are 798,000 lines in 1,612 files.
- Existing contract discipline: RFC 9457 problem details, a code registry served at `/codes/{code}`, per-surface `healthz`, `capabilities` and `json-schema` routes, conformance documents in `docs/conformance-*.md`, a client contract pinned to spec-kit (`tests/contract/test_client_contract.py`), an eval gate for Search, invariant grids.
- Docs to read first: `README.md`, `docs/reference.md`, `docs/development.md`, `docs/guide/*.md`, each package's `README.md` under `src/`, `deploy/README.md`.
- Consumer clones (read-only, shallow): `/home/user/developmentfinanceobservatory/{sdk,ai,website,spec-kit}`.
- Local guidance: the repo's `.claude/settings.json` runs a prose linter (vale) on every `Edit` and `Write`.

## Deliverables

Committed under `docs/design-review/` (outside the published docs site, whose `docs_dir` is `docs/guide`):

1. `01-current-system.md` — how the system works today, as evidence.
2. `02-needs.md` — who the API serves, their jobs, and the quality attributes that matter.
3. `03-problems.md` — problem register, each entry with evidence and severity, plus the patterns worth keeping.
4. `04-state-of-the-art.md` — the external standards and comparable APIs the design is judged against.
5. `05-target-contract.md` — the target external API.
6. `06-target-architecture.md` — the target internal architecture.
7. `07-migration.md` — the path from `/api/v1`, in outline.
8. `README.md` — the summary and the decisions left to the user.

Raw evidence files from the research agents are kept in `docs/design-review/evidence/`.

## Owner checkpoint answers (B5, 2026-12-12)

- **Primary audience in a year**: agents and developers first. One public contract for programmatic callers (MCP agents, the SDK, third-party developers). The website and Studio are ordinary clients of that contract, with nothing built only for them.
- **Public edge**: public API policy (identity, keys, limits, versioning, cache rules) lives in the API service, which can be called directly. The website keeps only browser concerns (cookies, guest allowances).
- **Infrastructure**: stay on the GCP stack (Cloud Run, Postgres, GCS, Cloud Tasks). Additions allowed, each with its running cost stated: splitting the one service into several from the same image, a shared cache such as Redis, warm minimum instances. Data Commons and Gemini stay as upstream services.
- **Infra repo**: may be read, read-only.
- **Quality ranks**: no objection raised to the proposed high ranks (Q-01, Q-02, Q-04, Q-05, Q-08, Q-15). Treat as confirmed.
- Not asked, left to the designs and listed as owner decisions in the final README: how long `/api/v1` must keep working, version retention, LLM cost ceiling, whether Graph Explorer and Skills routes are public.

## Owner question during Stage C (2026-12-12)

"based on your explorations etc, would it almost be easier to do a clean rewrite? or would be be better to do a refactor?"

Coordinator's answer given: rewrite the contract and edge cleanly as a new version beside `/api/v1`, keep and refactor the domain core under the eval gate, ship cheap latency fixes now. Each design proposal must state its own position on rewrite versus refactor per component, with reasons, and the final README's options appraisal must cost it.

## Owner note on the code reorganisation (2026-12-12)

"yes and the thing is that some of the plan about implementation will change as the restructuring plan lands. So you're following the right methodology in terms of thinking about design etc. Something to keep in mind as the details of how we get from the current to the new shape will change. Though as I mentioned, that project is basically reorganising code rather than refactoring or redesigning it"

Consequences:
- The target contract and architecture are stated in terms of behaviour, concepts and responsibilities, which the reorganisation does not change.
- `07-migration.md` sequences work by capability and by outcome, names the baseline commit (5ec3231f) for every file path it cites, and says that paths and module names will move when the reorganisation lands. Steps must not depend on today's file layout.
- Evidence files keep their `path:line` citations as a record at the baseline commit.
- Still do not read `apis-reorg-run`.

## Owner on versioning (2026-12-12)

"when you say this, would you call it v2? I don't believe there are any external consumers right now tbh. I also probably shouldn't be precious about releasing a v2 this early, if its the best thing to do."

Coordinator's answer given: call it v2; do not reuse the v1 name; ship v2 as a preview and declare it stable after the three first-party consumers have migrated; delete v1 fast because no external callers exist (to be confirmed from the website's key table); redirect issued share links and citations; ship a change policy with v2. The owner is open to v2 now.

## Owner request for independent reviews (2026-12-12)

"It would be great to run the contracts and designs by independent adversarial (one type) and over engineering (another type) agents to see what we learn"

Done as four reviewers that see only the committed design documents and evidence, with the run notes and proposals withheld so they are not anchored: two adversarial (contract and callers; architecture and migration) and two over-engineering (contract; architecture and migration). They run beside the consultant's review, which has read the synthesis. Findings land in `review-redteam-*.md` and `review-simplicity-*.md`.

## Owner direction on retention (during the review round)

Verbatim: "just btw i'm not sure i want 'Every version is kept for ever,' When talking about data commons that's one of the questions they raise about our system. At their scale they are concerned about things that stay forever and how they grow. So i think our idea of things not being permanent unless taking an action that makes them so is good"

Effect on the design: retention is temporary by default and permanent only after an action that makes it so. This reverses "every version kept" in 05, 06 and 07 and the synthesis choice behind it. The fix pass must define the keeping actions, the expiry clock, what an expired id answers, and how a rebuild of unchanged upstream data returns the same `cv_`. It must stay one rule, not today's tiers and pins.

## Owner request for ponytail reviews (during the review round)

Verbatim: "do you have access to the ponytail skills? if not could you have an agent go fetch them (i don't necessarily want you to have them in your context) and then use them to run a couple of additional reviews based on how they work. We don't need to install everything, their contents are available via github"

Done as: public repo `DietrichGebert/ponytail` cloned read-only into the scratchpad, nothing installed or run. Two Opus agents read the skill files themselves and apply them: `ponytail-review` to the target contract, architecture and migration; `ponytail-audit` and `ponytail-debt` to the current codebase, scored against the target design. Both blind to the run notes, proposals and earlier reviews.

## Owner decisions at handback (2026-12-12)

Asked four questions with a recommendation first. Answers verbatim:

- Public host as the last core step, or defer: "I don't have enough context so happy to go with your rec". Recorded as: last core step, light form, behind the go or no-go check.
- `dataset` and `ds_`, or keep `spec_`: "Keep spec_". The design documents use `ds_` and have not been revised. Open point for the revision: whether the concept keeps the name "dataset", and how version 1 and version 2 `spec_` ids are told apart.
- Keeping needs a signed-in caller: "Sign-in to keep (Recommended)". Periods stay at 30 days and 12 months.
- Next step: "Stop here for now (Recommended)". No pull request, no execution plan, no further changes to the design documents.
