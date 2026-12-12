# Plan: de-risk the target design

Goal: test the assumptions that would force a design change if wrong, cheaply, before any execution. Each experiment has a check that can fail.

## Selection

Ranked by (cost of being wrong) x (can be tested here). Assumptions that need production logs or model keys are listed at the end as untestable here.

## Wave 1 (parallel)

- [x] E1 Identity version 2 (Opus). Claim: 07 step 3, 05 section 5 Dataset. Slots keyed by property, no graph state in the hash, a node-alias table for renamed ids; prefix stays `spec_`, so version 1 and version 2 ids must be told apart. Method: prototype the rule over spec-kit's 137 vectors and every definition in fixtures and tests; inventory of the graph state in today's id. Fails if: (a) any definition's slots cannot be computed without a graph read; (b) any of the 137 vectors maps to zero new ids or more than one; (c) any merged pair has frames that differ on one fixture release and no named successor. The alias claim is tested on two fixture releases if two exist, else marked not testable. Fixtures are not the production registry: a clean result is necessary, not sufficient.
- [x] E3 Inline builds and file rendering (Sonnet, scoped). Claim: 05 section 5 Files and Jobs, 06 sections 6 and 14. Method: compare today's CSV parse with `pyarrow.csv` on a body of about 100,000 rows; benchmark the repository's writers at a realistic width (from a fixture version) for 10,000 to 2,000,000 rows; measure a concurrent handler's latency while a build or an xlsx render runs in a thread. Fails if: a concurrent request stalls more than 250 ms p95 (then xlsx and bundle always render on the worker, and small builds leave `api`); or the inline build of 100,000 rows exceeds 5.5 s of work.
- [x] E4 Answer projection (Opus). Claim: 05 section 5 Answer, 07 step 5. Method: list every field path ai, the website and the SDK read from a resolve response; write the mapper; run it over the recorded responses. Fails if: any field a consumer reads neither maps to v2 nor is on the dropped-on-purpose list; or the largest corpus answer exceeds 2,000 characters of MCP text with no stated cut rule.
- [x] E5 Platform facts (Sonnet, web research), cut to what would change the design: Cloudflare Pro caching of JSON and of requests with `Authorization` under `s-maxage`; the `303` then `302` chain and `Authorization` stripping in curl, requests, httpx and fetch; MCP client tool timeouts behind the 44 s figure; purge by URL and rule counts on Pro.
- [x] E6 Eval replay seams (Opus). Claim: 07 step 0, 06 risk 11. Method: inventory the recording and replay seams; run the offline corpus three times with varied `PYTHONHASHSEED`; compare outputs and request digests. Fails if: any case differs between runs, or any request digest carries a timestamp, uuid or ordering artefact. Recording a full bank needs model keys, so this proves seams and keying on recorded cases only.
- [x] E7 Cold start (Sonnet, scoped). Claim: 06 section 11, risk 1. Method: `-X importtime` and staged timers on app construction; read the startup path for data loads. Fails if: import plus construction alone exceeds 20 s.
- [x] E9 Freshness without upstream reads (Opus). Claim: 06 section 6 stale marking, 05 stored version in 0.1 to 0.3 s with no upstream read. Method: list every source class a build reads; for each, whether the release exposes a revision and whether the build trace records it; how today's head check decides. Fails if: a source class other than UN, used by a meaningful share of fixture definitions, has no revision the release can see.

## Wave 2

- [x] E2 Rebuild determinism (Opus), on E6's seams. Claim: 05 Retention item 5. Fails if: (a) any input to the content hash is not a function of the definition, the release and the upstream bytes; (b) any fixture definition built twice from the same recorded inputs gives different content versions.
- [x] Follow-ups raised by wave 1: none run. The gaps left need production data and are listed in `experiments/README.md`.

Cut after consultation: the trial deletion (it sizes a week-one task and no result changes the design).

## Close

- [x] F1 `docs/design-review/experiments/README.md`: one table of results, and the design changes they force.
- [x] F2 Apply forced changes to 05, 06, 07 (and the `spec_` decision if E1 settles how).
- [ ] F3 Commit, push, hand back with the remaining unknowns and who can close them.

## Untestable here

Production latency by stage, whether 30 s graph reads happen in production, outside callers, memo survival across real release flips, the 15 s deadline's effect on answers (needs model keys), Postgres behaviour under load in Cloud SQL. These need Cloud Logging, Langfuse or a dev deployment.

## Asks for the owner

1. An export of the production Datasets registry's definitions (definition JSON only). It turns E1 into the step 3 rehearsal.
2. The graph-release flip log for 30 to 60 days and the manifests of two consecutive releases. They give memo survival, the alias check and the freshness check on real data.

## Verification

Each report states how to rerun its scripts. I rerun at least one script per experiment and read the numbers against the claim before folding a result into the design.
