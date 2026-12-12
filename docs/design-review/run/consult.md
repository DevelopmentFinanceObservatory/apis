# Consultation record

## Round 1: the research plan (2026-12-12)

Verdict: REVISE. The method is right. The plan's checks tested the form of the documents and none could fail on content.

Points taken:

1. **Owner checkpoint between Stage B and Stage C.** The owner ranks the quality attributes, names the primary audience, the fixed constraints and the non-goals before any designer starts. Taken.
2. **A15 redirected.** Production API traffic is in Cloud Logging (`dfo_platform/caller.py` logs one structured record per request), and Search traces are in Langfuse. PostHog likely holds website analytics only. Taken: the coordinator checks Cloud Logging and BigQuery sinks first.
3. **A16 added: rationale and invariants.** Conformance documents (about 220 clauses), the policy notes under `docs/`, the eval corpus under `corpus/`, and closed issues and merged PR descriptions. Output: invariants and constraints, each with the reason it exists. Guards against a redesign that ignores why the current complexity exists. Taken.
4. **IDs everywhere.** Needs `N-xx`, quality scenarios `Q-xx` in six-part form with measured value and target, invariants `I-xx`, constraints `K-xx`, problems `P-xx` clustered into 10 to 20 root causes, patterns worth keeping `G-xx`. Taken.
5. **Ranking.** Harm to high-ranked scenarios, times reach, times compounding. Triangulation is a confidence column and does not rank. Cost to fix stays out of the ranking. Each root cause records the force that created it and whether it is essential or accidental complexity. Taken.
6. **Stage C mandates.** A: resource model, standards-led. B: job-first, consumer-led. C: subtraction with a concept budget. The current system is scored on the same rubric as the baseline. Fixed proposal template of eleven parts. Synthesis picks one proposal as the spine and grafts named decisions from the others. Taken.
7. **Checks that can fail.** A disposition for every current route, conformance clause and error code (kept, merged, replaced, dropped with reason), checked against the OpenAPI dump and A16. A walkthrough of each high-ranked scenario through the target design, pass or fail against its measure. Taken.
8. **Deliverables.** Add an options appraisal (do nothing, fix in place, move to target) with effort ranges and the first weeks of work. Add the target glossary and the tracing and disposition tables. Keep `04-state-of-the-art.md` short and limited to what decisions cite. `01-current-system.md` is reference. Taken.
9. **Migration.** Split the 798,000 test lines into contract and invariant tests (the oracle), eval tests (carry over) and implementation-bound tests (rewritten or deleted). Strangler-fig behind the client contract. Taken.
10. **Skip as ceremony.** Full ATAM workshops, four-level C4, an ADR for every small choice, decimal-weighted scoring, Wardley maps, tactical DDD. Taken.

Point adjusted:

- The consultant recommends treating the upstream dependencies (Data Commons, Gemini, Cloud Run, PostgreSQL, GCS) as fixed. Taken as the default, and put to the owner at the checkpoint, since the owner has said every repo is open to change.
