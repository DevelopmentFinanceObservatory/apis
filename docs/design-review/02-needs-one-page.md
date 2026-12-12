# Needs on one page (full statement in 02-needs.md)

- Visitor: reads, checks, charts, shares and downloads on the website.
- Agent: an LLM agent and its user, through the MCP server or Studio.
- Analyst: wants a reproducible dataframe in Python they can cite.
- Developer: builds on the HTTP API or TypeScript SDK, first-party only as far as we know.
- Data engineer: checks variable definitions against the graph model before publishing.
- Operator: deploys, observes and scales the service.
- Maintainer: changes the service and the repositories around it.
- N-01 Ask: a question in, a definition and a sentence the actor can check. Gap: medium.
- N-02 Refine: change one part of the answer without restating it. Gap: large.
- N-03a Get the rows: a table or file with units and citation, in one step when small. Gap: large.
- N-03b Get the facts: coverage and per-indicator numbers without moving rows (split from N-03). Gap: large.
- N-04 Get it again: same data by a stable id, what changed, the exact past version, kept while cited. Gap: large.
- N-05 Discover: what DFO has, by source, indicator, place and year. Gap: medium.
- N-06 Look up: names to ids, descriptions and members, in batches. Gap: small.
- N-07 Compute: rank, total, share, growth and compare, with every step recorded. Gap: medium.
- N-08 Show: chart, save, share live or fixed, embed, revise safely. Gap: medium.
- N-09 Trust and cite: source, version, licence and method for every number. Refusals that say what next. Gap: medium.
- N-10 Work as an agent: all of the above in few calls, small responses, stable ids, state across turns. Gap: large.
- N-11 Integrate: a typed, documented, versioned contract with keys, limits and a change policy. Gap: large.
- N-12 Model and validate: read the graph model and check definitions against it. Gap: medium.
- N-13 Operate: one trace per request, readiness, one configuration, control of load and cost. Gap: medium.
- N-14 Change: one rule in one place, one pull request per change, no cross-repo lockstep. Gap: large.
- N-15 Keep and find saved work (added): list, filter and withdraw one's cards and shares. Gap: medium.

| Scenario                          | Current                                                           | Target                                           | Rank   |
| --------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------ | ------ |
| Q-01 Interactive answer           | p50 3.1 s, p99 23.5 s, first event at 1.0 to 1.4 s | first event p95 0.5 s, complete p50 4 s, p95 10 s | high   |
| Q-02 Small data, one step         | 5 to 9 serial calls, built version 1.5 to 3 s for an agent | 1 round trip, built version p95 1.5 s, small build p95 15 s | high   |
| Q-03 Large data                   | progress, restart, join: yes. Cancel: no. Failure is a 500        | all six properties, one job protocol             | medium |
| Q-04 Cacheable reads              | 7 read routes write, files not cacheable from the API             | no read writes, immutable caching, 90% file hits | high   |
| Q-05 Reproducible identity        | definition id can change on a graph refresh                       | zero unexplained id changes                      | high   |
| Q-06 Contract evolution           | 4 repos and about 20 pins per field                               | 1 repo, 1 pull request, 6 months' notice         | medium |
| Q-07 Learnability                 | about 12 concepts, 4+ calls, 11 of 33 Datasets routes documented  | 3 concepts, 2 calls, all routes documented       | medium |
| Q-08 Actionable errors            | retry mode on one surface, about 5,000 lines of client mapping    | every failure says retry, fix or stop            | high   |
| Q-09 Overload                     | three uncoordinated limiters                                      | one declared policy, `Retry-After` always        | medium |
| Q-10 Modifiability                | rules drifted across readers, no boundary checks                  | one place per rule, boundaries in CI             | medium |
| Q-11 Correctness assurance        | behaviour changes caught after merge                              | every invariant tested before merge              | medium |
| Q-12 Operability                  | two trace ids, no readiness, about 45 of 190+ settings documented | one trace, readiness, all settings documented    | medium |
| Q-13 Identity and writes          | no owners, three auth mechanisms, stale edits merge               | owners, one model, no silent merges              | medium |
| Q-14 Cost per answer              | not measured                                                      | recorded per request, ceiling after a month      | medium |
| Q-15 Agent efficiency             | 9 calls behind one tool call                                     | 2 calls; 2,000-character default                 | high   |
| Q-16 Upstream degradation (added) | 503 while the catalogue or schema builds                          | no 503 for a build, partial answers flagged      | medium |
| Q-17 Answer stability (added)     | streamed and buffered answers differ                              | the same answer in every mode                    | medium |
