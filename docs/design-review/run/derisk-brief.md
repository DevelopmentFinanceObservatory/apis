# Brief: de-risk the target design

## Request (verbatim)

"J would like to derisk the designs of that makes sense. Given how large this project is I feel like there are too many unknowns that may end up forcing design changes etc. so I'm wondering if you could orchestrate some prototyping or experiments or additional research on key aspects of what you're suggestion"

## Context

The design review is in `/home/user/apis/docs/design-review/` (README, 01 to 07, appendices A and C). It recommends eight deletions, a step 0, and a seven-step core programme (30 to 50 engineer-weeks). Owner decisions so far: public host as the last core step; the id prefix stays `spec_` with a new identity version; keeping a version needs a signed-in caller; no pull request.

## Dials

- Research and experiments only. No change to production code under `src/` or `packages/` on the branch. Prototype scripts and reports live in `docs/design-review/experiments/<name>/`.
- Sonnet for scoped experiments and research, Opus where design judgment is needed.
- Commit reports on `cc/festive-bardeen-ga77ab` and push. No pull request. User attribution, no trailer.
- No cloud credentials in this environment: no Cloud Logging, GCS, Cloud SQL or model keys. Experiments use the repository, its fixtures and tests, the read-only clones in `/home/user/developmentfinanceobservatory/{sdk,ai,website,spec-kit,infra}`, synthetic data, and public documentation.
- writing-voice rules for every report: plain British English, no em dashes, short sentences, numbers with their method.

## What an experiment must return

A file `report.md` with: the question, the design claim it tests (with the document and section), the method, the result with numbers, a verdict (`holds`, `holds with a change`, `fails`, `not testable here`), the change to the design if any, and the limits of the experiment. Scripts sit beside it and must rerun with the repository's `.venv`.

## Owner decisions at handback (2026-12-12)

Answers given through the handback questions, verbatim:

- "Cloudflare serves cached responses even to requests that carry a token. Should signed-in requests skip the edge cache and always reach the API, as they do today?" = "Serve from the edge"
- "Base Data Commons and UN sources publish no revision ... How long should a stored dataset from those sources be served before it is rebuilt on the next request?" = "24 hours (Recommended)"
- "The smaller answer stream stops sending observation rows ... Where should the website get the chart's rows?" = "From the version (Recommended)"
- "What should happen next?" = "Stop here for now (Recommended)"

The change sheet's ruling R3 (requests with a token skip the cache) is superseded by the first answer.
