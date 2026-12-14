# Step 5 · The answer projection and the five-event stream

Claimed by Jorge Rivera with Claude Code on 14 December 2026. Status **planning**. No step 5 branch exists yet. Step 5 builds on branches stacked on step 4's `cc/step-4-mount` merged with the `v2` tip, and merges into v2 only after step 4's gate passes. Gates remain ordered.

## Brief

Step 5 ships routes 4 and 7 of `05-target-contract.md`. `POST /v2/search/resolve` is the one entry point for a model call. It takes a question, parts, or a base dataset and text, and answers with the v2 answer of about 120 fields in five levels, buffered or as a stream of five events (`accepted`, `interpretation`, `part`, `result`, `error`). Route 7, `GET /v2/datasets/{id}/options`, gives the choices for one role with row counts and parents. A name with several readings comes back as `candidates`, one dataset per reading. A definition row is written before any event or body names its dataset id. Every model call reserves its maximum spend first, against a daily ceiling split by tier, with an hourly cap for anonymous callers. The stated-scope read stays as a first-party operation. The SDK, the website and `ai` move to the v2 answer on their `v2` branches, behind their switches.

The check that can fail, the point of no return and the back-out are in `07-migration.md` section 5, step 5. The settings the step adds are in `08-implementation.md` section 3: `DFO_V2_MOUNT_SEARCH`, off in production, and the production-changing setting for the L2 and part-memo layers, at today's layers.

## Owner answers, 14 December 2026

- Open decision 1, the daily model-spend ceiling: the code ships the register's starting value as setting defaults, US$10 a day, an anonymous share of 40% and an anonymous hourly cap of a sixth of that share. The decision stays open for the turning-on release.
- Open decision 3, Postgres high availability: step 5 builds the fail-closed path the contract describes. High availability is a precondition of step 5's turning-on release and stays open.
