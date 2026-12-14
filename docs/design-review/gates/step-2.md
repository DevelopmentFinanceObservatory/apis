# Step 2 · Fold spec-kit into apis and commit OpenAPI

Claimed by Jorge Rivera with Codex on 14 December 2026. Work starts from
`apis` v2 `ed8ef2682` and design `6f9e21729`. Step 3 is proceeding in a
separate worktree. Gates remain ordered.

## Brief

Move the six Python distributions and the contract history into `apis`.
Record the source revision in `contract/SOURCE`. Commit the served OpenAPI
and fail CI on drift. Put the closed v2 schemas, generated tool schemas,
journey examples and route policy under `contract/`. Preserve published schema
IDs and maintain the client files with their SDK and website owners.

Prepare the release mirror and keep it off at the gate merge. Point the SDK,
website and ai v2 branches at a recorded apis revision before the first
mirror release. Step 2 adds no production-changing runtime settings.

## Check and back-out

Run the moved vectors and SDK scenario replay, demonstrate a trial additive
field in apis and SDK, check that every journey refuses its failing example,
and rerun the agent trial against the mock and prototype adapter. Record the
v2 environment gate with offline v1 replay and the rollback drill. Restore
the pins before the first mirror release if the step is backed out.
