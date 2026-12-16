# Consult 3 answer: Studio's v1 search ingress

Read at `cc/step-5-ai-studio` in `/Users/jorge/repos/dfo-ai-worktrees/step5-ai-studio` and the design at `/Users/jorge/repos/dfo-apis-worktrees/step5-design/docs/design-review/`.

## Question 1: (a), with one change to the design of record

Delete `SEARCH_READS_V2_ANSWER` in the harness and data-mcp. Options (b) and (c) are out.

The switch has one job left, and (a) as you wrote it does not replace that job. `08-implementation.md` sections 1, 2 and 10 say `v2` merges into `dev` at every passed gate with every setting at its default, the merged code reaches production, and it stays unreachable there. For `ai` the switch is what makes that true. With the switch deleted, a gate merge of `ai` `v2` into `dev` puts a harness in production that calls routes 4 to 7 while `DFO_V2_MOUNT_SEARCH` is off, and `StudioStore._convert` (`store.py:660`, unconditional) answers every stored conversation with 503 `conversation_converting` because route 5 import is unmounted. So (a) holds only with this rule: **from the step 5 Studio pull request on, `ai` `v2` does not merge into `dev` at a gate. It merges at release 11 of section 10, and that merge is the turn-on.**

That is a change to the owner's branch rule, so it is the first handback item. It costs nothing to hold meanwhile: the pull request goes into `v2`, and nothing merges into `dev` in the away run.

Why (a) and not (b). The switch cannot give rollback after the first conversion: a v1 reader cannot read a converted conversation or one born on v2, so flipping it back was never a back-out. Its only value is keeping merged code inert in production, and (b) pays for that with a second Studio in 29 modules, the reverts of sweeps A, W1 and W5, and a conversion gated on a flag. That is the compat shim the owner ruled out, and D4 says `ai` moves every reader. Option (c) is today's tree: the off path sends v1 envelopes to readers that no longer read them, so the setting's default is a broken service. A setting whose default fails is worse than none.

The strongest objection to (a) is that it gives up 08's small landings for `ai` and puts steps 5 and 6 of `ai` into one merge at release 11. It stands because the flag path would also run unexercised in production until its flip, and the conversion makes that flip one way under either design.

Conditions:

1. Order. `ai`'s step 4 gate merge into `dev` happens before the step 5 Studio pull request merges into `ai` `v2`. `v2` merges whole, so a later step 4 gate merge would carry v2-only Studio into production. If step 4's `ai` gate cannot merge first, hold the Studio pull request open (approved, green) until it has.
2. A mechanical stop on the gate merge. Add a check in `ai` that fails a pull request from `v2` into `dev` unless its body carries the release 11 checklist. A note in the gate record alone will be missed.
3. The data-path switch goes with it. `data_mcp/settings.py:269` refuses startup with the answer on and `GET_DATA_READS_V2_VERSIONS` off. With the answer always on, the data-path setting has one legal value on `v2`. Delete it and its off arm in the same pull request. If that deletion is too large for the slice, the floor is a startup refusal when it is off, with the deletion named in the gate record. `dev` keeps the step 4 switch for release 9.
4. Delete by construction. Remove `SEARCH_ENVELOPE_META_KEY` from `common.mcp.meta_keys`; every remaining v1 ingress reader then fails to import. Today they are `discover_source.py:1759`, `studio/clients/resolver.py:260`, `agents/planner/reads/source_reads.py:994`, `agents/planner/run.py:1158`, `public_mcp/server/middleware.py:143`, plus `_search_v1`, `search_description`'s v1 text and `build_stated_scope_reader`'s v1 arm (`wiring.py:65`). The first-party principal check in `wiring.py` stays and becomes unconditional.
5. One v1 reader module, for the conversion. The v1 block readers the conversion and `old_part_key` need move into one module beside `convert.py`. An import-linter contract allows only `turn/conversation/store/convert.py` and `db/price_key_rewrite.py` to import it. `plan/search` readers become v2-only. `test_part_key` keeps its v1 fixtures and moves under the conversion tests.
6. Rollback has to exist before release 11. `db/price_key_rewrite.py:57` says of the backup tables: "It has no restore." Build the restore (before-image back, version bumped, stamp and aliases cleared) and decide what it does with a conversation born on v2 or continued after cutover: the previous image cannot read either. My recommendation: the restore puts back the before-image and drops later turns, and marks a v2-born conversation closed for the old image. Drill it on the v2 environment through `deploy.yml`: deploy the tip, convert one conversation, start one new conversation, deploy the previous image, run the restore, load both. `--drop-backup` runs only after the sweep reports zero unstamped rows and the rollback window has closed.
7. Release 11 for `ai` runs after release 1 (mounts on), release 7 (identity version 2) and release 9 (data path), with `DATASETS_FIRST_PARTY_PRINCIPAL` set in production. The sweep job's dry run over production conversations is read first, for the refusal count by code.
8. Weekly `dev` into `v2` merges in `ai`: a v1 Studio fix on `dev` that touches a deleted module is restated on v2 or dropped, and the update pull request says which.

Text to change on the design branch at delivery:

- `gates/step-5.md` line 35: the `ai` row's kind becomes "Production-changing with no setting; held on `v2` until release 11". Line 9 says the SDK and the website move behind switches and `ai` moves at its release.
- `08-implementation.md` section 3, consumer table: `ai`'s step 5 entry is a release, and the CI default test drops `SEARCH_READS_V2_ANSWER` (and the data-path setting on `v2`). Section 2: the gate-merge exception for `ai` from step 5. Section 10 item 11: `ai`'s part is "merge `v2` into `dev`, deploy, run the conversion sweep", with the restore as its back-out. Section 11: the cost sentence names the exception.
- `plan.md` line 219's decision ("v1 envelope readers kept behind the setting as the rollback path") is withdrawn.

## Question 2: acceptable into `v2`

Yes. The v2 environment mounts every route group, so `ai` `v2` runs there as the design intends. The pull request fits neither kind in 08 section 3, and it must say so.

State in the pull request body and the gate record:

1. Kind: production-changing with no setting. This branch runs only against a dfo-apis with `DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_SEARCH` and `DFO_V2_IDENTITY` on. It must not merge into `dev` before release 11.
2. Stored data: the first load of each conversation rewrites it one way; paused turns that pin a v1 dataset close abandoned; refused datasets become history stubs. Back-out is the previous image plus the restore of condition 6.
3. External callers: data-mcp's `search` serves the public MCP door too, so at release 11 outside MCP callers get the v2 digest and tool description, and a bare v1 id is imported through route 5 or refused (D-A15).
4. Wrong environment fails loudly. A 404 from a `/v2` route is a named configuration error at startup or first call, and it must not read as `discovery_unavailable` or a retryable 503. Add a startup read of route 1 that refuses to start when the answer and dataset groups are absent.
5. `ai`'s CI and evals on `v2` point at the v2 environment's dfo-apis or at the v2 doubles. `evals/reference.py` `planner_surface` has no live dfo-apis today (plan line 320); a live eval against `dev`'s dfo-apis would fail or test nothing, so it is skipped by name until it has one.

## Decision for the owner

Does `ai` leave the gate-merge rule from step 5, landing on `dev` only at release 11? Options: yes, with the conditions above (recommended, and what the tree already is); no, and build (b) in full before `ai`'s step 5 gate merge, with the conversion gated on the switch; or yes for `ai` and the same for the website's Studio frames if they depend on v2-only harness output. The away run proceeds on the first, since nothing merges into `dev` before the owner reads this.
