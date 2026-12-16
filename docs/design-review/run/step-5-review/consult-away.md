# Consult answer: step 5 away-run decisions

## Verdict: REVISE (Q1 only; Q2 to Q4 accepted with small conditions)

## Q1. Registry groups: option (a), apis names them by registry id

A registry id is already a node id on DFO's graph surface. The v1 node door opens "a group or region the membership policy has with or without a graph node" (`src/dfo_apis/graph/doors/node.py`, module docstring and `published_membership`, line 654), and the members door does the same (`graph/doors/members.py`, line 56). The projection is the one place that treats `group_id` as second class: `_totals`, `group_totals`, `_unstated` and `_expanded` all gate on `g.get("ref")`, while `_member_warnings` (line 1277) already reads `ref or group_id`. So (a) restores one rule; (b) adds a second place to look for the same fact; (c) leaves a consumer rebuilding it from v1 records that stop existing.

Routes 13 and 14 today: `/v2` serves neither. `v2/mount.py` has four groups (service, datasets, jobs, search) and no handler for `/v2/graph/node`, so no name's node is readable there yet, graph-backed or registry. The promise in `Name.node` binds whoever builds those routes, and the v1 door they will sit on already resolves registry ids. Nothing blocks (a) now.

Smallest correct change, in the apis int tree:

1. One helper in `v2/answer/projection.py`, the group's node as `ref or group_id` (`EntityGroup._one_id` guarantees at most one). Use it at all five sites: `_totals`, `group_totals`, `_entity_node` (line 608), the group entity in `_unstated` (line 625), and `_expanded`. `group_totals` also feeds the check, so both move together.
2. Whole populations with no group id (DACOfficialDonors; `whole_totals.py` line 149 sets `group_id` only where `PartyRow.totals` is in the registry). The entity is the total itself and has a name already; it lacks the mark that it is a total. Give every entity name whose resolved entity has `party_kind == "total"` a `total_of`: the group's node where a group names it, else its own node. The contract already allows the own-node case (Group of Seven). Without this Studio's `_side_holds` (`plan/search/groups.py` line 455) sees no group and answers "outside" for a donor that the total holds when the bound is exact; with it the answer is "not shown", which is true.
3. Contract: in `Name.member_of` and `Name.total_of` drop "where the graph has no node for the group"; say a group the graph has no node for is named by its membership registry id, readable at routes 13 to 15. Regenerate `v2/openapi.json`.
4. Studio: `answer_groups` needs no change (it builds from `member_of` and `total_of`). Delete the same-dataset branch of `_with_recorded_sets` and `_same_parties`. Keep `with_sets_of` only if D-A6 still needs it once a route 5 copy's describe carries its own sets; test that first, since a copy keeps its parties and should now name them.

What (a) does not restore: `members`, `whole_of`, `side_classes` and `holds_multilaterals`. No v2 name carries them for any group, graph-backed ones included, so this is parity, and Studio's wording about what a whole total holds ("official donors, no private") has no v2 source. Those belong on the node (route 14 declares all three, provisional; `whole_of` is typed as a node id there and is a list of party classes) and `side_classes` is per dataset, so route 14 alone cannot serve it. Log it for the step that builds routes 13 to 15. Do not carry them on the part in step 5.

Verification that can fail: one recorded part for "DAC countries" read as members (each member name has `member_of: groups/OECD.DAC`, the group has a name), one read as its total (`total_of` on "DAC countries, total"), one for official donors (`total_of` its own node), and a Studio test with no v1 record on file that still gets the set.

## Q2. D-A7, no memo of route 5 edits: accept

Idempotent posts make a memo a pure cache, and a cache key that misses one edit field returns the wrong dataset. One token per repeat is cheap. Condition: an admission 429 on a repeated switch must reach the planner as retryable with its wait, and the turn's tool budget must bound the repeats. If neither is tested, add one test for the 429 path.

## Q3. Route 6 plus route 7 per definite dataset: accept, keep parts lean

A 140-item currency list on every part taxes every consumer for one consumer's need, and the website wants only the presets the part has. Both reads are `short` cache class and the definition is content-addressed, so hold the definition by dataset id for the conversation and the currency list by dataset id and release. Two conditions: issue the reads concurrently across datasets (a ten-part answer is twenty read-heavy calls against one bucket), and decide what a refused or rate-limited route 7 read does. It should drop the conversion offer and say so, since failing the answer read for a missing offer list is the worse outcome.

## Q4. Committed fixtures: no objection

The snapshot holds published OECD, IDS and UN coverage and party names (I read `snapshot.json`); the bucket name in `scripts/record_projection_coverage.py` is already public in `scripts/README.md` and `deploy/search-catalogue.md`. Three conditions: mark `*.parquet` binary in `.gitattributes` (no entry exists), have a test fail when `imports.json` drifts from what `project_consumer_fixtures` generates so D-A4's one regen path is enforced, and scan `imports.json` for anything beyond definitions and import answers (no question text from recorded sessions, no ids of stored user datasets) before it lands in the public ai repo. Each re-record adds 2.5 MB to history, so re-record on a release change only.

## Decisions for the owner (logged, none blocking)

- Whether `whole_of`, `side_classes` and `holds_multilaterals` live on the node (route 14), on the dataset's role listing (route 7), or both. Recommendation: `whole_of` and `holds_multilaterals` on the node, `side_classes` on route 7 by role, decided when routes 13 to 15 are built.
- Whether pipelines should mint graph nodes for registry groups, which would make the registry id a Data Commons node. Recommendation: yes eventually; (a) is forward compatible because the id stays the same.
