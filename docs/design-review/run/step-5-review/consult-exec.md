## Verdict: RETHINK

Q1 is RETHINK: none of (a) to (d) is the build, because two of the stated facts are wrong and the corrected facts make the problem larger than the manifest. Q2 is option (a), placed at one seam, plus one rule change. Q3 is right in direction and incomplete: as stated it will not clear `sum_overlap_undecided`, and one part of it turns a safe refusal into a wrong answer.

Read at ai `step5-ai-ingress` (e1497f3c7), apis `step5-int` (5d2ceb018) and the design branch.

## Q1. The executor on stored versions

### Where the facts are wrong

1. "The executor writes no scope, so every executor get_data on v2 reads the stored version" is false. `ArgumentWriter._retrieve_arguments` (`harness/pipeline/compilation/program/arguments.py:114-129`) writes `stat_vars` when the source has a reading, `breakdown` when the requirement has one, and `without_party_totals: True` for every source with a flow role column among its stated or open axes (`families.cuts_party_totals`). `version_path.serves` refuses each of those, so every flow retrieval, every summed read and every breakdown goes to `attempt_mint` and `POST /api/datasets` with a `/v2` dataset id. `gates/step-5.md` line 78 already records what that door does with one: "`ai`'s scoped `get_data` answers `definition_not_held`". So most approved plans fail on v2 before `parse_manifest` is reached, and the 13 xfails cover the minority that reads plain.

2. "data-mcp writes a MintRecord for analysis" fixes a double. analysis-mcp sends its tree to `/api/datasets/analysis` (`analysis_mcp/runner/client.py`). That runner reads roots from `stores/dataset_records/snapshot` (`datasets/analysis/roots/source.py`, `heads.py`). A `/v2` build publishes to `v2_versions` alone (`serving/builds/publication.py`), and the only analysis code that reads `v2_versions` is the derive build (`datasets/analysis/builds/build.py`). I found no bridge, so I expect the v1 runner to refuse every `/v2` pair, typed or plain, whatever record data-mcp writes. This is read from code and needs one live call to confirm.

3. The manifest has more readers than listed: `graph/answer.py:1459,1485`, `cards/units/card.py:927-966` (which reads `definition.identity`, a v1 identity, and `entity_labels`), `pipeline/evidence/series.py`, `pipeline/execution/records.py`, and `cards/frames/provenance.py`, whose `member.manifest` is stored in card lineage.

4. The facts gaps are as stated (`facts.py` writes no `next`, no `held_back_runs`, a label for `Series.unit`). One more matters to the executor: a `series` entry holds a label and four points and no entity or variable id, so evidence cannot be matched to approved entities from the facts.

### What the final system is

`07-migration.md` line 177 and 178 already say it, as step 4's consumer move: `get_data` and `run_steps` call the version path; party totals are the definition's `party_totals`; a `breakdown` or a sum is a derived dataset with an `aggregate` step; the frame store, definition store, mint ledger and about 5,000 lines of `get_data` go. ai#500 built the plain read of that and nothing else. The release order makes the rest binding: release 10 deletes the v1 datasets group after a week of zero calls, and release 11 is the ai turn-on. An ai `v2` that still mints, runs analysis, exports and reads artifacts through `/api/datasets` either blocks release 10 or lands on a deleted route group.

So the version result is `get_data`'s one success shape, and each modifier becomes a dataset id before the read. That rules the options out:

- (b) rebuilds a v1 wire body at the seam. `Manifest` needs a v1 `definition.identity`, artifacts with digests and a statistics artifact to fetch. Fields the facts cannot fill would read as "none" to readers that count provenance refs and summed members. It is the compat shim the owner has ruled out, kept for good.
- (c) keeps the mint path as the executor's path, and the mint path does not serve `/v2` ids.
- (d) moves a v1 shape into the v2 contract.
- (a) is the right direction with the wrong second half (the MintRecord) and too many touch points if done reader by reader.

### The build

Step 0, before any code: three calls on the v2 rig. `get_data` with `without_party_totals` on a `/v2` flow dataset; `get_data` with `stat_vars: "sum"`; `POST /api/datasets/analysis` with a root naming a `/v2` pair. I expect two `definition_not_held` and one frame-not-held refusal. If the third succeeds, slice 4 below shrinks and the rest stands.

1. One typed reader. `harness/pipeline/execution/artifacts.py` gains a `Retrieved` type parsed from the version result (`version`, `frame_ref`, `role_keys`, `stat_var_count`), and `parse_manifest`, `manifest_frame_ref` and the `Manifest` import leave the harness. An import-linter contract forbids `data_mcp.get_data.manifest` in `harness`, so a missed reader fails to import. Columns come from `version.dimensions[].name` and `.axis`; the drift check compares `version.dataset` with the approved dataset id; the retrieval date is `version.built_at`; citation and sources come from `version.citation` and `version.trace.sources`.
2. Evidence from the frame. data-mcp holds the frame it has just hashed against `rows_sha256` in `_register`. `FetchSeriesStats` reads the per-series rows from that frame, by frame ref, in place of a statistics artifact. This is correct by construction, has the entity refs the facts lack, and does not depend on the 500-series page.
3. Party totals. A `/v2` definition with an open party role stores `party_totals`, `left_out` by default (`stores/specs/v2.py:559-563`), and the build cuts the totals. Delete `without_party_totals` from `_retrieve_arguments`. `cuts_party_totals` becomes a compile check on the definition: `kept` on a source a step ranks or sums is a route 5 `set` at pin time, before approval, where window copies are already made. Flow retrievals then reach the version path.
4. Sums, breakdowns and analysis steps as route 5 derive plus route 8. This is the large part, and it is ai's unbuilt half of step 4. Until it lands, `get_data` on ai `v2` refuses a summed, broken-down or scoped call with a named refusal and makes no `/api/datasets` call.
5. Card lineage. Stored `member.manifest` values are v1 bodies. The load conversion (`convert.py`) maps them to the stored form of `Retrieved`, or marks the card history-only, so live readers see one shape.

Slices 1 to 3 and 5 are the smallest correct build for step 5. They make the 13 tests' retrieval half real. Do not green the analysis half of those tests by writing a MintRecord: if step 0 confirms point 2, a green test there asserts something production refuses. Split the marker, and keep the analysis-dependent tests xfail under a reason that names slice 4.

### What belongs to apis

- `dimensions[].axis` is written by `dimension_facts` and marked `x-provisional` in `openapi.json` (members other than `name`). Slice 1 reads it, so pin it in the contract. Small, and it belongs in step 5's apis work.
- `next`, move facts, `coverage.held_back_runs` on a version, per-series facets and warning `params.members` are step 4 gaps that the model-facing tool needs before release 11. None blocks slices 1 to 5. They go to the owner as step 4 follow-ups, as plan line 423 has them.
- A structured `Series.unit` is a contract change (the contract types it as a string). The executor reads units from the frame's cells, so only the digest is affected.

## Q2. Candidate definitions

Option (a), at the describe seam. The comparison by definition is the right seam.

The facts hold. `Candidate` in `openapi.json` has `dataset`, `sentence`, `reason`, `assumptions` and `warnings`. I did not find the sentence "The answer states no definition" in `05-target-contract.md`; the nearest text is ai's own docstring in `plan/search/dataset_definition.py`.

`measure_of` is structural equality on the stored definition with window, unit and family left out, and `same_measure` relies on it for provenance and measurement method. A measure name or the part's alternatives would be a label match that two datasets with different roles or facets pass. D-A3 and D-A5 already decided that a read part is keyed by its route 6 definition. The candidate case breaks that invariant at one door, so fix the door:

- `described_answer` (the route 4 describe that `_described_scope` calls) returns the part with its `PartRecords`, read through `read_part_records` beside the describe. Every held block with a part then has a definition, whichever path made it. A definition is immutable under its id, so one GET per dataset per process is the cost. `test_a_candidate_pin_is_read_by_describing_its_dataset` changes from "no other call" to "one describe and one route 6 read".
- `Parts.measure` returning `None` must not read as "measures something else". Today an unread definition turns the user's prices into `user_decision_dropped`. A pin with no definition on record is unread: the prices rules ask for the read (a `ScopeRead`) or refuse as not read. Without this, a failed route 6 read reproduces the same wrong refusal.

(b) puts ai's notion of "same measure apart from prices" into the public contract to save a cacheable GET. (c) pays two calls, one of them answer-class, per candidate per search, mostly for candidates nobody pins.

## Q3. Families on the /v2 definition

Do it, with three corrections.

1. The public `/v2` shape has no `kind`. `public_definition` (`stores/specs/definition.py:75`) writes `{"variable": dcid}` for a pinned variable, or the five-tuple fields plus `slots`. So `pinned_stat_var` must read `shape.variable`, not be deleted: `checks/units.py:574` and `evidence/source_checks.py:92` call it too, and the evidence check falls back to a weaker branch when it reads `None`. The described shape is the five-tuple fields with `slots` taken out, or `_same_shape` never holds.
2. `SelectedSource.slot_codes` has one writer, `db/version_1.py:152`, the conversion reader. On a live `/v2` source it is `None`, and `_described_overlap` returns `UNDECIDED` at line 135 whatever the shape says. The definition states the named codes, and the verdict needs the codes they widen to. Find the v2 home for those before building (the part's code names, or route 7 for the property). If there is none, it is a wire gap of the same kind as FixB's `members.served`.
3. `_binds_unlisted` becomes wrong once the v2 arm is reachable. `_listed_properties` returns the slots a `/v2` definition states, and a `/v2` definition omits an unbound slot. Health aid against all-sector aid would read "binds a property the other does not list" and so `DISJOINT`, where the truth is `NESTED`, and the sum would double count. On v2 the listed properties are the family's. Same `family` means the same list, so the test is false; an omitted slot admits every code; `{"absent": true}` against a bound slot is disjoint. Whether two different families on one five-tuple are disjoint depends on a variable having exactly one family, which the taxonomy builder can answer. Pin each of these with a test whose expected verdict is `NESTED`.

## Decisions for the owner

1. Who builds ai's step 4 data path (slice 4), and when? Options: in this run on ai `v2`, after slices 1 to 3 (recommended: nothing else makes ai `v2` complete, and every interim adapter is thrown away); as a named step before release 9, with the release 11 checklist blocking on it; or a stopgap of (b) or (c), which I advise against because the mint door does not serve `/v2` ids. The strongest objection to building now is size, and it stands only if step 0 shows the v1 runner reads `/v2` pairs.
2. Should release 9 for ai on `dev` go ahead as ai#500 stands? With `GET_DATA_READS_V2_VERSIONS` on, a plain executor retrieval on `dev` gets a version result that the `dev` executor also reads as a manifest. I recommend the setting stays off until slice 1 exists on `dev` or the data path moves whole at release 11.
