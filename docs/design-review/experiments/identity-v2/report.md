# Identity version 2

## Verdict

holds with a change

A version 2 id can be computed from the definition and a checked-in taxonomy, with no graph or release read. It keeps today's rows for every definition the fixture code index decides (2,105 of 2,105). But the rule as written in 05 and 07 is not enough. Hashing bound slots only would change rows for 1,166 of those 2,105 definitions, so the rule needs an explicit `absent` state and each family's full property list. Today's code yields that list for only 9 five-tuples. So 2,516 of 5,020 definitions fail criterion (a) until the taxonomy is frozen once from a named graph release. The prototype keeps apart a pure canonicaliser that reads omission as unbound and a v1 importer that alone infers `absent`, and it states `family` wherever the five-tuple is in the taxonomy. Under these rules all 4,624 distinct version 2 documents come back byte for byte on a second and a third pass. None of the 2,376 that state a family changes id when a property or a family is appended, and none of the 4,624 changes when an alias row is added. An invariant appended to a family changes 192 of them, so a family's invariants have to be fixed when the family is added.

## The claim

- 05 section 5 "Dataset": "Identity version 2 keys slots by property from a fixed taxonomy, so no graph state enters the id (I-02, Q-05). The taxonomy is append-only, so an addition never changes an existing id. A node-alias table maps a renamed Data Commons id to its successor, so a rename upstream changes no `ds_`."
- 07 "Step 3": slots keyed by property from an append-only taxonomy, no graph state in the hash, a node-alias table, and a rehearsal with a collision report. Every old vector maps to exactly one new id. Size 4 to 8 engineer-weeks.
- 06 risk 10: a merge of two old ids without byte-equal frames needs a named successor.
- Owner decision since then: the prefix stays `spec_`.

## Method

1. Read the identity code in apis and spec-kit (inventory in Results).
2. Prototype: `idv2.py`. It reads only `taxonomy.json` and `aliases.json`, and uses the pure `dfo_spec_kit.identity` functions for parsing and normalisation. It has two functions, kept apart, and `v2_identity` sends a definition to one of them by its `identity_version`.

   The canonicaliser takes a version 2 definition:
   - Map node ids through the alias table. A row maps a later name of a node to the first id DFO hashed for it.
   - Drop unbound slots. A family property the definition omits is unbound, the same as one it lists as unbound.
   - Keep an `absent` slot only where the definition states it.
   - Check a stated `family` against the taxonomy, and refuse a bound property outside that family. A definition without `family` has no family constraint.
   - Drop a binding equal to a declared invariant of a dataset of the stated family that the provenance facet names.
   - Hash `identity_version: "spec2"` with RFC 8785 and SHA-256, giving `spec_` plus 32 hex.

   The v1 importer takes a version 1 definition and one frozen import taxonomy, passed in by the caller:
   - Elect the family from that snapshot: the five-tuple's only family, else the one the provenance facet points to, else the one the slot keys decide against the fixed property and key sets. This mirrors `CodeIndex.family_of` and `_deciding_keys`.
   - Write an `absent` slot for every property of that family the definition does not name, since today's code admits only rows whose properties the slots name.
   - State `family` in every definition whose five-tuple is in the snapshot.
   - Hand the result to the canonicaliser. A definition the snapshot cannot place in one family raises `FamilyUndecided`, the reason it is quarantined.

3. Taxonomy: `build_taxonomy.py` derives it from the dev code index fixture (`tests/fixtures/code_index/index.json.gz`, exported 2026-10-13), dataset invariants and `AXIS_OVERRIDES`.
4. Population:
   - `harvest_json.py` finds every spec1 document in JSON, JSONL and gz files under apis `tests` and `corpus`, `ai`, `sdk`, `website` and spec-kit, plus the 137 vectors.
   - `harvest_plugin.py` records every document the apis code hashed or canonicalised while 419 identity-related test files ran (`-n 2`). The run reached 89% of the selection before its 3,000 s cap.
5. `run_experiment.py`:
   - maps every distinct v1 document;
   - checks that negative vectors stay refused;
   - groups merges;
   - for each merge, compares the elected provenance and antichain-minimal member StatVars of the old documents on the dev code index, using `code_index.members`;
   - compares two snapshots of code ids;
   - measures how today's `canonical_identity` rewrites documents.
6. `check_stability.py` canonicalises every imported document a second and a third time, grows the taxonomy and the alias table in the ways listed under "Round trip and growth", and compares canonical bytes. It writes `stability.json`.

To rerun, from /home/user/apis:

```
S=/tmp/claude-0/s/798083557427/scratchpad/idv2-run2; D=docs/design-review/experiments/identity-v2
uv run python $D/build_taxonomy.py
uv run python -I $D/harvest_json.py $S/json_docs.jsonl
IDV2_HARVEST_OUT=$S/py_docs.jsonl PYTHONPATH=$D timeout 3000 uv run python -m pytest -p harvest_plugin -q -p no:cacheprovider -n 2 $(cat $S/test_files.txt)
uv run python $D/run_experiment.py $S
uv run python $D/check_stability.py $S
```

`test_files.txt` lists the test files that mention `spec_id`, `canonical_identity`, `identity_version`, `build_spec_identity` or `compute_spec_id`, excluding e2e, conformance and live tests.

## Results

### What in today's id depends on the graph or a release

Line numbers are in /home/user/apis unless a spec-kit path is given.

1. **The release's code index rewrites the document before the hash.**
   - `src/search/engine/spec_id.py:257` returns `canonical_identity(get_index(), projection)`. `get_index()` is "the bound release's code index" (`packages/dfo-data-tools/src/code_index/shared.py:22-25`).
   - `canonical_identity` (`code_index/members.py:1135-1167`) binds a dataset's invariants only when the dataset is among `publishers(index, query)` and `index_decides(index, query)` (`members.py:1087-1106`, `314-319`, `389-399`). Both read the release's StatVar rows.
   - `identity_family_query` widens bindings through `index.expansion` and reads `_held_datasets` (`members.py:234-258`).
   - Datasets recomputes the served id of a stored definition under the current index: `src/datasets_api/kinds/spec_id.py:479-495`, "A stored read keys the head it serves on this id".
   - `src/dataset_store/migrations/0028_spec_alias.sql` says "The served id of one posted id changes when a code index export changes the canonical form".
   - Measured: on the dev index, 22 population documents have a served id different from their posted id. All 22 pin `provenance/ONEImputedMultilateralSectors` with `crsTypeOfFlow` or `dac2aAidType` left unbound or `exact`. In the test run, 146 of 49,527 `canonical_identity` calls changed the document (47 distinct documents).
2. **The set of declared slots comes from the graph, and unbound slots are hashed.**
   - Unbound slots are written into the hash at `spec_id.py:109-132`. spec-kit pins this with the vectors `binding-states-all-unbound-retained` and `binding-states-no-slots-declared-diverges-from-all-unbound`.
   - The slot keys are the constraint properties of the recall group's members and the held family (`src/search/engine/retrieval/derive.py:783-807`), plus index rows of the five-tuple (`derive.py:899-916`).
   - For graph-walk shapes this is a recall sample. Population: 2,846 of 5,020 documents carry unbound slots. Count_Person documents carry 42 or 43.
3. **Axis classification reads observed graph values.**
   - `src/search/engine/axis.py:59-79` turns a property into `when` or `where` when its sampled values are dates or 90% places.
   - Such a property is then excluded from the hashed slots (`spec_id.py:79`, `117`).
4. **A missing slot means "absent", and it can be intent or graph state.**
   - A breakdown decision drops properties from the slot keys on purpose (`src/search/engine/region/phase_election.py:1384-1420`, `ShapeDraft.omitted_slots` at `shape.py:126`).
   - Today's code then admits only rows whose properties the slots name (`members.py:1000-1010`).
   - A property can equally be missing because recall never saw it. The v1 document cannot tell the two apart.
5. **The provenance facet records which table serves under the release's serving order** (`spec_id.py:29-33`).
6. **The five-tuple comes from StatVar arcs.** An unresolved denominator comes from a ProvisionalNode (`shape.py:84-89`).
7. **Bound refs, entity ids and pinned StatVar ids are graph node ids** (`src/datasets_api/adapter.py:191-210`). Renames would move them.
8. **The "absent" (inapplicable) LLM binding becomes an unbound slot**, so it is hashed (`src/search/engine/spec_build.py:276-279`).

The hash function itself (spec-kit `python/spec-kit/src/dfo_spec_kit/identity/core.py`, version gate at line 58) is pure. Graph state enters through the document that items 1 to 8 produce.

### Population

5,020 distinct v1 documents.

| Source                             | Distinct documents |
| ---------------------------------- | ------------------ |
| apis tests at runtime              | 4,099              |
| ai evals recordings                | 535                |
| ai harness fixtures                | 350                |
| apis tests/fixtures                | 145                |
| spec-kit client-contract scenarios | 81                 |
| spec-kit vectors (positive)        | 48                 |
| sdk                                | 41                 |
| ai data-mcp                        | 24                 |
| apis tests/render                  | 19                 |
| other                              | 8                  |

The corpus YAML holds no definitions. Website TS files hold no JSON definitions the scanner could read.

Skew:

- The measured property is `amount` in 3,185 documents (63%), mostly OECD CRS and DAC flows.
- 102 pin a StatVar.
- Synthetic test properties are common in the runtime harvest.

### Criterion (a): can slots be computed without a graph read?

- Computable from the code-derived taxonomy: 2,504 documents (2,189 plain, 213 with `absent` slots, 102 pinned StatVars). The other 2,402 all state `family`.
- Not computable: 2,516 documents.
  - 2,351 Data Commons shapes whose five-tuple no checked-in source describes (Count_Person, IDS positions, GDP, fertility and others).
  - 90 synthetic test shapes.
  - 75 whose keys fall outside the code taxonomy's families:
    - 51 with IDS debt properties on the CRS five-tuple, in no family;
    - 19 fitting two or more families;
    - 5 binding a property outside the family their provenance names.

In ai eval recordings the not-computable share is lower: 134 of 535.

### Fidelity of the version 2 reading

- On the dev index, the v2 document read back gives the same provenance and members as v1 for 2,105 of 2,105 index-decided documents.
- Dropping unbound slots without the taxonomy changes rows for 1,166 of them.
- Reading a missing property as unbound changes rows for 12 of them, all breakdown omissions. For example, `spec_24d21af7...` goes from 22 to 257 members. This is why the importer writes `absent` for a family property a v1 definition omits.

### Criterion (b): the 137 vectors

- All 79 negative vectors are refused, so they map to zero ids by design.
- The 58 positive vectors carry 48 distinct v1 ids. Each maps to exactly one v2 id.
- With only the code-derived taxonomy there are 46 distinct v2 ids: two merges.
  - `binding-states-all-unbound-retained` merges with `...-no-slots-declared-diverges-from-all-unbound`.
  - `binding-states-unbound` merges with the common minimal fixture.
  - v1 pins both pairs as different.
- With the suite's own family on `developmentFinanceFlow` in a test taxonomy there are 48 distinct ids, one-to-one. "Absent" and "unbound" then keep the pairs apart.

### Criterion (c): merges in the population

- 242 merge groups cover 563 old ids. Every group differs in the unbound slot set. 18 groups also differ in invariant bindings.
- 22 groups could be tested on the dev index, and all 22 select the same rows (19 by provenance, 3 by keys).
- 220 groups are graph-walk and not testable here: 193 nested (one unbound set inside the other), 27 crossing. One crossing pair is likely different data: IDS properties against a synthetic `positionType` test property (`test_role_class_shapes.py`).
- No tested merge is different data.

### Round trip and growth

`check_stability.py` measures these over the 4,945 v1 documents the importer places (4,624 distinct version 2 documents, 2,376 of them with a family). Every comparison is of RFC 8785 bytes, so equal bytes mean an equal id.

| Check                                                                       | Result                                        |
| --------------------------------------------------------------------------- | --------------------------------------------- |
| Second pass of the canonicaliser                                            | 4,624 of 4,624 byte-equal                     |
| Third pass                                                                  | 4,624 of 4,624 byte-equal                     |
| Unbound family properties stated as `unbound` slots                         | 2,081 of 2,081 byte-equal to the omitted form |
| A property appended to the document's family                                | 2,376 of 2,376 unchanged                      |
| A family placed first on the document's five-tuple                          | 2,376 of 2,376 unchanged                      |
| A family added for a five-tuple the taxonomy lacks                          | 2,146 of 2,146 unchanged                      |
| An alias row from a later name to the first id, document unchanged          | 4,624 of 4,624 unchanged                      |
| The same row, document renamed to the later name                            | 4,624 of 4,624 give the first id              |
| The same row, v1 document renamed and imported                              | 4,624 of 4,624 give the first id              |
| The row reversed, first id pointing at the later name                       | 4,620 of 4,624 change, 4 refused              |
| An alias table whose target is a later name                                 | refused                                       |
| v1 import on the frozen snapshot, working taxonomy with a property appended | 2,402 of 2,402 unchanged                      |
| v1 import on the frozen snapshot, working taxonomy with a family appended   | 2,402 of 2,402 unchanged                      |
| v1 import reading the taxonomy with a property appended                     | 2,396 of 2,402 change, 6 refused              |
| v1 import reading the taxonomy with a family appended                       | 2,402 of 2,402 unchanged                      |
| An invariant appended, equal to a value the document binds                  | 192 of 192 change                             |

The importer has to read one frozen snapshot. Read against a grown taxonomy, it writes `absent` for the new property, and the id of every v1 definition with a family changes.

A version 2 definition without `family` has no family constraint. The canonicaliser does not elect one, so a family added later for that five-tuple changes no stored id. Electing one would tie the id to the taxonomy as it stood on the day of hashing.

The canonicaliser drops a binding equal to an invariant of the named dataset. An invariant added to a family therefore changes the id of every stored definition that binds that value and names the dataset. A family's invariants are fixed when the family is added, or the drop moves out of the canonicaliser into the importer and the producer.

### Alias claim

Partly testable.

A row of `aliases.json` maps a later name of a node to the first id DFO hashed for it. The table is empty. The synthetic rows under "Round trip and growth" test the direction: a definition that uses the later name gets the first id, and the reversed row changes or refuses every id.

Two snapshots of code ids exist:

- the dev export, 2026-10-13 (`index.json.gz`);
- production release `3908b0c3...`, read 2026-12-02 (`production_codes.json`).

Across the 7 code systems both hold:

- 77 ids are in dev only (added CRS codes and an "Undefined" code). 0 are in production only.
- None of the 81 code ids the population binds differs between the two.
- No rename was seen.

Not testable: places, StatVar ids and property ids. No two snapshots of them exist.

The code already has one succession mechanism: superseded variables mapped to UN successors (`packages/dfo-data-tools/src/origin_catalogue/successors.py`). The alias table would have to absorb it.

### The `spec_` question

Validators of today's grammar: 45 non-test sites.

| Repo                                | Sites                              |
| ----------------------------------- | ---------------------------------- |
| apis                                | 14                                 |
| ai                                  | 11                                 |
| sdk                                 | 2                                  |
| website                             | 2 (`^spec_[a-z0-9]+$`, permissive) |
| spec-kit schemas and served OpenAPI | 16                                 |

- **Longer id** (for example 33 or more hex characters). Anchored `{32}` validators reject it, for example `datasets_api/exports.py:189` and `sdk/typescript/src/core/ref.ts:208`. Worse, unanchored extractors silently cut it to the wrong id: `ai/.../planner/run.py:191,473` and `ai/deploy/release_pair_check.py:949` use `findall("spec_[0-9a-f]{32}")`.
- **Embedded version character.** A hex character (`spec_2...`) cannot be told apart, because 1 in 16 v1 ids already start with `2`. A non-hex character fails anchored validators, and unanchored extractors miss the id.
- **Lookup (cheapest).** Keep `^spec_[0-9a-f]{32}$` and read the version from `datasets.spec_registry.identity_version`, which already exists (`0002_spec_registry.sql:11`). The domain separator makes collisions negligible (128 bits). No consumer recomputes ids: `ai` imports only `canonicalize`.
  - Cost: a bare id does not show its version in logs or URLs.
  - The SDK's generated wire types narrow `identity_version` to `"spec1"` (`sdk/python/src/dfo/_generated/wire.py:3378`, `openapi.ts:2333`), so they need regenerating.

### The 4 to 8 week estimate

The rule itself is small. The prototype is under 400 lines. The hard parts are elsewhere:

1. **A frozen taxonomy for every five-tuple the production registry uses**, including graph-walk families (Data Commons, IDS, WEO). It has to be exported from one named release with property and key sets. Today's code index export covers DFO's OECD and IATI imports only.
2. **Mapping graph-walk v1 definitions.** Whether a missing property means "absent" cannot be decided from the document. Merges can be checked only with member reads from stored versions on one release.
3. **The producer.** Search must mint from the taxonomy instead of the recall pool (`derive.py`, `axis.py`, `spec_build.py`, the breakdown decision). Datasets must drop `canonical_identity`, `served_spec_id` and `spec_alias` in favour of the id map. 07 places no such work in any step.
4. **spec-kit:** a v2 core with an `absent` state and a `family` member, a test taxonomy, and new vectors.

Estimate [E]: rules, vectors and spec-kit about 1.5 to 2 weeks. Taxonomy export about 1 to 2. Rehearsal with member reads about 1 to 2. Producer change in Search and Datasets with eval gates about 2 to 3. That totals about 5.5 to 9 engineer-weeks if the producer change counts in step 3, or about 3.5 to 6 if it does not. The 4 to 8 week range is plausible only if the producer work is placed and sized somewhere.

## What changes in the design

- **05 section 5, replace:** "The id is `ds_` plus the first 32 hex of SHA-256 over the RFC 8785 form of the NFC-normalised definition (I-01, I-03). Identity version 2 keys slots by property from a fixed taxonomy, so no graph state enters the id (I-02, Q-05). The taxonomy is append-only, so an addition never changes an existing id."
  - **With:** "The id is `spec_` plus the first 32 hex of SHA-256 over the RFC 8785 form of the NFC-normalised definition (I-01, I-03), and the registry row records its identity version. Version 2 hashes the shape, the bound slots, an `absent` slot for each family property the definition excludes, and `family` in every definition whose five-tuple is in the taxonomy. A family property the definition omits is unbound and is not hashed. Families, their properties and their invariants come from a taxonomy frozen once from a named graph release and checked in, so the id reads no graph and no release (I-02, Q-05). The taxonomy is append-only. An added property reads as unbound and an added family leaves a stated `family` as it is, so an addition changes no existing id. A family's invariants are fixed when the family is added. A binding equal to an invariant of the named dataset is dropped from the hash. The canonicaliser is pure, and canonicalising a canonical definition returns the same bytes. A version 1 definition becomes version 2 once, through an importer that reads the import taxonomy frozen at cutover. Only the importer reads an omitted property as `absent`. A definition it cannot place in one family is quarantined for review with its reason. The node-alias table maps every later name of a node to the first id DFO hashed for it, so a rename upstream adds one row and changes no `spec_` id. One grammar, frozen in step 3 with published vectors, says how the identity version, the slots, `family` and `absent` become the hashed JSON."
  - Change `ds_` to `spec_` throughout 05, including lines 165 and 576 (`308` from `spec_` to `ds_`). v1 ids answer `308` to their v2 `spec_` id only where they map.
- **07 step 3, Ships:** add "a taxonomy exported once from a named release, covering every five-tuple in the production registry, and member reads on that release for every merge of graph-walk definitions".
  - Replace "Every old vector maps to exactly one new id" with: "Every positive old vector maps to exactly one new id, every negative vector stays refused, and the suite publishes the test taxonomy family its vectors use."
  - Replace "The owner decides the name (`ds_` or `spec_` with a version) before the rules freeze." with: "The prefix stays `spec_` with today's grammar. The version is read from `spec_registry.identity_version`."
  - Add a line in step 3 or 4: "Search mints version 2 from the taxonomy instead of the recall pool. Datasets drops `canonical_identity` at hash time, `served_spec_id` and `spec_alias`." Size it.
- **07 table, step 3:** 4 to 8 becomes "5.5 to 9 including the producer change [E]".
- **06 risk 10, measurement:** add "and the share of graph-walk definitions whose merges need member reads".

## Limits

- Fixtures are not the production registry. A clean result here is necessary, not sufficient.
- 82% of the population is apis test documents, many synthetic. The runtime harvest covered 89% of the selected tests before its time cap.
- Data checks used one release (the dev code index) and only index-decided definitions. 220 merges of graph-walk definitions are untested.
- The alias claim was tested only on code-system ids.
- The prototype keeps the v1 grammar, not 05's `measure` and friendly slot names.

To complete the test, export from production:

- `datasets.spec_registry`, `spec_definition` and `spec_alias` (definition JSON and id pairs only);
- the `code_index_blocks` part of two consecutive production releases;
- for each stored graph-walk definition, the member StatVar list of its newest version.

That turns this into the step 3 rehearsal. The rows of `spec_alias` with more than one served id also measure the per-release rotation directly.
