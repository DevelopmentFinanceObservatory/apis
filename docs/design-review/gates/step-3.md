# Step 3 · Identity version 2

Claimed by Jorge Rivera with Codex on 14 December 2026. Status **implementation merged into v2, gate open**. The owner approved the limited integration exception below.

## Gate evidence from 14 December

The Step 3 gate is open. No durable v2 identity was issued. The default setting remains off. The v2 project has a stopped Cloud SQL instance and a named graph release. There is no verified fresh scrubbed clone or complete consumer inventory in this evidence.

### Integration status

[Runtime #817](https://github.com/DevelopmentFinanceObservatory/apis/pull/817) merged at `4733ddff1` with the exact tested tree. [Contract #823](https://github.com/DevelopmentFinanceObservatory/apis/pull/823) merged at `4c5f5f9ab`. The memo and identity defaults remain off. Keep the [rollback review](https://github.com/DevelopmentFinanceObservatory/apis/pull/828) separate from the implementation. Its head records the target tree. Merging the draft cannot reverse a later merge.

[Step 2 released the shared window](step-2.md). The owner approved integration into v2 while the formal gates remain open. [#814](https://github.com/DevelopmentFinanceObservatory/apis/pull/814) merged at `2599702ea`. [#812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) merged at `7e68717a0` after the folded-base validator passed on `c74ee7e0e` with 278 registry entries, 137 legacy vectors and 354 focused tests. Step 4 can integrate the tested contract tree on its branches. The Step 3 gate is still required for the Step 4 merge.

With the memo and identity off, the complete Step 3 candidate replayed all 645 eligible answers without degradation at hash seeds 0 and 987654. Both runs use one recording. The two-release gate stays open.

The published v2 graph at `8a405506` has the expected declarations and a different builder hash. The manifest records `7ce82c95c0fa`. The builder hash was `dd0772e3d355` at `00a155db3`, after #814 and on the complete candidate. Verify a matching publication before deployment. No hold, restart or publication was requested by Step 3.

### Final checks on the integration branches

Runtime `beef58bf5` and preview `844c83027` preserve the application, package and contract files from the replayed tree. The preview merge into dev `6b87cbd01` would have the same tree, `337b631ae44e65075085086ab15ffde4903789b6`. No merge into dev was made. A local merge preview against the Step 4 definitions branch at `1b8f8b715` was clean.

The pre-ready local runs passed 59,745 tests on the runtime branch and 59,744 on the preview branch. They reported eight and nine failures respectively, 12 distinct cases. Two reproduced on a serial run. The Docker context omitted the relative schema link and its target. The export revocation fixture inserted an alias without the registry and version rows PostgreSQL requires. Both were fixed. A change to the schema alone also triggers a deployment now. All 12 cases passed together on each branch. Both passed 129 deployment checks. The export and registry run passed 270 tests. The final version-row fixture passed all four targeted revocation checks. The required lint, type and import checks passed. The full local suites were not repeated.

A scratch Docker COPY of the tracked tree through the release allowlist, followed by a wheel build, preserved both the 5,059-byte identity schema and the 243-byte grant migration exactly. A fresh interpreter imported the packaged runtime from the wheel with the identity setting off and on. Both schema checks passed. The enabled probe used fixture rules. Three independent reviewers checked the fixes.

### Rollback and deployment

[Draft #828](https://github.com/DevelopmentFinanceObservatory/apis/pull/828) preserves the earlier runtime for review. Keep it unmerged. Its intermediate commit `351ba3068` verifies an explicit rollback across 1001 with the approved Datasets checksum. It refused a changed digest and refused an ordinary migration with the file missing. The original `7e68717a0` lacks this approval. The v2 push workflow runs ordinary migrations. For this path, the draft head `4c13b98b6` retains the grant file and its tests. Reassess the target against the promotion candidate before the deployment drill.

Migration 1001 applied once on a disposable PostgreSQL store built from the earlier tree. The final runtime, rollback target and restored runtime each passed three PostgreSQL checks covering the reference reader, registry and aliases. The repeated migrations had nothing to apply. The rollback target passed 178 focused tests. Its offline v1 replay matched all 645 eligible answers with zero degradation.

The [#814 push deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49390944206) and [#812 push deployment](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/49394238746) stopped at the Datasets migration job. Both logged connection failures while v2 Cloud SQL was stopped. Both push CI runs passed. The fixture rehearsal on `7e68717a0` passed. No cloud restart or rollout was attempted manually. The local runs do not establish an environment gate pass.

### Integration with Step 2

The owner approved merging reviewed Step 3 changes with passing checks into v2 once Step 2 releases the shared deployment window. This exception covers v2 integration only. Keep the answer memo and identity switches off. It does not approve data movement, deployment, promotion to dev or activation.

[Runtime #817](https://github.com/DevelopmentFinanceObservatory/apis/pull/817) at `1cf823013` includes [#812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) at `0de5c4e62`, [#814](https://github.com/DevelopmentFinanceObservatory/apis/pull/814) at `9ed27901c` and Step 2 on v2 at `00a155db3`. The focused suite passed 2,032 tests with two expected failures. [Contract #823](https://github.com/DevelopmentFinanceObservatory/apis/pull/823) at `008bc67b7` changes nine contract files. Three independent reviewers checked the integration. Both branches passed lint, type checks and 72 import contracts.

The preview matched the served v1 schema. It passed 61 conformance checks, ten journeys with 74 response checks and 16 tasks with 75 HTTP calls. Ranking accepts only the value metric. An explicit aggregate sum and the default produce the same id and build. The mock keeps files separate across trial worlds. Python and TypeScript at SDK `d4f1783` each restored the eight vectors, all 359 sampled references and the expired familyless definition. The 839 recorded outcomes and 358 mapped byte sequences stayed unchanged.

### Rehearsal inputs and controls

The Cloud SQL instance was stopped when checked on 14 December. The v2 graph bucket had one manifest, `8a405506`. Twelve local full recordings all used the other release, `4dcb3e91`. The [infrastructure plan](https://github.com/DevelopmentFinanceObservatory/infra/blob/dfb5637d0ca28432045dab82139d43e943e436b5/infra/dfo-v2/README.md) requires separate approval of data movement. The Step 1 authority covers sanitised dev inputs only. No production data was copied.

Before the registry rehearsal, agree on the source snapshot time, sanitised fields, access list, retention and disposal owner, including backup and log expiry. Approve an isolated compute window and spending ceiling. Verify private access, disabled messaging and removal of credentials, sessions and tokens before use. The current infrastructure excludes caller records. Any plan to retain consumer records must reconcile that restriction with section 5 of the implementation plan before copying.

On the approved fresh clone, reconcile the 15 source counts in [Snapshot.check_evidence](https://github.com/DevelopmentFinanceObservatory/apis/blob/1cf823013/scripts/identity_pilot.py) with independent counts from Datasets, Presentation, website and AI. Keep opaque reference keys, definitions, rendering options and any same-release row hashes private. Record the frozen taxonomy digest and approved alias table. Run the pilot, retain every held reason and review merge evidence. Publish only aggregate counts and the held share.

Record the same eligible requests on a second real release under the approved provider and graph scope. Replay both banks offline, then run `scripts.identity_replay` with the verified snapshot. The comparator refuses missing, held or ambiguous bare ids. The graph growth check cannot replace this comparison.

### Recorded answers and graph growth

The offline check used the Step 0 isolated recording of 645 answers on graph `4dcb3e917e70ff659a37e00d544cb1f6e4086fb9acef3613d10849ccf57aa5f8` and the v2 graph export `8a40550636415936e5f8fa142a210a3c56c2eec6893ecb5cc96e60614b1fe43b`. Both code-index blobs matched their manifest digests. Both exports contain 22 families. The newer release adds 27 IATI provenance names to each of two families. The first comparison rejected that growth. [#812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) at `2f8389580` now accepts those additions only in families without fixed bindings. Existing mappings remain immutable. Three independent reviewers checked the change. The focused run passed 354 tests. [#817](https://github.com/DevelopmentFinanceObservatory/apis/pull/817) at `f86d5b854` passed 92 focused tests.

The recording has 2,774 occurrences of 882 distinct spec ids. Hashing embedded spec1 documents recovered 839 matching definitions. The remaining 43 ids appeared only in origin offers. This sample counts each recovered id once, with bare rendering options and no row-equality evidence. It does not measure production retention or the held share of persisted references.

| Outcome | Unique ids |
| --- | ---: |
| Mapped with one prior id, no collisions | 358 |
| Held without a family | 344 |
| Held for placement | 137 |
| Referenced without a matching definition | 43 |
| Total | 882 |

The 137 placement holds include 102 composite pins recognized by the Search selector alone, 31 ambiguous unpinned requests and four unmatched sources. A Search placement alone cannot verify a legacy composite. No held reference was promoted.

With the older export frozen and the newer one supplied separately as working taxonomy, all 839 outcomes and their supporting reasons stayed identical. All 358 mapped ids and canonical byte sequences survived re-import, a second canonicalization and a stated-id restore. The comparison used an empty alias table. The two exports are diagnostic inputs, pending approval of the actual cutover snapshot. A separate synthetic check covered 105 dataset and provenance placements on the v2 export.

### Wire and bundle checks

[#823](https://github.com/DevelopmentFinanceObservatory/apis/pull/823) at `e960a8f4a` adds a restore document to the mock ZIP and checks isolation across trial worlds sharing a version id. The preview passed 49 conformance checks, ten journeys with 74 response checks and 16 tasks with 75 HTTP calls. Both [SDK](https://github.com/DevelopmentFinanceObservatory/sdk/pull/88) DatasetRef codecs at `8be33a13e` preserved all eight published vectors.

An in-process HTTP probe read the 358 mapped definitions through GET and one derived definition from a signed ZIP download. The Python and TypeScript codecs each serialized and read back all 359 references. The probe posted each decoded definition with its id to an empty mock world and verified a 404 before creation and a 201 with the original id and definition after it. A separate base fixture used a synthetic version, added the first family after download and simulated expiry with an empty registry. Both SDK round trips recovered the original id. An incorrect stated id and a new familyless request were refused. These checks cover trial transport and codec behavior. Production bundle generation and generated SDK types remain to be verified.

### Still required

- Rehearse on a fresh scrubbed clone with the approved cutover release, aliases, inventory of all persisted consumer references, rendering options and evidence for any proposed merges. Report the actual held share and collision disposition to the owner.
- Run the full corpus on two distinct recorded graph releases and compare every reference through the verified map. All full recordings located locally use the same release. The second graph export alone is insufficient.
- Complete the ordered environment gates. The Step 2 gate remains open. No changes were promoted to dev.

## Earlier checks

[apis #812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) carries the brief. At `60f3bfdd1` the base and derived grammar, vectors, importer, taxonomy exporter and offline comparison commands passed 334 focused tests. With spec-kit at `d8ffbc5`, the 58 positive vectors preserved all 48 distinct identities and all 79 negatives were refused. Established dataset invariants and member mappings are frozen. Alias targets must be first names in NFC. The exporter handles unpublished families and undeclared provenances without inventing invariant values. Open roles use canonical names. Aggregate defaults to sum. Rank and growth follow the v2 mock. Legacy groupings filtered before folding stay held. Level groupings require verified output on the same release.

[apis #814](https://github.com/DevelopmentFinanceObservatory/apis/pull/814) at `9ed27901c` preserves the registry identity version independently of the schema version. It refuses missing tags, booleans, floats and unsupported versions. All 107 focused tests passed. Both pieces are dark-additive. Three independent Sol reviewers found no remaining material blocker on these revisions. Lint, type checks and 72 import checks passed on both branches.

Both PRs are ready for review into `v2`. Each bare `just test` selected the full suite on a fresh worktree. On #812 at `60f3bfdd1`, 59,570 passed and eight failed. On #814 at `9ed27901c`, 59,489 passed and six failed. Each run skipped 243 and reported 11 expected failures. A serial `pytest -q -p no:cacheprovider` run of every failed node on its original revision passed 8/8 and 6/6 respectively. The parallel runs still exited nonzero. Hosted CI passed on #814. Two #812 cases failed in shard 3, passed on the same head locally, then passed in the hosted failed-job rerun. Both CI checks passed. The step 2 gate precedes either merge. No setting has been enabled.

[apis #817](https://github.com/DevelopmentFinanceObservatory/apis/pull/817) integrates both histories. This production-changing draft adds `DFO_V2_IDENTITY`, off by default. The packaged release files are required before activation. At `d6b68cc25`, 1,346 focused tests passed. The internal Search read corrections at `9220658f3` passed 315 tests. At `9a5ac4f0a`, the composite run passed 321 tests with two expected failures. Three Sol reviewers verified the component correction. Search translates legacy exclusions before hashing and expands internal queries before splitting composite recipes. The two CRS queries selecting 2 and 30 members now produce distinct ids. Legacy statvar_set mints stay on spec1. Posted v2 resubmits, options and Datasets builds are refused until the step 4 data path can honour their semantics. The default v1 OpenAPI matched the step 2 document at `e9c198271`. The [Python and TypeScript SDK check](https://github.com/DevelopmentFinanceObservatory/sdk/pull/88) at `ba219a1` preserved all eight published ids in each language through DatasetRef JSON save and read. This used an in-process restore. Bundle and HTTP evidence is outstanding.

The analytics dbt models read recorded events. The migration plan already names the analytics jobs that call the API. The earlier pause classified a log reader as an additional API caller in error.

The v2 project reported Cloud SQL Admin disabled and only a Terraform state bucket visible on 14 December. The scrubbed clone, production taxonomy and its frozen cutover snapshot, consumer inventory, held share, collision evidence, and two full release recordings remain outstanding. The comparison command has only run on test inputs. Generated SDK types and bundle restoration evidence remain outstanding. The gate has not run. No durable v2 id has been issued by this work.

[apis #823](https://github.com/DevelopmentFinanceObservatory/apis/pull/823) at `85526cf2d` integrates #813 at `79af96a3e` and #817 at `9a5ac4f0a` on a separate branch. This dark-additive change generates the stored OpenAPI schemas from the identity grammar. The original preview accepted none of the eight canonical definitions. The integrated preview accepts all eight for reads and restores. All eight also restored under their original ids over HTTP in fresh mock worlds. The mock uses the shared canonicaliser for dynamic records. Scripted fixtures keep their original ids. The derive request stays unversioned.

The full preview check passed with the CI extras. It covered the served v1 document, 47 conformance tests, ten scripted journeys with 74 response checks and 16 tasks with 75 HTTP calls. The integrated identity run passed 317 tests. Both SDK codecs at `5e8f6f8` preserved all eight ids. Three independent Sol reviewers verified the corrections. The mock and codec results do not establish bundle or environment readiness. No deployment setting changed.

## Review corrections

[apis #812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) at `6c37da088` passed 350 focused tests. Aggregate grouping keys sort after alias resolution. Latest and zero offset agree, as does a one-period rank window. Directional aliases cannot bypass slot conflicts. The role schema requires Unicode-mode JavaScript regular expressions.

[apis #817](https://github.com/DevelopmentFinanceObservatory/apis/pull/817) at `4b2f2eb50` includes the revised #812 and #814. Migration 1001 grants the reference reader the two registry columns it uses. The live role test passed on temporary PostgreSQL. The 0054 checksum is unchanged. The datasets rollback check recognizes the new grant.

Measure menus and basis edits import legacy exclusions. Internal reads recover dataset invariants. Family selection preserves cutover placements and uses the working taxonomy for new five-tuples or explicit sources unknown at cutover. Search wire identities reproduce their ids, including compiled scopes. The expanded run passed 2,026 tests with two expected failures. The final schema change passed 142 focused tests and all 72 import checks. Three independent Sol reviewers verified the corrections.

[apis #823](https://github.com/DevelopmentFinanceObservatory/apis/pull/823) at `db57f7b31` integrates the revised #817. The default v1 schema check, 47 conformance cases, ten journeys and 16 scripted tasks passed again. Both SDK codecs preserved all eight ids. Seven base vectors used serialized Search definitions and the derived vector used its public definition.

The live evidence listed above remains outstanding. The identity setting remains off.
