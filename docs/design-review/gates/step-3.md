# Step 3 · Identity version 2

Claimed by Jorge Rivera with Codex on 14 December 2026. Status **implementation in progress, gate pending**. Step 2 and step 3 run in parallel. Step 2 must pass before step 3 merges into v2.

[Draft apis #812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) carries the brief. Head `2759e8d2f` includes the candidate public base and derived grammars, separate legacy importer, fixture taxonomy, vectors, indexed-family exporter, inventory checks, collision report, and comparison of two offline replay manifests. The review fixes at `28f30a01f` reject changes to the datasets and fixed values of an established family, chained aliases, and non-NFC targets before hashing. The alias table and invariant maps are immutable after validation.

With the pinned spec-kit vectors at `d8ffbc5`, the focused pytest run passed 272 tests across `tests/apis/datasets/identities/test_derived_identity.py`, `tests/apis/datasets/identities/test_identity_v2.py`, `tests/scripts/test_identity_pilot.py`, `tests/apis/stores/specs/test_identity_vectors_cross_check.py`, and `tests/apis/search/models/terms/test_identity_vectors.py`. All 58 positive cases mapped consistently from 48 old ids to 48 new ids. All 79 negatives were refused. Ruff, ty, and 72 import contracts passed. The fixture export covers nine five-tuples.

[Draft apis #814](https://github.com/DevelopmentFinanceObservatory/apis/pull/814) at `cc80f56a4` reads the registry identity version and writes the recomputed document’s version. The 101 registry tests passed. Both drafts are dark-additive and introduce no setting.

The analytics dbt models read recorded events. The migration plan already names the analytics jobs that call the API. The earlier pause classified a log reader as an additional API caller in error.

The v2 project reported Cloud SQL Admin disabled and only a Terraform state bucket visible on 14 December. The scrubbed clone, production taxonomy and its frozen cutover snapshot, consumer inventory, held share, collision evidence, and two full release recordings remain outstanding. The comparison command has only run on test inputs. Shared OpenAPI and SDK integration and the default-off Search and Datasets integration still need implementation. The gate has not run. No durable v2 id has been issued by this work.

The draft step 2 OpenAPI at `5f8646759` rejected all eight canonical definitions in `contract/identity-v2/vectors.json`. Its shape omits `population_type` and `stat_type`, its currency selector accepts only strings, and its derived definition rejects `identity_version`. Step 3 uses a versioned stored definition for both base and derived datasets. The `derive` request itself carries inputs and steps. Align the shared grammar before the gate.

An in-memory check against #813 passed all eight `Dataset.definition` reads and all eight `DatasetCreateRequest` restores when both referenced a `StoredDefinitionV2` union of `contract/identity-v2/definition.schema.json` and `contract/identity-v2/derived.schema.json`. The separate unversioned `derive` request also passed. This checks the proposed references only. The step 2 branch is unchanged.
