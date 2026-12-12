Verdict: Step 3's "Consumers: none" is false, and the step is larger than 5.5 to 9 describes, because `ai` and spec-kit also hash ids and the `identity_version` plumbing is not the column the plan names. The rest of the code claims hold.

Findings, most important first.

1. `ai` mints and verifies `spec_` ids itself. Changes size, and moves a consumer change into step 3 or earlier. Confidence high.
   - `ai/services/data-mcp/src/data_mcp/definitions/identity.py:45-77` hashes `"spec_" + sha256(rfc8785(identity))[:32]` without spec-kit.
   - `definitions/writes.py:134,171` (`windowed_identity`, `unit_identity`) mint new ids for window and unit edits.
   - `ai/services/harness/src/harness/cards/units/switch.py:180` and `series.py:158` do the same. `verify_write` refuses any id that does not reproduce.
   - `ai/services/harness/src/harness/agents/planner/run.py:191` matches `spec_[0-9a-f]{32}`.
   - 07 §5 Step 3, "Consumers: none", and the section 10 row for "Content hashes" (`ai` recomputes content hashes, replay keys; that row covers content hashes only) say nothing about this.
   - Version 2 hashes an `absent` slot per excluded family property (05-target-contract.md line 372). These edit helpers would then produce version 1 shaped ids that mismatch. They need a server edit route, or a port of the taxonomy.
   - Effect: this work is not in the 5.5 to 9. It must land with or before the first served v2 id.

2. spec-kit is a producer and gate, not mentioned. Changes size and order. Confidence high.
   - The hash is `dfo_spec_kit.identity` (`spec-kit/python/spec-kit/src/dfo_spec_kit/identity/core.py:58`, `IDENTITY_VERSION = "spec1"`).
   - It refuses any other `identity_version` as `unsupported_identity_version` (core.py:528).
   - `spec-kit/schemas/vectors/README.md:31` says a new version gets its own vector set and schema.
   - apis pins spec-kit by git rev (`/home/user/apis/pyproject.toml:416`).
   - So step 3 needs a spec-kit release, a new vector schema and a pin bump. The 137 vectors exist there (58 positive, 79 negative), and 07 line 107 moves them into `apis/contract/`.
   - Effect: a cross-repo release before the rehearsal can use real code.

3. "The version is read from `spec_registry.identity_version`" is partly true. Changes size. Confidence high.
   - The column exists (`src/dataset_store/migrations/0002_spec_registry.sql:11`, NOT NULL text).
   - It is written from the constant `_SPEC_IDENTITY_VERSION = "spec1"` (`src/spec_registry/registry.py:37,110`).
   - The version is also a hashed member of the identity document. `identity_version` is hard-coded "spec1" in `search/engine/spec_id.py:246`, `unit/bind.py:561`, `region/reading.py:842` and `datasets_api/adapter.py:201`.
   - Search's wire model is `Literal["spec1"]` (`src/search/models/identity.py:540`).
   - The SDK wire type is `Literal["spec1"]` (`sdk/python/src/dfo/_generated/wire.py:3378`).
   - Tests assert refusal of "spec2" (`tests/models/test_edge_cases.py:360`, `tests/spec_registry/test_identity.py:61`).
   - Reading the version from the column means changing all of these and the generated SDK types.

4. Step 3 contradicts itself on issuing ids. Changes order. Confidence medium.
   - "Search mints version 2 from the taxonomy" is inside the step, yet "No id is issued" and the point of no return is the first served id in step 4.
   - Search's `compute_spec_id` and `mint_identity` are the live mint path (`search/engine/spec_id.py:262-300`). Merging the producer change in step 3 serves v2 ids unless a flag gates it. The plan names no flag.

5. "Datasets drops `canonical_identity`, `served_spec_id` and `spec_alias`" understates the callers. Changes size. Confidence high.
   - `canonical_identity` is also called by Search at `spec_id.py:257`, `bound_values.py:1560,4164`, `sources/mint.py:866`, `region/reading.py:860` and `scope/compile.py:312`.
   - `served_spec_id` feeds `doors/heads.py:49,175` and `spec_alias` feeds `version_store.py:2153` and `subject_ids.py:5-26`. These are frozen v1 code that stays until step 4 (heads) and step 6.
   - `spec_alias` is migration 0028, and `tests/platform/test_migrations_immutable.py` exists, so dropping it needs a new migration.
   - Dropping alias reads in step 3 breaks version-addressed reads of old posted ids while v1 is live.
   - `spec_id` is also persisted in `version_records` (0004), `rendering_name` (0061) and `presentation_store` `frame_spec_id` (migrations 0012 to 0019). `collection_member` and `identity_quarantine` (0002) are further persisted forms. The rehearsal must cover collection ids (`col1`), which the plan does not name.

5b. Persisted ids outside apis are not in the step 4 rewrite list. Changes size. Confidence medium.

- Step 4 rewrites stored `ops_` and `ocv_` references. The website `share_ref` table stores `spec_id` and a v1 `identity` jsonb (`website/db/migrations/0003_search_shares.sql`).
- `ai`'s frame store is keyed by `FrameRef(spec_id, content_version)`. Only redirects and the id map are mentioned (07 line 185).
- Consumers validate the id shape: `website/src/lib/search/versionLink.ts:33`, `sdk/python/src/dfo/_core/types.py:49` and `sdk/typescript/src/core/ref.ts:208`. The grammar stays, so this is fine if the grammar stays 37 characters.

6. 07 line 75 says offline replay compares ids "under the id map after step 3". Minor. Confidence medium.
   - Step 3 ships a rehearsal report, not an id map table; the table ships in step 4.

Claims checked and true:

- Both Search and Datasets mint ids: `search/engine/spec_id.py:262` and `datasets_api/kinds/spec_id.py:406` via `spec_registry/identity.py`.
- 137 identity vectors: `spec-kit/vectors/identity` holds 137 json files (README says 58 positive, 79 negative).
- 50 unit vectors: `spec-kit/vectors/units` holds 50 files.
- Registry row stores `identity_bytes`, with `identity_version` as a column: `0002_spec_registry.sql:10-14`.
- `spec_alias` exists with posted and served columns: `0028_spec_alias.sql:19`.
- `spec_` prefix and 37-character grammar: `search/engine/spec_id.py:3`.
- `canonical_identity` exists: `packages/dfo-data-tools/src/code_index/members.py:1135`.

Not checked:

- The production registry contents, collision counts and "two recorded releases" (cannot be checked from the repositories).
- Whether a node-alias table exists today; a grep found none.
- Taxonomy size.
- Whether `ai`'s GCS keys are persisted at scale.
- The infra repository.
- 05's v2 edit routes.
