# Contract tools

Run these commands from the apis root. Edit client data in `packages/client-contract/src/dfo_client_contract/`. The identity, unit and version id vectors are in `contract/vectors`, and the frame, rolling, description and provenance document vectors are in the packages that distribute them. Each file has one copy.

```bash
python contract/tools/validate_client_contract.py
python contract/tools/mirror.py
```

The last command stages a temporary release and runs the validator there. An explicit target must be a disposable checkout. Staging replaces the six package directories, managed contract files and the entire mirror tools directory. Run the other validators and their tests in apis.

Only release commits on apis main qualify. Before the first release, replace the spec-kit CI calls to the retired validators and tools/tests with the staged client validator and standalone package tests. Staging refuses workflows that reference retired tools.

Publication stays off until spec-kit dev is frozen at `contract/SOURCE`, main includes that revision and has branch protection, and the release workflow has a mirror token and `DFO_CONTRACT_MIRROR=true`. If dev advances, import its changes before publishing. The publisher must be allowed to update main directly under every active pull request rule. The workflow checks the actual publisher before staging and runs the standalone package suites against the staged tree. A published API release then updates main and its tag atomically. If a release lacks its tag, compare APIS_REVISION with the release commit, inspect the failed run and rerun that release after correcting the cause. Never move a published tag or replay an older release over a newer one.

## Validators

Validators for the registries and the conformance vector suites. Each script checks committed JSON against its schema and against the rules the schema cannot express. None of them generates files or imports the package whose vectors it checks. Their tests are in `contract/tools/tests`.

`validate_registry.py` validates `registries/codes.json` against `schemas/registry/code-registry.schema.json` (which enforces field shapes, the lower-snake-case code pattern, and the closed endpoint/door/channel vocabulary documented in `schemas/registry/README.md`) and checks what a JSON Schema cannot express on its own: code uniqueness, sort order, classification/channel consistency, the sort order of each mapping's `operations`, that every endpoint in the schema's `endpoint` enum has exactly one operation rule, byte-identity with the packaged mirror, and `registries/operation-corrections.json`. It then compares the registry with a baseline, the registry consumers pin, and fails on a changed published entry or a narrowed mapping. A published operation may leave a mapping only when it is retired (no endpoint's operation rule lists it), moved (another mapping of the same code serves it on the same channel and status), or corrected (the corrections file names its code, endpoint, channel and operation with a reason). The baseline is `--baseline <ref>`, or else the latest `v*` tag reachable from HEAD; with neither the script refuses to run, and CI passes the PR base or the previous push tip. It is a PEP 723 script. Run it with:

```bash
uv run contract/tools/validate_registry.py --baseline origin/main
```

`validate_limit_registry.py` validates `registries/limit-names.json` against `schemas/registry/limit-name-registry.schema.json` and checks what the schema cannot express: entries sorted by `name` with each `name` once, and byte-identity with the packaged mirror. It does not import `dfo_spec_kit`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_limit_registry.py
```

`validate_flow_role_axes.py` validates `registries/flow-role-axes.json` against `schemas/registry/flow-role-axis-registry.schema.json` and checks what the schema cannot express: entries sorted by `role` with each `role` once, and byte-identity with the packaged mirror. It does not import `dfo_spec_kit`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_flow_role_axes.py
```

`validate_warning_reasons.py` validates `registries/warning-reasons.json` against `schemas/registry/warning-reason-registry.schema.json` and checks what the schema cannot express: entries sorted by `code` then `reason` with each pair once, every `code` an active warning in `registries/codes.json`, and byte-identity with the packaged mirror. It does not import `dfo_spec_kit`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_warning_reasons.py
```

`validate_unit_registry.py` validates `registries/units.json` against `schemas/registry/unit-registry.schema.json` (closed rows per kind, member types and the `format_version` pin) and checks what the schema cannot express: rows sorted by `ref` with each `ref` once, `currency_codes` sorted, `currency_nouns` sorted by code and naming only listed codes, no row that also matches a currency prefix rule, and byte-identity with the packaged mirror. It does not import `dfo_spec_kit`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_unit_registry.py
```

`validate_vectors.py` validates every file under `vectors/identity/` against `schemas/vectors/identity-vector.schema.json` (which enforces field shapes, the positive/negative structural split, and the closed `failure_category` vocabulary documented in `schemas/vectors/README.md`) and checks what a JSON Schema cannot express on its own: that each file's name matches its own `name` field, that every `name` is unique across the suite (`spec_id` is deliberately **not** required unique, the `facets-explicit-empty-object-converges`/`facets-omitted-member-converges` pair legitimately shares one, proving two spellings converge on one id), and, for every positive vector, that `canonical_bytes` is genuinely `JCS(expected_projection)` and `spec_id` is genuinely `"spec_"` plus the first 32 lowercase hex characters of `SHA-256(canonical_bytes)`. It does not re-implement the identity algorithm's normalisation steps, so it does not check `expected_projection` against `input`/`input_bytes`. That is the reference implementation's job, not this fixture-format validator's. Also a PEP 723 script:

```bash
uv run contract/tools/validate_vectors.py
```

`validate_frame_vectors.py` validates every file under `packages/frame-grammar/src/dfo_frame_grammar/vectors/frame/` against `frame-vector.schema.json` beside them, and checks what the schema cannot express: file names match names, names are unique, the suite meets its floor, both classifications are non-empty, vectors over one frame digest share one token and vectors over different digests mint different tokens, and every positive vector's stored bytes, digests and `content_version` are self-consistent. It never imports `dfo_frame_grammar`. `packages/frame-grammar/tests/test_vectors.py` drives the real implementation. Also a PEP 723 script:

```bash
uv run contract/tools/validate_frame_vectors.py
```

`validate_provenance_docs_vectors.py` validates every vector under `packages/provenance-docs/src/dfo_provenance_docs/vectors/` against `provenance-docs-vector.schema.json` beside them, and checks what the schema cannot express: file names match ids, ids are unique, the suite meets its floor, every reason in the schema's vocabulary has a rejection vector, and every function has an accepting vector. It does not import `dfo_provenance_docs`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_provenance_docs_vectors.py
```

`validate_descriptions_vectors.py` validates the step, description and operation schemas under `packages/descriptions/src/dfo_descriptions/schemas/`, checks `operations.json` against its schema and for what the schema cannot express (each op once, the nine analysis operations, each reason once per op, roles exactly when an op takes them), and checks every vector under `packages/descriptions/src/dfo_descriptions/vectors/` against `descriptions-vector.schema.json` and its input against the schema it names, with the verdict the vector states. It also checks file names, id uniqueness, the suite's floor, a rejection vector per structure reason, and an accepting and a rejecting vector per schema. It does not import `dfo_descriptions`, so the structure rules are checked by that package's `tests/test_vectors.py`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_descriptions_vectors.py
```

`validate_client_contract.py` validates the client contract under `packages/client-contract/src/dfo_client_contract/` against its schemas, then checks what they cannot express: `actions.json` holds one row, in code order, for each active refusal code in `registries/codes.json` that reaches a problem document or a no_data reason and that a `/v2`, `/v` or platform reply carries, with a gap kind exactly for the no_data reasons; `client-codes.json` lists each code a client raises itself once, in code order, a code shared with the registry only where it means the same there (the same status where the row has one, the same retryable value, and an action raising the row's class), each with a class `client-codes.schema.json` lists and a retryable flag; `proxy-codes.json` and `warning-codes.json` list their codes once, in code order, apart from every other table except that a proxy code may share a registry code that means the same there, and the warning codes are those the client rules issue; `route-tombstones.json` holds route patterns that do not overlap; each `DatasetRef`, saved-file and provenance example gets the verdict it states, each reading-order vector orders its columns and rows as the rule does, and each file-selector vector's query is the one the rule builds. Each saved file's `dfo.format_version` is `3` when a `dfo.steps` item holds `per` (which only a derived member's recipe has, and which names no role the item's `by` names), `2` or `3` for any other derived file, which readers accept and writers write as `2`, and `1` for a file with no derived member. In an API checkout it also checks each website tombstone recovery path and method against the packaged v2 OpenAPI document. It does not import `dfo_client_contract`, whose `tests/test_rules.py` replays the rule vectors. Also a PEP 723 script:

```bash
uv run contract/tools/validate_client_contract.py
```

`validate_unit_vectors.py` validates every file under `vectors/units/` against `schemas/vectors/unit-vector.schema.json`, and checks what the schema cannot express: file names match names, names are unique, the suite meets its floor, and every classification, compare outcome and typed-unit kind has a vector. It does not import `dfo_spec_kit`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_unit_vectors.py
```

The `test-extras` job in `.github/workflows/ci.yml` runs every `validate_*.py` through `validate_all.sh`, then `check_preview.sh` and `pytest contract/tools/tests`. It runs on every pull request and on every push to `dev` or `v2`, unless the tree already passed. A draft pull request runs no jobs until it is marked ready for review.
