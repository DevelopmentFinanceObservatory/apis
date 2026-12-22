# Contract tools

Run these commands from the apis root. Edit client data in `contract/client` and vectors in `contract/vectors`. Capture the served schema from a clean checkout as described in the [client instructions](../client/README.md). The schema and its capture revision are independent of the recorded scenarios.

```bash
python contract/tools/check_package_data.py --write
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

`validate_client_contract.py` validates the client contract under `packages/client-contract/src/dfo_client_contract/` against its schemas, then checks what they cannot express: every `strict-fields.json` pointer resolves in `served/openapi.json` and stays required and non-nullable, or keeps its enum values; `actions.json` holds one row, in code order, for each active refusal code in `registries/codes.json` that reaches a problem document or a no_data reason, with a gap kind exactly for the no_data reasons; `client-codes.json` lists each code a client raises itself once, in code order, a code shared with the registry only where it means the same there (the same status where the row has one, the same retryable value, and an action raising the row's class), each with a class a scenario names and a retryable flag; `proxy-codes.json` and `warning-codes.json` list their codes once, in code order, apart from every other table except that a proxy code may share a registry code that means the same there, and the warning codes are those the client rules issue; `served/openapi.json` holds the Search, Datasets, Graph, Presentation and Skills surfaces and nothing outside them but the platform's `/codes` route; each recorded scenario's requests match a served route and its JSON bodies validate against that route's schemas, where a required member stays required when it admits null; every problem document in a scenario, synthetic ones and failed operations' errors included, carries an active code registered at its status or a code `proxy-codes.json` lists at its status, and one with a proxy code is `application/problem+json` with the common members, its own status and `retryable` true, or `retryable` false for `invalid_api_key`, `origin_not_allowed` and `route_removed`; no 202 in a scenario reads `done`; each recorded scenario names the commit in `scenario-source.json`; each scenario's `expect` equals the outcomes its steps reach over its exchanges, with refusals' error classes and gap kinds from `actions.json`, each error the client raises itself carrying its code and class from `client-codes.json`, a repeated refused request counted a retry only where the retry rules allow one, a record that stops retrying while a retry remains refused, and the waits before retries and the warnings response headers issue derived; each POST carries its body, each build posts the body its spec, narrowing, layout and, for a fetch or a mint, party totals give, each dataset's columns are the reading-order rule's order of the downloaded Parquet files' columns, each Search request posts the whole body its steps derive, each poll names the operation the client holds, and each signed download is the URL its redirect names; each body file a record names is a bare file name in `scenarios/` and no symlink; every absolute URL a record holds is a signed URL on the storage host with the redacted query, or a `location` under the base URL; each `DatasetRef` and provenance example gets the verdict it states, each reading-order vector orders its columns and rows as the rule does, and each file-selector vector's query is the one the rule builds. For an `analysis` step, each POST carries the body `analysis_body` derives from the step's tree and `latest`; a 202 is answered by a post of the same body again, after the wait `analysis_wait` gives (the `Retry-After` header, else `retry_after_s`, held between 1 and 60 seconds), and the waits are the outcome's `pending_waits`; and `tree_argument_problems` holds each tree to the rules the served document leaves open: `allow_sparse_breakdowns` only on `aggregate` and `rank`, and only as true; `partition_by` only on `rank`, as a non-empty list of distinct non-empty strings none of which `rank_by` names; a `verb` that is a string and a `rank_by` that is a list of strings. Each saved file's `dfo.format_version` is `3` when a `dfo.steps` item holds `per` (which only a derived member's recipe has, and which names no role the item's `by` names), `2` or `3` for any other derived file, which readers accept and writers write as `2`, and `1` for a file with no derived member. During `record`, a pending analysis that waits more than 600 seconds in total fails the recording. In an API checkout it also checks each website tombstone recovery path and method against the packaged v2 OpenAPI document. It does not import `dfo_client_contract`, whose `tests/test_rules.py` replays the rule vectors. Also a PEP 723 script:

```bash
uv run contract/tools/validate_client_contract.py
```

`capture_client_contract.py` refreshes the client contract from dfo-apis. `openapi --dfo-apis PATH` builds the composed app in that checkout's environment, in process, and writes `served/openapi.json` and `served/SOURCE.json`, refusing a checkout with uncommitted changes or untracked files and an environment out of step with its `uv.lock`; `record` runs the contract's scenarios against a base URL, dev by default, with `--cloud-run-token` sending the gcloud account's ID token to that origin as dev requires, writes the records with every absolute URL's query redacted and a local app's signed URLs written as storage URLs, refusing a record that still names any other host, derives the synthetic ones and validates the result, and `record --offline` derives the outcomes again from the records with no request. A recorded scenario holds only exchanges the server made. `record` refuses a recorded scenario that a canned exchange answered, and a synthetic derivation makes no request. Nothing in a record marks an exchange as canned, so `validate_client_contract.py` cannot check this rule and the capture enforces it. It reads and writes a binary body only through a bare file name beside its record, and refuses a name that is absolute or leaves that directory, or a symlink, before it reads or writes anything. It imports its outcome rules from `validate_client_contract.py`. `packages/client-contract/README.md` has the recipe. A PEP 723 script whose tests run without network:

```bash
uv run contract/tools/capture_client_contract.py record --cloud-run-token
```

`validate_unit_vectors.py` validates every file under `vectors/units/` against `schemas/vectors/unit-vector.schema.json`, and checks what the schema cannot express: file names match names, names are unique, the suite meets its floor, and every classification, compare outcome and typed-unit kind has a vector. It does not import `dfo_spec_kit`. Also a PEP 723 script:

```bash
uv run contract/tools/validate_unit_vectors.py
```

The `test-extras` job in `.github/workflows/ci.yml` runs every `validate_*.py` through `validate_all.sh`, then `check_preview.sh` and `pytest contract/tools/tests`. It runs on every pull request and on every push to `dev` or `v2`, unless the tree already passed. A draft pull request runs no jobs until it is marked ready for review.

## Compare the deployed surfaces

Before promotion, check the candidate against the surface switches on each target service. Filter the service description to those flags before passing it to the checker. A changed set requires a fresh capture and regenerated consumers.

```bash
set -o pipefail
gcloud run services describe "$SERVICE_APIS" --region "$REGION" --project "$PROJECT_ID" --format=json |
  jq '[.spec.template.spec.containers[0].env[] | select(.name | test("^DFO_[A-Z_]+_SURFACE$")) | {key:.name,value:.value}] | from_entries' |
  python contract/tools/served_openapi.py --check-surfaces
```
