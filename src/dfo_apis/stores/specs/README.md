# `spec_registry`

`spec_registry` handles storage and identity validation for dataset specification definitions backed by PostgreSQL (`dataset_store`). It operates as an HTTP-free domain package consumed by `datasets_api` doors (`POST /api/datasets/register`, `POST /api/datasets`, `GET /api/datasets/{id}`, `GET /api/datasets/{id}/{content_version}`, and `POST /api/datasets/{id}/{content_version}/pin`) and materialisation workflows.

## Identity architecture

### Specification identity (`spec_id`)

A specification identity is a deterministic content hash computed over the identity-core definition.

Given an identity-core document, `spec_registry.identity.recompute_identity` projects and normalises fields via `dfo_spec_kit.identity.build_projection`, serialises to canonical JSON (JCS / RFC 8785) via `dfo_spec_kit.identity.canonicalize`, and hashes the result using SHA-256 via `dfo_spec_kit.identity.mint_spec_id`.

The identifier uses the `spec_` prefix followed by the first 32 lowercase hexadecimal characters of the SHA-256 digest of canonical JCS bytes (for example, `spec_0123456789abcdef0123456789abcdef`). Only fields within the identity-core document participate in identity computation. Envelope metadata (`schema_version`, execution options, presentation preferences) is excluded.

The compact UTF-8 JSON encoding of the identity document has a maximum size of 65,536 bytes (`_MAX_IDENTITY_DOCUMENT_BYTES`). Payloads exceeding this limit raise `dfo_spec_kit.identity.IdentityError` (`input_limit_exceeded`).

```
Identity Core Document -> Projection -> Canonical JCS Bytes -> SHA-256 -> spec_<hex[:32]>
```

Identity version 2 canonicalisation writes each node under its first name, which `taxonomy/aliases.json` maps every later name to. A first name never changes. An alias row maps a new name to a first name, and its key is a name no identity has used: the served graph does not have it when the row lands, and never had it. The table then leaves a stored identity as stored and its id where it is. A caller's words that use the new name mint the id of the first name.

A rename puts its row in an image that takes traffic before the graph release that adds the new name is published. Otherwise the serving image, which has no row yet, issues ids under the new name. The next deploy's store check then refuses the row, and the two names keep two ids. Once the graph serves both names with no row, the two names keep two ids. Two gates enforce the rule. First, at authoring, CI refuses a table that drops a row, changes a row's first name, keys a row by a first name, or adds a key the working taxonomy states, compared with the pull request's base (`contract/tools/validate_identity_rules.py`, run by `contract/tools/validate_all.sh`). The taxonomy list covers the five-tuple members, properties, datasets, member provenances, fixed binding values and variable codes of every family, and it only grows, so it also covers such a name after the graph drops it. The graph half of the rule is a read the author runs for each key the check lists as added, against the graph release the change serves with:

```sh
curl -sS -X POST "$SEARCH_GRAPH_BASE/core/api/v2/node" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  -H "x-graph-token: $SEARCH_GRAPH_TOKEN" -H 'content-type: application/json' \
  -d '{"nodes": ["<key>"], "property": "->typeOf"}'
```

A key the graph has answers with its `arcs`, such as `{"data": {"country/KEN": {"arcs": {"typeOf": ...}}}}`. A key it lacks answers `{"data": {"<key>": {}}}`. The key must also be neither a party the code index lists (`CodeIndex.parties`) nor a provenance the code index declares, since the graph check accepts those names with no graph read. The code index ships with the graph release, so no packaged list in this repository holds its parties, and the author checks them against the bound release's index. A key that fails any of these tests stays out of the table.

The graph read is the author's step, and no CI job runs it. It covers the names no packaged list holds: places and other node dcids, and code index parties. It cannot see a name the graph served once and has since dropped, and such a name is still an invalid key. Only the taxonomy list catches it, for the names the taxonomy states. The enforced half of this step is the deploy's store check: `held_digests` runs `alias_keys.held_alias_keys` over every registry definition and definition row, and before traffic moves it refuses, with `alias_key_held` and exit 5, an image whose alias key names an identity the store holds. That check sees only the stores this service reads. Where both miss a broken row, a document a caller saved (a website permalink, a dfo-ai request, an SDK script) and posts again takes the first name's id, so its id moves. A row the store holds is refused at the next deploy. The remedy for a refused row is to remove it, and the two names then keep two ids.

Ids also hash definitions canonicalised under the two taxonomy files, so those follow the same rule. `taxonomy/cutover.json.gz` is frozen: once committed, its content never changes. `taxonomy/working.json.gz` only grows: a family may gain members and datasets as `Taxonomy.check_extension` allows, and no family or binding it states changes or goes. `scripts/identity_taxonomy.py --write` writes both files on the first export, and after that replaces the working file alone. The same CI check (`contract/tools/validate_identity_rules.py`) refuses a cutover file whose content differs from the base's, a working file that does not extend the base's, and a checkout missing any of the three files.

A definition that states a family reads the family's members from the working taxonomy when it builds (`runtime.legacy_member_document`), so a taxonomy change to that family changes the rows of a base built after it, by design.

## Storage contracts

`spec_registry` interacts with PostgreSQL (`datasets` schema) using the following relational model:

| Table | Primary Key | Description |
| --- | --- | --- |
| `datasets.spec_registry` | `spec_id` | Canonical identity record storing `identity_version` (e.g., `spec1`), `identity_bytes` (JCS bytes), `identity_digest` (full SHA-256 hex digest), and registration timestamp. Written once, immutable. |
| `datasets.spec_definition` | `(spec_id, schema_version)` | Append-only store for complete canonical definitions storing `definition` JSONB derived from canonical `identity_bytes`. Keyed by version to allow definitions to evolve while preserving identity bytes. |
| `datasets.identity_quarantine` | `id` (bigserial) | Quarantine log for identity collision records (`id_kind` `spec`), storing `held_bytes`, `incoming_bytes`, and `trace_id`. |
| `datasets.spec_alias` | `(posted_spec_id, served_spec_id)` | One row per served id a posted id has resolved to, with `bound_at`. Both ids reference `datasets.spec_registry`. |

### Write transactions (`SpecRegistry` / `LiveSpecRegistry`)

The `SpecRegistry` protocol defines the write interface:

```python
class SpecRegistry(Protocol):
    def register_definition(
        self,
        *,
        identity_definition: object,
        schema_version: int,
        supplied_spec_id: str,
        trace_id: str | None = None,
    ) -> RegisteredDefinition: ...

    def register_served_definition(
        self,
        *,
        served: RecomputedIdentity,
        schema_version: int,
        posted_spec_id: str | None,
        trace_id: str | None = None,
    ) -> StoredDefinition: ...
```

#### Registration semantics and collision handling

1. **Identity Verification**: `register_definition` recomputes the identity from `identity_definition`. If `supplied_spec_id` differs from the computed `spec_id`, it raises `SpecIdMismatch`.
2. **Canonical Insertion**: Executes `INSERT ... ON CONFLICT (spec_id) DO NOTHING RETURNING spec_id` against `datasets.spec_registry`.
3. **Idempotency and Quarantine**:
   - On successful row insertion, the canonical definition is written to `datasets.spec_definition`.
   - If the row already exists, `identity_bytes` are read back and compared byte-for-byte with incoming canonical bytes.
   - When bytes match, the identifier is checked against `datasets.identity_quarantine`. If quarantined, it raises `IdentityQuarantined`. If unquarantined, it writes to `datasets.spec_definition` if missing and returns `RegisteredDefinition(inserted=False)`.
   - When bytes diverge, stored and incoming bytes are written to `datasets.identity_quarantine` in an independent transaction. The system logs `identity_collision_quarantined` and raises `IdentityCollision`.

#### Served definitions and alias bindings

`register_served_definition` returns the stored definition of a served identity, the canonical form of a posted identity under the code index. One transaction checks `datasets.identity_quarantine` for the served id, the posted id and each served id `datasets.spec_alias` already binds to either, reads the served definition, registers it with the steps above when absent, and inserts the `(posted_spec_id, served_spec_id)` row into `datasets.spec_alias` with `ON CONFLICT DO NOTHING` as its last write. A `posted_spec_id` of `None` binds nothing. A quarantined id among those checked raises `IdentityQuarantined`, the rule `read_definition` and `read_served_spec_ids` apply to a read under the posted id, so a posted id refuses here in every state where a read or an address under it refuses. The identity bytes the registry has under the served id are compared with the incoming ones whether or not the definition is already stored, and a mismatch quarantines the served id and raises `IdentityCollision`. A call that raises inserts no alias row.

### Read interface (`SpecReader` / `LiveSpecReader`)

The `SpecReader` protocol defines read-only retrieval:

```python
class SpecReader(Protocol):
    def read_definition(
        self, spec_id: str, *, schema_version: int | None = None
    ) -> StoredDefinition | None: ...

    def read_definitions(self, spec_ids: Sequence[str]) -> dict[str, StoredDefinition]: ...

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None: ...
```

#### Read semantics

- **Quarantine Check**: Every read checks `datasets.identity_quarantine` for the requested `spec_id` and for each served id `datasets.spec_alias` binds to it, in one statement of the read's transaction. When any of them is quarantined, `IdentityQuarantined` is raised, naming the quarantined id.
- **Missing Records**: Unknown identifiers return `None` (or omit the key in `read_definitions`).
- **Version Resolution**: When `schema_version` is omitted in `read_definition` or `read_definitions`, the reader selects the highest available `schema_version` for that `spec_id`.
- **Batch Reads**: `read_definitions` executes a single batched SQL query using `IN (...)`.
- **Served Ids**: `read_served_spec_ids` returns the served ids `datasets.spec_alias` binds to a posted id, newest `bound_at` first, an empty tuple for a registered id with no binding, and `None` for an unregistered id. It raises `IdentityQuarantined` under the quarantine check above. One transaction makes the three reads.

## Error hierarchy and wire mapping

All domain exceptions inherit from `SpecRegistryError`. Store operations catch database driver exceptions, suppressing raw driver messages and exposing SQLSTATE codes when present.

| Exception | Cause / Condition | HTTP Status (in `datasets_api`) |
| --- | --- | --- |
| `SpecIdMismatch` | Client-provided `spec_id` differs from server-recomputed identity. | `422 Unprocessable Entity` (`spec_id_mismatch`) |
| `IdentityCollision` | Stored `identity_bytes` differ from incoming canonical bytes for the same id. Both are quarantined. | `500 Internal Server Error` (`identity_collision`) |
| `IdentityQuarantined` | Identifier is present in `datasets.identity_quarantine`. Requests for this ID are refused. | `500 Internal Server Error` (`identity_quarantined`) |
| `SpecRegistryUnavailable` | Database connection pool exhausted (`PoolTimeoutError`). Transient condition. | `503 Service Unavailable` (`service_unavailable`) |
| `SpecRegistryStoreError` | Database query failure or connection error. | `503 Service Unavailable` (`service_unavailable`) |

## Integration with `spec-kit` and `datasets_api`

```
+--------------------------------------------------------------------------------+
|                                  datasets_api                                  |
|  (Doors: /register, POST /api/datasets, /{id}, /{id}/{ver}, /{id}/{ver}/pin)  |
+---------------------------------------+----------------------------------------+
                                        |
                                        | Calls SpecRegistry / SpecReader
                                        v
+--------------------------------------------------------------------------------+
|                                 spec_registry                                  |
|  - recompute_identity()                - LiveSpecRegistry                      |
|                                        - LiveSpecReader                        |
|                                        - Quarantine handling                   |
+-----------------------+--------------------------------+-----------------------+
                        |                                |
                        | Uses canonicalization          | Reads/Writes
                        v                                v
+---------------------------------------+  +-------------------------------------+
|               spec-kit                |  |            dataset_store            |
|  - identity.build_projection          |  |  (PostgreSQL tables in              |
|  - identity.canonicalize              |  |   datasets.* schema)                |
|  - identity.mint_spec_id              |  +-------------------------------------+
+---------------------------------------+
```

### Integration points

- **`spec-kit`**:
  - `spec_registry.identity` acts as an adapter over `dfo_spec_kit.identity`.
  - Normalisation, projection building, and canonical serialisation conform to RFC 8785 (JSON Canonicalization Scheme) implemented in `spec-kit`.
  - Spec ID minting uses `dfo_spec_kit.identity.mint_spec_id`.
- **`datasets_api`**:
  - **Register Door (`POST /api/datasets/register`)**: Calls `LiveSpecRegistry.register_definition`, which takes identity version 1 alone (`identity.posted_identity`), on a dedicated `ThreadPoolExecutor` with semaphore-gated backpressure. Maps domain exceptions to standard RFC 9457 problem details envelopes.
  - **Definition Retrieval Door (`GET /api/datasets/{id}`)**: Uses `LiveSpecReader.read_definition` and `read_definitions` to resolve canonical definitions prior to rehydration and materialisation.
  - **Mint Door (`POST /api/datasets`)**: Persists definitions to the registry during artefact materialisation workflows.
  - **Threading**: All `spec_registry` operations are synchronous. Callers in asynchronous contexts dispatch calls to dedicated thread poo
