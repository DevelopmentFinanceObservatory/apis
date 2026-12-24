# contract/vectors/version-id

`version-id-vectors.json` records the `cv_` id of a v2 version from its members, so a client can recompute a version id from its dataset, its rows digest and, for a derived version, its inputs and resolved periods. `version-id.schema.json` is the record schema. `tests/apis/datasets/serving/builds/test_version_id_vectors.py` checks the schema, the JCS preimage and the id of every vector against `dfo_apis.stores.database.version_id`.

## Format

The file is one JSON object with `format_version` (`1`), `base` and `derived`, each a list of vectors. Every vector has a unique kebab-case `name`, a `description`, the `dataset` id, the `rows_sha256` digest of its canonical rows, the `preimage` (the JCS document whose SHA-256 gives the id) and the expected `id`.

A base vector's preimage is `{"dataset", "identity_version": "cv3", "rows_sha256"}`. A derived vector adds `inputs`, the `cv_` of every input by input name, and `resolved_periods`, the record a derived version stores or `null` for a tree with no relative period. The preimage hashes `period`, `rule` and `from` of `resolved_periods`, and leaves `left_out` out. A derived vector may add `party_totals`, always `left_out`: an input leaves a party unstated and was read without its group totals. The preimage has the member only then.

The id is `cv_` and the first 32 hex characters of the SHA-256 of the preimage's UTF-8 bytes.

## Adding a vector

Add the record to the right list and run the test. A change to an existing vector's `preimage` or `id` moves every stored version id, so it needs a new `identity_version`.
