# contract/vectors/version-id

`version-id-vectors.json` lets a client recompute the `cv_` id of a v2 version from its dataset, the digest of its rows and, for a derived version, its inputs and resolved periods. `version-id.schema.json` is the record schema, and `tests/apis/datasets/serving/builds/test_version_id_vectors.py` checks every vector against `dfo_apis.stores.database.version_id`.

The id is `cv_` and the first 32 hex characters of the SHA-256 of `preimage`, a JCS document in UTF-8. The preimage has these members:

- For every version: `dataset`, `identity_version` (`"cv3"`) and `rows_sha256`, the digest of the version's canonical rows.
- For a derived version, `inputs`, the `cv_` of every input by input name, and `resolved_periods`, which is `null` for a tree with no relative period. Only its `period`, `rule` and `from` are hashed, and `left_out` is not.
- `party_totals`, always `left_out`, only when an input leaves a party unstated and was read without its group totals.
- `left_out_members`, only when a sum of the definition leaves members out. It has one record for each member and each set of input versions a sum reads, ordered by `versions`, `column` and `member`. `versions` lists those input versions in id order, `refs` the other cells whose rows went with the member, `group` is `true` where the member is a group of them, and `unstated` lists the cells of rows that state no code. The last three are absent where they are empty or false.

To add a vector, add the record to `base` or `derived` and run the test. **Changing the `preimage` or `id` of an existing vector moves every stored version id, so it needs a new `identity_version`.**
