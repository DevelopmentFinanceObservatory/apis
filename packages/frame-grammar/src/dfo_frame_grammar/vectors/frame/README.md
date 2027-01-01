# Frame vectors

The golden vectors of `contract/docs/frame-grammar-v1.md`, one JSON file per case. Where that document and these vectors disagree, **the vectors win**, and the disagreement blocks a release. `frame-vector.schema.json` gives the record and describes each field.

They ship as package data, so a consumer that installs the package always has the suite and cannot run against none.

The expected output is captured from this implementation. The suite shows that it has not drifted, and not that the document alone is enough to reproduce it.

## `kind: "frame"`

An input frame, its canonical bytes and its `content_version`. The order of `rows` and `role_keys` in the input has no meaning. A conformance run on a positive vector makes three checks:

1. The frame built from `role_keys` and `rows` has `expected_columns`.
1. Its bytes equal `canonical_bytes`, in hex.
1. Its digest mints `expected_content_version`.

`expected_document` is the normalised document before JCS, and `expected_preimage` the document whose hash gives the token, so a reader can check both steps without this implementation. A negative vector is refused when the frame is built.

## `kind: "content_version"`

A `frame_sha256` given directly, with the preimage and token it mints. Its negative vectors have a malformed digest, which building a frame never produces.

## Failure-category vocabulary

A published category is permanent, and a changed meaning gets a new one. `unknown_member`, `invalid_facet_axis`, `invalid_facet_basis`, `invalid_facet_ref`, `duplicate_source`, `duplicate_axis` and `conversion_null` are retired and never reused.

| Category              | Refuses                                                                                                                                                                                                                 |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_violation`    | Any malformed input without a more specific category: an unknown or missing column, a cell of the wrong type, a role named as a reserved column, a `stat_var` without `dcid:`, or an empty reference. |
| `lone_surrogate`      | An unpaired UTF-16 surrogate in a string.                                                                                                                                                                               |
| `non_finite_number`   | A `value` that is `NaN`, infinite, or an integer too large for a double.                                                                                                                                                |
| `invalid_time_period` | A `time_period` outside the grammar's point and interval forms.                                                                                                                                                         |
| `invalid_unit`        | A unit-request or composed-unit object that breaks its closed shape.                                                                                                                                                    |
| `duplicate_row_key`   | Two rows of one grain: equal in every cell except `value`, `reporting_organisation` and `status`.                                                                                                                       |
| `invalid_digest`      | A `frame_sha256` that is not 64 lowercase hex characters.                                                                                                                                                               |

## Two validators, two jobs

`uv run contract/tools/validate_frame_vectors.py` checks that each file is consistent in itself: the bytes are the JCS of the document, and the digest and token follow from them. It never imports `dfo_frame_grammar`, so it cannot accept a vector that drifted with the implementation. `packages/frame-grammar/tests/test_vectors.py` runs the implementation against every vector.

## Convergence pairs

These pairs have different inputs and one `expected_content_version`, so a consumer must not assume that tokens are unique across the suite:

- `frame-row-order-input-converges` and `frame-row-order-shuffled-converges`
- `frame-value-int-spelling-converges` and `frame-value-float-spelling-converges`
- `frame-unicode-decomposed-converges` and `frame-unicode-precomposed-converges`
- `frame-multi-role-unicode-order` and `frame-row-key-decomposed-spelling-converges`

## Adding a vector

1. Confirm that `contract/docs/frame-grammar-v1.md` defines the behaviour. The suite does not decide rules.
1. Pick an unused `name` and write `<name>.json`. Compute every expected field with `Frame.build`, `canonical_frame_bytes` and `mint_content_version`, never by hand. For a negative vector, use the category the implementation raises.
1. Run both validators.
