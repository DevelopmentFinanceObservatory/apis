# schemas/vectors

The identity vectors in `vectors/identity/` are the conformance target for the identity projection and canonicalisation (`dfo_spec_kit.identity.core`). An implementation in any language must reproduce every one, byte for byte and refusal for refusal. `identity-vector.schema.json` validates them and describes each field. This document states the rules the schema cannot, and the unit vectors are at the end.

## Format

A vector is one JSON file named `<name>.json`. No manifest lists the files, so adding a vector is adding a file.

- `format_version` is the version of the record format. It is independent of `identity_version` and of a definition's `schema_version`.
- A conformance run makes two checks on a positive vector: the built projection equals `expected_projection` as JSON, where member order has no meaning, and the JCS output equals `canonical_bytes` byte for byte.
- `name` is unique and `spec_id` is not. Vectors that share a `spec_id` prove that two spellings of one request converge, and pairs named `*-diverges-*` prove that two requests differ.
- A new `identity_version` gets its separate set of vectors and schema version, since it changes every id.
- Bytes are lowercase hex, as `spec_id` is.

## The positive/negative split

A positive vector is minted and has `expected_projection`, `canonical_bytes` and `spec_id`. A negative vector is refused before minting and has only `failure_category`. There is no partial result.

## input vs input_bytes

A vector has exactly one of the two.

- `input` is parsed JSON. The run starts at schema validation.
- `input_bytes` is the exact document in hex. The run starts at the strict parse. Use it whenever the outcome depends on encoding, such as duplicate keys, lone surrogates, `NaN`, numbers out of range, decomposed Unicode or escaped forms, because a tool that rewrites the fixture could lose what is tested. Use it too for the structural limits and the version gate, which the strict parse enforces.

Either classification can use either form.

## Failure-category vocabulary

A published category is permanent, and a changed meaning gets a new category. These categories name failures of the identity layer. They are separate from `registries/codes.json`, and a consumer maps them into its refusals, as the Search API maps `input_limit_exceeded` to `request_invalid`.

| Category                       | Stage             | Refuses                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------ | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `malformed_json`               | strict parse      | Bytes that are not JSON text.                                                                                                                                                                                                                                                                                                                                                                                                      |
| `duplicate_keys`               | strict parse, NFC | An object that repeats a key, either byte for byte or once its keys are NFC-normalised.                                                                                                                                                                                                                                                                                                                                            |
| `lone_surrogate`               | strict parse      | An unpaired UTF-16 surrogate in a string.                                                                                                                                                                                                                                                                                                                                                                                          |
| `non_finite_number`            | strict parse      | `NaN` or `Infinity` where a number is expected.                                                                                                                                                                                                                                                                                                                                                                                    |
| `number_out_of_range`          | strict parse      | A number whose magnitude exceeds 2^53-1. A value outside a schema bound is `schema_violation`.                                                                                                                                                                                                                                                                                                                                     |
| `input_limit_exceeded`         | strict parse, schema | Any structural or schema limit below.                                                                                                                                                                                                                                                                                                                                                                                           |
| `unsupported_identity_version` | strict parse      | An `identity_version` this parser does not implement. An absent one is `schema_violation`.                                                                                                                                                                                                                                                                                                                                         |
| `schema_violation`             | schema            | An absent or wrongly typed member, a violated constraint between members such as a `range` window with no endpoint, and any other schema failure without a more specific category.                                                                                                                                                                                                                                                  |
| `unknown_member`               | schema            | A member the schema does not declare, at any level.                                                                                                                                                                                                                                                                                                                                                                                |
| `invalid_binding_shape`        | schema            | A binding whose members do not fit its `state`: a `value` with `refs`, more than one of `ref`, `request` and `national_currency`, a facet `set` with a `request` or `national_currency`, or `national_currency` on an axis other than `unit`.                                                                                                                                                                                        |
| `invalid_unit_request`         | schema            | A unit `request` with `base_year` at prices other than `constant`, without it at `constant`, or with a `currency` string that is not upper-case ISO 4217. An unrecognised role name, a role value that is no string or an invalid `prices` is `schema_violation`, and an extra member on the role object is `unknown_member`.                                                                                                         |
| `empty_collection`             | schema            | An empty slot `set`, entity role array or facet `set`.                                                                                                                                                                                                                                                                                                                                                                             |
| `reversed_range`               | schema            | A `range` window with `start_year` after `end_year`.                                                                                                                                                                                                                                                                                                                                                                               |

Where two categories could apply:

- A binding with both a wrong sibling for its `state` and an absent or wrongly typed member is `invalid_binding_shape`.
- Structural limits are checked before `identity_version` is read, so an input that breaks both is `input_limit_exceeded`.
- A count limit is checked before the validity of the members counted. The facets object is the exception: an unknown axis is `unknown_member`, whatever the count.

## Limits

| Structural limit | Value                   | Schema limit    | Value |
| ---------------- | ----------------------- | --------------- | ----- |
| Definition bytes | 65,536                  | Slots           | 64    |
| Nesting depth    | 5, the root object is 1 | Roles           | 16    |
| String length    | 1,024 code points       | Values per role | 1,024 |
| Number length    | 16 characters           | Set members     | 1,024 |
|                  |                         | Facet axes      | 3     |

Values per role and set members are counted before duplicates are removed. Number length counts every character of the literal, with its sign, decimal point and exponent, so `-9007199254740991` is refused on length.

## Fixture vocabulary

The suite tests the algorithm and not the ontology. These spellings are reserved and permanent: `developmentFinanceFlow`, `country/FRA`, `country/TGO`, `country/USA`, `country/KEN`, `Malaria`, `GrantsScheme`, `OECD_DAC2A`, `USDollar`, `DevelopmentFinance`, `measuredValue`, `Nominal`, `Count_Person`, `Count_Person_Female`, `anotherShape`, `aggregation`, and any value that starts with `test/`.

## Coverage plan

Each vector's `coverage` tags name what it exercises. One planned case has no vector: `limit-schema-facet-axes-over-limit` cannot be written while the axis vocabulary is closed at three, because a fourth axis is an unknown member.

`numeric-negative-zero` proves that `-0` serialises as `0`. It makes no claim that year 0 is meaningful.

## Adding a vector

1. Confirm that the identity specification defines the behaviour. The suite does not decide semantics.
1. Pick an unused `name` and write `vectors/identity/<name>.json`.
1. For a positive vector, apply the specification's normalisation and projection to `input` by hand to get `expected_projection`. Compute `canonical_bytes` and `spec_id` from it with `rfc8785.dumps` and `hashlib.sha256`.
1. Run `uv run contract/tools/validate_vectors.py` and the tests of `packages/spec-kit`. Raise the vector count in `vectors/identity/README.md` and in `packages/spec-kit/tests/test_identity_vectors.py`.

## Scope

A fixture cannot test what depends on the graph or on another layer:

- Alias resolution. Every input already has canonical graph refs.
- Role validity: `role_not_resolved`, `invalid_role_ref` and `role_incompatible`.
- The dense-slots invariant on the wire, that a definition names every slot its shape declares. The suite does prove that an unbound slot it names stays in the projection.
- `schema_version`, a member of the definition's wrapper and not of the identity.

## Unit vectors

The vectors in `vectors/units/` are the conformance suite of `dfo_spec_kit.units`, which reads a unit ref by the rules in `registries/units.json`. `unit-vector.schema.json` gives the record. `contract/tools/validate_unit_vectors.py` checks the files and `packages/spec-kit/tests/test_units.py` runs them. `classification` is one of three:

- `parse`: `expected` is the typed value of `ref`, with every member present.
- `compare`: `measurement_qualifier`, a dcid or `null`, first completes the unstated prices of both `refs`. `outcome` is then `equal`, `different` or `incomparable`. Two values are incomparable when one is money with unstated prices, or constant-price money with no `base_year`, since two unknown base years may differ.
- `complete`: `expected` is the typed value of `ref` after the qualifier gives unpriced money its price basis.

The `other` vectors use real refs that the registry does not type, such as `PersonPerSquareKilometer`, so adding a registry row for one changes its vector. `TEU` stands for a bare three-capital ref that is no currency code, `test/unknownUnit` for a ref no import uses, and `test/unknownQualifier` for a qualifier that states no price basis.
