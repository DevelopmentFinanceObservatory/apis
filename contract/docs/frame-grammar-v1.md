# Frame grammar (v1)

This document specifies the bytes of a materialised frame and its `content_version`, the token that names one frame. A second implementation in another language can reproduce every byte from it.

**Document version:** `1.3.0`. This number is hashed into nothing.

## Precedence

`packages/frame-grammar/src/dfo_frame_grammar/vectors/frame/` has the golden vectors: for each case an input frame, or a frame digest, and its exact bytes and tokens. Where this document and the vectors disagree, **the vectors win**, and the disagreement blocks a release.

The vectors are captured from this repository's implementation. They show that it has not drifted, and not that this document alone is enough to reproduce it. That evidence needs a second implementation.

## Canonicalisation primitive

Every byte sequence here is the JSON Canonicalization Scheme (JCS), RFC 8785, applied to a closed JSON document. JCS fixes member order, number form and string escaping. This document adds which document to build and how to order its rows, since JCS never sorts an array.

All text, which is every string cell, column name and string member, is normalised to NFC before it enters the document. Strings with one NFC form are one value everywhere this grammar compares or sorts. A string with an unpaired UTF-16 surrogate is invalid input and must be refused.

Strings are always ordered by Unicode code point of their NFC form.

## The frame

A frame is a long table with one row per observation. Its canonical bytes are the JCS serialisation of this closed document:

```json
{
  "frame_version": "frame1",
  "columns": ["...", "..."],
  "rows": [
    ["...", "..."],
    ["...", "..."]
  ]
}
```

`frame_version` is the fixed string `"frame1"`, the domain separator of these byte rules. Only a change to the byte rules changes it. No CSV or other tabular form is canonical, since it cannot tell `null` from an empty string.

A frame with no rows is valid. Its `rows` is `[]` and it mints a `content_version` like any other.

### Column order

`columns` lists the names in this order, and every row has its cells in the same order:

1. `stat_var`: the variable's canonical reference with the `dcid:` prefix, never a label.
1. One column per entity role of the frame's shape, such as `origin`, `destination` or `observationAbout`. Its name is the role property's reference in NFC, and the columns are ordered by code point. Two role names that are equal after NFC are invalid input and must be refused.
1. `time_period`
1. `value`
1. `unit`
1. One facet-identity column per facet axis other than unit, in code point order: `measurementMethod`, then `provenance`. The axis vocabulary is closed.
1. `reporting_organisation`: optional, present only when the builder supplies it.
1. `status`: reserved, always last.

A frame's roles are fixed at construction. A role name equal to any reserved column name (`stat_var`, `time_period`, `value`, `unit`, `measurementMethod`, `provenance`, `reporting_organisation`, `status`) is invalid input and must be refused.

### Cell domains

- **`stat_var` and role columns:** non-empty strings, NFC, no lone surrogate. References, never labels.
- **`time_period`:** a string, never a JSON number. It is one point or an interval of two.
  - A point is `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, zero-padded, in ASCII digits only. `MM` is `01` to `12` and `DD` is `01` to `31`. Whether the day exists in its month is not checked. The period keeps the grain the source declared.
  - An interval is `<start>/<end>`, two points of one grain with `start` strictly before `end`, such as `2018/2022` or `2018-01/2022-12`.
  - Every other spelling is invalid input and must be refused: one period as an interval (`2018/2018`), an open end (`2018/`, `/2022`, `2018/..`), a duration (`2018/P5Y`), the separator `--`, ends of different grains (`2018/2022-12`), and a start after its end.
- **`value`:** a finite IEEE-754 double in the JCS number form and no other. `NaN` and `±Infinity` are invalid input and must be refused. An integer and the same value as a float converge to one double, so their cells are byte-identical. `-0` becomes `0`.
- **`unit`:** one of four forms:
  - `null`: the graph declares no unit for the observation.
  - A non-empty string: the unit's canonical graph reference, NFC, no lone surrogate.
  - A unit-request object, for a converted amount: a closed object with members from `{"currency", "prices", "base_year", "recipe", "deflation_basis"}`.
    - `currency` is required: three upper-case letters, an ISO 4217 code, always resolved for the row.
    - `prices` is required: `"current"` or `"constant"`.
    - `base_year` is a required integer at `"constant"` and must be absent at `"current"`. Its magnitude must not exceed 2⁵³ − 1.
    - `recipe` is optional: the id of the conversion recipe that produced the cell, a non-empty string, NFC, no lone surrogate.
    - `deflation_basis` is optional and allowed only at `"constant"`. It names whose prices deflated the amount: `"donor"` (the provider of a flow), `"recipient"` (its recipient, the debtor for debt) or `"national"` (the place a series is about).
    - Cells that differ in any member are different units, so rows that differ only there are two grains.
    - The unit request of a spec's identity (`contract/docs/identity-v1.md`) has only `currency`, `prices` and `base_year`, because a spec asks for a unit and the other two belong to the frame.
  - A composed-unit object, for a quotient of two measures: a closed object with exactly `numerator` and `denominator`. Each part is a unit reference string, a unit-request object, or `{"stat_var": "dcid:..."}` for a side whose observations declare no unit, which names the variable that side counts. `{"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}}` is US dollars per person. A part is never `null` and never a composed unit.
  - An object with `numerator` or `denominator` is read as a composed unit, and every other object as a unit request. Anything outside these forms is invalid input and must be refused.
- **`measurementMethod`, `provenance`:** `null` where the row has no reference on that axis, otherwise a non-empty string, the canonical reference, NFC, no lone surrogate. They never have a store's dispatch identifier, which changes when a source is imported again.
- **`reporting_organisation`:** the member provenance that reported the row, in a dataset that groups several publisher provenances under one `provenance`. It is `null` where the row names no reporter, such as a row summed over members, otherwise a non-empty string, NFC, no lone surrogate. A frame has the column exactly when the rows or table it is built from have it, with `null` in any row without the key. It is outside the sort key and the grain, and a consumer that groups rows leaves it out of the group keys.
- **`status`:** `null` in every row at this version, meaning that no qualification is recorded. An empty string is not equivalent.

### Missing and suppressed rows

A period with no observation has no row, and neither has an observation its source suppresses. These bytes do not tell the two apart.

### Row order and uniqueness

Rows are sorted by every column **except `value`, `reporting_organisation` and `status`**, in column order: `(stat_var, role cells in column order, time_period, unit, measurementMethod, provenance)`. Cells compare by these rules, in order:

1. `null` sorts before every string and every object.
1. Strings sort by code point of their NFC form, and before every object.
1. Two objects of one form sort by the bytes of their JCS serialisation.
1. A unit-request object sorts before every composed-unit object.

**This sort key must be unique across a frame's rows.** Two rows with one key describe the same grain twice, even when their values are equal. Construction must refuse them, and must not pick one or keep both.

### Arrow layout of the `unit` column

Only the canonical bytes bear identity. An implementation that also has a frame as an Arrow table stores `unit` in one nullable struct, whose members consumers read by name:

```
unit: struct<
  ref: string,
  request: struct<currency: string, prices: string, base_year: int64>,
  composed: string
>
```

- **Recipe layout.** Where some cell has `recipe` or `deflation_basis`, `request` gains a fourth and a fifth child, `recipe: string` and `deflation_basis: string`. Where none has either, the column keeps the layout above, which a `1.0.0` reader can read.
- **Streaming.** A writer that fixes its schema before it has seen every row takes the recipe layout only when it states that its cells may have either member, and then writes every chunk in that layout.
- **Nulls.** A `null` unit is a null struct. In any other cell exactly one of `ref`, `request` and `composed` is non-null. `base_year`, `recipe` and `deflation_basis` are null where the JSON object omits them.
- **`composed`** is the composed unit's JCS text in UTF-8, as in the canonical bytes, so equal units are equal strings.
- **Reading.** Construction from a table accepts any JSON text of a composed unit and stores its JCS form. Text that is not JSON, repeats a member name or is no composed unit refuses with `invalid_unit`. A `composed` child whose type is neither string nor null refuses with `schema_violation`.
- **Older layouts.** Construction also accepts `struct<ref, request>`, which has no composed unit, and the `1.1.0` layout, whose `request` gains `recipe` alone. The frame it builds has the recipe layout exactly when some cell has a recipe or a deflation basis.

### The reserved `status` column

`status` exists from the first version, always `null`, so that a later minor version can fill it for some rows and change only those frames' bytes. Adding the column later would change the bytes and the `content_version` of every frame.

## `content_version`

`content_version` names one logical frame. Two materialisations that produce the same frame mint the same token, whatever else differs between them. Its preimage is the JCS serialisation of this closed document:

```json
{
  "identity_version": "cv2",
  "frame_sha256": "<64 lowercase hex characters>"
}
```

`identity_version` is the fixed string `"cv2"`, the domain separator of this preimage. `"cv1"` is retired: its preimage also hashed the lineage.

`frame_sha256` is the full SHA-256 of the frame's canonical bytes. A value that is not exactly 64 lowercase hex characters is invalid input and must be refused.

### Pinned exclusions

Nothing else enters the preimage. These are left out on purpose:

- **Lineage**: the graph and source revisions read, the facets selected and how, and any conversion recipe with its rate and deflator tables. A recipe id in a `unit` cell is part of the frame, so it reaches the token through `frame_sha256`. A caller that needs lineage records it beside the token.
- **`spec_id`**: two definitions that serve one frame mint one token. The pair `(spec_id, content_version)` names a specific result.
- **`frame_grammar_version`**: a revision that changes no frame's bytes must move no token.
- **`applied_window`, coverage, `materialiser_build`, default policies, `selection_reason` and dispatch facet identifiers**: they describe how a request reached the frame. A deploy of the same code must not move a token.

### Public token

The token is `cv_` and the first 32 lowercase hex characters of the SHA-256 of the preimage's JCS bytes.

### Recompute and the persistence obligation

To check stored data, hash the stored canonical bytes as they are to get `frame_sha256`, then build and hash the preimage. Do not parse the bytes and serialise them again.

**Whoever persists a frame must persist its canonical bytes verbatim, or a lossless encoding from which those exact bytes can be rebuilt.** With a lossy transform, a changed byte can no longer be detected.

## Document versioning

- **Major**: a change after which some valid frame has other bytes or is no longer valid, such as adding a column or a facet axis, or removing or renaming a member of a closed cell. `frame1` implies major `1`.
- **Minor**: a change after which every valid frame is still valid with the same bytes. Either the grammar accepts something a reader on the prior version refuses, such as a new optional member in a closed cell, or it has a new `content_version` preimage under a new `identity_version`, which moves every token. **Every reader takes the new minor version before any producer writes the addition.**
- **Patch**: a change of wording.

| Version | Adds                                                                                                                    |
| ------- | ----------------------------------------------------------------------------------------------------------------------- |
| `1.0.0` | The first release, with intervals in `time_period` and composed units. `content_version` is minted under `cv1`.         |
| `1.1.0` | `content_version` under `cv2`, and the optional `recipe` of a unit request.                                             |
| `1.2.0` | The optional `deflation_basis` of a unit request.                                                                       |
| `1.3.0` | The optional `reporting_organisation` column.                                                                           |

A frame that uses none of the additions has the bytes it had at `1.0.0`. The version labels a materialisation's lineage for a caller.
