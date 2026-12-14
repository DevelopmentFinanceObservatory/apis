# Changelog

All notable changes to the `dfo-spec-kit-frame-grammar` Python package will be
documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this package adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `dfo_frame_grammar.periods`, exported from the package root:
  `period_sequence(start=, end=, grain=, observed=, span=)` lists the periods
  a window spans at a frame's grain, and `count_periods` with the same
  arguments counts them without listing them, so a caller can check a window
  against a cap before binding it. The count equals the listing's length for
  every window, and a window one function refuses the other refuses. Listed
  years are zero-padded `time_period` cells (`0999`). A span frame binds its
  span as its one period. A day window holds the calendar days from `start`
  to `end`, from `0001-01-01` to `9999-12-31`, plus each observed day inside
  the window that the calendar lacks, such as `2024-02-30`; an invalid bound
  joins only when observed. Observed entries outside the window are ignored.
  Both functions raise `ValueError`, naming the value, for a grain other than
  `year`, `month` or `day`; on a point frame, for a bound or an in-window
  observed entry that is not a point at the frame's grain, a bound in year
  `0000`, or an end before the start; and on a span frame, for a span or
  bound at another grain, or a window that does not cover the span.
  `FRAME_GRAMMAR_VERSION` stays `1.3.0`: frame bytes, `frame_sha256` and
  `content_version` do not change.
- Package scaffolding (uv, ruff, ty, pytest).
- The optional `reporting_organisation` column (`REPORTING_ORGANISATION_COLUMN`,
  exported from the package root), between `provenance` and `status`: the
  member provenance that reported a row of a declared dataset that groups
  several publisher provenances, null or a non-empty NFC string.
  `Frame.build` carries it when any row holds the key, `build_frame_from_arrow`
  and `read_frame_csv` when the table or CSV has the column, and
  `grammar.derive_columns(role_keys, reporting_organisation=True)` gives the
  column order. `Frame.from_table` and `widen_frame_table` accept tables with
  or without it. It is outside the grain: `row_sort_key` and the columnar sort
  skip it, and two rows that differ only there raise `duplicate_row_key`. A
  role key named `reporting_organisation` raises `schema_violation`. The frame
  vector `frame-reporting-organisation-attribute` and three negative vectors
  pin it. `FRAME_GRAMMAR_VERSION` moves to `1.3.0`, an additive minor change:
  a frame without the column keeps its bytes, `frame_sha256` and
  `content_version`, and a reader on `1.2.0` refuses a frame that carries it.
- The frame grammar implementation: `Frame` construction, canonical frame
  bytes, `content_version` minting and recompute, and collection-level
  `content_version` minting, conformance-tested against its packaged golden
  vector suite.
- `dfo_frame_grammar.arrow` builds `Frame` values from `pyarrow.Table` objects
  and grammar-shaped CSV data. Frame materialisations now retain their
  canonical Arrow table and expose `rows` as an on-demand compatibility view.
- An Arrow column type without a dictionary-encoding kernel, such as struct or
  list, raises `FrameError` `schema_violation` from `build_frame_from_arrow`.
- `Frame.from_table`, a public constructor for a table that already holds a
  canonical frame, checked against `canonical_frame_schema`, and
  `Frame.num_rows`.
- `dfo_frame_grammar.columnar`: `unit_codes`, `map_units` and `unit_cells` for
  the `unit` struct; `collation_keys` and `collation_sort_keys` for the
  grammar's row order; and `call_kernel`, `array_kernel` and `scalar_kernel`.
- The package root exports `build_frame_from_arrow`, `read_frame_csv`,
  `canonical_frame_schema`, and the `columnar` functions.
- `mint_content_version` and `FrameTrace` accept a manifest trace's
  `conversion` array as well as the bare conversion record. The array must
  hold exactly one entry; its `recipe`, `rate_table_version`, and
  `deflator_table_version` enter the preimage, and the trace-only `members`,
  `fallback`, and `projected` are dropped, so both spellings of one record
  mint the same `content_version`. Any other array length raises
  `ContentVersionError` `schema_violation`, and any other entry member raises
  `unknown_member`.
- `time_period` accepts an ISO 8601 interval `<start>/<end>` of two points at
  one grain with `start` before `end`, such as `2018/2022` or
  `2018-01/2022-12`. A one-period window is written as the point. An open end,
  a duration, the `--` separator, mixed grain, reversed or equal ends, and
  non-ASCII digits raise `FrameError` `invalid_time_period`. Ten frame vectors
  cover the accepted and refused forms. `FRAME_GRAMMAR_VERSION` stays `1.0.0`:
  the grammar is pre-release, so the interval form is defined in place.
- `parse_time_period` returns a `TimePeriod(start, end, grain)`, where a point
  has `start == end` and `grain` is a `TimeGrain` (`year`, `month`, or `day`).
  `dfo_frame_grammar.grammar` and the package root export all three.
- `dfo_frame_grammar.rolling`, exported from the package root, resolves a
  relative period `{anchor: "latest", offset: n}`. `latest_anchor` takes one
  mapping per population, from series key to the period labels the series
  holds, and returns an `Anchor`: the newest period that at least half of the
  series hold in every population (`ANCHOR_SHARE`, named `ANCHOR_RULE`
  `half1`), with the series that do not hold it. `shift_period` moves a year
  by years and a month by months, and moves a day by offset 0 only.
  `RollingAnchorUnresolved` (`rolling_anchor_unresolved`) is raised for no
  population, a population with no series, or no qualifying period, and
  `RollingGrainUnsupported` (`rolling_grain_unsupported`) for a span label,
  mixed grains, or a day asked to move. Both use `parse_time_period` for
  grain and order. `shift_period` raises `TypeError` for an offset that is
  not an `int`. `vectors/rolling/rolling-vectors.json` records 35 cases.
  `FRAME_GRAMMAR_VERSION` stays `1.0.0`: `docs/frame-grammar-v1.md` is
  unchanged.
- The `unit` cell takes a fourth form, the composed unit
  `{"numerator": <part>, "denominator": <part>}`, for a frame whose values are
  a quotient of two measures. A part is a unit ref string, a unit-request
  object, or `{"stat_var": "dcid:..."}`. `Frame.rows` gives the cell as a
  `ComposedUnit`, with a `StatVarPart` for a StatVar side. Any other shape,
  including a null or composed part, raises `FrameError` `invalid_unit`. Rows
  order a composed unit after a unit request, by its JCS bytes. Ten frame
  vectors cover the accepted and refused forms. `FRAME_GRAMMAR_VERSION` stays
  `1.0.0`, because the grammar is pre-release and the composed form is defined
  in place.
- The package root exports `UnitRequest`, `ComposedUnit`, `StatVarPart`, the
  aliases `UnitCell` and `UnitPart`, and three conversions:
  `unit_cell_from_json`, `unit_cell_to_json` and `unit_cell_array`.
  `unit_cell_array` refuses a hand-built cell that validation would not
  return, through `grammar.validate_unit_cell`, with `FrameError`
  `invalid_unit`.
- `widen_frame_table(table, recipe=False)` takes a canonical table whose
  `unit` column is in any layout a release stored and returns it in the
  recipe layout when `recipe` is true or some cell carries a recipe, and in
  the layout without `recipe` otherwise.
- The unit-request cell takes an optional `recipe`, the id of the
  conversion recipe that produced it, a non-empty NFC string.
  `UnitRequest.recipe` carries it, `as_json` writes it when set, and rows
  whose cells differ only in `recipe` are two grains, ordered by their JCS
  bytes. The identity's unit request stays closed at `currency`, `prices`
  and `base_year`. The frame grammar's member set (`_UNIT_CELL_KEYS`) is its
  own, and the frame vector `frame-converted-unit-recipe` and the identity
  vector `unit-request-recipe-rejected` pin the split. Two negative frame
  vectors refuse an empty and a non-string `recipe` with `invalid_unit`.
  `docs/frame-grammar-v1.md` counts the member as an additive minor change
  within `FRAME_GRAMMAR_VERSION` `1.1.0`: a reader on `1.0.0` refuses a cell
  carrying `recipe`, so every reader takes `1.1.0` before any producer
  writes one. No existing frame's bytes, `frame_sha256` or
  `content_version` change.
- The `unit` struct's `request` member gains a `recipe: string` child only
  in a frame where some cell carries a recipe. Every builder,
  `Frame.from_table` and `unit_cell_array` give a frame without a recipe
  the `1.0.0` layout, so its Parquet bytes, `frame_sha256` and
  `content_version` are those kit 959f8bc gives, which
  `tests/test_stored_frame.py` checks against a file 959f8bc wrote.
  `canonical_frame_schema(columns, recipe=True)` is the recipe layout, for
  a writer that fixes its schema before it has seen every chunk and whose
  plan attaches a recipe; it puts each chunk in that layout with
  `widen_frame_table(table, recipe=True)`. An explicit argument decides,
  because a writer cannot infer the layout from its first chunk when a
  later chunk carries the first recipe, and scanning every chunk first
  would end the streaming. `stream_canonical_frame_bytes` takes chunks in
  either layout.
- `Frame.from_table` accepts the `unit` column in every layout a release
  stored, `struct<ref, request>` and `struct<ref, request, composed>` with
  or without `recipe`, and refuses every other `unit` layout and a table
  with no `unit` column with `FrameError` `schema_violation`.
  `build_frame_from_arrow` accepts a `request` with or without `recipe`.
- The unit-request cell takes an optional `deflation_basis`, whose prices a
  constant-price conversion deflated the amount by: `donor`, `recipient` or
  `national` (`DEFLATION_BASES`, typed `DeflationBasis`, both exported from
  the package root). It is valid only when `prices` is `constant`; any other
  value, or the member at current prices, raises `FrameError`
  `invalid_unit`. `UnitRequest.deflation_basis` carries it and `as_json`
  writes it when set. Two cells that differ only in `deflation_basis`, or in
  carrying one at all, are two units, so rows that differ only there are two
  grains. The identity's unit request stays closed at `currency`, `prices`
  and `base_year`. The frame vector `frame-converted-unit-deflation-basis`,
  two negative frame vectors and the identity vector
  `unit-request-deflation-basis-rejected` pin it. `FRAME_GRAMMAR_VERSION`
  moves to `1.2.0`, an additive minor change: a reader on `1.1.0` refuses a
  cell carrying `deflation_basis`, so every reader takes `1.2.0` before any
  producer writes one. No existing frame's bytes, `frame_sha256` or
  `content_version` change.
- The recipe layout's `request` carries a `deflation_basis: string` child
  after `recipe`, and a column takes the recipe layout when some cell
  carries a recipe or a deflation basis. A frame with neither keeps the
  `1.0.0` layout. `Frame.from_table` and `widen_frame_table` also accept the
  `1.1.0` recipe layout, whose `request` carries `recipe` alone, and read it
  into the current recipe layout with every cell unchanged.

### Changed

- Breaking. `content_version` is the hash of the canonical frame alone. The
  preimage is `{"identity_version": "cv2", "frame_sha256": ...}`, so one frame
  mints one token whatever lineage produced it. `mint_content_version` takes
  `frame_sha256` only and `recompute_content_version` takes the canonical
  bytes only; `graph_revision`, `source_revisions`, `facets` and `conversion`
  are no longer parameters. `FrameTrace` keeps its fields for a caller's own
  trace, and nothing in this package reads it. Every frame vector's
  `expected_preimage` and `expected_content_version` change, the vector record
  format moves to `format_version` 2 without `content_version_input`, the
  thirteen lineage `content-version-*` vectors and the two
  `frame-multi-source-multi-facet-*` vectors are removed, and three
  `content-version-*` digest vectors are added. `ContentVersionError` raises
  only `invalid_digest`; `unknown_member`, `invalid_facet_axis`,
  `invalid_facet_basis`, `invalid_facet_ref`, `duplicate_source`,
  `duplicate_axis` and `conversion_null` are retired.
  `grammar.validate_unit_request_ref` and the role-shaped `currency` it
  accepted are removed. `FRAME_GRAMMAR_VERSION` moves to `1.1.0`: frame bytes
  are unchanged and every token moves.
- Breaking. The collection-level `content_version` is removed:
  `mint_collection_content_version`, `COLLECTION_IDENTITY_VERSION` (`colcv1`),
  the `duplicate_spec_id`, `invalid_spec_id` and
  `invalid_member_content_version` refusal categories, the
  `collection_content_version` vector kind with its five `collection-*`
  vectors, and the "Collection-level `content_version`" section of
  `docs/frame-grammar-v1.md`. Datasets no longer serves collections, so no
  consumer mints one. Frame bytes and frame-level `content_version` tokens are
  unchanged.
- `validate_time_period` calls `parse_time_period` and raises what it raises.
- Breaking for Arrow consumers. The canonical `unit` column type gains a third
  member, `composed: string`, holding the JCS text of a composed unit. A
  column of 10,000 unit refs takes 4.1 bytes a row more than under the
  two-member `struct<ref, request>`. `Frame.from_table` and
  `build_frame_from_arrow` accept both and return the three-member layout.
  `build_frame_from_arrow` reads any JSON text of a composed unit and stores
  the JCS form, refuses other text with `FrameError` `invalid_unit`, and
  refuses a `composed` member whose Arrow type is neither a string type nor
  null with `schema_violation`. Canonical bytes, `frame_sha256` and
  `content_version` are unchanged for every frame.
- `unit_cells` and `Frame.rows` read each stored `unit` struct value as the
  Arrow build reads it, and raise `FrameError` for a struct with no member or
  more than one or an empty ref (`schema_violation`) and for a member outside
  its form: a request outside its closed shape, or `composed` text that is not
  JSON, repeats a member name, or holds no composed unit (`invalid_unit`).
  `unit_cells` reads each distinct value once. `unit_column_cells` gives a
  `unit` column's per-row cells, plain or in JSON form, through it, and
  `Frame.rows` and `canonical_frame_bytes` read the column that way, so
  neither validates per row.
- `unit_cells` returns `ComposedUnit` cells, and `collation_keys` ranks a
  composed unit 3, after a unit request at 2.
- `canonical_frame_bytes` and `frame_sha256` stream through
  `stream_canonical_frame_bytes`. Their bytes and digests are unchanged for
  every frame `Frame.build` or `build_frame_from_arrow` produces. A frame whose
  table rows are out of canonical order now raises `FrameError`
  `row_key_not_increasing`.
- `Frame.__hash__` hashes `columns`, the row count, and the first, middle and
  last rows, and no longer reads `Frame.rows`.
- `build_frame_from_arrow` normalises and sort-keys each distinct `unit` value
  once instead of once per row.
- `Frame.build` sorts and refuses duplicate grains with
  `collation_sort_keys`, as `build_frame_from_arrow` does, and
  `canonical_frame_bytes`, `frame_sha256` and `stream_canonical_frame_bytes`
  check row order with the same keys. A composed unit's key is its stored JCS
  text, and a unit request is serialised once per distinct request in each
  slice of 8,192 rows. Bytes, digests, refusal categories and messages are
  unchanged.
- `stream_canonical_frame_bytes`, and so `canonical_frame_bytes`,
  `frame_sha256` and `stream_frame_sha256`, serialise each slice of 8,192 rows
  a column at a time and join the cells with Arrow string kernels, in place of
  one `rfc8785.dumps` per row. String and `unit` cells take one
  `rfc8785.dumps` per distinct value. A `value` is `0` for either zero,
  Python's `repr` less a trailing `.0` for 1e-4 \<= |x| < 1e16, and
  `rfc8785.dumps` otherwise; an interpreter whose `sys.float_repr_style` is
  not `"short"` takes `rfc8785.dumps` for every value. Row order is checked
  with Arrow comparisons over `collation_sort_keys`. Bytes, digests, refusals
  and the bytes yielded before a refusal are unchanged. Hashing a
  1,000,000-row frame takes 0.8 s, down from 5.0 s.
- `CANONICAL_SLICE_ROWS`, exported from `dfo_frame_grammar.frame` and the
  package root, is the most rows one piece of `stream_canonical_frame_bytes`
  holds, whatever the chunk sizes, so a writer that gathers pieces holds at
  most one slice beyond its own buffer. It moves from 8,192 to 16,384:
  hashing a 1,000,000-row frame takes 0.52 s, against 0.55 s at 8,192 and
  0.48 s with one slice spanning the frame, and its largest piece is 1.9 MiB.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python
