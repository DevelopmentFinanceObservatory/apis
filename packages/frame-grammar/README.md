# dfo-spec-kit-frame-grammar (Python)

The implementation of [`contract/docs/frame-grammar-v1.md`](../../contract/docs/frame-grammar-v1.md), imported as `dfo_frame_grammar`: canonical frame bytes, `content_version` and `FRAME_GRAMMAR_VERSION`. The [contract README](../../contract/README.md) says how to install it.

```python
import pyarrow as pa
from dfo_frame_grammar.arrow import build_frame_from_arrow, read_frame_csv

table = pa.table(
    {
        "stat_var": ["dcid:MalariaGrantDisbursements"],
        "provider": ["country/FRA"],
        "time_period": ["2015"],
        "value": [1000.0],
    }
)
frame = build_frame_from_arrow(table, role_keys=["provider"])

# CSV headers use the grammar's column names.
table = read_frame_csv(csv_bytes, role_keys=["provider"])
```

## Use frames in Arrow

- Read `frame.table` and `frame.num_rows`. `Frame.rows` builds every row as Python objects on each access.
- `Frame.from_table` wraps a table this package built, such as one read back from Parquet, and trusts its cells and row order. **Untrusted tables go through `build_frame_from_arrow`.**
- PyArrow cannot `dictionary_encode`, `unique` or `group_by` the `unit` struct. Use `unit_codes(unit)`, which gives equal units equal integers, and `map_units`, which applies a function once per distinct unit.
- To sort rows as the grammar does, sort ascending by the columns of `collation_sort_keys`.
- A streaming writer fixes its Parquet schema before the first chunk. When its plan attaches a recipe or a deflation basis to some cell, it takes `canonical_frame_schema(columns, recipe=True)` and passes each chunk through `widen_frame_table(chunk.table, recipe=True)`. Otherwise it writes the default layout, and PyArrow's writer refuses a chunk that has either.
- Every reader takes a new grammar version before any producer writes what it adds.

## Decisions

- **`reporting_organisation` is outside the grain.** It records who reported a row, so two rows that differ only there are refused as duplicates.
- **The `unit` column stores recipe and deflation basis only where a cell has one.** A frame without them keeps the layout of grammar `1.0.0`, which an older reader can read.
- **Canonical bytes are written in slices of rows.** Hashing a large frame then does not need the whole document in memory. `benchmarks/` measures it.

## Conformance vectors

The [frame vectors](src/dfo_frame_grammar/vectors/frame/README.md) and [rolling vectors](src/dfo_frame_grammar/vectors/rolling/README.md) ship with the package.
