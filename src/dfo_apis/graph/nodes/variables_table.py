"""The Parquet body of `GET /api/graph/variables/table`: every `StatVar` Search serves,
one row per `StatVar` in dcid order, the rows `GET /api/graph/variables` pages.

Columns, in order (`TABLE_SCHEMA`):

- `stat_var`: the `StatVar`'s dcid.
- `name`: its label, null where `GET /api/graph/variables` answers a null `label`.
- `origins`, `datasets`, `sources`: the item's lists of the same names, in the same order.

The schema's key-value metadata includes:

- `built_from`: a JSON object naming the build of each table the rows read, by
  `VariablesBuiltFrom`: `dfo_data_tools.indexes.origin_catalogue`, `coverage_index` and `dfo_data_tools.indexes.code_index` as
  `/capabilities` names their builds, and `dfo_data_tools.release`, the id of the graph release whose
  arcs gave the labels.
- `gaps`: a JSON array of the unfiltered list's gap codes, those `GET /api/graph/variables`
  answers with no filter.
- `origins_served`: a JSON array of the origin groups the deployment serves, in the order
  `dfo`, `data_commons`, `un`. With the UN origin off it has no `un`, and a client filtering
  the table to `un` answers as `origin=un` does, with no rows, incomplete, and the gap
  `origin_not_served`.
- `sources_held` and `datasets_held`: JSON arrays, sorted, of every source dcid and Dataset ref
  the JSON route's `source=` and `dataset=` filters accept. A source-index entry with some
  members of a declared code index dataset and not all is no Dataset ref and is absent. The
  route refuses any other ref, so a client refuses it too. A known ref absent from all rows is
  a filter with no rows.
- `complete`: `true`, since the table has the whole unfiltered list.

Every writer option is pinned, so one pyarrow version writes identical bytes for identical rows
in every process, and the body's sha256 names it on every instance of one image. Columns are
dictionary-encoded and snappy-compressed, since the TypeScript client reads Parquet with
hyparquet, which decodes snappy but not zstd. On the dfo-dev build of 207,678 rows the snappy file is 5.1 MB
and gzip takes it to 3.5 MB. An uncompressed file gzips to about 2.8 MB but expands to about 40 MB
in memory per build.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from typing import Final, Literal

import pyarrow as pa
import pyarrow.parquet as pq

from dfo_data_tools.indexes.series_coverage.served_variables import OriginGroup, VariableRow

TABLE_MEDIA_TYPE: Final = "application/vnd.apache.parquet"

VariablesBuiltFrom = Literal["origin_catalogue", "coverage_index", "code_index", "graph_release"]
"""The builds the StatVar list reads: the origin catalogue, coverage index and code index, as
`/capabilities` names them, and the graph release whose arcs label the rows."""

_STRINGS: Final = pa.list_(pa.field("element", pa.string(), nullable=False))

TABLE_SCHEMA: Final = pa.schema(
    [
        pa.field("stat_var", pa.string(), nullable=False),
        pa.field("name", pa.string()),
        pa.field("origins", _STRINGS, nullable=False),
        pa.field("datasets", _STRINGS, nullable=False),
        pa.field("sources", _STRINGS, nullable=False),
    ]
)

# One row group has the whole table, so a reader decodes it in one pass and a table of up to
# a million rows keeps one layout.
_ROW_GROUP_ROWS: Final = 1 << 20
_PAGE_BYTES: Final = 1 << 20


def encode_table(
    rows: Sequence[VariableRow],
    *,
    built_from: Mapping[VariablesBuiltFrom, str],
    gaps: Sequence[str],
    origins_served: Sequence[OriginGroup],
    sources_held: Collection[str],
    datasets_held: Collection[str],
) -> bytes:
    """The Parquet bytes of `rows`, in their order, with `built_from`, `gaps`,
    `origins_served`, `sources_held` and `datasets_held` in the key-value metadata."""
    table = pa.Table.from_arrays(
        [
            pa.array([row.ref for row in rows], pa.string()),
            pa.array([row.label for row in rows], pa.string()),
            _list_column([row.origins for row in rows]),
            _list_column([row.datasets for row in rows]),
            _list_column([row.sources for row in rows]),
        ],
        schema=TABLE_SCHEMA.with_metadata(
            {
                "built_from": json.dumps(dict(built_from), sort_keys=True),
                "gaps": json.dumps(list(gaps)),
                "origins_served": json.dumps(list(origins_served)),
                "sources_held": json.dumps(sorted(sources_held)),
                "datasets_held": json.dumps(sorted(datasets_held)),
                "complete": "true",
            }
        ),
    )
    sink = pa.BufferOutputStream()
    # Each option is pinned, so a pyarrow default that moves cannot move the bytes unseen.
    pq.write_table(
        table,
        sink,
        row_group_size=_ROW_GROUP_ROWS,
        version="2.6",
        use_dictionary=True,
        compression="snappy",
        compression_level=None,
        write_statistics=False,
        data_page_size=_PAGE_BYTES,
        data_page_version="1.0",
        dictionary_pagesize_limit=_PAGE_BYTES,
        use_compliant_nested_type=True,
        use_byte_stream_split=False,
        store_schema=True,
        write_page_index=False,
        write_page_checksum=False,
    )
    return sink.getvalue().to_pybytes()


def _list_column(values: list[tuple[str, ...]]) -> pa.Array:
    """`values` as a list column. The rows share one tuple per distinct value
    (`dfo_data_tools.indexes.series_coverage.served_variables`), so each tuple object is converted once and the column
    takes it by position."""
    first_seen = {id(value): value for value in values}
    position = {key: at for at, key in enumerate(first_seen)}
    distinct = pa.array(list(first_seen.values()), _STRINGS)
    return distinct.take(pa.array([position[id(value)] for value in values], pa.int32()))
