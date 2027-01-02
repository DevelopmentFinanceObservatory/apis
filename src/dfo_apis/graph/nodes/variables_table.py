"""The Parquet file of every `StatVar` Search serves, one row each in dcid order.

The TypeScript client reads it with hyparquet, which decodes snappy but not zstd. Every writer
option is pinned, so equal rows give identical bytes, and the body's sha256 names it on every
instance of one image. With the UN origin off, `origins_served` has no `un`, so a client knows that
filtering to `un` is incomplete.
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

# One row group, so a reader decodes the table in one pass.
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
    # Each option is pinned, so a changed pyarrow default cannot move the bytes unseen.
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
    """Rows share one tuple per distinct value, so each tuple object is converted once."""
    first_seen = {id(value): value for value in values}
    position = {key: at for at, key in enumerate(first_seen)}
    distinct = pa.array(list(first_seen.values()), _STRINGS)
    return distinct.take(pa.array([position[id(value)] for value in values], pa.int32()))
