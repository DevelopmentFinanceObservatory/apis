"""The frame grammar, canonical frame bytes and `content_version`.

`contract/docs/frame-grammar-v1.md` is the normative specification. `FRAME_VERSION` is hashed into
frame bytes. `FRAME_GRAMMAR_VERSION` is the document's semver, moves on every revision of it and is
never hashed.

Dependencies are limited to the standard library, `pyarrow`, `rfc8785` and `dfo_spec_kit`.
"""

from __future__ import annotations

from dfo_frame_grammar.arrow import build_frame_from_arrow, read_frame_csv
from dfo_frame_grammar.columnar import (
    UnitCodes,
    array_kernel,
    call_kernel,
    collation_keys,
    collation_sort_keys,
    map_units,
    scalar_kernel,
    unit_cells,
    unit_codes,
    unit_column_cells,
)
from dfo_frame_grammar.content_version import (
    ContentVersionError,
    FrameTrace,
    frame_sha256,
    mint_content_version,
    recompute_content_version,
    stream_frame_sha256,
)
from dfo_frame_grammar.frame import (
    CANONICAL_SLICE_ROWS,
    Frame,
    canonical_frame_bytes,
    canonical_frame_schema,
    stream_canonical_frame_bytes,
    unit_cell_array,
    widen_frame_table,
)
from dfo_frame_grammar.grammar import (
    DEFLATION_BASES,
    FACET_IDENTITY_COLUMNS,
    FRAME_VERSION,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    DeflationBasis,
    FrameError,
    StatVarPart,
    TimeGrain,
    TimePeriod,
    UnitCell,
    UnitPart,
    UnitRequest,
    derive_columns,
    parse_time_period,
    unit_cell_from_json,
    unit_cell_to_json,
)
from dfo_frame_grammar.periods import count_periods, period_sequence
from dfo_frame_grammar.rolling import (
    ANCHOR_RULE,
    ANCHOR_SHARE,
    Anchor,
    RollingAnchorUnresolved,
    RollingError,
    RollingGrainUnsupported,
    latest_anchor,
    shift_period,
)
from dfo_frame_grammar.version import FRAME_GRAMMAR_VERSION

__all__ = [
    "ANCHOR_RULE",
    "ANCHOR_SHARE",
    "CANONICAL_SLICE_ROWS",
    "DEFLATION_BASES",
    "FACET_IDENTITY_COLUMNS",
    "FRAME_GRAMMAR_VERSION",
    "FRAME_VERSION",
    "REPORTING_ORGANISATION_COLUMN",
    "STATUS_COLUMN",
    "STAT_VAR_COLUMN",
    "TIME_PERIOD_COLUMN",
    "UNIT_COLUMN",
    "VALUE_COLUMN",
    "Anchor",
    "ComposedUnit",
    "ContentVersionError",
    "DeflationBasis",
    "Frame",
    "FrameError",
    "FrameTrace",
    "RollingAnchorUnresolved",
    "RollingError",
    "RollingGrainUnsupported",
    "StatVarPart",
    "TimeGrain",
    "TimePeriod",
    "UnitCell",
    "UnitCodes",
    "UnitPart",
    "UnitRequest",
    "array_kernel",
    "build_frame_from_arrow",
    "call_kernel",
    "canonical_frame_bytes",
    "canonical_frame_schema",
    "collation_keys",
    "collation_sort_keys",
    "count_periods",
    "derive_columns",
    "frame_sha256",
    "latest_anchor",
    "map_units",
    "mint_content_version",
    "parse_time_period",
    "period_sequence",
    "read_frame_csv",
    "recompute_content_version",
    "scalar_kernel",
    "shift_period",
    "stream_canonical_frame_bytes",
    "stream_frame_sha256",
    "unit_cell_array",
    "unit_cell_from_json",
    "unit_cell_to_json",
    "unit_cells",
    "unit_codes",
    "unit_column_cells",
    "widen_frame_table",
]
