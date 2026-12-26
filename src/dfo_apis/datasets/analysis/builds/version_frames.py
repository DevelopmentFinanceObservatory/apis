"""The rows that a version stored: its canonical frame, checked against its row, and their count."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import pyarrow.parquet as pq
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import (
    STATUS_COLUMN,
)

from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.v2_versions import (
    Version,
)
from dfo_data_tools.materialise.output.formats import (
    frame_entity_columns,
    read_canonical_frame,
)


def read_version_frame(version: Version, *, reads: Mapping[Tier, NamedReads]) -> Frame:
    """The canonical frame of `version`, read from the bucket its row names and checked
    against the SHA-256 its row records.

    Raises:
        InputUnreadable: The object is gone or has other bytes.
    """
    tier, name = file_location(version, "parquet")
    reader = reads.get(tier)
    if reader is None:
        raise InputUnreadable(f"no reads of the {tier} bucket")
    try:
        data = reader.read(name)
    except ObjectMissing:
        raise InputUnreadable(f"the Parquet of {version.version_id} is gone") from None
    if hashlib.sha256(data).hexdigest() != version.files["parquet"].sha256:
        raise InputUnreadable(f"the Parquet of {version.version_id} holds other bytes")
    return read_canonical_frame(data)


def version_rows(version: Version, *, reads: Mapping[Tier, NamedReads]) -> int:
    """The rows of `version`: the count its facts record (`facts["coverage"]["rows"]`), else
    the one its canonical Parquet's footer records, read by range from the bucket its row
    names.

    Raises:
        InputUnreadable: The facts record no count and the Parquet is gone.
    """
    coverage = version.facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    if type(rows) is int:
        return rows
    tier, name = file_location(version, "parquet")
    reader = reads.get(tier)
    if reader is None:
        raise InputUnreadable(f"no reads of the {tier} bucket")
    try:
        with reader.open_reader(name) as parquet:
            return pq.ParquetFile(parquet).metadata.num_rows
    except ObjectMissing:
        raise InputUnreadable(f"the Parquet of {version.version_id} is gone") from None


def without_columns(frame: Frame, names: Sequence[str]) -> Frame:
    """`frame` less the role columns `names`."""
    if not names:
        return frame
    table = frame.table.drop([STATUS_COLUMN, *names])
    return build_frame_from_arrow(table, role_keys=frame_entity_columns(table.column_names))


__all__ = [
    "read_version_frame",
    "version_rows",
    "without_columns",
]
