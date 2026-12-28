"""Whether a calculation reads a source row that an operator named as wrong (`frames.withheld`).

A stored version can have such a row: it was built before an operator named it, and only the
versions a takedown lists are taken down. So a calculation compares the rows of each base version
under it, read in batches from its Parquet file, before it publishes.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_apis.datasets.analysis.builds.variable_names import resolved_variables
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.frames.withheld import of_sources, refused_rows
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import frame_entity_columns


def refused_input(
    versions: Iterable[Version],
    entries: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> WithheldRows | None:
    """The first of `entries` that a stored row of `versions`, each a base version, matches. Where
    its rows are gone, any entry that can be of it counts, since nothing shows that it is sound."""
    if not entries:
        return None
    for version in versions:
        trace, variables = _trace_of(version), variables_of(version)
        possible = [
            each
            for each in of_sources(entries, source_refs_of(trace), index)
            if variables is None or each.stat_var in variables
        ]
        if not possible:
            continue
        try:
            found = refused_rows(_stored_rows(version, reads), possible, trace=trace, index=index)
        except (KeyError, ObjectMissing):
            found = possible[0]
        if found is not None:
            return found
    return None


def _stored_rows(version: Version, reads: Mapping[Tier, NamedReads]) -> Iterator[pa.Table]:
    """The rows of `version` in batches, without its values."""
    tier, name = file_location(version, "parquet")
    with reads[tier].open_reader(name) as stored:
        file = pq.ParquetFile(stored)
        names = file.schema_arrow.names
        columns = [STAT_VAR_COLUMN, *frame_entity_columns(names), TIME_PERIOD_COLUMN]
        for batch in file.iter_batches(columns=columns):
            yield pa.Table.from_batches([batch])


def variables_of(version: Version) -> frozenset[str] | None:
    """The variables of the rows of `version`, a base version, `None` unless its profile says that
    the trace names every one (`OutputProfile.stat_vars_within_trace`)."""
    profile = (version.manifest or {}).get("output_profile")
    if not isinstance(profile, Mapping) or profile.get("stat_vars_within_trace") is not True:
        return None
    return frozenset(map(bare_dcid, resolved_variables(version))) or None


def _trace_of(version: Version) -> Mapping[str, object]:
    trace = (version.manifest or {}).get("trace")
    return trace if isinstance(trace, Mapping) else {}


__all__ = ["refused_input", "variables_of"]
