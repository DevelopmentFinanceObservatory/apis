"""Adds the columns that a step reads and no version stores: the kind, class and whole cells of
a party, and the types of a place.

The engine leaves a party that totals other parties out of a sum, a rank or a share, and reads
which parties those are from columns the canonical frame does not store. For the length of a run,
`with_step_columns` supplies these party columns for the steps that read them (`PARTY_OPS`), the
place types a rank and a share read (`LEVEL_OPS`), the types of each column a filter keeps a
level of (`tree.level_columns_read`), and the class and type columns that a step names
(`tree.attributes_read`). The version stores one that is a key of its lines, and none of the others
(`version_frames.without_columns`).
"""

from __future__ import annotations

from collections.abc import Collection
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import (
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
)

from dfo_analysis_engine.kernel.columnar import group_codes
from dfo_analysis_engine.vocabulary.place_type import (
    CLASS_WORDS,
    PARTY_ROLES,
    UNTYPED,
    attribute_columns,
    class_column,
    kind_column,
    type_column,
    whole_column,
)
from dfo_apis.datasets.analysis.builds.step_kinds import RANK
from dfo_apis.datasets.serving.builds.facts import (
    read_entity_fields,
    read_place_types,
)
from dfo_apis.datasets.serving.builds.files import (
    ENRICHMENT_SLICE_ROWS,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import (
    frame_entity_columns,
)
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_KIND_FIELD,
    PARTY_WHOLE_FIELD,
    EnrichmentLookup,
    row_party_cell,
)
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

# The steps whose verbs leave a party's totals out (`kernel.common.without_party_totals`) and
# refuse several parties whose kinds the frame lacks. `growth`, `compare` and `join` read no kind,
# and a `filter` reads it where it keeps a class or type (`tree.attributes_read`).
PARTY_OPS = frozenset({RANK, "aggregate", "share"})


# The steps whose verbs refuse places of several levels: a rank of them, and a share whose `of`
# sums them, which a keyed share does over each column it does not match on.
LEVEL_OPS = frozenset({RANK, "share"})


# The party columns those verbs read: a party's kind, and the class and whole cells that decide
# which totals add up beside other parties.
PARTY_COLUMNS = (
    (PARTY_KIND_FIELD, kind_column),
    (PARTY_CLASS_FIELD, class_column),
    (PARTY_WHOLE_FIELD, whole_column),
)


def with_step_columns(
    frame: Frame,
    *,
    columns: Collection[str],
    of_one: Collection[str] = (),
    attributes: Collection[str] = (),
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    temporary: dict[str, bool],
    alone: dict[str, str],
) -> Frame:
    """`frame` with the enrichment `columns` the engine reads: a party column (`PARTY_COLUMNS`)
    by dataset and year for each flow role with several parties, and the graph types of each role
    with several places. A type column that `of_one` names is added for a role of one place too,
    since a `filter` on its level reads it. `attributes` are columns of `ATTRIBUTE_WORDS`, which a
    role of one member has too, and a frame that stores one keeps its own. In those columns, a place that comes back with no type
    is asked for again alone (`place_type_cells`, with `alone`)."""
    table = frame.table
    roles = frame_entity_columns(frame.columns)
    extra: dict[str, pa.ChunkedArray] = {}
    for role in sorted(PARTY_ROLES.intersection(roles)):
        several = pc.count_distinct(table[role]).as_py() > 1
        for party_field, column_of in PARTY_COLUMNS:
            if party_field not in columns:
                continue
            name = column_of(role)
            if name in frame.columns:
                temporary[name] = False
            elif several:
                extra[name] = _party_cells(table, party_field, role=role, code_index=code_index)
                temporary.setdefault(name, True)
    for role in roles:
        name = type_column(role)
        if name not in columns:
            continue
        if name in frame.columns:
            temporary[name] = False
        elif name in of_one or pc.count_distinct(table[role]).as_py() > 1:
            extra[name] = place_type_cells(
                table[role], enrichment, deadline, alone=alone if name in of_one else None
            )
            temporary.setdefault(name, True)
    for role in roles:
        for name in set(attribute_columns(role)).intersection(attributes):
            if name in frame.columns:
                continue
            extra[name] = (
                _party_cells(table, PARTY_CLASS_FIELD, role=role, code_index=code_index)
                if name in CLASS_WORDS
                else place_type_cells(table[role], enrichment, deadline, alone=alone)
            )
            temporary[name] = True
    if not extra:
        return frame
    table = table.drop([STATUS_COLUMN])
    for name, cells in extra.items():
        table = table.append_column(name, cells)
    return build_frame_from_arrow(table, role_keys=(*roles, *extra))


def _party_cells(
    table: pa.Table, party_field: str, *, role: str, code_index: CodeIndex
) -> pa.ChunkedArray:
    """The `party_field` cell of each row's `role` party (`row_party_cell`), `UNTYPED` where it
    has none. Each distinct party, period and dataset is looked up once and taken for its rows."""
    rows = group_codes(table, [role, TIME_PERIOD_COLUMN, PROVENANCE_COLUMN])
    found = [
        row_party_cell(
            party_field,
            ref,
            role=role,
            parties=code_index.parties,
            period=period,
            provenance=provenance,
        )
        or UNTYPED
        for ref, period, provenance in zip(
            *(column.to_pylist() for column in rows.keys.columns), strict=True
        )
    ]
    return pa.chunked_array([pa.array(found, pa.string()).take(rows.codes)])


def place_type_cells(
    places: pa.ChunkedArray,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    *,
    alone: dict[str, str] | None,
) -> pa.ChunkedArray:
    """Look up each distinct place in bounded batches and expand the types to the rows. A place that
    comes back with no type is asked for its types alone once more, and `alone` keeps the answer for
    the run, since a filter on a level leaves such a place out. Where `alone` is `None`, there is
    no second read."""
    refs = pc.unique(places)
    batches: list[pa.Array] = []
    for start in range(0, len(refs), ENRICHMENT_SLICE_ROWS):
        batch = cast("list[str]", refs.slice(start, ENRICHMENT_SLICE_ROWS).to_pylist())
        fields = read_entity_fields(enrichment, batch, deadline=deadline)
        types = {ref: fields.get(ref, {}).get("type") for ref in batch}
        untyped = [ref for ref, found in types.items() if not found]
        if untyped and alone is not None:
            if unasked := [ref for ref in untyped if ref not in alone]:
                again = read_place_types(enrichment, unasked, deadline=deadline)
                alone.update({ref: again.get(ref, "") for ref in unasked})
            types |= {ref: alone[ref] for ref in untyped}
        batches.append(pa.array([types[ref] or UNTYPED for ref in batch]))
    return pa.chunked_array(batches, type=pa.string()).take(pc.index_in(places, value_set=refs))


__all__ = [
    "LEVEL_OPS",
    "PARTY_COLUMNS",
    "PARTY_OPS",
    "place_type_cells",
    "with_step_columns",
]
