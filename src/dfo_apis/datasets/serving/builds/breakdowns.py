"""The columns that say what each row's variable is broken down by, such as `crsPurpose`.

A variable states each of these properties as a constraint. A version of a calculation can have one
as a column of its own frame, `stat_var_<property>`, where the served files name it `<property>` as
they name every other. A row whose variable states no value reads as the code index reads such a
variable (`absent_reading`) in the label, and has no code.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from dfo_frame_grammar import Frame

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_data_tools.indexes.code_index.exchange.export_codes import strip_system_suffix
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.reshape import Table
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_STAT_VAR = "stat_var"

type CodeAndLabel = tuple[str | None, str | None]


def file_column(column: str) -> str:
    """The name the served files give the frame's `column`."""
    return column.removeprefix(STAT_VAR_PREFIX)


@dataclass(frozen=True)
class Breakdowns:
    """What the rows of one frame are broken down by.

    `added` are the properties the frame has no column for, and `cells` has the code and the label
    of each, in that order, by the variable's bare dcid. `held` are the frame's own columns of codes.
    `nouns` has the plain name of every property of both."""

    added: tuple[str, ...] = ()
    cells: Mapping[str, tuple[str | None, ...]] | None = None
    held: tuple[str, ...] = ()
    nouns: Mapping[str, str] | None = None
    readings: frozenset[str] = frozenset()

    def of(self, stat_var: object) -> tuple[str | None, ...]:
        found = (self.cells or {}).get(stat_var) if isinstance(stat_var, str) else None
        return (None, None) * len(self.added) if found is None else found

    def held_cell(self, code: str | None, label: str | None) -> CodeAndLabel:
        """The code and the label of a cell of a `held` column, whose node the graph names `label`."""
        if code in self.readings:
            return None, code
        return code, None if label is None else strip_system_suffix(label)


def read_breakdowns(chunks: Iterable[Frame], index: CodeIndex | None) -> Breakdowns:
    """What the rows of `chunks`, every chunk of a frame, are broken down by."""
    columns: Sequence[str] = ()
    stat_vars: dict[str, None] = {}
    provenances: dict[str, None] = {}
    for chunk in chunks:
        columns = chunk.columns
        for column, found in ((_STAT_VAR, stat_vars), (PROVENANCE_COLUMN, provenances)):
            if column in columns:
                cells = chunk.table.column(column).unique().to_pylist()
                found |= {cell: None for cell in cells if cell is not None}
    held = tuple(column for column in columns if column.startswith(STAT_VAR_PREFIX))
    if index is None:
        return Breakdowns(held=held, nouns={file_column(each): file_column(each) for each in held})
    plan = build_decode_plan(
        Table(columns=(PROVENANCE_COLUMN,), rows=tuple((each,) for each in provenances)),
        index=index,
        extra_refs=stat_vars,
    )
    stated = [] if plan is None else [name for _, name in plan.requests]
    own = {file_column(each) for each in held}
    added = tuple(name for name in stated if name not in own)
    declared = index.declarations
    readings = frozenset(each.absent_reading for each in declared.values())

    def cell(value: str | None) -> CodeAndLabel:
        row = None if value is None else index.code_by_dcid(value)
        return (None, value) if row is None else (value, row.label)

    return Breakdowns(
        added=added,
        cells={}
        if plan is None
        else {
            ref.removeprefix("dcid:"): tuple(
                part for name in added for part in cell(values.get(name))
            )
            for ref, values in plan.lookup.items()
        },
        held=held,
        nouns={
            name: declared[name].plain_name if name in declared else name for name in (*own, *added)
        },
        readings=readings,
    )


__all__ = ["Breakdowns", "file_column", "read_breakdowns"]
