"""A frozen copy of the party-totals cut's kernel as it stood before its cells were coded as
integers (`dfo_apis.datasets.frames.party_totals.cut_party_totals`), the reference the
equivalence test compares the kernel against. It is test code only and does not change."""

from __future__ import annotations

import functools
import itertools
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import rfc8785
from dfo_frame_grammar import (
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    Frame,
    UnitCell,
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)

from dfo_apis.datasets.frames.party_totals import (
    _DATASET_KEY,
    _PERIOD_KEY,
    _REF_KEY,
    _TOTAL_KIND,
    EVERY_PROVENANCE,
    PartyTotalsCut,
    _Cell,
    _LeftOut,
    _Provenance,
    _rows,
    _Series,
)
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.code_index.views.party_kinds import party_kind_of
from dfo_data_tools.materialise.reads.enrichment import PARTY_WHOLE_FIELD, party_cell
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def reference_cut_party_totals(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    roles: Sequence[str],
    parties: Mapping[str, PartyRow],
) -> PartyTotalsCut:
    """The cut of the frame `frame_chunks` passes over, on its open party `roles`, with kinds from
    the code index's `parties` on each role's axis for each row's dataset. Reads the frame once per
    role, each pass after the cuts of the roles before it, and a role with total rows reads again
    the chunks before its first (`_role_cells`)."""
    left_out: dict[str, dict[_Provenance, dict[str, frozenset[_Cell]]]] = {}
    for role in roles:
        if (axis := role_key_axis(role)) is None:
            continue  # A role on no flow axis has no party kinds, so no totals to cut.
        cells = _reference_role_cells(
            frame_chunks, role, axis=axis, parties=parties, left_out=left_out
        )
        if cells is not None and (
            cell_cut := _reference_cell_cut(cells, role=role, parties=parties)
        ):
            left_out[role] = cell_cut
    return PartyTotalsCut(left_out=left_out)


def _reference_role_cells(
    frame_chunks: Callable[[], Iterator[Frame]],
    role: str,
    *,
    axis: RoleAxis,
    parties: Mapping[str, PartyRow],
    left_out: _LeftOut,
) -> _ReferenceRoleCells | None:
    """The cells of `role` in the frame `frame_chunks` passes over, less what `left_out` leaves
    out, or `None` when no row's party is a total, which leaves the role nothing to decide.
    Start at the chunk with the first total row, then read the earlier chunks again to
    collect their cells."""
    is_total: dict[tuple[str, str | None], bool] = {}
    cells: _ReferenceRoleCells | None = None
    for at, chunk in enumerate(frame_chunks()):
        if role not in chunk.columns:
            break
        kept = _without(chunk, left_out)
        total = _total_rows(kept.table, role, axis=axis, parties=parties, is_total=is_total)
        if cells is None:
            if total is None:
                continue
            cells = _ReferenceRoleCells(role=role, columns=_series_columns(chunk.columns, role))
            for earlier in itertools.islice(frame_chunks(), at):
                cells.read(_without(earlier, left_out), total=None)
        cells.read(kept, total=total)
    return cells


@dataclass
class _ReferenceRoleCells:
    """What one role's pass read of a frame whose observation-group columns are `columns`, one Arrow
    table per chunk, each column text (`cell_keys`): `totals`, the distinct cells of the total
    rows, each with its total ref, and `others`, the distinct cells in which the role contains
    another party, a null cell included."""

    role: str
    columns: tuple[str, ...]
    totals: list[pa.Table] = field(default_factory=list)
    others: list[pa.Table] = field(default_factory=list)

    def read(self, chunk: Frame, *, total: pa.ChunkedArray | None) -> None:
        """Add `chunk`'s cells, whose rows `total` marks as total rows (`None` marking none)."""
        keys = cell_keys(chunk.table, self.columns)
        others = keys if total is None else keys.filter(pc.invert(total))
        self.others.append(_reference_distinct_rows(others))
        if total is not None:
            refs = keys.append_column(_REF_KEY, _text(chunk.table.column(self.role)))
            self.totals.append(_reference_distinct_rows(refs.filter(total)))


def _reference_distinct_rows(table: pa.Table) -> pa.Table:
    """`table`'s distinct rows, every column as `pa.string()`, so tables of chunks whose
    columns differ in dictionary concatenate."""
    distinct = table.group_by(table.column_names).aggregate([])
    return pa.table({name: _text(distinct.column(name)) for name in distinct.column_names})


def _reference_cell_cut(
    cells: _ReferenceRoleCells,
    *,
    role: str,
    parties: Mapping[str, PartyRow],
) -> dict[_Provenance, dict[str, frozenset[_Cell]]]:
    """The refs `role` loses in each provenance and the cells each keeps there, from `cells`.
    A cell with another party loses every total. Any other cell keeps its whole totals and
    loses the rest; when it has no whole total, it loses every total if the role contains
    another party in a different cell of the same group, and keeps them all if not. A ref no cell loses
    is not named, so a cut that loses nothing is empty.

    The cells are compared in Arrow. Python reads each distinct (ref, `time_period`,
    provenance) that may be a whole total, the refs lost and the cells a lost ref kept."""
    totals = _reference_distinct_rows(pa.concat_tables(cells.totals))
    others = pa.concat_tables(cells.others)
    series_names = [_series_key(at) for at in range(len(cells.columns))]
    cell_names = [_PERIOD_KEY, _DATASET_KEY, *series_names]
    in_cell = _reference_matched(totals, others, keys=cell_names)
    in_series = _reference_matched(totals, others, keys=series_names)
    # A period that is not text is null here: it reads as no whole total and names no cell.
    text_period = totals.column(_PERIOD_KEY).is_valid().to_numpy(zero_copy_only=False)

    may_be_whole = totals.filter(pa.array(text_period & ~in_cell))
    candidates = _reference_distinct_rows(
        may_be_whole.select([_REF_KEY, _PERIOD_KEY, _DATASET_KEY])
    )
    whole = [
        row_party_cell(
            PARTY_WHOLE_FIELD, ref, role=role, parties=parties, period=period, provenance=dataset
        )
        == "true"
        for ref, period, dataset in _rows(candidates)
    ]
    keys = [_REF_KEY, _PERIOD_KEY, _DATASET_KEY]
    is_whole = (
        text_period
        & ~in_cell
        & _reference_matched(totals, candidates.filter(pa.array(whole, pa.bool_())), keys=keys)
    )
    with_whole = _reference_matched(totals, totals.filter(pa.array(is_whole)), keys=cell_names)
    stays = np.where(with_whole, is_whole, ~in_series)

    lost = _reference_distinct_rows(
        totals.filter(pa.array(~stays)).select([_DATASET_KEY, _REF_KEY])
    )
    of_lost = _reference_matched(totals, lost, keys=[_DATASET_KEY, _REF_KEY])
    kept_rows = totals.filter(pa.array(stays & text_period & of_lost))
    kept: defaultdict[tuple[str | None, str], set[_Cell]] = defaultdict(set)
    series: dict[tuple[tuple[str, ...], tuple[str | None, ...]], _Series] = {}
    for period, dataset, ref, *values in _rows(
        kept_rows.select([_PERIOD_KEY, _DATASET_KEY, _REF_KEY, *series_names])
    ):
        if (series_key := (cells.columns, tuple(values))) not in series:
            series[series_key] = tuple(sorted(zip(cells.columns, values, strict=True)))
        kept[dataset, ref].add((period, series[series_key]))
    dropped: defaultdict[str | None, set[str]] = defaultdict(set)
    for dataset, ref in _rows(lost):
        dropped[dataset].add(ref)
    return {
        dataset: {ref: frozenset(kept[dataset, ref]) for ref in sorted(refs)}
        for dataset, refs in dropped.items()
    }


def _reference_matched(left: pa.Table, right: pa.Table, *, keys: Sequence[str]) -> np.ndarray:
    """Whether each row of `left` has the cells of some row of `right` in `keys`, a null
    cell matching null (`_join_keys`)."""
    left_keys = _join_keys([left.column(name) for name in keys]).append_column(
        "row", pa.array(np.arange(left.num_rows, dtype=np.int64))
    )
    right_keys = _join_keys([right.column(name) for name in keys])
    # A right semi join builds its table on `left`, the total cells, and probes with `right`.
    found = right_keys.join(left_keys, keys=right_keys.column_names, join_type="right semi")
    matched = np.zeros(left.num_rows, dtype=bool)
    matched[found.column("row").to_numpy()] = True
    return matched


_NOT_SERIES = frozenset(
    {
        TIME_PERIOD_COLUMN,
        PROVENANCE_COLUMN,
        VALUE_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
)

_POINT = r"(\d{4})(?:-\d{2}(?:-\d{2})?)?"
_PERIOD = re.compile(rf"{_POINT}(?:/{_POINT})?")


# Frozen copies of the live helpers the reference reads, so a change to which rows are totals,
# which columns form an observation group, how a role reads an earlier role's cut, or what reads
# as whole moves the live cut alone.


def cell_keys(table: pa.Table, columns: Sequence[str]) -> pa.Table:
    """The cell of each row of `table`, as text: its `time_period` (null when not text), its
    provenance (null for a table without the column), and each observation group column of `columns`
    (`_text_column`), named by its index."""
    return pa.table(
        {
            _PERIOD_KEY: _period_text(table.column(TIME_PERIOD_COLUMN)),
            _DATASET_KEY: (
                _text(table.column(PROVENANCE_COLUMN))
                if PROVENANCE_COLUMN in table.column_names
                else pa.nulls(table.num_rows, pa.string())
            ),
            **{_series_key(at): _text_column(table, name) for at, name in enumerate(columns)},
        }
    )


def _series_key(at: int) -> str:
    """The name of observation-group column `at` in `cell_keys`."""
    return f"series_{at}"


def _series_columns(columns: Sequence[str], role: str) -> tuple[str, ...]:
    """The columns of a frame of `columns` that name an observation group of `role`: its grain less `role`,
    `time_period` and `provenance`."""
    return tuple(name for name in columns if name != role and name not in _NOT_SERIES)


def _total_rows(
    table: pa.Table,
    role: str,
    *,
    axis: RoleAxis,
    parties: Mapping[str, PartyRow],
    is_total: dict[tuple[str, str | None], bool],
) -> pa.ChunkedArray | None:
    """The mask of `table`'s rows whose `role` party the code index's `parties` declares a
    total on `axis` in the row's dataset, `None` when no row's is. `is_total` caches each
    `(ref, provenance)` kind across chunks."""
    with_provenance = PROVENANCE_COLUMN in table.column_names
    keys = [role, PROVENANCE_COLUMN] if with_provenance else [role]
    found = pa.table({name: _text(table.column(name)) for name in keys})
    found = found.group_by(keys).aggregate([])
    refs = found.column(role).to_pylist()
    datasets = (
        found.column(PROVENANCE_COLUMN).to_pylist() if with_provenance else [None] * len(refs)
    )
    totals: defaultdict[str | None, list[str]] = defaultdict(list)
    for ref, dataset in zip(refs, datasets, strict=True):
        if not isinstance(ref, str):
            continue  # A null cell has no total, so it counts as another party.
        if (key := (ref, dataset)) not in is_total:
            is_total[key] = (
                party_kind_of(
                    ref, axis=axis, parties=parties, datasets=() if dataset is None else (dataset,)
                )
                == _TOTAL_KIND
            )
        if is_total[key]:
            totals[dataset].append(ref)
    mask: pa.ChunkedArray | None = None
    for dataset, total_refs in totals.items():
        if (match := _party_rows(table, role, dataset, total_refs)) is not None:
            mask = match if mask is None else cast("pa.ChunkedArray", pc.or_(mask, match))
    return mask


def _text(column: pa.ChunkedArray | pa.Array) -> pa.ChunkedArray | pa.Array:
    """`column` as `pa.string()`, from a dictionary, large or view string column."""
    return column if column.type == pa.string() else pc.cast(column, pa.string())


def _period_text(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """A `time_period` column as `pa.string()`, null in every row when its cells are not text,
    since such a period names no kept cell and reads as no whole total."""
    value_type = (
        column.type.value_type if isinstance(column.type, pa.DictionaryType) else column.type
    )
    if (
        pa.types.is_string(value_type)
        or pa.types.is_large_string(value_type)
        or pa.types.is_string_view(value_type)
    ):
        return _text(column)
    return pa.nulls(len(column), pa.string())


def _text_column(table: pa.Table, name: str) -> pa.ChunkedArray | pa.Array:
    """`table`'s column `name` as text: a `unit` cell as the JCS text of its JSON form
    (`_unit_text`), encoded as a dictionary of the distinct texts, any other column as
    `pa.string()`."""
    column = table.column(name)
    if name != UNIT_COLUMN:
        return _text(column)
    codes = unit_codes(column)
    texts = pa.array([_unit_text(cell) for cell in unit_cells(column, codes)], pa.string())
    return pa.DictionaryArray.from_arrays(codes.codes, texts)


def _unit_text(cell: UnitCell | None) -> str | None:
    """The JCS text of the JSON form of the `unit` cell `cell` (`unit_cell_to_json`)."""
    if cell is None:
        return None
    return rfc8785.dumps(unit_cell_to_json(cell)).decode()  # ty: ignore[invalid-argument-type]  # rfc8785 checks values


def _without(chunk: Frame, left_out: _LeftOut) -> Frame:
    """`chunk` less each row whose party on a role of `left_out` is one of that role's refs,
    unless the row lies in a cell the ref kept (`_kept_rows`). A null cell matches no ref. A
    ref left out in a provenance leaves out its rows of that provenance alone, one left out for
    `None` its rows with no provenance, and one left out for `EVERY_PROVENANCE` its rows of any
    provenance. The rows leave in one filter."""
    table = chunk.table
    left: np.ndarray | None = None
    for role, by_dataset in left_out.items():
        for dataset, by_ref in by_dataset.items():
            match = _party_rows(table, role, dataset, list(by_ref))
            if match is None:
                continue
            rows = np.asarray(match.to_numpy(), dtype=bool)
            if any(by_ref.values()) and rows.any():
                rows[_kept_rows(table, role, by_ref, rows=rows)] = False
            left = rows if left is None else left | rows
    if left is None or not left.any():
        return chunk
    return Frame(columns=chunk.columns, table=table.filter(pa.array(~left)))


def _kept_rows(
    table: pa.Table, role: str, by_ref: Mapping[str, frozenset[_Cell]], *, rows: np.ndarray
) -> np.ndarray:
    """The indices of the rows of `table` among `rows` whose `role` party lies in a cell
    `by_ref` names it kept in: its `time_period` and each column of the observation group's key contain
    that cell's values, a null cell matching null. One semi join per set of observation groups columns,
    of which a cut's cells name one, matches the rows against every (ref, cell) pair. A cell
    naming a column `table` lacks has no row."""
    by_columns: defaultdict[tuple[str, ...], list[tuple[str | None, ...]]] = defaultdict(list)
    for ref, cells in by_ref.items():
        for period, series in cells:
            by_columns[tuple(name for name, _ in series)].append(
                (ref, period, *(text for _, text in series))
            )
    indices = np.flatnonzero(rows)
    found: list[np.ndarray] = [np.empty(0, dtype=np.int64)]
    for columns, cells in by_columns.items():
        if not set(columns) <= set(table.column_names):
            continue
        # The text columns are cast before the take, which reads no string view.
        candidates = pa.table(
            {
                name: (
                    column
                    if name == UNIT_COLUMN
                    else _period_text(column)
                    if name == TIME_PERIOD_COLUMN
                    else _text(column)
                )
                for name in (role, TIME_PERIOD_COLUMN, *columns)
                for column in (table.column(name),)
            }
        ).take(indices)
        row_keys = _join_keys(
            [
                candidates.column(role),
                candidates.column(TIME_PERIOD_COLUMN),
                *(_text_column(candidates, name) for name in columns),
            ]
        ).append_column("row", pa.array(indices))
        cell_keys = _join_keys(
            [pa.array(values, pa.string()) for values in zip(*cells, strict=True)]
        )
        matched = cell_keys.join(row_keys, keys=cell_keys.column_names, join_type="right semi")
        found.append(matched.column("row").to_numpy())
    return np.concatenate(found)


def _party_rows(
    table: pa.Table, role: str, dataset: _Provenance, refs: Sequence[str]
) -> pa.ChunkedArray | None:
    """The mask of `table`'s rows of `dataset` whose `role` party is one of `refs`, or `None`
    when `table` has no row of `dataset`."""
    match = pc.is_in(_text(table.column(role)), value_set=pa.array(refs, pa.string()))
    if dataset is not EVERY_PROVENANCE and PROVENANCE_COLUMN in table.column_names:
        # A `None` dataset matches the null cells, and a named one no null cell.
        in_dataset = pc.is_in(
            _text(table.column(PROVENANCE_COLUMN)), value_set=pa.array([dataset], pa.string())
        )
        match = pc.and_(match, in_dataset)
    elif dataset is not None and dataset is not EVERY_PROVENANCE:
        return None
    # Two column operands give a column. The stubs widen it to a scalar too.
    return cast("pa.ChunkedArray", match)


def _join_keys(columns: Sequence[pa.Array | pa.ChunkedArray]) -> pa.Table:
    """Join keys over `columns`, each text: each a column marking its nulls and the column as
    `pa.string()` with its nulls as `""`, since a join matches no null key."""
    keys: dict[str, object] = {}
    for at, column in enumerate(columns):
        # A dictionary marks a null cell by its value, which `is_null` reads only once cast.
        text = _text(column)
        keys[f"null_{at}"] = pc.is_null(text)
        keys[f"text_{at}"] = pc.fill_null(text, pa.scalar(""))
    return pa.table(keys)


def row_party_cell(
    field: str,
    ref: object,
    *,
    role: str,
    parties: Mapping[str, PartyRow],
    period: object,
    provenance: object,
) -> str | None:
    """The `<role>_<field>` cell of a frame row whose `role` cell is `ref`, `time_period` cell
    `period` and `provenance` cell `provenance` (`None` for a table without that column): the
    `party_cell` on the role's axis (`role_key_axis`) for the year of `period` (`period_year`)
    and that dataset. `None` for a `ref` that is not text and for a role on no flow axis. A
    `provenance` that is not text reads as no dataset."""
    if not isinstance(ref, str) or (axis := role_key_axis(role)) is None:
        return None
    return party_cell(
        field,
        ref,
        axis=axis,
        parties=parties,
        year=period_year(period),
        provenance=provenance if isinstance(provenance, str) else None,
    )


def period_year(cell: object) -> int | None:
    """The one year a row's `time_period` cell lies in, for `party_cell`: the year of a point
    (`2021`, `2021-06`, `2021-06-30`) or of an interval inside one year. `None` for an interval
    across years, an empty cell and any other spelling, so such a row reads as no whole total,
    the reading used in every year. An integer cell (a year already written as a number)
    is its year."""
    if isinstance(cell, int) and not isinstance(cell, bool):
        return cell
    return _text_year(cell) if isinstance(cell, str) else None


@functools.cache
def _text_year(text: str) -> int | None:
    if (match := _PERIOD.fullmatch(text)) is None:
        return None
    start, end = match.groups()
    return int(start) if end is None or end == start else None
