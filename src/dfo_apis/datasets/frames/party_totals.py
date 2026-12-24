"""`options.without_party_totals`: a flow frame without the group totals of the party roles its
definition leaves open.

Flow datasets such as OECD DAC2A list group totals (the DAC total, the G7, DAC EU members) as
parties beside their members, so a frame for an open party side mixes members with sums of
members. A party role is a role on a flow axis (`dfo_data_tools.materialise.reads.enrichment.is_party_role`). It is
bound when the served identity's `entities` name an entity on its axis
(`dfo_data_tools.platform.vocabulary.roles.role_key_axis`), which a request's `scope.entities` replaces whole
(`dfo_apis.datasets.identities.surgery.apply_scope_surgery`). Every other party role of the frame is open.

For each open party role, in column-name order, the rows whose party the code index declares a
`total` in the row's dataset (`dfo_data_tools.indexes.code_index.views.party_kinds.party_kind_of` for the row's `provenance`)
can be left out, each role reading the rows the roles before it kept. A party can be a total in
one dataset and a party in another (`dfo_data_tools.indexes.code_index.model.types.PartyRow.dataset_kinds`), so the cut keys
on the party and the dataset together. A composite's rows read the kind of its component
tables (`dfo_data_tools.indexes.code_index.model.types.PartyRow.kinds_over`), so a cut of the DAC2a bilateral composite
leaves out the IMF trust funds that DAC2A declares a total, though the CRS declares them a
party. Parties of kind `party` or `residual`, and parties the index declares no kind for,
stay. A bound role is left alone whatever its parties' kinds.

A role decides each cell independently. A cell is one observation group of the role, one full `time_period`
value and one provenance. An observation group is the value of every other column of the frame's grain, which
no two rows share (every column but `value` and `status`, `dfo_frame_grammar.columnar`): the
`StatVar`, the frame's other role columns, bound or open, `unit` and `measurementMethod`. So Kenya's
receipts and Ghana's form two observation groups of the provider role, and each keeps its totals.

A cell in which the role has another party loses its totals, except a whole total that covers none
of the cell's other parties. A total is whole where its row reads so
(`dfo_data_tools.materialise.reads.enrichment.row_party_cell`
gives `party_whole` `true`, the cell the analysis engine reads as `{role}_party_whole`), and it
covers none of them where its class is known and each of them has another known class
(`_party_classes`), as `Official Donors, Total` beside a private foundation. A residual such as
`Other Multilaterals` belongs to no known class, since official donors can include it. A cell in
which the role has only totals keeps its whole totals, since they cover disjoint populations, and
loses the rest. A totals-only cell with no whole total
loses its totals when the role has another party in the same group in any period or provenance,
and keeps them all when it has none, since the totals are then the only parties the observation group has
(the G7's flows to Kenya). DAC2B publishes India's 1968 receipts only as totals (DAC countries,
the G7 and `Official Donors, Total`), so the cut keeps `Official Donors, Total`, the one whole total, for that
year, whether or not later years list members.

The cut reads the frame before any reshape. An observation group whose cells have only totals, none of them
whole, keeps them all, so a sum over that role can count a total beside the totals nested in it.

Each pass has one chunk at a time. A role with no total row reads the frame once and decides
nothing. A role with one reads again the chunks before its first total row, and stores as Arrow
tables the distinct cells of its total rows and the distinct cells in which it has another
party, which it compares once every chunk is read.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast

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
    unit_cell_from_json,
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)
from pydantic import JsonValue

from dfo_apis.datasets.wire.models.manifest import (
    PartyTotalsKeptSeriesModel,
    PartyTotalsLeftOutModel,
)
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.code_index.views.party_kinds import party_kind_of
from dfo_data_tools.materialise.frames.content_version import stream_frame_sha256
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_WHOLE_FIELD,
    is_party_role,
    row_party_cell,
)
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis

_TOTAL_KIND = "total"
_RESIDUAL_CLASS = "residual"

YEARS_DIMENSION = "years"
"""The coverage dimension counting a frame's distinct leading years
(`dfo_data_tools.materialise.frames.columnar.coverage`)."""

TRACE_KEY = "party_totals_left_out"
"""The trace key of the totals a version left out (`PartyTotalsCut.trace_entries`)."""

_NOT_SERIES = frozenset(
    {
        TIME_PERIOD_COLUMN,
        PROVENANCE_COLUMN,
        VALUE_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
)
"""The columns of a frame that name no series: `value`, `status` and
`reporting_organisation`, which the frame's grain leaves out, and the `time_period` and
provenance of a cell."""


def open_party_roles(identity: object, entity_columns: Sequence[str]) -> tuple[str, ...]:
    """The party roles among `entity_columns` whose axis `identity`'s `entities` bind no entity
    on, in column-name order."""
    entities = identity.get("entities") if isinstance(identity, Mapping) else None
    bound_axes = (
        {
            role_key_axis(str(role))
            for role, refs in entities.items()
            if isinstance(refs, list | tuple) and refs
        }
        if isinstance(entities, Mapping)
        else set()
    )
    return tuple(
        sorted(
            role
            for role in entity_columns
            if is_party_role(role) and role_key_axis(role) not in bound_axes
        )
    )


class _EveryProvenance(Enum):
    """The provenance key of refs left out of the rows of every provenance, which a trace entry
    recorded without a `provenance` names (`PartyTotalsCut.of_trace_entries`)."""

    EVERY = "every"


EVERY_PROVENANCE = _EveryProvenance.EVERY

type _Provenance = str | _EveryProvenance | None

type _Series = tuple[tuple[str, str | None], ...]
"""A series of a role: each column of the frame's grain but the role, `time_period` and
`provenance`, with its cell as text (`_text_column`), in column-name order."""

type _Cell = tuple[str, _Series]
"""A cell of a role: a `time_period` value and a series."""

type _LeftOut = Mapping[str, Mapping[_Provenance, Mapping[str, frozenset[_Cell]]]]
"""Each open party role that lost rows, mapped to each provenance it lost rows in, mapped to
each ref it lost there and the cells in which that ref's rows stayed, empty when they left
every cell."""


@dataclass(frozen=True)
class PartyTotalsCut:
    """The totals a cut leaves out of a frame (`_LeftOut`). The provenance is `None` for the
    rows of a frame without a `provenance` column and the rows whose cell is null, and
    `EVERY_PROVENANCE` for the rows of any provenance, which only a cut rebuilt from a trace
    entry without a `provenance` contains."""

    left_out: _LeftOut

    @classmethod
    def of_trace_entries(cls, entries: Iterable[Mapping[str, object]]) -> PartyTotalsCut:
        """The cut whose `trace_entries` are `entries`, as a version's trace recorded them,
        whatever the code index now declares of their parties. An entry without a `provenance`,
        as versions recorded before the cut keyed totals on the dataset, leaves its refs out of
        the rows of every provenance, as the cut that minted them did. An entry without
        `kept_in`, as every version recorded before the cut kept whole totals, leaves its refs
        out of every cell."""
        left_out: dict[str, dict[_Provenance, dict[str, frozenset[_Cell]]]] = {}
        for entry in entries:
            recorded = entry.get("provenance", EVERY_PROVENANCE)
            provenance = (
                recorded if recorded is None or recorded is EVERY_PROVENANCE else str(recorded)
            )
            kept = frozenset(
                cell
                for item in cast("list[object]", entry.get("kept_in", []))
                for cell in _recorded_cells(cast("Mapping[str, object]", item))
            )
            refs = left_out.setdefault(str(entry["role"]), {}).setdefault(provenance, {})
            for ref in cast("list[object]", entry["entities"]):
                refs[str(ref)] = kept
        return cls(left_out=left_out)

    def chunks(self, frame_chunks: Callable[[], Iterator[Frame]]) -> Callable[[], Iterator[Frame]]:
        """A fresh pass over `frame_chunks` less the rows `left_out` names, on each call. A
        chunk the cut empties is skipped."""

        def cut() -> Iterator[Frame]:
            for chunk in frame_chunks():
                kept = _without(chunk, self.left_out)
                if kept.table.num_rows:
                    yield kept

        return cut

    def trace_entries(self) -> list[PartyTotalsLeftOutModel]:
        """The trace's `party_totals_left_out` entries: one `{role, provenance, entities}` per
        role, provenance and set of kept cells, in role order, then provenance order (`None`
        first), then kept cells (the refs left out of every cell first, without `kept_in`, then
        by their `kept_in` lists compared item by item), its entities in ref order. A party left
        out of one dataset's rows is named for that dataset alone, so a frame that keeps its
        rows from another dataset indicates so. An entry's `kept_in` lists each observation group in which its
        refs stayed with the `time_period` values where they stayed (`_kept_in`), so refs that
        stayed in different cells take an entry each. Refs left out of every provenance keep
        the `{role, entities}` entry they were rebuilt from, after the role's other entries."""
        entries: list[PartyTotalsLeftOutModel] = []
        for role, by_dataset in sorted(self.left_out.items()):
            for dataset, by_ref in sorted(by_dataset.items(), key=lambda item: _order(item[0])):
                for kept, refs in sorted(
                    _refs_by_kept(by_ref).items(), key=lambda item: _kept_order(item[0])
                ):
                    entry: PartyTotalsLeftOutModel = (
                        {"role": role, "entities": refs}
                        if dataset is EVERY_PROVENANCE
                        else {"role": role, "provenance": dataset, "entities": refs}
                    )
                    if kept:
                        entry["kept_in"] = _kept_in(kept)
                    entries.append(entry)
        return entries


@dataclass(frozen=True)
class CutFrame:
    """The frame a cut keeps. `frame_chunks` returns a fresh pass over it, `frame_sha256` is its
    hash (`dfo_frame_grammar.frame_sha256`), `rows` counts its rows, and `distinct` counts the
    distinct non-null values of each of its role columns and its leading years
    (`YEARS_DIMENSION`), as a materialisation's coverage counts them
    (`dfo_data_tools.materialise.frames.columnar.coverage`).
    `left_out` has the cut's trace entries (`PartyTotalsCut.trace_entries`)."""

    frame_chunks: Callable[[], Iterator[Frame]]
    frame_sha256: str
    rows: int
    distinct: Mapping[str, int]
    left_out: tuple[PartyTotalsLeftOutModel, ...]


def cut_frame(
    frame_chunks: Callable[[], Iterator[Frame]],
    cut: PartyTotalsCut,
    *,
    role_columns: Sequence[str],
) -> CutFrame:
    """The frame `frame_chunks` passes over, less what `cut` leaves out, hashed and counted in
    one pass."""
    kept = cut.chunks(frame_chunks)
    rows = 0
    seen: dict[str, set[object]] = {name: set() for name in (*role_columns, YEARS_DIMENSION)}

    def tallied() -> Iterator[Frame]:
        nonlocal rows
        for chunk in kept():
            rows += chunk.table.num_rows
            for name in role_columns:
                seen[name].update(_distinct(chunk.table.column(name)))
            years = pc.utf8_slice_codeunits(chunk.table.column(TIME_PERIOD_COLUMN), 0, 4)
            seen[YEARS_DIMENSION].update(_distinct(years))
            yield chunk

    digest = stream_frame_sha256(tallied())
    return CutFrame(
        frame_chunks=kept,
        frame_sha256=digest,
        rows=rows,
        distinct={name: len(values) for name, values in seen.items()},
        left_out=tuple(cut.trace_entries()),
    )


def cut_party_totals(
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
        cells = _role_cells(frame_chunks, role, axis=axis, parties=parties, left_out=left_out)
        if cells is not None and (cell_cut := _cell_cut(cells, role=role, parties=parties)):
            left_out[role] = cell_cut
    return PartyTotalsCut(left_out=left_out)


def _role_cells(
    frame_chunks: Callable[[], Iterator[Frame]],
    role: str,
    *,
    axis: RoleAxis,
    parties: Mapping[str, PartyRow],
    left_out: _LeftOut,
) -> _RoleCells | None:
    """The cells of `role` in the frame `frame_chunks` passes over, less what `left_out` leaves
    out, or `None` when no row's party is a total, which leaves the role nothing to decide.
    Start at the chunk with the first total row, then read the earlier chunks again to
    collect their cells."""
    is_total: dict[tuple[str, str | None], bool] = {}
    cells: _RoleCells | None = None
    for at, chunk in enumerate(frame_chunks()):
        if role not in chunk.columns:
            break
        kept = _without(chunk, left_out)
        total = _total_rows(kept.table, role, axis=axis, parties=parties, is_total=is_total)
        if cells is None:
            if total is None:
                continue
            cells = _RoleCells(
                role=role, columns=_series_columns(chunk.columns, role), parties=parties
            )
            for earlier in itertools.islice(frame_chunks(), at):
                cells.read(_without(earlier, left_out), total=None)
        cells.read(kept, total=total)
    return cells


_PERIOD_KEY = "period"
_DATASET_KEY = "dataset"
_REF_KEY = "ref"
_CLASS_KEY = "class"


@dataclass
class _Coder:
    """Integer codes for the text cells of one role's pass, one dictionary per key column, in
    first-seen order. A null cell is coded like any value, so equal texts share a code across
    chunks and two cells match exactly when their codes do."""

    codes: dict[str, dict[str | None, int]] = field(default_factory=dict)
    values: dict[str, list[str | None]] = field(default_factory=dict)

    def encode(self, name: str, column: pa.ChunkedArray | pa.Array) -> np.ndarray:
        """The code of every cell of the text `column` under key `name`."""
        codes = self.codes.setdefault(name, {})
        values = self.values.setdefault(name, [])
        array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(array))
        seen = cast("list[str | None]", encoded.dictionary.to_pylist())
        lookup = np.empty(len(seen) + 1, dtype=np.int64)
        for at, value in enumerate([*seen, None]):
            if (code := codes.get(value)) is None:
                code = codes[value] = len(values)
                values.append(value)
            lookup[at] = code
        indices = pc.fill_null(
            encoded.indices, pa.scalar(len(seen), encoded.indices.type)
        ).to_numpy(zero_copy_only=False)
        return lookup[indices]

    def width(self, name: str) -> int:
        """How many codes key `name` has."""
        return max(len(self.values.get(name, ())), 1)


@dataclass
class _RoleCells:
    """What one role's pass read of a frame whose observation-group columns are `columns`, as
    integer codes of their text (`cell_keys`, `_Coder`), one array per chunk with a column per
    key of `names`. `totals` lists the distinct cells of the total rows, with its total ref
    last, and `others` the distinct cells in which the role contains another party, a null
    cell included, with that party's class last (`_party_classes`)."""

    role: str
    columns: tuple[str, ...]
    parties: Mapping[str, PartyRow]
    coder: _Coder = field(default_factory=_Coder)
    totals: list[np.ndarray] = field(default_factory=list)
    others: list[np.ndarray] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        """The cell's key columns: `time_period`, provenance, then every observation-group
        column."""
        return [_PERIOD_KEY, _DATASET_KEY, *(_series_key(at) for at in range(len(self.columns)))]

    def read(self, chunk: Frame, *, total: pa.ChunkedArray | None) -> None:
        """Add `chunk`'s cells, whose rows `total` marks as total rows (`None` marking none)."""
        keys = cell_keys(chunk.table, self.columns)
        names = self.names
        cells = np.column_stack([self.coder.encode(name, keys.column(name)) for name in names])
        classes = _party_classes(chunk.table, self.role, parties=self.parties)
        others = np.column_stack([cells, self.coder.encode(_CLASS_KEY, classes)])
        if total is None:
            self.others.append(self._distinct(others, [*names, _CLASS_KEY]))
            return
        mask = np.asarray(total.to_numpy(zero_copy_only=False), dtype=bool)
        self.others.append(self._distinct(others[~mask], [*names, _CLASS_KEY]))
        refs = self.coder.encode(_REF_KEY, _text(chunk.table.column(self.role)))
        rows = np.column_stack([cells[mask], refs[mask]])
        self.totals.append(self._distinct(rows, [*names, _REF_KEY]))

    def _distinct(self, cells: np.ndarray, names: Sequence[str]) -> np.ndarray:
        if not len(cells):
            return cells
        _ids, first = np.unique(
            _row_ids(cells, [self.coder.width(name) for name in names]), return_index=True
        )
        return cells[first]


def _row_ids(cells: np.ndarray, widths: Sequence[int]) -> np.ndarray:
    """One int64 per row of the code array `cells`, equal exactly for equal rows. It is the codes
    read as one mixed-radix number under `widths`. Where that number would not fit in 63 bits, it is the row's rank among the distinct rows."""
    if not len(cells):
        return np.empty(0, dtype=np.int64)
    if math.prod(widths) < 1 << 62:
        ids = np.zeros(len(cells), dtype=np.int64)
        for at, width in enumerate(widths):
            ids = ids * width + cells[:, at]
        return ids
    _distinct, inverse = np.unique(cells, axis=0, return_inverse=True)
    return inverse.reshape(-1).astype(np.int64)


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


def _cell_cut(
    cells: _RoleCells,
    *,
    role: str,
    parties: Mapping[str, PartyRow],
) -> dict[_Provenance, dict[str, frozenset[_Cell]]]:
    """The refs `role` loses in each provenance and the cells each keeps there, from `cells`.
    The rule is `_kept_period_masks`. A ref no cell loses is not named, so a cut that loses
    nothing is empty.

    The cells are compared as integer codes (`_Coder`). Python reads every distinct (ref,
    `time_period`, provenance) that may be a whole total, the refs lost and the cells a lost
    ref kept."""
    names = cells.names
    widths = [cells.coder.width(name) for name in [*names, _REF_KEY]]
    ref_at = len(names)
    totals = _distinct_codes(np.concatenate(cells.totals), widths)
    others = (
        np.concatenate(cells.others) if cells.others else np.empty((0, len(names) + 1), np.int64)
    )
    periods = cells.coder.values[_PERIOD_KEY]
    datasets = cells.coder.values[_DATASET_KEY]
    refs = cells.coder.values[_REF_KEY]
    # A period that is not text is null here, so it reads as no whole total and names no cell.
    text_period = np.array([periods[code] is not None for code in totals[:, 0]], dtype=bool)
    stays = _staying_totals(cells, totals, others, widths, role=role, parties=parties)

    lost_at = [1, ref_at]
    lost_widths = [widths[at] for at in lost_at]
    lost = _distinct_codes(totals[~stays][:, lost_at], lost_widths)
    of_lost = _code_matched(totals[:, lost_at], lost, range(len(lost_at)), lost_widths)
    kept: defaultdict[tuple[str | None, str], set[_Cell]] = defaultdict(set)
    series: dict[tuple[int, ...], _Series] = {}
    values = [cells.coder.values[name] for name in names[2:]]
    for row in totals[stays & text_period & of_lost].tolist():
        period, dataset, *codes, ref = row
        if (series_key := tuple(codes)) not in series:
            texts = [values[at][code] for at, code in enumerate(codes)]
            series[series_key] = tuple(sorted(zip(cells.columns, texts, strict=True)))
        kept[datasets[dataset], cast("str", refs[ref])].add(
            (cast("str", periods[period]), series[series_key])
        )
    dropped: defaultdict[str | None, set[str]] = defaultdict(set)
    for dataset, ref in lost.tolist():
        dropped[datasets[dataset]].add(cast("str", refs[ref]))
    return {
        dataset: {ref: frozenset(kept[dataset, ref]) for ref in sorted(found)}
        for dataset, found in dropped.items()
    }


def _staying_totals(
    cells: _RoleCells,
    totals: np.ndarray,
    others: np.ndarray,
    widths: Sequence[int],
    *,
    role: str,
    parties: Mapping[str, PartyRow],
) -> np.ndarray:
    """Whether every distinct total cell of `totals` keeps its row (`_role_kept_masks`). The
    cells are rows of one provenance, observation group and party, or of the other parties of
    one class with a null `role` cell. Every cell comes with a mask of the `time_period`
    values it has."""
    names = cells.names
    ref_at = len(names)
    periods = cells.coder.values[_PERIOD_KEY]
    seen, bit = np.unique(np.concatenate([totals[:, 0], others[:, 0]]), return_inverse=True)
    bit = bit.reshape(-1)
    words = int(bit.max()) // MASK_BITS + 1 if len(bit) else 1
    row_at = list(range(1, len(names)))
    total_ids = _row_ids(totals[:, [*row_at, ref_at]], [widths[at] for at in [*row_at, ref_at]])
    class_width = cells.coder.width(_CLASS_KEY)
    other_ids = _row_ids(
        others[:, [*row_at, ref_at]], [*(widths[at] for at in row_at), class_width]
    )
    _distinct_total, total_first, total_row = np.unique(
        total_ids, return_index=True, return_inverse=True
    )
    _distinct_other, other_first, other_row = np.unique(
        other_ids, return_index=True, return_inverse=True
    )
    total_row = total_row.reshape(-1)
    other_row = other_row.reshape(-1) + len(_distinct_total)
    row = np.concatenate([total_row, other_row])
    masks = np.zeros((len(_distinct_total) + len(_distinct_other), words), dtype=np.uint64)
    word, value = bit // MASK_BITS, np.left_shift(np.uint64(1), (bit % MASK_BITS).astype(np.uint64))
    np.bitwise_or.at(masks, (row, word), value)
    firsts = np.concatenate([totals[total_first, :ref_at], others[other_first, :ref_at]])
    refs = np.concatenate(
        [totals[total_first, ref_at], np.full(len(other_first), -1, dtype=np.int64)]
    )

    def decoded(name: str, codes: np.ndarray) -> pa.Array:
        values = pa.array(cells.coder.values.get(name, []), pa.string())
        # A code of -1 marks a row of another party, whose `role` cell is null.
        return values.take(pa.array(codes, pa.int64(), mask=codes < 0))

    series = pa.table(
        {
            **{
                column: decoded(_series_key(at), firsts[:, 2 + at])
                for at, column in enumerate(cells.columns)
            },
            role: decoded(_REF_KEY, refs),
            PROVENANCE_COLUMN: decoded(_DATASET_KEY, firsts[:, 1]),
        }
    )
    # The class of a total's row is its party's, which its `role` cell names.
    others_classes = np.concatenate(
        [np.full(len(total_first), -1, dtype=np.int64), others[other_first, ref_at]]
    )
    kept = _role_kept_masks(
        series,
        masks,
        periods=[periods[code] for code in seen.tolist()],
        role=role,
        parties=parties,
        classes=pc.coalesce(
            _party_classes(series, role, parties=parties), decoded(_CLASS_KEY, others_classes)
        ),
    )
    at = np.arange(len(totals))
    return ((kept[total_row, word[at]] & value[at]) != 0).astype(bool)


def series_kept_masks(
    series: pa.Table,
    masks: np.ndarray,
    *,
    periods: Sequence[str | None],
    roles: Sequence[str],
    parties: Mapping[str, PartyRow],
) -> np.ndarray:
    """The periods every row of `series` keeps through the cut of its open party `roles`, with
    kinds from the code index's `parties`. `series` has one row per distinct `series` of a
    frame, under the frame's column names and without `time_period`; `masks` is its
    `(rows, words)` uint64 masks, bit `b` of a row set when it has `periods[b]`.

    Every role, in order, reads the masks the roles before it narrowed. A row's party on the
    role is a total where `is_declared_total` says so for the row's `provenance` (`_total_rows`). Its observation group is its cells in `_series_columns`, and its dataset is its `provenance`.
    A total reads as whole in a period where `row_party_cell` of `PARTY_WHOLE_FIELD` gives
    `true` for that dataset. The rule is `_kept_period_masks`. The build's cut
    (`cut_party_totals`) and a count read from coverage
    (`search.engine.region.observations.party_totals.coverage_cut`) both decide here."""
    kept = masks.copy()
    if not series.num_rows:
        return kept
    for role in roles:
        if role in series.column_names:
            kept = _role_kept_masks(
                series,
                kept,
                periods=periods,
                role=role,
                parties=parties,
                classes=_party_classes(series, role, parties=parties),
            )
    return kept


def _role_kept_masks(
    series: pa.Table,
    masks: np.ndarray,
    *,
    periods: Sequence[str | None],
    role: str,
    parties: Mapping[str, PartyRow],
    classes: pa.Array | pa.ChunkedArray,
) -> np.ndarray:
    """`series_kept_masks` for the one open party `role`, with the class of every row's party in
    `classes`, null where it is unknown."""
    if (axis := role_key_axis(role)) is None:
        return masks
    found = _total_rows(series, role, axis=axis, parties=parties, is_total={})
    if found is None:
        return masks
    coder = _Coder()
    datasets = coder.encode(
        _DATASET_KEY,
        _text(series.column(PROVENANCE_COLUMN))
        if PROVENANCE_COLUMN in series.column_names
        else pa.nulls(series.num_rows, pa.string()),
    )
    dataset_values = coder.values[_DATASET_KEY]
    dataset_width = coder.width(_DATASET_KEY)
    total = np.asarray(found.to_numpy(zero_copy_only=False), dtype=bool)
    columns = _series_columns(series.column_names, role)
    grouping = _Coder()
    group = (
        _row_ids(
            np.column_stack([grouping.encode(name, _group_text(series, name)) for name in columns]),
            [grouping.width(name) for name in columns],
        )
        if columns
        else np.zeros(series.num_rows, dtype=np.int64)
    )
    rows = np.flatnonzero(total)
    refs = coder.encode(_REF_KEY, _text(series.column(role)))
    ref_values = coder.values[_REF_KEY]
    pairs, at = np.unique(refs[rows] * dataset_width + datasets[rows], return_inverse=True)
    at = at.reshape(-1)
    held = np.zeros((len(pairs), masks.shape[1]), dtype=np.uint64)
    np.bitwise_or.at(held, at, masks[rows])
    whole_pair = np.zeros_like(held)
    for index, pair in enumerate(pairs.tolist()):
        ref, dataset = ref_values[pair // dataset_width], dataset_values[pair % dataset_width]
        for word, bits in enumerate(held[index].tolist()):
            while bits:
                low = bits & -bits
                bits ^= low
                period_at = MASK_BITS * word + low.bit_length() - 1
                period = periods[period_at] if period_at < len(periods) else None
                if (
                    period is not None
                    and row_party_cell(
                        PARTY_WHOLE_FIELD,
                        ref,
                        role=role,
                        parties=parties,
                        period=period,
                        provenance=dataset,
                    )
                    == "true"
                ):
                    whole_pair[index, word] |= np.uint64(low)
    whole = np.zeros_like(masks)
    whole[rows] = whole_pair[at]
    class_codes = coder.encode(_CLASS_KEY, classes)
    known = np.array([value is not None for value in coder.values[_CLASS_KEY]], dtype=bool)
    return _kept_period_masks(
        masks,
        total=total,
        whole=whole,
        group=group,
        dataset=datasets,
        party_class=np.where(known[class_codes], class_codes, _NO_CLASS),
    )


def _party_classes(
    table: pa.Table, role: str, *, parties: Mapping[str, PartyRow]
) -> pa.Array | pa.ChunkedArray:
    """The class of the `role` party of every row of `table` in the row's dataset
    (`row_party_cell` of `PARTY_CLASS_FIELD`), null where the code index's `parties` give none and
    for a residual. A residual is the unnamed rest of some group, and its class does not say which
    group: `Other Multilaterals` is part of `Official Donors, Total`."""
    with_provenance = PROVENANCE_COLUMN in table.column_names
    names = [role, PROVENANCE_COLUMN] if with_provenance else [role]
    coder = _Coder()
    codes = [coder.encode(name, _text(table.column(name))) for name in names]
    refs = coder.values[role]
    datasets = coder.values[PROVENANCE_COLUMN] if with_provenance else [None]
    dataset_codes = codes[1] if with_provenance else np.zeros(table.num_rows, dtype=np.int64)
    pairs, at = np.unique(codes[0] * len(datasets) + dataset_codes, return_inverse=True)
    found = [
        row_party_cell(
            PARTY_CLASS_FIELD,
            refs[pair // len(datasets)],
            role=role,
            parties=parties,
            period=None,
            provenance=datasets[pair % len(datasets)],
        )
        for pair in pairs.tolist()
    ]
    classes = [
        None if party_class in ("", _RESIDUAL_CLASS) else party_class for party_class in found
    ]
    return pa.array(classes, pa.string()).take(pa.array(at.reshape(-1), pa.int64()))


def _group_text(table: pa.Table, name: str) -> pa.ChunkedArray | pa.Array:
    """`table`'s observation-group column `name` as text: a `unit` column of frame unit cells
    as their JCS text (`_text_column`), and any other column, a `unit` column of text
    included, as `pa.string()`."""
    column = table.column(name)
    value_type = (
        column.type.value_type if isinstance(column.type, pa.DictionaryType) else column.type
    )
    if name == UNIT_COLUMN and pa.types.is_struct(value_type):
        return _text_column(table, name)
    return _text(column)


def _kept_period_masks(
    masks: np.ndarray,
    *,
    total: np.ndarray,
    whole: np.ndarray,
    group: np.ndarray,
    dataset: np.ndarray,
    party_class: np.ndarray,
) -> np.ndarray:
    """The rule of the cut, for one open party role: `masks` with every total row's periods
    narrowed to those it keeps. A row is one party of one observation `group` of the role in
    one `dataset`. `masks` is its `(rows, words)` uint64 masks of the periods it has. `total`
    says whether its party is a declared total, and `whole` the periods in which a total reads as
    a whole total. `party_class` codes the class of its party, `_NO_CLASS` where it is unknown.
    A cell is a group, a dataset and a period.

    A whole total stays in a cell where it and every other party have a known class and none
    has the total's own, since it then covers none of them, as `Official Donors, Total` covers
    no private foundation. A cell with no other party so keeps its whole totals. Every other
    total of a cell with another party or with a whole total that stays is left out. A cell with
    neither keeps its totals only where the group has no other party in any period or dataset.
    `_role_kept_masks` derives its inputs."""
    out = masks.copy()
    rows = np.flatnonzero(total)
    if not len(rows):
        return out
    _groups, group_at = np.unique(group, return_inverse=True)
    group_at = group_at.reshape(-1)
    _cells, cell_at = np.unique(
        group_at.astype(np.int64) * (int(dataset.max()) + 1) + dataset, return_inverse=True
    )
    cell_at = cell_at.reshape(-1)
    words = masks.shape[1]
    others = ~total
    others_cell = np.zeros((cell_at.max() + 1, words), dtype=np.uint64)
    np.bitwise_or.at(others_cell, cell_at[others], masks[others])
    others_group = np.zeros((group_at.max() + 1, words), dtype=np.uint64)
    np.bitwise_or.at(others_group, group_at[others], masks[others])
    in_series = others_group.any(axis=1)
    in_cell = others_cell[cell_at[rows]]
    # The periods of each total's cell in which another party has its class or none.
    classes = int(party_class.max()) + 1
    of_class = np.zeros((cell_at.max() + 1, classes + 1, words), dtype=np.uint64)
    np.bitwise_or.at(of_class, (cell_at[others], party_class[others]), masks[others])
    own = party_class[rows]
    may_cover = of_class[cell_at[rows], own] | of_class[cell_at[rows], _NO_CLASS]
    may_cover = np.where((own == _NO_CLASS)[:, None], in_cell, may_cover)
    is_whole = whole[rows] & masks[rows] & ~may_cover
    with_whole = np.zeros_like(others_cell)
    np.bitwise_or.at(with_whole, cell_at[rows], is_whole)
    cell_whole = with_whole[cell_at[rows]]
    alone = np.where(in_series[group_at[rows]], np.uint64(0), ~np.uint64(0))[:, None]
    out[rows] &= (cell_whole & is_whole) | (~cell_whole & ~in_cell & alone)
    return out


_NO_CLASS = -1
"""The class code of a party whose class is unknown (`_kept_period_masks`)."""

MASK_BITS = 64
"""The periods one uint64 word of a period mask holds (`_kept_period_masks`)."""


def _distinct_codes(cells: np.ndarray, widths: Sequence[int]) -> np.ndarray:
    """The distinct rows of the code array `cells`, whose columns have `widths` codes."""
    if not len(cells):
        return cells
    _ids, first = np.unique(_row_ids(cells, widths), return_index=True)
    return cells[first]


def _code_matched(
    left: np.ndarray, right: np.ndarray, at: Sequence[int], widths: Sequence[int]
) -> np.ndarray:
    """Whether every row of the code array `left` has the codes of some row of `right` in
    columns `at`."""
    if not len(left) or not len(right):
        return np.zeros(len(left), dtype=bool)
    columns = list(at)
    ids = _row_ids(
        np.concatenate([left[:, columns], right[:, columns]]), [widths[c] for c in columns]
    )
    return np.isin(ids[: len(left)], ids[len(left) :])


def _rows(table: pa.Table) -> Iterator[tuple[Any, ...]]:
    """`table`'s rows as tuples, in column order."""
    return zip(*(column.to_pylist() for column in table.columns), strict=True)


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
            is_total[key] = is_declared_total(ref, dataset, axis=axis, parties=parties)
        if is_total[key]:
            totals[dataset].append(ref)
    mask: pa.ChunkedArray | None = None
    for dataset, total_refs in totals.items():
        if (match := _party_rows(table, role, dataset, total_refs)) is not None:
            mask = match if mask is None else cast("pa.ChunkedArray", pc.or_(mask, match))
    return mask


def periods_without_rows(held: Frame, kept: Frame, *, roles: Sequence[str]) -> tuple[str, ...]:
    """The periods in which some line of `held` has rows and none is in `kept`, a cut of it on the
    party `roles`, sorted. A line is the rows that agree in every column but those of `roles`, the
    period and the amount. A period has only group totals there, none of them whole."""
    parties = {*roles, *_NOT_SERIES}
    columns = [name for name in held.columns if name not in parties]
    names = [_PERIOD_KEY, _DATASET_KEY, *(_series_key(at) for at in range(len(columns)))]
    coder = _Coder()

    def coded(frame: Frame) -> np.ndarray:
        keys = cell_keys(frame.table, columns)
        return np.column_stack([coder.encode(name, keys.column(name)) for name in names])

    before, after = coded(held), coded(kept)
    widths = [coder.width(name) for name in names]
    gone = before[~_code_matched(before, after, range(len(names)), widths)]
    periods = coder.values[_PERIOD_KEY]
    found = (periods[code] for code in np.unique(gone[:, 0]).tolist())
    return tuple(sorted(period for period in found if period is not None))


def is_declared_total(
    ref: str, dataset: str | None, *, axis: RoleAxis, parties: Mapping[str, PartyRow]
) -> bool:
    """Whether the code index's `parties` declares `ref` a total on `axis` in `dataset`, a
    declared dataset's id or a plain table's provenance (`party_kind_of`), every dataset that
    publishes it on `axis` for a `None` dataset. A row's dataset is its `provenance` cell, which
    a read has rewritten to its dataset (`dfo_data_tools.materialise.frames.columnar.dataset_cells`)."""
    datasets = () if dataset is None else (dataset,)
    return party_kind_of(ref, axis=axis, parties=parties, datasets=datasets) == _TOTAL_KIND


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


def _recorded_cells(recorded: Mapping[str, object]) -> Iterator[_Cell]:
    """The cells a trace entry's `kept_in` item records (`_kept_in`): each of its
    `time_periods` in its `series`."""
    series = tuple(
        sorted(
            (
                str(name),
                (
                    None
                    if value is None
                    else _unit_text(unit_cell_from_json(value))
                    if name == UNIT_COLUMN
                    else str(value)
                ),
            )
            for name, value in cast("Mapping[str, object]", recorded["series"]).items()
        )
    )
    for period in cast("list[object]", recorded["time_periods"]):
        yield str(period), series


def _kept_in(kept: frozenset[_Cell]) -> list[PartyTotalsKeptSeriesModel]:
    """`kept` as an entry's `kept_in` items: one per observation group, with its `series`, each column
    mapped to its cell, a `unit` cell in its JSON form and a null cell as null, and the
    `time_periods` in which the entry's refs stayed in it, in `_kept_series` order."""
    return [
        {
            "series": {name: _series_value(name, text) for name, text in series},
            "time_periods": periods,
        }
        for series, periods in _kept_series(kept)
    ]


def _kept_series(kept: frozenset[_Cell]) -> list[tuple[_Series, list[str]]]:
    """Each observation group of `kept` with its sorted `time_period` values, sorted by observation group
    (`_series_order`)."""
    periods: defaultdict[_Series, set[str]] = defaultdict(set)
    for period, series in kept:
        periods[series].add(period)
    return [(series, sorted(periods[series])) for series in sorted(periods, key=_series_order)]


def _series_value(name: str, text: str | None) -> str | dict[str, JsonValue] | None:
    """The JSON value of an observation group cell stored as text (`_text_column`): a unit cell's JSON form,
    a ref or an object, and any other cell as it is."""
    if text is None or name != UNIT_COLUMN:
        return text
    return cast("str | dict[str, JsonValue]", json.loads(text))


def _series_order(series: _Series) -> tuple[object, ...]:
    """The order of `series` among an entry's `kept_in` items: by its cells in column-name
    order, each null first, then a string by its code points, then an object by the code
    points of its JCS text."""
    return tuple((name, _value_order(name, text)) for name, text in series)


def _value_order(name: str, text: str | None) -> tuple[int, str]:
    """The order of one observation-group cell (`_series_order`)."""
    value = _series_value(name, text)
    if value is None:
        return 0, ""
    if isinstance(value, str):
        return 1, value
    return 2, cast("str", text)


def _kept_order(kept: frozenset[_Cell]) -> tuple[object, ...]:
    """The order of a group of refs kept in `kept` among a role's entries of one provenance:
    the refs kept in no cell first, then by their `kept_in` items, item by item, each by its
    observation-group key and then its `time_periods`."""
    return tuple((_series_order(series), periods) for series, periods in _kept_series(kept))


def _refs_by_kept(by_ref: Mapping[str, frozenset[_Cell]]) -> dict[frozenset[_Cell], list[str]]:
    """`by_ref`'s refs grouped by the cells they kept, each group in `by_ref`'s order, which
    is ref order for a cut and the recorded order for one rebuilt from a trace."""
    grouped: defaultdict[frozenset[_Cell], list[str]] = defaultdict(list)
    for ref, kept in by_ref.items():
        grouped[kept].append(ref)
    return grouped


def _distinct(values: pa.Array | pa.ChunkedArray) -> list[object]:
    """The distinct non-null values of `values`."""
    return pc.unique(values).drop_null().to_pylist()


def _order(provenance: _Provenance) -> tuple[int, str]:
    """The order of `provenance` among a role's trace entries: `None`, the named provenances,
    then `EVERY_PROVENANCE`."""
    if provenance is None:
        return 0, ""
    if provenance is EVERY_PROVENANCE:
        return 2, ""
    return 1, provenance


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


__all__ = [
    "EVERY_PROVENANCE",
    "TRACE_KEY",
    "YEARS_DIMENSION",
    "CutFrame",
    "PartyTotalsCut",
    "cut_frame",
    "cut_party_totals",
    "is_declared_total",
    "open_party_roles",
    "periods_without_rows",
    "series_kept_masks",
]
