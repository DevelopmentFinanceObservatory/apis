"""`without_party_totals`: a flow frame without the group totals of the party roles its definition
leaves open, so that members are not mixed with sums of members.

A party can be a total in one dataset and not in another, so the cut keys on party and dataset
together. Each role decides per cell (observation group, `time_period`, provenance), reading the
rows earlier roles kept. Every path that cuts decides in `series_kept_masks`.

A sum over a role can still count a total beside the totals nested in it, where a group has only
totals, none of them whole.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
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
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)
from pydantic import JsonValue

from dfo_apis.datasets.models.manifest import (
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
TRACE_KEY = "party_totals_left_out"
_NOT_SERIES = frozenset(
    {
        TIME_PERIOD_COLUMN,
        PROVENANCE_COLUMN,
        VALUE_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
)
"""Outside the frame's grain, or part of the cell."""


def open_party_roles(identity: object, entity_columns: Sequence[str]) -> tuple[str, ...]:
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


type _Series = tuple[tuple[str, str | None], ...]
type _Cell = tuple[str, _Series]
type _LeftOut = Mapping[str, Mapping[str | None, Mapping[str, frozenset[_Cell]]]]
"""Role, then provenance, then ref, to the cells where that ref's rows stayed."""


@dataclass(frozen=True)
class PartyTotalsCut:
    """The provenance is `None` for rows with no `provenance` column or a null cell."""

    left_out: _LeftOut

    def chunks(self, frame_chunks: Callable[[], Iterator[Frame]]) -> Callable[[], Iterator[Frame]]:
        def cut() -> Iterator[Frame]:
            for chunk in frame_chunks():
                kept = _without(chunk, self.left_out)
                if kept.table.num_rows:
                    yield kept

        return cut

    def trace_entries(self) -> list[PartyTotalsLeftOutModel]:
        """The trace's `party_totals_left_out` entries. Refs that stayed in different cells take an
        entry each.
        """
        entries: list[PartyTotalsLeftOutModel] = []
        for role, by_dataset in sorted(self.left_out.items()):
            for dataset, by_ref in sorted(by_dataset.items(), key=lambda item: _order(item[0])):
                for kept, refs in sorted(
                    _refs_by_kept(by_ref).items(), key=lambda item: _kept_order(item[0])
                ):
                    entry: PartyTotalsLeftOutModel = {
                        "role": role,
                        "provenance": dataset,
                        "entities": refs,
                    }
                    if kept:
                        entry["kept_in"] = _kept_in(kept)
                    entries.append(entry)
        return entries


@dataclass(frozen=True)
class CutFrame:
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
    """The cut of a frame on its open party `roles`. A ref that loses rows in a dataset records the
    periods it keeps, so its rows there with a null period leave with them.
    """
    left_out: dict[str, dict[str | None, dict[str, frozenset[_Cell]]]] = {}
    if (found := _frame_series(frame_chunks, roles=roles, parties=parties)) is None:
        return PartyTotalsCut(left_out=left_out)
    series, masks, periods = found
    for role in roles:
        kept = series_kept_masks(series, masks, periods=periods, roles=(role,), parties=parties)
        lost = (masks & ~kept).any(axis=1)
        masks = kept
        if not lost.any():
            continue
        coder = _Coder()
        names = (PROVENANCE_COLUMN, role)
        codes = np.column_stack([coder.encode(name, _text(series.column(name))) for name in names])
        of_lost = _code_matched(codes, codes[lost], (0, 1), [coder.width(name) for name in names])
        if None in periods:
            word, bit = divmod(periods.index(None), MASK_BITS)
            masks[of_lost, word] &= ~(np.uint64(1) << np.uint64(bit))
        stayed: defaultdict[tuple[str | None, str], set[_Cell]] = defaultdict(set)
        columns = sorted(_series_columns(series.column_names, role))
        rows = np.flatnonzero(of_lost & masks.any(axis=1))
        cells = series.select([*names, *columns]).take(pa.array(rows, pa.int64()))
        for row, (dataset, ref, *texts) in zip(rows, _rows(cells), strict=True):
            key = tuple(zip(columns, texts, strict=True))
            stayed[dataset, ref].update(
                (cast("str", periods[bit]), key) for bit in _set_bits(masks[row])
            )
        datasets, refs = (coder.values[name] for name in names)
        pairs = [
            (datasets[dataset], cast("str", refs[ref]))
            for dataset, ref in np.unique(codes[lost], axis=0).tolist()
        ]
        by_dataset = left_out.setdefault(role, {})
        for dataset, ref in sorted(pairs, key=lambda pair: pair[1]):
            by_dataset.setdefault(dataset, {})[ref] = frozenset(stayed[dataset, ref])
    return PartyTotalsCut(left_out=left_out)


def _frame_series(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    roles: Sequence[str],
    parties: Mapping[str, PartyRow],
) -> tuple[pa.Table, np.ndarray, list[str | None]] | None:
    """The distinct series and their period masks, or `None` when no row is a total. It starts at
    the first chunk with a total row, then reads the earlier chunks again.
    """
    is_total: dict[str, dict[tuple[str, str | None], bool]] = defaultdict(dict)

    def has_total(chunk: Frame) -> bool:
        return any(
            _total_rows(chunk.table, role, axis=axis, parties=parties, is_total=is_total[role])
            is not None
            for role in roles
            if role in chunk.columns and (axis := role_key_axis(role)) is not None
        )

    coder = _Coder()
    columns: list[str] = []
    names: list[str] = []
    found: list[tuple[np.ndarray, np.ndarray]] = []

    def read(chunk: Frame) -> None:
        keys = cell_keys(chunk.table, columns)
        codes = np.column_stack([coder.encode(name, keys.column(name)) for name in names])
        word, bit = np.divmod(coder.encode(_PERIOD_KEY, keys.column(_PERIOD_KEY)), MASK_BITS)
        rows, row_at = _distinct_codes(codes, [coder.width(name) for name in names])
        masks = np.zeros((len(rows), _words(coder)), dtype=np.uint64)
        np.bitwise_or.at(masks, (row_at, word), np.uint64(1) << bit.astype(np.uint64))
        found.append((rows, masks))

    for at, chunk in enumerate(frame_chunks()):
        if not found:
            if not has_total(chunk):
                continue
            columns = [name for name in chunk.columns if name not in _NOT_SERIES]
            names = [_DATASET_KEY, *(_series_key(index) for index in range(len(columns)))]
            for earlier in itertools.islice(frame_chunks(), at):
                read(earlier)
        read(chunk)
    if not found:
        return None
    rows, row_at = _distinct_codes(
        np.concatenate([codes for codes, _masks in found]), [coder.width(name) for name in names]
    )
    masks = np.zeros((len(rows), _words(coder)), dtype=np.uint64)
    start = 0
    for codes, chunk_masks in found:
        # A chunk's rows are distinct, so no two of its masks hit one row.
        masks[row_at[start : start + len(codes)], : chunk_masks.shape[1]] |= chunk_masks
        start += len(codes)
    series = {
        column: pa.DictionaryArray.from_arrays(
            pa.array(rows[:, at], pa.int32()), pa.array(coder.values[name], pa.string())
        )
        for at, (column, name) in enumerate(zip([PROVENANCE_COLUMN, *columns], names, strict=True))
    }
    return pa.table(series), masks, coder.values[_PERIOD_KEY]


def _words(coder: _Coder) -> int:
    return (coder.width(_PERIOD_KEY) - 1) // MASK_BITS + 1


def _set_bits(mask: np.ndarray) -> Iterator[int]:
    for word, bits in enumerate(mask.tolist()):
        while bits:
            low = bits & -bits
            bits ^= low
            yield MASK_BITS * word + low.bit_length() - 1


_PERIOD_KEY = "period"
_DATASET_KEY = "dataset"
_REF_KEY = "ref"
_CLASS_KEY = "class"


@dataclass
class _Coder:
    """One dictionary per key column, so equal texts share a code across chunks. A null is coded
    like any value.
    """

    codes: dict[str, dict[str | None, int]] = field(default_factory=dict)
    values: dict[str, list[str | None]] = field(default_factory=dict)

    def encode(self, name: str, column: pa.ChunkedArray | pa.Array) -> np.ndarray:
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
        return max(len(self.values.get(name, ())), 1)


def _row_ids(cells: np.ndarray, widths: Sequence[int]) -> np.ndarray:
    """The codes as one mixed-radix number, or the rank among distinct rows where that would pass 63
    bits.
    """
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
    return f"series_{at}"


def series_kept_masks(
    series: pa.Table,
    masks: np.ndarray,
    *,
    periods: Sequence[str | None],
    roles: Sequence[str],
    parties: Mapping[str, PartyRow],
) -> np.ndarray:
    """The periods each row of `series` keeps through the cut of its open party `roles`.

    `masks` is `(rows, words)` uint64, bit `b` set where the row has `periods[b]`. Roles are applied
    in order, each reading the masks the earlier ones narrowed. The build's cut, previews and
    coverage counts all decide here.
    """
    kept = masks.copy()
    if not series.num_rows:
        return kept
    for role in roles:
        if role in series.column_names:
            kept = _role_kept_masks(series, kept, periods=periods, role=role, parties=parties)
    return kept


def _role_kept_masks(
    series: pa.Table,
    masks: np.ndarray,
    *,
    periods: Sequence[str | None],
    role: str,
    parties: Mapping[str, PartyRow],
) -> np.ndarray:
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
        for bit in _set_bits(held[index]):
            period = periods[bit] if bit < len(periods) else None
            if period is not None and (
                row_party_cell(
                    PARTY_WHOLE_FIELD,
                    ref,
                    role=role,
                    parties=parties,
                    period=period,
                    provenance=dataset,
                )
                == "true"
            ):
                word, at_bit = divmod(bit, MASK_BITS)
                whole_pair[index, word] |= np.uint64(1) << np.uint64(at_bit)
    whole = np.zeros_like(masks)
    whole[rows] = whole_pair[at]
    class_codes = coder.encode(_CLASS_KEY, _party_classes(series, role, parties=parties))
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
    """A residual has no class: `Other Multilaterals` is part of `Official Donors, Total`, so its
    class does not say which group it belongs to.
    """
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
    """The rule of the cut for one open party role. A cell is an observation group, dataset and
    period.

    A whole total stays where it and every other party have a known class and none has its class,
    since it then covers none of them. Every other total of a cell with another party, or with a
    whole total that stays, is left out. A cell with neither keeps its totals only where its group
    has no other party in any period or dataset.
    """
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
MASK_BITS = 64


def _distinct_codes(cells: np.ndarray, widths: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    _ids, first, at = np.unique(_row_ids(cells, widths), return_index=True, return_inverse=True)
    return cells[first], at.reshape(-1)


def _code_matched(
    left: np.ndarray, right: np.ndarray, at: Sequence[int], widths: Sequence[int]
) -> np.ndarray:
    if not len(left) or not len(right):
        return np.zeros(len(left), dtype=bool)
    columns = list(at)
    ids = _row_ids(
        np.concatenate([left[:, columns], right[:, columns]]), [widths[c] for c in columns]
    )
    return np.isin(ids[: len(left)], ids[len(left) :])


def _rows(table: pa.Table) -> Iterator[tuple[Any, ...]]:
    return zip(*(column.to_pylist() for column in table.columns), strict=True)


def _series_columns(columns: Sequence[str], role: str) -> tuple[str, ...]:
    return tuple(name for name in columns if name != role and name not in _NOT_SERIES)


def _total_rows(
    table: pa.Table,
    role: str,
    *,
    axis: RoleAxis,
    parties: Mapping[str, PartyRow],
    is_total: dict[tuple[str, str | None], bool],
) -> pa.ChunkedArray | None:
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
    """Periods where some line of `held` has rows and none is in `kept`, since only group totals,
    none whole, were there.
    """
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
    """A `None` dataset means every dataset that publishes the party on `axis`."""
    datasets = () if dataset is None else (dataset,)
    return party_kind_of(ref, axis=axis, parties=parties, datasets=datasets) == _TOTAL_KIND


def _text(column: pa.ChunkedArray | pa.Array) -> pa.ChunkedArray | pa.Array:
    return column if column.type == pa.string() else pc.cast(column, pa.string())


def _period_text(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """Non-text periods become null, since they name no kept cell."""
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
    column = table.column(name)
    if name != UNIT_COLUMN:
        return _text(column)
    codes = unit_codes(column)
    texts = pa.array([_unit_text(cell) for cell in unit_cells(column, codes)], pa.string())
    return pa.DictionaryArray.from_arrays(codes.codes, texts)


def _unit_text(cell: UnitCell | None) -> str | None:
    if cell is None:
        return None
    return rfc8785.dumps(unit_cell_to_json(cell)).decode()  # ty: ignore[invalid-argument-type]  # rfc8785 checks values


def _kept_in(kept: frozenset[_Cell]) -> list[PartyTotalsKeptSeriesModel]:
    return [
        {
            "series": {name: _series_value(name, text) for name, text in series},
            "time_periods": periods,
        }
        for series, periods in _kept_series(kept)
    ]


def _kept_series(kept: frozenset[_Cell]) -> list[tuple[_Series, list[str]]]:
    periods: defaultdict[_Series, set[str]] = defaultdict(set)
    for period, series in kept:
        periods[series].add(period)
    return [(series, sorted(periods[series])) for series in sorted(periods, key=_series_order)]


def _series_value(name: str, text: str | None) -> str | dict[str, JsonValue] | None:
    if text is None or name != UNIT_COLUMN:
        return text
    return cast("str | dict[str, JsonValue]", json.loads(text))


def _series_order(series: _Series) -> tuple[object, ...]:
    """Nulls first, then strings, then objects by their JCS text."""
    return tuple((name, _value_order(name, text)) for name, text in series)


def _value_order(name: str, text: str | None) -> tuple[int, str]:
    value = _series_value(name, text)
    if value is None:
        return 0, ""
    if isinstance(value, str):
        return 1, value
    return 2, cast("str", text)


def _kept_order(kept: frozenset[_Cell]) -> tuple[object, ...]:
    """Refs kept in no cell sort first."""
    return tuple((_series_order(series), periods) for series, periods in _kept_series(kept))


def _refs_by_kept(by_ref: Mapping[str, frozenset[_Cell]]) -> dict[frozenset[_Cell], list[str]]:
    grouped: defaultdict[frozenset[_Cell], list[str]] = defaultdict(list)
    for ref, kept in by_ref.items():
        grouped[kept].append(ref)
    return grouped


def _distinct(values: pa.Array | pa.ChunkedArray) -> list[object]:
    return pc.unique(values).drop_null().to_pylist()


def _order(provenance: str | None) -> tuple[bool, str]:
    return provenance is not None, provenance or ""


def _without(chunk: Frame, left_out: _LeftOut) -> Frame:
    """`chunk` less the rows `left_out` names. A null cell matches no ref."""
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
    """The rows among `rows` that lie in a cell their ref kept. A null cell matches null."""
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
    table: pa.Table, role: str, dataset: str | None, refs: Sequence[str]
) -> pa.ChunkedArray | None:
    match = pc.is_in(_text(table.column(role)), value_set=pa.array(refs, pa.string()))
    if PROVENANCE_COLUMN in table.column_names:
        # A `None` dataset matches the null cells, and a named one no null cell.
        in_dataset = pc.is_in(
            _text(table.column(PROVENANCE_COLUMN)), value_set=pa.array([dataset], pa.string())
        )
        match = pc.and_(match, in_dataset)
    elif dataset is not None:
        return None
    # The stubs widen two column operands to include a scalar.
    return cast("pa.ChunkedArray", match)


def _join_keys(columns: Sequence[pa.Array | pa.ChunkedArray]) -> pa.Table:
    """Join keys with nulls marked apart, since a join matches no null key."""
    keys: dict[str, object] = {}
    for at, column in enumerate(columns):
        # `is_null` reads a dictionary's nulls only once cast.
        text = _text(column)
        keys[f"null_{at}"] = pc.is_null(text)
        keys[f"text_{at}"] = pc.fill_null(text, pa.scalar(""))
    return pa.table(keys)


__all__ = [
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
