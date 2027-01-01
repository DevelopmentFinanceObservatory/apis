"""Content facts about materialised frames, read before any reshape or output-option decision."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame

from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.materialise.frames.columnar import row_positions
from dfo_data_tools.materialise.output.pivot import (
    enrichment_qualifies,
)
from dfo_data_tools.materialise.output.reshape import (
    SUPPORTED_ENRICHMENTS,
    ColumnClassification,
    TableLike,
    classify_columns,
)
from dfo_data_tools.materialise.reads.enrichment import (
    ENRICHMENT_FIELDS,
    PARTY_KIND_FIELD,
    EnrichmentLookup,
    pivot_party_cell,
    row_party_cell,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_SCHEMA_VERSION = 1

_VALUE_COLUMN = "value"
_STATUS_COLUMN = "status"
_UNIT_COLUMN = "unit"
_STAT_VAR_COLUMN = "stat_var"
_DCID_PREFIX = "dcid:"

_MAX_NAMED_MISSING_REFS = 10


@dataclass(frozen=True)
class ColumnProfile:
    """`distinct` is `None` for `value` and `status`."""

    name: str
    kind: str
    droppable: bool
    distinct: int | None


@dataclass(frozen=True)
class EnrichmentCoverage:
    """`missing` lists the refs without `field`, capped, with `truncated` set when cut."""

    column: str
    field: str
    entities: int
    covered: int
    missing: tuple[tuple[str, str], ...]
    truncated: bool


@dataclass(frozen=True)
class PivotFeasibility:
    """`unique` also fails when distinct values stringify to one output name."""

    index: str
    columns: str
    duplicate_keys: bool
    homogeneous: bool
    unique: bool
    width: int
    cells: int
    varying: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class OutputProfile:
    """`pivots` covers pairs of grain and role columns with more than one distinct value.

    `enrichments` omits pairs with no coverage, except graph fields after a failed graph read.
    `stat_vars_within_trace` is `None` when it was not checked.
    """

    schema_version: int
    rows: int
    columns: tuple[ColumnProfile, ...]
    pivots: tuple[PivotFeasibility, ...]
    enrichments: tuple[EnrichmentCoverage, ...]
    stat_vars_within_trace: bool | None = None

    def to_json(self) -> dict[str, Any]:
        body = asdict(self)
        if self.stat_vars_within_trace is None:
            del body["stat_vars_within_trace"]
        return body

    @classmethod
    def from_json(cls, body: Mapping[str, Any]) -> OutputProfile:
        return cls(
            schema_version=body["schema_version"],
            rows=body["rows"],
            columns=tuple(
                ColumnProfile(
                    name=c["name"], kind=c["kind"], droppable=c["droppable"], distinct=c["distinct"]
                )
                for c in body["columns"]
            ),
            pivots=tuple(_pivot_feasibility_from_json(p) for p in body["pivots"]),
            enrichments=tuple(_enrichment_coverage_from_json(e) for e in body["enrichments"]),
            stat_vars_within_trace=body.get("stat_vars_within_trace"),
        )


def _pivot_feasibility_from_json(body: Mapping[str, Any]) -> PivotFeasibility:
    return PivotFeasibility(
        index=body["index"],
        columns=body["columns"],
        duplicate_keys=body["duplicate_keys"],
        homogeneous=body["homogeneous"],
        unique=body["unique"],
        width=body["width"],
        cells=body["cells"],
        varying=tuple((entry[0], entry[1]) for entry in body["varying"]),
    )


def _enrichment_coverage_from_json(body: Mapping[str, Any]) -> EnrichmentCoverage:
    return EnrichmentCoverage(
        column=body["column"],
        field=body["field"],
        entities=body["entities"],
        covered=body["covered"],
        missing=tuple((entry[0], entry[1]) for entry in body["missing"]),
        truncated=body["truncated"],
    )


@dataclass(frozen=True)
class RoleRefs:
    """`None` datasets where no party's kind depends on its dataset."""

    column: str
    refs: tuple[str, ...]
    datasets: Mapping[object, frozenset[object]] | None


@dataclass(frozen=True)
class MeasuredProfile:
    """A profile whose graph fields are still to read, so the frame can be released before that
    read.
    """

    rows: int
    columns: tuple[ColumnProfile, ...]
    pivots: tuple[PivotFeasibility, ...]
    role_refs: tuple[RoleRefs, ...]
    parties: Mapping[str, PartyRow]
    stat_vars: frozenset[str] | None = None

    def labelled(
        self,
        enrichment: EnrichmentLookup,
        *,
        deadline: float | None = None,
        resolved_stat_vars: Iterable[str] | None = None,
    ) -> OutputProfile:
        """Reads the graph and no frame."""
        refs = sorted({ref for role in self.role_refs for ref in role.refs})
        resolved = enrichment.lookup(refs, deadline=deadline) if refs else {}
        return self._profile(resolved, unresolved=False, resolved_stat_vars=resolved_stat_vars)

    def unlabelled(self, *, resolved_stat_vars: Iterable[str] | None = None) -> OutputProfile:
        """The profile when the graph read failed, with every ref counted missing. Reads nothing."""
        return self._profile({}, unresolved=True, resolved_stat_vars=resolved_stat_vars)

    def _within_trace(self, resolved_stat_vars: Iterable[str] | None) -> bool | None:
        if resolved_stat_vars is None or self.stat_vars is None:
            return None
        return self.stat_vars <= {ref.removeprefix(_DCID_PREFIX) for ref in resolved_stat_vars}

    def _profile(
        self,
        resolved: Mapping[str, Mapping[str, str]],
        *,
        unresolved: bool,
        resolved_stat_vars: Iterable[str] | None,
    ) -> OutputProfile:
        return OutputProfile(
            schema_version=_SCHEMA_VERSION,
            rows=self.rows,
            columns=self.columns,
            pivots=self.pivots,
            enrichments=tuple(
                coverage
                for role in self.role_refs
                for coverage in _enrichment_coverage_for_column(
                    role.column,
                    role.refs,
                    resolved,
                    fields=ENRICHMENT_FIELDS,
                    parties=self.parties,
                    datasets=role.datasets,
                    unresolved=unresolved,
                )
            ),
            stat_vars_within_trace=self._within_trace(resolved_stat_vars),
        )


def compute_output_profile(
    frame: TableLike,
    *,
    role_columns: Sequence[str],
    enrichment: EnrichmentLookup,
    parties: Mapping[str, PartyRow],
) -> OutputProfile:
    return compute_output_profile_from_chunks(
        lambda: iter((frame,)), role_columns=role_columns, enrichment=enrichment, parties=parties
    )


def compute_output_profile_from_chunks(
    frame_chunks: Callable[[], Iterator[TableLike]],
    *,
    role_columns: Sequence[str],
    enrichment: EnrichmentLookup,
    parties: Mapping[str, PartyRow],
) -> OutputProfile:
    """The exact profile, from a fresh chunk iterator on each pass.

    The second pass runs only for duplicate pivot keys. Every chunk shares one column order, and
    there is at least one chunk, even for an empty result.
    """
    return measure_output_profile_from_chunks(
        frame_chunks, role_columns=role_columns, parties=parties
    ).labelled(enrichment)


def measure_output_profile_from_chunks(
    frame_chunks: Callable[[], Iterator[TableLike]],
    *,
    role_columns: Sequence[str],
    parties: Mapping[str, PartyRow],
) -> MeasuredProfile:
    fold = OutputProfileFold(role_columns=role_columns, parties=parties)
    for chunk in frame_chunks():
        fold.add(chunk)
    return fold.measure(frame_chunks)


class OutputProfileFold:
    """The first pass, fed one chunk at a time, so a caller can fold it into another pass.

    `finish` and `measure` need the same chunks in the same order.
    """

    def __init__(
        self,
        *,
        role_columns: Sequence[str],
        parties: Mapping[str, PartyRow],
    ) -> None:
        self._role_columns = tuple(role_columns)
        self._parties = parties
        # A party's kind depends on the dataset only where its row names dataset kinds.
        self._kinds_vary = any(party.dataset_kinds for party in parties.values())
        self._columns: tuple[str, ...] | None = None
        self._total_rows = 0

    def _start(self, first_chunk: TableLike) -> None:
        role_columns = self._role_columns
        columns = first_chunk.columns
        unknown_roles = [name for name in role_columns if name not in columns]
        if unknown_roles:
            raise MaterialisationUsageError(
                "an output profile needs every role column on the frame; frame columns are "
                f"{columns!r}, got unknown role column(s) {unknown_roles!r}"
            )

        self._columns = tuple(columns)
        self._classification = classify_columns(columns)
        self._role_column_set = frozenset(role_columns)
        self._role_columns = tuple(name for name in columns if name in self._role_column_set)
        role_columns = self._role_columns
        self._distinct_columns = tuple(
            name for name in columns if name not in (_VALUE_COLUMN, _STATUS_COLUMN)
        )
        self._books: dict[str, dict[object, int]] = {name: {} for name in self._distinct_columns}
        # Naming coded columns by position stops aggregate outputs clashing.
        self._alias = {name: f"c{i}" for i, name in enumerate(self._distinct_columns)}
        self._role_datasets: dict[str, set[tuple[int, int]]] | None = (
            {name: set() for name in role_columns}
            if self._kinds_vary and PROVENANCE_COLUMN in self._distinct_columns
            else None
        )

        # Candidates are chosen from column kinds before distinct counts are known.
        self._candidate_sources = tuple(
            name
            for name in columns
            if _column_kind(
                name, role_columns=self._role_column_set, classification=self._classification
            )
            in ("grain", "role")
        )
        alias = self._alias
        self._dependency_trackers = {
            a: _ConstantWithinGroups(
                keys=(alias[a],),
                targets=tuple(alias[c] for c in self._distinct_columns if c != a),
            )
            for a in self._candidate_sources
        }
        candidate_sources = self._candidate_sources
        pair_names: tuple[tuple[str, str], ...] = tuple(
            (a, b) for i, a in enumerate(candidate_sources) for b in candidate_sources[i + 1 :]
        )
        self._repeat_trackers = {
            (a, b): _KeyRepeats(keys=(alias[a], alias[b])) for a, b in pair_names
        }

    def add(self, chunk: TableLike) -> None:
        """The first chunk sets the columns."""
        if self._columns is None:
            self._start(chunk)
        coded = _coded_chunk(
            chunk, names=self._distinct_columns, books=self._books, alias=self._alias
        )
        self._total_rows += coded.num_rows
        if self._role_datasets is not None:
            provenance = self._alias[PROVENANCE_COLUMN]
            for name, pairs in self._role_datasets.items():
                grouped = coded.group_by([self._alias[name], provenance]).aggregate([])
                # Every cell, null included, has a code.
                pairs.update(
                    zip(
                        cast("list[int]", grouped.column(self._alias[name]).to_pylist()),
                        cast("list[int]", grouped.column(provenance).to_pylist()),
                        strict=True,
                    )
                )
        for tracker in self._dependency_trackers.values():
            tracker.add(coded)
        for repeats in self._repeat_trackers.values():
            repeats.add(coded)

    def finish(
        self, frame_chunks: Callable[[], Iterator[TableLike]], *, enrichment: EnrichmentLookup
    ) -> OutputProfile:
        return self.measure(frame_chunks).labelled(enrichment)

    def measure(self, frame_chunks: Callable[[], Iterator[TableLike]]) -> MeasuredProfile:
        """Raises `MaterialisationUsageError` when no chunk was added."""
        self._check_started()
        assert self._columns is not None
        columns = self._columns
        role_columns = self._role_columns
        classification = self._classification
        role_column_set = self._role_column_set
        distinct_columns = self._distinct_columns
        books = self._books
        alias = self._alias
        candidate_sources = self._candidate_sources
        total_rows = self._total_rows

        dependencies: dict[tuple[str, str], bool] = {}
        for a, tracker in self._dependency_trackers.items():
            varied = tracker.finish()
            for c in distinct_columns:
                if c != a:
                    dependencies[(a, c)] = alias[c] not in varied
        dup_found = {pair: repeats.finish() for pair, repeats in self._repeat_trackers.items()}

        column_profiles = tuple(
            ColumnProfile(
                name=name,
                kind=_column_kind(
                    name, role_columns=role_column_set, classification=classification
                ),
                droppable=name not in classification.non_droppable_columns,
                distinct=None if name in (_VALUE_COLUMN, _STATUS_COLUMN) else len(books[name]),
            )
            for name in columns
        )

        grain_columns = tuple(name for name in candidate_sources if len(books[name]) > 1)

        def _canonical_dup_pair(index: str, other: str) -> tuple[str, str]:
            return (index, other) if (index, other) in dup_found else (other, index)

        # The candidate set is symmetric in the pair, so one scan serves both orders.
        varying_candidates_by_pair: dict[tuple[str, str], tuple[str, ...]] = {}
        for index in grain_columns:
            for other in grain_columns:
                pair = _canonical_dup_pair(index, other)
                if other == index or pair in varying_candidates_by_pair or not dup_found[pair]:
                    continue
                candidates = tuple(
                    c
                    for c in columns
                    if c not in (index, other, _VALUE_COLUMN, _STATUS_COLUMN)
                    and len(books[c]) > 1
                    and not dependencies[(index, c)]
                    and not dependencies[(other, c)]
                )
                if candidates:
                    varying_candidates_by_pair[pair] = candidates

        varying_by_pair = (
            _second_pass_varying(
                frame_chunks,
                books=books,
                alias=alias,
                candidates_by_pair=varying_candidates_by_pair,
            )
            if varying_candidates_by_pair
            else {}
        )

        pivots = tuple(
            _pivot_feasibility(
                index=a,
                columns=b,
                distinct_by_column=books,
                dependencies=dependencies,
                non_droppable_columns=classification.non_droppable_columns,
                duplicate_keys=dup_found[_canonical_dup_pair(a, b)],
                varying_columns=varying_by_pair.get(_canonical_dup_pair(a, b), frozenset()),
            )
            for a in grain_columns
            for b in grain_columns
            if a != b
        )

        return MeasuredProfile(
            rows=total_rows,
            columns=column_profiles,
            pivots=pivots,
            role_refs=tuple(
                RoleRefs(
                    column=role_column,
                    refs=tuple(sorted(ref for ref in books[role_column] if isinstance(ref, str))),
                    datasets=self._datasets_of(role_column),
                )
                for role_column in role_columns
            ),
            parties=self._parties,
            stat_vars=(
                frozenset(str(cell).removeprefix(_DCID_PREFIX) for cell in books[_STAT_VAR_COLUMN])
                if _STAT_VAR_COLUMN in books
                else None
            ),
        )

    def _check_started(self) -> None:
        if self._columns is None:
            raise MaterialisationUsageError(
                "an output profile needs at least one frame chunk, even for an empty frame"
            )

    def _coverage(
        self,
        role_column: str,
        resolved: Mapping[str, Mapping[str, str]],
        fields: Sequence[str],
    ) -> tuple[EnrichmentCoverage, ...]:
        return _enrichment_coverage_for_column(
            role_column,
            self._books[role_column],
            resolved,
            fields=fields,
            parties=self._parties,
            datasets=self._datasets_of(role_column),
        )

    def _datasets_of(self, role_column: str) -> Mapping[object, frozenset[object]] | None:
        if self._role_datasets is None:
            return None
        refs = {code: ref for ref, code in self._books[role_column].items()}
        provenances = {code: cell for cell, code in self._books[PROVENANCE_COLUMN].items()}
        datasets: dict[object, set[object]] = {}
        for ref_code, provenance_code in self._role_datasets[role_column]:
            datasets.setdefault(refs[ref_code], set()).add(provenances[provenance_code])
        return {ref: frozenset(cells) for ref, cells in datasets.items()}


def _column_kind(
    name: str, *, role_columns: frozenset[str], classification: ColumnClassification
) -> str:
    if name == _VALUE_COLUMN:
        return "value"
    if name == _STATUS_COLUMN:
        return "status"
    if name in classification.facet_axis_columns:
        return "unit" if name == _UNIT_COLUMN else "facet"
    if name in role_columns:
        return "role"
    return "grain"


def _coded_chunk(
    chunk: TableLike,
    *,
    names: Sequence[str],
    books: Mapping[str, dict[object, int]],
    alias: Mapping[str, str],
) -> pa.Table:
    """`books` maps each distinct cell to a code shared across chunks."""
    if isinstance(chunk, Frame):
        arrays = [_frame_column_codes(chunk, name=name, book=books[name]) for name in names]
        row_count = chunk.table.num_rows
    else:
        rows = chunk.rows
        arrays = []
        for name in names:
            position = chunk.columns.index(name)
            book = books[name]
            arrays.append(
                pa.array([book.setdefault(row[position], len(book)) for row in rows], pa.int64())
            )
        row_count = len(rows)
    if not arrays:
        return pa.table({"rows": pa.nulls(row_count)})
    return pa.table(arrays, names=[alias[name] for name in names])


def _frame_column_codes(frame: Frame, *, name: str, book: dict[object, int]) -> pa.Array:
    """Only distinct cells become Python objects."""
    column = frame.table.column(name).combine_chunks()
    if pa.types.is_struct(column.type):
        local, distinct_count = _struct_local_codes(column)
        first_rows = pc.index_in(row_positions(distinct_count), value_set=local)
        position = frame.columns.index(name)
        sample = Frame(columns=frame.columns, table=frame.table.take(first_rows)).rows
        cells = [row[position] for row in sample]
    else:
        distinct = pc.unique(column)
        local = pc.index_in(column, value_set=distinct, skip_nulls=False)
        cells = distinct.to_pylist()
    lookup = pa.array([book.setdefault(cell, len(book)) for cell in cells], pa.int64())
    return pc.take(lookup, local)


def _struct_local_codes(column: pa.Array) -> tuple[pa.Array, int]:
    """Leaves combine one at a time and re-densify, so a code stays below the squared row count."""
    codes: pa.Array | None = None
    count = 0
    for leaf in _struct_leaves(column):
        distinct = pc.unique(leaf)
        leaf_codes = pc.cast(pc.index_in(leaf, value_set=distinct, skip_nulls=False), pa.int64())
        if codes is None:
            codes, count = leaf_codes, len(distinct)
            continue
        scaled = cast(pa.Array, pc.multiply(codes, pa.scalar(len(distinct), pa.int64())))
        combined = cast(pa.Array, pc.add(scaled, leaf_codes))
        combined_distinct = pc.unique(combined)
        codes = pc.cast(pc.index_in(combined, value_set=combined_distinct), pa.int64())
        count = len(combined_distinct)
    assert codes is not None
    return codes, count


def _struct_leaves(array: pa.Array) -> Iterator[pa.Array]:
    """A leaf read through `pc.struct_field` is null wherever a parent is null."""
    yield pc.is_valid(array)
    for position in range(array.type.num_fields):
        child = pc.struct_field(array, [position])
        if pa.types.is_struct(child.type):
            yield from _struct_leaves(child)
        else:
            yield child


def _min_max(columns: Sequence[str]) -> list[tuple[str, Literal["min", "max"]]]:
    return [*((c, "min") for c in columns), *((c, "max") for c in columns)]


@dataclass
class _ConstantWithinGroups:
    keys: tuple[str, ...]
    targets: tuple[str, ...]
    varied: set[str] = field(default_factory=set)
    _parts: list[pa.Table] = field(default_factory=list)

    def add(self, coded: pa.Table) -> None:
        live = self._live()
        if not live:
            return
        grouped = coded.group_by(list(self.keys)).aggregate(_min_max(live))
        self._record(grouped, live, low="min", high="max")
        self._parts.append(grouped)

    def finish(self) -> set[str]:
        live = self._live()
        if len(self._parts) > 1 and live:
            lows = [f"{t}_min" for t in live]
            highs = [f"{t}_max" for t in live]
            merged = pa.concat_tables(
                [part.select([*self.keys, *lows, *highs]) for part in self._parts]
            )
            aggregations: list[tuple[str, Literal["min", "max"]]] = [
                *((c, "min") for c in lows),
                *((c, "max") for c in highs),
            ]
            grouped = merged.group_by(list(self.keys)).aggregate(aggregations)
            self._record(grouped, live, low="min_min", high="max_max")
        self._parts.clear()
        return self.varied

    def _live(self) -> list[str]:
        return [t for t in self.targets if t not in self.varied]

    def _record(self, grouped: pa.Table, live: Sequence[str], *, low: str, high: str) -> None:
        for target in live:
            if not grouped.column(f"{target}_{low}").equals(grouped.column(f"{target}_{high}")):
                self.varied.add(target)


@dataclass
class _KeyRepeats:
    keys: tuple[str, ...]
    found: bool = False
    _parts: list[pa.Table] = field(default_factory=list)

    def add(self, coded: pa.Table) -> None:
        if self.found:
            return
        distinct = coded.group_by(list(self.keys)).aggregate([])
        if distinct.num_rows < coded.num_rows:
            self.found = True
            self._parts.clear()
            return
        self._parts.append(distinct)

    def finish(self) -> bool:
        if not self.found and len(self._parts) > 1:
            merged = pa.concat_tables(self._parts)
            self.found = merged.group_by(list(self.keys)).aggregate([]).num_rows < merged.num_rows
        self._parts.clear()
        return self.found


def _second_pass_varying(
    frame_chunks: Callable[[], Iterator[TableLike]],
    *,
    books: Mapping[str, dict[object, int]],
    alias: Mapping[str, str],
    candidates_by_pair: Mapping[tuple[str, str], Sequence[str]],
) -> dict[tuple[str, str], frozenset[str]]:
    """Relies on the first pass having filled `books`."""
    trackers = {
        (a, b): _ConstantWithinGroups(
            keys=(alias[a], alias[b]), targets=tuple(alias[c] for c in candidates)
        )
        for (a, b), candidates in candidates_by_pair.items()
    }
    names = tuple(
        dict.fromkeys(
            name for pair, candidates in candidates_by_pair.items() for name in (*pair, *candidates)
        )
    )
    for chunk in frame_chunks():
        coded = _coded_chunk(chunk, names=names, books=books, alias=alias)
        for tracker in trackers.values():
            tracker.add(coded)
    varying: dict[tuple[str, str], frozenset[str]] = {}
    for pair, tracker in trackers.items():
        varied = tracker.finish()
        varying[pair] = frozenset(c for c in candidates_by_pair[pair] if alias[c] in varied)
    return varying


def _stringification_collides(distinct_b: Collection[object], *, index: str) -> bool:
    """Either collision would give `pivot` a duplicate column name."""
    seen_names: set[str] = set()
    for value in distinct_b:
        name = value if isinstance(value, str) else str(value)
        if name == index or name in seen_names:
            return True
        seen_names.add(name)
    return False


def _pivot_feasibility(
    *,
    index: str,
    columns: str,
    distinct_by_column: Mapping[str, Collection[object]],
    dependencies: Mapping[tuple[str, str], bool],
    non_droppable_columns: frozenset[str],
    duplicate_keys: bool,
    varying_columns: frozenset[str],
) -> PivotFeasibility:
    distinct_columns_values = distinct_by_column[columns]

    width = 1 + len(distinct_columns_values)
    cells = len(distinct_by_column[index]) * width

    unique = not duplicate_keys and not _stringification_collides(
        distinct_columns_values, index=index
    )
    homogeneous = all(
        dependencies[(index, c)] for c in non_droppable_columns if c not in (index, columns)
    )

    varying: tuple[tuple[str, int], ...] = tuple(
        (c, len(distinct_by_column[c])) for c in distinct_by_column if c in varying_columns
    )

    return PivotFeasibility(
        index=index,
        columns=columns,
        duplicate_keys=duplicate_keys,
        homogeneous=homogeneous,
        unique=unique,
        width=width,
        cells=cells,
        varying=varying,
    )


def _enrichment_coverage_for_column(
    role_column: str,
    refs_seen: Collection[object],
    resolved: Mapping[str, Mapping[str, str]],
    *,
    fields: Sequence[str],
    parties: Mapping[str, PartyRow],
    datasets: Mapping[object, Collection[object]] | None,
    unresolved: bool = False,
) -> tuple[EnrichmentCoverage, ...]:
    """A ref has `party_kind` only where every layout fills it. With `unresolved`, an uncovered
    graph field is still listed.
    """
    refs = sorted({ref for ref in refs_seen if isinstance(ref, str)})
    if not refs:
        return ()

    def kind_filled(ref: str) -> bool:
        served = datasets[ref] if datasets is not None else (None,)
        pivoted = pivot_party_cell(
            PARTY_KIND_FIELD,
            ref,
            role=role_column,
            parties=parties,
            datasets=[cell for cell in served if isinstance(cell, str)],
        )
        return pivoted is not None and all(
            row_party_cell(
                PARTY_KIND_FIELD,
                ref,
                role=role_column,
                parties=parties,
                period=None,
                provenance=provenance,
            )
            is not None
            for provenance in served
        )

    with_kind = {ref for ref in refs if kind_filled(ref)}

    def has(ref: str, field_name: str) -> bool:
        if field_name == PARTY_KIND_FIELD:
            return ref in with_kind
        return field_name in resolved.get(ref, {})

    coverage: list[EnrichmentCoverage] = []
    for field_name in fields:
        if field_name not in SUPPORTED_ENRICHMENTS or not enrichment_qualifies(
            role_column, field_name
        ):
            continue
        covered_refs = [ref for ref in refs if has(ref, field_name)]
        if not covered_refs and not (unresolved and field_name != PARTY_KIND_FIELD):
            continue
        missing_refs = [ref for ref in refs if not has(ref, field_name)]
        truncated = len(missing_refs) > _MAX_NAMED_MISSING_REFS
        missing = tuple(
            (ref, resolved.get(ref, {}).get("label", ""))
            for ref in missing_refs[:_MAX_NAMED_MISSING_REFS]
        )
        coverage.append(
            EnrichmentCoverage(
                column=role_column,
                field=field_name,
                entities=len(refs),
                covered=len(covered_refs),
                missing=missing,
                truncated=truncated,
            )
        )
    return tuple(coverage)
