"""The origin catalogue's DFO half, read from a release: each DFO variable's arcs and the
family summaries of the DFO variables.

The catalogue job reads both from Spanner (`dfo_data_tools.indexes.origin_catalogue.build.arc_reads.read_dfo_arcs`): a DFO
variable has observations in Spanner and a `typeOf StatisticalVariable` declaration.
Its arcs are its `Edge` rows with each target as its `Node` row gives it
(`dfo_data_tools.indexes.origin_catalogue.tables.arc_tables.spanner_wire_arcs`). A release copies those rows. `series` stores
the variables with observations, `edges` every edge of each (less the predicates the mixer
never returns, which no served read shows), and `nodes` the row of every target. A target
DFO's Spanner has no row for is a base Data Commons node, which the job names from our mixer
and the release includes as an `authored` row recorded from the same read
(`dfo_data_tools.release.parts.authored`). So the DFO table and summaries read here are the job's for the
same import.

`ReleaseService` builds the view as a release opens, or takes the served release's view when
both releases have the same `series`, `edges` and `nodes` parts
(`dfo_data_tools.release.serving.service.ViewReuse`), and it is on the `Release`.
`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.CatalogueSnapshot` reads it through `served_origin` for the DFO
variables' arcs and joins its summaries to the catalogue's base ones.

The view also has the release's `ReleaseGraphReader`, built once as the release opens, which
`dfo_data_tools.indexes.statvar_members.cache.MemberEnumerator` walks in place of the graph for a family in the release
(`ReleaseOrigin.holds_family`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.origin_catalogue.build.arc_reads import DFO_VARIABLE_TYPE
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    ArcTablesBuilder,
    SpannerNode,
    spanner_wire_arcs,
)
from dfo_data_tools.indexes.origin_catalogue.tables.families import (
    FamilyKey,
    FamilySummary,
    base_without,
    summarise_table,
)
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import dense_keys
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from dfo_data_tools.release.format import LoadedRelease
from dfo_data_tools.release.parts.dfo import ReleaseGraphReader
from dfo_data_tools.release.parts.platform import PlatformRefusal
from dfo_data_tools.release.serving.views import ViewBuild, ViewRefused, view_build

if TYPE_CHECKING:
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
    from dfo_data_tools.indexes.statvar_members.types import FiveTuple

_TYPE_OF: Final[str] = "typeOf"
# Catalogue builds `ReleaseOrigin.base_families_without_dfo` keeps: the served one and the one
# replacing it while a republish rolls out, and two more.
_BASE_WITHOUT_DFO_BUILDS: Final[int] = 4


@dataclass(frozen=True, eq=False)
class ReleaseOrigin:
    """A release's DFO variables, each with its arc rows in dcid order (`arcs`), and the
    summary of each family of them (`families`), as the catalogue job's `dfo` arc table and
    `dfo_data_tools.indexes.origin_catalogue.tables.families.summarise_table` over it give them. `reader` answers graph reads
    over the DFO variables' edges and the nodes those edges join."""

    arcs: Mapping[str, tuple[UnArc, ...]]
    families: Mapping[FamilyKey, FamilySummary]
    reader: ReleaseGraphReader
    # `base_families_without_dfo` of the `_BASE_WITHOUT_DFO_BUILDS` catalogue builds read
    # last. The view lives as long as the releases that take it over
    # (`dfo_data_tools.release.serving.service.ViewReuse`), across catalogue republishes.
    _base_without_dfo: LruMemo[str, Mapping[FamilyKey, FamilySummary | None]] = field(
        default_factory=lambda: LruMemo(_BASE_WITHOUT_DFO_BUILDS), init=False, repr=False
    )

    def base_families_without_dfo(
        self,
        build_id: str,
        *,
        base: Mapping[str, tuple[UnArc, ...]],
        families: Mapping[FamilyKey, FamilySummary],
    ) -> Mapping[FamilyKey, FamilySummary | None]:
        """Catalogue build `build_id`'s base summaries, `families` over its `base` arc table,
        again for each family a base variable this release lists as DFO belongs to, without
        those variables (`dfo_data_tools.indexes.origin_catalogue.tables.families.base_without`). Computed once per build while
        the build is among the last `_BASE_WITHOUT_DFO_BUILDS` read."""
        found = self._base_without_dfo.get(build_id)
        if found is None:
            found = base_without(
                base, families, dropped=[dcid for dcid in self.arcs if dcid in base]
            )
            self._base_without_dfo.put(build_id, found)
        return found

    def holds_family(self, five_tuple: FiveTuple, *, catalogue: Catalogue) -> bool:
        """Whether a member walk of `five_tuple`'s family reads `reader` in place of the graph.

        The family is the release's when the release has a DFO variable of the five-tuple, in
        either role class, and `catalogue`'s row for each role class (`Catalogue.held_family`,
        which joins the release's DFO members to the build's base and UN ones) has no member
        beyond the release's. A family with a base or UN member the catalogue lists is walked on
        the graph whole.

        A walk over `reader` finds the members a graph walk finds only when no base Data Commons
        variable the catalogue does not list shares the five-tuple, and no DFO
        StatisticalVariable without observations, which the release leaves out and the mixer
        serves, belongs to the family. Serving checks neither. The builder's gate
        (`dfo_data_tools.release.jobs.gate.check_blind_spots`) counts both: it fails a release with such a DFO
        variable in a family it lists, and, since it does not read the catalogue, publishes a
        release whose five-tuple a variable outside it shares with a notice."""
        held = False
        for role_bearing in (False, True):
            key = FamilyKey(
                five_tuple.population_type or "",
                five_tuple.measured_property or "",
                five_tuple.stat_type or "",
                five_tuple.measurement_qualifier,
                five_tuple.measurement_denominator,
                five_tuple.denominator_unresolved,
                role_bearing,
            )
            released = self.families.get(key)
            row = catalogue.held_family(key)
            if row is not None and (released is None or row.members != released.members):
                return False
            held = held or released is not None
        return held


def origin_view(*, series: pa.Table, edges: pa.Table, nodes: pa.Table) -> ReleaseOrigin:
    """The `ReleaseOrigin` of the `series`, `edges` and `nodes` parts. Raises `ViewRefused`
    for a target whose `Node` row is neither an entity nor a literal
    (`dfo_data_tools.indexes.origin_catalogue.tables.arc_tables.spanner_wire_target`)."""
    # Unique before decoding: the `series` column has millions of observation-group rows.
    observed = set(cast("list[str]", series["variable_measured"].unique().to_pylist()))
    subjects, predicates, objects = (
        _Column.of(edges[name]) for name in ("subject_id", "predicate", "object_id")
    )
    typed = (predicates.codes == predicates.code(_TYPE_OF)) & (
        objects.codes == objects.code(DFO_VARIABLE_TYPE)
    )
    variables = [
        code for code in np.unique(subjects.codes[typed]) if subjects.values[code] in observed
    ]
    held = np.isin(subjects.codes, variables)

    # Each edge once, however many provenances assert it, in subject, predicate and object order.
    _, asserted = dense_keys(
        [column.codes[held] for column in (subjects, predicates, objects)],
        [len(column.values) for column in (subjects, predicates, objects)],
    )
    named = pa.array([objects.values[code] for code in np.unique(objects.codes[held])], pa.string())
    targets = _target_nodes(nodes, named)

    try:
        table = _arc_table(asserted, subjects, predicates, objects, targets)
    except ValueError as exc:
        raise ViewRefused(f"the origin view does not build: {exc}") from exc
    # The walk reads only families whose every member is a DFO variable, so the reader has
    # their edges and the nodes those edges join.
    ends = pa.concat_arrays(
        [pa.array([subjects.values[code] for code in variables], pa.string()), named]
    )
    try:
        reader = ReleaseGraphReader(
            edges=edges.filter(pa.array(held)),
            nodes=nodes.filter(pc.is_in(nodes["subject_id"], value_set=ends)),
        )
    except PlatformRefusal as exc:
        raise ViewRefused(f"the origin view does not build: {exc}") from exc
    return ReleaseOrigin(arcs=table, families=summarise_table(table), reader=reader)


def _arc_table(
    asserted: np.ndarray,
    subjects: _Column,
    predicates: _Column,
    objects: _Column,
    targets: Mapping[str, SpannerNode],
) -> dict[str, tuple[UnArc, ...]]:
    """The arc rows of each subject of `asserted`, the distinct (subject, predicate, object)
    codes in order, as `ArcTablesBuilder.add` gives them for the subject's `->*` answer.
    Variables share (predicate, object) pairs, so each distinct pair's row is built once.
    Raises `ArcTablesError` for a target `spanner_wire_arcs` refuses."""
    pair_of_row, pairs = dense_keys(
        [asserted[:, 1], asserted[:, 2]], [len(predicates.values), len(objects.values)]
    )
    builder = ArcTablesBuilder()
    arcs: list[UnArc] = []
    for predicate, target in pairs.tolist():
        node = objects.values[target]
        wire = spanner_wire_arcs({predicates.values[predicate]: [node]}, targets)
        builder.add("dfo", node, wire)
        arcs.extend(builder.table("dfo")[node])

    # A subject has one row for each predicate and target `dcid` or `value`, the first in
    # object order: two literal nodes can have one value.
    targeted: dict[tuple[str, str | None], int] = {}
    target_of_pair = [
        targeted.setdefault((arc.property, arc.dcid or arc.value), pair)
        for pair, arc in enumerate(arcs)
    ]
    rows: dict[int, dict[int, UnArc]] = {}
    for subject, pair in zip(asserted[:, 0].tolist(), pair_of_row.tolist(), strict=True):
        rows.setdefault(subject, {}).setdefault(target_of_pair[pair], arcs[pair])
    return {subjects.values[subject]: tuple(held.values()) for subject, held in rows.items()}


@dataclass(frozen=True)
class _Column:
    """An `edges` column as each row's code into `values`, its distinct values in sorted
    order, so a value is decoded once however many rows have it and codes order as values."""

    codes: np.ndarray
    values: list[str]

    @staticmethod
    def of(column: pa.ChunkedArray) -> _Column:
        array = column.combine_chunks()
        encoded = cast(
            "pa.DictionaryArray",
            array if pa.types.is_dictionary(array.type) else array.dictionary_encode(),
        )
        ordered = encoded.dictionary.take(pc.array_sort_indices(encoded.dictionary))
        rank = pc.index_in(encoded.dictionary, value_set=ordered).to_numpy()
        return _Column(
            codes=rank[encoded.indices.to_numpy(zero_copy_only=False)],
            values=cast("list[str]", ordered.to_pylist()),
        )

    def code(self, value: str) -> int:
        """`value`'s code, or -1, which no row has, for a value no row has."""
        try:
            return self.values.index(value)
        except ValueError:
            return -1


def _target_nodes(nodes: pa.Table, wanted: pa.Array) -> dict[str, SpannerNode]:
    """The `SpannerNode` of each `wanted` id, as the job reads it. A Spanner row is taken as
    it is. An `authored` row stands for the mixer's answer the job reads for a target with no
    Spanner row: an entity, its dcid as its value, when it has types, else a literal when it
    has a value. One with neither is left out, so it answers by its dcid alone, as `->*`
    answers an untyped node."""
    rows = nodes.filter(pc.is_in(nodes["subject_id"], value_set=wanted))
    found: dict[str, SpannerNode] = {}
    for subject, name, types, value, authored in zip(
        *(rows[column].to_pylist() for column in ("subject_id", "name", "types", "value")),
        rows["authored"].to_pylist(),
        strict=True,
    ):
        kinds = tuple(types or ())
        if not authored:
            found[subject] = SpannerNode(value=value or None, name=name or None, types=kinds)
        elif kinds:
            found[subject] = SpannerNode(value=subject, name=name or None, types=kinds)
        elif value:
            found[subject] = SpannerNode(value=value, name=None, types=())
    return found


def origin_view_build(loaded: LoadedRelease) -> ViewBuild[ReleaseOrigin]:
    """`origin_view` over a published release, keyed on its `series`, `edges` and `nodes`
    parts (`dfo_data_tools.release.serving.views.view_build`). Raises `ViewRefused` for a release that lacks a
    part the view reads."""
    try:
        series, edges, nodes = (loaded.tables[name] for name in ("series", "edges", "nodes"))
    except KeyError as exc:
        raise ViewRefused(f"the release holds no {exc.args[0]} part") from exc
    return view_build(loaded, origin_view, series=series, edges=edges, nodes=nodes)


def release_origin(loaded: LoadedRelease) -> ReleaseOrigin:
    """`origin_view_build`'s view, built."""
    return origin_view_build(loaded)()


__all__ = ["ReleaseOrigin", "origin_view", "origin_view_build", "release_origin"]
