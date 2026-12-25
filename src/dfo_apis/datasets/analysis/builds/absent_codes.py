"""The check of a sum over codes that lacks one whose amount is not known.

A derived build reads an input that keeps codes apart with one row for each code, and a step adds
the codes up, directly or after other steps, or over a stored calculation that keeps them apart
(`summed_codes`). Version 1 sums such codes as it reads the input, and refuses a total that lacks
one (`missing_members`) unless the dataset declares that a code with no row counts as zero
(`absent_member_reads_zero`). A dataset whose members report overlapping accounts counts it as zero
only in a year its reporting organisation has data for
(`reporter_checks.ReporterCheck.refuse_unknown_absence`). `check_added_codes` makes the same
checks, with the same code, over the base rows that each step adds: those of the periods, parties
and codes that the steps under it leave.

Version 1 sums no code system that its declaration does not call summable, such as the aid types of
DAC1, so it has no rule for a code that is absent there. Most often there was nothing to report. The
sum is served, and `AbsentCodes` names the codes and the parties without them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN, TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.memberships import CountedRows
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, enrichment_role, levels_of
from dfo_apis.datasets.analysis.builds.lines import VALUE
from dfo_apis.datasets.analysis.runner.requests import PRIMARY_SLOT, SLOTS, ResolvedRoot
from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_apis.datasets.frames.groupby import STAT_VAR_COLUMN, SpliceCheck, roll_up_levels, row_codes
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage, ReporterCheck
from dfo_apis.datasets.render.collapse import KEPT_AXIS_PREFIX, declared_frame_composite
from dfo_apis.datasets.render.reshape import entity_roles
from dfo_data_tools.indexes.code_index.model.composites import component_of, components_splice
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration, summable_axes
from dfo_data_tools.indexes.code_index.views.members import (
    absent_member_reads_zero,
    absent_reads_zero_in,
    overlapping_reporters,
    reports_overlapping_accounts,
)
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.output.reshape import (
    ExpectedPopulation,
    classify_columns,
    groupby_sum,
)
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_COMPARISONS = {
    "gt": pc.greater,
    "gte": pc.greater_equal,
    "lt": pc.less,
    "lte": pc.less_equal,
    "eq": pc.equal,
    "ne": pc.not_equal,
}


@dataclass(frozen=True)
class SummedCodes:
    """One step's sum over codes of a base version: the code systems whose codes it adds up
    (`added`) and those it keeps apart (`kept`), the depth its read rolls each up to (`levels`), and
    what the steps under it leave of the rows, the engine's predicates by the version's columns
    (`predicates`)."""

    added: frozenset[str]
    kept: frozenset[str] = frozenset()
    levels: Mapping[str, int] = field(default_factory=dict)
    predicates: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class AbsentCodes:
    """The codes that a sum lacks (`codes`) and the parties it lacks them for in some year, each a
    member of every role the rows have several of (`parties`), with how many totals lack it."""

    codes: Counter[str] = field(default_factory=Counter)
    parties: Counter[tuple[str, ...]] = field(default_factory=Counter)

    def __bool__(self) -> bool:
        return bool(self.codes)

    def __or__(self, other: AbsentCodes) -> AbsentCodes:
        # Two steps can add the same rows, so the larger count of each stands.
        return AbsentCodes(self.codes | other.codes, self.parties | other.parties)


@dataclass(frozen=True)
class LeftOut:
    """The group totals that the steps of a calculation left out: the `parties` of each role they
    left out somewhere, and the rows its result counts (`counted`), as `Amounts` states them. A sum leaves a total out where
    its members add up to it, and keeps it where they do not, so the rows tell which it was."""

    parties: Mapping[str, frozenset[str]]
    counted: Sequence[CountedRows]

    def taken_from(self, rows: pa.Table, *, cells: Sequence[str]) -> pa.Table:
        """`rows` without those of a total whose cell, by the columns `cells`, none of `counted`
        has."""
        totals = np.zeros(rows.num_rows, dtype=bool)
        for role, parties in self.parties.items():
            if role in rows.column_names:
                of_role = pc.is_in(
                    rows.column(role).cast(pa.string()),
                    value_set=pa.array(sorted(parties), pa.string()),
                )
                totals |= of_role.to_numpy(zero_copy_only=False)
        known = all({*cells} <= {*part.source.column_names} for part in self.counted)
        if not totals.any() or not known:
            return rows
        counted = [part.source.select(cells).take(part.rows) for part in self.counted]
        texts = [
            pa.table({name: table.column(name).cast(pa.string()) for name in cells})
            for table in (rows, *counted)
        ]
        codes = row_codes(pa.concat_tables(texts), list(cells)).to_numpy(zero_copy_only=False)
        held = np.isin(codes[: rows.num_rows], codes[rows.num_rows :])
        return rows.filter(pa.array(held | ~totals))


@dataclass(frozen=True)
class ComputedTree:
    """A computed tree (`run.evaluate.Evaluation.tree`), whose periods are literal, and the roots
    it numbers."""

    tree: Mapping[str, Any]
    roots: Sequence[ResolvedRoot]


def summed_codes(
    computed: ComputedTree, *, stored: Callable[[str], ComputedTree | None]
) -> tuple[dict[str, list[SummedCodes]], frozenset[str]]:
    """The sums over codes that the steps of `computed` make of the rows of each base version, and
    the versions `computed` reads of which a row reaches its result outside those sums. `stored`
    gives the tree of a version that is itself a calculation, `None` for a base version and for one
    that is not known. A step that adds rows chosen by their value, as the first of a rank, adds the
    codes that were chosen, so none is absent."""
    found: dict[str, list[SummedCodes]] = {}

    def add(under: ComputedTree, node: Mapping[str, Any], read: _Read) -> set[str]:
        """Note the sums that a step making `read` of the result of `node` makes, and return the
        versions of `under` with a row there that none of them adds."""
        if "root" not in node:
            below = dict(_below(node, read))
            missed: set[str] = set()
            for slot, child in node["inputs"].items():
                missed |= (
                    add(under, child, below[slot]) if slot in below else _versions(under, child)
                )
            return missed
        root = under.roots[node["root"]]
        version_id = root.dataset.content_version
        if (again := stored(version_id)) is not None:
            return {version_id} if add(again, again.tree, read) else set()
        groupby = root.rendering.get("groupby") or {}
        slots = frozenset(groupby.get("by", ())) - {TIME_PERIOD_COLUMN}
        levels = groupby.get("levels") or {}
        kept = frozenset(name.removeprefix(KEPT_AXIS_PREFIX) for name in read.kept) & slots
        if slots - kept:
            found.setdefault(version_id, []).append(
                SummedCodes(
                    added=slots - kept, kept=kept, levels=levels, predicates=read.predicates
                )
            )
        # A root with no code apart is read as a total, of which these sums say nothing.
        return set() if slots else {version_id}

    def visit(node: Mapping[str, Any]) -> set[str]:
        """Note the sums of every step of `node`, and return the versions with a row that reaches
        its result through none of them."""
        if "root" in node:
            return _versions(computed, node)
        adding = dict(_adding(node["op_spec"]))
        missed: set[str] = set()
        for slot, child in node["inputs"].items():
            below = visit(child)
            if slot in adding:
                below &= add(computed, child, _Read(kept=adding[slot]))
            missed |= below
        return missed

    missed = visit(computed.tree)
    return found, frozenset(missed)


def rows_of_totals(computed: ComputedTree) -> dict[str, list[tuple[Mapping[str, Any], ...]]]:
    """What the steps of `computed` leave of the rows of each version they read as totals, with no
    code apart: the predicates of each way from the result down to one."""
    found: dict[str, list[tuple[Mapping[str, Any], ...]]] = {}

    def visit(node: Mapping[str, Any], read: _Read) -> None:
        if "root" in node:
            root = computed.roots[node["root"]]
            by = (root.rendering.get("groupby") or {}).get("by", ())
            if not {*by} - {TIME_PERIOD_COLUMN}:
                found.setdefault(root.dataset.content_version, []).append(read.predicates)
            return
        op_spec = node["op_spec"]
        if op_spec["verb"] == Verb.RANK:
            # The rows a rank chose are of its years, whatever their values.
            op_spec = {**op_spec, "parameters": {**op_spec["parameters"], "limit": None}}
            read = _among_ranked(op_spec["parameters"], read)
        years = tuple(each for each in read.predicates if each["column"] == TIME_PERIOD_COLUMN)
        below = dict(_below({**node, "op_spec": op_spec}, read))
        for slot, child in node["inputs"].items():
            # Every step matches its two sides in one period.
            visit(child, below.get(slot, _Read(kept=frozenset(), predicates=years)))

    visit(computed.tree, _Read(kept=frozenset()))
    return found


def _versions(under: ComputedTree, node: Mapping[str, Any]) -> set[str]:
    """The versions that `node` of the tree `under` is computed from."""
    if "root" in node:
        return {under.roots[node["root"]].dataset.content_version}
    return {each for child in node["inputs"].values() for each in _versions(under, child)}


@dataclass(frozen=True)
class _Read:
    """What a sum reads of a result: the columns it keeps apart and the predicates its rows pass,
    both by that result's column names."""

    kept: frozenset[str]
    predicates: tuple[Mapping[str, Any], ...] = ()

    def where(self, *predicates: Mapping[str, Any]) -> _Read:
        return replace(self, predicates=(*self.predicates, *predicates))

    def only(self, columns: Collection[str]) -> _Read:
        """This read with the predicates on `columns` alone."""
        return replace(
            self, predicates=tuple(each for each in self.predicates if each["column"] in columns)
        )

    def across(self, names: Mapping[str, str]) -> _Read:
        """This read of one side of a step, whose column of each output column is in `names`."""
        names = {**names, TIME_PERIOD_COLUMN: TIME_PERIOD_COLUMN}
        return _Read(
            kept=frozenset(names[column] for column in self.kept if column in names),
            predicates=tuple(
                {**each, "column": names[each["column"]]}
                for each in self.predicates
                if each["column"] in names
            ),
        )


def _adding(op_spec: Mapping[str, Any]) -> list[tuple[str, frozenset[str]]]:
    """Each input slot of a step whose rows it adds up, with the columns it keeps apart there."""
    verb, parameters = op_spec["verb"], op_spec["parameters"]
    if verb == Verb.AGGREGATE:
        return [(PRIMARY_SLOT, frozenset(parameters["group_by"]))]
    if verb not in (Verb.SHARE_OF, Verb.QUOTIENT_OF):
        return []
    slot = SLOTS[verb][1]
    assert slot is not None
    return [
        (PRIMARY_SLOT, frozenset(parameters.get("numerator_by") or ())),
        (slot, frozenset((parameters.get("denominator_by") or {}).values())),
    ]


def _below(node: Mapping[str, Any], read: _Read) -> list[tuple[str, _Read]]:
    """The input slots of `node` whose rows make those `read` of its result, with what is read
    there. None where the step chose its rows by their value."""
    verb, parameters = node["op_spec"]["verb"], node["op_spec"]["parameters"]
    match verb:
        case Verb.FILTER:
            predicates = parameters["predicates"]
            if any(each["column"] == VALUE for each in predicates):
                return []
            return [(PRIMARY_SLOT, read.where(*map(_by_place, predicates)))]
        case Verb.RANK:
            if parameters.get("limit") is not None:
                return []
            if parameters.get("per_period"):
                # With no limit, its values are positions.
                read = _among_ranked(parameters, read)
            window = [
                _of_period(comparison, parameters[bound])
                for comparison, bound in (("gte", "window_start"), ("lte", "window_end"))
                if parameters.get(bound) is not None
            ]
            return [(PRIMARY_SLOT, read.where(*window))]
        case Verb.GROWTH:
            ends = [parameters["window_start"], parameters["window_end"]]
            return [
                (
                    PRIMARY_SLOT,
                    read.where(
                        {"kind": "category_match", "column": TIME_PERIOD_COLUMN, "values": ends}
                    ),
                )
            ]
        case Verb.AGGREGATE:
            groups = frozenset(parameters["group_by"])
            if TIME_PERIOD_COLUMN not in groups:
                # The year of a value of several, such as a peak, rests on the others.
                read = read.only(groups)
            return [(PRIMARY_SLOT, replace(read, kept=read.kept & groups))]
        case Verb.SHARE_OF | Verb.QUOTIENT_OF:
            columns, pairs = parameters.get("numerator_by"), parameters.get("denominator_by")
        case Verb.JOIN:
            columns = parameters["join_keys"]
            pairs = {**{key: key for key in columns}, **(parameters.get("right_keys") or {})}
        case _:
            pairs = parameters.get("on") or {}
            columns = list(pairs)
    data, other = SLOTS[verb]
    assert other is not None
    sides = [(data, read.across({column: column for column in columns or ()}))]
    # A pooled denominator is a sum of its own, the same for every row.
    return [*sides, (other, read.across(pairs))] if pairs else sides


def _among_ranked(parameters: Mapping[str, Any], read: _Read) -> _Read:
    """What a rank of `parameters` reads for those `read` of its result: every row that a row there
    is ranked among, which are those of its partition and period."""
    return read.only({TIME_PERIOD_COLUMN, *(parameters.get("partition_by") or ())})


def _by_place(predicate: Mapping[str, Any]) -> Mapping[str, Any]:
    """`predicate`, a `place_level` one by the column of its places: no version stores the type
    column that the step reads."""
    if predicate["kind"] != "place_level":
        return predicate
    role = enrichment_role(predicate["column"], roles=TYPED_ROLES)
    return {"kind": "place_level", "column": role, "level": predicate["level"]}


def of_members(
    predicates: Iterable[Mapping[str, Any]],
    rows: pa.Table,
    *,
    types: Callable[[pa.ChunkedArray], pa.ChunkedArray],
) -> tuple[Mapping[str, Any], ...]:
    """`predicates` with each `place_level` one, by the column of its places, as the
    `category_match` of the places of `rows` at that level. `types` gives the type cells of a
    column of places."""

    def at_level(each: Mapping[str, Any]) -> Mapping[str, Any]:
        if each["kind"] != "place_level" or each["column"] not in rows.column_names:
            return each
        refs = pa.chunked_array([rows.column(each["column"]).unique()])
        cells = cast("list[str]", types(refs).to_pylist())
        kept = [
            ref
            for ref, cell in zip(refs.to_pylist(), cells, strict=True)
            if each["level"] in levels_of(cell)
        ]
        return {"kind": "category_match", "column": each["column"], "values": kept}

    return tuple(map(at_level, predicates))


def _of_period(comparison: str, period: str) -> dict[str, Any]:
    return {
        "kind": "ordered_threshold",
        "column": TIME_PERIOD_COLUMN,
        "op": comparison,
        "value": period,
    }


def passes(rows: pa.Table, predicates: Iterable[Mapping[str, Any]]) -> pa.ChunkedArray:
    """Whether each of `rows` passes each of the engine's `predicates` on a column of text they
    have, a `place_level` one stated by its members (`of_members`)."""
    passed = pa.chunked_array([pa.repeat(pa.scalar(True), rows.num_rows)])
    for each in predicates:
        if each["column"] not in rows.column_names:
            continue
        cells = rows.column(each["column"]).cast(pa.string())
        if each["kind"] == "category_match":
            kept = pc.is_in(cells, value_set=pa.array(each["values"], pa.string()))
        else:
            kept = _COMPARISONS[each["op"]](cells, pa.scalar(str(each["value"])))
        passed = cast("pa.ChunkedArray", pc.and_(passed, cast("pa.ChunkedArray", kept)))
    # A cell with no value passes nothing.
    return cast("pa.ChunkedArray", pc.is_in(passed, value_set=pa.array([True])))


def _selected(predicates: Iterable[Mapping[str, Any]]) -> dict[str, frozenset[str]]:
    """The codes that `predicates` leave of each code system they name."""
    selected: dict[str, frozenset[str]] = {}
    for each in predicates:
        if each["column"].startswith(KEPT_AXIS_PREFIX):
            system = each["column"].removeprefix(KEPT_AXIS_PREFIX)
            codes = frozenset(each["values"])
            selected[system] = codes & selected.get(system, codes)
    return selected


def differing_systems(refs: Iterable[str], code_index: CodeIndex) -> frozenset[str]:
    """The code systems of which the statistical variables `refs` have different codes, so a total
    of their amounts adds those codes."""
    rows = [row for ref in refs if (row := code_index.statvar_by_dcid(_bare(ref))) is not None]
    return frozenset(
        system
        for system in code_index.declarations
        if len({row.constraint_properties.get(system) for row in rows}) > 1
    )


def may_lack_a_code(index: CodeIndex, dataset: str | None) -> bool:
    """Whether a total of `dataset`, or of one not known, can lack a code of unknown amount: unless
    it counts every code with no row as zero."""
    return not absent_member_reads_zero(index, dataset) or reports_overlapping_accounts(
        index, dataset
    )


def check_added_codes(
    frame: Frame,
    sums: Iterable[SummedCodes],
    *,
    code_index: CodeIndex,
    coverage: MemberCoverage | None,
    resolved: Iterable[str] = (),
    left_out: LeftOut | None = None,
) -> AbsentCodes:
    """Check each of `sums` over the rows it adds of the stored `frame` of a base version, against
    the release's `coverage`. `resolved` names the `dcid:` statistical variables its definition
    resolved to, so one with no row in any year is missed as well. Returns the codes absent from
    the sums over a code system that is not declared summable, without the group totals `left_out`
    of them.

    Raises:
        RollupNotSummableError: A total lacks a code, and the dataset does not say that it counts as
            zero there.
    """
    table = frame.table
    plan = build_decode_plan(frame, index=code_index, extra_refs=resolved)
    absent = AbsentCodes()
    if plan is None:
        return absent
    provenances = [ref for ref in table.column(PROVENANCE_COLUMN).unique().to_pylist() if ref]
    dataset = next(iter(provenances), None)
    if not may_lack_a_code(code_index, dataset):
        return absent
    reads_zero = absent_member_reads_zero(code_index, dataset)
    if reads_zero and REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return absent
    summable = summable_axes(code_index.declarations)
    composite = declared_frame_composite(code_index, provenances)
    cells = [*entity_roles(frame_entity_columns(table.column_names)), TIME_PERIOD_COLUMN]
    for each in sums:
        rows = table.filter(passes(table, each.predicates))
        selected = _selected(each.predicates)
        lookup = roll_up_levels(plan.lookup, index=code_index, levels=each.levels)
        if not each.added <= summable:
            if not reads_zero:
                counted = rows.select([STAT_VAR_COLUMN, *cells])
                absent |= _absent(
                    counted if left_out is None else left_out.taken_from(counted, cells=cells),
                    each,
                    selected=selected,
                    lookup=lookup,
                    composite=composite,
                    code_index=code_index,
                )
            continue
        if not reads_zero:
            _refuse_any_absent(
                rows.select([STAT_VAR_COLUMN, *cells]),
                kept=sorted(each.kept),
                selected=selected,
                lookup=lookup,
                composite=composite,
                code_index=code_index,
            )
            continue
        assert dataset is not None
        check = ReporterCheck(
            cell_columns=cells,
            members=lookup,
            lookup=lookup,
            kept_code_systems=sorted(each.kept),
            selection=selected or None,
            reads_zero=partial(
                absent_reads_zero_in,
                code_index,
                dataset,
                held_years=None if coverage is None else _held_years(coverage),
            ),
            coverage=coverage,
            member_provenances=code_index.provenances_of(dataset),
            overlapping=overlapping_reporters(code_index),
        )
        check.note(
            rows.column(STAT_VAR_COLUMN),
            rows.column(REPORTING_ORGANISATION_COLUMN),
            rows.select(cells),
        )
        check.refuse_unknown_absence()
    return absent


def _absent(
    rows: pa.Table,
    summed: SummedCodes,
    *,
    selected: Mapping[str, frozenset[str]],
    lookup: Mapping[str, Mapping[str, str]],
    composite: CompositeDeclaration | None,
    code_index: CodeIndex,
) -> AbsentCodes:
    """The codes that the totals of `summed` over `rows` lack. A total is a cell of `rows` with the
    codes of each system kept apart, and one of a spliced `composite` expects the variables of the
    component that serves its year alone."""
    splices = composite is not None and components_splice(composite)
    expected: dict[tuple[str | None, ...], list[str]] = {}
    for ref, codes in sorted(lookup.items()):
        if all(codes.get(system) in chosen for system, chosen in selected.items()):
            row = code_index.statvar_by_dcid(_bare(ref))
            component = (
                component_of(composite, row)
                if composite is not None and splices and row is not None
                else None
            )
            key = (component, *(codes.get(system) for system in sorted(summed.kept)))
            expected.setdefault(key, []).append(ref)
    roles = [
        name for name in rows.column_names if name not in (STAT_VAR_COLUMN, TIME_PERIOD_COLUMN)
    ]
    several = [name for name in roles if pc.count_distinct(rows.column(name)).as_py() > 1]
    # The parties of a total are those that tell it from the others, or the last where none does.
    named = several or roles[-1:]
    cells = row_codes(rows, [*roles, TIME_PERIOD_COLUMN]).to_numpy(zero_copy_only=False)
    _, first = np.unique(cells, return_index=True)
    known = cells[first]
    refs = rows.column(STAT_VAR_COLUMN).cast(pa.string())
    found = AbsentCodes()
    for group in expected.values():
        if len(group) < 2:
            continue
        held = {ref: np.unique(cells[_positions(refs, ref)]) for ref in group}
        totals = np.unique(np.concatenate(list(held.values())))
        differing = [
            system
            for system in sorted(summed.added)
            if len({lookup[ref].get(system) for ref in group}) > 1
        ]
        for ref in group:
            lacking = np.setdiff1d(totals, held[ref], assume_unique=True)
            if not len(lacking):
                continue
            for system in differing:
                code = lookup[ref].get(system)
                if code is not None and code_index.code_by_dcid(code) is not None:
                    found.codes[_bare(code)] += len(lacking)
            parties = rows.select(named).take(first[np.searchsorted(known, lacking)])
            found.parties.update(
                zip(*(parties.column(name).to_pylist() for name in named), strict=True)
            )
    return found


def _positions(refs: pa.ChunkedArray, ref: str) -> np.ndarray:
    return pc.equal(refs, pa.scalar(ref)).to_numpy(zero_copy_only=False)


def _bare(ref: str) -> str:
    return ref.removeprefix("dcid:")


def _refuse_any_absent(
    rows: pa.Table,
    *,
    kept: Sequence[str],
    selected: Mapping[str, frozenset[str]],
    lookup: Mapping[str, Mapping[str, str]],
    composite: CompositeDeclaration | None,
    code_index: CodeIndex,
) -> None:
    """Refuse a sum over the `selected` codes of `rows` that keeps the code systems `kept` apart,
    where one of its totals lacks a statistical variable. `rows` has the `stat_var` of each row and
    the columns that tell one total from another beside the kept codes. A cell of a spliced
    `composite` has the variables of the one component that serves its year."""
    cells = [name for name in rows.column_names if name != STAT_VAR_COLUMN]
    if composite is not None and components_splice(composite):
        splice = SpliceCheck(
            composite,
            index=code_index,
            cell_columns=cells,
            members=lookup,
            lookup=lookup,
            kept_code_systems=kept,
            missing_reads_zero=False,
            selection=selected or None,
        )
        splice.note(rows.column(STAT_VAR_COLUMN), rows.select(cells))
        splice.refuse_missing()
        return
    # The codes each variable of the sum has on the kept axes.
    members = {
        ref: tuple(codes.get(system) for system in kept)
        for ref, codes in lookup.items()
        if all(codes.get(system) in chosen for system, chosen in selected.items())
    }
    kept_columns = [f"{STAT_VAR_COLUMN}_{system}" for system in kept]
    held = rows.group_by([STAT_VAR_COLUMN, *cells], use_threads=False).aggregate([])
    columns = (STAT_VAR_COLUMN, *cells, *kept_columns, VALUE)
    groupby_sum(
        ReshapeTable(
            columns=columns,
            rows=tuple(
                (ref, *cell, *members[ref], 0.0)
                for ref, *cell in zip(
                    *(held.column(name).to_pylist() for name in (STAT_VAR_COLUMN, *cells)),
                    strict=True,
                )
                if ref in members
            ),
        ),
        axis=STAT_VAR_COLUMN,
        classification=classify_columns(columns),
        summable_axes=frozenset({STAT_VAR_COLUMN}),
        expected_population=ExpectedPopulation(
            columns=(STAT_VAR_COLUMN, *kept_columns),
            members=frozenset((ref, *codes) for ref, codes in members.items()),
        ),
    )


def _held_years(coverage: MemberCoverage) -> Any:
    return lambda provenance: coverage.index().provenance_years(provenance)


__all__ = [
    "AbsentCodes",
    "ComputedTree",
    "LeftOut",
    "SummedCodes",
    "check_added_codes",
    "differing_systems",
    "may_lack_a_code",
    "of_members",
    "passes",
    "rows_of_totals",
    "summed_codes",
]
