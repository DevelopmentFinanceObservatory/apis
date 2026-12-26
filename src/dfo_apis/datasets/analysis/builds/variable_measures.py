"""Which statistical variables are of one measure, and so may be added.

A measure is what a variable states beside its codes. Gross and net disbursements are two
measures. The parts of a composite are of unlike measures by its declaration, so this rule applies
to each part separately.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import pyarrow.compute as pc
from dfo_frame_grammar import Frame

from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
)
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
)
from dfo_data_tools.indexes.code_index.model.composites import component_of
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN


def measures_apart(
    refs: Iterable[str], index: CodeIndex, *, parts_of: Frame | None = None
) -> list[list[str]]:
    """The statistical variables `refs` that may be added, a list for each measure. The parts of a
    composite that `parts_of` has rows of are of unlike measures by its declaration and serve cells
    of their own, so the first measure of each is in the first list, and so on."""
    found: dict[object, list[dict[str, str | None]]] = {}
    lists: list[list[str]] = [[]]
    for ref, part, measure in measure_of_each(refs, index, parts_of=parts_of):
        held = found.setdefault(part, [])
        if measure is None:
            # The sum refuses it, and `_summed_as` names it.
            lists[0].append(ref)
            continue
        if measure not in held:
            held.append(measure)
        number = held.index(measure)
        lists += [[] for _ in range(number + 1 - len(lists))]
        lists[number].append(ref)
    return lists


def two_measures(
    stands_for: Iterable[Iterable[str]], index: CodeIndex, *, parts_of: Frame
) -> dict[str, Any] | None:
    """The first `property` that the statistical variables of two names of `parts_of` differ in
    beside their codes, with the two `variables` and the `values` they state of it, `None` for one
    that states none. Variables that differ so, as gross and net do, are of two measures, which no
    sum may add. `stands_for` gives the variables of each name, which a sum has added already. Each
    part of a composite is checked separately."""
    first: dict[object, _Measured] = {}
    for refs in stands_for:
        held: dict[object, _Measured] = {}
        for ref, part, measure in measure_of_each(refs, index, parts_of=parts_of):
            if measure is not None:
                held.setdefault(part, []).append((ref, measure))
        for part, mine in held.items():
            if found := _unlike(first.setdefault(part, mine), mine):
                return found
    return None


type _Measured = list[tuple[str, dict[str, str | None]]]


def _unlike(ones: _Measured, others: _Measured) -> dict[str, Any] | None:
    """What `two_measures` states of `ones` and `others`, `None` where they have the same
    measures."""
    for mine, theirs, swapped in ((others, ones, False), (ones, others, True)):
        for ref, measure in mine:
            if any(measure == other for _, other in theirs):
                continue
            other, held = theirs[0]
            pair = [(other, held), (ref, measure)]
            (one, its), (two, twos) = reversed(pair) if swapped else pair
            key = next(key for key in {**its, **twos} if its.get(key) != twos.get(key))
            return {
                "property": key,
                "variables": [bare_dcid(one), bare_dcid(two)],
                "values": [its.get(key), twos.get(key)],
            }
    return None


# What the name of a result starts with, where the name of a statistical variable does not: that of
# a dataset, of a step, and of a stored step (`output_digest.minted_variable_names`).
_RESULTS = ("spec_", "ops_", "mv_")


def names_a_result(ref: str) -> bool:
    return bare_dcid(ref).startswith(_RESULTS)


def measure_of_each(
    refs: Iterable[str], index: CodeIndex, *, parts_of: Frame | None
) -> Iterator[tuple[str, object, dict[str, str | None] | None]]:
    """Each of the statistical variables `refs` in order, the part it serves of a composite that
    `parts_of` has rows of, and what it measures beside its codes, `None` for one `index` has no row
    for."""
    provenances = () if parts_of is None else distinct_cells(parts_of.table, PROVENANCE_COLUMN)
    composites = [each for each in COMPOSITES if each.provenance in provenances]
    codes = index.declarations.keys()
    for ref in sorted(refs):
        if (row := index.statvar_by_dcid(bare_dcid(ref))) is None:
            yield ref, None, None
            continue
        stated = {key: code for key, code in row.constraint_properties.items() if key not in codes}
        yield (
            ref,
            tuple(component_of(composite, row) for composite in composites),
            {
                "population_type": row.population_type,
                "measured_property": row.measured_property,
                "stat_type": row.stat_type,
                "measurement_qualifier": row.measurement_qualifier,
                "measurement_denominator": row.measurement_denominator,
                **stated,
            },
        )


def unsummable_codes(frame: Frame, index: CodeIndex) -> str | None:
    """The first code column of which the statistical variables of `frame` state several codes,
    where its codes are not declared to add up."""
    stated: dict[str, set[str]] = {}
    for ref in distinct_cells(frame.table, STAT_VAR_WORD):
        if (row := index.statvar_by_dcid(bare_dcid(ref))) is not None:
            for column, code in row.constraint_properties.items():
                stated.setdefault(column, set()).add(code)
    return next(
        (
            column
            for column in sorted(stated.keys() & index.declarations.keys())
            if len(stated[column]) > 1 and not index.declarations[column].summable
        ),
        None,
    )


def unindexed(frame: Frame, index: CodeIndex) -> list[str]:
    """The statistical variables of `frame` that `index` has no row for, and those that state a
    code it has no row for."""
    return [
        bare_dcid(ref)
        for ref in distinct_cells(frame.table, STAT_VAR_WORD)
        if (row := index.statvar_by_dcid(bare_dcid(ref))) is None
        or any(
            index.code_by_dcid(code) is None
            for system, code in row.constraint_properties.items()
            if system in index.declarations
        )
    ]


def distinct_cells(table: Any, column: str) -> tuple[str, ...]:
    if column not in table.column_names:
        return ()
    return tuple(sorted(filter(None, pc.unique(table.column(column)).to_pylist())))


__all__ = [
    "distinct_cells",
    "measure_of_each",
    "measures_apart",
    "names_a_result",
    "two_measures",
    "unindexed",
    "unsummable_codes",
]
