"""Which statistical variables are of one measure, and so may be added. A measure is what a variable
states beside its codes, and each part of a composite is checked separately.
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
    """The variables that may be added, a list for each measure. The parts of a composite serve
    cells of their own, so the first measure of each is in the first list, and so on.
    """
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
    """The first `property` in which the variables of two names of `parts_of` differ beside their
    codes, with the `variables` and `values`, or `None`.
    """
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


# What the name of a result starts with, and no statistical variable's does.
_RESULTS = ("spec_", "ops_", "mv_")


def names_a_result(ref: str) -> bool:
    return bare_dcid(ref).startswith(_RESULTS)


def measure_of_each(
    refs: Iterable[str], index: CodeIndex, *, parts_of: Frame | None
) -> Iterator[tuple[str, object, dict[str, str | None] | None]]:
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
    """Also those that state a code `index` has no row for."""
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
