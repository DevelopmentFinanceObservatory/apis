"""Ratio families whose role classes divide by role twins of one denominator, read from listed rows
alone.

IDS publishes a ratio as one `StatVar` per role set over different denominators, so the classes have
distinct five-tuples. The export guarantees every `StatVar` of a listed five-tuple is indexed, so
the mapping reads no recall.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import permutations
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.shared import per_index

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow
    from dfo_data_tools.indexes.statvar_members.types import FiveTuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RatioClass:
    five_tuple: FiveTuple
    roles: tuple[str, ...]
    rows: tuple[StatVarRow, ...]

    @property
    def denominator(self) -> str:
        denominator = self.five_tuple.measurement_denominator
        assert denominator is not None, "a ratio class divides by a StatVar"
        return denominator


@dataclass(frozen=True, slots=True)
class RatioTwins:
    """The base class first, then by role count. Each other class divides by the base's denominator
    broken down by the roles it adds.
    """

    classes: tuple[RatioClass, ...]

    @property
    def base(self) -> RatioClass:
        return self.classes[0]

    def class_of(self, roles: Sequence[str]) -> RatioClass | None:
        wanted = frozenset(roles)
        return next((c for c in self.classes if frozenset(c.roles) == wanted), None)


type _BucketKey = tuple[FiveTuple, FiveTuple, frozenset[tuple[str, str]]]


@per_index
def ratio_twins(index: CodeIndex) -> Mapping[FiveTuple, RatioTwins]:
    """Every class five-tuple of a ratio family, mapped to its family.

    A bucket of at least two classes forms one when no class has an index family, each class
    declares one distinct role set, denominator roles nest exactly as class roles do, one class's
    roles sit inside all others (the base), and one set of provenances stores every row, since
    source scope is read from the base's rows. A failing bucket is logged once and left out.
    """
    rows_by_five_tuple: dict[FiveTuple, list[StatVarRow]] = defaultdict(list)
    for five_tuple, listed in index.listed_by_five_tuple.items():
        if five_tuple.measurement_denominator is not None and not five_tuple.denominator_unresolved:
            rows_by_five_tuple[five_tuple].extend(listed)
    for row in index.statvars:
        if (five_tuple := row_five_tuple(row)) in rows_by_five_tuple:
            rows_by_five_tuple[five_tuple].append(row)

    buckets: dict[_BucketKey, list[FiveTuple]] = defaultdict(list)
    for five_tuple in rows_by_five_tuple:
        denominator = index.statvar_by_dcid(five_tuple.measurement_denominator or "")
        if denominator is None:
            continue
        key = (
            replace(five_tuple, measurement_denominator=None),
            row_five_tuple(denominator),
            frozenset(denominator.constraint_properties.items()),
        )
        buckets[key].append(five_tuple)

    entries: dict[FiveTuple, RatioTwins] = {}
    for five_tuples in buckets.values():
        if len(five_tuples) < 2:
            continue
        twins, failed = _validated(index, five_tuples, rows_by_five_tuple)
        if twins is None:
            denominators = sorted(str(f.measurement_denominator) for f in five_tuples)
            logger.info(
                "code index: the ratios dividing by %s are no ratio family (%s); each derives "
                "its own shape",
                ", ".join(denominators),
                failed,
                extra={"denominators": denominators, "failed": failed},
            )
            continue
        entries.update((c.five_tuple, twins) for c in twins.classes)
    return entries


def _validated(
    index: CodeIndex,
    five_tuples: Sequence[FiveTuple],
    rows_by_five_tuple: Mapping[FiveTuple, Sequence[StatVarRow]],
) -> tuple[RatioTwins | None, str]:
    provenances = {frozenset(row.datasets) for f in five_tuples for row in rows_by_five_tuple[f]}
    if len(provenances) != 1:
        return None, "the classes' rows are held by different provenances"
    classes: list[RatioClass] = []
    denominator_roles: dict[FiveTuple, frozenset[str]] = {}
    for five_tuple in five_tuples:
        if index.families_by_five_tuple.get(five_tuple):
            return None, "a class five-tuple has an index family"
        denominator = index.statvar_by_dcid(five_tuple.measurement_denominator or "")
        if denominator is None or not denominator.observation_properties:
            return None, "a denominator is no role-bearing index row"
        denominator_roles[five_tuple] = frozenset(denominator.observation_properties)
        rows = tuple(row for row in rows_by_five_tuple[five_tuple] if row.observation_properties)
        if not rows or len({frozenset(row.observation_properties) for row in rows}) != 1:
            return None, "a class declares no role set or more than one"
        classes.append(
            RatioClass(five_tuple=five_tuple, roles=rows[0].observation_properties, rows=rows)
        )

    roles = {c.five_tuple: frozenset(c.roles) for c in classes}
    if len(set(roles.values())) != len(classes):
        return None, "two classes declare one role set"
    for first, second in permutations(classes, 2):
        nests = denominator_roles[first.five_tuple] < denominator_roles[second.five_tuple]
        if nests != (roles[first.five_tuple] < roles[second.five_tuple]):
            return None, "classes order unlike their denominators"
        added = denominator_roles[second.five_tuple] - denominator_roles[first.five_tuple]
        if nests and added != roles[second.five_tuple] - roles[first.five_tuple]:
            return None, "classes order unlike their denominators"

    classes.sort(key=lambda c: (len(c.roles), sorted(c.roles)))
    base = frozenset(classes[0].roles)
    if not all(base < frozenset(c.roles) for c in classes[1:]):
        return None, "no class's roles sit inside every other's"
    return RatioTwins(classes=tuple(classes)), ""


__all__ = ["RatioClass", "RatioTwins", "ratio_twins"]
