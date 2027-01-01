"""What the core cases cover, and which core cases are redundant.

Core needs `CORE_COVERAGE` cases per item, so that one flaky case cannot hide a regression alone.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from search.eval.cases import Case, _expanded_expect, ineligibility
from search.eval.run_record import answerability

CORE_COVERAGE = 2
REDUNDANT_AT = 3
_SKIPPED_AXES = frozenset({"conjunction", "overlap", "probe"})
"""Axes that describe how a case was written rather than a path the gate exercises."""
_SKIPPED_VALUES = frozenset({"none"})


def _datasets(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "dataset" and isinstance(value, str):
                yield value
            else:
                yield from _datasets(value)
    elif isinstance(node, list):
        for value in node:
            yield from _datasets(value)


def coverage_items(case: Case) -> frozenset[str]:
    """A case with a known failure covers only its issue, and nothing while the issue is unfiled
    (0), since the failing check may be the one that shows a regression.
    """
    if case.known_failure:
        issue = case.known_failure.issue
        return frozenset({f"issue:{issue}"} if issue else ())
    items: set[str] = set()
    for axis, value in case.tags.items():
        if axis in _SKIPPED_AXES:
            continue
        values = value if isinstance(value, list) else [value]
        items.update(f"{axis}:{v}" for v in values if v not in _SKIPPED_VALUES)
    items.update(f"dataset:{d}" for d in _datasets(_expanded_expect(case)))
    items.update(f"answerability:{kind}" for kind in answerability(case))
    return frozenset(items)


@dataclass(frozen=True)
class Gap:
    item: str
    core: int
    needed: int
    candidates: tuple[str, ...]


def _eligible(
    cases: Iterable[Case], implemented_checks: Collection[str]
) -> dict[str, tuple[Case, frozenset[str]]]:
    return {
        case.id: (case, coverage_items(case))
        for case in cases
        if not ineligibility(case, implemented_checks=implemented_checks)
    }


def coverage_gaps(cases: Iterable[Case], *, implemented_checks: Collection[str]) -> list[Gap]:
    eligible = _eligible(cases, implemented_checks)
    supply: Counter[str] = Counter()
    core: Counter[str] = Counter()
    for case, items in eligible.values():
        supply.update(items)
        if case.tier == "core":
            core.update(items)
    gaps = []
    for item in sorted(supply):
        needed = min(CORE_COVERAGE, supply[item])
        if core[item] < needed:
            candidates = tuple(
                sorted(
                    case.id
                    for case, items in eligible.values()
                    if case.tier != "core" and item in items
                )
            )
            gaps.append(Gap(item, core[item], needed, candidates))
    return gaps


def redundant_core(cases: Iterable[Case], *, implemented_checks: Collection[str]) -> list[str]:
    """Demoting any one of these alone keeps coverage."""
    core = [
        (case, items)
        for case, items in _eligible(cases, implemented_checks).values()
        if case.tier == "core"
    ]
    counts: Counter[str] = Counter(item for _, items in core for item in items)
    return sorted(
        case.id
        for case, items in core
        if items and all(counts[item] - 1 >= REDUNDANT_AT for item in items)
    )
