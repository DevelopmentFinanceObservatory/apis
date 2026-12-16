"""What the core cases cover, and the core cases the rest already cover.

An item is one thing a pull request's eval gate should exercise: a tag value
(``theme:aid``), a provenance dataset the case asserts (``dataset:<dcid>``), an
answerability kind (``answerability:no_data``) or an issue a ``known_failure``
cites (``issue:706``). Core covers an item when ``CORE_COVERAGE`` eligible core
cases have it, or every eligible case does where fewer exist, so one flaky
case cannot hide a regression alone. A core case is redundant when other
core cases have each of its items ``REDUNDANT_AT`` times or more.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from dfo_apis.search.eval.corpus.cases import Case, _expanded_expect, ineligibility
from dfo_apis.search.eval.run.run_record import answerability

CORE_COVERAGE = 2
"""Eligible core cases each item needs, where the corpus holds that many."""
REDUNDANT_AT = 3
"""Times other core cases have each item of a core case before it is flagged."""
_SKIPPED_AXES = frozenset({"conjunction", "overlap", "probe"})
"""Axes that describe how a case was written rather than a path the gate exercises."""
_SKIPPED_VALUES = frozenset({"none"})


def _datasets(node: Any) -> Iterator[str]:
    """Every string under a ``dataset`` key in an expanded ``expect``."""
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
    """The items a case exercises: its tag values, asserted datasets, answerability
    kinds and the issue its ``known_failure`` cites. A case with a known failure covers
    only its issue, or nothing while the issue is 0 (unfiled), since the check it fails
    may be the one that would show a regression on its other items."""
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
    """An item core has fewer times than it needs."""

    item: str
    core: int
    needed: int
    candidates: tuple[str, ...]
    """Eligible full-tier cases that have the item."""


def _eligible(
    cases: Iterable[Case], implemented_checks: Collection[str]
) -> dict[str, tuple[Case, frozenset[str]]]:
    return {
        case.id: (case, coverage_items(case))
        for case in cases
        if not ineligibility(case, implemented_checks=implemented_checks)
    }


def coverage_gaps(cases: Iterable[Case], *, implemented_checks: Collection[str]) -> list[Gap]:
    """Items eligible core cases have fewer than ``CORE_COVERAGE`` times, or fewer
    times than eligible cases have them where that is less."""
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
    """Eligible core cases each of whose items other core cases have ``REDUNDANT_AT``
    times or more, so demoting one of them alone keeps coverage."""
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
