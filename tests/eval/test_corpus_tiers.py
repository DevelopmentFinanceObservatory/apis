"""The core set can gate in full and covers what the corpus exercises.

The gate silently drops an ineligible case, and a pull request runs only core and changed cases.
"""

from search.eval.cases import ineligibility, load_cases
from search.eval.checks import CHECKS
from search.eval.coverage import coverage_gaps


def test_every_core_case_can_gate() -> None:
    cases = load_cases()
    blocked = {
        case.id: reasons
        for case in cases
        if case.tier == "core" and (reasons := ineligibility(case, implemented_checks=CHECKS))
    }

    assert blocked == {}
    assert any(case.tier == "core" for case in cases)


def test_core_covers_every_item_twice() -> None:
    """Every eligible case counts where fewer than `CORE_COVERAGE` exist."""
    gaps = {
        gap.item: f"{gap.core} of {gap.needed} core; full cases with it: {', '.join(gap.candidates)}"
        for gap in coverage_gaps(load_cases(), implemented_checks=CHECKS)
    }

    assert gaps == {}
