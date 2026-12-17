"""The core set in `corpus/` can gate in full and covers what the corpus exercises.

The gate runs only eligible cases, so an ineligible core case would drop from it without a
word. `scripts/eval_corpus.py check` refuses one too, but only the pre-commit hook runs it.
A pull request runs the core cases and the cases it changes, so a path or a tracked fault
with no core case for it shows only on the Sunday full run.
"""

from dfo_apis.search.eval.checks.base import CHECKS
from dfo_apis.search.eval.corpus.cases import ineligibility, load_cases
from dfo_apis.search.eval.coverage import coverage_gaps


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
    """Each tag value, asserted dataset, answerability kind and cited issue has
    ``CORE_COVERAGE`` eligible core cases, or every eligible case where fewer exist."""
    gaps = {
        gap.item: f"{gap.core} of {gap.needed} core; full cases with it: {', '.join(gap.candidates)}"
        for gap in coverage_gaps(load_cases(), implemented_checks=CHECKS)
    }

    assert gaps == {}
