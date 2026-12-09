"""The core set in `corpus/` can gate in full and holds a sentinel for every tracked fault.

The gate runs only eligible cases, so an ineligible core case would drop from it without a
word. `scripts/eval_corpus.py check` refuses one too, but only the pre-commit hook runs it.
A pull request runs the core cases and the cases it changes, so a fault with no core case
citing it shows only on the nightly when a pull request fixes it.
"""

from collections import defaultdict

from search.eval.cases import Case, ineligibility, load_cases
from search.eval.checks import CHECKS


def test_every_core_case_can_gate() -> None:
    cases = load_cases()
    blocked = {
        case.id: reasons
        for case in cases
        if case.tier == "core" and (reasons := ineligibility(case, implemented_checks=CHECKS))
    }

    assert blocked == {}
    assert any(case.tier == "core" for case in cases)


def test_every_tracked_issue_has_a_core_sentinel() -> None:
    """Each issue an eligible case's `known_failure` cites has an eligible core case citing it."""
    tiers: defaultdict[int, set[str]] = defaultdict(set)
    citing: defaultdict[int, list[Case]] = defaultdict(list)
    for case in load_cases():
        if (
            case.known_failure
            and case.known_failure.issue
            and not ineligibility(case, implemented_checks=CHECKS)
        ):
            tiers[case.known_failure.issue].add(case.tier)
            citing[case.known_failure.issue].append(case)

    uncovered = {
        issue: [case.id for case in citing[issue]]
        for issue, seen in tiers.items()
        if "core" not in seen
    }
    assert uncovered == {}
