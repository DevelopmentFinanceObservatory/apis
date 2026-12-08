"""Every core case in `corpus/` can gate, so the pull-request eval runs the whole core set.

The gate runs only eligible cases, so an ineligible core case would drop from it without a
word. `scripts/eval_corpus.py check` refuses one too, but only the pre-commit hook runs it.
"""

from search.eval.cases import ineligibility, load_cases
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
