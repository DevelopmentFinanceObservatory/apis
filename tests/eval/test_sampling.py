"""`search.eval.sampling`: when a case earns more samples, and its `stability` check."""

from __future__ import annotations

import pytest

from search.eval.checks.base import Verdict
from search.eval.gate import Judgement, Outcome
from search.eval.sampling import stability_result, wants_more_samples


@pytest.mark.parametrize(
    ("judgements", "known", "more"),
    [
        pytest.param({"entities": Judgement(Outcome.PASS)}, set(), False, id="pass"),
        pytest.param(
            {"entities": Judgement(Outcome.NEW_CASE_FAILURE)}, set(), True, id="unmarked-failure"
        ),
        pytest.param(
            {"entities": Judgement(Outcome.PASS, reached=False)}, set(), True, id="unreached-pass"
        ),
        pytest.param(
            {"entities": Judgement(Outcome.KNOWN_FAILURE)}, {"entities"}, False, id="known-fails"
        ),
        pytest.param(
            {"entities": Judgement(Outcome.KNOWN_FAILURE, fixed=True)},
            {"entities"},
            True,
            id="known-passes",
        ),
        pytest.param({"entities": Judgement(Outcome.INFRA)}, set(), False, id="infra"),
    ],
)
def test_wants_more_samples(judgements, known, more):
    assert wants_more_samples(judgements, known=frozenset(known)) is more


def test_one_sample_has_no_stability_verdict():
    result = stability_result({}, known=frozenset(), answer_passes=[False])
    assert result.verdict == Verdict.NA


def test_a_check_unstable_only_as_a_known_failure_is_stable():
    judgements = {
        "entities": Judgement(Outcome.PASS, unstable=True),
        "measure": Judgement(Outcome.PASS),
    }

    assert stability_result(
        judgements, known=frozenset({"entities"}), answer_passes=[True, True]
    ).verdict == (Verdict.PASS)
    unstable = stability_result(judgements, known=frozenset(), answer_passes=[False, True])
    assert (unstable.verdict, unstable.detail) == (
        Verdict.FAIL,
        "answer passed 1 of 2 samples; unstable: entities",
    )
