"""`search.eval.sampling`: when a case earns more samples, and its `stability` check."""

from __future__ import annotations

import pytest

from search.eval.checks.base import Verdict
from search.eval.gate import Judgement, Outcome
from search.eval.sampling import stability_result, wants_more_samples
from search.eval.stability_text import recorded_answer_passes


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


def test_the_answer_passes_read_back_from_a_stability_detail():
    judgements = {"entities": Judgement(Outcome.PASS, unstable=True)}
    for passes in ([False, True, True], [False, False]):
        for judged in (judgements, {}):
            result = stability_result(judged, known=frozenset(), answer_passes=passes)
            assert recorded_answer_passes(result.detail) == sum(passes)
    assert recorded_answer_passes(None) == 0


def test_a_check_unstable_where_the_answer_reads_were_lost_still_fails_stability():
    judgements = {"measure": Judgement(Outcome.PASS, unstable=True)}
    result = stability_result(judgements, known=frozenset(), answer_passes=[False])
    assert (result.verdict, result.detail) == (
        Verdict.FAIL,
        "answer passed 0 of 1 samples; unstable: measure",
    )
