"""The check of an answer against its question (`answer_check.unconfirmed_facts`), through the
raw_text door."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevCall, JevFailure
from dfo_apis.search.runtime.answer_profile import API, AnswerProfile, answering
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from tests.apis.search.support._harness import make_request, offline_resolve

ONE = "fertility rate in Kenya"
TWO = "population and birth rate in Ethiopia"

V2_CHECK = dataclasses.replace(API, checks_answer=True)


class _Judge(JevBinder):
    """Binds as the recorded Gemini replies do, and answers the check's questions with `yes`
    at 0.9 and the others at 0.1, or fails."""

    def __init__(self, *yes: str, fails: Exception | None = None) -> None:
        super().__init__()
        self.yes, self.fails, self.tables = yes, fails, []

    async def bind(self, request, *, llm):
        return await GeminiBinder().bind(request, llm=llm)

    async def rate_words_stated(self, request, *, llm):
        return await GeminiBinder().rate_words_stated(request, llm=llm)

    async def judge(self, state, questions, *, deadline=None):
        self.tables.append(state["table"])
        if self.fails:
            raise self.fails
        return {k: 0.9 if k in self.yes else 0.1 for k in questions}, JevCall(
            ms=0, questions=len(questions)
        )


def _answer(query: str, judge: _Judge, *, profile: AnswerProfile = V2_CHECK):
    with answering(profile):
        return offline_resolve(make_request(query), binder=judge)


def test_only_a_profile_that_checks_answers_asks() -> None:
    judge = _Judge("quantity")
    assert _answer(ONE, judge, profile=API).parts[0].departures == []
    assert judge.tables == []


@pytest.mark.parametrize(
    ("query", "yes", "stated"),
    [
        (ONE, (), None),
        (ONE, ("quantity",), "This may not be the measure"),
        (ONE, ("form",), "This may not be the measure"),
        (ONE, ("place",), "a place"),
        (ONE, ("year",), "a year"),
        (ONE, ("condition",), "a condition"),
        (ONE, ("place", "year"), "part of what"),
        (TWO, ("year",), "part of what"),
    ],
)
def test_an_answer_states_what_it_leaves_unconfirmed(query, yes, stated) -> None:
    plain = _answer(query, _Judge())
    judge = _Judge(*yes)
    answer = _answer(query, judge)

    assert judge.tables == [plain.rendered_sentence]
    added = [
        departure
        for part, before in zip(answer.parts, plain.parts, strict=True)
        for departure in part.departures
        if departure not in before.departures
    ]
    if stated is None:
        assert not added
        return
    assert [departure.code for departure in added] == ["answer_unconfirmed"]
    assert stated in added[0].text
    assert added[0].text in answer.rendered_sentence
    assert [p.spec.spec_id for p in answer.parts] == [p.spec.spec_id for p in plain.parts]


@pytest.mark.parametrize(
    "fails",
    [JevFailure("timeout", "timeout", JevCall(ms=0, questions=5)), RuntimeError("defect")],
    ids=["jev-failed", "jev-defect"],
)
def test_a_failed_check_leaves_the_answer_and_keeps_it_from_the_cache(fails) -> None:
    plain = _answer(ONE, _Judge())
    with recording_degraded_reads() as record:
        answer = _answer(ONE, _Judge(fails=fails))

    assert answer.rendered_sentence == plain.rendered_sentence
    assert record.cut == ["answer_check"]
    assert not record.degraded
    assert not record.storable
