"""Run record tags: the case file, each case tag by axis, the intent and the answerability."""

from __future__ import annotations

import pytest

from dfo_apis.search.eval.corpus.cases import expectation_hash, validate_case
from dfo_apis.search.eval.corpus.corpus_dataset import CorpusCase
from dfo_apis.search.eval.run.run_record import answerability, case_tags


def _corpus_case(**fields: object) -> CorpusCase:
    raw = {
        "id": "case-1",
        "query": "population of Kenya",
        "why": "Count_Person answers.",
        "expect": {"definite": {}},
    } | fields
    case = validate_case(raw, families={})
    return CorpusCase(case=case, file="standard", expectation_hash=expectation_hash(case))


def test_a_case_is_tagged_with_its_file_tags_intent_and_answerability():
    corpus_case = _corpus_case(
        tags={
            "theme": "health",
            "probe": ["stability", "missing_data"],
            "profile": "novice",
            "door": "raw_text",
        },
        intent="population-kenya",
    )
    assert case_tags(corpus_case) == (
        "corpus/standard.yaml",
        "theme:health",
        "door:raw_text",
        "probe:stability",
        "probe:missing_data",
        "profile:novice",
        "intent:population-kenya",
        "answerability:answer",
    )


def test_an_untagged_case_keeps_its_file_tag_first():
    assert case_tags(_corpus_case()) == ("corpus/standard.yaml", "answerability:answer")


@pytest.mark.parametrize(
    ("expect", "kinds"),
    [
        ({"definite": {}}, ("answer",)),
        ({"candidates": {}}, ("candidates",)),
        ({"no_data": {}}, ("no_data",)),
        ({"unsupported": {}}, ("decline",)),
        ({"mixed": {}}, ("answer",)),
        ({"no_data": {}, "definite": {}}, ("answer", "no_data")),
        ({"kind": "declined", "declined": {"reason": "out_of_scope"}}, ("decline",)),
        ({"kind": "catalogue"}, ("answer",)),
        ({"kind": "problem", "problem": {"code": "request_invalid"}}, ("decline",)),
        (
            {
                "kind": ["resolution", "declined"],
                "declined": {"reason": "out_of_scope"},
                "candidates": {},
            },
            ("candidates", "decline"),
        ),
        ({"parts": [{"definite": {}}, {"no_data": {}}]}, ("answer", "no_data")),
    ],
)
def test_answerability_follows_the_accepted_kinds_and_statuses(expect, kinds):
    assert answerability(_corpus_case(expect=expect).case) == kinds
