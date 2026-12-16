"""`dfo_apis.search.eval.coverage`: the items a case carries, core coverage gaps and redundant core."""

from __future__ import annotations

from typing import Any

from dfo_apis.search.eval.corpus.cases import CHECK_NAMES, Case, validate_case
from dfo_apis.search.eval.coverage import coverage_gaps, coverage_items, redundant_core


def _case(case_id: str, *, tier: str = "full", **tags: Any) -> Case:
    raw: dict[str, Any] = {
        "id": case_id,
        "query": f"query {case_id}",
        "why": "A test case.",
        "expect": {"definite": {"measure": {"stat_vars": ["Count_Person"]}}},
        # A tagged case tags its door, as the case model requires.
        "tags": {"door": "raw_text"} | tags if tags else tags,
    }
    if tier == "core":
        raw["tier"] = "core"
    return validate_case(raw, families={})


def test_items_skip_writing_axes_and_none() -> None:
    case = _case("a", theme="aid", conjunction="none", time="none", phrasing="terse")

    assert coverage_items(case) == {
        "theme:aid",
        "phrasing:terse",
        "door:raw_text",
        "answerability:answer",
    }


def test_an_item_needs_two_core_cases_where_two_exist() -> None:
    cases = [
        _case("a", tier="core", theme="aid"),
        _case("b", theme="aid"),
        _case("c", theme="debt"),
    ]

    gaps = {
        gap.item: (gap.core, gap.needed, gap.candidates)
        for gap in coverage_gaps(cases, implemented_checks=CHECK_NAMES)
    }

    assert gaps == {
        "theme:aid": (1, 2, ("b",)),
        "theme:debt": (0, 1, ("c",)),
        "door:raw_text": (1, 2, ("b", "c")),
        "answerability:answer": (1, 2, ("b", "c")),
    }


def test_a_core_case_is_redundant_when_three_others_carry_its_items() -> None:
    cases = [_case(i, tier="core", theme="aid") for i in "abc"] + [
        _case("d", tier="core", theme="aid", time="latest")
    ]

    assert redundant_core(cases, implemented_checks=CHECK_NAMES) == ["a", "b", "c"]


def test_a_known_failure_covers_only_its_issue() -> None:
    raw = {
        "id": "kf",
        "query": "query kf",
        "why": "A test case.",
        "expect": {"definite": {"measure": {"stat_vars": ["Count_Person"]}}},
        "tags": {"theme": "aid", "door": "raw_text"},
        "known_failure": {"issue": 706, "checks": ["measure"]},
    }

    assert coverage_items(validate_case(raw, families={})) == {"issue:706"}


def test_an_unfiled_known_failure_covers_nothing() -> None:
    raw = {
        "id": "kf0",
        "query": "query kf0",
        "why": "A test case.",
        "expect": {"definite": {"measure": {"stat_vars": ["Count_Person"]}}},
        "tags": {"theme": "aid", "door": "raw_text"},
        "known_failure": {"issue": 0, "checks": ["measure"]},
    }

    assert coverage_items(validate_case(raw, families={})) == frozenset()
