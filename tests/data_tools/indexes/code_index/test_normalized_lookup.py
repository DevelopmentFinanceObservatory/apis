from __future__ import annotations

import pytest

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import tokenize
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index


def lookup(code_index: CodeIndex, text: str) -> tuple[CodeRow, ...]:
    return code_index.codes_by_tokens(tokenize(text))


def test_matches_regardless_of_case(code_index: CodeIndex):
    exact = code_index.code_by_dcid("CRSTypeOfFlow10")
    assert exact is not None
    assert exact.synonyms == ("ODA",)

    assert lookup(code_index, "ODA") == (exact,)
    assert lookup(code_index, "oda") == (exact,)
    assert lookup(code_index, "OdA") == (exact,)


@pytest.mark.parametrize(
    ("text", "dcids"),
    [
        ("ODA", ["CRSTypeOfFlow10"]),
        ("oda", ["CRSTypeOfFlow10"]),
        ("  Basic   Health Care ", ["CRSPurposeCode12220"]),
        # The label and a synonym of 600 fold alike.
        ("ACTION RELATING TO DEBT", ["CRSPurposeCode600", "CRSPurposeCode60010"]),
        # Whole-text lookup reads no separator away.
        ("basic health, care", []),
    ],
)
def test_whole_text_lookup_folds_case_and_whitespace(
    code_index: CodeIndex, text: str, dcids: list[str]
):
    assert [row.dcid for row in code_index.codes_by_text(text)] == dcids


def test_ignores_surrounding_whitespace(code_index: CodeIndex):
    exact = code_index.code_by_dcid("CRSTypeOfFlow10")
    assert lookup(code_index, "  ODA  ") == (exact,)


def test_real_cross_row_case_collision_upper_secondary_education(code_index: CodeIndex):
    lower = code_index.code_by_dcid("CRSPurposeCode113")
    title = code_index.code_by_dcid("CRSPurposeCode11320")
    assert lower is not None
    assert title is not None
    assert lower.label == "upper secondary education"
    assert "Upper Secondary Education" in title.synonyms

    matches = lookup(code_index, "upper secondary education")
    assert {row.dcid for row in matches} == {"CRSPurposeCode113", "CRSPurposeCode11320"}


def test_real_cross_row_case_collision_food_assistance(code_index: CodeIndex):
    # A label on 520 and a synonym on 52010.
    matches = lookup(code_index, "Food Assistance")
    assert {row.dcid for row in matches} == {"CRSPurposeCode520", "CRSPurposeCode52010"}


def test_real_same_row_case_collision_does_not_duplicate_the_row(code_index: CodeIndex):
    # 600's label and synonym are one row.
    row_600 = code_index.code_by_dcid("CRSPurposeCode600")
    assert row_600 is not None
    assert row_600.label == "action relating to debt"
    assert "Action Relating to Debt" in row_600.synonyms

    matches = lookup(code_index, "action relating to debt")
    dcids = [row.dcid for row in matches]
    assert dcids.count("CRSPurposeCode600") == 1
    assert set(dcids) == {"CRSPurposeCode600", "CRSPurposeCode60010"}


def test_unmatched_text_returns_no_rows(code_index: CodeIndex):
    assert lookup(code_index, "no code carries this text") == ()


@pytest.mark.parametrize(
    ("text", "dcids"),
    [
        ("population policy, programme, and reproductive health", {"CRSPurposeCode130"}),
        # "&" reads as "and" on both sides.
        ("population policy, programme, & reproductive health", {"CRSPurposeCode130"}),
        ("Transport & Storage", {"CRSPurposeCode210"}),
        ("WROS and M", {"CRSPurposeCode15170"}),
        # A query gap with no separator reads a label gap with one.
        ("population policy programme and reproductive health", {"CRSPurposeCode130"}),
        ("Population policies/programmes and reproductive health", {"CRSPurposeCode130"}),
        ("population policies programmes and reproductive health", {"CRSPurposeCode130"}),
        ("waste management disposal", {"CRSPurposeCode14050"}),
        # A query separator reads only the same separator.
        ("population policy; programme, and reproductive health", set()),
        ("waste management, disposal", set()),
        # A query separator matches no label gap without one.
        ("upper secondary, education", set()),
        # Outer separators are ignored.
        ("(Fuelwood/Charcoal)", {"CRSPurposeCode31261"}),
    ],
)
def test_separators_in_label_and_query(code_index: CodeIndex, text: str, dcids: set[str]):
    assert {row.dcid for row in lookup(code_index, text)} == dcids


@pytest.mark.parametrize(
    ("text", "dcids"),
    [
        # DFO convention: the bare phrase names the whole sector, and "care" narrows it to 13020.
        ("reproductive health", {"CRSPurposeCode130"}),
        ("reproductive health care", {"CRSPurposeCode13020"}),
    ],
)
def test_committed_index_reads_reproductive_health_as_sector_130(text: str, dcids: set[str]):
    assert {row.dcid for row in lookup(load_index(INDEX_FIXTURE), text)} == dcids


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("HIV/AIDS", [("HIV", "word", 0), ("/", "sep", 3), ("AIDS", "word", 4)]),
        ("policy,  programme", [("policy", "word", 0), (",", "sep", 6), ("programme", "word", 9)]),
        # Inner hyphens and apostrophes stay in the word.
        ("non-concessional", [("non-concessional", "word", 0)]),
        ("Côte d'Ivoire", [("Côte", "word", 0), ("d'Ivoire", "word", 5)]),
        # A typographic apostrophe joins as a straight one does.
        ("Côte d\u2019Ivoire", [("Côte", "word", 0), ("d'Ivoire", "word", 5)]),
        # A decimal point stays in the number; a currency sign is a separator.
        ("$2.15", [("$", "sep", 0), ("2.15", "word", 1)]),
        ("in 2015.", [("in", "word", 0), ("2015", "word", 3), (".", "sep", 7)]),
        (
            "(I.5)",
            [("(", "sep", 0), ("I", "word", 1), (".", "sep", 2), ("5", "word", 3), (")", "sep", 4)],
        ),
    ],
)
def test_tokenize_keeps_separators_with_offsets(text: str, tokens: list[tuple[str, str, int]]):
    found = tokenize(text)
    assert [(t.text, t.kind, t.start) for t in found] == tokens
    assert all(text[t.start : t.end].replace("\u2019", "'") == t.text for t in found)
