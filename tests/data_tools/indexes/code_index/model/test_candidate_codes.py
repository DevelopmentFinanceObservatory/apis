from __future__ import annotations

import pytest

from dfo_data_tools.indexes.code_index.model.five_tuples import (
    CANDIDATE_HITS,
    CANDIDATE_LIMIT,
    CandidateCodes,
)
from dfo_data_tools.indexes.code_index.model.query import (
    CodeIndex,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index


@pytest.fixture(scope="module")
def committed() -> CodeIndex:
    return load_index(INDEX_FIXTURE)


_CRS = frozenset({"crsPurpose", "crsTypeOfFlow", "crsTypeOfFinance", "crsCooperationModality"})


def test_a_hit_sharing_more_words_ranks_first_and_brings_its_relatives(committed: CodeIndex):
    """13030's synonyms share both words, and its ancestors 130 and 100 join."""
    menu = committed.candidate_codes(
        ["contraceptive", "services"], code_systems=_CRS, context=["ODA"]
    )
    assert menu.hits[0] == menu.codes[0] == "CRSPurposeCode13030"
    assert {"CRSPurposeCode130", "CRSPurposeCode100"} <= set(menu.codes)
    assert "CRSPurposeCode130" not in menu.hits


def test_context_words_rank_hits_and_seeds_follow_them(committed: CodeIndex):
    """Context words rank hits; the seed and its children follow them."""
    menu = committed.candidate_codes(
        ["reproductive"], code_systems=_CRS, context=["health"], seeds=["CRSPurposeCode120"]
    )
    hits = [
        "CRSPurposeCode130",
        "CRSPurposeCode13010",
        "CRSPurposeCode13020",
        "CRSPurposeCode13081",
    ]
    assert list(menu.hits) == list(menu.codes[: len(hits)]) == hits
    assert menu.codes[len(hits)] == "CRSPurposeCode120"
    assert "CRSPurposeCode121" in menu.codes


@pytest.mark.parametrize(
    ("words", "systems"),
    [(["maternal"], _CRS), (["contraceptive"], frozenset({"crsTypeOfFlow"}))],
    ids=["no-shared-word", "other-code-system"],
)
def test_no_shared_word_in_the_systems_asked_gives_no_menu(committed, words, systems):
    """A context word or seed alone makes no menu."""
    assert committed.candidate_codes(
        words, code_systems=systems, context=["health"], seeds=["CRSPurposeCode120"]
    ) == CandidateCodes(hits=(), codes=())


def test_the_menu_is_bounded(committed: CodeIndex):
    """Over twenty codes share "support"."""
    menu = committed.candidate_codes(["support"], code_systems=_CRS)
    assert len(menu.codes) == CANDIDATE_LIMIT
    assert len(set(menu.codes)) == len(menu.codes)
    assert len(menu.hits) == CANDIDATE_HITS
