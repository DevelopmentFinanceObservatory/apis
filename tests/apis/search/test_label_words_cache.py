"""A text's words are split once and kept: `_label_words` and `tokenize` are cached pure
functions, and a search splits no text twice."""

import re
import sys
from collections import Counter
from collections.abc import Iterator
from typing import cast

import pytest

from dfo_data_tools.indexes.code_index import tokens
from search.engine.region import phase_rank_bind
from search.engine.region.phase_rank_bind import ShapeDraft
from tests.apis.search import test_region_residuals_e2e as residuals
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.test_aid_dataset_bind_e2e import CRS_MEMBER, ScriptedLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


SHAPE: ShapeDraft = cast(ShapeDraft, object())  # the patched arc reader ignores it
LABELS = [
    "Nominal gross domestic product",
    "Official Development Assistance",
    "Population, female",
    "Refugees by country of asylum",
    "Aid given",
    "",
    "  ",
]


@pytest.mark.parametrize("label", LABELS)
def test_label_words_returns_a_frozenset(label):
    assert isinstance(phase_rank_bind._label_words(label), frozenset)


def test_member_names_hits_cache(monkeypatch):
    arcs = {f"m{i}": {} for i in range(3)}
    monkeypatch.setattr(phase_rank_bind, "shape_population_arcs", lambda shape: arcs)
    monkeypatch.setattr(
        phase_rank_bind, "read_name", lambda _arcs, dcid: "Unique cache probe label"
    )
    phase_rank_bind._member_names(SHAPE)
    hits = phase_rank_bind._label_words.cache_info().hits
    phase_rank_bind._member_names(SHAPE)
    assert phase_rank_bind._label_words.cache_info().hits == hits + len(arcs)


class _CountingPattern:
    """`tokens._TOKEN_RE`, counting how often each text is split, by the function splitting
    it: `tokenize` (through `_split`) and `words_of` each feed a memo of their own."""

    def __init__(self) -> None:
        self.splits: Counter[tuple[str, str]] = Counter()

    def finditer(self, text: str) -> Iterator[re.Match[str]]:
        self.splits[sys._getframe(1).f_code.co_name, text] += 1
        return _TOKEN_RE.finditer(text)


_TOKEN_RE = tokens._TOKEN_RE


def test_a_search_splits_no_text_twice(monkeypatch: pytest.MonkeyPatch):
    counting = _CountingPattern()
    monkeypatch.setattr(tokens, "_TOKEN_RE", counting)
    tokens._kept_tokens.cache_clear()
    phase_rank_bind._label_words.cache_clear()
    offline_resolve(
        residuals.parsed(
            {
                "variable": residuals.SECTOR_VARIABLE,
                "entities": [residuals.FROM_FRANCE, {"role": "to", "text": "Africa"}],
                "time": "2021",
            }
        ),
        graph=residuals.africa_graph(residuals.SECTOR_VARIABLE, CRS_MEMBER),
        llm=ScriptedLLM(residuals.SECTOR_VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert {reader for reader, _ in counting.splits} == {"_split", "words_of"}
    assert {split: n for split, n in counting.splits.items() if n > 1} == {}


@pytest.mark.parametrize(
    "text", ["Côte d\u2019Ivoire", "HIV/AIDS, $2.15 a day", "non-concessional", ""]
)
def test_words_of_reads_the_word_tokens(text: str):
    assert tokens.words_of(text) == [token.text for token in tokens.word_tokens(text)]


@pytest.mark.parametrize(
    "variant", ["net oda", "Net ODA ", "Net-ODA", "Net ODA,", "Net ODA to GDP"]
)
def test_each_spelling_of_a_text_is_kept_apart(variant: str):
    for text in ("Net ODA", variant):
        assert tokens.tokenize(text) == tokens._split(text)
        assert phase_rank_bind._label_words(text) == phase_rank_bind._label_words.__wrapped__(text)


def test_only_a_short_text_is_kept():
    """The memo of `tokenize` holds a bounded number of texts of a bounded length."""
    short = "x" * tokens._KEPT_CHARS
    tokens._kept_tokens.cache_clear()

    assert tokens.tokenize(short) == tokens._split(short)
    assert tokens._kept_tokens.cache_info().currsize == 1
    assert tokens.tokenize(short + "y") == tokens._split(short + "y")
    assert tokens._kept_tokens.cache_info().currsize == 1
    assert tokens._kept_tokens.cache_info().maxsize == tokens._KEPT_TEXTS
