"""The words of the names of purpose codes: those no other name holds, those that only follow
another word, and the pairs of words other names hold."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from itertools import pairwise

from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.scope.axes.sector import SECTOR_PROPERTIES
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import words_of


@functools.lru_cache(maxsize=4)
def code_name_words(index: CodeIndex) -> Mapping[str, tuple[str, ...]]:
    """The folded words of each label and synonym of the codes of `index`, in order. Each text
    is split once, however many codes it names."""
    texts = {text for row in index.codes for text in names_of(row)}
    return {text: tuple(map(fold_word, words_of(text))) for text in texts}


def names_of(row: CodeRow) -> tuple[str, ...]:
    """The label and synonyms of `row`."""
    return (row.label, *row.synonyms)


@functools.lru_cache(maxsize=4)
def purpose_only_words(index: CodeIndex) -> frozenset[str]:
    """The folded words that the names of purpose codes hold and no name of another code
    system does: "secondary", and neither "bilateral" nor "development"."""
    words = code_name_words(index)
    purposes = {
        word
        for row in index.codes
        if row.code_system in SECTOR_PROPERTIES
        for text in names_of(row)
        for word in words[text]
    }
    return frozenset(purposes - other_name_words(index) - {fold_word(w) for w in FUNCTION_WORDS})


@functools.lru_cache(maxsize=4)
def other_name_words(index: CodeIndex) -> frozenset[str]:
    """The folded words that the names of codes of another system than purposes hold:
    "bilateral", "international"."""
    words = code_name_words(index)
    return frozenset(
        word
        for row in index.codes
        if row.code_system not in SECTOR_PROPERTIES
        for text in names_of(row)
        for word in words[text]
    )


@functools.lru_cache(maxsize=4)
def other_name_pairs(index: CodeIndex) -> frozenset[tuple[str, str]]:
    """Each two adjacent folded words in a name of a code that is no purpose, neither of them a
    function word: "multilateral organisations", "budget support"."""
    words = code_name_words(index)
    joining = {fold_word(word) for word in FUNCTION_WORDS}
    return frozenset(
        pair
        for row in index.codes
        if row.code_system not in SECTOR_PROPERTIES
        for text in names_of(row)
        for pair in pairwise(words[text])
        if joining.isdisjoint(pair)
    )


@functools.lru_cache(maxsize=4)
def following_words(index: CodeIndex) -> frozenset[str]:
    """The folded words that the names of purpose codes hold only after another word that says
    which: "resource" in "mineral resources" and "water resources". "Reconstruction" opens a
    name, and "governance" follows only "and" in "business environment and governance"."""
    words = code_name_words(index)
    joining = {fold_word(word) for word in FUNCTION_WORDS}
    names = [
        words[text]
        for row in index.codes
        if row.code_system in SECTOR_PROPERTIES
        for text in names_of(row)
    ]
    held = {word for name in names for word in name}
    opening = {name[0] for name in names if name}
    opening |= {word for name in names for before, word in pairwise(name) if before in joining}
    return frozenset(held - opening - joining)
