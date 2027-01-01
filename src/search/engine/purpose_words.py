"""Words of the names of purpose codes."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise

from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.scope.axes.sector import SECTOR_PROPERTIES
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import words_of


@per_index
def code_name_words(index: CodeIndex) -> Mapping[str, tuple[str, ...]]:
    texts = {text for row in index.codes for text in names_of(row)}
    return {text: tuple(map(fold_word, words_of(text))) for text in texts}


def names_of(row: CodeRow) -> tuple[str, ...]:
    return (row.label, *row.synonyms)


@per_index
def purpose_only_words(index: CodeIndex) -> frozenset[str]:
    """Words in purpose code names and in no name of another code system: "secondary"."""
    words = code_name_words(index)
    purposes: set[str] = set()
    others: set[str] = set()
    for row in index.codes:
        held = purposes if row.code_system in SECTOR_PROPERTIES else others
        held.update(word for text in names_of(row) for word in words[text])
    return frozenset(purposes - others - {fold_word(word) for word in FUNCTION_WORDS})


@per_index
def other_name_pairs(index: CodeIndex) -> frozenset[tuple[str, str]]:
    """Adjacent word pairs in the names of codes that are no purpose, function words excluded."""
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


@per_index
def following_words(index: CodeIndex) -> frozenset[str]:
    """Words that purpose names hold only after another word: "resource" in "water resources"."""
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
