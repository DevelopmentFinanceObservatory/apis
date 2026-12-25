"""The words that only the names of purpose codes hold."""

from __future__ import annotations

import functools

from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.scope.axes.sector import SECTOR_PROPERTIES
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.tokens import words_of


@functools.lru_cache(maxsize=4)
def purpose_only_words(index: CodeIndex) -> frozenset[str]:
    """The folded words that the names of purpose codes hold and no name of another code
    system does: "secondary", and neither "bilateral" nor "development"."""
    purposes: set[str] = set()
    others: set[str] = set()
    for row in index.codes:
        held = purposes if row.code_system in SECTOR_PROPERTIES else others
        held.update(
            fold_word(word) for text in (row.label, *row.synonyms) for word in words_of(text)
        )
    return frozenset(purposes - others - {fold_word(word) for word in FUNCTION_WORDS})
