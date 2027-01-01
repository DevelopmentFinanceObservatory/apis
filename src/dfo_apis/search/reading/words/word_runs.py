"""Find a run of whole words, casefolded, so "AIDS" does not contain "IDS"."""

from __future__ import annotations

from collections.abc import Sequence

from dfo_data_tools.indexes.code_index.tokens import word_tokens


def folded_words(text: str) -> list[str]:
    return [token.text.casefold() for token in word_tokens(text)]


def run_starts(words: Sequence[str], run: Sequence[str]) -> list[int]:
    if not run:
        return []
    width, wanted = len(run), list(run)
    return [i for i in range(len(words) - width + 1) if list(words[i : i + width]) == wanted]


def holds_run(words: Sequence[str], run: Sequence[str]) -> bool:
    return bool(run_starts(words, run))


def writes_words(text: str, words: str) -> bool:
    return holds_run(folded_words(text), folded_words(words))
