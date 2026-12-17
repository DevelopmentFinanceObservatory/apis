"""Find a run of whole words in a text, compared casefolded.

A word is a token from the code index's tokeniser (`code_index.tokens.word_tokens`), so
"AIDS" does not contain "IDS" and "DAC2a" does not contain "DAC".
"""

from __future__ import annotations

from collections.abc import Sequence

from dfo_data_tools.indexes.code_index.tokens import word_tokens


def folded_words(text: str) -> list[str]:
    """The words of `text`, casefolded, in order."""
    return [token.text.casefold() for token in word_tokens(text)]


def run_starts(words: Sequence[str], run: Sequence[str]) -> list[int]:
    """The index in `words` where each occurrence of `run` starts, as consecutive words.
    An empty `run` occurs nowhere."""
    if not run:
        return []
    width, wanted = len(run), list(run)
    return [i for i in range(len(words) - width + 1) if list(words[i : i + width]) == wanted]


def holds_run(words: Sequence[str], run: Sequence[str]) -> bool:
    """Whether `run` occurs in `words` as consecutive words."""
    return bool(run_starts(words, run))


def writes_words(text: str, words: str) -> bool:
    """Whether `text` has `words` as consecutive whole words, ignoring case."""
    return holds_run(folded_words(text), folded_words(words))
