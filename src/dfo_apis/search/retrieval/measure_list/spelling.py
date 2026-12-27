"""Correct a misspelt word of a phrase to a word the measure list uses."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping

from rapidfuzz.distance import OSA

from dfo_apis.search.retrieval.measure_list.words import LISTED_WORDS, words_of


def correct_spelling(
    phrase: str,
    *,
    vocabulary: Mapping[str, int],
    names: Collection[str],
    is_word: Callable[[str], bool],
) -> str:
    """`phrase` with each unknown word replaced by the nearest word of `vocabulary`.

    A word of `vocabulary`, `names`, `is_word` or the lookup's own word lists, or the plural of
    one, is left alone. So is a phrase whose words are mostly unknown, which is another language
    or noise. A correction keeps the first letter. Of words equally near, the most used is taken.

    Args:
        phrase: The text to correct.
        vocabulary: How often the list uses each of its words.
        names: Words of place and organisation names, which are never corrected.
        is_word: Whether a word is a real one that `vocabulary` lacks.
    """

    def known(word: str) -> bool:
        return word in vocabulary or word in LISTED_WORDS or is_word(word)

    long_words = [word for word in words_of(phrase) if word.isalpha() and len(word) > 3]
    unknown = [
        word
        for word in dict.fromkeys(long_words)
        if not (known(word) or (word.endswith("s") and known(word[:-1])))
    ]
    if len(unknown) > 1 and len(unknown) * 2 > len(long_words):
        return phrase
    for word in unknown:
        if word in names:
            continue
        nearest = _nearest(word, vocabulary)
        if nearest is not None:
            phrase = re.sub(
                rf"(?<!\w){re.escape(word)}(?!\w)", nearest, phrase, flags=re.IGNORECASE
            )
    return phrase


def _nearest(word: str, vocabulary: Mapping[str, int]) -> str | None:
    """The word of `vocabulary` within two edits of `word`, or one when `word` has under seven
    letters. A word of four or five letters may lose, gain or swap a letter, not change one."""
    most = 1 if len(word) < 7 else 2
    near = []
    for candidate, uses in vocabulary.items():
        if candidate[0] != word[0] or abs(len(candidate) - len(word)) > most:
            continue
        edits = OSA.distance(word, candidate, score_cutoff=most)
        if edits > most:
            continue
        if len(word) <= 5 and len(candidate) == len(word) and sorted(candidate) != sorted(word):
            continue
        near.append((edits, -uses, candidate))
    return min(near)[2] if near else None
