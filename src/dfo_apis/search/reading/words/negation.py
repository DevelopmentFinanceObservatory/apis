from __future__ import annotations

import re

from dfo_apis.search.reading.words.function_words import INTERJECTION, NEGATORS

_NEGATION_WINDOW_WORDS = 3


_EXCLUSION_PHRASES = (
    "excluding",
    "exclude",
    "excludes",
    "except",
    "without",
    "other than",
    "rather than",
    "excl",
)


def _cut_at_interjection(prefix: str) -> str:
    """The part of `prefix` after its last interjection (`function_words.INTERJECTION`)."""
    matches = list(INTERJECTION.finditer(prefix))
    return prefix[matches[-1].end() :] if matches else prefix


def _prefix_negated(prefix: str) -> bool:
    """Whether a negator or exclusion phrase sits among the last three words of `prefix`,
    or a fused or spaced ``non`` ends it."""
    if re.search(r"\bnon[\s-]*$", prefix, re.IGNORECASE):
        return True
    prefix_words = re.findall(r"[\w']+", prefix)
    window_text = " ".join(prefix_words[-_NEGATION_WINDOW_WORDS:]).lower()
    for negator in NEGATORS:
        if re.search(r"\b" + re.escape(negator) + r"\b", window_text):
            return True
    for phrase in _EXCLUSION_PHRASES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", window_text):
            return True
    return False


def occurrence_negated(text: str, start: int, end: int) -> bool:
    """Whether the occurrence of a word at `text[start:end]` is negated or excluded: a
    negator or exclusion phrase among the three words before it, or a fused or spaced
    ``non`` prefix. Other occurrences of the word in those three words are ignored."""
    label = text[start:end]
    pattern = r"\b" + re.escape(label) + r"\b"
    prefix = _cut_at_interjection(text[:start])
    prefix_words = list(re.finditer(r"[\w']+", prefix))
    context_start = prefix_words[-3].start() if len(prefix_words) >= 3 else 0
    context = re.sub(pattern, "", prefix[context_start:], flags=re.IGNORECASE)
    return _prefix_negated(context)
