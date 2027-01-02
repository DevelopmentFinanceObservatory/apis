"""The closed lists of words that restrict nothing in a query, and the negation cues."""

from __future__ import annotations

import re

# Flow cues "to", "from" and "by" stay out, as do "and", "or" and "in", which join two measures or a
# measure and its scope.
JOINING_WORDS = frozenset(
    {"a", "an", "the", "of", "who", "which", "that", "is", "are", "was", "were"}
)

JOINING_PREPOSITIONS = frozenset(
    {
        "of", "in", "to", "from", "by", "for", "on", "at", "with", "within", "as", "per",
        "than", "into", "over", "across", "since", "between",
    }
)  # fmt: skip


FUNCTION_WORDS = (
    JOINING_WORDS
    | JOINING_PREPOSITIONS
    | frozenset(
        {
            "and", "or", "do", "does", "did", "be", "been", "has", "have", "had", "what",
            "how", "i", "me", "my", "you", "your", "we", "our", "it", "its", "this", "these",
            "those", "there", "s",
        }
    )
)  # fmt: skip

# Words that name the quantity counted. A word that restricts flows ("private", "grant") stays out.
AMOUNT_WORDS = frozenset(
    {
        "spending", "spend", "expenditure", "funding", "financing", "total", "figures",
        "amount", "amounts", "money", "flows",
    }
)  # fmt: skip

DATA_WORDS = frozenset({"data", "statistics", "numbers", "information", "indicators", "series"})

ASKING_WORDS = frozenset(
    {
        "much", "many", "more", "most", "global", "show", "find", "give", "list", "compare",
        "search", "tell", "get", "see", "versus", "vs", "compared", "comparison",
    }
)  # fmt: skip

TIME_WORDS = frozenset(
    {
        "latest", "recent", "current", "last", "past", "next", "year", "years", "yearly", "annual",
        "annually", "decade", "decades", "month", "months", "quarter", "century", "today", "now",
    }
)  # fmt: skip

# "committed" stays out: commitments are a different measure.
FLOW_VERBS = frozenset(
    {
        "received", "receive", "receives", "receiving", "given", "provided", "disbursed",
        "spent", "going", "goes", "went", "reported", "reports", "owe", "owes", "owed", "lent",
    }
)  # fmt: skip

# On a shape with no denominator these restrict.
RATIO_WORDS = frozenset({"share", "ratio", "percent", "percentage", "proportion"})

# Only a shape measuring a count states them.
COUNT_WORDS = frozenset({"number", "numbers"})

# Only a count of persons states them.
PERSON_WORDS = frozenset({"population", "populations", "people", "persons"})

# A "no" or "never" that answers what came before ("No, count it including ...") negates nothing
# after it. A "not" is never a reply.
NEGATORS = ("not", "no", "never")
_DISCOURSE_OPENERS = ("ok", "okay", "hmm", "oh", "ah", "well", "sorry", "actually")
_CLAUSE_CLOSE = r"(?:\s*[,.;:!?)\u2013\u2014]|\s*-(?=\s)|\s*--)"
_SENTENCE_CLOSE = r"\s*[.!?]"
_SENTENCE_STARTS = (r"\A", r"\A\s", r"[.!?]", r"[.!?]\s", r"[.!?]\s\s")
_OPENING_LOOKBEHINDS = (
    *_SENTENCE_STARTS,
    *(
        f"{start}{word}{gap}"
        for start in _SENTENCE_STARTS[:2] + _SENTENCE_STARTS[3:4]
        for word in _DISCOURSE_OPENERS
        for gap in (r"\s", r",\s")
    ),
)
_OPENS = "(?:^|" + "|".join(f"(?<={look})" for look in _OPENING_LOOKBEHINDS) + ")"
_NOT_OPENS = "".join(f"(?<!{look})" for look in _OPENING_LOOKBEHINDS)
INTERJECTION = re.compile(
    rf"{_OPENS}(?:no\b(?={_CLAUSE_CLOSE})|never\b(?={_SENTENCE_CLOSE}))", re.IGNORECASE
)

# An interjection is no cue.
NEGATION_CUE = re.compile(
    rf"\b(?:not\b|{_NOT_OPENS}(?:no|never)\b|no\b(?!{_CLAUSE_CLOSE})|never\b(?!{_SENTENCE_CLOSE})|"
    r"non|excluding|exclude|excludes|except|without|other\s+than|rather\s+than|excl|"
    r"(?:everything|all)\s+but|(?:apart|aside)\s+from)\b",
    re.IGNORECASE,
)
