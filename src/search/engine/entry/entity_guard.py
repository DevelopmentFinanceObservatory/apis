"""Find the countries a parser reading names that its query does not (`unsupported_entities`).

The parser writes every place under its English name with the spelling fixed, so a badly
misspelt name can come back as a confident, wrong country: a GNI question with "bangladseh"
read as Canada. An entity text that is a name resolvekit's geo modules (`GEO_MODULE_IDS`)
store for a country is checked; anything else ("World", "Sub-Saharan Africa", "World Bank")
passes. The query is split into words, and every run of words that is a country's stored name
(in any language), its ISO3 code or an English adjective or people form (`country_adjectives`:
"German", "Germans") is a match. Matches are taken longest first without overlap, so "Papua New
Guinea" claims "Guinea" and "Dominican Republic" claims "Dominican". No match crosses a comma or
semicolon, so "Korea, South Africa" names two countries. A country passes when a taken match is
one of its names. Matching ignores casing, accents and punctuation, except that a name of three
letters or fewer ("US", "KEN") counts only in capitals, since many are everyday words ("can",
"per", "us"). The few in `_ANY_CASING` count in any casing.

A country also passes when words no match took are a close misspelling of one of its names
(`_misspelt`): "Liberis" names Liberia. A word that spells a country exactly names only that
country, so "Austria" does not support a reading of Australia.

Known and accepted: distant typos, typos of names of four letters or fewer, lower-case codes,
shared names ("North and South Sudan") and unspaced scripts send a correct reading to the
fallback. A longer phrase passes the country inside it: "Latin American" names the United States,
"Indian Ocean" India, "French-speaking" and "French Guiana" France, "Latin America" the United
States through its alias "America", and "Central African countries" the Central African Republic
through its alias "Central Africa".
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict
from functools import cache

from rapidfuzz.distance import Levenshtein
from resolvekit import Resolver
from resolvekit.core.api import RoutingMode

from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.entity_resolution.shared import GEO_MODULE_IDS
from search.engine.entry.country_adjectives import ADJECTIVES

_SHORT_NAME = 3

# Short names people write in lower case ("uk aid") that are not everyday words in a query.
_ANY_CASING = frozenset({"drc", "eua", "lao", "rdc", "uae", "uk", "usa"})

# A misspelling differs from the name by at most this share of the longer one's letters. Both
# have more than `_EXACT_ONLY` letters, since in a shorter word one letter makes another name.
_MISSPELT = 0.25
_EXACT_ONLY = 4

_LIST_BREAK = re.compile(r"[,;]")
_DOTTED = re.compile(r"\b(?:[A-Za-z]\.){2,}")


def _fold(text: str, *, casefold: bool = True) -> str:
    """`text` with dotted initials joined ("U.S." as "US"), accents dropped and punctuation
    read as spaces, casefolded if `casefold`."""
    text = _DOTTED.sub(lambda m: m[0].replace(".", ""), text)
    kept = (
        " " if unicodedata.category(char)[0] in "PZS" else char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )
    folded = " ".join("".join(kept).split())
    return folded.casefold() if casefold else folded


@cache
def country_names() -> dict[str, tuple[frozenset[str], ...]]:
    """Every folded country name, ISO3 code or adjective form, with the folded names of every
    country it names. The app builds it at startup, so a failure stops startup."""
    os.environ["RESOLVEKIT_OFFLINE"] = "1"
    resolver = Resolver.lite(
        module_ids=list(GEO_MODULE_IDS), routing_mode=RoutingMode.EXPLICIT, warm=False
    )
    try:
        countries = resolver.store_for("geo").list_entities_by_type("geo.country")
    finally:
        resolver.close()
    table: defaultdict[str, list[frozenset[str]]] = defaultdict(list)
    for country in countries:
        texts = [n.value for n in country.names]
        codes = [c.value for c in country.codes if c.system == "iso3"]
        texts += codes
        texts += (form for code in codes for form in ADJECTIVES.get(code, ()))
        names = frozenset(filter(None, map(_fold, texts)))
        for name in names:
            table[name].append(names)
    if not table:
        raise RuntimeError("resolvekit's geo modules list no countries")
    return {name: tuple(entries) for name, entries in table.items()}


@cache
def _longest_name() -> int:
    """The word count of the longest key of `country_names`, which bounds the runs to try."""
    return max(len(name.split()) for name in country_names())


def _names_in(
    query: str, table: dict[str, tuple[frozenset[str], ...]]
) -> tuple[set[str], list[str | None]]:
    """The table keys `query` writes: every run of whole words that is a key, taken longest
    first and never overlapping a run already taken, so "Papua New Guinea" claims "Guinea".
    Commas and semicolons stay in the word list as ",", which no key contains, so no run crosses one.
    With the keys, the query's folded words in order, None for a comma or where a key took the
    word."""
    written = " , ".join(_fold(c, casefold=False) for c in _LIST_BREAK.split(query)).split()
    words = [word.casefold() for word in written]
    longest = _longest_name()
    runs = [
        (end - start, start, end, key)
        for start in range(len(words))
        for end in range(start + 1, min(start + longest, len(words)) + 1)
        if (key := " ".join(words[start:end])) in table
        and (
            len(key) > _SHORT_NAME
            or key in _ANY_CASING
            or " ".join(written[start:end]) == key.upper()
        )
    ]
    taken: set[int] = set()
    named: set[str] = set()
    for _, start, end, key in sorted(runs, key=lambda run: (-run[0], run[1])):
        if taken.isdisjoint(range(start, end)):
            taken.update(range(start, end))
            named.add(key)
    return named, [None if i in taken or word == "," else word for i, word in enumerate(words)]


def _misspelt(names: frozenset[str], words: list[str | None]) -> bool:
    """Whether a run of the untaken `words` is a close misspelling of one of `names`. A run may
    have one word more or fewer than the name, for a space typed or dropped inside it."""
    for name in names:
        if len(name) <= _EXACT_ONLY:
            continue
        width = len(name.split())
        for size in range(max(1, width - 1), width + 2):
            for start in range(len(words) - size + 1):
                run = [word for word in words[start : start + size] if word is not None]
                written = " ".join(run)
                if len(run) < size or len(written) <= _EXACT_ONLY:
                    continue
                if Levenshtein.normalized_distance(written, name) <= _MISSPELT:
                    return True
    return False


def unsupported_entities(target: Target, query: str) -> list[str]:
    """Where `target` names a country `query` does not, as JSON-style pointers into the
    reading (``entities/0``, ``parts/1/entities/0``), excluded entities included. The
    pointers give only positions, so a log line can name them."""
    entries = [(f"entities/{i}", e.text) for i, e in enumerate(target.entities)]
    for p, part in enumerate(target.parts):
        entries.extend((f"parts/{p}/entities/{i}", e.text) for i, e in enumerate(part.entities))
    table = country_names()
    named, untaken = _names_in(query, table)
    return [
        pointer
        for pointer, text in entries
        if (countries := table.get(_fold(text)))
        and not any(names & named or _misspelt(names, untaken) for names in countries)
    ]
