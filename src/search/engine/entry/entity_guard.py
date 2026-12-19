"""Find the countries a parser reading names that its query does not (`unsupported_entities`).

The parser writes every place under its English name with the spelling fixed, so a badly
misspelt name can come back as a confident, wrong country: a GNI question with "bangladseh"
read as Canada. An entity text that is a name resolvekit's geo modules (`GEO_MODULE_IDS`)
store for a country is checked; anything else ("World", "Sub-Saharan Africa", "World Bank")
passes. The query is split into words, and every run of words that is a country's stored name
(in any language), its ISO3 code or an English adjective or people form (`country_adjectives`:
"German", "Germans") is a match. Matches are taken longest first without overlap, so "Papua New
Guinea" claims "Guinea" and "Dominican Republic" claims "Dominican". No match crosses a comma or
other list mark (`_LIST_BREAK`), so "Korea, South Africa" names two countries. A country passes
when a taken match is one of its names. Matching ignores casing, accents and punctuation, except
that a name of three letters or fewer ("US", "KEN") counts only in capitals, since many are
everyday words ("can", "per", "us"). The few in `_ANY_CASING` count in any casing.

A misspelt word is first replaced by the word of a country's name closest to it (`_spelt`), so
"bangladseh" names Bangladesh and "Republic of Kennya" names Kenya alone. A word some name uses
is never replaced, so "Austria" does not name Australia.

Known and accepted: distant typos, typos in words of five letters or fewer, lower-case codes,
shared names ("North and South Sudan"), a name with a comma ("Bonaire, Sint Eustatius and Saba")
and unspaced scripts send a correct reading to the fallback. A word outside the names that is one
letter from one passes that country unless `_NOT_TYPOS` lists it, and a longer phrase passes the
country inside it: "Latin American" names the United States,
"Indian Ocean" India, "French-speaking" and "French Guiana" France, "Latin America" the United
States through its alias "America".
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict
from functools import cache

from rapidfuzz import process
from rapidfuzz.distance import OSA
from resolvekit import Resolver
from resolvekit.core.api import RoutingMode

from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.entity_resolution.shared import GEO_MODULE_IDS
from search.engine.entry.country_adjectives import ADJECTIVES

_SHORT_NAME = 3

# Short names people write in lower case ("uk aid") that are not everyday words in a query.
_ANY_CASING = frozenset({"drc", "eua", "lao", "rdc", "uae", "uk", "usa"})

# `_spelt` leaves a word shorter than this alone, since one letter turns many into a name's word
# ("women" into "Aomen", Macau). A word of `_LONG_WORD` letters may differ by two letters.
_SHORTEST_TYPO = 6
_LONG_WORD = 9
# Words spelt right that are one or two letters from a name, as "malaria" is from "Malasia".
_NOT_TYPOS = frozenset(
    {
        "americas",
        "francs",
        "hungry",
        "kurdistan",
        "malaria",
        "manganese",
        "siberia",
        "standards",
        "vienna",
    }
)

# What separates the places of a list.
_LIST_BREAK = re.compile(r"[,;:/|()\n\uff0c\u3001\u060c]")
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


@cache
def _long_name_words() -> tuple[str, ...]:
    """The words of the `country_names` keys that `_spelt` corrects to."""
    words = {word for name in country_names() for word in name.split()}
    return tuple(sorted(word for word in words if len(word) >= _SHORTEST_TYPO))


def _spelt(word: str) -> str:
    """`word`, or the word of a country's name it misspells: the closest one, at most one letter
    added, dropped, changed or swapped away (two in a word of `_LONG_WORD` letters). Where several
    are as close, each must be a name of the same country."""
    folded = word.casefold()
    if len(folded) < _SHORTEST_TYPO or folded in _NOT_TYPOS or folded in _long_name_words():
        return word
    near = process.extract(
        folded,
        _long_name_words(),
        scorer=OSA.distance,
        score_cutoff=1 if len(folded) < _LONG_WORD else 2,
        limit=None,
    )
    closest = [name for name, distance, _ in near if distance == near[0][1]]
    table = country_names()
    if not closest or (
        len(closest) > 1
        and (closest[0] not in table or len({table.get(name) for name in closest}) > 1)
    ):
        return word
    return closest[0]


def _names_in(query: str, table: dict[str, tuple[frozenset[str], ...]]) -> set[str]:
    """The table keys `query` writes: every run of whole words that is a key, taken longest
    first and never overlapping a run already taken, so "Papua New Guinea" claims "Guinea".
    List marks stay in the word list as ",", which no key contains, so no run crosses one."""
    clauses = (_fold(clause, casefold=False) for clause in _LIST_BREAK.split(query))
    written = [_spelt(word) for word in " , ".join(clauses).split()]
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
    return named


def unsupported_entities(target: Target, query: str) -> list[str]:
    """Where `target` names a country `query` does not, as JSON-style pointers into the
    reading (``entities/0``, ``parts/1/entities/0``), excluded entities included. The
    pointers give only positions, so a log line can name them."""
    entries = [(f"entities/{i}", e.text) for i, e in enumerate(target.entities)]
    for p, part in enumerate(target.parts):
        entries.extend((f"parts/{p}/entities/{i}", e.text) for i, e in enumerate(part.entities))
    table = country_names()
    named = _names_in(query, table)
    return [
        pointer
        for pointer, text in entries
        if (countries := table.get(_fold(text))) and not any(names & named for names in countries)
    ]
