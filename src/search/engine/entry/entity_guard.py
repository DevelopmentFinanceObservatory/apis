"""Find the places a parser reading names that its query does not: `unsupported_entities`.

The parser writes each place under its English name with the spelling fixed, so an entity's
text need not appear in the query. A badly misspelt name can then come back as a confident,
wrong place: a GNI question with "Bangladesh" and two other words misspelt read as Canada. This
module decides whether the query supports each entity text a reading names.

An entity text is supported when one of these holds, checked in order:

1. Its words appear in the query, casing, accents and punctuation aside.
2. It is "World" and the query has a scope word the contract maps to it (`WORLD_WORDS`).
3. Resolvekit's geo modules, the ones the entity resolver reads its places from
   (`shared.GEO_MODULE_IDS`), resolve it to no place. Organisations, donor agencies and
   groups of people are outside what this module can check, so they pass.
4. A span of the query is one of the names those modules store for the place (any
   language: "Kenia", "Allemagne", "Viet Nam"), or its ISO3 code in any case ("ken").
   A stored name of three letters or fewer counts only in capitals and as written, so the
   ISO2 alias "IN" is not the word "in", and a lowercase ISO3 code that is an everyday
   English word ("can", "per") does not count.
5. A span of the query resolves to the same place, or to a place sharing a stored name
   with it, by any match but resolvekit's fuzzy tier: its spelling correction covers typos
   ("bangladseh", "Keyna") and its name search the demonyms it stores ("Canadian",
   "Swedish", "French"). The fuzzy tier and an ambiguous span do not count, since they
   pair ordinary words with places ("loans" with Laos, "person" with Iran).
6. A word of the query is a demonym of the place by suffix (`_DEMONYM_SUFFIXES`): its
   stem, at least four letters, starts the place's name ("German" for Germany, "Chinese"
   for China), for the demonyms resolvekit misses or maps to another place.

Known misses, which send a correct reading to the fallback: demonyms that share no stem
with the place ("Dutch", "British"), and a region named in another language when
resolvekit files that name under another region id with no name in common ("Afrique de
l'Est" for East Africa).
"""

from __future__ import annotations

import functools
import re
import threading
import unicodedata
from collections.abc import Iterator

from resolvekit import Resolver
from resolvekit.core.api import RoutingMode
from resolvekit.core.model.result import MatchTier

from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.entity_resolution.shared import GEO_MODULE_IDS

WORLD = "World"
WORLD_WORDS = frozenset({"global", "globally", "world", "worldwide"})
"""The scope words the parser contract reads as World (`Target.entities`)."""

_MAX_SPAN_TOKENS = 4
"""The most query words a span joins: "the Democratic Republic of the Congo" aside, every
place name the guard needs to see is this short or shorter."""

_SHORT_NAME = 3
"""Stored names this long or shorter match only in capitals and as written, since many are
codes ("IN", "KE") that equal an English word in lowercase."""

_WORD_CODES = frozenset(
    {"ago", "and", "are", "can", "col", "cub", "dom", "fin", "gin", "guy", "jam", "lie"}
    | {"mac", "mar", "nor", "pan", "per", "ton"}
)
"""ISO3 codes that are everyday English words, which count as a code only in capitals."""

_DEMONYM_SUFFIXES = ("ese", "ian", "ish", "an", "i")
_MIN_STEM = 4

_TOKEN = re.compile(r"\w+")
_resolver_lock = threading.Lock()


@functools.cache
def _resolver() -> Resolver:
    """A resolver over the geo modules alone. Its query cache is off, and calls run under
    `_resolver_lock`, since resolvekit's resolvers are not thread-safe."""
    return Resolver.lite(
        module_ids=list(GEO_MODULE_IDS), routing_mode=RoutingMode.EXPLICIT, cache_size=0
    )


def _fold(text: str) -> str:
    """`text` casefolded, accents dropped and each punctuation mark read as a space."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    kept = (
        " " if unicodedata.category(char)[0] in "PZS" else char
        for char in decomposed
        if not unicodedata.combining(char)
    )
    return " ".join("".join(kept).split())


def _spans(query: str) -> Iterator[str]:
    """Every run of one to `_MAX_SPAN_TOKENS` words of `query`, as the query writes it."""
    tokens = list(_TOKEN.finditer(query))
    for start, first in enumerate(tokens):
        for last in tokens[start : start + _MAX_SPAN_TOKENS]:
            yield query[first.start() : last.end()]


def _places(
    text: str, *, strict: bool = False
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """The ids of the places `text` resolves to (one, or each candidate when ambiguous), the
    names stored for them and their ISO3 codes. Empty when it names no place. `strict`
    counts only a resolved match outside the fuzzy tier."""
    with _resolver_lock:
        result = _resolver().resolve(text, as_result=True, include_entity=True)
        if strict and (not result.is_resolved or result.match_tier == MatchTier.FUZZY):
            entities = []
        elif result.is_resolved and result.entity is not None:
            entities = [result.entity]
        elif result.is_ambiguous:
            entities = [
                entity
                for candidate in result.candidates
                if (entity := _resolver().entity(candidate.entity_id)) is not None
            ]
        else:
            entities = []
    ids = frozenset(entity.entity_id for entity in entities)
    names = frozenset(name.value for entity in entities for name in entity.names)
    codes = frozenset(
        code.value_norm for entity in entities for code in entity.codes if code.system == "iso3"
    )
    return ids, names, codes


def _names_span(span: str, names: frozenset[str], codes: frozenset[str]) -> bool:
    """Whether `span` is one of `names` or an ISO3 code in `codes` (module rule 4)."""
    if len(span) <= _SHORT_NAME and span.isupper() and span in names:
        return True
    folded = _fold(span)
    if any(len(name) > _SHORT_NAME and _fold(name) == folded for name in names):
        return True
    return folded in codes and (span.isupper() or folded not in _WORD_CODES)


def _is_demonym(word: str, place: str) -> bool:
    """Whether `word` is a demonym of `place` by suffix (module rule 6)."""
    folded = _fold(word)
    for suffix in _DEMONYM_SUFFIXES:
        stem = folded.removesuffix(suffix)
        if stem != folded and len(stem) >= _MIN_STEM and _fold(place).startswith(stem):
            return True
    return False


def supported(text: str, query: str) -> bool:
    """Whether `query` supports the entity text `text` (the module's rules, in order)."""
    folded_query = f" {_fold(query)} "
    if f" {_fold(text)} " in folded_query:
        return True
    if text == WORLD and any(f" {word} " in folded_query for word in WORLD_WORDS):
        return True
    ids, names, codes = _places(text)
    if not ids:
        return True
    spans = list(dict.fromkeys(_spans(query)))
    if any(_names_span(span, names, codes) for span in spans):
        return True
    for span in spans:
        span_ids, span_names, _ = _places(span, strict=True)
        if span_ids & ids or span_names & names:
            return True
    return any(_is_demonym(word, text) for word in _TOKEN.findall(query))


def unsupported_entities(target: Target, query: str) -> list[str]:
    """Where `target` names a place `query` does not support (`supported`), as JSON-style
    pointers into the reading: ``entities/0``, ``parts/1/entities/0``. Excluded entities are
    checked too. The pointers carry no text, so a log line can name them."""
    found = [f"entities/{i}" for i, e in enumerate(target.entities) if not supported(e.text, query)]
    for p, part in enumerate(target.parts):
        found.extend(
            f"parts/{p}/entities/{i}"
            for i, entity in enumerate(part.entities)
            if not supported(entity.text, query)
        )
    return found
