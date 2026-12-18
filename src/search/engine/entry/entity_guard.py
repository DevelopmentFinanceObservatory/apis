"""Find the countries a parser reading names that its query does not (`unsupported_entities`).

The parser writes every place under its English name with the spelling fixed, so a badly
misspelt name can come back as a confident, wrong country: a GNI question with "bangladseh"
read as Canada. An entity text that is a name resolvekit's geo modules (`GEO_MODULE_IDS`)
store for a country is checked; anything else ("World", "Sub-Saharan Africa", "World Bank")
passes. The query is split into words, and every run of words that is a name the geo modules
store (country, region or group, in any language), an ISO3 code or an English adjective or
people form (`country_adjectives`: "German", "Germans") is a match. Matches are taken longest
first without overlap, so "Papua New Guinea" claims "Guinea" and "Dominican Republic" claims
"Dominican". A country passes when a taken match is one of its names. Matching ignores casing,
accents and punctuation, except that a name of three letters or fewer ("US", "DRC", "KEN")
counts only in capitals.

Known and accepted: typos, lower-case codes and unspaced scripts send a correct reading to the
fallback, and so does a stored region name that lists countries ("Australia and New Zealand",
"England and Wales"). A region phrase the geo modules do not store passes through its adjective:
"Latin American", "North American" and "South American" name the United States, "Indian Ocean"
names India.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict
from functools import cache

from resolvekit import Resolver
from resolvekit.core.api import RoutingMode

from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.entity_resolution.shared import GEO_MODULE_IDS
from search.engine.entry.country_adjectives import ADJECTIVES

_SHORT_NAME = 3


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
    """Every folded name resolvekit's geo modules store, ISO3 code or adjective form, with the
    folded names of every country it names (none for a region or group name). The app builds it
    at startup, so a failure stops startup."""
    os.environ["RESOLVEKIT_OFFLINE"] = "1"
    resolver = Resolver.lite(
        module_ids=list(GEO_MODULE_IDS), routing_mode=RoutingMode.EXPLICIT, warm=False
    )
    try:
        store = resolver.store_for("geo")
        entities = store.bulk_get_entities(list(store.all_entity_ids())).values()
    finally:
        resolver.close()
    table: defaultdict[str, list[frozenset[str]]] = defaultdict(list)
    for entity in entities:
        texts = [n.value for n in entity.names]
        if entity.entity_type != "geo.country":
            for name in filter(None, map(_fold, texts)):
                table.setdefault(name, [])
            continue
        codes = [c.value for c in entity.codes if c.system == "iso3"]
        texts += codes
        texts += (form for code in codes for form in ADJECTIVES.get(code, ()))
        names = frozenset(filter(None, map(_fold, texts)))
        for name in names:
            table[name].append(names)
    if not any(table.values()):
        raise RuntimeError("resolvekit's geo modules list no countries")
    return {name: tuple(entries) for name, entries in table.items()}


def _names_in(query: str, table: dict[str, tuple[frozenset[str], ...]]) -> set[str]:
    """The table keys `query` writes: every run of whole words that is a key, taken longest
    first and never overlapping a run already taken, so "Papua New Guinea" claims "Guinea"."""
    written = _fold(query, casefold=False).split()
    words = [word.casefold() for word in written]
    runs = [
        (end - start, start, end, key)
        for start in range(len(words))
        for end in range(start + 1, len(words) + 1)
        if (key := " ".join(words[start:end])) in table
        and (len(key) > _SHORT_NAME or " ".join(written[start:end]) == key.upper())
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
