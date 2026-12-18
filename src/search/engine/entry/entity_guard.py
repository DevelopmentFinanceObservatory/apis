"""Find the countries a parser reading names that its query does not (`unsupported_entities`).

The parser writes every place under its English name with the spelling fixed, so a badly
misspelt name can come back as a confident, wrong country: a GNI question with "bangladseh"
read as Canada. An entity text that is a name resolvekit's geo modules (`GEO_MODULE_IDS`)
store for a country is checked; anything else ("World", "Sub-Saharan Africa", "World Bank")
passes. A country passes when the query writes one of its stored names, in any language, or
its ISO3 code, as whole words, casing, accents and punctuation aside. An English adjective or
people form of the country ("German", "Germans"; `country_adjectives`) counts as its name. A
name of three letters or fewer ("US", "DRC", "KEN") counts only in capitals.

Known and accepted: typos, lower-case codes and unspaced scripts send a correct reading to the
fallback, and a name inside a longer one ("Guinea" in "Papua New Guinea") passes.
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
    decomposed = unicodedata.normalize("NFKD", text.casefold() if casefold else text)
    kept = (
        " " if unicodedata.category(char)[0] in "PZS" else char
        for char in decomposed
        if not unicodedata.combining(char)
    )
    return " ".join("".join(kept).split())


@cache
def country_names() -> dict[str, tuple[frozenset[str], ...]]:
    """Every folded country name, ISO3 code or adjective form, with the folded names of every country it names.
    The app builds it at startup, so a failure stops startup."""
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


def _named(names: frozenset[str], query: str) -> bool:
    folded, written = f" {_fold(query)} ", f" {_fold(query, casefold=False)} "
    return any(
        f" {name.upper()} " in written if len(name) <= _SHORT_NAME else f" {name} " in folded
        for name in names
    )


def unsupported_entities(target: Target, query: str) -> list[str]:
    """Where `target` names a country `query` does not, as JSON-style pointers into the
    reading (``entities/0``, ``parts/1/entities/0``), excluded entities included. The
    pointers give only positions, so a log line can name them."""
    entries = [(f"entities/{i}", e.text) for i, e in enumerate(target.entities)]
    for p, part in enumerate(target.parts):
        entries.extend((f"parts/{p}/entities/{i}", e.text) for i, e in enumerate(part.entities))
    table = country_names()
    return [
        pointer
        for pointer, text in entries
        if (countries := table.get(_fold(text)))
        and not any(_named(names, query) for names in countries)
    ]
