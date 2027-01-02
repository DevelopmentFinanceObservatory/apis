"""Match the countries and regions a query names with the ones its parser reading names.

The parser can turn a badly misspelt name into a confident wrong country ("bangladseh" as Canada),
so its reading is checked against the query as typed. Matches are whole words, longest first, never
across a list mark. A name of three letters or fewer counts only in capitals, since many are
everyday words. Missed matches only send a correct reading to the fallback.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

from rapidfuzz import process
from rapidfuzz.distance import OSA
from resolvekit import Resolver
from resolvekit.core.api import RoutingMode

from dfo_apis.search.runtime.clients.parser_contract import Target, names_axis
from dfo_data_tools.indexes.entity_resolution.shared import GEO_MODULE_IDS
from search.engine.entry.country_adjectives import ADJECTIVES
from search.engine.entry.region_names import REGIONS

_SHORT_NAME = 3

# Written in lower case ("uk aid") and not everyday words.
_ANY_CASING = frozenset({"drc", "eua", "lao", "rdc", "uae", "uk", "usa"})

# Iceland's name in German, which English queries use for any island.
_EVERYDAY = frozenset({"island"})

_WRITTEN_OUT = frozenset({"drc", "rdc"})
_ENGLISH_NAME = {"COD": "DR Congo", "COG": "Republic of Congo", "MKD": "North Macedonia"}

# One letter turns many shorter words into a name's ("women" into "Aomen", Macau).
_SHORTEST_TYPO = 6
_LONG_WORD = 9
# Correctly spelt words close to a name, as "malaria" is to "Malasia".
_NOT_TYPOS = frozenset(
    {
        "americanas",  # codespell:ignore
        "americanos",
        "americas",
        "australe",
        "australes",
        "boliviano",
        "bolivianos",
        "cameron",
        "chifre",
        "finish",
        "francs",
        "geberland",
        "guayana",
        "guianas",
        "guyanas",
        "hungry",
        "kurdistan",
        "malaria",
        "manganese",
        "persian",
        "persians",
        "schneiden",
        "siberia",
        "standards",
        "ukanda",
        "vienna",
    }
)
# Foreign-language names left as typed: also an English word, part of another name or shared.
_LEFT_AS_TYPED = frozenset(
    {"chili", "columbia", "granada", "grenade", "islas virgenes", "marshall"}
)
# Longer names whose country or region words are left as typed.
_LONGER_NAMES = (
    "africa del sur",
    "afrika kusini",
    "afrika ya kusini",
    "ocean indien",  # codespell:ignore
    "ilhas virgens dos estados unidos",
    "iles vierges des etats unis",
    "islas virgenes de los estados unidos",
    "jamhuri ya afrika ya kati",
)

# Bodies often named after a region. A query naming one keeps its regions as typed.
_BODIES = frozenset(
    {
        "asociacion",
        "associacao",
        "association",
        "banco",
        "bank",
        "banki",
        "banque",
        "comision",  # codespell:ignore
        "comissao",
        "commission",
        "communaute",
        "comunidad",
        "comunidade",
        "conseil",
        "consejo",
        "conselho",
        "corporacion",
        "entwicklungsbank",
        "gemeinschaft",
        "jumuiya",
        "kommission",
        "umoja",
        "uniao",
        "union",
        "verband",
        "zentralbank",
    }
)

_LIST_BREAK = re.compile(r"[,;:/|()\n\uff0c\u3001\u060c]")
_WORD = re.compile(rf"{_LIST_BREAK.pattern}|(?:(?!{_LIST_BREAK.pattern})\S)+")
_DOTTED = re.compile(r"\b(?:[A-Za-z]\.){2,}")


@dataclass(frozen=True, slots=True)
class Place:
    name: str
    names: frozenset[str]
    english: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Written:
    key: str
    typed: str
    start: int
    end: int


def _fold(text: str, *, casefold: bool = True) -> str:
    text = _DOTTED.sub(lambda m: m[0].replace(".", ""), text)
    kept = (
        " " if unicodedata.category(char)[0] in "PZS" else char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )
    folded = " ".join("".join(kept).split())
    return folded.casefold() if casefold else folded


@cache
def country_names() -> dict[str, tuple[Place, ...]]:
    """Built at startup, so a failure stops startup."""
    os.environ["RESOLVEKIT_OFFLINE"] = "1"
    resolver = Resolver.lite(
        module_ids=list(GEO_MODULE_IDS), routing_mode=RoutingMode.EXPLICIT, warm=False
    )
    try:
        records = resolver.store_for("geo").list_entities_by_type("geo.country")
    finally:
        resolver.close()
    table: defaultdict[str, list[Place]] = defaultdict(list)
    for record in records:
        codes = [c.value for c in record.codes if c.system == "iso3"]
        forms = [*codes, *(form for code in codes for form in ADJECTIVES.get(code, ()))]
        english = _folded([*(n.value for n in record.names if n.lang == "en"), *forms])
        country = Place(
            name=next(filter(None, map(_ENGLISH_NAME.get, codes)), record.canonical_name),
            names=english | _folded(n.value for n in record.names),
            english=english,
        )
        for name in country.names:
            table[name].append(country)
    if not table:
        raise RuntimeError("resolvekit's geo modules list no countries")
    return {name: tuple(countries) for name, countries in table.items()}


@cache
def place_names() -> dict[str, tuple[Place, ...]]:
    table = dict(country_names())
    for region in REGIONS:
        english = _folded([region.name, *region.english, *region.forms])
        place = Place(region.name, names=english | _folded(region.other), english=english)
        for name in place.names:
            table[name] = (*table.get(name, ()), place)
    return table


@cache
def _region_words() -> frozenset[str]:
    return frozenset(
        word for name in place_names().keys() - country_names().keys() for word in name.split()
    )


def _folded(texts: Iterable[str]) -> frozenset[str]:
    return frozenset(filter(None, map(_fold, texts)))


@cache
def _adjectives() -> frozenset[str]:
    regions = (form for region in REGIONS for form in region.forms)
    return _folded([*(form for forms in ADJECTIVES.values() for form in forms), *regions])


@cache
def _longest_name() -> int:
    return max(len(name.split()) for name in place_names())


@cache
def _long_name_words() -> tuple[str, ...]:
    words = {word for name in country_names() for word in name.split()}
    return tuple(sorted(word for word in words if len(word) >= _SHORTEST_TYPO))


def _spelt(word: str) -> str:
    """Where several names are as close, all must be of one country, else the word stays."""
    folded = word.casefold()
    if (
        len(folded) < _SHORTEST_TYPO
        or folded in _NOT_TYPOS
        or folded in _region_words()
        or folded in _long_name_words()
    ):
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


def _words(query: str) -> list[tuple[str, int, int]]:
    """A list mark is the word ",", which no country name contains, so no name matches across one."""
    spaced = "".join(
        " " if unicodedata.category(char)[0] in "PZS" and not _LIST_BREAK.match(char) else char
        for char in query
    )
    for initials in _DOTTED.finditer(query):
        spaced = spaced[: initials.start()] + initials[0] + spaced[initials.end() :]
    return [
        (
            "," if _LIST_BREAK.match(word[0]) else _fold(word[0], casefold=False),
            word.start(),
            word.end(),
        )
        for word in _WORD.finditer(spaced)
    ]


def _places_in(query: str) -> list[_Written]:
    table = place_names()
    words = _words(query)
    written = [_spelt(word) for word, _, _ in words]
    folded = [word.casefold() for word in written]
    longest = _longest_name()
    runs = [
        (end - start, start, end, key)
        for start in range(len(words))
        for end in range(start + 1, min(start + longest, len(words)) + 1)
        if (key := " ".join(folded[start:end])) in table
        and (
            len(key) > _SHORT_NAME
            or key in _ANY_CASING
            or " ".join(written[start:end]) == key.upper()
        )
    ]
    taken: set[int] = set()
    found: list[_Written] = []
    for _, start, end, key in sorted(runs, key=lambda run: (-run[0], run[1])):
        if taken.isdisjoint(range(start, end)):
            taken.update(range(start, end))
            typed = " ".join(word.casefold() for word, _, _ in words[start:end])
            found.append(_Written(key, typed, words[start][1], words[end - 1][2]))
    return sorted(found, key=lambda name: name.start)


class WrittenPlace(NamedTuple):
    name: str
    key: str
    start: int
    end: int
    adjective: bool


def written_places(query: str) -> list[WrittenPlace]:
    """A name shared by two places keeps its words as its name, and an everyday word is none."""
    written = []
    for found in _places_in(query):
        places = place_names()[found.key]
        if found.key in _EVERYDAY:
            continue
        name = places[0].name if len(places) == 1 else query[found.start : found.end]
        adjective = found.key in _adjectives()
        written.append(WrittenPlace(name, found.key, found.start, found.end, adjective))
    return written


def same_place(written: WrittenPlace, text: str) -> bool:
    key = _fold(text)
    if key == _fold(written.key) or key == _fold(written.name):
        return True
    return any(written.key in place.names for place in place_names().get(key, ()))


def with_english_names(query: str) -> str:
    """`query` with foreign country and region names in English, and "DRC" written out unless
    "Congo" is there, since the parser reads "DRC's debt" as a source called DRC.
    """
    table = place_names()
    found = _places_in(query)
    folded = _fold(query)
    longer = [name for name in _LONGER_NAMES if name in folded]
    congo = any(name.key == "congo" for name in found)
    body = not _BODIES.isdisjoint(folded.split())
    for name in reversed(found):
        places = table[name.key]
        if name.key in _WRITTEN_OUT:
            foreign = not congo
        else:
            foreign = (
                len(places) == 1
                and len(name.key) > _SHORT_NAME
                and name.typed == name.key
                and name.key not in places[0].english | _LEFT_AS_TYPED
                and not any(name.key in other for other in longer)
                and not (body and name.key not in country_names())
            )
        if foreign:
            query = query[: name.start] + places[0].name + query[name.end :]
    return query


def drops_every_place(target: Target, query: str) -> bool:
    """Whether the reading has no place though the query names one.

    Adjectives do not count (they can name a currency) unless an entity has an axis word. Short
    names outside `_ANY_CASING` do not either, since parts of indicator codes are ISO codes.
    """
    entities = [*target.entities, *(e for part in target.parts for e in part.entities)]
    if target.kind != "resolution" or not all(names_axis(e) for e in entities):
        return False
    uncounted = frozenset[str]() if entities else _adjectives()
    return any(
        name.key in _ANY_CASING or (len(name.key) > _SHORT_NAME and name.key not in uncounted)
        for name in _places_in(query)
    )


def unsupported_entities(target: Target, query: str) -> list[str]:
    """Returns pointers, which give only positions, so a log line can name them."""
    entries = [(f"entities/{i}", e.text) for i, e in enumerate(target.entities)]
    for p, part in enumerate(target.parts):
        entries.extend((f"parts/{p}/entities/{i}", e.text) for i, e in enumerate(part.entities))
    table = place_names()
    named = {name.key for name in _places_in(query)}
    return [
        pointer
        for pointer, text in entries
        if (places := table.get(_fold(text))) and not any(p.names & named for p in places)
    ]
