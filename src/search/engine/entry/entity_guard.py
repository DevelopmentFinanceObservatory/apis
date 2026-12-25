"""Match the countries and regions a query names with the ones its parser reading names.

`with_english_names` runs before the parser and writes each country and region the query names in
another language under its English name, the form the parser reads best. Two checks run on the
reading, against the query as the user wrote it: `unsupported_entities` finds the countries and
regions it names that the query does not, and `drops_every_place` a reading with no place for a
query that names one.

The parser writes every place under its English name with the spelling fixed, so a badly misspelt
name can come back as a confident, wrong country: a GNI question with "bangladseh" read as Canada.
An entity text that is a name resolvekit's geo modules (`GEO_MODULE_IDS`) store for a country, or
a name in `region_names`, is checked; anything else ("World", "ASEAN", "World Bank") passes. The
query is split into words, and every run of words that is a country's stored name (in any
language), its ISO3 code or an English adjective or people form (`country_adjectives`: "German",
"Germans"), or a region's name or adjective, is a match. Matches are taken longest first without
overlap, so "Papua New Guinea" claims "Guinea" and "West Africa" claims "Africa". No match crosses
a comma or other list mark (`_LIST_BREAK`), so "Korea, South Africa" names two countries. A place
passes when a taken match is one of its names. Matching ignores casing, accents and punctuation,
except that a name of three letters or fewer ("US", "KEN") counts only in capitals, since many are
everyday words ("can", "per", "us"). The few in `_ANY_CASING` count in any casing.

A misspelt word is first replaced by the word of a country's name closest to it (`_spelt`), so
"bangladseh" names Bangladesh and "Republic of Kennya" names Kenya alone. A word some name uses is
never replaced, so "Austria" does not name Australia.

`with_english_names` leaves a name that is already English as typed, adjectives and codes
included, and a name two countries share ("Congo"). It leaves a misspelt name too, since a word
`_spelt` corrects can be an ordinary one: "salmon" is one letter from "Salomon". "DRC" is the one
abbreviation it writes out (`_WRITTEN_OUT`): the parser reads "DRC's debt" as debt data from a
source called DRC. In a query that names a body, such as a bank or a union (`_BODIES`), it leaves
the regions as typed, since one may be part of the body's name.

Known and accepted: distant typos, typos in words of five letters or fewer, lower-case codes,
shared names ("North and South Sudan", "East and Southern Africa"), a name with a comma ("Bonaire,
Sint Eustatius and Saba"), a misspelt region ("Sub-Sahran Africa") and unspaced scripts send a
correct reading to the fallback. A word outside the names that is one letter from one passes that
country unless `_NOT_TYPOS` lists it, and a longer phrase passes the country inside it: "Indian
Ocean" names India, "French-speaking" and "French Guiana" France.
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

# Short names people write in lower case ("uk aid") that are not everyday words in a query.
_ANY_CASING = frozenset({"drc", "eua", "lao", "rdc", "uae", "uk", "usa"})

# Iceland's name in German, which an English query writes for any island.
_EVERYDAY = frozenset({"island"})

# Abbreviations `with_english_names` writes out.
_WRITTEN_OUT = frozenset({"drc", "rdc"})
# The English name where resolvekit's has a bracket ("Congo [DRC]"), by ISO3 code.
_ENGLISH_NAME = {"COD": "DR Congo", "COG": "Republic of Congo", "MKD": "North Macedonia"}

# `_spelt` leaves a word shorter than this alone, since one letter turns many into a name's word
# ("women" into "Aomen", Macau). A word of `_LONG_WORD` letters may differ by two letters.
_SHORTEST_TYPO = 6
_LONG_WORD = 9
# Words spelt right that are one or two letters from a name, as "malaria" is from "Malasia".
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
# Country names in another language that `with_english_names` leaves as typed, since each is also
# an English word, part of another name or a name two territories share ("Marshall Plan",
# "Columbia University", "Islas Vírgenes").
_LEFT_AS_TYPED = frozenset(
    {"chili", "columbia", "granada", "grenade", "islas virgenes", "marshall"}
)
# Longer names, folded, whose country or region words `with_english_names` leaves as typed.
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

# Words, folded, for a body often named after a region ("Jumuiya ya Afrika Mashariki", the East
# African Community). `with_english_names` leaves every region of a query with one as typed.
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

# What separates the places of a list.
_LIST_BREAK = re.compile(r"[,;:/|()\n\uff0c\u3001\u060c]")
_WORD = re.compile(rf"{_LIST_BREAK.pattern}|(?:(?!{_LIST_BREAK.pattern})\S)+")
_DOTTED = re.compile(r"\b(?:[A-Za-z]\.){2,}")


@dataclass(frozen=True, slots=True)
class Place:
    """A country's or region's English name as the parser should read it, all its folded names,
    and the English ones among them, a country's code and adjective forms included."""

    name: str
    names: frozenset[str]
    english: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Written:
    """A country or region name in a query: its key in `place_names`, the folded words as typed,
    and the characters they span."""

    key: str
    typed: str
    start: int
    end: int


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
def country_names() -> dict[str, tuple[Place, ...]]:
    """Every folded country name, ISO3 code or adjective form, with the countries it names.
    The app builds it at startup, so a failure stops startup."""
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
    """`country_names` and every folded region name, with the places it names: "Central Africa"
    names the region and the Central African Republic. The app builds it at startup."""
    table = dict(country_names())
    for region in REGIONS:
        english = _folded([region.name, *region.english, *region.forms])
        place = Place(region.name, names=english | _folded(region.other), english=english)
        for name in place.names:
            table[name] = (*table.get(name, ()), place)
    return table


@cache
def _region_words() -> frozenset[str]:
    """Every word of a region's name, none of them a misspelt country."""
    return frozenset(
        word for name in place_names().keys() - country_names().keys() for word in name.split()
    )


def _folded(texts: Iterable[str]) -> frozenset[str]:
    return frozenset(filter(None, map(_fold, texts)))


@cache
def _adjectives() -> frozenset[str]:
    """Every folded form in `country_adjectives` and `region_names`."""
    regions = (form for region in REGIONS for form in region.forms)
    return _folded([*(form for forms in ADJECTIVES.values() for form in forms), *regions])


@cache
def _longest_name() -> int:
    """The word count of the longest key of `place_names`, which bounds the runs to try."""
    return max(len(name.split()) for name in place_names())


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
    """`query`'s words, folded but for their casing, with the characters each spans. A list
    mark is the word ",", which no country name contains, so no name is matched across one."""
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
    """The countries and regions `query` writes: every run of whole words that is a
    `place_names` key, taken longest first and never overlapping a run already taken, so "Papua
    New Guinea" claims "Guinea"."""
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
    """A country or region where a query writes it: its English name, the words that name it as
    `_fold` gives them, the characters they span, and whether they are an adjective ("Kenyan")."""

    name: str
    key: str
    start: int
    end: int
    adjective: bool


def written_places(query: str) -> list[WrittenPlace]:
    """The countries and regions `query` writes, in order. One whose words name two places
    ("Congo") has its words as its name. One that is an everyday word (`_EVERYDAY`)
    is none."""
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
    """Whether `text`, an entity a reader gave, may name the place `written`."""
    key = _fold(text)
    if key == _fold(written.key) or key == _fold(written.name):
        return True
    return any(written.key in place.names for place in place_names().get(key, ()))


def with_english_names(query: str) -> str:
    """`query` with each country and region it names in another language under its English name
    ("dette du Tchad" as "dette du Chad"), and "DRC" written out unless "Congo" is written
    too."""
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
    """Whether `target` asks for data with no place at all though `query` names a country or region.

    An entity that holds an axis word ("destination", `parser_contract.names_axis`) is no place.
    An adjective does not count, since it can name a currency ("GDP in Kenyan shillings"), except
    beside such an entity, which may stand where the adjective's country belongs ("Kenyan debt by
    creditor"). An organisation is not in the table ("World Bank loans by recipient"). Nor
    does a name of three letters or fewer outside `_ANY_CASING`, since the parts of an indicator
    code ("NY.GSR.NFCY.KN") are ISO codes too."""
    entities = [*target.entities, *(e for part in target.parts for e in part.entities)]
    if target.kind != "resolution" or not all(names_axis(e) for e in entities):
        return False
    uncounted = frozenset[str]() if entities else _adjectives()
    return any(
        name.key in _ANY_CASING or (len(name.key) > _SHORT_NAME and name.key not in uncounted)
        for name in _places_in(query)
    )


def unsupported_entities(target: Target, query: str) -> list[str]:
    """Where `target` names a country or region `query` does not, as JSON-style pointers into the
    reading (``entities/0``, ``parts/1/entities/0``), excluded entities included. The
    pointers give only positions, so a log line can name them."""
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
