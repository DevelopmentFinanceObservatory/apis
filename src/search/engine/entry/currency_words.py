"""Take each part's currency from the question's words.

A reader writes a currency as an ISO code, and can write the wrong one: "Saudi riyals" as SRD,
the Surinamese dollar. It can also lose the prices beside it: "constant Thai baht" as THB alone.
`with_written_currencies` reads the currencies the question names (`currency_mentions`). A code the
words can mean stays, and one gives way only to a currency they name as the unit of the answer.

A reader can also take a year of the data for the base year of the prices, and the other way round.
`_with_years_apart` gives each year the part it has in the question (`_year_role`).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from rapidfuzz.distance import OSA

from dfo_apis.search.models.request import ParsedDate, ParsedPart, ParsedUnit
from dfo_apis.search.reading.matches.source_spans import unclaimed_stretches
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    ASKING_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    TIME_WORDS,
)
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.reading.words.unit_lexicon import (
    AMBIGUOUS_CURRENCY_NAMES,
    AMBIGUOUS_ISO_CODES,
    CURRENCY_ALIASES,
    PRICE_BASIS_PHRASES,
    name_key,
)
from dfo_apis.search.reading.words.word_runs import writes_words
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.indexes.unit_words.currency_nouns import (
    CURRENCY_NOUNS,
    CURRENCY_SINGULAR_NOUNS,
)
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from search.engine.entry.currency_names import CURRENCY_NAMES_BY_CODE
from search.engine.entry.entity_guard import country_names

if TYPE_CHECKING:
    from search.engine.entry.question_words import QuestionWords

_LOCAL = "local"
_PPP = "PPP"

# Signs and abbreviations that `unit_lexicon` does not list.
_SIGNS: dict[str, str] = {
    "a$": "AUD", "au$": "AUD", "c$": "CAD", "ca$": "CAD", "hk$": "HKD", "nt$": "TWD",
    "nz$": "NZD", "mx$": "MXN", "can$": "CAD", "cdn$": "CAD", "r$": "BRL", "s$": "SGD", "us$": "USD",
    "ksh": "KES", "kshs": "KES", "tsh": "TZS", "tshs": "TZS", "ush": "UGX", "ushs": "UGX",
    "rp": "IDR", "₦": "NGN", "₵": "GHS", "₽": "RUB", "₺": "TRY", "₫": "VND", "₱": "PHP",
}  # fmt: skip

# Another spelling or another language's word for a currency's last word, as `unit_lexicon` has it.
_OTHER_WORDS: dict[str, str] = {
    "$": "dollars", "£": "pounds",
    "dolar": "dollar", "dolares": "dollars",
    "franco": "franc", "francos": "francs", "libra": "pound", "libras": "pounds",
    "livre": "pound", "livres": "pounds", "roupie": "rupee", "roupies": "rupees",
    "rupia": "rupee", "rupias": "rupees", "rs": "rupees", "dinares": "dinars", "riales": "rials",
    "chelin": "shilling", "chelines": "shillings", "xelim": "shilling", "xelins": "shillings",
    "rublo": "ruble", "rublos": "rubles", "couronne": "kr", "couronnes": "kr", "corona": "kr",
    "coronas": "kr", "coroa": "kr", "coroas": "kr", "yenes": "yen", "yuanes": "yuan",
    "florines": "florins", "reales": "reais", "riyales": "riyals",
}  # fmt: skip
# French, Spanish and Portuguese adjectives for prices, which stand after the currency.
_OTHER_PRICES: dict[str, str] = {
    "constants": "constant", "constantes": "constant",
    "courants": "current", "corrientes": "current", "correntes": "current",
}  # fmt: skip
_CFA = frozenset({"XOF", "XAF"})
# The signs that a code can stand beside.
_SIGN_CODES = frozenset("$€£¥")

_CURRENCY_WORDS = frozenset({"currency", "currencies", "monnaie", "moneda", "moeda"})
# Before "currency", these name each place's own.
_EACH_PLACE_S = frozenset({"local", "national", "own", "its", "their"})
_INTERNATIONAL = frozenset({"international", "intl", "ppp"})
_UNIT_LEAD = frozenset({"in", "into", "en", "em", "as"})
# Between the lead and the currency: "in current", "in millions of", "in constant 2015".
_BETWEEN = (
    frozenset({"current", "nominal", "constant", "real", "the", "of", "prices", "de"})
    | {scale + end for scale in ("thousand", "million", "billion", "trillion") for end in ("", "s")}
    | {"millones", "millon", "milliard", "milliards", "miles", "milhoes", "milhao"}
)
# A currency after one of these and "in" is what the measure is held in, not what it is shown in.
_HELD = frozenset({"denominated", "held", "invoiced", "issued", "payable", "repayable"})
# Words that stand with a price basis: "at constant 2015 prices", "in real terms".
_WITH_PRICES = frozenset({"price", "prices", "terms"})
_PRICE_WORDS = _BETWEEN | _WITH_PRICES | {"inflation", "adjusted", "base", "year"}
_PRICE_NAMES = _WITH_PRICES | {word for name in PRICE_BASIS_PHRASES for word in name.split()}
_CURRENT = frozenset(name for name, prices in PRICE_BASIS_PHRASES.items() if prices == "current")
# "Constant", "real", "inflation" and "adjusted", also the words of a measure.
_CONSTANT = _PRICE_NAMES - _CURRENT - _WITH_PRICES
# Between prices and their base year: "prices of 2015", "dollars constants de 2015".
_OF = frozenset({"of", "de"})
_BESIDE = frozenset({"in", "at", "the", ",", "(", ")"})
# "The CFA franc zone" and "la zona euro" name places.
_AREA = frozenset({"area", "areas", "zone", "zones", "country", "countries", "bloc", "region"})
_ZONE = frozenset({"zone", "zones", "zona", "zonas"})
# Words that no currency qualifies: "in KES since 2000". Before any other word a code or a lone
# singular is no unit: "in SDG targets", "in euro countries".
_JOINING = FUNCTION_WORDS | {
    "during", "until", "through", "each", "every", "against", "about", "vs",
    "et", "ou", "y", "e", "de", "du", "des", "del", "la", "le", "el", "depuis", "entre", "pour", "para",
    "par", "por", "desde", "hasta", "au", "aux", "en", "em", "dans", "sur",
}  # fmt: skip
_AFTER = _JOINING | _PRICE_WORDS | TIME_WORDS | {
    "value", "values", "equivalent",
}  # fmt: skip
# Words of a question that name no prices.
_NO_PRICES = _AFTER | AMOUNT_WORDS | ASKING_WORDS | DATA_WORDS | FLOW_VERBS
# Before a last currency, these make it the object of the question: "the price of the euro".
_BEFORE_OBJECT = _JOINING - _UNIT_LEAD
_AND = frozenset({"and", "or", "et", "ou", "y", "e"})
_PER = frozenset({"per", "par", "por"})
_PERSON = frozenset({"capita", "person", "head", "habitant", "habitante", "year"})

_TOKEN = re.compile(
    r"[A-Za-z]{1,3}\$|[$€£¥₹₩₦₵₽₺₫₱]|\d+(?:[.,]\d+)*|[^\W\d_]+(?:['\u2019\u02bb][^\W\d_]+)*|[^\s\w-]"
)
_YEAR = re.compile(r"(?:19|20)\d\d")


@dataclass(frozen=True, slots=True)
class CurrencyMention:
    """A currency `text` that a question writes from `start` to `end`. `codes` are the ones it
    can mean, `usual` the one it means where nothing says which ("dollars" is USD), None for a
    word with no such reading ("dinars"). `unit` is whether it says what the answer is shown in
    ("in Saudi riyals"), `held` whether it says what the measure is held in ("denominated in
    euros"), `last` whether the question ends with it, and `trails` whether it ends with
    it as a unit without "in" ("Kenya GDP Saudi riyals"). `open` words leave to the reader which of
    `codes` they mean ("CFA francs", or a noun before a word that is not known). `aside` words
    name no currency ("the CFA franc zone", "Brazilian real GDP"). `prices` and `base_year` are
    those the words beside it state (`_prices_beside`)."""

    text: str
    start: int
    end: int
    codes: frozenset[str]
    usual: str | None
    unit: bool
    last: bool
    trails: bool = False
    open: bool = False
    held: bool = False
    aside: bool = False
    prices: PricesKind | None = None
    base_year: int | None = None


@dataclass(frozen=True, slots=True)
class _Word:
    text: str
    key: str
    start: int
    end: int


def _words(query: str) -> list[_Word]:
    words = []
    for found in _TOKEN.finditer(query):
        text = re.sub(r"['\u2019]s$", "", found[0])
        key = name_key(text) or found[0]
        words.append(_Word(found[0], _OTHER_PRICES.get(key, key), found.start(), found.end()))
    return words


@cache
def _codes_by_name() -> dict[str, frozenset[str]]:
    """The codes that each currency's noun, and each run of words that ends one, names: "cfa
    francs" is XAF and XOF, "francs" every franc. In French, Spanish and Portuguese the noun
    comes first: "dollars canadiens"."""
    codes: defaultdict[str, set[str]] = defaultdict(set)
    for nouns in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS):
        for code, noun in nouns.items():
            words = name_key(noun).split()
            for start in range(len(words)):
                codes[" ".join(words[start:])].add(code)
    for name, code in CURRENCY_ALIASES.items():
        codes[name].add(code)
    for name, several in AMBIGUOUS_CURRENCY_NAMES.items():
        codes[name].update(several)
    for code, names in CURRENCY_NAMES_BY_CODE.items():
        for name in names:
            codes[name].add(code)
    for word, noun in _OTHER_WORDS.items():
        codes[word] |= codes[noun]
    codes["¥"].update(("JPY", "CNY"))
    # "Saudi rials" are riyals.
    codes["rial"] = codes["rials"] = codes["rials"] | codes["riyals"]
    # "Real" says a price basis, and "Brazilian real" the currency.
    return {
        name: frozenset(named) for name, named in codes.items() if name not in PRICE_BASIS_PHRASES
    }


@cache
def _noun_codes() -> dict[str, frozenset[str]]:
    """The codes whose noun is each country's name or adjective and one word: "saudi" is SAR.
    "Netherlands Antillean guilders" are none of the Netherlands."""
    codes: defaultdict[str, set[str]] = defaultdict(set)
    for code, noun in CURRENCY_NOUNS.items():
        owner = name_key(noun).split()[:-1]
        plain = [word for word in owner if word not in {"new", "convertible"}]
        table = country_names()
        for place in table.get(" ".join(owner)) or table.get(" ".join(plain), ()):
            codes[place.name].add(code)
    return {name: frozenset(named) for name, named in codes.items()}


def _codes_of_place(words: str) -> frozenset[str]:
    """The national currencies of the country that `words` name: those the conversion tables
    list, with those named after it."""
    catalogue = current_conversion_catalogue()
    national = catalogue.national_currencies if catalogue is not None else {}
    codes: set[str] = set()
    for place in country_names().get(words, ()):
        codes |= _noun_codes().get(place.name, frozenset())
        codes |= {
            code
            for name in place.names
            if len(name) == 3 and (code := national.get(f"country/{name.upper()}")) is not None
        }
    return frozenset(codes)


def _place_before(words: Sequence[_Word], end: int) -> tuple[int, frozenset[str]] | None:
    """Where the country written directly before the word at `end` starts, with its currencies. A
    country's code is one in capitals alone, since "per" is Peru's."""
    for start in range(max(0, end - 4), end):
        text = words[start].text
        if start == end - 1 and len(text) <= 3 and text != text.upper():
            continue
        name = " ".join(word.key for word in words[start:end])
        if name in country_names():
            return start, _codes_of_place(name)
    return None


def _codes_named(run: Sequence[str]) -> tuple[str, frozenset[str]] | None:
    """The name that `run` spells and its codes: in `_OTHER_WORDS`' words, without a plural "s"
    that its noun does not take ("rands"), or as written."""
    known = " ".join(_OTHER_WORDS.get(word, word) for word in run)
    for name in (known, known.removesuffix("s"), " ".join(run)):
        if codes := _codes_by_name().get(name):
            return name, codes
    return None


def _in_country_name(words: Sequence[_Word], at: int) -> bool:
    """Whether the word at `at` is one of several in a country's name: "Sierra Leone"."""
    return any(
        " ".join(word.key for word in words[start:end]) in country_names()
        for start in range(max(0, at - 3), at + 1)
        for end in range(max(at + 1, start + 2), min(len(words), start + 4) + 1)
    )


def _code_at(
    words: Sequence[_Word], at: int, *, shouted: bool
) -> tuple[int, int, frozenset[str], str | None] | None:
    """The ISO code at `at`, with a sign beside it: "KES", "$CAD", "CAD$"."""
    word = words[at]
    signed = word.text in _SIGN_CODES and at + 1 < len(words)
    code = words[at + 1] if signed else word
    name = code.text.removesuffix("$")
    if name.upper() not in ISO_4217_CODES:
        return None
    end = at + 2 if signed else at + 1
    led = at > 0 and words[at - 1].key in _UNIT_LEAD
    shown = signed or name != code.text or not shouted
    found = (name == name.upper() and shown) or (led and name.upper() not in AMBIGUOUS_ISO_CODES)
    return (at, end, frozenset({name.upper()}), name.upper()) if found else None


def _named_at(
    words: Sequence[_Word], at: int, *, shouted: bool
) -> tuple[int, int, frozenset[str], str | None] | None:
    """The currency whose words start at `at`: where they start with the country before them, where
    they end, the codes they can mean and the usual one."""
    if (sign := _SIGNS.get(words[at].text.casefold())) is not None:
        return at, at + 1, frozenset({sign}), sign
    if (coded := _code_at(words, at, shouted=shouted)) is not None:
        return coded
    if _in_country_name(words, at):
        return None
    for size in range(min(7, len(words) - at), 0, -1):
        named = _codes_named([word.key for word in words[at : at + size]])
        if named is None:
            continue
        (name, codes), end = named, at + size
        if at > 0 and words[at - 1].key in _INTERNATIONAL:
            return at - 1, end, frozenset({_PPP}), _PPP
        usual = (
            CURRENCY_ALIASES.get(name)
            or (next(iter(codes)) if len(codes) == 1 else None)
            or ("XOF" if codes == _CFA else None)
        )
        place = _place_before(words, at)
        if place is None:
            return at, end, codes, usual
        # "Senegalese francs" are the franc of Senegal, "Taiwanese dollars" the dollar of Taiwan.
        start, own = place
        own &= codes
        if len(own) == 1:
            return start, end, own, next(iter(own))
        # The word alone would be another country's ("Panamanian dollars" as US dollars).
        return (start, end, codes, None) if len(codes) > 1 else (at, end, codes, usual)
    return None


def _own_currency_at(
    words: Sequence[_Word], at: int
) -> tuple[int, int, frozenset[str], str | None] | None:
    """The currency of the country written beside the word "currency" at `at`: "Kenya's
    currency", "the currency of Kenya", or each place's own in "local currency"."""
    if words[at].key not in _CURRENCY_WORDS:
        return None
    first = at - 1 if at > 0 and words[at - 1].key in _EACH_PLACE_S else at
    place = _place_before(words, first)
    if place is None and first < at:
        return first, at + 1, frozenset({_LOCAL}), _LOCAL
    if place is not None:
        start, codes = place
        return (start, at + 1, codes, next(iter(codes))) if len(codes) == 1 else None
    if at + 2 < len(words) and words[at + 1].key == "of":
        if words[at + 2].key == "each":
            return at, min(len(words), at + 4), frozenset({_LOCAL}), _LOCAL
        for end in range(min(len(words), at + 6), at + 2, -1):
            codes = _codes_of_place(" ".join(word.key for word in words[at + 2 : end]))
            if len(codes) == 1:
                return at, end, codes, next(iter(codes))
    return None


def currency_mentions(query: str) -> list[CurrencyMention]:
    """The currencies `query` names, in order: by their noun, an ISO code, a sign, or as a
    country's or each place's own ("Kenya's currency", "local currency")."""
    words = _words(query)
    shouted = query == query.upper()
    mentions: list[CurrencyMention] = []
    at = 0
    while at < len(words):
        found = _named_at(words, at, shouted=shouted) or _own_currency_at(words, at)
        if found is None:
            at += 1
            continue
        start, end, codes, usual = found
        aside = _is_area(words, start, end) or _is_price_word(words, end)
        prices, base_year = _prices_beside(words, start, end)
        unit = not aside and _stands_alone(words, start, end)
        led = _is_unit(words, start, end) or prices is not None
        mentions.append(
            CurrencyMention(
                text=query[words[start].start : words[end - 1].end],
                start=words[start].start,
                end=words[end - 1].end,
                codes=codes,
                usual=usual,
                unit=unit and led,
                last=not any(word.key[0].isalpha() for word in words[end:]),
                trails=unit and _trails(words, start, end),
                open=len(codes) > 1 and _is_open(words, start, end),
                held=_is_held(words, start),
                aside=aside,
                prices=prices,
                base_year=base_year,
            )
        )
        at = end
    return mentions


def _is_area(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the currency from `start` to `end` names an area: "the CFA franc zone", "the rand
    monetary area", "la zone euro"."""
    after = [word.key for word in words[end : end + 2]]
    if after and (
        after[0] in _AREA or (after[0] in {"monetary", "currency"} and after[-1] in _AREA)
    ):
        return True
    at = start - 1
    while at > 0 and words[at].key in _BEFORE_OBJECT:
        at -= 1
    return at >= 0 and words[at].key in _ZONE


def _is_price_word(words: Sequence[_Word], end: int) -> bool:
    """Whether the name that ends at `end` ends in a word for prices of the measure after it:
    "Brazilian real GDP"."""
    return words[end - 1].key in PRICE_BASIS_PHRASES and not _qualifies_none(words, end)


def _qualifies_none(words: Sequence[_Word], end: int) -> bool:
    return end == len(words) or not words[end].text[0].isalpha() or words[end].key in _AFTER


def _stands_alone(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the currency from `start` to `end` qualifies no word after it. A code or a lone
    singular does in "in SDG targets" and "in euro countries", and pounds are a weight in "pounds
    per hectare"."""
    if end == len(words):
        return True
    after, word = words[end], words[end - 1]
    if after.key in _PER and _OTHER_WORDS.get(word.key, word.key).startswith("pound"):
        return end + 1 == len(words) or words[end + 1].key in _PERSON
    if end - start > 1 or (word.key.endswith("s") and word.text != word.text.upper()):
        return True
    if word.text in AMBIGUOUS_ISO_CODES and after.key in _AND:
        # "In PEN and paper" names no currency, and "in TRY and euros" does.
        nexts = range(end + 1, min(len(words), end + 3))
        return any(_named_at(words, at, shouted=False) for at in nexts)
    if after.text[0].isdigit():
        return _YEAR.fullmatch(after.text) is not None
    return _qualifies_none(words, end)


def _trails(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the question ends with the currency from `start` to `end` as its unit, without "in"
    ("Kenya GDP 2015 Saudi riyals"), or as what the measure is held in ("denominated in euros")."""
    if any(word.key[0].isalpha() for word in words[end:]):
        return False
    at = _before_prices(words, start)
    return at >= 0 and _BEFORE_OBJECT.isdisjoint((words[at].key, words[start - 1].key))


def _is_open(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the words leave to the reader which currency they mean: a name of several words that
    two share ("CFA francs"), or a noun before a word that may be its adjective."""
    if end - start > 1:
        return _codes_named([word.key for word in words[start:end]]) is not None
    return end < len(words) and not _qualifies_none(words, end)


def _is_price(word: _Word) -> bool:
    return word.key in _PRICE_WORDS or _YEAR.fullmatch(word.text) is not None


def _before_prices(words: Sequence[_Word], start: int) -> int:
    """The index of the word before the prices, scale and year written before the one at `start`,
    -1 where the question starts with them."""
    at = start - 1
    while at >= 0 and _is_price(words[at]):
        at -= 1
    return at


def _is_unit(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the currency from `start` to `end` says what the answer is shown in: after "in",
    alone in brackets, or last after a comma. An amount ("$2.15", "5 million dollars") is none."""
    at = _before_prices(words, start)
    if at < 0:
        return False
    if words[at].text == ",":
        return end == len(words)
    if words[at].text == "(":
        return end < len(words) and words[end].text == ")"
    if words[at].key == "to":
        return at > 0 and words[at - 1].key == "converted"
    if words[at].key == "and" and at > 0:
        # "in dollars and euros": the second is shown too.
        return any(_named_at(words, back, shouted=False) for back in range(max(0, at - 3), at))
    return words[at].key in _UNIT_LEAD and not _is_held(words, start)


def _is_held(words: Sequence[_Word], start: int) -> bool:
    """Whether the currency at `start` is the one that the measure is held in, as `_HELD` says."""
    at = _before_prices(words, start)
    return at > 0 and words[at].key in _UNIT_LEAD and words[at - 1].key in _HELD


def _prices_beside(
    words: Sequence[_Word], start: int, end: int
) -> tuple[PricesKind | None, int | None]:
    """The prices, and their base year, that the words beside the currency from `start` to `end`
    state: those directly before it ("constant 2015 Saudi riyals"), else a phrase of its own on
    either side ("at constant prices in Saudi riyals", "Saudi riyals, 2015 prices"). A year alone
    is a base year only in "in 2015 Saudi riyals": that of "GDP 2015 Saudi riyals" and of "2010 to
    2020 euros" is the year of the data."""
    at = _before_prices(words, start) + 1
    stated = _prices_in(words[at:start])
    led = at > 0 and words[at - 1].key in _UNIT_LEAD
    if stated[0] is not None and (led or any(word.key in _PRICE_NAMES for word in words[at:start])):
        return stated
    while at > 0 and words[at - 1].key in _BESIDE:
        at -= 1
    first = _before_prices(words, at) + 1
    last = end
    while last < len(words) and words[last].key in _BESIDE:
        last += 1
    final = last
    while final < len(words) and _is_price(words[final]):
        final += 1
    for phrase in (words[first:at], words[last:final]):
        keys = {word.key for word in phrase}
        # "Real" of "GDP, real" and "current" of "current account" may be the measure's.
        if keys & (_WITH_PRICES | {"constant", "adjusted"}):
            return _prices_in(phrase)
    return None, None


def _prices_in(words: Sequence[_Word]) -> tuple[PricesKind | None, int | None]:
    """The prices that `words` name and their base year, the last year of several ("2022 constant
    2015"). A year alone is of constant prices, and words for both kinds of prices name none."""
    keys = [word.key for word in words]
    pairs = [" ".join(pair) for pair in pairwise(keys)]
    named = {PRICE_BASIS_PHRASES[name] for name in (*keys, *pairs) if name in PRICE_BASIS_PHRASES}
    year = next((int(word.text) for word in reversed(words) if _YEAR.fullmatch(word.text)), None)
    if named == {"current"}:
        return "current", None
    if named == {"constant"} or (not named and year is not None):
        return "constant", year
    return None, None


def with_written_currencies(
    words: QuestionWords, parts: Sequence[ParsedPart]
) -> tuple[list[ParsedPart], tuple[str, ...]]:
    """`parts`, each in a currency that the question names, and the words for a currency
    that no part's unit is in.

    A part keeps the reader's code where the question's words mean it (`_in_currency`). Any other
    gives way to the one they name as the unit. Of several, each part takes its own: the one its
    code is, else the one at its place where there is one for each part, else the only one no part
    has. A part without a currency takes one where the reader gave none to any part, or where the
    question ends with it. A word for several currencies with no usual one ("dinars") is the
    currency of the country the question names, else the part's unit text, which refuses with each
    as a choice (`_in_currency`). The prices written beside a currency go with it (`_at_prices`).

    A currency that is no unit ("US$ aid to Kenya") confirms a reader's code and replaces none.
    Where the question names no currency, a code stays only beside a word that misspells its
    noun ("Kenyan shilings"), and for "PPP"."""
    kept = list(parts)
    codes = [part.unit.currency if part.unit is not None else None for part in parts]
    named = words.currencies
    mentions = [each for each in named if each.unit] or [each for each in named if each.trails]
    if not mentions or not (mentions[0].unit or any(codes)):
        kept, unread = _without_unnamed(words, kept)
        return _with_years_apart(words, parts, kept, named={}), unread

    own = _codes_of_places(kept)
    keys = [word.key for word in _words(words.query)]
    taken: dict[int, int] = {}
    for i, code in enumerate(codes):
        fits = [
            m
            for m, mention in enumerate(mentions)
            if code in mention.codes or (code == _LOCAL and not mention.codes.isdisjoint(own))
        ]
        if fits:
            # Two parts with one code take two mentions of it where there are two.
            taken[i] = next((m for m in fits if m not in taken.values()), fits[0])
    for i, code in enumerate(codes):
        if i in taken:
            continue
        free = [m for m in range(len(mentions)) if m not in taken.values()]
        if len(mentions) == 1:
            if code is not None or not any(codes) or (mentions[0].unit and mentions[0].last):
                taken[i] = 0
        elif len(mentions) == len(parts) and i in free:
            taken[i] = i
        elif not any(codes) and free:
            taken[i] = free[0]
    used = set()
    for i, part in enumerate(kept):
        kept[i] = _with_currency(part, None)
        if (
            i in taken
            and (read := _in_currency(part, mentions[taken[i]], own=own, query=keys)) is not None
        ):
            kept[i] = read
            used.add(mentions[taken[i]].codes)
    unread = [
        mention.text
        for mention in mentions
        if mention.codes not in used
        and not any(
            writes_words(text, mention.text) for text in words.claimed(kept, entities=False)
        )
    ]
    taken_from = {i: mentions[at] for i, at in taken.items()}
    kept = _with_years_apart(words, parts, kept, named=taken_from)
    return kept, tuple(dict.fromkeys(unread))


def _codes_of_places(parts: Sequence[ParsedPart]) -> frozenset[str]:
    """The national currencies of the countries that `parts` name."""
    return frozenset().union(
        *(_codes_of_place(name_key(e.text)) for part in parts for e in part.entities or ())
    )


def _in_currency(
    part: ParsedPart, mention: CurrencyMention, *, own: frozenset[str], query: Sequence[str]
) -> ParsedPart | None:
    """`part` in the currency `mention` names. The reader's code stays where it is the words' usual
    reading, or one they can mean and the currency of a country the question names (`own`). Then
    come the US dollar for "dollars", the currency of the part's country, the usual reading, and
    for a word that several currencies share, that word as unit text, which refuses with each as a
    choice. None where the unit grammar would read that word as another country's."""
    part = _at_prices(part, mention)
    code = part.unit.currency if part.unit is not None else None
    if code == _PPP and _supported(code, query):
        return part
    shown = mention.codes & own
    if mention.codes == _CFA and len(shown) == 1:
        return _with_currency(part, next(iter(shown)))
    if code is not None and (
        code == mention.usual
        or (code in own and _LOCAL in mention.codes)
        or (code in mention.codes and (mention.open or code in own))
    ):
        return part
    if mention.usual == "USD":
        return _with_currency(part, "USD")
    national = mention.codes & _codes_of_places([part])
    if len(national) == 1:
        return _with_currency(part, next(iter(national)))
    if mention.usual is not None:
        return _with_currency(part, mention.usual)
    word = name_key(mention.text).rsplit(" ", 1)[-1]
    word = _OTHER_WORDS.get(word, word)
    if word not in AMBIGUOUS_CURRENCY_NAMES:
        return None
    unit = part.unit or ParsedUnit(currency="USD")
    text = " ".join(str(each) for each in (unit.prices, unit.base_year, word) if each is not None)
    return part.model_copy(update={"unit": None, "unit_text": text})


def _at_prices(part: ParsedPart, mention: CurrencyMention) -> ParsedPart:
    """`part` at the prices written beside `mention`, with the reader's base year for constant
    prices whose words give none. `part` itself where the words name no prices."""
    if mention.prices is None:
        return part
    unit = part.unit or ParsedUnit(prices=mention.prices)
    base_year = mention.base_year or unit.base_year if mention.prices == "constant" else None
    return part.model_copy(
        update={"unit": unit.model_copy(update={"prices": mention.prices, "base_year": base_year})}
    )


type _YearRole = Literal["base", "data", "either"]
"""What a year of a question is: the base year of its prices, a year of its data, or one of the two
where the words do not say which."""


def _year_role(
    words: Sequence[_Word], at: int, *, known: Callable[[_Word], bool], priced: bool
) -> _YearRole:
    """What the year at `at` is, by the phrase of prices it stands in (`_base_year_at`).

    A year in no such phrase, or that opens or ends a range, is one of the data: 2015 of "in 2015 in dollars" and of "GDP 2015
    dollars". The words leave it open beside constant prices ("constant dollars, 2015", "2015
    constant dollars", "adjusted to 2015"), in brackets with a currency ("(2015 US$)"), in a
    question that names a base, and beside a word that is not `known`, which may name prices in a
    language that this module does not read ("Preisen von 2015")."""
    if _in_range(words, at):
        return "data"
    start, end = _price_phrase(words, at)
    if (base := _base_year_at(words, start, end, priced=priced)) is not None:
        return "base" if base == at else "data"
    if at == end - 1 and _states_constant(words[start:at]):
        return "either"
    if at == start and start + 1 < end:
        bracketed = start > 0 and words[start - 1].key == "("
        after = _keys(words[at + 1 : end])
        # "2015 constant dollars", but "2022 real GDP" and "2022 inflation adjusted".
        stated = "prices" in after or bool(after - _PRICE_WORDS)
        if (stated and words[at + 1].key in _CONSTANT) or (bracketed and not _CURRENT & after):
            return "either"
    if "base" in _keys(words) or _keys(words[at + 1 : at + 2]) & {"=", "money"}:
        return "either"
    if end < len(words) and words[end].text[0].isalpha() and not known(words[end]):
        return "either"
    before = start - 1
    while before >= 0 and words[before].key in {",", "(", "to"}:
        before -= 1
    if before < start - 1 and _states_constant(words[slice(*_price_phrase(words, before))]):
        return "either"
    while before >= 0 and words[before].key in _JOINING - _UNIT_LEAD:
        before -= 1
    if before < 0 or not words[before].text[0].isalpha() or words[before].key in _UNIT_LEAD:
        return "data"
    return "data" if known(words[before]) else "either"


def _in_range(words: Sequence[_Word], at: int) -> bool:
    """Whether the year at `at` opens or ends a range: "2010-2020", "2015 a 2020"."""

    def year(position: int) -> bool:
        return 0 <= position < len(words) and _YEAR.fullmatch(words[position].text) is not None

    return any(
        year(at + step) or (year(at + 2 * step) and words[at + step].key in {"to", "a"})
        for step in (-1, 1)
    )


def _price_phrase(words: Sequence[_Word], at: int) -> tuple[int, int]:
    """Where the run of prices, scales, years and currencies around the word at `at` starts and
    ends: "2015" of "in 2015 in dollars", "constant 2015 US dollars"."""
    inside = [_is_price(word) for word in words]
    here = 0
    while here < len(words):
        found = _named_at(words, here, shouted=False)
        end = here + 1 if found is None else found[1]
        if found is not None:
            inside[found[0] : end] = [True] * (end - found[0])
        here = end
    start = end = at
    while start > 0 and inside[start - 1]:
        start -= 1
    while end < len(words) and inside[end]:
        end += 1
    return start, max(end, at + 1)


def _keys(words: Sequence[_Word]) -> frozenset[str]:
    return frozenset(word.key for word in words)


def _states_constant(phrase: Sequence[_Word]) -> bool:
    named = _keys(phrase)
    return bool(named & _CONSTANT) and not named & _CURRENT


def _base_year_at(words: Sequence[_Word], start: int, end: int, *, priced: bool) -> int | None:
    """Where the phrase of prices from `start` to `end` writes its base year: beside the words for
    the prices ("constant 2015 dollars", "2015 prices", "prices of 2015", "base year 2015"), else,
    after "in", before the currency ("in 2015 dollars"). A word that a measure can hold says
    nothing: "inflation 2022", "in 2022 real GDP", "2022 price index", and "2022 prices of maize"
    where a part measures prices (`priced`)."""
    if not _CURRENT.isdisjoint(word.key for word in words[start:end]):
        return None
    years = [
        at
        for at in range(start, end)
        if _YEAR.fullmatch(words[at].text) and not _in_range(words, at)
    ]
    prices = frozenset() if priced else frozenset({"prices"})
    for at in years:
        before = [word.key for word in words[start:at]]
        after = words[at + 1].key if at + 1 < end else ""
        if (
            before[-1:] == ["constant"]
            or before[-2:] == ["base", "year"]
            or (
                before[-1:] and before[-1] in _OF and not (prices | {"constant"}).isdisjoint(before)
            )
            or after in prices | {"base"}
        ):
            return at
    if not years or years[0] != start or start + 1 >= end:
        return None
    led = start > 0 and words[start - 1].key in _UNIT_LEAD | {"at"}
    after = _keys(words[start + 1 : end])
    return start if led and after - _PRICE_WORDS and not after & _PRICE_NAMES else None


def _with_years_apart(
    words: QuestionWords,
    given: Sequence[ParsedPart],
    parts: Sequence[ParsedPart],
    *,
    named: Mapping[int, CurrencyMention],
) -> list[ParsedPart]:
    """`parts` with each year of the question as the base year or as a date, by what it is
    (`_year_role`). `given` are the parts as the reader wrote them, and `named` the mention each
    part's currency is from.

    A reader's base year that is a year of the data becomes a date of the part, and its constant
    prices stay only where words name them. A date that is the base year of the part's prices alone
    leaves the dates. A
    part of a base year and no date takes the one year of the data that no field holds."""
    written = _words(words.query)
    years = {at: int(word.text) for at, word in enumerate(written) if _YEAR.fullmatch(word.text)}
    if not years:
        return [*parts]
    held = {name_key(word) for text in words.claimed(given) for word in text.split()}
    places = words.places

    priced = any("prices" in part.variable_text.casefold().split() for part in given)

    def known(word: _Word) -> bool:
        """Whether the word names no prices: a joining word, or one a field or a place holds."""
        return (
            word.key in _NO_PRICES
            or word.key in held
            or any(place.start <= word.start < place.end for place in places)
        )

    roles: defaultdict[int, set[_YearRole]] = defaultdict(set)
    for at, year in years.items():
        roles[year].add(_year_role(written, at, known=known, priced=priced))
    bases = [year for year, role in roles.items() if "base" in role]
    constant = bool(_keys(written) & _CONSTANT) or not words.currencies
    out = []
    for i, (part, own) in enumerate(zip(parts, given, strict=True)):
        read = own.unit.base_year if own.unit is not None else None
        base_alone = [
            d for d in part.dates or () if d.kind == "point" and roles.get(d.start or 0) == {"base"}
        ]
        dates = [d for d in part.dates or () if d not in base_alone]
        bounds = {year for date in dates for year in (date.start, date.end)}
        moved = read is not None and (
            roles.get(read) == {"data"} or (roles.get(read) == {"either"} and read in bounds)
        )
        unit = part.unit
        written_unit = named.get(i)
        mention = written_unit if len(parts) > 1 else None
        if unit is not None and mention is None and unit.prices != "current":
            base = unit.base_year if not moved or unit.base_year != read else None
            alone = len(parts) == 1 and unit.prices == "constant"
            if base is None and len(bases) == 1 and (moved or alone):
                base = bases[0]
            stays = base is not None or not moved or constant
            unit = _unit(unit, prices=unit.prices if stays else None, base_year=base)
        elif unit is not None and mention is not None and moved and mention.prices is None:
            unit = _unit(unit, prices=None, base_year=None)
        if base_alone:
            asked = unit.base_year if unit is not None else None
            if asked is None and written_unit is not None:
                asked = written_unit.base_year
            dates = [d for d in part.dates or () if d not in base_alone or d.start != asked]
        if moved and all(date.kind == "point" for date in dates) and read not in bounds:
            dates += _dates_at(written, [at for at, year in years.items() if year == read][:1])
        elif not dates and part.time_text is None and (bases or moved or read in roles):
            free = {
                year: at
                for at, year in years.items()
                if roles[year] == {"data"} and str(year) not in held
            }
            dates = _dates_at(written, [*free.values()]) if len(free) == 1 else []
        out.append(part.model_copy(update={"unit": unit, "dates": dates or None}))
    return out


def _dates_at(words: Sequence[_Word], years: Sequence[int]) -> list[ParsedDate]:
    """The date of each of `years`, as the word before it says ("since 2010" is open at its end),
    and none where that word joins it in a way that `parse_time_text` does not read."""
    dates = []
    for at in years:
        before = words[at - 1].key if at else ","
        read, _ = parse_time_text(f"{before} {words[at].text}", current_year=current_year())
        if len(read) == 1:
            start, end = (int(year) if year else None for year in (read[0].start, read[0].end))
            dates.append(ParsedDate(kind=read[0].kind, start=start, end=end))
        elif before not in _JOINING - _UNIT_LEAD - _OF - _AND - {"for", "pour", "para"}:
            dates.append(ParsedDate(kind="point", start=int(words[at].text)))
    return dates


def _unit(unit: ParsedUnit, **members: object) -> ParsedUnit | None:
    """`unit` with `members` in place of its own, None where nothing is left of it."""
    stated = {**unit.model_dump(), **members}
    stated = {name: value for name, value in stated.items() if value is not None}
    return ParsedUnit.model_validate(stated) if stated else None


def _with_currency(part: ParsedPart, code: str | None) -> ParsedPart:
    if part.unit is not None:
        unit = _unit(part.unit, currency=code)
    else:
        unit = ParsedUnit(currency=code) if code is not None else None
    return part.model_copy(update={"unit": unit})


def _without_unnamed(
    words: QuestionWords, parts: list[ParsedPart]
) -> tuple[list[ParsedPart], tuple[str, ...]]:
    """`parts` without each currency that no word of the question supports, and the words after "in"
    that no field of theirs holds, which may have meant it. The currencies it names, none of them a
    unit, support theirs, and words `aside` do not."""
    asides = [each for each in words.currencies if each.aside]
    keys = [
        word.key
        for word in _words(words.query)
        if not any(each.start <= word.start < each.end for each in asides)
    ]
    held = frozenset().union(*(each.codes for each in words.currencies if not each.aside))
    dropped = False
    for i, part in enumerate(parts):
        code = part.unit.currency if part.unit is not None else None
        if code is None or code in held or _supported(code, keys):
            continue
        parts[i] = _with_currency(part, None)
        dropped = True
    return parts, tuple(_unread_units(words, parts)) if dropped else ()


def _supported(code: str, words: Sequence[str]) -> bool:
    """Whether a word supports `code`: one for a place's own currency or for purchasing power, the
    code itself, or a misspelling of the last word of its noun."""
    if code == _LOCAL:
        return not _CURRENCY_WORDS.isdisjoint(words) or bool({"lcu", "local"} & set(words))
    if code == _PPP:
        return bool({"ppp", "parity", "international", "intl"} & set(words))
    if code.casefold() in words or (code == "USD" and not {"cent", "cents"}.isdisjoint(words)):
        return True
    heads = {
        name_key(nouns[code]).rsplit(" ", 1)[-1]
        for nouns in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS)
        if code in nouns
    }
    return any(len(head) >= 5 and OSA.distance(head, word) <= 1 for head in heads for word in words)


def _unread_units(words: QuestionWords, parts: Sequence[ParsedPart]) -> Iterator[str]:
    """The stretches of the question after "in" with a word that no field of `parts` holds."""
    for stretch in unclaimed_stretches(words.query, claimed=words.claimed(parts)):
        before = _words(words.query[: words.query.find(stretch)])
        if before and before[-1].key in _UNIT_LEAD | {"("}:
            yield stretch
