"""Take each part's currency from the question's words.

A reader writes a currency as an ISO code, and can write the wrong one: "Saudi riyals" as SRD,
the Surinamese dollar. It can also lose the prices beside it: "constant Thai baht" as THB alone.
`with_written_currencies` reads the currencies the question names (`currency_mentions`). A code the
words can mean stays, and one gives way only to a currency they name as the unit of the answer.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise

from rapidfuzz.distance import OSA

from dfo_apis.search.models.doors.request import ParsedPart, ParsedUnit
from dfo_apis.search.reading.matches.source_spans import unclaimed_stretches
from dfo_apis.search.reading.words.unit_lexicon import (
    AMBIGUOUS_CURRENCY_NAMES,
    AMBIGUOUS_ISO_CODES,
    CURRENCY_ALIASES,
    PRICE_BASIS_PHRASES,
    name_key,
)
from dfo_apis.search.reading.words.word_runs import writes_words
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.indexes.unit_words.currency_nouns import (
    CURRENCY_NOUNS,
    CURRENCY_SINGULAR_NOUNS,
)
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from search.engine.entry.currency_names import CURRENCY_NAMES_BY_CODE
from search.engine.entry.entity_guard import country_names
from search.engine.entry.parser_parts import claimed_words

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
    "dolar": "dollar", "dolares": "dollars", "dollaro": "dollar",
    "franco": "franc", "francos": "francs", "libra": "pound", "libras": "pounds",
    "livre": "pound", "livres": "pounds", "roupie": "rupee", "roupies": "rupees",
    "rupia": "rupee", "rupias": "rupees", "rs": "rupees", "dinares": "dinars", "riales": "rials",
    "chelin": "shilling", "chelines": "shillings", "xelim": "shilling", "xelins": "shillings",
    "shilingi": "shillings", "rublo": "ruble", "rublos": "rubles",
    "couronne": "kr", "couronnes": "kr", "corona": "kr", "coronas": "kr", "coroa": "kr",
    "coroas": "kr",
}  # fmt: skip
# First words of the names in `currency_names` that are no currency alone.
_NO_NOUN = frozenset({"nouveau", "nouveaux", "nuevo", "nuevos", "novo", "novos", "som", "sons"})

_CFA = frozenset({"XOF", "XAF"})
# The signs that a code can stand beside.
_SIGN_CODES = frozenset("$€£¥")

# Words of one currency under two spellings: "Saudi rials" are riyals.
_SAME_WORD = {"rial": "riyal", "rials": "riyal", "riyals": "riyal"}

_CURRENCY_WORDS = frozenset({"currency", "currencies", "monnaie", "moneda", "moeda"})
# Before "currency", these name no place's own.
_NO_PLACE_S = frozenset({"foreign", "hard", "reserve", "common", "single"})
# Before "currency", these name each place's own.
_EACH_PLACE_S = frozenset({"local", "national", "own"})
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
_BESIDE = frozenset({"in", "at", "the", ",", "(", ")"})
# "The CFA franc zone" and "la zona euro" name places.
_AREA = frozenset({"area", "areas", "zone", "zones", "country", "countries", "bloc", "region"})
_ZONE = frozenset({"zone", "zones", "zona", "zonas"})
_ARTICLES = frozenset({"the", "a", "an", "of", "de", "du", "des", "del", "do", "la", "le", "el"})
# After a currency's code or its lone singular, these leave it a unit: "in KES since 2000". Any
# other word is one it qualifies: "in SDG targets", "in euro countries".
_AFTER = _PRICE_WORDS | {
    "terms", "value", "values", "amounts", "equivalent", "equivalents", "and", "or", "from",
    "since", "between", "for", "per", "by", "over", "during", "at", "in", "to", "until", "through",
    "with", "as", "on", "than", "each", "every", "annually", "yearly",
    "et", "ou", "y", "e", "o", "du", "des", "del", "depuis", "entre", "pour", "para", "par", "por",
    "desde", "hasta", "au", "aux", "en", "em", "dans", "sur", "constants", "constantes",
    "courants", "corrientes", "correntes",
}  # fmt: skip
_AND = frozenset({"and", "or", "et", "ou", "y", "e", "o"})
_PER = frozenset({"per", "par", "por"})
_PERSON = frozenset({"capita", "person", "head", "inhabitant", "habitant", "habitante", "year"})
# Before a last currency, these make it the object of the question: "the price of the euro".
_BEFORE_OBJECT = _ARTICLES | _PER | {
    "to", "for", "from", "by", "with", "against", "and", "or", "on", "about", "vs",
}  # fmt: skip

_TOKEN = re.compile(
    r"[A-Za-z]{1,3}\$|[$€£¥₹₩₦₵₽₺₫₱]|\d+(?:[.,]\d+)*|[^\W\d_]+(?:['\u2019\u02bb][^\W\d_]+)*|[^\s\w-]"
)


_YEAR = re.compile(r"(?:19|20)\d\d")


@dataclass(frozen=True, slots=True)
class CurrencyMention:
    """A currency `text` that a question writes from `start` to `end`. `codes` are the ones it
    can mean, `usual` the one it means where nothing says which ("dollars" is USD), None for a
    word with no such reading ("dinars"). `unit` is whether it says what the answer is shown in
    ("in Saudi riyals"), `last` whether the question ends with it, and `trails` whether it ends with
    it as a unit without "in" ("Kenya GDP Saudi riyals"). `open` words leave to the reader which of
    `codes` they mean ("CFA francs", or a noun before a word that is not known). `aside` words
    name no currency ("the CFA franc zone", "Brazilian real GDP"). `prices` and `base_year` are those the words beside it
    state (`_prices_beside`)."""

    text: str
    start: int
    end: int
    codes: frozenset[str]
    usual: str | None
    unit: bool
    last: bool
    trails: bool = False
    open: bool = False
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
        words.append(_Word(found[0], name_key(text) or found[0], found.start(), found.end()))
    return words


@cache
def _codes_by_name() -> dict[str, frozenset[str]]:
    """The codes that each currency's noun, and each run of words that ends one, names: "cfa
    francs" is XAF and XOF, "francs" every franc. In French, Spanish and Portuguese the noun comes
    first: "dollars canadiens"."""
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


@cache
def _codes_by_foreign_noun() -> dict[str, frozenset[str]]:
    """The codes of each noun that starts a name in `currency_names`: "soles", "couronnes"."""
    codes: defaultdict[str, set[str]] = defaultdict(set)
    for code, names in CURRENCY_NAMES_BY_CODE.items():
        for noun in {name.split()[0] for name in names} - _NO_NOUN:
            codes[noun].add(code)
    return {
        noun: frozenset(named)
        for noun, named in codes.items()
        if noun not in PRICE_BASIS_PHRASES and noun not in _codes_by_name()
    }


def _spelled(word: str) -> str:
    return _SAME_WORD.get(word, word)


def _codes_named(run: Sequence[str]) -> tuple[str, frozenset[str]] | None:
    """The name that `run` spells and its codes: as written, with its words as `unit_lexicon` has
    them, or without a plural "s" that its noun does not take ("rands")."""
    name = " ".join(run)
    for spelled in (name, " ".join(_OTHER_WORDS.get(word, word) for word in run)):
        for tried in (spelled, spelled.removesuffix("s")):
            codes = _codes_by_name().get(tried) if len(tried) > 2 or tried == name else None
            if codes:
                return tried, codes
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
    if signed or name != code.text:
        found = name == name.upper()
    elif (
        end < len(words) and words[end].start == code.end and re.match(r"\d{1,2}$", words[end].text)
    ):
        return None  # "COP26"
    else:
        led = at > 0 and words[at - 1].key in _UNIT_LEAD
        found = (name == name.upper() and not shouted) or (
            led and name.upper() not in AMBIGUOUS_ISO_CODES
        )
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
        if named is None and size == 1 and _lead(words, at) in {"en", "em"}:
            # "Bats" and "sum" are English words, and these nouns no English ones.
            word = words[at].key
            named = (word, found) if (found := _codes_by_foreign_noun().get(word)) else None
        if named is None:
            continue
        (name, codes), end = named, at + size
        if at > 0 and words[at - 1].key in _INTERNATIONAL and "USD" in codes:
            return at - 1, end, frozenset({_PPP}), _PPP
        usual = (
            CURRENCY_ALIASES.get(name)
            or CURRENCY_ALIASES.get(name.removesuffix("s"))
            or CURRENCY_ALIASES.get(_OTHER_WORDS.get(name, name))
            or (next(iter(codes)) if len(codes) == 1 else None)
            or ("XOF" if codes == _CFA else None)
        )
        place = _place_before(words, at)
        if place is None:
            return at, end, codes, usual
        # "Senegalese francs" are the franc of Senegal, "Taiwanese dollars" the dollar of Taiwan.
        start, own = place
        heads = {_spelled(_OTHER_WORDS.get(word, word)) for word in name.split()[-1:]}
        own = frozenset(
            code
            for code in own
            if code in codes
            or not heads.isdisjoint(
                _spelled(name_key(nouns[code]).rsplit(" ", 1)[-1])
                for nouns in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS)
                if code in nouns
            )
        )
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
    while at > 0 and words[at].key in _ARTICLES:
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
    if after.key in _PER and word.key in {"pound", "pounds", "livre", "livres", "libra", "libras"}:
        return end + 1 == len(words) or words[end + 1].key in _PERSON
    if end - start > 1 or (word.key.endswith("s") and word.text != word.text.upper()):
        return True
    if word.text in AMBIGUOUS_ISO_CODES and after.key in _AND:
        # "In PEN and paper" names no currency, and "in TRY and euros" does.
        nexts = range(end + 1, min(len(words), end + 3))
        return any(_named_at(words, at, shouted=False) for at in nexts)
    if after.text[0].isdigit():
        return _YEAR.fullmatch(after.text) is not None or not word.text[-1].isalpha()
    return _qualifies_none(words, end)


def _trails(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the question ends with the currency from `start` to `end` as its unit, without "in"
    ("Kenya GDP 2015 Saudi riyals"), or as what the measure is held in ("denominated in euros")."""
    if any(word.key[0].isalpha() for word in words[end:]):
        return False
    at = start - 1
    while at >= 0 and (
        words[at].key in _PRICE_WORDS - _ARTICLES or _YEAR.fullmatch(words[at].text)
    ):
        at -= 1
    if at > 0 and words[at].key in _UNIT_LEAD:
        return words[at - 1].key in _HELD
    return at >= 0 and words[at].key not in _BEFORE_OBJECT


def _is_open(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the words leave to the reader which currency they mean: a name of several words that
    two share ("CFA francs"), or a noun after "en" before a word that may be its adjective."""
    if end - start > 1:
        return _codes_named([word.key for word in words[start:end]]) is not None
    led = _lead(words, start) in {"en", "em"}
    return led and end < len(words) and words[end].key not in _AFTER | _ARTICLES


def _lead(words: Sequence[_Word], start: int) -> str:
    """The word before the currency at `start` and before the prices, scale and year beside it."""
    at = start - 1
    while at >= 0 and (words[at].key in _PRICE_WORDS or _YEAR.fullmatch(words[at].text)):
        at -= 1
    return words[at].key if at >= 0 else ""


def _is_unit(words: Sequence[_Word], start: int, end: int) -> bool:
    """Whether the currency from `start` to `end` says what the answer is shown in: after "in",
    or alone in brackets. An amount ("$2.15", "5 million dollars") is none."""
    if end < len(words) and words[end].text[0].isdigit() and words[end - 1].text[-1] in "$€£¥":
        return False
    at = start - 1
    while at >= 0 and (words[at].key in _PRICE_WORDS or _YEAR.fullmatch(words[at].text)):
        at -= 1
    if at < 0:
        return False
    if words[at].text == "(":
        return end < len(words) and words[end].text == ")"
    if words[at].key == "to":
        return at > 0 and words[at - 1].key in {"converted", "convert"}
    if words[at].key == "and" and at > 0:
        # "in dollars and euros": the second is shown too.
        return any(_named_at(words, back, shouted=False) for back in range(max(0, at - 3), at))
    return words[at].key in _UNIT_LEAD and not (at > 0 and words[at - 1].key in _HELD)


def _prices_beside(
    words: Sequence[_Word], start: int, end: int
) -> tuple[PricesKind | None, int | None]:
    """The prices, and their base year, that the words beside the currency from `start` to `end`
    state: those directly before it ("constant 2015 Saudi riyals"), else a phrase of its own on
    either side ("at constant prices in Saudi riyals", "Saudi riyals, 2015 prices"). A year alone
    is a base year only in "in 2015 Saudi riyals": that of "GDP 2015 Saudi riyals" and of "2010 to
    2020 euros" is the year of the data."""

    def price_word(word: _Word) -> bool:
        return word.key in _PRICE_WORDS or _YEAR.fullmatch(word.text) is not None

    at = start
    while at > 0 and price_word(words[at - 1]):
        at -= 1
    stated = _prices_in(words[at:start])
    led = at > 0 and words[at - 1].key in _UNIT_LEAD
    if stated[0] is not None and (led or any(word.key in _PRICE_NAMES for word in words[at:start])):
        return stated
    while at > 0 and words[at - 1].key in _BESIDE:
        at -= 1
    first = at
    while first > 0 and price_word(words[first - 1]):
        first -= 1
    last = end
    while last < len(words) and words[last].key in _BESIDE:
        last += 1
    final = last
    while final < len(words) and price_word(words[final]):
        final += 1
    for phrase in (words[first:at], words[last:final]):
        keys = {word.key for word in phrase}
        # "Real" of "GDP, real" and "current" of "current account" may be the measure's.
        if keys & (_WITH_PRICES | {"constant", "adjusted"}):
            return _prices_in(phrase)
    return None, None


def _prices_in(words: Sequence[_Word]) -> tuple[PricesKind | None, int | None]:
    """The prices that `words` name and their base year. A year alone is of constant prices, and
    words for both kinds of prices name none."""
    keys = [word.key for word in words]
    pairs = [" ".join(pair) for pair in pairwise(keys)]
    named = {PRICE_BASIS_PHRASES[name] for name in (*keys, *pairs) if name in PRICE_BASIS_PHRASES}
    years = {int(word.text) for word in words if _YEAR.fullmatch(word.text)}
    year = next(iter(years)) if len(years) == 1 else None
    if named == {"current"}:
        return "current", None
    if named == {"constant"} or (not named and year is not None):
        return "constant", year
    return None, None


def with_written_currencies(
    parts: Sequence[ParsedPart], *, query: str
) -> tuple[list[ParsedPart], tuple[str, ...]]:
    """`parts`, a reader's of `query`, each in a currency that `query` names, and the words for a
    currency that no part's unit is in.

    A part keeps the reader's code where the question's words mean it (`_in_currency`). Any other
    gives way to the one they name as the unit. Of several, each part takes its own: the one its
    code is, else the one at its place where there is one for each part, else the only one no part
    has. A part without a currency takes one where the reader gave none to any part, or where the
    question ends with it. A word for several currencies with no usual one ("dinars") is the
    currency of the country the question names, else the part's unit text, which refuses with each
    as a choice (`_in_currency`). The prices written beside a currency go with it (`_at_prices`).

    A currency that is no unit ("US$ aid to Kenya") confirms a reader's code and replaces none.
    Where the question names no currency, a code stays only beside a word that misspells its
    noun ("Kenyan shilings"), beside "currency" as each place's own, and for "PPP"."""
    kept = list(parts)
    codes = [part.unit.currency if part.unit is not None else None for part in parts]
    named = currency_mentions(query)
    mentions = [each for each in named if each.unit] or [each for each in named if each.trails]
    if not mentions or not (mentions[0].unit or any(codes)):
        if not any(codes):
            return kept, ()
        return _without_unnamed(kept, query=query, named=named)

    own = _codes_of_places(kept)
    words = [word.key for word in _words(query)]
    taken: dict[int, int] = {}
    for i, code in enumerate(codes):
        if code is None:
            continue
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
        elif (code is not None and len({mentions[m].codes for m in free}) == 1) or (
            not any(codes) and free
        ):
            taken[i] = free[0]
    used = set()
    for i, part in enumerate(kept):
        kept[i] = _with_currency(part, None)
        if (
            i in taken
            and (read := _in_currency(part, mentions[taken[i]], own=own, query=words)) is not None
        ):
            kept[i] = _without_base_year_date(read, part, mentions[taken[i]], query=query)
            used.add(mentions[taken[i]].codes)
    unread = [
        mention.text
        for mention in mentions
        if mention.codes not in used
        and not any(
            writes_words(text, mention.text) for text in claimed_words(kept, entities=False)
        )
    ]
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
    if code == _LOCAL and not mention.codes.isdisjoint(own):
        return part
    if code == _PPP and "USD" in mention.codes and _supported(code, query):
        return part
    shown = mention.codes & own
    if mention.codes == _CFA and len(shown) == 1:
        return _with_currency(part, next(iter(shown)))
    if code is not None and (
        code == mention.usual or (code in mention.codes and (mention.open or code in own))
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
    unit, prices = part.unit, ""
    if unit is not None and unit.base_year is not None:
        prices = f"constant {unit.base_year} "
    elif unit is not None and unit.prices is not None:
        prices = f"{unit.prices} "
    return part.model_copy(update={"unit": None, "unit_text": f"{prices}{word}"})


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


def _without_base_year_date(
    part: ParsedPart, given: ParsedPart, mention: CurrencyMention, *, query: str
) -> ParsedPart:
    """`part` without the date that a reader made of the base year of `mention`: 2015 of "in 2015
    Saudi riyals", where `query` writes that year once. Where the reader (`given`) took the year of
    the data for the base year instead, "in 2020 in 2015 Saudi riyals", that one is the date."""
    year = mention.base_year
    if year is None or not part.dates or len(re.findall(rf"\b{year}\b", query)) > 1:
        return part
    swapped = given.unit.base_year if given.unit is not None else None
    dates = []
    for date in part.dates:
        if date.kind != "point" or date.start != year:
            dates.append(date)
        elif swapped not in (None, year) and re.search(rf"\b{swapped}\b", query):
            dates.append(date.model_copy(update={"start": swapped}))
    return part.model_copy(update={"dates": dates or None})


def _with_currency(part: ParsedPart, code: str | None) -> ParsedPart:
    members = part.unit.model_dump(exclude_none=True) if part.unit is not None else {}
    members.pop("currency", None)
    if code is not None:
        members["currency"] = code
    unit = ParsedUnit.model_validate(members) if members else None
    return part.model_copy(update={"unit": unit})


def _without_unnamed(
    parts: list[ParsedPart], *, query: str, named: Sequence[CurrencyMention]
) -> tuple[list[ParsedPart], tuple[str, ...]]:
    """`parts` without each currency that no word of `query` supports, and the words after "in"
    that no field of theirs holds, which may have meant it. The currencies `named`, none of them a
    unit, support theirs, and words `aside` do not."""
    asides = [each for each in named if each.aside]
    words = [
        word.key
        for word in _words(query)
        if not any(each.start <= word.start < each.end for each in asides)
    ]
    held = frozenset().union(*(each.codes for each in named if not each.aside))
    dropped = False
    for i, part in enumerate(parts):
        code = part.unit.currency if part.unit is not None else None
        if code is None or code in held or _supported(code, words):
            continue
        beside = [at for at, word in enumerate(words) if word in _CURRENCY_WORDS]
        if beside and not any(at > 0 and words[at - 1] in _NO_PLACE_S for at in beside):
            own = _codes_of_places([part])
            parts[i] = part if code in own else _with_currency(part, _LOCAL)
            continue
        parts[i] = _with_currency(part, None)
        dropped = True
    return parts, tuple(_unread_units(parts, query=query)) if dropped else ()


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
    return any(
        len(head) >= 5 and len(word) >= 5 and OSA.distance(head, word) <= 1
        for head in heads
        for word in words
    )


def _unread_units(parts: Sequence[ParsedPart], *, query: str) -> Iterator[str]:
    """The stretches of `query` after "in" with a word that no field of `parts` holds."""
    for stretch in unclaimed_stretches(query, claimed=claimed_words(parts)):
        before = _words(query[: query.find(stretch)])
        if before and before[-1].key in _UNIT_LEAD | {"("}:
            yield stretch
