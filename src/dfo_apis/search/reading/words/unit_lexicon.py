"""Versioned lookup data for the unit binder. Keys are lowercase with space-joined phrases, matching
`unit.bind` normalisation.
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict

from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS

LEXICON_VERSION = "unit_lexicon_v4"

# ISO codes that spell English words refuse as bare tokens, whatever their case.

AMBIGUOUS_ISO_CODES: frozenset[str] = frozenset(
    {
        "ALL",  # Albanian lek / "all"
        "BAM",  # Bosnia-Herzegovina mark / "bam"
        "BOB",  # Bolivian boliviano / "bob"
        "COP",  # Colombian peso / "cop"
        "CUP",  # Cuban peso / "cup"
        "GEL",  # Georgian lari / "gel"
        "MAD",  # Moroccan dirham / "mad"
        "MOP",  # Macanese pataca / "mop"
        "PEN",  # Peruvian sol / "pen"
        "RUB",  # Russian ruble / "rub"
        "SOS",  # Somali shilling / "sos"
        "TOP",  # Tongan pa'anga / "top"
        "TRY",  # Turkish lira / "try"
    }
)

# A currency's nouns name it, as does their last word when no other code shares it; a shared last
# word refuses with each code.

# These win over a shared last word.
_CURATED_ALIASES: dict[str, str] = {
    "dollar": "USD",
    "dollars": "USD",
    "pound": "GBP",
    "pounds": "GBP",
    "rupee": "INR",
    "rupees": "INR",
    "riyal": "SAR",
    "riyals": "SAR",
    "dirham": "AED",
    "dirhams": "AED",
    "ruble": "RUB",
    "rubles": "RUB",
    "won": "KRW",
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₹": "INR",
    "₩": "KRW",
    "pound sterling": "GBP",
    "sterling": "GBP",
    "renminbi": "CNY",
    "rmb": "CNY",
    "brazilian reals": "BRL",
    "rouble": "RUB",
    "roubles": "RUB",
    "korean won": "KRW",
    "cfa franc": "XOF",
}

_CURATED_AMBIGUOUS: dict[str, tuple[str, ...]] = {
    "kr": ("DKK", "NOK", "SEK"),
}

# "beside" resolves against bound roles; fixed roles bind even without an entity. Apostrophes are
# removed, so possessives match.

ROLE_CURRENCY_PHRASES: dict[str, str] = {
    "local currency": "beside",
    "national currency": "beside",
    "own currency": "beside",
    "recipient currency": "destination",
    "recipients currency": "destination",
    "donor currency": "origin",
    "donors currency": "origin",
}

# Matched longest first.

PRICE_BASIS_PHRASES: dict[str, str] = {
    "current prices": "current",
    "current terms": "current",
    "nominal terms": "current",
    "constant prices": "constant",
    "real terms": "constant",
    "inflation adjusted": "constant",
    "current": "current",
    "nominal": "current",
    "constant": "constant",
    "real": "constant",
}


UNSUPPORTED_PHRASES: dict[str, str] = {
    "purchasing power parity": "purchasing power parity (PPP) terms are not representable in the currency/prices/base_year request form",
    "per capita": "a per-capita unit is not representable in the currency/prices/base_year request form",
    "percapita": "a per-capita unit is not representable in the currency/prices/base_year request form",
    "ppp": "purchasing power parity (PPP) terms are not representable in the currency/prices/base_year request form",
    "percent": "a percent/share unit is not representable in the currency/prices/base_year request form",
    "%": "a percent/share unit is not representable in the currency/prices/base_year request form",
    "million": "a scale (million/billion/thousand) is not representable in the currency/prices/base_year request form",
    "millions": "a scale (million/billion/thousand) is not representable in the currency/prices/base_year request form",
    "billion": "a scale (million/billion/thousand) is not representable in the currency/prices/base_year request form",
    "billions": "a scale (million/billion/thousand) is not representable in the currency/prices/base_year request form",
    "thousand": "a scale (million/billion/thousand) is not representable in the currency/prices/base_year request form",
    "thousands": "a scale (million/billion/thousand) is not representable in the currency/prices/base_year request form",
}

# Only these are ignored, so a meaningful cue such as an empty "base year" is not lost as a
# stopword.

CONNECTIVE_WORDS: frozenset[str] = frozenset(
    {
        "in",
        "at",
        "prices",
        "terms",
        "of",
        "the",
        "for",
        "years",
    }
)

# Keeps a plain digit run such as "1000" or "9999" from reading as a year.

MIN_YEAR = 1900
MAX_YEAR = 2100


def fold_marks(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def name_key(name: str) -> str:
    folded = fold_marks(name).casefold()
    for mark in ("'", "’", "\u02bb", "."):
        folded = folded.replace(mark, "")
    return " ".join(folded.replace("-", " ").split())


def _derived_names() -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """A key another table reads ("real") is left out."""
    taken = {*PRICE_BASIS_PHRASES, *UNSUPPORTED_PHRASES, *ROLE_CURRENCY_PHRASES, *CONNECTIVE_WORDS}
    full: dict[str, str] = {}
    lemma_codes: defaultdict[str, set[str]] = defaultdict(set)
    code_heads: dict[str, set[str]] = {}
    for code, plural in CURRENCY_NOUNS.items():
        keys = (name_key(plural), name_key(CURRENCY_SINGULAR_NOUNS[code]))
        full.update(dict.fromkeys(keys, code))
        lemma_codes[keys[1].rsplit(" ", 1)[-1]].add(code)
        code_heads[code] = {key.rsplit(" ", 1)[-1] for key in keys}
    head_codes: defaultdict[str, set[str]] = defaultdict(set)
    for code, heads in code_heads.items():
        sharing = lemma_codes[name_key(CURRENCY_SINGULAR_NOUNS[code]).rsplit(" ", 1)[-1]]
        for head in heads:
            head_codes[head] |= sharing
    aliases = dict(full)
    ambiguous: dict[str, tuple[str, ...]] = {}
    for head, codes in head_codes.items():
        if len(codes) == 1:
            aliases.setdefault(head, *codes)
        else:
            ambiguous[head] = tuple(sorted(codes))
    return (
        {key: code for key, code in aliases.items() if key not in taken},
        {key: codes for key, codes in ambiguous.items() if key not in taken},
    )


_DERIVED_ALIASES, _DERIVED_AMBIGUOUS = _derived_names()

CURRENCY_ALIASES: dict[str, str] = {**_DERIVED_ALIASES, **_CURATED_ALIASES}

AMBIGUOUS_CURRENCY_NAMES: dict[str, tuple[str, ...]] = {
    **{key: codes for key, codes in _DERIVED_AMBIGUOUS.items() if key not in CURRENCY_ALIASES},
    **_CURATED_AMBIGUOUS,
}

# Labels used when the graph gives none.
CURRENCY_DISPLAY_NAMES: dict[str, str] = {
    code: CURRENCY_SINGULAR_NOUNS[code]
    for code in sorted(
        AMBIGUOUS_ISO_CODES | {"CHF", "DKK", "MXN", "NOK", "PHP", "SEK", "XAF", "XOF"}
    )
}

MAX_PHRASE_WORDS = max(
    len(phrase.split())
    for phrase in (
        *CURRENCY_ALIASES,
        *AMBIGUOUS_CURRENCY_NAMES,
        *PRICE_BASIS_PHRASES,
        *UNSUPPORTED_PHRASES,
        *ROLE_CURRENCY_PHRASES,
    )
)
