"""Pins that a part's currency is one its question names (`currency_words`)."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from dfo_apis.search.models.request import ParsedPart, ParsedUnit
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_CURRENCY_NAMES, CURRENCY_ALIASES
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    bound_conversion_catalogue,
)
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.indexes.unit_words.currency_nouns import (
    CURRENCY_NOUNS,
    CURRENCY_SINGULAR_NOUNS,
)
from search.engine.entry.corrections import normalise_read, read_parser_query
from search.engine.entry.currency_names import CURRENCY_NAMES_BY_CODE
from search.engine.entry.interpreted import ReaderContext
from search.engine.entry.parser_read import _request

# A code no question here names, as a reader's wrong one.
_WRONG = "SRD"


def _gdp(place: str, unit: dict | None) -> dict:
    return {"measure": "GDP", "entities": [{"text": place}], "unit": unit}


def _read(query: str, *parts: dict) -> tuple[list[tuple[str | None, str | None]], list[str]]:
    """Each part's currency and unit text, and the messages of the reading's warnings."""
    target = Target.model_validate({"kind": "resolution", "parts": list(parts)})
    request, warnings = _request(target, query=query, routing=False, route_record=None)
    units = [
        (part.unit.currency if part.unit is not None else None, part.unit_text)
        for part in request.parts
    ]
    return units, [warning.message for warning in warnings]


def _parts(query: str, *parts: dict) -> list[ParsedPart]:
    target = Target.model_validate({"kind": "resolution", "parts": list(parts)})
    return _request(target, query=query, routing=False, route_record=None)[0].parts


def _units(query: str, *parts: dict) -> list[ParsedUnit]:
    units = [part.unit for part in _parts(query, *parts)]
    return [unit for unit in units if unit is not None]


def _written() -> dict[str, str]:
    names = {name: code for name, code in CURRENCY_ALIASES.items() if code != _WRONG}
    for nouns in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS):
        names |= {noun: code for code, noun in nouns.items()}
    return names | {code: code for code in ISO_4217_CODES}


@pytest.mark.parametrize("unit", [{"currency": _WRONG}, {"prices": "constant"}, None])
def test_every_name_of_one_currency_is_read_as_that_currency(unit) -> None:
    names = _written()
    assert len(names) > 400
    read = {name: _read(f"GDP of Kenya in constant {name}", _gdp("Kenya", unit)) for name in names}
    assert read == {name: ([(code, None)], []) for name, code in names.items()}


@pytest.mark.parametrize("unit", [{"currency": _WRONG}, {"currency": "DZD"}, None])
def test_a_word_of_several_currencies_is_the_named_country_s_or_a_choice(unit) -> None:
    assert "dinars" in AMBIGUOUS_CURRENCY_NAMES
    assert _read("GDP of Iraq in dinars", _gdp("Iraq", unit)) == ([("IQD", None)], [])
    assert _read("GDP of Kenya in dinars", _gdp("Kenya", unit)) == ([(None, "dinars")], [])


@pytest.mark.parametrize(
    ("words", "code", "read"),
    [
        ("CFA francs", "XOF", "XOF"),
        ("Taiwanese dollars", "USD", "TWD"),
        ("Saudi Arabian riyals", "SDG", "SAR"),
        ("Saudi rials", "KES", "SAR"),
        ("Kenyan shilings", "KES", "KES"),
        ("A$", "AOA", "AUD"),
        ("international dollars", "USD", "PPP"),
        ("Kenya's currency", "KES", "KES"),
        ("Kenya's currency", _WRONG, "KES"),
        ("local currency", "local", "local"),
        ("local currency", _WRONG, "local"),
    ],
)
def test_a_reader_s_code_stays_where_the_words_mean_it(words, code, read) -> None:
    units, warnings = _read(f"GDP of Kenya in {words}", _gdp("Kenya", {"currency": code}))
    assert (units, warnings) == ([(read, None)], [])


@pytest.mark.parametrize(("code", "read"), [("AUD", "AUD"), ("USD", "USD"), (_WRONG, "USD")])
def test_a_word_with_a_usual_reading_is_that_or_the_named_country_s(code, read) -> None:
    units, _ = _read("GDP of Australia in dollars", _gdp("Australia", {"currency": code}))
    assert units == [(read, None)]


def test_a_country_s_word_is_its_national_currency() -> None:
    """Senegal's franc has no noun of its own, so only the conversion tables say which it is."""
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType({"country/SEN": "XOF"}),
        default_base_year=2023,
    )
    with bound_conversion_catalogue(catalogue):
        for words in ("Senegalese francs", "Senegal's currency", "francs"):
            read = _read(f"GDP of Senegal in {words}", _gdp("Senegal", {"currency": "SDG"}))
            assert read == ([("XOF", None)], [])


def test_a_currency_the_question_does_not_name_is_left_out() -> None:
    wrong = {"currency": _WRONG, "prices": "current"}
    assert _read("GDP of Kenya", _gdp("Kenya", wrong)) == ([(None, None)], [])
    # Words that no currency has, which may have meant one, are stated.
    units, (warning,) = _read("GDP of Kenya in Saudi ryials", _gdp("Kenya", wrong))
    assert units == [(None, None)]
    assert "Saudi ryials" in warning


@pytest.mark.parametrize(
    ("query", "codes", "read", "stated"),
    [
        ("GDP of Kenya in Saudi riyals and of Ghana in Qatari riyals", ("KES", "GHS"), ("SAR", "QAR"), None),
        ("GDP of Kenya in euros and of Ghana in Saudi riyals", ("EUR", None), ("EUR", "SAR"), None),
        ("GDP of Kenya and of Ghana in Saudi riyals", (_WRONG, None), ("SAR", "SAR"), None),
        ("GDP of Kenya in euros and of Ghana", ("EUR", None), ("EUR", None), None),
        ("GDP of Kenya in euros and yen and of Ghana in pounds", ("EUR", "GBP"), ("EUR", "GBP"), "yen"),
    ],
)  # fmt: skip
def test_each_part_takes_its_own_currency_and_one_no_part_takes_is_stated(
    query, codes, read, stated
) -> None:
    parts = [
        _gdp(place, None if code is None else {"currency": code})
        for place, code in zip(("Kenya", "Ghana"), codes, strict=True)
    ]
    units, warnings = _read(query, *parts)
    assert tuple(code for code, _ in units) == read
    assert [stated in warning for warning in warnings] == ([] if stated is None else [True])


@pytest.mark.parametrize(
    "query",
    [
        "People of Kenya living on less than $2.15 a day",
        "GDP of Kenya and the euro area",
        "Debt of Kenya denominated in euros",
        "Who won the most aid to Kenya in 2020",
        "Aid to all in Kenya",
    ],
)
def test_a_currency_that_is_no_unit_asks_for_none(query) -> None:
    assert _read(query, _gdp("Kenya", None)) == ([(None, None)], [])


@pytest.mark.parametrize(
    ("place", "words", "code", "qualifiers"),
    [
        ("Saudi Arabia", "in Saudi Arabian riyals", "SAR", []),
        ("Kenya", "denominated in Saudi riyals", None, ["denominated in Saudi riyals"]),
    ],
)
def test_the_unit_of_the_answer_is_no_qualifier_of_its_measure(
    place, words, code, qualifiers
) -> None:
    """Saudi Arabia holds "Saudi", so the words that no field claims are no unit phrase alone."""
    query = f"Debt of {place} {words}"
    target = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [_gdp(place, {"currency": _WRONG}) | {"measure": "debt"}],
        }
    )
    request, _ = _request(target, query=query, routing=False, route_record=None)
    reading = read_parser_query(request.parts, query=query)
    reader = ReaderContext(query=query, reader="parser:test", reading=reading)
    ((part,), _) = normalise_read(reading.parts, reader=reader)
    assert (part.unit.currency if part.unit is not None else None) == code
    assert part.qualifiers == qualifiers


@pytest.mark.parametrize("unit", [{"currency": "THB"}, {"prices": "current"}, None])
@pytest.mark.parametrize(
    ("words", "prices", "base_year"),
    [
        ("in constant Thai baht", "constant", None),
        ("in inflation-adjusted Thai baht", "constant", None),
        ("in 2015 Thai baht", "constant", 2015),
        ("in Thai baht, constant 2015 prices", "constant", 2015),
        ("at constant prices in Thai baht", "constant", None),
        ("in Thai baht in real terms", "constant", None),
        ("in nominal Thai baht", "current", None),
    ],
)
def test_the_prices_written_beside_a_currency_are_asked_for_with_it(
    unit, words, prices, base_year
) -> None:
    [read] = _units(f"GDP of Kenya {words}", _gdp("Kenya", unit))
    assert (read.currency, read.prices, read.base_year) == ("THB", prices, base_year)


@pytest.mark.parametrize(
    ("words", "unit", "start", "read"),
    [
        ("2015 Thai baht", {"currency": "KES"}, 2015, ((None, None), 2015)),
        ("in 2015 Thai baht", {"currency": "KES"}, 2015, (("constant", 2015), None)),
        (
            "in 2020 in 2015 Thai baht",
            {"prices": "constant", "base_year": 2020},
            2015,
            (("constant", 2015), 2020),
        ),
        (
            "in 2015, Thai baht",
            {"prices": "constant", "base_year": 2015},
            None,
            ((None, None), 2015),
        ),
        (
            "in 2015 (Thai baht)",
            {"prices": "constant", "base_year": 2015},
            2015,
            ((None, None), 2015),
        ),
    ],
)
def test_a_year_beside_a_currency_is_its_base_year_or_the_year_of_the_data(
    words, unit, start, read
) -> None:
    dates = [{"kind": "point", "start": str(start), "end": str(start)}] if start else None
    part = _gdp("Kenya", unit) | {"dates": dates}
    [found] = _parts(f"GDP of Kenya {words}", part)
    year = found.dates[0].start if found.dates else None
    assert ((found.unit.prices, found.unit.base_year), year) == read
    assert found.unit.currency == "THB"


_2022_AS_BASE = {"currency": "USD", "prices": "constant", "base_year": 2022}
_AT_2015 = {"prices": "constant", "base_year": 2015}


@pytest.mark.parametrize(
    ("words", "unit", "start", "read"),
    [
        # A year of the data that a reader wrote as the base year of the currency beside it.
        ("in 2022 in US dollars", _2022_AS_BASE, None, (None, None, "2022")),
        ("en 2022 en dollars américains", _2022_AS_BASE, None, (None, None, "2022")),
        ("en 2022 en dólares", _2022_AS_BASE, None, (None, None, "2022")),
        ("in 2022 in constant dollars", _2022_AS_BASE, None, ("constant", None, "2022")),
        ("in 2022 dollars", _2022_AS_BASE, None, ("constant", 2022, None)),
        ("in 2022 inflation adjusted", _2022_AS_BASE, None, ("constant", None, "2022")),
        ("in 2022 constant dollars", _2022_AS_BASE, None, ("constant", 2022, None)),
        ("in 2022 constant prices", _2022_AS_BASE, None, ("constant", 2022, None)),
        ("2022 (2015 constant US$)", _AT_2015, None, ("constant", 2015, "2022")),
        # Two years that a reader wrote for each other, or of which it lost one.
        ("in 2022 at 2015 prices", _2022_AS_BASE, 2015, ("constant", 2015, "2022")),
        ("in 2022 in 2015 prices", _2022_AS_BASE, None, ("constant", 2015, "2022")),
        ("in 2022 in 2015 prices", _AT_2015, None, ("constant", 2015, "2022")),
        (
            "en 2022 en dollars constants de 2015",
            _2022_AS_BASE,
            2015,
            ("constant", 2015, "2022"),
        ),
        # A base year is no year of the data, and a reading that is right stays.
        ("in constant prices of 2015", _AT_2015, 2015, ("constant", 2015, None)),
        ("2022 a precios constantes de 2015", _AT_2015, 2022, ("constant", 2015, "2022")),
        ("2022 in konstanten Preisen von 2015", _AT_2015, 2022, ("constant", 2015, "2022")),
    ],
)
def test_each_year_is_the_base_of_the_prices_or_a_year_of_the_data(
    words, unit, start, read
) -> None:
    dates = [{"kind": "point", "start": str(start), "end": str(start)}] if start else None
    [found] = _parts(f"GDP of Kenya {words}", _gdp("Kenya", unit) | {"dates": dates})
    year = found.dates[0].start if found.dates else None
    prices, base_year = found.unit.prices, found.unit.base_year
    assert (prices, base_year, year and str(year)) == read


_CONSTANT = {"prices": "constant"}
_USD_2015 = {"currency": "USD", **_AT_2015}


@pytest.mark.parametrize(
    ("query", "unit", "starts"),
    [
        # A price word of the measure makes no base year of the year beside it.
        ("Kenya inflation 2022", None, [2022]),
        ("Kenya inflation 2020 and 2022", None, [2020, 2022]),
        ("in 2022 real GDP of Kenya", None, [2022]),
        ("PIB real 2022 de Kenia", None, [2022]),
        ("2022 price index Kenya", None, [2022]),
        ("Kenya 2022 terms of trade", None, [2022]),
        ("In 2022 price of rice in Kenya", None, [2022]),
        ("Price of rice of 2022 in Kenya", None, [2022]),
        # Constant prices beside the year of the data.
        ("aid to Kenya in 2022 inflation adjusted", _CONSTANT, [2022]),
        ("aid to Kenya in 2022 adjusted for inflation", _CONSTANT, [2022]),
        ("aid to Kenya in 2022 real terms", _CONSTANT, [2022]),
        ("GDP of Kenya in 2022 inflation adjusted to 2015 dollars", _USD_2015, [2022]),
        # A base year written apart from "constant" or "in".
        ("Kenya GDP 2022 (2015 constant US$)", _USD_2015, [2022]),
        ("Kenya GDP 2022 (2015 US$)", _USD_2015, [2022]),
        ("GDP of Kenya, 2015 constant US dollars", _USD_2015, []),
        ("GDP of Kenya with 2015 as the base year", _AT_2015, []),
        ("GDP of Kenya (2015 = 100)", _AT_2015, []),
        ("GDP of Kenya in 2015 money", _AT_2015, []),
        ("GDP of Kenya in 2015 million US dollars", _USD_2015, []),
    ],
)
def test_a_reading_with_its_years_apart_stays(query, unit, starts) -> None:
    dates = [{"kind": "point", "start": str(year), "end": str(year)} for year in starts]
    [found] = _parts(query, _gdp("Kenya", unit) | {"dates": dates})
    read = found.unit.model_dump(exclude_none=True) if found.unit is not None else None
    assert (read, [date.start for date in found.dates or ()]) == (unit, starts)


@pytest.mark.parametrize(
    ("query", "unit", "span"),
    [
        ("GDP of Kenya since 2010 in US dollars", _USD_2015 | {"base_year": 2010}, (2010, None)),
        ("GDP of Kenya since 2010 in 2015 dollars", _USD_2015, (2010, None)),
        (
            "GDP of Kenya in 2021 and 2022 in US dollars",
            _USD_2015 | {"base_year": 2022},
            (2022, 2022),
        ),
        ("PIB du Kenya entre 2010 en dollars constants de 2015", _USD_2015, None),
    ],
)
def test_a_year_that_bounds_the_data_is_no_single_year(query, unit, span) -> None:
    [found] = _parts(query, _gdp("Kenya", unit))
    read = [
        (date.start, date.end or (date.start if date.kind == "point" else None))
        for date in found.dates or ()
    ]
    assert read == ([span] if span else [])


def test_the_years_of_a_range_are_no_base_years() -> None:
    for query in (
        "aid to Kenya in 2010-2020 in constant prices",
        "PIB de Kenia a precios constantes de 2010 a 2020",
    ):
        dates = [{"kind": "range", "start": "2010", "end": "2020"}]
        [found] = _parts(query, _gdp("Kenya", _CONSTANT) | {"dates": dates})
        assert found.unit == ParsedUnit(prices="constant"), query
        assert [(date.start, date.end) for date in found.dates or ()] == [(2010, 2020)], query


def test_the_current_of_a_measure_leaves_constant_prices() -> None:
    query = "current health spending of Kenya in 2022 in constant US dollars"
    [found] = _parts(query, _gdp("Kenya", _2022_AS_BASE) | {"measure": "current health spending"})
    assert found.unit == ParsedUnit(currency="USD", prices="constant")


def test_the_year_of_a_measure_of_prices_is_its_own() -> None:
    for words in ("maize prices of 2022", "2022 prices of maize"):
        part = _gdp("Kenya", {"currency": "USD", "prices": "constant"}) | {
            "measure": "maize prices",
            "dates": [{"kind": "point", "start": "2022", "end": "2022"}],
        }
        [found] = _parts(f"{words} in constant dollars in Kenya", part)
        assert found.unit == ParsedUnit(currency="USD", prices="constant"), words
        assert [date.start for date in found.dates or ()] == [2022], words


def test_each_part_keeps_to_the_base_year_of_its_own_prices() -> None:
    aid, gdp = _parts(
        "Compare aid to Kenya in 2015 prices and GDP in constant prices",
        _gdp("Kenya", _AT_2015) | {"measure": "aid"},
        _gdp("Kenya", _CONSTANT),
    )
    assert (aid.unit, gdp.unit) == (
        ParsedUnit(prices="constant", base_year=2015),
        ParsedUnit(prices="constant"),
    )


def test_the_base_year_of_a_shared_currency_word_is_no_date() -> None:
    dates = [{"kind": "point", "start": str(year), "end": str(year)} for year in (2020, 2015)]
    [found] = _parts(
        "GDP of Kenya in 2020 in constant 2015 dinars", _gdp("Kenya", _AT_2015) | {"dates": dates}
    )
    assert [date.start for date in found.dates or ()] == [2020]


def test_constant_local_currency_keeps_both() -> None:
    [read] = _units(
        "GDP of Kenya in constant local currency", _gdp("Kenya", {"prices": "constant"})
    )
    assert (read.currency, read.prices) == ("local", "constant")


@pytest.mark.parametrize(
    "form",
    ["Aid to Kenya in {} 4 sectors", "Aid in {} African countries", "Pledged in {}26",
     "Pledged in {} 28", "The {} programme in Kenya"],
)  # fmt: skip
def test_no_code_before_a_word_it_qualifies_asks_for_a_currency(form) -> None:
    read = {code: _read(form.format(code), _gdp("Kenya", None)) for code in ISO_4217_CODES}
    assert {code for code, found in read.items() if found != ([(None, None)], [])} == set()


@pytest.mark.parametrize(
    "query",
    [
        "Aid to countries in the CFA franc zone",
        "Aid from the rand monetary area",
        "Aide aux pays de la zone franc",
        "Aid to Kenya in PEN and paper",
        "Cereal yield of Kenya in pounds per hectare",
        "Aid in RAND Corporation studies",
        "In sum, aid to Kenya",
    ],
)
def test_words_that_hold_a_currency_s_name_ask_for_none(query) -> None:
    assert _read(query, _gdp("Kenya", None)) == ([(None, None)], [])


@pytest.mark.parametrize(
    ("words", "code"),
    [
        ("en dollars canadiens", "CAD"),
        ("en dólares canadienses", "CAD"),
        ("en francs CFA", "XOF"),
        ("en francs CFA", "XAF"),
        ("en francos CFA", "XOF"),
        ("in rands", "ZAR"),
        ("en yens", "JPY"),
        ("in $CAD", "CAD"),
        ("in CAD$", "CAD"),
        ("in Canadian $", "CAD"),
        ("in the currency of each country", "KES"),
        ("in KES since 2000", "KES"),
        ("in TRY and euros", "TRY"),
        ("in PPP dollars", "PPP"),
        ("in US cents per pound", "USD"),
    ],
)
def test_a_code_that_the_words_can_mean_stays(words, code) -> None:
    units, _ = _read(f"GDP of Kenya {words}", _gdp("Kenya", {"currency": code}))
    assert units == [(code, None)]


@pytest.mark.parametrize("query", ["US$ aid to Sierra Leone", "Aid in US$ to Sierra Leone"])
def test_the_leone_of_sierra_leone_is_no_currency(query) -> None:
    assert _read(query, _gdp("Sierra Leone", {"currency": "USD"})) == ([("USD", None)], [])


@pytest.mark.parametrize(("place", "code"), [("Cameroun", "XAF"), ("Sénégal", "XOF")])
def test_a_country_says_which_cfa_franc(place, code) -> None:
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType({"country/CMR": "XAF", "country/SEN": "XOF"}),
        default_base_year=2023,
    )
    with bound_conversion_catalogue(catalogue):
        read = _read(f"Aide au {place} en francs CFA", _gdp(place, {"currency": "XOF"}))
    assert read == ([(code, None)], [])


def test_every_french_spanish_and_portuguese_name_is_read_as_its_currency() -> None:
    names = {name: code for code, each in CURRENCY_NAMES_BY_CODE.items() for name in each}
    names = {name: code for name, code in names.items() if not name.endswith(" cfa")}
    assert CURRENCY_NAMES_BY_CODE.keys() == ISO_4217_CODES
    read = {
        name: _read(f"PIB du Kenya en {name}", _gdp("Kenya", {"currency": "KES"})) for name in names
    }
    wrong = {name: found for name, found in read.items() if found != ([(names[name], None)], [])}
    assert wrong == {}
