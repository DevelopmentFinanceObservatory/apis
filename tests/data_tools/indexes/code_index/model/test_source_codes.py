"""The `source_codes` block loads into `CodeIndex` lookups from a publisher's series code to
the StatVars it names, and back, and the loader refuses a code row the StatVar rows
contradict."""

from __future__ import annotations

import json
import re

import pytest

from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.types import IndexFormatError, NationalCurrency
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_IDS = "provenance/WorldBankInternationalDebtStatistics"
_WEO = "provenance/IMFWorldEconomicOutlook"
_OTHER = "provenance/OtherPublisher"


def _listed(dcid: str, *provenances: str) -> dict:
    return {
        "dcid": dcid,
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
        "measurement_denominator": None,
        "observation_properties": ["financingRecipient"],
        "constraint_properties": {"financialFlowType": "ServicingPayment"},
        "datasets": list(provenances),
    }


def _document(source_codes: list[dict]) -> dict:
    """The CRS fixture plus four listed StatVars: an IDS aggregate and its by-creditor
    variant, a WEO StatVar, and one StatVar of a third publisher."""
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["listed_statvars"] = [
        _listed("Ids_Aggregate", _IDS),
        _listed("Ids_ByCreditor", _IDS),
        _listed("Weo_Gdp", _WEO),
        _listed("Other_Series", _OTHER),
    ]
    payload["source_codes"] = source_codes
    return payload


_ROWS = [
    {"provenance": _IDS, "code": "DT.TDS.DEGG.CD", "dcids": ["Ids_Aggregate", "Ids_ByCreditor"]},
    {"provenance": _IDS, "code": "SHARED.CD", "dcids": ["Ids_Aggregate"]},
    {"provenance": _OTHER, "code": "SHARED.CD", "dcids": ["Other_Series"]},
    {"provenance": _WEO, "code": "NGDP", "dcids": ["Weo_Gdp"]},
    {"provenance": _WEO, "code": "NGDPD", "dcids": ["Weo_Gdp"]},
]


def test_a_code_names_its_statvars_by_provenance_and_each_statvar_its_codes():
    index = parse_index(_document(_ROWS))

    assert index.source_code_members("DT.TDS.DEGG.CD") == {
        _IDS: ("Ids_Aggregate", "Ids_ByCreditor")
    }
    assert index.source_code_members("dt.tds.degg.cd") == {
        _IDS: ("Ids_Aggregate", "Ids_ByCreditor")
    }
    assert index.source_code_members("SHARED.CD") == {
        _IDS: ("Ids_Aggregate",),
        _OTHER: ("Other_Series",),
    }
    assert index.source_code_members("NOT.HELD") == {}

    assert index.source_codes_of("Weo_Gdp") == ((_WEO, "NGDP"), (_WEO, "NGDPD"))
    assert index.source_codes_of("Ids_Aggregate") == (
        (_IDS, "DT.TDS.DEGG.CD"),
        (_IDS, "SHARED.CD"),
    )
    assert index.source_codes_of("Ids_ByCreditor") == ((_IDS, "DT.TDS.DEGG.CD"),)
    assert index.source_codes_of("Unknown") == ()
    assert index.source_code_provenances == {_IDS, _OTHER, _WEO}

    assert index.shared_codes(_WEO, "ngdp") == ("NGDPD",)
    assert index.shared_codes(_IDS, "DT.TDS.DEGG.CD") == ("SHARED.CD",)
    assert index.shared_codes(_IDS, "SHARED.CD") == ("DT.TDS.DEGG.CD",)
    assert index.shared_codes(_OTHER, "SHARED.CD") == ()
    assert index.shared_codes(_WEO, "DT.TDS.DEGG.CD") == ()
    assert index.shared_codes(_IDS, "NOT.HELD") == ()


_UNIT_ROWS = [
    {"provenance": _IDS, "code": "DT.TDS.DEGG.CD", "dcids": ["Ids_Aggregate"]},
    {
        "provenance": _WEO,
        "code": "NGDP",
        "dcids": ["Weo_Gdp"],
        "unit": {"national_currency": {"role": "observationAbout"}},
    },
    {"provenance": _WEO, "code": "NGDPD", "dcids": ["Weo_Gdp"], "unit": "CurrencyUSD"},
]


def test_a_code_row_loads_its_unit_pin_and_a_row_without_one_pins_nothing():
    index = parse_index(_document(_UNIT_ROWS))

    assert index.source_code_unit(_WEO, "NGDPD") == "CurrencyUSD"
    assert index.source_code_unit(_WEO, "ngdp") == NationalCurrency(role="observationAbout")
    assert index.source_code_unit(_IDS, "DT.TDS.DEGG.CD") is None
    assert index.source_code_unit(_WEO, "NOT.HELD") is None
    assert index.source_code_unit(_OTHER, "NGDP") is None
    assert [row.unit for row in parse_index(_document(_ROWS)).source_codes] == [None] * 5
    # `shared_codes` keeps naming every co-held code, whatever the pins.
    assert index.shared_codes(_WEO, "NGDP") == ("NGDPD",)


_NATIONAL = NationalCurrency(role="observationAbout")
# NGDPD pinned to US dollars beside an unpinned sibling, which the release refuses
# (`SOURCE_CODE_UNIT_PINS_INCOMPLETE`) and the index still reads as not standing alone.
_HALF_PINNED_ROWS = [
    {"provenance": _WEO, "code": "NGDP", "dcids": ["Weo_Gdp"]},
    {"provenance": _WEO, "code": "NGDPD", "dcids": ["Weo_Gdp"], "unit": "CurrencyUSD"},
]


# NGDPD pinned to US dollars with no sibling code sharing its StatVar.
_LONE_PINNED_ROWS = [
    {"provenance": _WEO, "code": "NGDPD", "dcids": ["Weo_Gdp"], "unit": "CurrencyUSD"},
]


@pytest.mark.parametrize(
    ("rows", "code", "unit", "stands"),
    [
        (_UNIT_ROWS, "NGDPD", "CurrencyUSD", True),
        (_LONE_PINNED_ROWS, "NGDPD", "CurrencyUSD", True),
        (_LONE_PINNED_ROWS, "NGDPD", "CurrencyEUR", False),
        (_LONE_PINNED_ROWS, "NGDPD", None, False),
        (_UNIT_ROWS, "NGDP", _NATIONAL, True),
        (_UNIT_ROWS, "NGDP", "CurrencyUSD", False),
        (_UNIT_ROWS, "NGDPD", None, False),
        (_ROWS, "NGDP", None, False),
        (_HALF_PINNED_ROWS, "NGDPD", "CurrencyUSD", False),
    ],
    ids=[
        "pin-in-its-unit",
        "lone-pin-in-its-unit",
        "lone-pin-in-another-unit",
        "lone-pin-in-no-unit",
        "national-pin",
        "pin-in-another-unit",
        "pin-in-no-unit",
        "unpinned-pair",
        "pin-beside-an-unpinned-sibling",
    ],
)
def test_a_pinned_code_stands_alone_only_in_its_own_distinct_pin(rows, code, unit, stands):
    index = parse_index(_document(rows))

    assert index.code_stands_alone(_WEO, code, unit) is stands


@pytest.mark.parametrize(
    "unit",
    [
        "",
        " CurrencyUSD",
        7,
        {"national_currency": {"role": "somewhere"}},
        {"national_currency": {"role": "origin"}, "extra": 1},
        {"currency": {"role": "origin"}},
    ],
    ids=["empty", "unstripped", "number", "unknown-role", "extra-key", "other-form"],
)
def test_refuses_a_malformed_unit_pin(unit):
    row = {"provenance": _WEO, "code": "NGDP", "dcids": ["Weo_Gdp"], "unit": unit}

    with pytest.raises(IndexFormatError, match="unit"):
        parse_index(_document([row]))


def test_an_index_without_the_block_holds_no_code():
    index = parse_index(json.loads(FIXTURE_PATH.read_text()))

    assert index.source_codes == ()
    assert index.source_code_provenances == frozenset()
    assert index.source_code_members("DT.TDS.DEGG.CD") == {}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"provenance": _IDS, "code": "DT.NEW.CD", "dcids": ["Ids_Unknown"]},
            "no StatVar row",
        ),
        (
            {"provenance": _OTHER, "code": "DT.TDS.DEGG.CD", "dcids": ["Ids_Aggregate"]},
            "whose row carries datasets",
        ),
        ({"provenance": _IDS, "code": "dt.tds.degg.cd", "dcids": ["Ids_Aggregate"]}, "upper"),
        ({"provenance": _IDS, "code": " NGDP", "dcids": ["Ids_Aggregate"]}, "upper"),
        ({"provenance": _IDS, "code": "", "dcids": ["Ids_Aggregate"]}, "non-empty"),
        ({"provenance": _IDS, "code": "EMPTY.CD", "dcids": []}, "names no StatVar"),
        ({"provenance": _IDS, "code": "SHARED.CD", "dcids": ["Ids_ByCreditor"]}, "more than once"),
    ],
    ids=[
        "unknown-dcid",
        "provenance-off-row",
        "lower-case",
        "unstripped",
        "empty-code",
        "no-dcids",
        "pair-twice",
    ],
)
def test_refuses_a_code_row_the_statvar_rows_contradict(row, message):
    with pytest.raises(IndexFormatError, match=message):
        parse_index(_document([*_ROWS, row]))


def test_refuses_a_code_row_missing_a_field():
    with pytest.raises(IndexFormatError, match="malformed"):
        parse_index(_document([{"provenance": _IDS, "code": "NGDP"}]))


def test_the_fixture_index_names_the_debt_service_code_s_aggregate_and_by_creditor_series():
    index = load_index(INDEX_FIXTURE)

    assert index.source_code_members("DT.TDS.DEGG.CD") == {
        _IDS: (
            "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeGG_ByCreditor_Nominal",
            "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeGG_Nominal",
        )
    }
    assert index.shared_codes(_IDS, "DT.TDS.DEGG.CD") == ()
    assert index.shared_codes(_IDS, "DT.NFL.IMFC.CD") == ("DT.NFL.MIDA.CD",)
    assert {row.dcid for row in index.listed_statvars} == {
        dcid for row in index.source_codes for dcid in row.dcids
    }


_LEDGER = "dataset/Ledger"
_NORTH = "provenance/LedgerNorth"


def _ledger_document(provenance: str) -> dict:
    """`_document` with `dataset/Ledger` declared of two member provenances, one StatVar it
    holds, and a code for that StatVar under `provenance`."""
    payload = _document([{"provenance": provenance, "code": "LEDGER.CD", "dcids": ["Ledger_Flow"]}])
    crs = payload["datasets"][0]
    payload["datasets"].append(
        {
            **crs,
            "id": _LEDGER,
            "label": "Ledger",
            "rank": crs["rank"] + 1,
            "members": [_NORTH, "provenance/LedgerSouth"],
        }
    )
    payload["statvars"].append(
        {**payload["statvars"][0], "dcid": "Ledger_Flow", "datasets": [_LEDGER]}
    )
    return payload


def test_a_code_a_member_provenance_asserts_names_a_statvar_its_dataset_holds():
    """A code row carries the provenance asserting the code's arc, a member, and a StatVar
    row the dataset holding it, so the loader compares them through the member map, and
    the index reads the code under the dataset."""
    index = parse_index(_ledger_document(_NORTH))

    assert index.source_code_members("LEDGER.CD") == {_LEDGER: ("Ledger_Flow",)}
    with pytest.raises(IndexFormatError, match="whose row carries datasets"):
        parse_index(_ledger_document(_OTHER))
    elsewhere = _ledger_document(_NORTH)
    elsewhere["statvars"].append({**elsewhere["statvars"][0], "dcid": "Other_Flow"})
    elsewhere["source_codes"][0]["dcids"] = ["Other_Flow"]
    with pytest.raises(IndexFormatError, match=re.escape(f"(dataset {_LEDGER!r})")):
        parse_index(elsewhere)
