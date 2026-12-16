"""Graph-mapped CurrencyUnit dcids satisfy current-price requests by ISO 4217 code, and
conversion makes every ISO code and role shape expressible at both price bases."""

from __future__ import annotations

import logging

import pytest

from dfo_apis.search.models.terms.identity import IdentityCurrencyRole, IdentityUnitRequest
from dfo_apis.search.retrieval.units.unit_refs import (
    PRICES_UNREAD,
    UnitPrices,
    admits,
    expressible,
    satisfies,
    unit_currency,
    unit_prices,
)
from dfo_apis.search.runtime.errors import GraphDeadlineFailure
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.transport import GraphTransport
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_UNITS = {"CurrencyUSD": "USD", "CurrencyEUR": "EUR", "CurrencyGBP": "GBP"}
# A unit the registry leaves untyped, so only the graph's currency units can name its code.
_GRAPH_ONLY_UNIT = "dc/u/GraphOnlyCurrency"


def _graph(units: dict | None = None, *, raise_on_call: bool = False) -> FakeGraph:
    if raise_on_call:
        return FakeGraph(raise_on_call=True)
    return FakeGraph(currency_units=_UNITS if units is None else units)


def _request(
    currency: str | IdentityCurrencyRole, prices: str, base_year: int | None = None
) -> IdentityUnitRequest:
    kwargs = {"currency": currency, "prices": prices}
    if base_year is not None:
        kwargs["base_year"] = base_year
    return IdentityUnitRequest(**kwargs)


@pytest.mark.parametrize(
    ("dcid", "currency"),
    [("CurrencyUSD", "USD"), ("CurrencyEUR", "EUR"), ("CurrencyGBP", "GBP")],
)
def test_satisfies_a_graph_mapped_dcid_at_current_prices(dcid, currency):
    assert satisfies(_graph(), _request(currency, "current"), dcid, deadline=None)


def test_satisfies_rejects_a_mismatched_currency():
    """A USD dcid does not satisfy a current-price EUR request."""
    assert not satisfies(_graph(), _request("EUR", "current"), "CurrencyUSD", deadline=None)


@pytest.mark.parametrize(
    "dcid",
    ["dc/unknown/unit", "", "CurrencyUSD_2023", "NotInTheGraph"],
)
def test_satisfies_is_total_over_dcids_the_graph_does_not_map(dcid):
    """An unmapped dcid satisfies no current-price request for any mapped currency."""
    graph = _graph()
    for currency in _UNITS.values():
        assert not satisfies(graph, _request(currency, "current"), dcid, deadline=None)


def test_satisfies_never_honours_a_constant_price_request():
    """Native unit refs express current prices; constant-price requests always fail."""
    assert not satisfies(_graph(), _request("USD", "constant", 2023), "CurrencyUSD", deadline=None)


def test_satisfies_fails_closed_on_a_failed_currency_units_read():
    assert not satisfies(
        _graph(raise_on_call=True), _request("USD", "current"), _GRAPH_ONLY_UNIT, deadline=None
    )


@pytest.mark.parametrize(
    ("dcid", "request_", "expected"),
    [
        pytest.param("SDG_CU_USD", ("USD", "current"), True, id="current"),
        pytest.param("undata/UNIT_MEASURE-CR_USD_K", ("USD", "current"), False, id="constant"),
        pytest.param(
            "ConstantPriceUSDollar2015", ("USD", "constant", 2015), True, id="constant-of-a-year"
        ),
        pytest.param("ChainedUSDollarBaseYr2017", ("USD", "constant", 2017), False, id="chained"),
    ],
)
def test_a_registry_priced_unit_satisfies_its_own_prices(dcid, request_, expected):
    """A unit the registry prices states its prices and base year with no graph read, and a
    chain-linked one equals no fixed-base request."""
    graph = _graph(raise_on_call=True)
    assert satisfies(graph, _request(*request_), dcid, deadline=None) is expected


@pytest.mark.parametrize("prices", ["current", "constant"])
@pytest.mark.parametrize("currency", ["USD", "EUR", "JPY", "XOF"])
def test_expressible_admits_every_iso_code_at_both_price_bases(currency, prices):
    base_year = 2024 if prices == "constant" else None
    assert expressible(_request(currency, prices, base_year))


@pytest.mark.parametrize("prices", ["current", "constant"])
@pytest.mark.parametrize("role", ["observationAbout", "origin", "destination"])
def test_expressible_admits_every_role_shape_at_both_price_bases(role, prices):
    base_year = 2024 if prices == "constant" else None
    assert expressible(_request(IdentityCurrencyRole(role=role), prices, base_year))


def test_expressible_refuses_a_pattern_valid_code_outside_iso_4217():
    assert not expressible(_request("XYZ", "current"))


def test_admits_none_for_no_request():
    assert admits(_graph(), None, deadline=None) is None


def test_admits_reduces_a_request_to_a_satisfies_predicate():
    graph = _graph()
    predicate = admits(graph, _request("USD", "current"), deadline=None)
    assert predicate is not None
    assert predicate("CurrencyUSD")
    assert not predicate("CurrencyEUR")
    assert not predicate("dc/unknown/unit")


def test_satisfies_native_facets_the_graph_types_without_an_iso_code_through_the_client_roster(
    monkeypatch,
):
    """Base Data Commons `USDollar` and the `Currency` member `INR` carry no ISO code in the
    graph; the roster `GraphClient.currency_units` returns still maps them, so a USDollar
    facet satisfies a current-price USD request and an INR facet a current-price INR one,
    with no conversion."""

    def fake_post(self, path, payload, *, deadline=None):
        if payload["property"] == "<-typeOf":
            return {
                "data": {
                    "CurrencyUnit": {"arcs": {"typeOf": {"nodes": [{"dcid": "CurrencyUSD"}]}}},
                    "Currency": {"arcs": {"typeOf": {"nodes": [{"dcid": "INR"}]}}},
                }
            }
        return {
            "data": {"CurrencyUSD": {"arcs": {"iso4217AlphaCode": {"nodes": [{"value": "USD"}]}}}}
        }

    monkeypatch.setattr(GraphTransport, "post", fake_post)
    roster = GraphClient(base_url="http://fake/core/api").currency_units()
    graph = _graph(roster)

    assert satisfies(graph, _request("USD", "current"), "USDollar", deadline=None)
    assert satisfies(graph, _request("EUR", "current"), "Euro", deadline=None)
    assert not satisfies(graph, _request("EUR", "current"), "USDollar", deadline=None)
    assert satisfies(graph, _request("INR", "current"), "INR", deadline=None)
    assert not satisfies(graph, _request("USD", "current"), "INR", deadline=None)
    assert not satisfies(graph, _request("INR", "constant", 2022), "INR", deadline=None)


@pytest.mark.parametrize(
    ("dcid", "roster", "currency", "reads_graph"),
    [
        pytest.param("CurrencyKES", {}, "KES", False, id="currency-unit-convention"),
        pytest.param("USDollar", {}, "USD", False, id="currency-unit-of-measure"),
        pytest.param("INR", {}, "INR", False, id="base-dc-currency-member"),
        pytest.param("BGN", {}, "BGN", False, id="withdrawn-bare-code"),
        pytest.param(
            _GRAPH_ONLY_UNIT, {_GRAPH_ONLY_UNIT: "INR"}, "INR", True, id="graph-only-unit"
        ),
        pytest.param("Tonne", {"INR": "INR"}, None, True, id="no-currency"),
        pytest.param("Percent", {"INR": "INR"}, None, False, id="percent"),
        pytest.param("PPPInternationalDollar", {}, None, False, id="purchasing-power"),
        pytest.param("CurrencyXYZW", {}, None, True, id="prefix-without-an-iso-code"),
    ],
)
def test_unit_currency_reads_the_graph_only_past_the_currency_conventions(
    dcid, roster, currency, reads_graph, monkeypatch
):
    graph = _graph(roster)
    reads: list[float | None] = []
    read_roster = graph.currency_units

    def counted(*, deadline: float | None = None) -> dict[str, str]:
        reads.append(deadline)
        return read_roster()

    monkeypatch.setattr(graph, "currency_units", counted)
    assert unit_currency(graph, dcid, deadline=123.0) == currency
    assert reads == ([123.0] if reads_graph else [])


def test_unit_currency_names_no_currency_and_logs_the_unit_when_the_graph_read_fails(caplog):
    with caplog.at_level(logging.WARNING, logger="dfo_apis.search.retrieval.units.unit_refs"):
        assert unit_currency(_graph(raise_on_call=True), _GRAPH_ONLY_UNIT, deadline=None) is None
    assert [record.args[0] for record in caplog.records] == [_GRAPH_ONLY_UNIT]


@pytest.mark.parametrize(
    ("unit", "prices"),
    [
        # A unit only the graph types is unknown after a failed read.
        pytest.param(_GRAPH_ONLY_UNIT, PRICES_UNREAD, id="graph-typed"),
        # The registry types these with no read.
        pytest.param("CurrencyUSD", UnitPrices("current", stated=True), id="registry-money"),
        pytest.param("Percent", None, id="registry-non-currency"),
    ],
)
def test_unit_prices_after_a_failed_graph_read_leaves_only_a_graph_typed_unit_unknown(unit, prices):
    graph = _graph(raise_on_call=True)

    assert unit_prices(graph, unit, "Nominal", deadline=None) == prices


def test_an_expired_deadline_raises_rather_than_naming_no_currency(monkeypatch):
    """A deadline failure is a `GraphInfraError`, yet classification must not read it as "no
    currency": that would serve a EUR unit as `other` after the request budget ran out."""
    graph = _graph()

    def expired(*, deadline: float | None = None) -> dict[str, str]:
        raise GraphDeadlineFailure("graph read deadline exceeded")

    monkeypatch.setattr(graph, "currency_units", expired)
    with pytest.raises(GraphDeadlineFailure):
        unit_currency(graph, _GRAPH_ONLY_UNIT, deadline=0.0)
    with pytest.raises(GraphDeadlineFailure):
        satisfies(graph, _request("USD", "current"), _GRAPH_ONLY_UNIT, deadline=0.0)


@pytest.mark.parametrize(
    ("unit", "qualifier", "prices"),
    [
        # A unit the registry prices states its own basis, whatever the qualifier says.
        ("undata/UNIT_MEASURE-CR_USD_K", "Nominal", ("constant", True)),
        ("SDG_CU_USD", None, ("current", True)),
        ("ChainedUSDollarBaseYr2017", None, ("constant", True)),
        # Any other currency unit is in the prices its qualifier states, else in current
        # prices the rule infers.
        ("USDollar", "Nominal", ("current", True)),
        ("USDollar", "RealValue", ("constant", True)),
        ("USDollar", None, ("current", False)),
        ("USDollar", "Adjusted", ("current", False)),
        (_GRAPH_ONLY_UNIT, None, ("current", False)),
        # A PPP unit is money only under a priced qualifier.
        ("PPPInternationalDollar", "RealValue", ("constant", True)),
        ("InternationalDollar", None, None),
        ("Percent", "Nominal", None),
    ],
)
def test_unit_prices_reads_a_unit_as_a_unit_request_matches_it(unit, qualifier, prices):
    graph = _graph({**_UNITS, _GRAPH_ONLY_UNIT: "XAF"})

    assert unit_prices(graph, unit, qualifier, deadline=None) == (
        None if prices is None else UnitPrices(*prices)
    )
