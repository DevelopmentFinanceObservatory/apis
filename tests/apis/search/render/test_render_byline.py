"""Checks the byline after the heading: latest-year label, plain unit with its price basis,
source and bound measurement method, and the heading's period."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.parts.departure import (
    METHOD_REF,
    UNIT_REF,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
    UnitConversion,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    StatVar,
)
from dfo_apis.search.render.heading import LATEST_YEAR_LABEL, heading_from_parts
from dfo_apis.search.render.plan import render_sentence_plan
from dfo_apis.search.render.tokens import plan_tokens, sentence_from_plan
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from tests.apis.search.render._helpers import _entity_from, _entity_to, _ref, _spec

_CURRENCY_UNITS = {
    "CurrencyUSD": "USD",
    "USDollar": "USD",
    "CurrencyKES": "KES",
    "CurrencyEUR": "EUR",
    "CurrencyGTQ": "GTQ",
}
_CRS = _ref("OECD_CRS", "OECD Creditor Reporting System (CRS)")
_NOMINAL = _ref("Nominal", "Nominal")


def _unit(
    ref: str, prices: PricesKind | None = None, *, stated: bool = True
) -> dict[str, ResolvedFacet]:
    """A unit facet on `ref`, in `prices` the data states, or with `stated` false the
    engine infers (`ResolvedFacet.stated_prices`)."""
    return {
        "unit": ResolvedFacet(
            basis="fallback",
            ref=ref,
            label=ref,
            currency=_CURRENCY_UNITS.get(ref),
            prices=None if prices is None else [prices],
            stated_prices=None if prices is None else [prices] if stated else [],
        )
    }


def _served(start: str, end: str) -> list[StatVar]:
    return [
        StatVar(
            ref=_ref("sv1", "SV1"),
            shape_id="test-shape",
            slot_values=[],
            constraint_properties=[],
            data_date_range=DateRange(start=start, end=end),
        )
    ]


def _render(**kwargs) -> tuple[str, list]:
    spec = _spec(measured_property=_ref("disbursements", "Disbursements"), **kwargs)
    plan = render_sentence_plan(spec)
    return sentence_from_plan(plan), plan


def test_the_byline_follows_the_heading_period_in_its_own_segment():
    """The heading ends with its period; the byline joins the unit and the source with
    " · ". The unit is a slot token on the unit axis that `UNIT_REF` names."""
    sentence, plan = _render(
        measurement_qualifier=_NOMINAL,
        facets=_unit("CurrencyUSD", "current"),
        stat_vars=_served("1973", "2024"),
        resolved_sources=[_CRS],
    )
    assert sentence == (
        "Disbursements, 1973 to 2024. Current US dollars · OECD Creditor Reporting System (CRS)."
    )
    heading_end = next(i for i, t in enumerate(plan) if t.text == ".")
    assert {t.segment for t in plan[: heading_end + 1]} == {"heading"}
    assert [(t.kind, t.text, t.segment) for t in plan[heading_end + 1 :]] == [
        ("text", " ", "byline"),
        ("slot", "Current US dollars", "byline"),
        ("text", " · ", "byline"),
        ("slot", "OECD Creditor Reporting System (CRS)", "byline"),
        ("text", ".", "byline"),
    ]
    unit = next(t for t in plan if t.axis == "unit")
    assert unit.binding_ref == UNIT_REF


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param(
            {"measurement_qualifier": _NOMINAL, "facets": _unit("USDollar", "current")},
            "Current US dollars",
            id="nominal",
        ),
        pytest.param(
            {
                "measurement_qualifier": _ref("RealValue", "Real value"),
                "facets": _unit("USDollar", "constant"),
            },
            "Constant US dollars",
            id="real-value-no-base-year",
        ),
        # The facet states the basis the served StatVars' qualifier gives where the shape
        # names none.
        pytest.param(
            {"facets": _unit("USDollar", "current")},
            "Current US dollars",
            id="stated-by-the-members",
        ),
        # Current prices the engine infers for a currency no fact prices read as the
        # currency alone.
        pytest.param(
            {"facets": _unit("USDollar", "current", stated=False)},
            "US dollars",
            id="no-price-basis",
        ),
        pytest.param(
            {
                "facets": _unit("USDollar"),
                "identity_facets": {
                    "unit": IdentityFacetValueRequest(
                        request=IdentityUnitRequest(
                            currency="USD", prices="constant", base_year=2022
                        )
                    )
                },
            },
            "Constant 2022 US dollars",
            id="unit-request",
        ),
    ],
)
def test_the_unit_token_states_the_price_basis(kwargs, expected: str):
    _, plan = _render(**kwargs)
    assert next(t for t in plan if t.axis == "unit").text == expected


def _converted(currency, prices: str, base_year: int | None) -> dict:
    return {
        "identity_facets": {
            "unit": IdentityFacetValueRequest(
                request=IdentityUnitRequest(currency=currency, prices=prices, base_year=base_year)
            )
        }
    }


@pytest.mark.parametrize(
    ("facets", "kwargs", "expected", "states"),
    [
        pytest.param(
            _unit("CurrencyEUR"),
            _converted("EUR", "constant", 2024),
            "Constant 2024 euros",
            [UNIT_REF, "axis:measurementQualifier"],
            id="converted-euros",
        ),
        pytest.param(
            _unit("CurrencyGTQ"),
            _converted("GTQ", "current", None),
            "Current Guatemalan quetzales",
            [UNIT_REF, "axis:measurementQualifier"],
            id="converted-quetzales",
        ),
        pytest.param(
            _unit("CurrencyUSD", "current"),
            {"measurement_qualifier": _NOMINAL},
            "Current US dollars",
            [UNIT_REF, "axis:measurementQualifier"],
            id="native-us-dollars",
        ),
        pytest.param(
            _unit("CurrencyEUR", "current"),
            {"measurement_qualifier": _NOMINAL},
            "Current euros",
            [UNIT_REF, "axis:measurementQualifier"],
            id="native-euros",
        ),
        pytest.param(
            _unit("CurrencyEUR", "current", stated=False),
            {},
            "Euros",
            [UNIT_REF],
            id="native-euros-no-price-basis",
        ),
    ],
)
def test_every_currency_is_the_byline_unit_token(facets, kwargs, expected: str, states):
    """Any currency reads in the byline by its plural noun with its price basis, on a
    token keyed by `UNIT_REF` that states the unit and the price-basis axis. The heading
    names no currency."""
    _, plan = _render(facets=facets, **kwargs)
    (token,) = [t for t in plan if t.axis == "unit"]
    assert (token.text, token.segment, token.binding_ref) == (expected, "byline", UNIT_REF)
    assert token.states == states


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        pytest.param("origin", "Constant 2024 provider currency", id="origin"),
        pytest.param("observationAbout", "Constant 2024 national currency", id="subject"),
    ],
)
def test_a_role_currency_request_reads_as_the_roles_currency(role: str, expected: str):
    """A conversion into each entity's own currency names no single unit facet, so the
    byline names the role's currency."""
    _, plan = _render(**_converted(IdentityCurrencyRole(role=role), "constant", 2024))
    (token,) = [t for t in plan if t.axis == "unit"]
    assert (token.text, token.binding_ref) == (expected, UNIT_REF)


@pytest.mark.parametrize(
    ("facets", "expected"),
    [
        pytest.param(
            {
                "unit": ResolvedFacet(
                    basis="bound",
                    selection="per_series",
                    refs=["CurrencyKES", "CurrencyNGN"],
                    prices=["current"],
                    stated_prices=["current"],
                )
            },
            "Current national currency",
            id="per-series",
        ),
        pytest.param(_unit("CurrencyKES", "current"), "Current Kenyan shillings", id="one-place"),
    ],
)
def test_a_national_currency_unit_reads_as_the_subjects_currency(facets, expected: str):
    """A unit bound to each place's own currency names one currency when every series
    serves it, and the subject's currency when the places serve different ones."""
    national = IdentityFacetValueNationalCurrency(
        national_currency=IdentityCurrencyRole(role="observationAbout")
    )
    _, plan = _render(facets=facets, identity_facets={"unit": national})
    (token,) = [t for t in plan if t.axis == "unit"]
    assert (token.text, token.binding_ref) == (expected, UNIT_REF)


@pytest.mark.parametrize(
    ("unit", "prices", "expected"),
    [
        pytest.param(
            "ChainedUSDollarBaseYr2017", "constant", "Chained 2017 US dollars", id="chained"
        ),
        pytest.param(
            "undata/UNIT_MEASURE-CR_USD_K", "constant", "Constant US dollars", id="constant"
        ),
        pytest.param("SDG_CU_USD", "current", "Current US dollars", id="current"),
    ],
)
def test_a_priced_dollar_unit_reads_the_registry_price_basis(unit, prices, expected):
    """A unit the registry prices states its basis on the unit facet, and the registry's
    base year and chaining name it in the byline."""
    _, plan = _render(facets=_unit(unit, prices))
    assert next(t for t in plan if t.axis == "unit").text == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param(
            {"facets": _unit("PPPInternationalDollar")},
            "Disbursements in PPP international dollars. OECD Creditor Reporting System (CRS).",
            id="purchasing-power",
        ),
        pytest.param(
            {"facets": _unit("Percent")},
            "Disbursements in percent. OECD Creditor Reporting System (CRS).",
            id="percent",
        ),
        pytest.param(
            {"facets": _unit("CurrencyKES")},
            "Disbursements. Kenyan shillings · OECD Creditor Reporting System (CRS).",
            id="national-currency",
        ),
        pytest.param(
            {"facets": {"unit": ResolvedFacet(basis="fallback", selection="per_series")}},
            "Disbursements. OECD Creditor Reporting System (CRS).",
            id="per-series",
        ),
        pytest.param(
            {"facets": _unit("MetricTonCO2e")},
            "Disbursements. OECD Creditor Reporting System (CRS).",
            id="other-unit",
        ),
        pytest.param(
            {
                "facets": _unit("CurrencyUSD", "current"),
                "measurement_qualifier": _NOMINAL,
                "measurement_denominator": _ref("Count_Person", "Total population"),
            },
            "Disbursements per capita. Current US dollars · OECD Creditor Reporting System (CRS).",
            id="per-head-us-dollars",
        ),
    ],
)
def test_the_unit_reads_once(kwargs, expected: str):
    """A unit reads once. A unit that changes the magnitude reads in the heading, and a
    currency reads in the byline, beside a per-head rate too, where the heading's unit
    token says "per capita" and the byline's the currency."""
    sentence, plan = _render(resolved_sources=[_CRS], **kwargs)
    assert sentence == expected
    for segment in ("heading", "byline"):
        assert sum(1 for t in plan if t.axis == "unit" and t.segment == segment) <= 1


@pytest.mark.parametrize(
    ("measure_label", "expected"),
    [
        pytest.param(None, [], id="graph-name"),
        pytest.param("disbursements in US dollars", ["Current US dollars"], id="authored-noun"),
    ],
)
def test_only_a_graph_name_is_read_for_its_currency(measure_label, expected):
    """A graph name that names US dollars carries the unit, so the byline leaves it out;
    an authored noun or measure label is never read as text, so the byline states it."""
    spec = _spec(
        measured_property=_ref("disbursements", "Disbursements in US dollars"),
        measure_label=measure_label,
        measurement_qualifier=_NOMINAL,
        facets=_unit("USDollar", "current"),
    )
    plan = render_sentence_plan(spec)
    assert [t.text for t in plan if t.axis == "unit" and t.segment == "byline"] == expected


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        pytest.param("CurrencyUSD", ["US dollars"], id="registry-money"),
        pytest.param("CurrencyKES", ["Kenyan shillings"], id="registry-national-currency"),
        pytest.param("ExampleGraphCurrency", [], id="unregistered"),
    ],
)
def test_a_unit_facet_with_no_currency_reads_the_registry_currency(ref, expected):
    """The unit registry types a money unit's currency, so a facet without its ISO code
    (`ResolvedFacet.currency`) still reads it; a unit the registry does not type reads its
    currency from that code alone."""
    spec = _spec(
        facets={"unit": ResolvedFacet(basis="fallback", ref=ref, label="Label")},
        resolved_sources=[_CRS],
    )
    plan = render_sentence_plan(spec)
    assert [t.text for t in plan if t.axis == "unit"] == expected


@pytest.mark.parametrize(
    "identity_window",
    [
        pytest.param("latest", id="identity-latest"),
        # A composite's identity holds the latest year it elected (`elect_latest_window`),
        # and its trace the request's `latest`.
        pytest.param(TimeWindow(start_year=2024, end_year=2024), id="composite-elected-year"),
    ],
)
def test_a_latest_request_states_its_year_and_opens_the_byline_with_the_label(identity_window):
    spec = _spec(
        measured_property=_ref("disbursements", "Disbursements"),
        measurement_qualifier=_NOMINAL,
        facets=_unit("CurrencyUSD", "current"),
        stat_vars=_served("2024", "2024"),
        resolved_sources=[_CRS],
        requested_window=identity_window,
    )
    trace = spec.resolved.trace.model_copy(update={"requested_window": "latest"})
    spec = spec.model_copy(update={"resolved": spec.resolved.model_copy(update={"trace": trace})})
    plan = render_sentence_plan(spec)
    sentence = sentence_from_plan(plan)
    assert sentence == (
        "Disbursements in 2024. Latest year with data · Current US dollars · "
        "OECD Creditor Reporting System (CRS)."
    )
    label = next(t for t in plan if t.text == LATEST_YEAR_LABEL)
    assert (label.kind, label.axis, label.segment) == ("text", None, "byline")
    # The heading's period is the one editable `when` token.
    assert [(t.text, t.segment) for t in plan if t.axis == "when"] == [("in 2024", "heading")]


def test_each_byline_item_opens_with_a_capital():
    """A lower-case source label opens with a capital in the byline."""
    sentence, _ = _render(
        facets=_unit("CurrencyUSD", "current"),
        measurement_qualifier=_NOMINAL,
        resolved_sources=[_ref("src", "imputed multilateral sectors")],
    )
    assert sentence == "Disbursements. Current US dollars · Imputed multilateral sectors."


_WB = "WorldBankSubnationalPopulationEstimate"
_CENSUS = "CensusPEPSurvey"


def _method(ref: str | None, label: str | None = None) -> dict[str, ResolvedFacet]:
    if ref is None:
        return {"measurementMethod": ResolvedFacet(basis="bound", selection="per_series")}
    return {"measurementMethod": ResolvedFacet(basis="bound", ref=ref, label=label)}


@pytest.mark.parametrize(
    ("binding", "served", "expected"),
    [
        pytest.param(
            IdentityBindingValue(ref=_WB),
            _method(_WB, "World Bank Subnational Population Estimates"),
            "World Bank Subnational Population Estimates",
            id="ref",
        ),
        pytest.param(IdentityFacetValueAbsent(ref=None), {}, "No stated method", id="null-ref"),
        pytest.param(
            IdentityBindingSet(refs=[_CENSUS, _WB]),
            _method(_WB, "World Bank Subnational Population Estimates"),
            "World Bank Subnational Population Estimates",
            id="set-served-alike",
        ),
        pytest.param(
            IdentityBindingSet(refs=[_CENSUS, _WB]),
            _method(None),
            "Census pep survey and world bank subnational population estimate",
            id="set-per-series",
        ),
        pytest.param(None, _method(_WB, "World Bank estimates"), None, id="unbound"),
    ],
)
def test_a_bound_method_is_the_last_byline_token(binding, served, expected):
    """A bound method follows the source as a slot token stating `METHOD_REF`, and the
    byline still ends with one period. An unbound method states nothing, though the
    answer's facets name one."""
    sentence, plan = _render(
        measurement_qualifier=_NOMINAL,
        facets={**_unit("CurrencyUSD", "current"), **served},
        resolved_sources=[_CRS],
        identity_facets=None if binding is None else {"measurementMethod": binding},
    )
    byline = "Current US dollars · OECD Creditor Reporting System (CRS)"
    if expected is None:
        assert sentence == f"Disbursements. {byline}."
        assert not any(METHOD_REF in t.states for t in plan)
        return
    assert sentence == f"Disbursements. {byline} · {expected}."
    method = plan[-2]
    assert method.model_dump(exclude_defaults=True) == {
        "kind": "slot",
        "text": expected,
        "axis": "method",
        "segment": "byline",
        "binding_ref": METHOD_REF,
        "states": [METHOD_REF],
    }
    assert plan[-3].text == " · " and plan[-4].axis == "source"


def test_a_heading_built_before_materialise_has_no_period_and_no_byline():
    """The bind-time heading has no StatVars, facets or sources: no period, and the byline
    holds no text."""
    spec = _spec(facets=_unit("CurrencyUSD"), resolved_sources=[_CRS])
    plan = plan_tokens(
        heading_from_parts(
            spec.resolved.slots,
            [],
            spec.resolved.shape,
            None,
            pinned_properties=frozenset(),
        )
    )
    assert sentence_from_plan(plan) == "Development finance flow."
    assert all(t.segment == "heading" for t in plan if t.text)


@pytest.mark.parametrize(
    ("prices", "deflated_by", "expected"),
    [
        pytest.param(
            "constant", "donor", "Constant 2024 Nigerian naira, donor prices", id="dac2a-aid"
        ),
        pytest.param(
            "constant",
            "recipient",
            "Constant 2024 Nigerian naira, recipient prices",
            id="ids-debt",
        ),
        pytest.param("constant", None, "Constant 2024 Nigerian naira", id="no-basis-stated"),
        pytest.param("current", "donor", "Current Nigerian naira", id="current-prices"),
    ],
)
def test_a_constant_price_conversion_names_whose_prices_deflated_it(prices, deflated_by, expected):
    """DAC2a aid deflates by the donor's prices and IDS debt service by the debtor's, so one
    currency and base year reads differently for each, by the basis the engine states with the
    conversion (`UnitConversion.deflation_basis`), on the Spec and on one rebuilt from its wire
    JSON. Current prices deflate nothing."""
    spec = _spec(
        measured_property=_ref("disbursements", "Disbursements"),
        facets={
            "unit": ResolvedFacet(
                basis="fallback", ref="CurrencyNGN", label="CurrencyNGN", currency="NGN"
            )
        },
        entities=[
            _entity_from("country/USA", "United States"),
            _entity_to("country/NGA", "Nigeria"),
        ],
        **_converted("NGN", prices, 2024 if prices == "constant" else None),
    )
    offer = UnitConversion(currencies=[], default_base_year=2024, deflation_basis=deflated_by)
    spec = spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"unit_conversion": offer})}
    )
    # The wire carries no sentence facts, so the rebuilt Spec is given them again; the basis
    # comes from its wire JSON alone.
    rebuilt = Spec.model_validate_json(spec.model_dump_json())
    rebuilt = rebuilt.model_copy(
        update={
            "resolved": rebuilt.resolved.stating_members(
                spec.resolved.members
            ).stating_sentence_facts(spec.resolved.sentence_facts)
        }
    )
    for answer in (spec, rebuilt):
        plan = render_sentence_plan(answer)
        assert next(t for t in plan if t.axis == "unit").text == expected
