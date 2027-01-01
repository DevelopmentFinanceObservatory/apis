from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from collections.abc import Callable

import httpx
import pytest

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.materialise.rates import recipes as recipes_module
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES, ConversionRecipe
from dfo_data_tools.materialise.rates.recipes import (
    CONVERSION_NODE_PROPERTIES,
    EntityCurrencies,
    NodeArcs,
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    RoleAxisConflictError,
    RoleAxisNotDeclaredError,
    cause_from_recipe_error,
    check_nominal,
    check_nominal_natively_satisfied,
    currency_unmapped_error,
    graph_role_for_spec_role,
    read_declared_roles,
    require_currency_unit,
    resolve_convertible_recipe,
    resolve_deflator_role,
    resolve_entity_currencies,
    resolve_recipe,
)
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from dfo_data_tools.platform.wire.problem import Cause
from tests.data_tools.materialise._dup_arcs_fixtures import doubled_wire_arcs
from tests.data_tools.materialise.conftest import FakeGraphReader

_DAC_PROVENANCE = "provenance/OECDCreditorReportingSystem"
_DAC_RECIPE = "ConversionRecipeDAC"
_WEO_RECIPE = "ConversionRecipeIMF"
_WEO_PROVENANCE = "provenance/IMFWorldEconomicOutlook"
_IDS_RECIPE = "ConversionRecipeIDS"
_IDS_PROVENANCE = "provenance/WorldBankInternationalDebtStatistics"
_DAC_DATASET = "dataset/OECDDAC"
_DAC_FALLBACK_PROVENANCE = "provenance/DAC1DatasetOnly"


def _node(**properties: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Typed loosely so `ty` does not infer a union that `FakeGraphReader` refuses."""
    return properties


_CURRENCY_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    "CurrencyUSD": _node(typeOf=("CurrencyUnit",), nationalCurrencyOf=("country/USA",)),
    "CurrencyEUR": _node(
        typeOf=("CurrencyUnit",), nationalCurrencyOf=("country/FRA", "country/DEU")
    ),
    "CurrencyKES": _node(typeOf=("CurrencyUnit",), nationalCurrencyOf=("country/KEN",)),
    "CurrencyFRF": _node(typeOf=("CurrencyUnit",)),
    "NotACurrency": _node(typeOf=("StatisticalVariable",), nationalCurrencyOf=("country/ATL",)),
}


def _base_arcs() -> dict[str, dict[str, tuple[str, ...]]]:
    arcs: dict[str, dict[str, tuple[str, ...]]] = {
        _DAC_PROVENANCE: _node(conversionRecipe=(_DAC_RECIPE,), isPartOf=()),
        _WEO_PROVENANCE: _node(conversionRecipe=(_WEO_RECIPE,), isPartOf=()),
        _IDS_PROVENANCE: _node(conversionRecipe=(_IDS_RECIPE,), isPartOf=()),
        _DAC_FALLBACK_PROVENANCE: _node(conversionRecipe=(), isPartOf=(_DAC_DATASET,)),
        "provenance/Orphan": _node(conversionRecipe=(), isPartOf=()),
        _DAC_DATASET: _node(conversionRecipe=(_DAC_RECIPE,)),
        **_CURRENCY_ARCS,
        "CRS_Nominal_Flow": _node(
            observationProperties=("financingProvider", "financingRecipient"),
            measurementQualifier=("Nominal",),
            populationType=("FinancialFlow",),
        ),
        "StatVar_NoQualifier": _node(
            observationProperties=("financingProvider", "financingRecipient"),
            measurementQualifier=(),
            populationType=("FinancialFlow",),
        ),
        "StatVar_Stock": _node(
            observationProperties=("financingRecipient",),
            measurementQualifier=("Nominal",),
            populationType=("FinancialPosition",),
        ),
        "StatVar_NoPopulationType": _node(
            observationProperties=("financingRecipient",), measurementQualifier=("Nominal",)
        ),
        "WEO_Nominal_GDP": _node(
            measurementQualifier=("Nominal",), populationType=("EconomicProduction",)
        ),
        "StatVar_RealValue": _node(
            observationProperties=("financingProvider", "financingRecipient"),
            measurementQualifier=("RealValue",),
        ),
        "StatVar_ZeroRoleMatch": _node(
            observationProperties=("financingRecipient",),
            measurementQualifier=("Nominal",),
        ),
        "StatVar_NoObservationPropertiesArc": _node(measurementQualifier=("Nominal",)),
        "StatVar_EmptyObservationPropertiesArc": _node(
            observationProperties=(), measurementQualifier=("Nominal",)
        ),
    }
    return arcs


def _fake_graph(
    arcs: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> FakeGraphReader:
    return FakeGraphReader(arcs=arcs if arcs is not None else _base_arcs())


def _read(dcid: str, arcs: dict[str, dict[str, tuple[str, ...]]] | None = None) -> NodeArcs:
    """Reads only `CONVERSION_NODE_PROPERTIES`, so a check reading any other property sees nothing."""
    return _fake_graph(arcs).node_arcs_many([dcid], properties=CONVERSION_NODE_PROPERTIES)[dcid]


def _resolve_recipe(
    provenance_id: str,
    arcs: dict[str, dict[str, tuple[str, ...]]] | None = None,
    *,
    graph: FakeGraphReader | GraphClient | None = None,
) -> ConversionRecipe:
    reader = graph if graph is not None else _fake_graph(arcs)
    provenance_arcs = reader.node_arcs_many([provenance_id], properties=CONVERSION_NODE_PROPERTIES)[
        provenance_id
    ]
    return resolve_recipe(reader, provenance_id=provenance_id, provenance_arcs=provenance_arcs)


def _resolve_convertible_recipe(*, stat_var: str, provenance_id: str) -> ConversionRecipe:
    graph = _fake_graph()
    arcs = graph.node_arcs_many([stat_var, provenance_id], properties=CONVERSION_NODE_PROPERTIES)
    return resolve_convertible_recipe(
        graph,
        stat_var=stat_var,
        stat_var_arcs=arcs[stat_var],
        provenance_id=provenance_id,
        provenance_arcs=arcs[provenance_id],
    )


def test_resolve_recipe_returns_the_packages_own_dac_body() -> None:
    recipe = _resolve_recipe(_DAC_PROVENANCE)
    assert recipe is RECIPE_BODIES[_DAC_RECIPE]
    assert recipe.exchange_rate_variable == "ExchangeRate_CurrencyUnit_ConversionRecipeDAC"
    assert recipe.deflator_variable == "Deflator_EconomicProduction_ConversionRecipeDAC"
    assert recipe.deflator_entity_roles == {
        "financingProvider": "donor",
        "observationAbout": "donor",
    }
    assert recipe.flow_population_types == frozenset({"FinancialFlow", "FinancialObligation"})
    assert recipe.fallback_entity == "DACCountriesTotal"
    assert recipe.forecast_policy == "FlagProjected"
    assert recipe.table_provenance == "provenance/ONEConversionTablesDAC"


@pytest.mark.unbound_release
def test_resolve_recipe_reads_a_node_declaring_its_recipe_with_no_release_bound() -> None:
    assert _resolve_recipe(_DAC_PROVENANCE) is RECIPE_BODIES[_DAC_RECIPE]


def test_resolve_recipe_returns_the_packages_own_imf_body() -> None:
    recipe = _resolve_recipe(_WEO_PROVENANCE)
    assert recipe is RECIPE_BODIES[_WEO_RECIPE]
    assert recipe.exchange_rate_variable == "ExchangeRate_CurrencyUnit_ConversionRecipeIMF"
    assert recipe.deflator_variable == "Deflator_EconomicProduction_ConversionRecipeIMF"
    assert recipe.deflator_entity_roles == {
        "financingProvider": "donor",
        "observationAbout": "national",
    }
    assert recipe.flow_population_types == frozenset({"EconomicProduction"})
    assert recipe.fallback_entity is None
    assert recipe.forecast_policy == "FlagProjected"
    assert recipe.table_provenance == "provenance/ONEConversionTablesIMF"


def test_resolve_recipe_returns_the_ids_body_reading_the_imf_tables_by_the_debtor() -> None:
    recipe = _resolve_recipe(_IDS_PROVENANCE)
    imf = RECIPE_BODIES[_WEO_RECIPE]
    assert recipe is RECIPE_BODIES[_IDS_RECIPE]
    assert recipe.exchange_rate_variable == imf.exchange_rate_variable
    assert recipe.deflator_variable == imf.deflator_variable
    assert recipe.table_provenance == imf.table_provenance
    assert recipe.deflator_entity_roles == {"financingRecipient": "recipient"}
    assert recipe.flow_population_types == frozenset({"FinancialFlow", "FinancialObligation"})
    assert recipe.fallback_entity is None


def test_resolve_recipe_falls_back_to_the_dataset() -> None:
    recipe = _resolve_recipe(_DAC_FALLBACK_PROVENANCE)
    assert recipe.recipe_id == _DAC_RECIPE


def test_resolve_recipe_refuses_recipe_undeclared_with_no_provenance_or_dataset_recipe() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        _resolve_recipe("provenance/Orphan")
    assert exc_info.value.code == "recipe_not_declared"
    assert exc_info.value.cause == "recipe_undeclared"


def test_resolve_recipe_refuses_recipe_undeclared_for_an_unheld_provenance() -> None:
    with pytest.raises(RecipeNotDeclaredError):
        _resolve_recipe("provenance/Nowhere")


def test_resolve_recipe_refuses_two_recipes_on_one_provenance() -> None:
    arcs = _base_arcs()
    arcs[_DAC_PROVENANCE] = {"conversionRecipe": (_DAC_RECIPE, _WEO_RECIPE), "isPartOf": ()}
    with pytest.raises(UpstreamResponseError):
        _resolve_recipe(_DAC_PROVENANCE, arcs)


def test_resolve_recipe_refuses_an_id_the_package_does_not_know() -> None:
    arcs = _base_arcs()
    arcs[_DAC_PROVENANCE] = {"conversionRecipe": ("recipe/Ghost",), "isPartOf": ()}
    with pytest.raises(UpstreamResponseError, match="recipe/Ghost"):
        _resolve_recipe(_DAC_PROVENANCE, arcs)


def test_resolve_recipe_ignores_body_arcs_a_fake_graph_also_carries() -> None:
    arcs = _base_arcs()
    arcs[_DAC_RECIPE] = {
        "exchangeRateVariable": ("Tampered_ExchangeRate",),
        "deflatorVariable": ("Tampered_Deflator",),
    }
    recipe = _resolve_recipe(_DAC_PROVENANCE, arcs)
    assert recipe is RECIPE_BODIES[_DAC_RECIPE]
    assert recipe.exchange_rate_variable == "ExchangeRate_CurrencyUnit_ConversionRecipeDAC"


def test_resolve_recipe_reads_the_graph_only_for_the_dataset_fallback() -> None:
    graph = _fake_graph()
    provenance_arcs = _read(_DAC_PROVENANCE)
    resolve_recipe(graph, provenance_id=_DAC_PROVENANCE, provenance_arcs=provenance_arcs)
    assert graph.node_arcs_many_calls == []

    fallback_arcs = _read(_DAC_FALLBACK_PROVENANCE)
    resolve_recipe(graph, provenance_id=_DAC_FALLBACK_PROVENANCE, provenance_arcs=fallback_arcs)
    assert graph.node_arcs_many_calls == [((_DAC_DATASET,), ("conversionRecipe",))]


def _wire_graph(recipe_entries: list[dict[str, str]]) -> GraphClient:
    body = json.dumps(
        {"data": {_DAC_PROVENANCE: {"arcs": {"conversionRecipe": {"nodes": recipe_entries}}}}}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    return GraphClient(
        base_url="https://graph.example.org/core/api", transport=httpx.MockTransport(handler)
    )


def test_resolve_recipe_reads_an_identical_arc_asserted_twice_as_one_recipe() -> None:
    arcs = doubled_wire_arcs(
        {"conversionRecipe": [_DAC_RECIPE]},
        provenances=("dc/base/one_oecd_crs", "dc/base/one_conversion_recipe_patch"),
    )
    graph = _wire_graph(arcs["conversionRecipe"]["nodes"])
    assert _resolve_recipe(_DAC_PROVENANCE, graph=graph) is RECIPE_BODIES[_DAC_RECIPE]


def test_resolve_recipe_refuses_two_different_recipes_asserted_by_two_imports() -> None:
    graph = _wire_graph(
        [
            {"dcid": _DAC_RECIPE, "provenanceId": "dc/base/one_oecd_crs"},
            {"dcid": _WEO_RECIPE, "provenanceId": "dc/base/one_conversion_recipe_patch"},
        ]
    )
    with pytest.raises(UpstreamResponseError, match="more than one conversionRecipe"):
        _resolve_recipe(_DAC_PROVENANCE, graph=graph)


def test_resolve_convertible_recipe_happy_path() -> None:
    recipe = _resolve_convertible_recipe(stat_var="CRS_Nominal_Flow", provenance_id=_DAC_PROVENANCE)
    assert recipe.recipe_id == _DAC_RECIPE


def test_check_nominal_passes_for_a_nominal_statvar() -> None:
    check_nominal(_read("CRS_Nominal_Flow"), stat_var="CRS_Nominal_Flow")


def test_check_nominal_refuses_a_statvar_with_no_qualifier() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        check_nominal(_read("StatVar_NoQualifier"), stat_var="StatVar_NoQualifier")
    assert exc_info.value.cause == "nominal_undeclared"


def test_check_nominal_refuses_a_non_nominal_qualifier() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        check_nominal(_read("StatVar_RealValue"), stat_var="StatVar_RealValue")
    assert exc_info.value.cause == "nominal_undeclared"


def test_check_nominal_natively_satisfied_passes_for_a_nominal_statvar() -> None:
    check_nominal_natively_satisfied(_read("CRS_Nominal_Flow"), stat_var="CRS_Nominal_Flow")


def test_check_nominal_natively_satisfied_passes_with_no_qualifier_arc() -> None:
    check_nominal_natively_satisfied(_read("StatVar_NoQualifier"), stat_var="StatVar_NoQualifier")


def test_check_nominal_natively_satisfied_refuses_a_non_nominal_qualifier() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        check_nominal_natively_satisfied(_read("StatVar_RealValue"), stat_var="StatVar_RealValue")
    assert exc_info.value.cause == "nominal_undeclared"


def test_resolve_convertible_recipe_refuses_a_statvar_with_no_qualifier() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        _resolve_convertible_recipe(stat_var="StatVar_NoQualifier", provenance_id=_DAC_PROVENANCE)
    assert exc_info.value.cause == "nominal_undeclared"


def test_resolve_convertible_recipe_refuses_a_non_nominal_qualifier() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        _resolve_convertible_recipe(stat_var="StatVar_RealValue", provenance_id=_DAC_PROVENANCE)
    assert exc_info.value.cause == "nominal_undeclared"


def test_resolve_convertible_recipe_refuses_when_no_recipe_is_declared() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        _resolve_convertible_recipe(stat_var="CRS_Nominal_Flow", provenance_id="provenance/Orphan")
    assert exc_info.value.cause == "recipe_undeclared"


@pytest.mark.parametrize("stat_var", ["StatVar_Stock", "StatVar_NoPopulationType"])
def test_resolve_convertible_recipe_refuses_a_population_type_outside_the_flow_set(
    stat_var: str,
) -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        _resolve_convertible_recipe(stat_var=stat_var, provenance_id=_IDS_PROVENANCE)
    assert exc_info.value.cause == "stock_unsupported"


def test_resolve_convertible_recipe_reads_the_flow_set_of_the_resolved_recipe() -> None:
    recipe = _resolve_convertible_recipe(stat_var="WEO_Nominal_GDP", provenance_id=_WEO_PROVENANCE)
    assert recipe.recipe_id == _WEO_RECIPE
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        _resolve_convertible_recipe(stat_var="WEO_Nominal_GDP", provenance_id=_DAC_PROVENANCE)
    assert exc_info.value.cause == "stock_unsupported"


def test_read_declared_roles() -> None:
    assert read_declared_roles(_fake_graph(), "CRS_Nominal_Flow") == (
        "financingProvider",
        "financingRecipient",
    )


def test_read_declared_roles_defaults_to_the_subject_role_for_an_absent_arc() -> None:
    assert read_declared_roles(_fake_graph(), "StatVar_NoObservationPropertiesArc") == (
        "observationAbout",
    )


def test_read_declared_roles_defaults_to_the_subject_role_for_an_empty_arc() -> None:
    assert read_declared_roles(_fake_graph(), "StatVar_EmptyObservationPropertiesArc") == (
        "observationAbout",
    )


def test_resolve_deflator_role_resolves_the_subject_role_against_a_dac_shaped_set() -> None:
    recipe = _resolve_recipe(_DAC_PROVENANCE)
    role = resolve_deflator_role(recipe, declared_roles=("observationAbout",))
    assert role == "observationAbout"


def test_resolve_deflator_role_resolves_the_subject_role_against_a_weo_shaped_set() -> None:
    recipe = _resolve_recipe(_WEO_PROVENANCE)
    role = resolve_deflator_role(recipe, declared_roles=("observationAbout",))
    assert role == "observationAbout"


@pytest.mark.parametrize(
    "declared_roles", [("financingRecipient",), ("financingProvider", "financingRecipient")]
)
def test_resolve_deflator_role_picks_the_debtor_under_the_ids_recipe(
    declared_roles: tuple[str, ...],
) -> None:
    recipe = _resolve_recipe(_IDS_PROVENANCE)
    assert resolve_deflator_role(recipe, declared_roles=declared_roles) == "financingRecipient"


def test_resolve_deflator_role_matches_the_one_declared_role_in_the_set() -> None:
    recipe = _resolve_recipe(_DAC_PROVENANCE)
    role = resolve_deflator_role(recipe, declared_roles=("financingProvider", "financingRecipient"))
    assert role == "financingProvider"


def test_resolve_deflator_role_refuses_zero_matches() -> None:
    recipe = _resolve_recipe(_DAC_PROVENANCE)
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        resolve_deflator_role(recipe, declared_roles=("financingRecipient",))
    assert exc_info.value.cause == "role_undeclared"


def test_resolve_deflator_role_refuses_more_than_one_match() -> None:
    recipe = ConversionRecipe(
        recipe_id="recipe/TwoAxisTest",
        exchange_rate_variable="ExchangeRate_X",
        deflator_variable="Deflator_X",
        deflator_entity_roles={"financingProvider": "donor", "financingRecipient": "recipient"},
        flow_population_types=frozenset({"FinancialFlow"}),
        forecast_policy="FlagProjected",
        table_provenance="provenance/Test",
    )
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        resolve_deflator_role(recipe, declared_roles=("financingProvider", "financingRecipient"))
    assert exc_info.value.cause == "role_undeclared"


def test_graph_role_for_spec_role_origin_and_destination() -> None:
    declared = ("financingProvider", "financingRecipient")
    assert graph_role_for_spec_role(spec_role="origin", declared_roles=declared) == (
        "financingProvider"
    )
    assert graph_role_for_spec_role(spec_role="destination", declared_roles=declared) == (
        "financingRecipient"
    )


def test_graph_role_for_spec_role_observation_about() -> None:
    assert (
        graph_role_for_spec_role(spec_role="observationAbout", declared_roles=("observationAbout",))
        == "observationAbout"
    )


def test_graph_role_for_spec_role_refuses_an_undeclared_axis() -> None:
    with pytest.raises(RoleAxisNotDeclaredError, match="destination") as exc_info:
        graph_role_for_spec_role(spec_role="destination", declared_roles=("financingProvider",))
    assert exc_info.value.cause == "role_undeclared"


def test_graph_role_for_spec_role_refuses_undeclared_observation_about() -> None:
    with pytest.raises(RoleAxisNotDeclaredError, match="observationAbout") as exc_info:
        graph_role_for_spec_role(
            spec_role="observationAbout", declared_roles=("financingProvider",)
        )
    assert exc_info.value.cause == "role_undeclared"


def test_graph_role_for_spec_role_refuses_a_mixed_collection_subject_only_member() -> None:
    with pytest.raises(RoleAxisNotDeclaredError) as exc_info:
        graph_role_for_spec_role(spec_role="destination", declared_roles=("observationAbout",))
    assert exc_info.value.cause == "role_undeclared"


def test_role_axis_not_declared_error_is_a_recipe_not_declared_error() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        graph_role_for_spec_role(spec_role="destination", declared_roles=("observationAbout",))
    assert isinstance(exc_info.value, RoleAxisNotDeclaredError)
    assert exc_info.value.code == "recipe_not_declared"
    assert exc_info.value.status == 422


def test_graph_role_for_spec_role_refuses_two_declared_roles_on_one_axis() -> None:
    """`roles_by_axis` raises a bare `ValueError`, which `except RecipeNotDeclaredError` would miss."""
    with pytest.raises(RoleAxisConflictError, match="origin") as exc_info:
        graph_role_for_spec_role(spec_role="origin", declared_roles=("provider", "creditor"))
    message = str(exc_info.value)
    assert "provider" in message
    assert "creditor" in message
    assert exc_info.value.cause == "role_undeclared"
    assert exc_info.value.code == "recipe_not_declared"
    assert exc_info.value.status == 422


def test_role_axis_conflict_error_is_a_recipe_not_declared_error() -> None:
    with pytest.raises(RecipeNotDeclaredError) as exc_info:
        graph_role_for_spec_role(spec_role="origin", declared_roles=("provider", "creditor"))
    assert isinstance(exc_info.value, RoleAxisConflictError)
    assert exc_info.value.code == "recipe_not_declared"
    assert exc_info.value.status == 422


def test_graph_role_for_spec_role_refuses_a_spec_role_outside_the_closed_vocabulary() -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        graph_role_for_spec_role(
            spec_role="notARealSpecRole",  # type: ignore[arg-type]
            declared_roles=("financingProvider",),
        )


@pytest.mark.parametrize("currency", ["CurrencyUSD", "CurrencyFRF"])
def test_require_currency_unit_accepts_a_currency_unit_node(currency: str) -> None:
    assert require_currency_unit(_read(currency), currency=currency) == currency


@pytest.mark.parametrize("currency", ["CurrencyXXX", "NotACurrency"])
def test_require_currency_unit_refuses_an_unheld_or_non_currency_node(currency: str) -> None:
    with pytest.raises(NonCurrencyUnitError) as exc_info:
        require_currency_unit(_read(currency), currency=currency)
    assert exc_info.value.code == "facet_binding_unsupported"
    assert exc_info.value.unit == currency


def test_resolve_entity_currencies_reads_nationalcurrencyof_in_reverse() -> None:
    graph = _fake_graph()
    assert resolve_entity_currencies(
        graph, entities=["country/KEN", "country/DEU"]
    ) == EntityCurrencies(
        currency_by_entity={"country/KEN": "CurrencyKES", "country/DEU": "CurrencyEUR"},
        unmapped=(),
    )
    assert graph.calls["node_subjects"] == 2
    assert graph.node_arcs_many_calls == [(("CurrencyKES", "CurrencyEUR"), ("typeOf",))]


def _two_currency_graph() -> FakeGraphReader:
    return _fake_graph(
        arcs={
            **_base_arcs(),
            "CurrencyZAR": _node(typeOf=("CurrencyUnit",), nationalCurrencyOf=("country/LSO",)),
            "CurrencyLSL": _node(typeOf=("CurrencyUnit",), nationalCurrencyOf=("country/LSO",)),
        }
    )


def _truncated_page_graph() -> FakeGraphReader:
    return FakeGraphReader(
        arcs=_base_arcs(),
        subjects={
            ("country/LSO", "nationalCurrencyOf"): SubjectPage(
                dcids=("CurrencyLSL",), truncated=True
            )
        },
    )


@pytest.mark.parametrize(
    ("graph", "unmapped", "logged"),
    [
        pytest.param(_fake_graph, "EuropeanUnionInstitutions", [], id="named_by_no_currency"),
        pytest.param(
            _two_currency_graph,
            "country/LSO",
            [("country/LSO", ["CurrencyLSL", "CurrencyZAR"], False)],
            id="named_by_two_currencies",
        ),
        pytest.param(
            _truncated_page_graph,
            "country/LSO",
            [("country/LSO", ["CurrencyLSL"], True)],
            id="truncated_reverse_read",
        ),
    ],
)
def test_resolve_entity_currencies_returns_the_unmapped_entities_in_input_order(
    graph: Callable[[], FakeGraphReader],
    unmapped: str,
    logged: list[tuple[str, list[str], bool]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=recipes_module.__name__):
        currencies = resolve_entity_currencies(graph(), entities=[unmapped, "country/KEN"])
    assert currencies == EntityCurrencies(
        currency_by_entity={"country/KEN": "CurrencyKES"}, unmapped=(unmapped,)
    )
    warnings = [r for r in caplog.records if r.name == recipes_module.__name__]
    assert [r.levelno for r in warnings] == [logging.WARNING] * len(logged)
    assert [
        (entity, sorted(dcids), truncated)
        for entity, dcids, truncated in (r.args for r in warnings)
    ] == logged


@pytest.mark.parametrize(
    ("entities", "named", "truncated"),
    [
        (
            ["southOfSahara", "africaRegion", "africaRegion"],
            ("africaRegion", "southOfSahara"),
            False,
        ),
        (
            [f"region/R{i:02d}" for i in reversed(range(12))],
            tuple(f"region/R{i:02d}" for i in range(10)),
            True,
        ),
    ],
)
def test_currency_unmapped_error_names_the_entities_in_dcid_order(
    entities: list[str], named: tuple[str, ...], truncated: bool
) -> None:
    error = currency_unmapped_error(entities)
    assert (error.code, error.cause) == ("rate_coverage_gap", "currency_unmapped")
    assert (error.entities, error.entities_truncated) == (named, truncated)


def test_resolve_entity_currencies_refuses_a_subject_that_is_not_a_currency_unit() -> None:
    with pytest.raises(NonCurrencyUnitError):
        resolve_entity_currencies(_fake_graph(), entities=["country/ATL", "country/KEN"])


class _SlowReverseReads(FakeGraphReader):
    def __init__(self, *, delay: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self._delay = delay
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_in_flight = 0

    def node_subjects(self, dcid: str, **kwargs) -> SubjectPage:
        with self._lock:
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            time.sleep(self._delay)
            return super().node_subjects(dcid, **kwargs)
        finally:
            with self._lock:
                self._in_flight -= 1


def test_resolve_entity_currencies_reads_many_entities_concurrently_within_a_bound() -> None:
    entities = [f"country/C{i:03d}" for i in range(150)]
    arcs = {
        **_base_arcs(),
        **{
            f"Currency{i:03d}": _node(typeOf=("CurrencyUnit",), nationalCurrencyOf=(entity,))
            for i, entity in enumerate(entities)
        },
    }
    graph = _SlowReverseReads(delay=0.05, arcs=arcs)
    started = time.monotonic()
    currencies = resolve_entity_currencies(graph, entities=entities)
    elapsed = time.monotonic() - started
    assert currencies.currency_by_entity == {
        entity: f"Currency{i:03d}" for i, entity in enumerate(entities)
    }
    assert graph.calls["node_subjects"] == 150
    assert graph.calls["node_arcs_many"] == 1
    assert graph.max_in_flight == recipes_module.ENTITY_CURRENCY_READS_MAX
    # Serially the reads take 7.5 s and pooled about 0.5 s.
    assert elapsed < 4.0


def test_resolve_entity_currencies_reads_under_the_callers_context() -> None:
    """Request-scoped state, such as the bound origin catalogue, must reach pooled reads."""
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")
    seen: list[str] = []

    class _Seeing(FakeGraphReader):
        def node_subjects(self, dcid: str, **kwargs) -> SubjectPage:
            seen.append(marker.get())
            return super().node_subjects(dcid, **kwargs)

    token = marker.set("request")
    try:
        resolve_entity_currencies(
            _Seeing(arcs=_base_arcs()), entities=["country/KEN", "country/DEU"]
        )
    finally:
        marker.reset(token)
    assert seen == ["request", "request"]


class _OneReverseReadFails(FakeGraphReader):
    def __init__(self, *, failing: str, in_flight: int, delay: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self._failing = failing
        self._in_flight = in_flight
        self._delay = delay
        self._condition = threading.Condition()
        self.started: list[str] = []
        self.finished = 0

    def node_subjects(self, dcid: str, **kwargs) -> SubjectPage:
        with self._condition:
            self.started.append(dcid)
            self._condition.notify_all()
            if dcid == self._failing:
                self._condition.wait_for(lambda: len(self.started) >= self._in_flight, timeout=5)
                raise GraphReadError(f"reverse read of {dcid} failed", upstream_status=503)
        time.sleep(self._delay)
        page = super().node_subjects(dcid, **kwargs)
        with self._condition:
            self.finished += 1
        return page


def test_resolve_entity_currencies_raises_when_one_pooled_read_fails() -> None:
    """One failed read raises with no partial map, waits for running reads and cancels queued ones."""
    width = recipes_module.ENTITY_CURRENCY_READS_MAX
    entities = [f"country/C{i:03d}" for i in range(40)]
    arcs = {
        **_base_arcs(),
        **{
            f"Currency{i:03d}": _node(typeOf=("CurrencyUnit",), nationalCurrencyOf=(entity,))
            for i, entity in enumerate(entities)
        },
    }
    graph = _OneReverseReadFails(failing=entities[0], in_flight=width, delay=0.1, arcs=arcs)

    with pytest.raises(GraphReadError, match="country/C000"):
        resolve_entity_currencies(graph, entities=entities)

    assert width <= len(graph.started) <= width + 1
    assert set(graph.started[:width]) == set(entities[:width])
    assert graph.finished == len(graph.started) - 1
    assert graph.calls["node_arcs_many"] == 0


def test_rate_coverage_gap_error_caps_named_entities() -> None:
    entities = tuple(f"entity/{i}" for i in range(15))
    error = RateCoverageGapError("gap", cause="currency_unmapped", entities=entities)
    assert error.entities == entities[:10]
    assert error.entities_truncated is True


def test_rate_coverage_gap_error_does_not_truncate_a_short_list() -> None:
    error = RateCoverageGapError("gap", cause="currency_unmapped", entities=("a", "b"))
    assert error.entities == ("a", "b")
    assert error.entities_truncated is False


def test_cause_from_recipe_error_recipe_not_declared_carries_no_entities() -> None:
    error = RecipeNotDeclaredError("no recipe", cause="recipe_undeclared")
    cause = cause_from_recipe_error(error)
    assert cause == Cause(code="recipe_undeclared", entities=[], truncated=False)


def test_cause_from_recipe_error_rate_coverage_gap_carries_its_entities() -> None:
    error = RateCoverageGapError(
        "gap", cause="rate_missing", entities=["EntityA@2020", "EntityB@2021"]
    )
    cause = cause_from_recipe_error(error)
    assert cause == Cause(
        code="rate_missing", entities=["EntityA@2020", "EntityB@2021"], truncated=False
    )


def test_cause_from_recipe_error_rate_coverage_gap_truncation_carries_through() -> None:
    entities = [f"Entity{i}@2020" for i in range(15)]
    error = RateCoverageGapError("gap", cause="deflator_missing", entities=entities)
    cause = cause_from_recipe_error(error)
    assert cause.entities == entities[:10]
    assert cause.truncated is True
