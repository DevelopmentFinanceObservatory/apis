"""Deployment configuration for the currency-conversion recipes, named by a Provenance's graph
`conversionRecipe` arc.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from dfo_frame_grammar import DeflationBasis
from dfo_spec_kit.identity import canonicalize


@dataclass(frozen=True)
class ConversionRecipe:
    """One currency-conversion recipe, its variables read under `table_provenance`.

    Rates are currency per US dollar. Deflators are rebased to 100 in one base year.
    `deflator_entity_roles` maps each role that may supply the deflator entity to whose prices that
    is. `flow_population_types` are the only types converted, so stocks refuse. `fallback_entity`
    stands in for an entity absent from the whole deflator table.
    """

    recipe_id: str
    exchange_rate_variable: str
    deflator_variable: str
    # A mapping cannot be hashed, so the hash leaves it out. Equality compares it.
    deflator_entity_roles: Mapping[str, DeflationBasis] = field(hash=False)
    flow_population_types: frozenset[str]
    forecast_policy: str
    table_provenance: str
    fallback_entity: str | None = None


def recipe_body_digest(recipe: ConversionRecipe) -> str:
    """SHA-256 of the recipe in JCS form. `deflator_entity_roles` contributes its roles only, as
    each basis follows from the table and role.
    """
    projection: dict[str, object] = {
        "recipe_id": recipe.recipe_id,
        "exchange_rate_variable": recipe.exchange_rate_variable,
        "deflator_variable": recipe.deflator_variable,
        "deflator_entity_roles": sorted(recipe.deflator_entity_roles),
        "flow_population_types": sorted(recipe.flow_population_types),
        "forecast_policy": recipe.forecast_policy,
        "table_provenance": recipe.table_provenance,
        "fallback_entity": recipe.fallback_entity,
    }
    return hashlib.sha256(canonicalize(projection)).hexdigest()


_DAC_TABLES = "provenance/ONEConversionTablesDAC"
_IMF_TABLES = "provenance/ONEConversionTablesIMF"

# IDS types reserves, a stock, and GNP, a flow, as `EconomicActivity`, so that type stays out until
# the pipeline separates them.
_FINANCE_FLOW_POPULATION_TYPES = frozenset({"FinancialFlow", "FinancialObligation"})

RECIPE_BODIES: dict[str, ConversionRecipe] = {
    "ConversionRecipeDAC": ConversionRecipe(
        recipe_id="ConversionRecipeDAC",
        exchange_rate_variable="ExchangeRate_CurrencyUnit_ConversionRecipeDAC",
        deflator_variable="Deflator_EconomicProduction_ConversionRecipeDAC",
        # The DAC table has providers' deflators and the DAC countries' total, so rows are in
        # provider prices whichever role keys them.
        deflator_entity_roles=MappingProxyType(
            {"financingProvider": "donor", "observationAbout": "donor"}
        ),
        flow_population_types=_FINANCE_FLOW_POPULATION_TYPES,
        forecast_policy="FlagProjected",
        table_provenance=_DAC_TABLES,
        fallback_entity="DACCountriesTotal",
    ),
    "ConversionRecipeIMF": ConversionRecipe(
        recipe_id="ConversionRecipeIMF",
        exchange_rate_variable="ExchangeRate_CurrencyUnit_ConversionRecipeIMF",
        deflator_variable="Deflator_EconomicProduction_ConversionRecipeIMF",
        deflator_entity_roles=MappingProxyType(
            {"financingProvider": "donor", "observationAbout": "national"}
        ),
        # The population type the WEO import gives its nominal GDP variables.
        flow_population_types=frozenset({"EconomicProduction"}),
        forecast_policy="FlagProjected",
        table_provenance=_IMF_TABLES,
    ),
    "ConversionRecipeIDS": ConversionRecipe(
        recipe_id="ConversionRecipeIDS",
        exchange_rate_variable="ExchangeRate_CurrencyUnit_ConversionRecipeIMF",
        deflator_variable="Deflator_EconomicProduction_ConversionRecipeIMF",
        # Debt deflates by the debtor's prices, and every IDS `StatVar` declares the debtor role.
        deflator_entity_roles=MappingProxyType({"financingRecipient": "recipient"}),
        flow_population_types=_FINANCE_FLOW_POPULATION_TYPES,
        forecast_policy="FlagProjected",
        table_provenance=_IMF_TABLES,
    ),
}

RECIPE_CLASSES: tuple[str, ...] = tuple(sorted(RECIPE_BODIES))
"""Published as the capabilities field `recipe_classes`."""
