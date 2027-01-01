from __future__ import annotations

from dfo_data_tools.indexes.code_index.model.declarations import (
    COMPOSITES,
)
from tests.apis.datasets._composite_doubles import (
    _DAC2A_FACET,
    _DAC2A_IMPUTED,
    _PROVIDER,
)
from tests.apis.datasets.runtime.test_composite_download import (
    _DAC1_FACET,
    _Populated,
)

_HEADLINE = COMPOSITES[3].provenance


_NET = "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal"


_GRANT_EQUIVALENT = "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal"


def _headline_identity() -> dict:
    """Net flows to 2017, grant equivalents from 2018."""
    return {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": "dac1AidType", "binding": {"state": "value", "ref": "DAC1AidType1010"}},
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
            {"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}},
        ],
        "entities": {"origin": [_PROVIDER]},
        "requested_window": {"kind": "range", "start_year": 2014, "end_year": 2020},
        "facets": {"provenance": {"state": "value", "ref": _HEADLINE}},
    }


def _stacked_dac2a() -> _Populated:
    return {
        "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal": (
            _DAC2A_FACET,
            100,
            (2018, 2019, 2020, 2021),
        ),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021, 2022)),
    }


def _spliced_headline() -> _Populated:
    years = tuple(range(2012, 2023))
    return {_NET: (_DAC1_FACET, 100, years), _GRANT_EQUIVALENT: (_DAC1_FACET, 90, years)}
