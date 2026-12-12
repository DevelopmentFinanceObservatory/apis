"""The request examples the Graph routes publish in the OpenAPI document.

They read Kenya, the European Union's member countries, the OECD DAC2A dataset and one of its
statistical variables, the disbursements of capital subscriptions on an encashment basis.
"""

from __future__ import annotations

from dfo_data_tools.platform.web.examples import openapi_example

_DAC2A_VARIABLE = "Amount_FinancialFlow_Disbursement_DAC2aAidType211_Nominal"
_OECD = "dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd"
_DAC2A = "provenance/OECDDAC2A"

RESOLVE_BODY = openapi_example("Resolve a place name", {"texts": ["Kenya"]})

NODES_BODY = openapi_example(
    "Read Kenya and the DAC's official donors", {"dcids": ["country/KEN", "DACOfficialDonors"]}
)

SCHEMA_CHECK_BODY = openapi_example(
    "Check a DAC2A StatVar's definition",
    {
        "rows": [
            {
                "dcid": _DAC2A_VARIABLE,
                "population_type": "FinancialFlow",
                "measured_property": "amount",
                "stat_type": "measuredValue",
                "measurement_qualifier": "Nominal",
                "constraint_properties": {
                    "financialFlowType": "Disbursement",
                    "dac2aAidType": "DAC2aAidType211",
                },
                "observation_properties": ["financingProvider", "financingRecipient"],
            }
        ]
    },
)

NODE_DCID = openapi_example("Kenya", "country/KEN")
AS_OF = openapi_example("As of 1 January 2024", "2024-01-01")
DOCUMENTATION_DCID = openapi_example("The OECD DAC2A dataset", _DAC2A)
SCHEMA_NODE_DCID = openapi_example("The DAC 2a aid type property", "dac2aAidType")
SCHEMA_SEARCH_Q = openapi_example("Schema nodes about disbursements", "disbursement")
SCHEMA_SEARCH_BASE = openapi_example("Leave out the base Data Commons schema", False)
SCHEMA_SEARCH_UN = openapi_example("Leave out the UN System schema", False)

MEMBERS_DCID = openapi_example("The European Union", "EuropeanUnion")
MEMBERS_RELATION = openapi_example("The group's members", "members")
MEMBERS_PROJECTION = openapi_example("Member countries only", "countries")

VARIABLES_ORIGIN = openapi_example("StatVars DFO declares", "dfo")
VARIABLES_SOURCE = openapi_example("Published by the OECD", _OECD)
VARIABLES_DATASET = openapi_example("Held by the OECD DAC2A dataset", _DAC2A)
