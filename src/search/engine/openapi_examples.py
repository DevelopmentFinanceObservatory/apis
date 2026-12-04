"""The request examples the Search routes publish in the OpenAPI document.

They ask for net bilateral ODA disbursements from DAC donors to Kenya (OECD DAC2a), which
`POST /api/search/resolve` resolves to `KENYA_ODA_SPEC_ID` with `KENYA_ODA_DEFINITION`. The
Datasets routes reuse that spec for their own examples.
"""

from __future__ import annotations

from typing import Any

from dfo_platform.examples import openapi_example

KENYA_ODA_QUERY = "ODA to Kenya"

KENYA_ODA_SPEC_ID = "spec_e3f476869a3320fc0d376c259f6fe230"

KENYA_ODA_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    },
    "slots": [
        {"property": "dac2aAidType", "binding": {"state": "value", "ref": "DAC2aAidType206"}},
        {"property": "dacTypeOfFinance", "binding": {"state": "unbound"}},
        {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
        {"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}},
    ],
    "entities": {"destination": ["country/KEN"], "origin": ["DACOfficialDonors"]},
    "requested_window": {"kind": "all"},
    "facets": {"provenance": {"state": "value", "ref": "provenance/ONEDAC2aBilateral"}},
}

KENYA_ODA_DEFINITION: dict[str, Any] = {
    "schema_version": 1,
    "spec_id": KENYA_ODA_SPEC_ID,
    "identity": KENYA_ODA_IDENTITY,
}

RESOLVE_BODY = openapi_example(
    "Resolve a question about ODA to Kenya",
    {"schema_version": 1, "input": {"kind": "raw_text", "query": KENYA_ODA_QUERY}},
)

OPTIONS_BODY = openapi_example(
    "List the recipients the ODA to Kenya spec could name instead",
    {"schema_version": 1, "identity": KENYA_ODA_IDENTITY, "for": {"role": "destination"}},
)

STATED_SCOPE_BODY = openapi_example(
    "Read the scope a question states", {"texts": ["Net ODA disbursements to Kenya"]}
)

CATALOGUE_PLACE = openapi_example("Kenya", "country/KEN")
