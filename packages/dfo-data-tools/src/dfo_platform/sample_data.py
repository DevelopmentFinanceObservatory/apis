"""Sample data that the OpenAPI examples of more than one service share.

Pure constants with no import of a service package, so a service installed alone imports it.
The spec is net bilateral ODA disbursements from DAC providers to Kenya (OECD DAC2a), the spec
`POST /api/search/resolve` answers for "ODA to Kenya". `KENYA_ODA_CONTENT_VERSION` and
`KENYA_ODA_FRAME_DIGEST` name a version stored in the dev and production environments. An
environment that minted the spec later has it under other versions.
"""

from __future__ import annotations

from typing import Any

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

KENYA_ODA_CONTENT_VERSION = "cv_4b548e99a2999c4d9846f0c69e0cb680"
KENYA_ODA_FRAME_DIGEST = "sha256:f106fc58e9396d1197c451d59b4ca026cd39f95e5eea459b3bfdc475645b965d"
