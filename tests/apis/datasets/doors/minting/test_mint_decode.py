"""Tests that minting uses the fixture code index to decode declared CRS axes by default.
The fixture uses a real indexed StatVar. Undeclared constraint properties stay undecoded.
"""

from __future__ import annotations

from dfo_data_tools.indexes.code_index.model.shared import get_index

# This indexed StatVar has four declared CRS axes and two undeclared constraints.
# The undeclared constraints stay undecoded.
_STAT_VAR = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)

# Expected labels from the fixture index, in decode-plan column order.
_EXPECTED_DECODED_LABELS = {
    "stat_var_crsCooperationModality": "general budget support",
    "stat_var_crsPurpose": "vocational training",
    "stat_var_crsTypeOfFinance": "standard grant",
    "stat_var_crsTypeOfFlow": "official development assistance",
}


def test_the_fixture_statvar_declares_the_expected_codes():
    # Keep the fixture aligned with the fixture index's StatVar declaration.
    index = get_index()
    statvar = next(row for row in index.statvars if row.dcid == _STAT_VAR)
    assert statvar.observation_properties == ("financingProvider", "financingRecipient")
    decoded = {
        f"stat_var_{code_system}": index.code_by_dcid(value).label
        for code_system, value in statvar.constraint_properties.items()
        if code_system in index.declarations
    }
    assert decoded == _EXPECTED_DECODED_LABELS
