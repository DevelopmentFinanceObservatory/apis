from __future__ import annotations

from dfo_data_tools.indexes.code_index.model.shared import get_index

# Four declared CRS axes and two undeclared constraints, which stay undecoded.
_STAT_VAR = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)

_EXPECTED_DECODED_LABELS = {
    "stat_var_crsCooperationModality": "general budget support",
    "stat_var_crsPurpose": "vocational training",
    "stat_var_crsTypeOfFinance": "standard grant",
    "stat_var_crsTypeOfFlow": "official development assistance",
}


def test_the_fixture_statvar_declares_the_expected_codes():
    index = get_index()
    statvar = next(row for row in index.statvars if row.dcid == _STAT_VAR)
    assert statvar.observation_properties == ("financingProvider", "financingRecipient")
    decoded = {
        f"stat_var_{code_system}": index.code_by_dcid(value).label
        for code_system, value in statvar.constraint_properties.items()
        if code_system in index.declarations
    }
    assert decoded == _EXPECTED_DECODED_LABELS
