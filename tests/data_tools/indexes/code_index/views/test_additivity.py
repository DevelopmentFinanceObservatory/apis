"""Whether a frame's values add across its entities and whether its unit is a pure number
(`dfo_data_tools.indexes.code_index.views.additivity`), over StatVars of the recorded code index."""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.additivity import (
    additive_across_entities,
    dimensionless,
    stat_var_five_tuples,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_CRS_ODA = (
    "dcid:Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110"
    "_CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)
_ODA_PER_HEAD = (
    "dcid:Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal_AsAFractionOf_Count_Person"
)
_ODA_SHARE_OF_GNI = (
    "dcid:Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal_AsAFractionOf"
    "_PrimaryIncome_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal"
)
_MEAN_GRACE_PERIOD = "dcid:Mean_GracePeriod_FinancialObligation_Commitment_IDSCreditorTypeOFFT"
# A StatVar the index holds no row of.
_OFF_INDEX = "dcid:Count_Person"


@pytest.fixture(scope="module")
def recorded() -> CodeIndex:
    return load_index(INDEX_FIXTURE)


def _pinned(ref: str) -> dict[str, object]:
    return {"shape": {"kind": "stat_var", "id": ref.removeprefix("dcid:")}}


def _described(**shape: object) -> dict[str, object]:
    return {
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
            **shape,
        }
    }


@pytest.mark.parametrize(
    ("refs", "identity", "units", "additive", "pure"),
    [
        pytest.param((_CRS_ODA,), _pinned(_CRS_ODA), ("CurrencyUSD",), True, False, id="crs_oda"),
        pytest.param(
            (_ODA_PER_HEAD,), _pinned(_ODA_PER_HEAD), ("CurrencyUSD",), False, False, id="per_head"
        ),
        pytest.param(
            (_MEAN_GRACE_PERIOD,), _pinned(_MEAN_GRACE_PERIOD), ("Year",), False, None, id="mean"
        ),
        pytest.param(
            (_ODA_SHARE_OF_GNI,),
            _pinned(_ODA_SHARE_OF_GNI),
            ("Percent",),
            False,
            True,
            id="percent_of_gni",
        ),
        # The index holds no row of a pinned StatVar off it, so its statType is unknown.
        pytest.param(
            (_OFF_INDEX,), _pinned(_OFF_INDEX), ("SDG_NUMBER",), None, False, id="unknown"
        ),
        # A known non-additive member outranks an unknown one.
        pytest.param(
            (_CRS_ODA, _MEAN_GRACE_PERIOD, _OFF_INDEX),
            {},
            ("CurrencyUSD",),
            False,
            False,
            id="mixed",
        ),
        # A described identity states the arcs of every member off the index.
        pytest.param(
            (_OFF_INDEX,),
            _described(stat_type="measuredValue"),
            ("SDG_NUMBER",),
            True,
            False,
            id="described_count",
        ),
        pytest.param(
            (_OFF_INDEX,),
            _described(stat_type="measuredValue", measurement_denominator={"unresolved": True}),
            ("SDG_NUMBER",),
            False,
            False,
            id="described_unresolved_denominator",
        ),
        pytest.param((_OFF_INDEX,), _described(), ("SDG_NUMBER",), None, False, id="no_stat_type"),
        pytest.param(
            (_CRS_ODA,), _pinned(_CRS_ODA), ("Per1000Persons",), False, True, id="rate_unit"
        ),
        # A growth of ODA is a fraction of its start value: no total adds over its entities.
        pytest.param(
            (_CRS_ODA,), _pinned(_CRS_ODA), ("RelativeChange",), False, True, id="growth_rate"
        ),
        pytest.param((_CRS_ODA,), _pinned(_CRS_ODA), ("Year",), None, None, id="other_unit"),
        pytest.param((_CRS_ODA,), _pinned(_CRS_ODA), (), None, None, id="no_unit"),
    ],
)
def test_additivity_reads_stat_type_denominator_and_unit(
    recorded: CodeIndex,
    refs: tuple[str, ...],
    identity: dict[str, object],
    units: tuple[str, ...],
    additive: bool | None,
    pure: bool | None,
) -> None:
    five_tuples = stat_var_five_tuples(recorded, refs, identity=identity, stated={})

    assert additive_across_entities(five_tuples, units=units) is additive
    assert dimensionless(units) is pure


def test_a_trace_s_arcs_state_a_stat_var_off_the_index(recorded: CodeIndex) -> None:
    """A trace entry's arcs answer for a StatVar the index holds no row of, before a described
    identity's, and an index row answers before both."""
    stated = {
        _OFF_INDEX: FiveTuple(stat_type="measuredValue", measurement_denominator="Count_Person"),
        _CRS_ODA: FiveTuple(stat_type="meanValue"),
    }
    five_tuples = stat_var_five_tuples(
        recorded,
        (_OFF_INDEX, _CRS_ODA),
        identity=_described(stat_type="measuredValue"),
        stated=stated,
    )

    assert [(t.stat_type, t.measurement_denominator) for t in five_tuples if t is not None] == [
        ("measuredValue", "Count_Person"),
        ("measuredValue", None),
    ]
