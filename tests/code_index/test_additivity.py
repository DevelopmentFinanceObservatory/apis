"""Whether a frame's values add across its entities and whether its unit is a pure number
(`code_index.additivity`), over StatVars of the recorded code index."""

from __future__ import annotations

import pytest

from code_index import CodeIndex
from code_index.additivity import (
    additive_across_entities,
    dimensionless,
    measure_is_count,
    stat_var_five_tuples,
)
from statvar_members import FiveTuple
from tests.code_index.support import INDEX_FIXTURE, load_index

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


# The arcs Data Commons states for each, as a pinned mint's trace states them.
_COUNT = FiveTuple(population_type="Person", measured_property="count", stat_type="measuredValue")
_RATE = FiveTuple(
    population_type="Person", measured_property="unemploymentRate", stat_type="measuredValue"
)
_COUNT_PER_AREA = FiveTuple(
    population_type="Person",
    measured_property="count",
    stat_type="measuredValue",
    measurement_denominator="Area",
)
_UNEMPLOYMENT_RATE = "dcid:UnemploymentRate_Person"
_PER_AREA = "dcid:Count_Person_PerArea"


@pytest.mark.parametrize(
    ("refs", "identity", "stated", "count"),
    [
        pytest.param((_OFF_INDEX,), _pinned(_OFF_INDEX), {_OFF_INDEX: _COUNT}, True, id="count"),
        pytest.param(
            (_UNEMPLOYMENT_RATE,),
            _pinned(_UNEMPLOYMENT_RATE),
            {_UNEMPLOYMENT_RATE: _RATE},
            False,
            id="rate",
        ),
        pytest.param(
            (_PER_AREA,), _pinned(_PER_AREA), {_PER_AREA: _COUNT_PER_AREA}, False, id="denominator"
        ),
        # An index row: ODA is an amount, no count.
        pytest.param((_CRS_ODA,), _pinned(_CRS_ODA), {}, False, id="amount"),
        pytest.param((_MEAN_GRACE_PERIOD,), {}, {}, False, id="mean"),
        # A pinned StatVar off the index whose trace states no arcs.
        pytest.param((_OFF_INDEX,), _pinned(_OFF_INDEX), {}, None, id="unknown"),
        # A trace written before entries stated `measured_property`.
        pytest.param(
            (_OFF_INDEX,),
            _pinned(_OFF_INDEX),
            {_OFF_INDEX: FiveTuple(stat_type="measuredValue")},
            None,
            id="no_measured_property",
        ),
        pytest.param(
            (_OFF_INDEX,),
            _described(stat_type="measuredValue"),
            {},
            True,
            id="described_count",
        ),
        # A known non-count member outranks an unknown one, and an unknown one a count.
        pytest.param(
            (_OFF_INDEX, _UNEMPLOYMENT_RATE, _PER_AREA),
            {},
            {_UNEMPLOYMENT_RATE: _RATE},
            False,
            id="rate_beside_unknown",
        ),
        pytest.param(
            (_OFF_INDEX, _PER_AREA), {}, {_OFF_INDEX: _COUNT}, None, id="count_beside_unknown"
        ),
        pytest.param((), {}, {}, None, id="no_stat_var"),
    ],
)
def test_a_measure_is_a_count_when_every_stat_var_counts_with_no_denominator(
    recorded: CodeIndex,
    refs: tuple[str, ...],
    identity: dict[str, object],
    stated: dict[str, FiveTuple],
    count: bool | None,
) -> None:
    five_tuples = stat_var_five_tuples(recorded, refs, identity=identity, stated=stated)

    assert measure_is_count(five_tuples) is count
