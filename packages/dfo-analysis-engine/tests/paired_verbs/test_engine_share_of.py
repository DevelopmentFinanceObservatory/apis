from __future__ import annotations

import json
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import pytest
from dfo_frame_grammar import Frame, unit_cell_to_json
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart
from frame_fixtures import (
    facet_disjoint_by_reporter_frame,
    join_compatible_frame_pair,
    multi_unit_frame,
    plain_single_unit_frame,
    unit_and_unitless_row_frame,
    unit_partially_declared_frame,
)

from dfo_analysis_engine.kernel.common import FacetSelection, UnitHeterogeneousError
from dfo_analysis_engine.paired_verbs.share_of import (
    ShareOfFacetMismatchError,
    ShareOfGrainMismatchError,
    ShareOfKeyUnknownError,
    ShareOfKeyUnmatchedError,
    ShareOfNonFiniteResultError,
    ShareOfResult,
    ShareOfUnitUnboundError,
)
from dfo_analysis_engine.paired_verbs.share_of import run_share_of as run_share_of_labelled
from dfo_analysis_engine.spec.op_spec import ShareOfOpSpec
from dfo_analysis_engine.verbs.aggregate import ComposedUnitSumError

_FIXTURES = Path(__file__).parents[1] / "fixtures"

# The minted ref the tool passes as `stat_var`.
_SHARE_STAT_VAR = "dcid:ops_" + "c" * 32
run_share_of = partial(run_share_of_labelled, stat_var=_SHARE_STAT_VAR)


def _frame(rows: list[dict[str, object]], *, role_keys: list[str] | None = None) -> Frame:
    return Frame.build(role_keys=role_keys or ["reporter"], rows=rows)


def _row(
    *,
    reporter: str = "dcid:USA",
    year: str = "2020",
    value: float = 1.0,
    stat_var: str = "dcid:X",
    **extra: object,
) -> dict:
    return {
        "stat_var": stat_var,
        "reporter": reporter,
        "time_period": year,
        "value": value,
        **extra,
    }


def test_golden_worked_share_of_matches_the_committed_fixture() -> None:
    golden = json.loads((_FIXTURES / "share_of_golden.json").read_text())
    oda, gni = join_compatible_frame_pair()

    result = run_share_of(
        oda,
        gni,
        numerator_entity=golden["numerator_entity"],
        denominator_entity=golden["denominator_entity"],
    )

    assert list(result.numerator_periods) == golden["expected_numerator_periods"]
    assert list(result.denominator_periods) == golden["expected_denominator_periods"]
    actual = [
        {
            "time_period": ps.time_period,
            "numerator_value": ps.numerator_value,
            "denominator_value": ps.denominator_value,
            "percent": ps.percent,
        }
        for ps in result.period_shares
    ]
    assert actual == golden["expected_period_shares"]


def test_numerator_by_empty_reproduces_the_output_frame_byte_for_byte() -> None:
    golden = json.loads((_FIXTURES / "share_of_golden.json").read_text())
    oda, gni = join_compatible_frame_pair()

    result = run_share_of(
        oda,
        gni,
        numerator_entity=golden["numerator_entity"],
        denominator_entity=golden["denominator_entity"],
    )

    assert result.frame.columns == (
        "stat_var",
        "time_period",
        "value",
        "unit",
        "measurementMethod",
        "provenance",
        "status",
    )
    expected_rows = [
        {
            "stat_var": _SHARE_STAT_VAR,
            "time_period": share["time_period"],
            "value": share["percent"],
            "unit": "Percent",
            "measurementMethod": None,
            "provenance": None,
            "status": None,
        }
        for share in golden["expected_period_shares"]
    ]
    actual_rows = [dict(zip(result.frame.columns, row, strict=True)) for row in result.frame.rows]
    assert actual_rows == expected_rows
    assert result.stat_var == _SHARE_STAT_VAR
    assert (result.numerator_stat_var, result.denominator_stat_var) == (
        "dcid:OfficialDevelopmentAssistanceNet_Disbursement",
        "dcid:GrossNationalIncome",
    )


def _period_unmatched(result: ShareOfResult) -> dict[str, int]:
    return {
        cast("str", record.side): record.row_count
        for record in result.exclusions.records
        if record.reason == "period_unmatched"
    }


def test_policy_unmatched_periods_are_left_out_and_recorded() -> None:
    """The same unmatched-period policy as `quotient_of`."""
    numerator = _frame(
        [
            _row(year="2020", value=1.0, stat_var="dcid:X"),
            _row(year="2021", value=2.0, stat_var="dcid:X"),
        ]
    )
    denominator = _frame(
        [
            _row(year="2019", value=8.0, stat_var="dcid:Y"),
            _row(year="2020", value=4.0, stat_var="dcid:Y"),
        ]
    )

    result = run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert [(ps.time_period, ps.percent) for ps in result.period_shares] == [("2020", 25.0)]
    assert result.numerator_periods == ("2020", "2021")
    assert result.denominator_periods == ("2019", "2020")
    assert result.matched_periods == ("2020",)
    assert result.numerator_coverage_fraction == pytest.approx(0.5)
    assert result.denominator_coverage_fraction == pytest.approx(0.5)
    assert _period_unmatched(result) == {"numerator": 1, "denominator": 1}


def test_policy_no_shared_period_refuses() -> None:
    numerator = _frame([_row(year="2020", stat_var="dcid:X")])
    denominator = _frame([_row(year="2021", stat_var="dcid:Y")])

    with pytest.raises(ShareOfGrainMismatchError) as exc_info:
        run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert exc_info.value.numerator_periods == ("2020",)
    assert exc_info.value.denominator_periods == ("2021",)
    assert exc_info.value.key == ()


def test_policy_more_than_one_row_per_period_is_summed_not_ambiguous() -> None:
    """Unlike `compare`'s ambiguous-slice refusal, several rows per period on a side are a
    deliberate total.
    """
    numerator = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0, stat_var="dcid:X"),
            _row(reporter="dcid:GBR", year="2020", value=20.0, stat_var="dcid:X"),
        ]
    )
    denominator = _frame([_row(year="2020", value=100.0, stat_var="dcid:Y")])

    result = run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert result.period_shares[0].numerator_value == pytest.approx(30.0)
    assert result.period_shares[0].percent == pytest.approx(30.0)


def test_zero_denominator_refuses_non_finite_before_dividing() -> None:
    numerator = _frame([_row(year="2020", value=5.0, stat_var="dcid:X")])
    denominator = _frame([_row(year="2020", value=0.0, stat_var="dcid:Y")])

    with pytest.raises(ShareOfNonFiniteResultError) as exc_info:
        run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert exc_info.value.time_period == "2020"
    assert exc_info.value.reason == "zero denominator"


@pytest.mark.parametrize(
    ("numerator_values", "denominator_value"),
    [
        # The exact sum exceeds the double range and is `inf`, which `share_of` refuses.
        pytest.param((1.0e308, 1.0e308), 100.0, id="summed-numerator"),
        # A finite ratio of 2e307 overflows once stated in per cent.
        pytest.param((1.0e307,), 0.5, id="ratio-in-per-cent"),
    ],
)
def test_overflow_refuses_non_finite(
    numerator_values: tuple[float, ...], denominator_value: float
) -> None:
    numerator = _frame(
        [
            _row(reporter=f"dcid:R{index}", year="2020", value=value, stat_var="dcid:X")
            for index, value in enumerate(numerator_values)
        ]
    )
    denominator = _frame([_row(year="2020", value=denominator_value, stat_var="dcid:Y")])

    with pytest.raises(ShareOfNonFiniteResultError) as exc_info:
        run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert exc_info.value.time_period == "2020"
    assert exc_info.value.reason == "overflow"
    assert not math.isfinite(sum(numerator_values) / denominator_value * 100.0)


def test_share_normalises_negative_zero() -> None:
    """`0.0 / -5.0` is `-0.0`, which `two_sided.divide_cell` normalises, so the stored frame has the
    same value the digest renders.
    """
    numerator = _frame([_row(year="2020", value=0.0, stat_var="dcid:X")])
    denominator = _frame([_row(year="2020", value=-5.0, stat_var="dcid:Y")])

    result = run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert repr(result.period_shares[0].percent) == "0.0"


def test_entity_binding_key_order_perturbation_produces_an_identical_result() -> None:
    """`Frame.build` absorbs key order, but an `entity` binding reaches `narrow_and_resolve` as
    passed. The percent is pinned by hand so a formula wrong on both sides cannot pass.
    """
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=30.0, recipient="dcid:KEN"),
            _row(reporter="dcid:GBR", year="2020", value=100.0, recipient="dcid:KEN"),
        ],
        role_keys=["reporter", "recipient"],
    )
    original = run_share_of(
        frame,
        frame,
        numerator_entity={"reporter": "dcid:USA", "recipient": "dcid:KEN"},
        denominator_entity={"reporter": "dcid:GBR", "recipient": "dcid:KEN"},
    )
    perturbed = run_share_of(
        frame,
        frame,
        numerator_entity={"recipient": "dcid:KEN", "reporter": "dcid:USA"},
        denominator_entity={"recipient": "dcid:KEN", "reporter": "dcid:GBR"},
    )

    assert perturbed.period_shares == original.period_shares
    assert original.period_shares[0].percent == pytest.approx(30.0)


def test_heterogeneous_unit_frame_refuses() -> None:
    frame = multi_unit_frame()
    with pytest.raises(UnitHeterogeneousError):
        run_share_of(frame, frame, numerator_entity={"reporter": "dcid:USA"}, denominator_entity={})


def _one_measure_from_two_sources() -> tuple[Frame, Frame]:
    return (
        _frame([_row(reporter="dcid:USA", unit="dcid:USDollar", provenance="dcid:P1")]),
        _frame([_row(reporter="dcid:GBR", unit="dcid:USDollar", provenance="dcid:P2")]),
    )


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param(lambda: (facet_disjoint_by_reporter_frame(),) * 2, id="one-frame"),
        pytest.param(_one_measure_from_two_sources, id="two-frames"),
    ],
)
def test_cross_side_facet_mismatch_refuses_even_though_each_side_resolves_cleanly(
    frames: Callable[[], tuple[Frame, Frame]],
) -> None:
    numerator, denominator = frames()
    with pytest.raises(ShareOfFacetMismatchError) as exc_info:
        run_share_of(
            numerator,
            denominator,
            numerator_entity={"reporter": "dcid:USA"},
            denominator_entity={"reporter": "dcid:GBR"},
        )
    assert exc_info.value.axis == "provenance"
    assert exc_info.value.numerator_ref == "dcid:P1"
    assert exc_info.value.denominator_ref == "dcid:P2"


def test_cross_side_facet_difference_between_two_stat_vars_warns_and_divides() -> None:
    """Two different measures divide, and the warning names both selections."""
    numerator = _frame(
        [_row(stat_var="dcid:DebtService", value=2.0, unit="dcid:USDollar", provenance="dcid:P1")]
    )
    denominator = _frame(
        [_row(stat_var="dcid:Gdp", value=8.0, unit="dcid:USDollar", provenance="dcid:P2")]
    )

    result = run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    assert [ps.percent for ps in result.period_shares] == [25.0]
    assert result.numerator_facet_selections == (FacetSelection(axis="provenance", ref="dcid:P1"),)
    assert result.denominator_facet_selections == (
        FacetSelection(axis="provenance", ref="dcid:P2"),
    )
    assert len(result.warnings) == 1
    assert "'dcid:P1'" in result.warnings[0]
    assert "'dcid:P2'" in result.warnings[0]


def test_facet_left_wholly_unbound_on_one_side_succeeds_rather_than_refusing() -> None:
    """An axis one side never declares is no disagreement: the call succeeds but must warn,
    whichever side is the numerator.
    """
    frame = _frame([_row(reporter="dcid:USA", provenance="dcid:P1"), _row(reporter="dcid:GBR")])

    # `share_of` always records the numerator's facet selections.
    usa_numerator = run_share_of(
        frame,
        frame,
        numerator_entity={"reporter": "dcid:USA"},
        denominator_entity={"reporter": "dcid:GBR"},
    )
    assert usa_numerator.numerator_facet_selections == (
        FacetSelection(axis="provenance", ref="dcid:P1"),
    )
    assert usa_numerator.denominator_facet_selections == ()
    assert len(usa_numerator.warnings) == 1
    assert "provenance" in usa_numerator.warnings[0]
    assert "denominator" in usa_numerator.warnings[0]
    assert "dcid:P1" in usa_numerator.warnings[0]

    # With the side that declares nothing as numerator, the record has no value for the axis.
    gbr_numerator = run_share_of(
        frame,
        frame,
        numerator_entity={"reporter": "dcid:GBR"},
        denominator_entity={"reporter": "dcid:USA"},
    )
    assert gbr_numerator.numerator_facet_selections == ()
    assert gbr_numerator.denominator_facet_selections == (
        FacetSelection(axis="provenance", ref="dcid:P1"),
    )
    assert len(gbr_numerator.warnings) == 1
    assert "provenance" in gbr_numerator.warnings[0]
    assert "numerator" in gbr_numerator.warnings[0]
    assert "no value" in gbr_numerator.warnings[0]


def test_entity_matching_no_rows_with_a_real_pinned_unit_refuses_grain_mismatch_not_unit_not_present() -> (
    None
):
    """A side with no rows is not checked against `pinned_unit`: `UnitNotPresentError` would say the
    side declares nothing, when the fault is the empty selection.
    """
    frame = plain_single_unit_frame()
    with pytest.raises(ShareOfGrainMismatchError) as exc_info:
        run_share_of(
            frame,
            frame,
            numerator_entity={"reporter": "dcid:USA"},
            denominator_entity={"reporter": "dcid:NOPE"},
            denominator_pinned_unit="dcid:USDollar",
        )
    assert exc_info.value.denominator_periods == ()


def test_both_sides_empty_refuses_instead_of_a_vacuous_zero_period_success() -> None:
    """Two empty period sets are equal, so without a guard this returns a success with no matched
    period.
    """
    frame = plain_single_unit_frame()
    with pytest.raises(ShareOfGrainMismatchError) as exc_info:
        run_share_of(
            frame,
            frame,
            numerator_entity={"reporter": "dcid:TYPO_NUMERATOR"},
            denominator_entity={"reporter": "dcid:TYPO_DENOMINATOR"},
        )
    assert exc_info.value.numerator_periods == ()
    assert exc_info.value.denominator_periods == ()


def test_unit_unbound_side_refuses_distinctly_from_a_genuine_unit_mismatch() -> None:
    frame = unit_partially_declared_frame()
    with pytest.raises(ShareOfUnitUnboundError) as exc_info:
        run_share_of(
            frame,
            frame,
            numerator_entity={"reporter": "dcid:USA"},
            denominator_entity={"reporter": "dcid:FRA"},
        )
    assert exc_info.value.unbound_side == "denominator"
    assert exc_info.value.bound_side == "numerator"
    assert exc_info.value.bound_unit == "dcid:USDollar"


def test_unpinned_summed_side_excludes_unitless_rows_like_aggregate_does() -> None:
    """ETH's unitless row must not be summed into a total labelled `dcid:USDollar`."""
    frame = unit_and_unitless_row_frame()
    result = run_share_of(frame, frame, numerator_entity={}, denominator_entity={})
    assert result.period_shares[0].numerator_value == 100.0
    assert result.period_shares[0].denominator_value == 100.0
    sides = {record.side for record in result.exclusions.records if record.reason == "unit_unbound"}
    assert sides == {"numerator", "denominator"}


def test_unit_unbound_exclusion_is_tagged_by_which_side_dropped_it() -> None:
    """A dropped numerator row deflates the share and a dropped denominator row inflates it, so the
    exclusion says which side.
    """
    numerator = _frame(
        [
            _row(reporter="dcid:USA", value=50.0, unit="dcid:USDollar"),
            _row(reporter="dcid:USA", value=25.0),  # unit left unbound
        ]
    )
    denominator = _frame([_row(reporter="dcid:USA", value=200.0, unit="dcid:USDollar")])

    result = run_share_of(numerator, denominator, numerator_entity={}, denominator_entity={})

    unit_unbound = [
        record for record in result.exclusions.records if record.reason == "unit_unbound"
    ]
    assert len(unit_unbound) == 1
    assert unit_unbound[0].side == "numerator"
    assert unit_unbound[0].row_count == 1


def test_entity_narrowed_share_of_records_the_dropped_entities_per_side() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", value=10.0),
            _row(reporter="dcid:GBR", value=20.0),
            _row(reporter="dcid:DEU", value=30.0),
        ]
    )
    result = run_share_of(
        frame,
        frame,
        numerator_entity={"reporter": "dcid:USA"},
        denominator_entity={"reporter": "dcid:GBR"},
    )
    entity_records = {
        record.side: record
        for record in result.exclusions.records
        if record.reason == "entity_not_selected"
    }
    assert entity_records["numerator"].row_count == 2
    assert entity_records["numerator"].entities["reporter"] == ("dcid:DEU", "dcid:GBR")
    assert entity_records["denominator"].row_count == 2
    assert entity_records["denominator"].entities["reporter"] == ("dcid:DEU", "dcid:USA")


_USD_PER_PERSON = unit_cell_to_json(
    ComposedUnit(numerator="dcid:USDollar", denominator=StatVarPart("dcid:Count_Person"))
)


def _aid_per_head() -> Frame:
    return _frame(
        [
            _row(reporter="dcid:KEN", value=10.0, unit=_USD_PER_PERSON),
            _row(reporter="dcid:GTM", value=1.0, unit=_USD_PER_PERSON),
        ]
    )


@pytest.mark.parametrize(
    ("side", "numerator_entity", "denominator_entity"),
    [
        ("denominator", {"reporter": "dcid:KEN"}, {}),
        ("numerator", {}, {"reporter": "dcid:KEN"}),
    ],
)
def test_a_composed_unit_side_summing_several_rows_in_a_cell_refuses(
    side: str, numerator_entity: dict[str, str], denominator_entity: dict[str, str]
) -> None:
    frame = _aid_per_head()

    with pytest.raises(ComposedUnitSumError) as exc_info:
        run_share_of(
            frame,
            frame,
            numerator_entity=numerator_entity,
            denominator_entity=denominator_entity,
        )

    assert exc_info.value.side == side
    assert unit_cell_to_json(exc_info.value.unit) == _USD_PER_PERSON


def test_a_keyed_share_over_a_pooled_composed_unit_denominator_refuses() -> None:
    frame = _aid_per_head()

    with pytest.raises(ComposedUnitSumError) as exc_info:
        run_share_of(
            frame,
            frame,
            numerator_entity={},
            denominator_entity={},
            numerator_by=("reporter",),
        )

    assert exc_info.value.side == "denominator"


@pytest.mark.parametrize("denominator_by", [{}, {"reporter": "reporter"}])
def test_composed_unit_sides_holding_one_row_per_cell_compute(
    denominator_by: dict[str, str],
) -> None:
    """A keyed denominator, or a pooled one bound to a single recipient, adds nothing."""
    frame = _aid_per_head()

    result = run_share_of(
        frame,
        frame,
        numerator_entity={},
        denominator_entity={} if denominator_by else {"reporter": "dcid:KEN"},
        numerator_by=("reporter",),
        denominator_by=denominator_by,
    )

    shares = {ps.key: ps.percent for ps in result.period_shares}
    expected_gtm = 100.0 if denominator_by else 10.0
    assert shares == {
        (("reporter", "dcid:KEN"),): 100.0,
        (("reporter", "dcid:GTM"),): expected_gtm,
    }


def _keyed_frame(rows: list[dict[str, object]], *, role_keys: list[str]) -> Frame:
    return Frame.build(role_keys=role_keys, rows=rows)


def test_per_axis_keyed_share_of_yields_one_share_per_donor_per_period() -> None:
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "time_period": "2020",
                "value": 10.0,
            },
            {
                "stat_var": "dcid:X",
                "donor": "dcid:GBR",
                "time_period": "2020",
                "value": 20.0,
            },
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:USA",
                "time_period": "2020",
                "value": 100.0,
            },
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:GBR",
                "time_period": "2020",
                "value": 200.0,
            },
        ],
        role_keys=["provider"],
    )

    result = run_share_of(
        numerator,
        denominator,
        numerator_entity={},
        denominator_entity={},
        numerator_by=("donor",),
        denominator_by={"donor": "provider"},
    )

    shares = {ps.key: ps.percent for ps in result.period_shares}
    assert shares[(("donor", "dcid:USA"),)] == pytest.approx(10.0)
    assert shares[(("donor", "dcid:GBR"),)] == pytest.approx(10.0)
    assert result.frame.rows == tuple(
        sorted(result.frame.rows, key=lambda row: row[result.frame.columns.index("donor")])
    )


def test_pooled_keyed_share_of_divides_by_the_one_period_total_and_differs_from_per_axis() -> None:
    """Pooled divides by the combined denominator total, so it differs from the per-axis reading."""
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "time_period": "2020",
                "value": 10.0,
            },
            {
                "stat_var": "dcid:X",
                "donor": "dcid:GBR",
                "time_period": "2020",
                "value": 20.0,
            },
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [{"stat_var": "dcid:Y", "time_period": "2020", "value": 300.0}],
        role_keys=[],
    )

    result = run_share_of(
        numerator, denominator, numerator_entity={}, denominator_entity={}, numerator_by=("donor",)
    )

    shares = {ps.key: ps.percent for ps in result.period_shares}
    assert shares[(("donor", "dcid:USA"),)] == pytest.approx(100 * 10.0 / 300.0)
    assert shares[(("donor", "dcid:GBR"),)] == pytest.approx(100 * 20.0 / 300.0)
    assert shares[(("donor", "dcid:USA"),)] != pytest.approx(10.0)


def test_two_keys_pair_by_name_not_by_sorted_order() -> None:
    """Pairs by name, not sorted position: a positional pairing would match provider with area. The
    denominator has rows under the swapped pairing, so that fault would divide silently by the
    wrong total.
    """
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "sector": "dcid:Health",
                "time_period": "2020",
                "value": 10.0,
            },
            {
                "stat_var": "dcid:X",
                "donor": "dcid:GBR",
                "sector": "dcid:Education",
                "time_period": "2020",
                "value": 20.0,
            },
        ],
        role_keys=["donor", "sector"],
    )
    denominator = _keyed_frame(
        [
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:USA",
                "area": "dcid:Health",
                "time_period": "2020",
                "value": 1000.0,
            },
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:GBR",
                "area": "dcid:Education",
                "time_period": "2020",
                "value": 2000.0,
            },
            # A group only a swapped pairing would find.
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:Health",
                "area": "dcid:USA",
                "time_period": "2020",
                "value": 9999.0,
            },
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:Education",
                "area": "dcid:GBR",
                "time_period": "2020",
                "value": 8888.0,
            },
        ],
        role_keys=["provider", "area"],
    )

    result = run_share_of(
        numerator,
        denominator,
        numerator_entity={},
        denominator_entity={},
        numerator_by=("donor", "sector"),
        denominator_by={"donor": "provider", "sector": "area"},
    )

    shares = {ps.key: ps.percent for ps in result.period_shares}
    usa_key = (("donor", "dcid:USA"), ("sector", "dcid:Health"))
    gbr_key = (("donor", "dcid:GBR"), ("sector", "dcid:Education"))
    assert shares[usa_key] == pytest.approx(100 * 10.0 / 1000.0)
    assert shares[gbr_key] == pytest.approx(100 * 20.0 / 2000.0)
    # The swapped pairing would have divided by 9999.0 or 8888.0.
    assert shares[usa_key] != pytest.approx(100 * 10.0 / 9999.0)
    assert shares[gbr_key] != pytest.approx(100 * 20.0 / 8888.0)


def test_denominator_by_key_not_in_numerator_by_refuses_at_the_op_spec() -> None:
    with pytest.raises(ValueError, match="denominator_by names column"):
        ShareOfOpSpec(
            frame_ref={"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "b" * 32},
            numerator_by=("donor",),
            denominator_by={"sector": "area"},
        )


def test_denominator_by_partial_mapping_refuses_at_the_engine() -> None:
    """Every `denominator_by` key is one `numerator_by` names, so the op-spec accepts the incomplete
    mapping and only `run_share_of` can refuse it.
    """
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "sector": "dcid:Health",
                "time_period": "2020",
                "value": 10.0,
            }
        ],
        role_keys=["donor", "sector"],
    )
    denominator = _keyed_frame(
        [
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:USA",
                "time_period": "2020",
                "value": 100.0,
            }
        ],
        role_keys=["provider"],
    )

    with pytest.raises(ShareOfKeyUnknownError) as exc_info:
        run_share_of(
            numerator,
            denominator,
            numerator_entity={},
            denominator_entity={},
            numerator_by=("donor", "sector"),
            denominator_by={"donor": "provider"},
        )
    assert exc_info.value.column == "sector"


def test_a_key_with_no_denominator_group_is_left_out_and_recorded() -> None:
    numerator = _keyed_frame(
        [
            {"stat_var": "dcid:X", "donor": "dcid:USA", "time_period": "2020", "value": 10.0},
            {"stat_var": "dcid:X", "donor": "dcid:FRA", "time_period": "2020", "value": 5.0},
            {"stat_var": "dcid:X", "donor": "dcid:FRA", "time_period": "2021", "value": 6.0},
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [{"stat_var": "dcid:Y", "provider": "dcid:USA", "time_period": "2020", "value": 100.0}],
        role_keys=["provider"],
    )

    result = run_share_of(
        numerator,
        denominator,
        numerator_entity={},
        denominator_entity={},
        numerator_by=("donor",),
        denominator_by={"donor": "provider"},
    )

    assert [(ps.key, ps.time_period, ps.percent) for ps in result.period_shares] == [
        ((("donor", "dcid:USA"),), "2020", 10.0),
    ]
    assert result.unmatched_keys == ((("donor", "dcid:FRA"),),)
    assert result.keys_without_shared_period == ()
    assert result.dropped_key_count == 1
    assert result.numerator_periods == ("2020",)
    assert [
        (record.reason, record.side, record.row_count, record.entities)
        for record in result.exclusions.records
    ] == [("unmatched_key", "numerator", 2, {"donor": ("dcid:FRA",)})]


def test_no_numerator_key_with_a_denominator_group_refuses() -> None:
    numerator = _keyed_frame(
        [
            {"stat_var": "dcid:X", "donor": donor, "time_period": "2020", "value": 10.0}
            for donor in ("dcid:USA", "dcid:FRA")
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [{"stat_var": "dcid:Y", "provider": "dcid:DEU", "time_period": "2020", "value": 100.0}],
        role_keys=["provider"],
    )

    with pytest.raises(ShareOfKeyUnmatchedError) as exc_info:
        run_share_of(
            numerator,
            denominator,
            numerator_entity={},
            denominator_entity={},
            numerator_by=("donor",),
            denominator_by={"donor": "provider"},
        )
    assert exc_info.value.numerator_keys == (
        (("donor", "dcid:FRA"),),
        (("donor", "dcid:USA"),),
    )
    assert exc_info.value.denominator_keys == ((("provider", "dcid:DEU"),),)
    assert exc_info.value.numerator_key_count == 2
    assert exc_info.value.denominator_key_count == 1


def test_per_key_unmatched_period_is_left_out_for_that_key_only() -> None:
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "time_period": "2020",
                "value": 10.0,
            },
            {
                "stat_var": "dcid:X",
                "donor": "dcid:FRA",
                "time_period": "2020",
                "value": 5.0,
            },
            {
                "stat_var": "dcid:X",
                "donor": "dcid:FRA",
                "time_period": "2021",
                "value": 6.0,
            },
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:USA",
                "time_period": "2020",
                "value": 100.0,
            },
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:FRA",
                "time_period": "2020",
                "value": 50.0,
            },
        ],
        role_keys=["provider"],
    )

    result = run_share_of(
        numerator,
        denominator,
        numerator_entity={},
        denominator_entity={},
        numerator_by=("donor",),
        denominator_by={"donor": "provider"},
    )

    assert [(ps.key, ps.time_period, ps.percent) for ps in result.period_shares] == [
        ((("donor", "dcid:FRA"),), "2020", 10.0),
        ((("donor", "dcid:USA"),), "2020", 10.0),
    ]
    assert result.numerator_only_periods == (((("donor", "dcid:FRA"),), ("2021",)),)
    assert result.denominator_only_periods == ()
    assert result.numerator_coverage_fraction == pytest.approx(2 / 3)
    assert result.denominator_coverage_fraction == pytest.approx(1.0)
    unmatched = [
        record for record in result.exclusions.records if record.reason == "period_unmatched"
    ]
    assert [(record.side, record.row_count, record.entities) for record in unmatched] == [
        ("numerator", 1, {"donor": ("dcid:FRA",)})
    ]


def test_a_key_with_no_shared_period_is_left_out_and_named() -> None:
    numerator = _keyed_frame(
        [
            {"stat_var": "dcid:X", "donor": "dcid:USA", "time_period": "2020", "value": 10.0},
            {"stat_var": "dcid:X", "donor": "dcid:FRA", "time_period": "2021", "value": 6.0},
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [
            {"stat_var": "dcid:Y", "provider": "dcid:USA", "time_period": "2020", "value": 100.0},
            {"stat_var": "dcid:Y", "provider": "dcid:FRA", "time_period": "2020", "value": 50.0},
        ],
        role_keys=["provider"],
    )

    result = run_share_of(
        numerator,
        denominator,
        numerator_entity={},
        denominator_entity={},
        numerator_by=("donor",),
        denominator_by={"donor": "provider"},
    )

    assert [(ps.key, ps.time_period, ps.percent) for ps in result.period_shares] == [
        ((("donor", "dcid:USA"),), "2020", 10.0),
    ]
    assert result.keys_without_shared_period == ((("donor", "dcid:FRA"),),)
    assert result.dropped_key_count == 1
    assert result.coverage.entities == 1
    unmatched = [
        (record.side, record.row_count, record.entities)
        for record in result.exclusions.records
        if record.reason == "period_unmatched"
    ]
    assert unmatched == [
        ("numerator", 1, {"donor": ("dcid:FRA",)}),
        ("denominator", 1, {"provider": ("dcid:FRA",)}),
    ]


@pytest.mark.parametrize(
    ("donors", "key", "numerator_periods"),
    [
        pytest.param(("dcid:FRA",), (("donor", "dcid:FRA"),), ("2021",), id="one-key-named"),
        pytest.param(("dcid:FRA", "dcid:USA"), (), ("2021",), id="several-keys-none-named"),
    ],
)
def test_no_key_sharing_a_period_refuses(
    donors: tuple[str, ...], key: tuple[tuple[str, str], ...], numerator_periods: tuple[str, ...]
) -> None:
    numerator = _keyed_frame(
        [
            {"stat_var": "dcid:X", "donor": donor, "time_period": "2021", "value": 6.0}
            for donor in donors
        ],
        role_keys=["donor"],
    )
    denominator = _frame([_row(year="2020", value=100.0, stat_var="dcid:Y")])

    with pytest.raises(ShareOfGrainMismatchError) as exc_info:
        run_share_of(
            numerator,
            denominator,
            numerator_entity={},
            denominator_entity={},
            numerator_by=("donor",),
        )
    assert exc_info.value.key == key
    assert exc_info.value.numerator_periods == numerator_periods
    assert exc_info.value.denominator_periods == ("2020",)


def test_zero_denominator_for_one_key_refuses() -> None:
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "time_period": "2020",
                "value": 10.0,
            },
            {
                "stat_var": "dcid:X",
                "donor": "dcid:FRA",
                "time_period": "2020",
                "value": 5.0,
            },
        ],
        role_keys=["donor"],
    )
    denominator = _keyed_frame(
        [
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:USA",
                "time_period": "2020",
                "value": 100.0,
            },
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:FRA",
                "time_period": "2020",
                "value": 0.0,
            },
        ],
        role_keys=["provider"],
    )

    with pytest.raises(ShareOfNonFiniteResultError) as exc_info:
        run_share_of(
            numerator,
            denominator,
            numerator_entity={},
            denominator_entity={},
            numerator_by=("donor",),
            denominator_by={"donor": "provider"},
        )
    assert exc_info.value.time_period == "2020"
    assert exc_info.value.reason == "zero denominator"


def test_role_keys_output_frame_carries_numerator_by_as_its_own_role_columns() -> None:
    numerator = _keyed_frame(
        [
            {
                "stat_var": "dcid:X",
                "donor": "dcid:USA",
                "sector": "dcid:Health",
                "time_period": "2020",
                "value": 10.0,
            }
        ],
        role_keys=["donor", "sector"],
    )
    denominator = _keyed_frame(
        [
            {
                "stat_var": "dcid:Y",
                "provider": "dcid:USA",
                "area": "dcid:Health",
                "time_period": "2020",
                "value": 100.0,
            }
        ],
        role_keys=["provider", "area"],
    )

    result = run_share_of(
        numerator,
        denominator,
        numerator_entity={},
        denominator_entity={},
        numerator_by=("donor", "sector"),
        denominator_by={"donor": "provider", "sector": "area"},
    )

    assert "donor" in result.frame.columns
    assert "sector" in result.frame.columns
    assert "provider" not in result.frame.columns
    assert "area" not in result.frame.columns
