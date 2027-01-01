from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from dfo_client_contract.analysis_summary import NAMED_CAP
from dfo_frame_grammar import Frame
from frame_fixtures import (
    facet_disjoint_by_reporter_frame,
    join_compatible_frame_pair,
    multi_unit_frame,
    plain_single_unit_frame,
    unit_disjoint_by_reporter_frame,
    unit_partially_declared_frame,
)

from dfo_analysis_engine.kernel.common import FacetSelection, UnitHeterogeneousError
from dfo_analysis_engine.refusal import RefusalCode
from dfo_analysis_engine.run.engine_refusals import refusal_for_engine_error
from dfo_analysis_engine.verbs.compare import (
    CompareAmbiguousSliceError,
    CompareFacetMismatchError,
    CompareResult,
    CompareUnitUnboundError,
    ComparisonPeriodsDisjointError,
    run_compare,
)
from dfo_analysis_engine.verbs.sum_of import SumOfResult, run_sum_of

_FIXTURES = Path(__file__).parents[1] / "fixtures"
STAT_VAR = "dcid:ops_" + "d" * 32


def _frame(rows: list[dict[str, object]], *, role_keys: list[str] | None = None) -> Frame:
    return Frame.build(role_keys=role_keys or ["reporter"], rows=rows)


def _row(
    *, reporter: str = "dcid:USA", year: str = "2020", value: float = 1.0, **extra: object
) -> dict:
    return {
        "stat_var": "dcid:X",
        "reporter": reporter,
        "time_period": year,
        "value": value,
        **extra,
    }


def test_golden_worked_compare_matches_the_committed_fixture() -> None:
    golden = json.loads((_FIXTURES / "compare_golden.json").read_text())
    oda, gni = join_compatible_frame_pair()

    result = run_compare(
        oda,
        gni,
        stat_var=STAT_VAR,
        left_entity=golden["left_entity"],
        right_entity=golden["right_entity"],
    )

    assert list(result.left_periods) == golden["expected_left_periods"]
    assert list(result.right_periods) == golden["expected_right_periods"]
    assert list(result.intersected_periods) == golden["expected_intersected_periods"]
    assert result.left_coverage_fraction == golden["expected_left_coverage_fraction"]
    assert result.right_coverage_fraction == golden["expected_right_coverage_fraction"]

    actual = [
        {
            "time_period": pc.time_period,
            "left_value": pc.left_value,
            "right_value": pc.right_value,
            "delta": pc.delta,
        }
        for pc in result.period_comparisons
    ]
    assert actual == golden["expected_period_comparisons"]


def test_policy_periods_are_intersected_not_unioned() -> None:
    left = _frame([_row(year="2020"), _row(year="2021"), _row(year="2022")])
    right = _frame([_row(year="2021"), _row(year="2022"), _row(year="2023")])

    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})

    assert result.intersected_periods == ("2021", "2022")


def test_policy_disjoint_periods_refuse() -> None:
    left = _frame([_row(year="2020")])
    right = _frame([_row(year="2023")])

    with pytest.raises(ComparisonPeriodsDisjointError) as exc_info:
        run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})

    assert exc_info.value.left_periods == ("2020",)
    assert exc_info.value.right_periods == ("2023",)


def test_delta_is_right_minus_left() -> None:
    left = _frame([_row(year="2020", value=10.0)])
    right = _frame([_row(year="2020", value=25.0)])
    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})
    assert result.period_comparisons[0].delta == pytest.approx(15.0)


def test_delta_normalises_negative_zero() -> None:
    """`-0.0 - 0.0` is `-0.0`, which `run_compare` normalises, so the stored frame has what the
    digest renders.
    """
    left = _frame([_row(year="2020", value=0.0)])
    right = _frame([_row(year="2020", value=-0.0)])
    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})
    assert repr(result.period_comparisons[0].delta) == "0.0"


def test_entity_binding_key_order_perturbation_produces_an_identical_result() -> None:
    """`Frame.build` absorbs key order, but an `entity` binding reaches `narrow_and_resolve` as
    passed. The delta is pinned by hand so a formula wrong on both sides cannot pass.
    """
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=100.0, recipient="dcid:KEN"),
            _row(reporter="dcid:GBR", year="2020", value=60.0, recipient="dcid:KEN"),
        ],
        role_keys=["reporter", "recipient"],
    )
    original = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"reporter": "dcid:USA", "recipient": "dcid:KEN"},
        right_entity={"reporter": "dcid:GBR", "recipient": "dcid:KEN"},
    )
    perturbed = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"recipient": "dcid:KEN", "reporter": "dcid:USA"},
        right_entity={"recipient": "dcid:KEN", "reporter": "dcid:GBR"},
    )

    assert perturbed.period_comparisons == original.period_comparisons
    assert original.period_comparisons[0].delta == pytest.approx(-40.0)


def test_two_slices_of_one_frame_compares_two_entities() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=100.0),
            _row(reporter="dcid:GBR", year="2020", value=60.0),
        ]
    )
    result = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"reporter": "dcid:USA"},
        right_entity={"reporter": "dcid:GBR"},
    )
    assert result.period_comparisons[0].left_value == 100.0
    assert result.period_comparisons[0].right_value == 60.0
    assert result.frame.table.column("stat_var").to_pylist() == [STAT_VAR]
    assert result.stat_var == STAT_VAR
    assert (result.left_stat_vars, result.right_stat_vars) == (("dcid:X",), ("dcid:X",))
    assert (result.left_entities, result.right_entities) == (
        {"reporter": "dcid:USA"},
        {"reporter": "dcid:GBR"},
    )


@pytest.mark.parametrize("run", [run_compare, run_sum_of], ids=["compare", "sum_of"])
@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        pytest.param(("dcid:A", "dcid:A"), ("dcid:A", "dcid:A"), 2, id="every-period"),
        pytest.param(("dcid:A", "dcid:B"), ("dcid:B", "dcid:A"), 0, id="crossed"),
        pytest.param(("dcid:A", "dcid:A", "dcid:A"), ("dcid:A", "dcid:B", "dcid:B"), 1, id="some"),
        pytest.param(("dcid:A", "dcid:B"), ("dcid:C", "dcid:D"), 0, id="none"),
    ],
)
def test_the_same_stat_var_count_counts_the_periods_both_sides_measure_alike(
    run: Callable[..., CompareResult | SumOfResult],
    left: tuple[str, ...],
    right: tuple[str, ...],
    same: int,
) -> None:
    """Crossed statistical variables give equal sets and no period pairs with itself."""
    years = [str(2020 + at) for at in range(len(left))]
    result = run(
        _frame([_row(year=year, stat_var=sv) for year, sv in zip(years, left, strict=True)]),
        _frame(
            [
                _row(reporter="dcid:GBR", year=year, stat_var=sv)
                for year, sv in zip(years, right, strict=True)
            ]
        ),
        stat_var=STAT_VAR,
        left_entity={},
        right_entity={},
    )

    assert result.same_stat_var_cell_count == same


def test_each_side_holds_the_entity_columns_its_slice_holds_one_value_in() -> None:
    """A column with several values across a side's rows is left out."""

    def retrieved(reporter: str, recipients: tuple[str, str]) -> Frame:
        return _frame(
            [
                _row(reporter=reporter, year=year, recipient=recipient)
                for year, recipient in zip(("2020", "2021"), recipients, strict=True)
            ],
            role_keys=["reporter", "recipient"],
        )

    uk = retrieved("dcid:GBR", ("dcid:KEN", "dcid:KEN"))
    result = run_compare(
        uk,
        retrieved("dcid:FRA", ("dcid:KEN", "dcid:KEN")),
        stat_var=STAT_VAR,
        left_entity={},
        right_entity={},
    )
    mixed = run_compare(
        uk,
        retrieved("dcid:FRA", ("dcid:KEN", "dcid:UGA")),
        stat_var=STAT_VAR,
        left_entity={},
        right_entity={},
    )

    assert result.left_entities == {"reporter": "dcid:GBR", "recipient": "dcid:KEN"}
    assert result.right_entities == {"reporter": "dcid:FRA", "recipient": "dcid:KEN"}
    assert mixed.right_entities == {"reporter": "dcid:FRA"}


def test_ambiguous_entity_binding_refuses() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0),
            _row(reporter="dcid:GBR", year="2020", value=2.0),
        ]
    )
    with pytest.raises(CompareAmbiguousSliceError) as exc_info:
        run_compare(frame, frame, stat_var=STAT_VAR, left_entity={}, right_entity={})
    assert exc_info.value.side == "left"


def test_heterogeneous_unit_frame_refuses() -> None:
    frame = multi_unit_frame()
    with pytest.raises(UnitHeterogeneousError):
        run_compare(
            frame, frame, stat_var=STAT_VAR, left_entity={"reporter": "dcid:USA"}, right_entity={}
        )


def test_a_reporter_narrowed_out_of_a_heterogeneous_frame_succeeds() -> None:
    """Both sides narrow to USA before units are resolved."""
    frame = unit_disjoint_by_reporter_frame()
    result = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"reporter": "dcid:USA"},
        right_entity={"reporter": "dcid:USA"},
    )
    assert result.intersected_periods == ("2020", "2021")
    assert result.left_resolved_unit == "dcid:USDollar"
    assert result.right_resolved_unit == "dcid:USDollar"


def _sourced_frame(reporter: str, provenance: str, stat_vars: Sequence[str]) -> Frame:
    """The statistical variables are on consecutive years from 2020."""
    return _frame(
        [
            _row(
                reporter=reporter,
                year=str(2020 + index),
                stat_var=stat_var,
                unit="dcid:USDollar",
                provenance=provenance,
            )
            for index, stat_var in enumerate(stat_vars)
        ]
    )


_MANY_STAT_VARS = [f"dcid:SV{index:03d}" for index in range(300)]


@pytest.mark.parametrize(
    ("frames", "stat_vars", "stat_var_count"),
    [
        pytest.param(
            lambda: (facet_disjoint_by_reporter_frame(),) * 2,
            ("dcid:OfficialDevelopmentAssistanceNet_Disbursement",),
            1,
            id="one-frame",
        ),
        pytest.param(
            lambda: (
                _sourced_frame("dcid:USA", "dcid:P1", ["dcid:X", "dcid:X"]),
                _sourced_frame("dcid:GBR", "dcid:P2", ["dcid:X", "dcid:X"]),
            ),
            ("dcid:X",),
            1,
            id="two-frames-one-stat-var",
        ),
        pytest.param(
            lambda: (
                _sourced_frame("dcid:USA", "dcid:P1", ["dcid:A", "dcid:B"]),
                _sourced_frame("dcid:GBR", "dcid:P2", ["dcid:C", "dcid:B"]),
            ),
            ("dcid:B",),
            1,
            id="two-frames-one-period-alike",
        ),
        pytest.param(
            lambda: (
                _sourced_frame("dcid:USA", "dcid:P1", _MANY_STAT_VARS[::-1]),
                _sourced_frame("dcid:GBR", "dcid:P2", _MANY_STAT_VARS[::-1]),
            ),
            tuple(_MANY_STAT_VARS[:NAMED_CAP]),
            300,
            id="two-frames-300-shared-stat-vars",
        ),
    ],
)
def test_cross_side_facet_mismatch_refuses_even_though_each_side_resolves_cleanly(
    frames: Callable[[], tuple[Frame, Frame]],
    stat_vars: tuple[str, ...],
    stat_var_count: int,
) -> None:
    """Each side resolves alone, so only the pairing can refuse. It names at most `NAMED_CAP`
    variables and counts them all.
    """
    left, right = frames()
    with pytest.raises(CompareFacetMismatchError) as exc_info:
        run_compare(
            left,
            right,
            stat_var=STAT_VAR,
            left_entity={"reporter": "dcid:USA"},
            right_entity={"reporter": "dcid:GBR"},
        )
    assert exc_info.value.axis == "provenance"
    assert exc_info.value.left_ref == "dcid:P1"
    assert exc_info.value.right_ref == "dcid:P2"
    assert exc_info.value.stat_vars == stat_vars
    assert exc_info.value.stat_var_count == stat_var_count
    refusal = refusal_for_engine_error("compare", exc_info.value)
    assert refusal is not None
    assert refusal.code == RefusalCode.CROSS_FRAME_FACET_MISMATCH
    unnamed = _MANY_STAT_VARS[NAMED_CAP:] if stat_var_count > NAMED_CAP else []
    assert not [stat_var for stat_var in unnamed if stat_var in refusal.message]


@pytest.mark.parametrize(
    "right_stat_vars",
    [
        pytest.param(("dcid:C", "dcid:D"), id="disjoint"),
        pytest.param(("dcid:B", "dcid:A"), id="crossed"),
    ],
)
def test_cross_side_facet_difference_with_no_period_alike_warns_and_compares(
    right_stat_vars: tuple[str, str],
) -> None:
    """No period has one `StatVar` on both sides, so the comparison runs, leaves provenance unbound
    and warns.
    """
    left = _sourced_frame("dcid:USA", "dcid:P1", ["dcid:A", "dcid:B"])
    right = _sourced_frame("dcid:GBR", "dcid:P2", right_stat_vars)

    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})

    assert result.intersected_periods == ("2020", "2021")
    assert result.frame.table.column("stat_var").to_pylist() == [STAT_VAR, STAT_VAR]
    assert result.left_stat_vars == ("dcid:A", "dcid:B")
    assert result.right_stat_vars == tuple(sorted(right_stat_vars))
    assert result.same_stat_var_cell_count == 0
    assert result.frame.table.column("provenance").to_pylist() == [None, None]
    assert result.left_facet_selections == (FacetSelection(axis="provenance", ref="dcid:P1"),)
    assert result.right_facet_selections == (FacetSelection(axis="provenance", ref="dcid:P2"),)
    assert len(result.warnings) == 1
    assert "'dcid:P1'" in result.warnings[0]
    assert "'dcid:P2'" in result.warnings[0]


def test_facet_left_wholly_unbound_on_one_side_succeeds_rather_than_refusing() -> None:
    """An axis one side never declares is no disagreement: the call succeeds but must warn,
    whichever side is `left`.
    """
    frame = _frame([_row(reporter="dcid:USA", provenance="dcid:P1"), _row(reporter="dcid:GBR")])

    # compare's output includes the left side's facet selections.
    usa_left = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"reporter": "dcid:USA"},
        right_entity={"reporter": "dcid:GBR"},
    )
    assert usa_left.left_facet_selections == (FacetSelection(axis="provenance", ref="dcid:P1"),)
    assert usa_left.right_facet_selections == ()
    assert len(usa_left.warnings) == 1
    assert "provenance" in usa_left.warnings[0]
    assert "right" in usa_left.warnings[0]
    assert "dcid:P1" in usa_left.warnings[0]

    # With the side that declares nothing as `left`, the output has no value for the axis, so a
    # warning says so.
    gbr_left = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"reporter": "dcid:GBR"},
        right_entity={"reporter": "dcid:USA"},
    )
    assert gbr_left.left_facet_selections == ()
    assert gbr_left.right_facet_selections == (FacetSelection(axis="provenance", ref="dcid:P1"),)
    assert len(gbr_left.warnings) == 1
    assert "provenance" in gbr_left.warnings[0]
    assert "left" in gbr_left.warnings[0]
    assert "no value" in gbr_left.warnings[0]


def test_entity_matching_no_rows_with_a_real_pinned_unit_refuses_periods_disjoint_not_unit_not_present() -> (
    None
):
    """A side with no rows is not checked against `pinned_unit`: `UnitNotPresentError` would
    misreport an empty selection.
    """
    frame = plain_single_unit_frame()
    with pytest.raises(ComparisonPeriodsDisjointError) as exc_info:
        run_compare(
            frame,
            frame,
            stat_var=STAT_VAR,
            left_entity={"reporter": "dcid:USA"},
            right_entity={"reporter": "dcid:NOPE"},
            right_pinned_unit="dcid:USDollar",
        )
    assert exc_info.value.right_periods == ()


def test_unit_unbound_side_refuses_distinctly_from_a_genuine_unit_mismatch() -> None:
    frame = unit_partially_declared_frame()
    with pytest.raises(CompareUnitUnboundError) as exc_info:
        run_compare(
            frame,
            frame,
            stat_var=STAT_VAR,
            left_entity={"reporter": "dcid:USA"},
            right_entity={"reporter": "dcid:FRA"},
        )
    assert exc_info.value.unbound_side == "right"
    assert exc_info.value.bound_side == "left"
    assert exc_info.value.bound_unit == "dcid:USDollar"


def test_unit_unbound_exclusion_is_tagged_by_which_side_dropped_it() -> None:
    left = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=50.0, unit="dcid:USDollar"),
            _row(reporter="dcid:USA", year="2021", value=25.0),  # unit left unbound
        ]
    )
    right = _frame([_row(reporter="dcid:USA", year="2020", value=200.0, unit="dcid:USDollar")])

    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})

    unit_unbound = [
        record for record in result.exclusions.records if record.reason == "unit_unbound"
    ]
    assert len(unit_unbound) == 1
    assert unit_unbound[0].side == "left"
    assert unit_unbound[0].row_count == 1


def test_unintersected_periods_are_recorded_as_exclusions_per_side() -> None:
    """Only an exclusion names which periods the coverage fraction lost."""
    left = _frame([_row(year="2021"), _row(year="2022"), _row(year="2023")])
    right = _frame([_row(year="2022"), _row(year="2023"), _row(year="2024")])

    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})

    period_records = {
        record.side: record
        for record in result.exclusions.records
        if record.reason == "period_unmatched"
    }
    assert set(period_records) == {"left", "right"}
    assert period_records["left"].row_count == 1
    assert period_records["right"].row_count == 1


def test_full_period_overlap_records_no_period_unmatched_exclusion() -> None:
    left = _frame([_row(year="2021"), _row(year="2022")])
    right = _frame([_row(year="2021"), _row(year="2022")])

    result = run_compare(left, right, stat_var=STAT_VAR, left_entity={}, right_entity={})

    assert not any(record.reason == "period_unmatched" for record in result.exclusions.records)


def test_entity_narrowed_compare_records_the_dropped_entities_per_side() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0),
            _row(reporter="dcid:GBR", year="2020", value=2.0),
            _row(reporter="dcid:DEU", year="2020", value=3.0),
        ]
    )
    result = run_compare(
        frame,
        frame,
        stat_var=STAT_VAR,
        left_entity={"reporter": "dcid:USA"},
        right_entity={"reporter": "dcid:GBR"},
    )
    entity_records = {
        record.side: record
        for record in result.exclusions.records
        if record.reason == "entity_not_selected"
    }
    assert entity_records["left"].row_count == 2
    assert entity_records["left"].entities["reporter"] == ("dcid:DEU", "dcid:GBR")
    assert entity_records["right"].row_count == 2
    assert entity_records["right"].entities["reporter"] == ("dcid:DEU", "dcid:USA")


def test_default_entity_binding_over_an_already_empty_frame_with_a_pin_refuses_periods_disjoint_not_unit_not_present() -> (
    None
):
    """`entity={}` is falsy but says nothing about whether there are rows to check a pin against."""
    left = plain_single_unit_frame()
    right = Frame.build(role_keys=["reporter"], rows=[])
    with pytest.raises(ComparisonPeriodsDisjointError) as exc_info:
        run_compare(
            left,
            right,
            stat_var=STAT_VAR,
            left_entity={"reporter": "dcid:USA"},
            right_entity={},
            right_pinned_unit="dcid:USDollar",
        )
    assert exc_info.value.right_periods == ()
