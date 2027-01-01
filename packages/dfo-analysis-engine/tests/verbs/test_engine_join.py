from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from dfo_frame_grammar import Frame, frame_sha256
from dfo_frame_grammar.grammar import UnitRequest, unit_cell_to_json
from frame_fixtures import join_compatible_frame_pair, multi_unit_frame

from dfo_analysis_engine.kernel.common import UnitHeterogeneousError
from dfo_analysis_engine.verbs.join import (
    JoinAmbiguousKeyError,
    JoinNoCommonKeyColumnsError,
    JoinResultTooLargeError,
    JoinRightKeysPartialError,
    JoinUnknownKeyError,
    run_join,
)

_FIXTURES = Path(__file__).parents[1] / "fixtures"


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


def test_golden_worked_join_matches_the_committed_fixture() -> None:
    golden = json.loads((_FIXTURES / "join_golden.json").read_text())
    oda, gni = join_compatible_frame_pair()

    result = run_join(oda, gni, join_keys=tuple(golden["join_keys"]))

    assert list(result.join_keys) == golden["expected_resolved_join_keys"]
    assert result.left_dropped_key_count == golden["expected_left_dropped_key_count"]
    assert result.right_dropped_key_count == golden["expected_right_dropped_key_count"]
    actual = [
        {
            "key": [list(pair) for pair in mk.key],
            "time_period": mk.time_period,
            "left_value": mk.left_value,
            "right_value": mk.right_value,
        }
        for mk in result.matched_keys.rows()
    ]
    assert actual == golden["expected_matched_keys"]


def test_the_keys_that_match_in_no_period_are_named_under_their_sides_columns() -> None:
    left = _frame(
        [_row(reporter=code, year=year) for code, year in [("KEN", "2019"), ("KEN", "2020")]]
        + [_row(reporter="UGA"), _row(reporter="TZA")]
    )
    right = _frame(
        [
            {"stat_var": "dcid:Y", "place": code, "time_period": "2020", "value": 1.0}
            for code in ("KEN", "GHA")
        ]
        + [{"stat_var": "dcid:Y", "place": "UGA", "time_period": "2018", "value": 1.0}],
        role_keys=["place"],
    )

    result = run_join(left, right, join_keys=("reporter",), right_keys={"reporter": "place"})

    assert result.left_dropped_key_count == 3
    assert result.left_unmatched_keys == ((("reporter", "TZA"),),)
    assert result.right_unmatched_keys == ((("place", "GHA"),),)
    assert result.keys_without_shared_period == ((("reporter", "UGA"),),)
    assert (result.left_unmatched_entity_count, result.right_unmatched_entity_count) == (2, 2)


def test_policy_unmatched_keys_are_dropped_and_counted_on_both_sides() -> None:
    """Inner join: no fabricated null for an unmatched key."""
    left = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0, stat_var="dcid:X"),
            _row(reporter="dcid:GBR", year="2020", value=2.0, stat_var="dcid:X"),
        ]
    )
    right = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0, stat_var="dcid:Y"),
            _row(reporter="dcid:FRA", year="2020", value=30.0, stat_var="dcid:Y"),
        ]
    )

    result = run_join(left, right)

    assert result.left_dropped_key_count == 1  # GBR has no match on the right
    assert result.right_dropped_key_count == 1  # FRA has no match on the left
    assert len(result.matched_keys) == 1
    (matched,) = result.matched_keys.rows()
    assert dict(matched.key) == {"reporter": "dcid:USA"}
    assert matched.left_value == pytest.approx(1.0)
    assert matched.right_value == pytest.approx(10.0)
    assert all(row[3] is not None for row in result.frame.rows)


def test_unmatched_keys_on_each_side_are_reported_as_unmatched_key_exclusions() -> None:
    left = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0, stat_var="dcid:X"),
            _row(reporter="dcid:GBR", year="2020", value=2.0, stat_var="dcid:X"),
        ]
    )
    right = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0, stat_var="dcid:Y"),
            _row(reporter="dcid:FRA", year="2020", value=30.0, stat_var="dcid:Y"),
        ]
    )

    result = run_join(left, right)

    by_side = {record.side: record for record in result.exclusions.records}
    assert {record.reason for record in result.exclusions.records} == {"unmatched_key"}
    assert by_side["left"].entities["reporter"] == ("dcid:GBR",)
    assert by_side["right"].entities["reporter"] == ("dcid:FRA",)
    assert by_side["left"].row_count == result.left_dropped_key_count == 1
    assert by_side["right"].row_count == result.right_dropped_key_count == 1


def test_declared_policy_is_never_reported_silently() -> None:
    left = _frame([_row(reporter="dcid:USA", year="2020", stat_var="dcid:X")])
    right = _frame([_row(reporter="dcid:GBR", year="2020", stat_var="dcid:Y")])

    result = run_join(left, right)

    assert any("dropped" in warning for warning in result.warnings)


def test_output_frame_is_long_format_with_stat_var_distinguishing_sides() -> None:
    oda, gni = join_compatible_frame_pair()
    result = run_join(oda, gni)

    stat_var_idx = result.frame.columns.index("stat_var")
    distinct_stat_vars = {row[stat_var_idx] for row in result.frame.rows}
    assert distinct_stat_vars == {
        "dcid:OfficialDevelopmentAssistanceNet_Disbursement",
        "dcid:GrossNationalIncome",
    }
    assert len(result.frame.rows) == 2 * len(result.matched_keys)


def test_explicit_join_keys_are_used_instead_of_auto_detection() -> None:
    oda, gni = join_compatible_frame_pair()
    result = run_join(oda, gni, join_keys=("reporter",))
    assert result.join_keys == ("reporter",)


def test_unknown_explicit_join_key_refuses() -> None:
    oda, gni = join_compatible_frame_pair()
    with pytest.raises(JoinUnknownKeyError) as exc_info:
        run_join(oda, gni, join_keys=("donor",))
    assert exc_info.value.columns == ("donor",)


def test_time_period_as_an_explicit_join_key_refuses() -> None:
    """`time_period` is already matched by every join."""
    oda, gni = join_compatible_frame_pair()
    with pytest.raises(JoinUnknownKeyError):
        run_join(oda, gni, join_keys=("time_period",))


def test_stat_var_as_an_explicit_join_key_refuses() -> None:
    """A `stat_var` key would only match rows sharing one `StatVar`."""
    oda, gni = join_compatible_frame_pair()
    with pytest.raises(JoinUnknownKeyError):
        run_join(oda, gni, join_keys=("stat_var",))


def test_auto_detect_with_disjoint_role_columns_refuses() -> None:
    """Falling back to `time_period` alone would pair unrelated rows that merely share a year."""
    left = Frame.build(
        role_keys=["donor"],
        rows=[
            {
                "stat_var": "dcid:Disbursed",
                "donor": "dcid:USA",
                "time_period": "2020",
                "value": 1.0,
                "unit": None,
            }
        ],
    )
    right = Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": "dcid:Received",
                "recipient": "dcid:KEN",
                "time_period": "2020",
                "value": 2.0,
                "unit": None,
            }
        ],
    )
    with pytest.raises(JoinNoCommonKeyColumnsError) as exc_info:
        run_join(left, right)
    assert exc_info.value.left_columns == ("donor",)
    assert exc_info.value.right_columns == ("recipient",)


def test_auto_detect_with_neither_side_declaring_a_role_column_still_proceeds() -> None:
    """With no role column on either side there is nothing for a `time_period` match to narrow."""
    left = Frame.build(
        role_keys=[],
        rows=[{"stat_var": "dcid:X", "time_period": "2020", "value": 1.0, "unit": None}],
    )
    right = Frame.build(
        role_keys=[],
        rows=[{"stat_var": "dcid:Y", "time_period": "2020", "value": 2.0, "unit": None}],
    )
    result = run_join(left, right)
    assert result.join_keys == ()
    assert len(result.matched_keys) == 1


def test_auto_detect_with_only_one_side_declaring_a_role_column_still_proceeds() -> None:
    """One side with no role column has one row per period, so the match is unambiguous.
    `run_aggregate` with `group_by=()` makes that shape.
    """
    world_total = Frame.build(
        role_keys=[],
        rows=[
            {"stat_var": "dcid:WorldGNI", "time_period": "2021", "value": 100.0, "unit": None},
            {"stat_var": "dcid:WorldGNI", "time_period": "2022", "value": 110.0, "unit": None},
        ],
    )
    single_reporter = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:ODA",
                "reporter": "dcid:USA",
                "time_period": "2021",
                "value": 10.0,
                "unit": None,
            },
            {
                "stat_var": "dcid:ODA",
                "reporter": "dcid:USA",
                "time_period": "2022",
                "value": 12.0,
                "unit": None,
            },
        ],
    )
    result = run_join(world_total, single_reporter)
    assert result.join_keys == ()
    assert len(result.matched_keys) == 2


def _who_mortality(*, place: str = "dcid:country/KEN") -> Frame:
    return Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:WHO_MortalityUnder5",
                "observationAbout": place,
                "time_period": year,
                "value": value,
                "unit": None,
            }
            for year, value in (("2020", 41.0), ("2021", 39.5))
        ],
    )


def _crs_receipts(*, place: str = "dcid:country/KEN") -> Frame:
    return Frame.build(
        role_keys=["destination"],
        rows=[
            {
                "stat_var": "dcid:ODA_Health",
                "destination": place,
                "time_period": year,
                "value": value,
                "unit": None,
            }
            for year, value in (("2020", 120.0), ("2021", 130.0), ("2022", 140.0))
        ],
    )


def test_right_keys_pairs_a_left_column_with_a_differently_named_right_column() -> None:
    result = run_join(
        _who_mortality(),
        _crs_receipts(),
        join_keys=("observationAbout",),
        right_keys={"observationAbout": "destination"},
    )

    assert result.join_keys == ("observationAbout",)
    assert result.right_key_columns == ("destination",)
    assert [
        (dict(m.key), m.time_period, m.left_value, m.right_value)
        for m in result.matched_keys.rows()
    ] == [
        ({"observationAbout": "dcid:country/KEN"}, "2020", 41.0, 120.0),
        ({"observationAbout": "dcid:country/KEN"}, "2021", 39.5, 130.0),
    ]
    assert (result.left_dropped_key_count, result.right_dropped_key_count) == (0, 1)
    assert "destination" not in result.frame.columns
    assert "observationAbout" in result.frame.columns


def test_right_keys_with_different_places_matches_nothing_and_counts_both_sides() -> None:
    result = run_join(
        _who_mortality(),
        _crs_receipts(place="dcid:country/UGA"),
        join_keys=("observationAbout",),
        right_keys={"observationAbout": "destination"},
    )

    assert len(result.matched_keys) == 0
    assert (result.left_dropped_key_count, result.right_dropped_key_count) == (2, 3)


def test_right_keys_naming_a_column_the_right_frame_lacks_refuses() -> None:
    with pytest.raises(JoinUnknownKeyError) as exc_info:
        run_join(
            _who_mortality(),
            _crs_receipts(),
            join_keys=("observationAbout",),
            right_keys={"observationAbout": "origin"},
        )
    assert (exc_info.value.parameter, exc_info.value.columns) == ("right_keys", ("origin",))
    assert exc_info.value.available == ("destination",)


def test_right_keys_left_column_must_be_on_the_left_frame() -> None:
    with pytest.raises(JoinUnknownKeyError) as exc_info:
        run_join(
            _who_mortality(),
            _crs_receipts(),
            join_keys=("destination",),
            right_keys={"destination": "destination"},
        )
    assert (exc_info.value.parameter, exc_info.value.columns) == ("join_keys", ("destination",))
    assert exc_info.value.available == ("observationAbout",)


def test_right_keys_that_leaves_a_join_key_out_refuses() -> None:
    left = _frame([_row(recipient="dcid:KEN")], role_keys=["reporter", "recipient"])
    right = _frame(
        [_row(recipient="dcid:KEN", stat_var="dcid:Y")], role_keys=["reporter", "recipient"]
    )
    with pytest.raises(JoinRightKeysPartialError) as exc_info:
        run_join(
            left,
            right,
            join_keys=("reporter", "recipient"),
            right_keys={"recipient": "recipient"},
        )
    assert exc_info.value.columns == ("reporter",)


def _row_mapping_with_reversed_key_order(
    frame: Frame, row: tuple[object, ...]
) -> dict[str, object]:
    """`Frame.build` sorts rows, which absorbs row order but not one row mapping's key order."""
    pairs = [(key, value) for key, value in zip(frame.columns, row, strict=True) if key != "status"]
    return dict(reversed(pairs))


def _matched_key(matched) -> tuple[object, ...]:
    """`key` follows the order of `join_keys`."""
    return (frozenset(matched.key), matched.time_period, matched.left_value, matched.right_value)


def test_row_key_order_and_join_keys_order_perturbation_produce_an_equivalent_result() -> None:
    """`run_join` takes explicit `join_keys` as given (`calls.call_verb` canonicalises), so a fresh
    two-role pair is needed to permute them.
    """
    left_rows = [
        _row(reporter="dcid:USA", recipient="dcid:KEN", year="2020", value=10.0),
        _row(reporter="dcid:GBR", recipient="dcid:TZA", year="2020", value=5.0),
    ]
    right_rows = [
        _row(
            reporter="dcid:USA", recipient="dcid:KEN", year="2020", value=100.0, stat_var="dcid:Y"
        ),
        _row(reporter="dcid:GBR", recipient="dcid:TZA", year="2020", value=50.0, stat_var="dcid:Y"),
    ]
    left = _frame(left_rows, role_keys=["reporter", "recipient"])
    right = _frame(right_rows, role_keys=["reporter", "recipient"])
    original = run_join(left, right, join_keys=("reporter", "recipient"))

    reordered_left_rows = [_row_mapping_with_reversed_key_order(left, row) for row in left.rows]
    reordered_left = Frame.build(role_keys=["reporter", "recipient"], rows=reordered_left_rows)
    perturbed = run_join(reordered_left, right, join_keys=("recipient", "reporter"))

    assert perturbed.frame == original.frame
    assert {_matched_key(m) for m in perturbed.matched_keys.rows()} == {
        _matched_key(m) for m in original.matched_keys.rows()
    }


def test_output_over_max_output_rows_refuses_before_building_the_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each matched key emits a row per side. The refusal must arrive before the output frame is
    built.
    """
    oda, gni = join_compatible_frame_pair()
    output_rows = 2 * len(run_join(oda, gni).matched_keys)

    def build_output(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the output frame was built")

    monkeypatch.setattr("dfo_analysis_engine.verbs.join.frame_keeping_role_types", build_output)
    with pytest.raises(JoinResultTooLargeError) as refused:
        run_join(oda, gni, max_output_rows=output_rows - 1)
    assert (refused.value.row_count, refused.value.ceiling) == (output_rows, output_rows - 1)


def test_output_at_max_output_rows_is_admitted() -> None:
    oda, gni = join_compatible_frame_pair()
    output_rows = 2 * len(run_join(oda, gni).matched_keys)
    assert run_join(oda, gni, max_output_rows=output_rows).frame.num_rows == output_rows


def test_ambiguous_key_on_one_side_refuses() -> None:
    left = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0, stat_var="dcid:X"),
            _row(
                reporter="dcid:USA",
                year="2020",
                value=2.0,
                stat_var="dcid:X",
                measurementMethod="dcid:M2",
            ),
        ]
    )
    right = _frame([_row(reporter="dcid:USA", year="2020", stat_var="dcid:Y")])

    with pytest.raises(JoinAmbiguousKeyError) as exc_info:
        run_join(left, right)
    assert exc_info.value.side == "left"


_CURRENT = UnitRequest(currency="USD", prices="current")
_DEFLATED = UnitRequest(
    currency="USD", prices="constant", base_year=2024, deflation_basis="recipient"
)


_BY_DONOR = replace(_DEFLATED, deflation_basis="donor")


@pytest.mark.parametrize(
    ("units", "sha256"),
    [
        # The joined bytes of like columns are those every stored join of them has.
        pytest.param(
            ("CurrencyUSD", "CurrencyUSD"),
            "d00dfbcf7ac4a31353ab149bdbe0208633e5930acfdef16600c57d63d2755149",
            id="units",
        ),
        pytest.param(
            (None, None),
            "e5c9da836866f2431649d94cb8b313dc286459fd3eac53da15f1d6a2020e0d63",
            id="no-units",
        ),
        pytest.param(
            (_BY_DONOR, _DEFLATED),
            "8e1dd0a20e6abe05e7f936d03fc0dab80db7899576e3713562ced85bae958194",
            id="two-deflators",
        ),
        # A unit naming its deflator beside one that does not is stored in another layout.
        pytest.param((_DEFLATED, _CURRENT), None, id="deflator-left"),
        pytest.param((_CURRENT, _DEFLATED), None, id="deflator-right"),
        pytest.param((_DEFLATED, None), None, id="deflator-and-no-unit"),
    ],
)
def test_each_joined_row_keeps_the_unit_of_its_side(units, sha256) -> None:
    left, right = (
        _frame([_row(stat_var=f"dcid:{name}", unit=unit_cell_to_json(unit))])
        for name, unit in zip(("Left", "Right"), units, strict=True)
    )

    joined = run_join(left, right).frame

    cells = [dict(zip(joined.columns, row, strict=True)) for row in joined.rows]
    assert [(cell["stat_var"], cell["unit"]) for cell in cells] == [
        ("dcid:Left", units[0]),
        ("dcid:Right", units[1]),
    ]
    assert sha256 is None or frame_sha256(joined) == sha256


def test_heterogeneous_unit_frame_refuses() -> None:
    frame = multi_unit_frame()
    with pytest.raises(UnitHeterogeneousError):
        run_join(frame, frame)
