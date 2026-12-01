"""`evaluate` against the verbs called one at a time, and its rolling and refusal rules."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from dfo_frame_grammar import Frame, frame_sha256
from frame_fixtures import (
    join_compatible_frame_pair,
    multi_unit_frame,
    plain_single_unit_frame,
    time_series_with_gap_year_frame,
)
from pydantic import ValidationError

from dfo_analysis_engine import calls
from dfo_analysis_engine.calls import derive_frame_content_version
from dfo_analysis_engine.engine.aggregate import run_aggregate
from dfo_analysis_engine.engine.paired import run_paired_compare
from dfo_analysis_engine.engine.rank import run_rank
from dfo_analysis_engine.evaluate import Policy, RootFrame, evaluate, latest_period_of
from dfo_analysis_engine.execution_identity import current_execution_identity
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.identity import (
    canonicalize_op_spec,
    mint_toolkit_content_version,
    op_spec_hash_for,
)
from dfo_analysis_engine.op_spec import OpSpecAdapter, ParameterInvalid
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode

_ROOT = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
_OTHER_ROOT = FrameRef(spec_id="spec_" + "b" * 32, content_version="cv_" + "2" * 32)
_LATEST = {"anchor": "latest", "offset": 0, "rule": "half1"}


def _pair(ref: FrameRef) -> dict[str, str]:
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


def _node(verb: str, inputs: dict[str, Any], **parameters: Any) -> dict[str, Any]:
    """A derived node of `verb` over `inputs`, its op-spec in canonical form. The
    frame slots name placeholder pairs, which `evaluate` replaces."""
    slots = {slot: _pair(_ROOT) for slot in inputs}
    op_spec = OpSpecAdapter.validate_python({"verb": verb, **parameters, **slots})
    return {"op_spec": json.loads(canonicalize_op_spec(op_spec)), "inputs": inputs}


def _root(index: int) -> dict[str, int]:
    return {"root": index}


def _expected_ref(arguments: dict[str, Any], input_content_versions: list[str]) -> FrameRef:
    """The pair the verb called alone mints for `arguments`."""
    spec_id = op_spec_hash_for(OpSpecAdapter.validate_python(arguments))
    return FrameRef(
        spec_id=spec_id,
        content_version=mint_toolkit_content_version(
            op_spec_hash=spec_id,
            input_content_versions=input_content_versions,
            execution_identity=current_execution_identity(),
        ),
    )


def test_a_chain_gives_the_frames_and_ids_of_its_verbs_called_one_at_a_time() -> None:
    frame = plain_single_unit_frame()
    tree = _node(
        "rank",
        {
            "frame_ref": _node(
                "aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["reporter"]
            )
        },
        rank_by=["reporter"],
        aggregation="sum",
        ascending=False,
    )

    evaluation = evaluate(tree, {0: RootFrame(ref=_ROOT, frame=frame)})

    summed = run_aggregate(frame, group_by=["reporter"], aggregation="sum").frame
    summed_ref = _expected_ref(
        {
            "verb": "aggregate",
            "frame_ref": _pair(_ROOT),
            "aggregation": "sum",
            "group_by": ["reporter"],
        },
        [_ROOT.content_version],
    )
    ranked = run_rank(
        summed,
        rank_by=["reporter"],
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
    ).frame
    ranked_ref = _expected_ref(
        {
            "verb": "rank",
            "frame_ref": _pair(summed_ref),
            "rank_by": ["reporter"],
            "aggregation": "sum",
            "ascending": False,
        },
        [derive_frame_content_version(summed)],
    )
    assert evaluation.ref == ranked_ref
    assert frame_sha256(evaluation.frame) == frame_sha256(ranked)
    assert evaluation.tree["frame"] == _pair(ranked_ref)
    assert evaluation.tree["inputs"]["frame_ref"]["frame"] == _pair(summed_ref)
    assert evaluation.tree["inputs"]["frame_ref"]["inputs"]["frame_ref"] == {
        "frame": _pair(_ROOT),
        "root": 0,
    }
    assert evaluation.resolved_periods is None


def test_a_summary_states_the_verbs_counts_as_json() -> None:
    oda, gni = join_compatible_frame_pair()
    tree = _node("join", {"frame_ref": _root(0), "right_frame_ref": _root(1)})

    evaluation = evaluate(
        tree, {0: RootFrame(ref=_ROOT, frame=oda), 1: RootFrame(ref=_OTHER_ROOT, frame=gni)}
    )

    summary = json.loads(json.dumps(evaluation.summary))
    assert summary["verb"] == "join"
    assert summary["spec_id"] == evaluation.ref.spec_id
    assert summary["rows"] == evaluation.frame.num_rows
    assert summary["role_keys"] == ["reporter"]
    assert summary["dropped_key_count"] == 0
    assert summary["right_dropped_key_count"] == 0
    assert summary["time"] == {"kind": "observation"}
    # The analysis answer states the roots' sums beside the summary.
    assert "stat_vars_summed" not in summary
    assert "frame" not in summary["result"]
    assert summary["execution_identity"]["engine_version"] == "0.9.1"


def _reporter_years(cells: list[tuple[str, str, float]]) -> Frame:
    """A frame of `(reporter, year, value)` cells of one ODA variable."""
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:Oda",
                "reporter": reporter,
                "time_period": year,
                "value": value,
                "unit": "dcid:USDollar",
            }
            for reporter, year, value in cells
        ],
    )


def test_each_step_of_a_chain_names_the_series_it_dropped_for_a_data_gap() -> None:
    """The `quotient_of` below drops FRA, which its denominator lacks, and GBR's 2021
    denominator, which its numerator lacks; the top `growth` then drops GBR, which lacks its
    end year. Each step names its own drops by node."""
    aid = _reporter_years(
        [
            (reporter, year, 10.0)
            for reporter in ("dcid:USA", "dcid:GBR", "dcid:FRA")
            for year in ("2020", "2021")
            if (reporter, year) != ("dcid:GBR", "2021")
        ]
    )
    income = _reporter_years(
        [
            (reporter, year, 100.0)
            for reporter in ("dcid:USA", "dcid:GBR")
            for year in ("2020", "2021")
        ]
    )
    tree = _node(
        "growth",
        {
            "frame_ref": _node(
                "quotient_of",
                {"frame_ref": _root(0), "denominator_frame_ref": _root(1)},
                numerator_by=["reporter"],
                denominator_by={"reporter": "reporter"},
            )
        },
        window_start="2020",
        window_end="2021",
        entity_by=["reporter"],
        change="absolute",
    )

    evaluation = evaluate(
        tree, {0: RootFrame(ref=_ROOT, frame=aid), 1: RootFrame(ref=_OTHER_ROOT, frame=income)}
    )

    assert [(step.node, step.verb) for step in evaluation.steps] == [
        (0, "growth"),
        (1, "quotient_of"),
    ]
    growth, quotient = evaluation.steps
    assert [
        (dict(s.coordinates)["reporter"], s.reason, s.side, s.rows) for s in growth.dropped
    ] == [("dcid:GBR", "endpoint_missing", None, 1)]
    assert [(dict(s.coordinates), s.reason, s.side, s.rows) for s in quotient.dropped] == [
        ({"reporter": "dcid:FRA"}, "unmatched_key", "numerator", 2),
        ({"reporter": "dcid:GBR"}, "period_unmatched", "denominator", 1),
    ]
    assert "series" not in json.dumps(evaluation.summary)


def _flows(role: str, cells: list[tuple[str, str, str, float]]) -> Frame:
    """A frame of `(member, origin, year, value)` cells, its members under `role`."""
    return Frame.build(
        role_keys=[role, "origin"],
        rows=[
            {
                "stat_var": f"dcid:Flow_{role}",
                role: member,
                "origin": origin,
                "time_period": year,
                "value": value,
                "unit": "dcid:USDollar",
            }
            for member, origin, year, value in cells
        ],
    )


def test_a_paired_compare_over_a_derived_side_gives_data_minus_other_per_member() -> None:
    """compare's `data` (its right side) is an aggregate of CRS flows by
    recipient, paired with net ODA by country through `on`."""
    crs = _flows(
        "destination",
        [
            ("country/KEN", "country/DEU", "2022", 200.0),
            ("country/KEN", "country/FRA", "2022", 100.0),
            ("country/GHA", "country/DEU", "2022", 90.0),
        ],
    )
    wdi = Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:NetOda",
                "observationAbout": place,
                "time_period": "2022",
                "value": value,
                "unit": "dcid:USDollar",
            }
            for place, value in (
                ("country/KEN", 280.0),
                ("country/NGA", 50.0),
                ("country/SOM", 7.0),
            )
        ],
    )
    on = {"destination": "observationAbout"}
    tree = _node(
        "compare",
        {
            "frame_ref": _root(1),
            "right_frame_ref": _node(
                "aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["destination"]
            ),
        },
        on=on,
    )

    evaluation = evaluate(
        tree, {0: RootFrame(ref=_ROOT, frame=crs), 1: RootFrame(ref=_OTHER_ROOT, frame=wdi)}
    )

    summed = run_aggregate(crs, group_by=["destination"], aggregation="sum").frame
    summed_ref = _expected_ref(
        {
            "verb": "aggregate",
            "frame_ref": _pair(_ROOT),
            "aggregation": "sum",
            "group_by": ["destination"],
        },
        [_ROOT.content_version],
    )
    expected_ref = _expected_ref(
        {
            "verb": "compare",
            "frame_ref": _pair(_OTHER_ROOT),
            "right_frame_ref": _pair(summed_ref),
            "on": on,
        },
        [_OTHER_ROOT.content_version, derive_frame_content_version(summed)],
    )
    expected = run_paired_compare(
        wdi,
        summed,
        stat_var=f"dcid:{expected_ref.spec_id}",
        on=on,
        left_entity={},
        right_entity={},
    )
    assert evaluation.ref == expected_ref
    assert frame_sha256(evaluation.frame) == frame_sha256(expected.frame)
    columns = evaluation.frame.table.to_pydict()
    assert (columns["destination"], columns["value"]) == (["country/KEN"], [20.0])
    summary = json.loads(json.dumps(evaluation.summary))
    assert summary["sides"] == {"data": "right", "other": "left"}
    assert summary["parameters"]["on"] == on
    assert summary["role_keys"] == ["destination"]
    assert (summary["dropped_key_count"], summary["right_dropped_key_count"]) == (2, 1)
    assert summary["result"]["right_unmatched_keys"] == [[["destination", "country/GHA"]]]


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_a_step_that_cannot_be_built_leaves_the_result_and_omits_the_step(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    tree = _node("aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["reporter"])
    roots = {0: RootFrame(ref=_ROOT, frame=plain_single_unit_frame())}
    built = evaluate(tree, roots)

    def unbuildable(*_args: object, **_kwargs: object) -> None:
        raise error("no step")

    monkeypatch.setattr(calls, "call_step", unbuildable)
    evaluation = evaluate(tree, roots)

    assert evaluation.ref == built.ref
    assert [step.step for step in evaluation.steps] == [None]


def _rolling_growth(spec_id: str, *, window_start: str, window_end: str) -> dict[str, Any]:
    return _node(
        "growth",
        {"frame_ref": _root(0 if spec_id == _ROOT.spec_id else 1)},
        window_start=window_start,
        window_end=window_end,
        entity_by=["reporter"],
        rolling={
            "window_start": {**_LATEST, "offset": -2},
            "window_end": _LATEST,
            "population": [{"spec_id": spec_id, "bindings": {}}],
        },
    )


_SERIES = {0: RootFrame(ref=_ROOT, frame=time_series_with_gap_year_frame())}


def test_a_rolling_tree_counts_from_the_latest_period_of_its_roots() -> None:
    evaluation = evaluate(
        _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024"), _SERIES
    )

    assert evaluation.resolved_periods is not None
    assert evaluation.resolved_periods.as_json() == {
        "period": "2024",
        "rule": "half1",
        "left_out": [],
    }
    assert evaluation.summary["parameters"]["window_start"] == "2022"


def test_latest_period_of_is_the_period_evaluate_counts_from_without_a_tree_of_literals() -> None:
    """The runner fills literals left `None` from it, so it reads populations alone."""
    tree = _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024")
    unfilled = _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024")
    unfilled["op_spec"]["parameters"].update(window_start=None, window_end=None)

    anchor = latest_period_of(unfilled, _SERIES)

    assert anchor == evaluate(tree, _SERIES).resolved_periods
    del tree["op_spec"]["parameters"]["rolling"]
    assert latest_period_of(tree, {}) is None


def _rolling_filter() -> dict[str, Any]:
    threshold = {
        "kind": "ordered_threshold",
        "column": "time_period",
        "op": "gte",
        "value": "2024",
        "rolling": _LATEST,
    }
    return _node(
        "filter",
        {"frame_ref": _root(0)},
        predicates=[threshold],
        rolling={"population": [{"spec_id": _ROOT.spec_id, "bindings": {}}]},
    )


def _naming_an_unstated_parameter() -> dict[str, Any]:
    tree = _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024")
    tree["op_spec"]["parameters"]["rolling"]["window_middle"] = _LATEST
    return tree


def _a_threshold_without_its_op() -> dict[str, Any]:
    tree = _rolling_filter()
    del tree["op_spec"]["parameters"]["predicates"][0]["op"]
    return tree


@pytest.mark.parametrize("latest", [False, True], ids=["exact", "latest"])
@pytest.mark.parametrize(
    ("tree", "at"),
    [
        pytest.param(_naming_an_unstated_parameter, "rolling.window_middle", id="unstated-key"),
        pytest.param(_a_threshold_without_its_op, "predicates.0", id="threshold-without-op"),
    ],
)
def test_a_rolling_place_the_op_spec_does_not_hold_is_refused_there(
    tree: Callable[[], dict[str, Any]], at: str, latest: bool
) -> None:
    """`latest` fills only a literal the verb's op-spec declares."""
    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree(), _SERIES, policy=Policy(latest=latest))

    assert refused.value.code is RefusalCode.OP_SPEC_INVALID
    assert isinstance(refused.value.__cause__, ParameterInvalid)
    assert refused.value.__cause__.at == at


def test_a_left_out_literal_whose_offset_cannot_shift_is_unshiftable_under_latest() -> None:
    """Two years before a latest year of 0001 is off the calendar, so a bound there has no
    literal to fill."""
    frame = _reporter_years([("dcid:USA", "0001", 1.0)])
    tree = _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024")
    del tree["op_spec"]["parameters"]["window_start"]

    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, {0: RootFrame(ref=_ROOT, frame=frame)}, policy=Policy(latest=True))

    assert refused.value.code is RefusalCode.ROLLING_ANCHOR_UNRESOLVED
    assert refused.value.refusal.fix["detail"] == "literal_unshiftable"


def test_latest_fills_a_rolling_rank_window_the_op_spec_leaves_out() -> None:
    def rank(**window: str) -> dict[str, Any]:
        return _node(
            "rank",
            {"frame_ref": _root(0)},
            rank_by=["reporter"],
            aggregation="sum",
            ascending=False,
            rolling={
                "window_start": _LATEST,
                "window_end": _LATEST,
                "population": [{"spec_id": _ROOT.spec_id, "bindings": {}}],
            },
            **window,
        )

    exact = evaluate(rank(window_start="2024", window_end="2024"), _SERIES)
    left_out = rank(window_start="2024", window_end="2024")
    for bound in ("window_start", "window_end"):
        del left_out["op_spec"]["parameters"][bound]

    filled = evaluate(left_out, _SERIES, policy=Policy(latest=True))

    assert filled.tree["op_spec"] == exact.tree["op_spec"]
    with pytest.raises(AnalysisRefused) as refused:
        evaluate(left_out, _SERIES)
    assert refused.value.code is RefusalCode.OP_SPEC_INVALID


def test_an_exact_rolling_literal_off_the_latest_period_is_refused() -> None:
    tree = _rolling_growth(_ROOT.spec_id, window_start="2021", window_end="2023")

    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, _SERIES)

    assert refused.value.code is RefusalCode.ROLLING_ANCHOR_UNRESOLVED
    assert refused.value.refusal.fix["detail"] == "literal_differs"


def test_latest_rewrites_each_rolling_literal_to_the_latest_period() -> None:
    tree = _rolling_growth(_ROOT.spec_id, window_start="2021", window_end="2023")

    rewritten = evaluate(tree, _SERIES, policy=Policy(latest=True))
    exact = evaluate(
        _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024"), _SERIES
    )

    assert rewritten.ref == exact.ref
    assert rewritten.tree["op_spec"] == exact.tree["op_spec"]


def test_rolling_branches_over_different_populations_are_refused_in_the_same_year() -> None:
    series = time_series_with_gap_year_frame()
    tree = _node(
        "join",
        {
            "frame_ref": _rolling_growth(_ROOT.spec_id, window_start="2022", window_end="2024"),
            "right_frame_ref": _rolling_growth(
                _OTHER_ROOT.spec_id, window_start="2022", window_end="2024"
            ),
        },
    )
    roots = {0: RootFrame(ref=_ROOT, frame=series), 1: RootFrame(ref=_OTHER_ROOT, frame=series)}

    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, roots)

    assert refused.value.code is RefusalCode.ROLLING_POPULATIONS_DIFFER


@pytest.mark.parametrize(
    ("tree", "frame", "code"),
    [
        pytest.param(
            _node("aggregate", {"frame_ref": _root(0)}, aggregation="sum"),
            multi_unit_frame(),
            RefusalCode.UNIT_HETEROGENEOUS,
            id="engine-exception",
        ),
        pytest.param(
            _node(
                "rank",
                {
                    "frame_ref": _node(
                        "rank",
                        {"frame_ref": _root(0)},
                        rank_by=["reporter"],
                        per_period=True,
                        ascending=False,
                    )
                },
                rank_by=["reporter"],
                ascending=False,
            ),
            plain_single_unit_frame(),
            RefusalCode.DERIVED_INPUT_ORDINAL,
            id="rank-over-rank-positions",
        ),
        pytest.param(
            _node(
                "quotient_of",
                {
                    "frame_ref": _node("share_of", {"frame_ref": _root(0)}),
                    "denominator_frame_ref": _root(0),
                },
            ),
            plain_single_unit_frame(),
            RefusalCode.QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED,
            id="quotient-over-a-share",
        ),
        pytest.param(
            # The op-spec names a right side the node gives no input for, so no
            # frame stands in for it.
            _node(
                "compare",
                {"frame_ref": _root(0)},
                right_frame_ref=_pair(_OTHER_ROOT),
                left_entity={"reporter": "dcid:USA"},
                right_entity={"reporter": "dcid:FRA"},
            ),
            plain_single_unit_frame(),
            RefusalCode.OP_SPEC_INVALID,
            id="named-slot-without-input",
        ),
    ],
)
def test_a_refused_node_refuses_the_tree(
    tree: dict[str, Any], frame: Frame, code: RefusalCode
) -> None:
    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, {0: RootFrame(ref=_ROOT, frame=frame)})

    assert refused.value.code is code


def _breakdown_frame() -> Frame:
    """Two recipients over 2020 to 2023, each year one of four purposes.
    Every (recipient, year) holds a row, and a quarter of the (recipient, purpose,
    year) cells do."""
    return Frame.build(
        role_keys=["recipient", "stat_var_crsPurpose"],
        rows=[
            {
                "stat_var": "dcid:X",
                "recipient": recipient,
                "stat_var_crsPurpose": f"P{offset}",
                "time_period": str(2020 + offset),
                "value": 1.0,
            }
            for recipient in ("dcid:R1", "dcid:R2")
            for offset in range(4)
        ],
    )


_BREAKDOWN_STEPS = {
    "aggregate": {
        "aggregation": "sum",
        "group_by": ["recipient", "stat_var_crsPurpose", "time_period"],
    },
    "rank": {
        "rank_by": ["stat_var_crsPurpose"],
        "partition_by": ["recipient"],
        "aggregation": "sum",
        "ascending": False,
    },
}


@pytest.mark.parametrize("verb", sorted(_BREAKDOWN_STEPS))
def test_a_sparse_breakdown_refuses_coverage_and_names_the_flag(verb: str) -> None:
    tree = _node(verb, {"frame_ref": _root(0)}, **_BREAKDOWN_STEPS[verb])

    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, {0: RootFrame(ref=_ROOT, frame=_breakdown_frame())})

    assert refused.value.code is RefusalCode.COVERAGE_INSUFFICIENT
    assert refused.value.refusal.fix["realised_coverage_fraction"] == 0.25
    assert refused.value.refusal.fix["breakdown_columns"] == ["stat_var_crsPurpose"]
    assert refused.value.refusal.fix["allow_sparse_breakdowns"] is True


@pytest.mark.parametrize("verb", sorted(_BREAKDOWN_STEPS))
def test_allow_sparse_breakdowns_leaves_the_breakdown_out_of_the_coverage_grid(verb: str) -> None:
    tree = _node(
        verb, {"frame_ref": _root(0)}, **_BREAKDOWN_STEPS[verb], allow_sparse_breakdowns=True
    )

    evaluation = evaluate(tree, {0: RootFrame(ref=_ROOT, frame=_breakdown_frame())})

    assert evaluation.frame.num_rows == 8


def test_a_short_grid_without_a_breakdown_names_no_flag() -> None:
    tree = _node(
        "aggregate",
        {"frame_ref": _root(0)},
        aggregation="sum",
        group_by=["recipient", "time_period"],
    )
    frame = Frame.build(
        role_keys=["recipient"],
        rows=[
            {"stat_var": "dcid:X", "recipient": recipient, "time_period": year, "value": 1.0}
            for recipient, year in (("dcid:R1", "2020"), ("dcid:R2", "2021"), ("dcid:R3", "2022"))
        ],
    )

    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, {0: RootFrame(ref=_ROOT, frame=frame)})

    assert refused.value.code is RefusalCode.COVERAGE_INSUFFICIENT
    assert "allow_sparse_breakdowns" not in refused.value.refusal.fix


@pytest.mark.parametrize(
    ("values", "rows", "unmatched"),
    [
        pytest.param(
            ["12220"],
            0,
            [
                {
                    "column": "stat_var_crsPurpose",
                    "values": ["12220"],
                    "labels": ["P0", "P1", "P2", "P3"],
                    "labels_truncated": False,
                }
            ],
            id="a-code-answers-empty-and-names-the-labels",
        ),
        pytest.param(["P1", "12220"], 2, None, id="a-held-label-keeps-its-rows"),
    ],
)
def test_a_filter_on_a_breakdown_column_matching_no_row_names_its_labels(
    values: list[str], rows: int, unmatched: list[dict[str, object]] | None
) -> None:
    """A value no row holds answers the empty result any filter gives, so the answer turns on
    the data alone as the execution identity does, with the column's labels beside it."""
    predicate = {"kind": "category_match", "column": "stat_var_crsPurpose", "values": values}
    tree = _node("filter", {"frame_ref": _root(0)}, predicates=[predicate])
    inputs = {0: RootFrame(ref=_ROOT, frame=_breakdown_frame())}

    evaluation = evaluate(tree, inputs)

    assert evaluation.frame.num_rows == rows
    assert evaluation.summary["result"].get("unmatched_breakdown_values") == unmatched


def test_allow_sparse_breakdowns_publishes_the_groups_and_periods_the_data_holds() -> None:
    """The relaxed grid decides the coverage floor alone: the aggregate's step counts the eight
    (recipient, purpose) groups it wrote, and each ranked purpose holds the one year it has."""
    frame = _breakdown_frame()
    aggregate = _node(
        "aggregate",
        {"frame_ref": _root(0)},
        aggregation="sum",
        group_by=["recipient", "stat_var_crsPurpose"],
        allow_sparse_breakdowns=True,
    )
    rank = _node(
        "rank", {"frame_ref": _root(0)}, **_BREAKDOWN_STEPS["rank"], allow_sparse_breakdowns=True
    )

    (aggregated,) = evaluate(aggregate, {0: RootFrame(ref=_ROOT, frame=frame)}).steps
    (ranked,) = evaluate(rank, {0: RootFrame(ref=_ROOT, frame=frame)}).steps

    assert aggregated.step is not None and ranked.step is not None
    assert aggregated.step.kept["groups"] == 8
    assert {(entry.periods, entry.of) for entry in ranked.step.entity_coverage} == {(1, 4)}


@pytest.mark.parametrize(
    "node",
    [
        pytest.param(
            lambda: _node(
                "growth",
                {"frame_ref": _root(0)},
                window_start={"anchor": "latest", "offset": -1},
                window_end="2021",
                entity_by=["reporter"],
            ),
            id="window-bound",
        ),
        pytest.param(
            lambda: _node(
                "filter",
                {"frame_ref": _root(0)},
                predicates=[
                    {
                        "kind": "ordered_threshold",
                        "column": "time_period",
                        "op": "gte",
                        "value": {"anchor": "latest", "offset": 0},
                    }
                ],
            ),
            id="threshold",
        ),
        pytest.param(
            lambda: _node(
                "filter",
                {"frame_ref": _root(0)},
                predicates=[
                    {
                        "kind": "ordered_threshold",
                        "column": "time_period",
                        "op": "gte",
                        "value": {"anchor": "latest", "offset": 0},
                    }
                ],
                rolling={"population": [{"spec_id": _ROOT.spec_id, "bindings": {}}]},
            ),
            id="threshold-beside-a-filter-overlay",
        ),
    ],
)
def test_an_op_spec_holding_a_relative_year_no_latest_period_filled_is_refused(
    node: Callable[[], dict[str, Any]],
) -> None:
    """A relative year is the request's form, and the door fills it before an op-spec
    computes: the engine computes on literal years alone."""
    frame = _reporter_years([("dcid:USA", year, 1.0) for year in ("2020", "2021")])

    with pytest.raises(AnalysisRefused) as raised:
        evaluate(node(), {0: RootFrame(ref=_ROOT, frame=frame)})

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID


def test_a_model_level_error_takes_the_parameters_location_alone() -> None:
    predicate = {
        "kind": "ordered_threshold",
        "column": "value",
        "op": "gte",
        "value": {"anchor": "latest", "offset": 0},
    }
    parameters = {"predicates": [predicate]}

    with pytest.raises(AnalysisRefused) as raised:
        calls.lift_relative_years(parameters)

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID
    invalid = raised.value.__cause__
    assert isinstance(invalid, ParameterInvalid) and invalid.at == "predicates.0"
    assert isinstance(invalid.error, ValidationError)
    assert [error["loc"] for error in invalid.error.errors()] == [()]
