"""`evaluate` against the verbs called one at a time, and its rolling and refusal rules."""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow, frame_sha256
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN
from frame_fixtures import (
    join_compatible_frame_pair,
    multi_unit_frame,
    plain_single_unit_frame,
    time_series_with_gap_year_frame,
)

from dfo_analysis_engine import calls
from dfo_analysis_engine.calls import derive_frame_content_version
from dfo_analysis_engine.engine.aggregate import run_aggregate
from dfo_analysis_engine.engine.columnar import reporter_sets
from dfo_analysis_engine.engine.paired import run_paired_compare
from dfo_analysis_engine.engine.rank import run_rank
from dfo_analysis_engine.evaluate import (
    Policy,
    RootFrame,
    carried_through,
    evaluate,
    latest_period_of,
)
from dfo_analysis_engine.execution_identity import ENGINE_VERSION, current_execution_identity
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.identity import (
    canonicalize_op_spec,
    mint_toolkit_content_version,
    op_spec_hash_for,
)
from dfo_analysis_engine.op_spec import OpSpecAdapter
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode

_ROOT = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
_OTHER_ROOT = FrameRef(spec_id="spec_" + "b" * 32, content_version="cv_" + "2" * 32)
_THIRD_ROOT = FrameRef(spec_id="spec_" + "c" * 32, content_version="cv_" + "3" * 32)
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
    """The pair the verb called alone over roots mints for `arguments`, under the identity of
    its own verb."""
    spec_id = op_spec_hash_for(OpSpecAdapter.validate_python(arguments))
    return FrameRef(
        spec_id=spec_id,
        content_version=mint_toolkit_content_version(
            op_spec_hash=spec_id,
            input_content_versions=input_content_versions,
            execution_identity=current_execution_identity(verbs=[arguments["verb"]]),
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


def test_only_the_top_node_builds_a_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """A nested node's summary reaches no caller, so only the top call bounds its result."""
    built: list[str] = []
    bounded_summary = calls.bounded_summary

    def counted(header: dict[str, Any], result: object, **kwargs: Any) -> dict[str, Any]:
        built.append(header["verb"])
        return bounded_summary(header, result, **kwargs)

    monkeypatch.setattr(calls, "bounded_summary", counted)
    tree = _node(
        "rank",
        {
            "frame_ref": _node(
                "aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["reporter"]
            )
        },
        rank_by=["reporter"],
        aggregation="sum",
    )

    evaluation = evaluate(tree, {0: RootFrame(ref=_ROOT, frame=plain_single_unit_frame())})

    assert built == ["rank"]
    assert evaluation.summary["verb"] == "rank"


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
    assert "frame" not in summary["bounded"]
    assert summary["execution_identity"]["engine_version"] == ENGINE_VERSION


def _reporter_years(cells: list[tuple[str, str, float]], *, stat_var: str = "dcid:Oda") -> Frame:
    """A frame of `(reporter, year, value)` cells of one variable, ODA by default."""
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": stat_var,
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


_NORTH, _SOUTH = "provenance/LedgerNorth", "provenance/LedgerSouth"
_EAST = "provenance/LedgerEast"


def _overlap_frame() -> Frame:
    """USA's rows, reported by North, and GBR's, by South, in 2020 and 2021."""
    table = _reporter_years(
        [
            (reporter, year, value)
            for reporter, value in (("dcid:USA", 100.0), ("dcid:GBR", 80.0))
            for year in ("2020", "2021")
        ]
    ).table
    members = [
        _NORTH if reporter == "dcid:USA" else _SOUTH for reporter in table["reporter"].to_pylist()
    ]
    return build_frame_from_arrow(
        table.drop_columns(["status"]).append_column(
            REPORTING_ORGANISATION_COLUMN, pa.array(members, type=pa.string())
        ),
        role_keys=["reporter"],
    )


@pytest.mark.parametrize(
    ("overlapping", "summed"),
    [
        (frozenset({_NORTH, _SOUTH}), 2),
        (frozenset({_NORTH, _SOUTH, _EAST}), 2),
        (frozenset({_NORTH}), 0),
        (frozenset(), 0),
    ],
    ids=["overlapping members", "plus one reporter", "one member", "no overlap policy"],
)
def test_an_inner_sum_over_overlapping_members_keeps_its_count_on_its_step(
    overlapping: frozenset[str], summed: int
) -> None:
    """The inner `aggregate` adds USA's rows, North's, to GBR's, South's, in each year; the
    top `growth` adds nothing. Each step keeps its own count. The count grows with the policy:
    a policy naming one more reporter, whose rows the frame lacks, counts what the smaller
    policy counts, which the Datasets read of a stored run warning relies on
    (`datasets_api.derived.frame_warnings`)."""
    frame = _overlap_frame()
    tree = _node(
        "growth",
        {
            "frame_ref": _node(
                "aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["time_period"]
            )
        },
        window_start="2020",
        window_end="2021",
        entity_by=[],
        change="absolute",
    )

    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=frame)},
        policy=Policy(overlapping_reporters=overlapping),
    )

    assert [(step.verb, step.reporters_summed) for step in evaluation.steps] == [
        ("growth", 0),
        ("aggregate", summed),
    ]
    assert "reporters_summed" not in json.dumps(evaluation.summary)


def _three_reporter_frame() -> Frame:
    """USA's 2020 row reported by North and its 2021 row by East, and GBR's rows by South."""
    cells = [
        ("dcid:USA", "2020", 100.0, _NORTH),
        ("dcid:USA", "2021", 50.0, _EAST),
        ("dcid:GBR", "2020", 80.0, _SOUTH),
        ("dcid:GBR", "2021", 20.0, _SOUTH),
    ]
    table = _reporter_years([(reporter, year, value) for reporter, year, value, _ in cells]).table
    members = {(reporter, year): member for reporter, year, _, member in cells}
    column = [
        members[(reporter, year)]
        for reporter, year in zip(
            table["reporter"].to_pylist(), table["time_period"].to_pylist(), strict=True
        )
    ]
    return build_frame_from_arrow(
        table.drop_columns(["status"]).append_column(
            REPORTING_ORGANISATION_COLUMN, pa.array(column, type=pa.string())
        ),
        role_keys=["reporter"],
    )


_TOTAL = _node("aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=[])


_SUBTOTALS = _node(
    "aggregate",
    {
        "frame_ref": _node(
            "aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["reporter"]
        )
    },
    aggregation="sum",
    group_by=[],
)


@pytest.mark.parametrize("tree", [_TOTAL, _SUBTOTALS], ids=["one sum", "a sum of subtotals"])
@pytest.mark.parametrize(
    "policy",
    [frozenset({_NORTH, _SOUTH}), frozenset({_NORTH, _SOUTH, _EAST})],
    ids=["east outside the policy", "east inside the policy"],
)
def test_a_total_counts_the_overlapping_reporters_its_subtotals_add(
    tree: dict[str, Any], policy: frozenset[str]
) -> None:
    """USA's subtotal adds North to East and the total then adds GBR's, South's: the total
    adds every reporter of the policy whether it sums the rows at once or the subtotals, and
    names them as one set. The subtotal itself shows no member, since it adds two."""
    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=_three_reporter_frame())},
        policy=Policy(overlapping_reporters=policy),
    )

    top = evaluation.steps[0]
    assert evaluation.frame.table.column("value").to_pylist() == [250.0]
    assert evaluation.frame.table.column(REPORTING_ORGANISATION_COLUMN).to_pylist() == [None]
    assert (top.reporters_summed, reporter_sets(top.summed_reporters)) == (len(policy), {policy})


# USA's rows over GBR's, year by year: 2020 reads North and South, 2021 East and South.
_RATIO = _node(
    "share_of",
    {"frame_ref": _root(0)},
    numerator_entity={"reporter": "dcid:USA"},
    denominator_entity={"reporter": "dcid:GBR"},
)


# USA's rows less GBR's, year by year, the compared value USA's.
_DIFFERENCE = _node(
    "compare",
    {"frame_ref": _root(0)},
    left_entity={"reporter": "dcid:USA"},
    right_entity={"reporter": "dcid:GBR"},
)


@pytest.mark.parametrize(
    ("tree", "policy", "summed"),
    [
        pytest.param(
            _node(
                "aggregate",
                {
                    "frame_ref": _node(
                        "aggregate",
                        {"frame_ref": _root(0)},
                        aggregation="mean",
                        group_by=["reporter"],
                    )
                },
                aggregation="sum",
                group_by=["reporter"],
            ),
            frozenset({_NORTH, _EAST}),
            set(),
            id="one mean a group",
        ),
        pytest.param(
            _node("aggregate", {"frame_ref": _RATIO}, aggregation="sum", group_by=["time_period"]),
            frozenset({_NORTH, _SOUTH}),
            set(),
            id="one ratio a group",
        ),
        pytest.param(
            _node("aggregate", {"frame_ref": _RATIO}, aggregation="sum", group_by=[]),
            frozenset({_NORTH, _SOUTH}),
            set(),
            id="two ratios, one numerator in the policy",
        ),
        pytest.param(
            _node("aggregate", {"frame_ref": _RATIO}, aggregation="sum", group_by=[]),
            frozenset({_NORTH, _EAST}),
            {frozenset({_NORTH, _EAST})},
            id="two ratios, both numerators in the policy",
        ),
        pytest.param(
            _node("aggregate", {"frame_ref": _DIFFERENCE}, aggregation="sum", group_by=[]),
            frozenset({_NORTH, _SOUTH}),
            set(),
            id="two differences, one compared value in the policy",
        ),
        pytest.param(
            _node("aggregate", {"frame_ref": _DIFFERENCE}, aggregation="sum", group_by=[]),
            frozenset({_NORTH, _EAST}),
            {frozenset({_NORTH, _EAST})},
            id="two differences, both compared values in the policy",
        ),
    ],
)
def test_a_sum_counts_the_reporters_of_the_rows_it_adds_together(
    tree: dict[str, Any], policy: frozenset[str], summed: set[frozenset[str]]
) -> None:
    """A sum adding one row to a group adds no accounts, whatever the reporters that row read:
    USA's mean reads North and East, and a 2020 ratio reads North and South. A ratio or a
    difference carries the reporters of the figure it states, USA's, North's in 2020 and
    East's in 2021, and GBR's South only divides or is subtracted: summing the two years adds
    North to East."""
    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=_three_reporter_frame())},
        policy=Policy(overlapping_reporters=policy),
    )

    assert [
        (step.verb, step.reporters_summed, reporter_sets(step.summed_reporters))
        for step in evaluation.steps
    ] == [("aggregate", 2 if summed else 0, summed), (evaluation.steps[1].verb, 0, set())]


_ALL_THREE = frozenset({_NORTH, _SOUTH, _EAST})


@pytest.mark.parametrize(
    ("tree", "policy", "framed"),
    [
        pytest.param(
            _node(
                "filter",
                {"frame_ref": _root(0)},
                predicates=[
                    {"kind": "category_match", "column": "reporter", "values": ["dcid:GBR"]}
                ],
            ),
            _ALL_THREE,
            {_SOUTH},
            id="a filter keeping one reporter's rows",
        ),
        pytest.param(_DIFFERENCE, _ALL_THREE, _ALL_THREE, id="a difference reads both sides"),
        pytest.param(_DIFFERENCE, frozenset({_NORTH}), {_NORTH}, id="only the policy's members"),
        pytest.param(_TOTAL, _ALL_THREE, _ALL_THREE, id="a total holding no member reads its rows"),
    ],
)
def test_a_step_names_the_overlapping_reporters_its_rows_set_side_by_side(
    tree: dict[str, Any], policy: frozenset[str], framed: set[str]
) -> None:
    """A step's rows name the reporters they show and read; a difference states USA's figure
    against GBR's, so it reads South beside North and East though its rows name USA's."""
    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=_three_reporter_frame())},
        policy=Policy(overlapping_reporters=policy),
    )

    assert evaluation.steps[0].framed_reporters == framed


def _unmatched_reporter_frame() -> Frame:
    """USA's 2020 row reported by North and its 2021 row by East, and GBR's 2020 row by South
    alone, so a verb matching USA's rows to GBR's year by year reads no East row."""
    cells = [
        ("dcid:USA", "2020", 100.0, _NORTH),
        ("dcid:USA", "2021", 50.0, _EAST),
        ("dcid:GBR", "2020", 80.0, _SOUTH),
    ]
    table = _reporter_years([(reporter, year, value) for reporter, year, value, _ in cells]).table
    members = {(reporter, year): member for reporter, year, _, member in cells}
    column = [
        members[(reporter, year)]
        for reporter, year in zip(
            table["reporter"].to_pylist(), table["time_period"].to_pylist(), strict=True
        )
    ]
    return build_frame_from_arrow(
        table.drop_columns(["status"]).append_column(
            REPORTING_ORGANISATION_COLUMN, pa.array(column, type=pa.string())
        ),
        role_keys=["reporter"],
    )


_TWO_SIDED = [
    pytest.param(_DIFFERENCE, id="compare"),
    pytest.param(
        _node(
            "sum_of",
            {"frame_ref": _root(0)},
            left_entity={"reporter": "dcid:USA"},
            right_entity={"reporter": "dcid:GBR"},
        ),
        id="sum_of",
    ),
    pytest.param(_RATIO, id="share_of"),
    pytest.param(
        _node(
            "quotient_of",
            {"frame_ref": _root(0)},
            numerator_entity={"reporter": "dcid:USA"},
            denominator_entity={"reporter": "dcid:GBR"},
        ),
        id="quotient_of",
    ),
]


@pytest.mark.parametrize("tree", _TWO_SIDED)
def test_a_two_sided_step_counts_only_the_reporters_of_the_rows_it_matches(
    tree: dict[str, Any],
) -> None:
    """The verb matches USA's 2020 row to GBR's and returns that year alone. East's only row
    is USA's 2021 one, which matches nothing, so the step counts North and South."""
    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=_unmatched_reporter_frame())},
        policy=Policy(overlapping_reporters=_ALL_THREE),
    )

    assert evaluation.frame.table.column("time_period").to_pylist() == ["2020"]
    assert evaluation.steps[0].framed_reporters == {_NORTH, _SOUTH}


@pytest.mark.parametrize("tree", _TWO_SIDED)
def test_a_filter_keeping_a_two_sided_row_counts_both_sides_behind_it(
    tree: dict[str, Any],
) -> None:
    """A filter over the matched 2020 row keeps it, and the row still sets North's figure
    beside South's, though the reporter column it shows names one of them or neither."""
    evaluation = evaluate(
        _node(
            "filter",
            {"frame_ref": tree},
            predicates=[{"kind": "category_match", "column": "time_period", "values": ["2020"]}],
        ),
        {0: RootFrame(ref=_ROOT, frame=_unmatched_reporter_frame())},
        policy=Policy(overlapping_reporters=_ALL_THREE),
    )

    assert evaluation.frame.table.column("time_period").to_pylist() == ["2020"]
    assert [step.framed_reporters for step in evaluation.steps] == [{_NORTH, _SOUTH}] * 2


@pytest.mark.parametrize(
    ("member", "kept"),
    [(_SOUTH, [("dcid:GBR", _SOUTH)]), (_NORTH, []), (_EAST, [])],
    ids=["one reporter", "one of two", "the other of two"],
)
def test_a_filter_on_the_member_reads_a_subtotal_as_it_shows(
    member: str, kept: list[tuple[str, str]]
) -> None:
    """USA's subtotal adds North to East and shows no member, so no member names it; GBR's
    adds South's rows alone and shows South."""
    tree = _node(
        "filter",
        {"frame_ref": _SUBTOTALS["inputs"]["frame_ref"]},
        predicates=[
            {"column": REPORTING_ORGANISATION_COLUMN, "kind": "category_match", "values": [member]}
        ],
    )

    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=_three_reporter_frame())},
        policy=Policy(overlapping_reporters=frozenset({_NORTH, _SOUTH})),
    )

    table = evaluation.frame.table
    assert (
        list(
            zip(
                table.column("reporter").to_pylist(),
                table.column(REPORTING_ORGANISATION_COLUMN).to_pylist(),
                strict=True,
            )
        )
        == kept
    )


def test_a_top_sum_over_overlapping_members_states_its_count_on_its_step() -> None:
    """The count reaches a reader through the step and the Datasets `reporters_summed`
    warning built from it (`datasets_api.analysis.analysis_warnings`); the summary, bounded by
    the client contract's table, states none."""
    tree = _node("aggregate", {"frame_ref": _root(0)}, aggregation="sum", group_by=["time_period"])

    evaluation = evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=_overlap_frame())},
        policy=Policy(overlapping_reporters=frozenset({_NORTH, _SOUTH})),
    )

    assert [(step.verb, step.reporters_summed) for step in evaluation.steps] == [("aggregate", 2)]
    assert "reporters_summed" not in json.dumps(evaluation.summary)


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
    assert summary["bounded"]["right_unmatched_keys"] == [[["destination", "country/GHA"]]]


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
    assert evaluation.summary["bounded"].get("unmatched_breakdown_values") == unmatched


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


_YEARS = ("2019", "2020", "2021", "2022")
_REPORTERS = ("dcid:USA", "dcid:GBR", "dcid:FRA")


def _facts_trees() -> dict[str, dict[str, Any]]:
    """Trees whose verbs carry their roots' facts each way a `calls.CarryRule` reads them."""
    keyed = {"numerator_by": ["reporter"], "denominator_by": {"reporter": "reporter"}}
    return {
        "aggregate": _node(
            "aggregate",
            {"frame_ref": _root(0)},
            aggregation="sum",
            group_by=["reporter", "time_period"],
        ),
        "rank_of_aggregate": _node(
            "rank",
            {
                "frame_ref": _node(
                    "aggregate",
                    {"frame_ref": _root(0)},
                    aggregation="sum",
                    group_by=["reporter", "time_period"],
                )
            },
            rank_by=["reporter"],
            aggregation="sum",
        ),
        "share_of": _node(
            "share_of", {"frame_ref": _root(0), "denominator_frame_ref": _root(1)}, **keyed
        ),
        "quotient_of": _node(
            "quotient_of", {"frame_ref": _root(0), "denominator_frame_ref": _root(1)}, **keyed
        ),
        "relative_growth": _node(
            "growth",
            {"frame_ref": _root(0)},
            window_start="2019",
            window_end="2022",
            entity_by=["reporter"],
            change="relative",
        ),
        "join": _node(
            "join",
            {"frame_ref": _root(0), "right_frame_ref": _root(1)},
            join_keys=["reporter"],
        ),
    }


_ROOT_FACTS = {
    "unknown": (calls.CarriedFacts(), calls.CarriedFacts()),
    "stated": (
        calls.CarriedFacts(
            additive_across_entities=True, dimensionless=False, complete_through="2020"
        ),
        calls.CarriedFacts(
            additive_across_entities=True, dimensionless=False, complete_through="2021"
        ),
    ),
    "mixed": (
        calls.CarriedFacts(
            additive_across_entities=False, dimensionless=True, complete_through=None
        ),
        calls.CarriedFacts(
            additive_across_entities=True, dimensionless=None, complete_through="2022"
        ),
    ),
}


# The pairs of root facts whose second moves the bound of a result over the roots' years.
_BOUND_MOVES = {("unknown", "stated"), ("stated", "mixed")}
_SPANNED = {"rank_of_aggregate", "relative_growth"}


@pytest.mark.parametrize("tree", list(_facts_trees()))
@pytest.mark.parametrize(
    ("computed_under", "read_under"),
    [("unknown", "stated"), ("unknown", "mixed"), ("stated", "mixed"), ("mixed", "unknown")],
)
def test_a_results_facts_stand_under_new_root_facts_exactly_when_a_recompute_states_them(
    tree: str, computed_under: str, read_under: str
) -> None:
    """A tree computed under one set of root facts gives the frame it gives under any other,
    and its move facts stand under the other set (`calls.facts_stand` over `carried_through`)
    exactly when the facts the tree computed under that set states are the same facts, so a
    stored answer whose facts stand needs no recompute. The recomputed facts stand under the
    set they were computed under."""
    aid = _reporter_years([(r, y, 10.0) for r in _REPORTERS for y in _YEARS])
    income = _reporter_years(
        [(r, y, 100.0) for r in _REPORTERS for y in _YEARS], stat_var="dcid:Gni"
    )

    def evaluated(facts: str) -> Any:
        left, right = _ROOT_FACTS[facts]
        return evaluate(
            _facts_trees()[tree],
            {
                0: RootFrame(ref=_ROOT, frame=aid, carried=left),
                1: RootFrame(ref=_OTHER_ROOT, frame=income, carried=right),
            },
        )

    stored, recomputed = evaluated(computed_under), evaluated(read_under)
    left, right = _ROOT_FACTS[read_under]
    carried = carried_through(stored.carry, {0: left, 1: right})
    periods = sorted(set(stored.frame.table.column("time_period").to_pylist()))

    assert stored.ref == recomputed.ref
    assert frame_sha256(stored.frame) == frame_sha256(recomputed.frame)
    assert "move_facts" in recomputed.summary
    assert calls.facts_stand(recomputed.summary["move_facts"], carried=carried, periods=periods)
    assert calls.facts_stand(stored.summary["move_facts"], carried=carried, periods=periods) is (
        stored.summary["move_facts"] == recomputed.summary["move_facts"]
    )


@pytest.mark.parametrize(
    ("member", "computed_under", "read_under"),
    [
        ("additive_across_entities", None, True),
        ("additive_across_entities", True, None),
        ("additive_across_entities", True, False),
        ("dimensionless", None, False),
        ("dimensionless", False, None),
        ("dimensionless", False, True),
        ("complete_through", None, "2021"),
        ("complete_through", "2021", None),
        ("complete_through", "2021", "2020"),
        ("complete_through", None, "not-a-period"),
    ],
)
def test_facts_stand_only_while_each_root_fact_reads_as_computed(
    member: str, computed_under: object, read_under: object
) -> None:
    """Each of the three facts a result carries from its roots moving alone, either way,
    leaves the stored facts standing only where the result's fact reads the same: a bound that
    is no time period reads as none, so it stands where the stored result was complete
    through none."""
    aid = _reporter_years([(r, y, 10.0 + float(y)) for r in _REPORTERS for y in _YEARS])
    stated = {
        "additive_across_entities": True,
        "dimensionless": False,
        "complete_through": "2022",
    }

    def carried(value: object) -> calls.CarriedFacts:
        return calls.CarriedFacts(**{**stated, member: value})

    stored = evaluate(
        _facts_trees()["aggregate"],
        {0: RootFrame(ref=_ROOT, frame=aid, carried=carried(computed_under))},
    )
    periods = sorted(set(stored.frame.table.column("time_period").to_pylist()))

    stands = calls.facts_stand(
        stored.summary["move_facts"],
        carried=carried_through(stored.carry, {0: carried(read_under)}),
        periods=periods,
    )

    assert stands is (read_under == "not-a-period" and computed_under is None)


def _percent_growth_of_gdp() -> Frame:
    """GDP growth in per cent as a source publishes it, over the span a growth result reads."""
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:GdpGrowth",
                "reporter": "dcid:USA",
                "time_period": "2020/2021",
                "value": 4.0,
                "unit": "Percent",
            }
        ],
    )


_ODA_GROWTH = _node(
    "growth",
    {"frame_ref": _root(0)},
    window_start="2020",
    window_end="2021",
    entity_by=["reporter"],
)


_SHARE = _node("share_of", {"frame_ref": _root(0)}, numerator_by=["reporter"])
_SPAN_SHARE = _node("share_of", {"frame_ref": _root(2)}, numerator_by=["reporter"])


@pytest.mark.parametrize(
    ("left", "right", "units"),
    [
        pytest.param(_ODA_GROWTH, _SPAN_SHARE, ["PercentChange", "Percent"], id="growth-and-share"),
        pytest.param(
            _node(
                "filter",
                {
                    "frame_ref": _node(
                        "join", {"frame_ref": _ODA_GROWTH, "right_frame_ref": _root(1)}
                    )
                },
                predicates=[
                    {"kind": "category_match", "column": "stat_var", "values": ["dcid:Oda"]}
                ],
            ),
            _SPAN_SHARE,
            ["PercentChange", "Percent"],
            id="growth-joined-then-filtered-and-share",
        ),
        pytest.param(
            _node(
                "growth",
                {"frame_ref": _SHARE},
                window_start="2020",
                window_end="2021",
                entity_by=["reporter"],
                change="absolute",
            ),
            _SPAN_SHARE,
            ["PercentagePoints", "Percent"],
            id="absolute-growth-of-a-share-and-share",
        ),
    ],
)
def test_two_sides_in_different_per_cent_units_refuse_a_compare(
    left: dict[str, Any], right: dict[str, Any], units: list[str]
) -> None:
    """A relative growth is in `PercentChange`, a share in `Percent` and a change of a per-cent
    value in `PercentagePoints`, so subtracting one from another refuses on its units, through
    any verb that carries the rows' units, such as a join and a filter. The share is over the
    growth's own span, so the two sides share a period."""
    oda = _reporter_years([("dcid:USA", "2020", 100.0), ("dcid:USA", "2021", 150.0)])
    tree = _node("compare", {"frame_ref": left, "right_frame_ref": right})
    roots = {
        0: RootFrame(ref=_ROOT, frame=oda),
        1: RootFrame(ref=_OTHER_ROOT, frame=_percent_growth_of_gdp()),
        2: RootFrame(ref=_THIRD_ROOT, frame=_reporter_years([("dcid:USA", "2020/2021", 30.0)])),
    }

    with pytest.raises(AnalysisRefused) as refusal:
        evaluate(tree, roots)

    assert refusal.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert refusal.value.refusal.fix == dict(zip(("left", "right"), units, strict=True))


@pytest.mark.parametrize(
    ("numerator", "unit"),
    [
        pytest.param(_ODA_GROWTH, "dcid:USDollar", id="over-a-growth-step"),
        pytest.param(_root(2), "PercentChange", id="over-a-stored-growth"),
        pytest.param(_root(2), "PercentagePoints", id="over-stored-percentage-points"),
    ],
)
def test_a_share_of_a_growth_rate_refuses_as_a_quotient_of_one_does(
    numerator: dict[str, Any], unit: str
) -> None:
    """A growth rate or a difference in percentage points is no amount to divide, so a share of
    it refuses `quotient_of_side_unit_unsupported`, read from the step's marker or, for a
    stored root that carries none, from its unit."""
    oda = _reporter_years([("dcid:USA", "2020", 100.0), ("dcid:USA", "2021", 150.0)])
    stored = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:Oda",
                "reporter": reporter,
                "time_period": "2020/2021",
                "value": value,
                "unit": unit,
            }
            for reporter, value in (("dcid:USA", 50.0), ("dcid:GBR", 10.0))
        ],
    )
    tree = _node("share_of", {"frame_ref": numerator}, numerator_by=["reporter"])
    roots = {0: RootFrame(ref=_ROOT, frame=oda), 2: RootFrame(ref=_THIRD_ROOT, frame=stored)}

    with pytest.raises(AnalysisRefused) as refusal:
        evaluate(tree, roots)

    assert refusal.value.code is RefusalCode.QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED
    assert refusal.value.refusal.fix["reason"] == "dimensionless"


@pytest.mark.parametrize("verb", ["share_of", "quotient_of"])
def test_a_row_the_unit_pin_leaves_out_does_not_veto_a_share_or_a_quotient(verb: str) -> None:
    """The guard reads the operands the step selects: a row in `PercentagePoints` that the
    `dcid:USDollar` pins leave out takes no part, so the step computes."""
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:Oda",
                "reporter": reporter,
                "time_period": "2020",
                "value": value,
                "unit": unit,
            }
            for reporter, value, unit in (
                ("dcid:USA", 30.0, "dcid:USDollar"),
                ("dcid:GBR", 70.0, "dcid:USDollar"),
                ("dcid:FRA", 5.0, "PercentagePoints"),
            )
        ],
    )
    sides = {"frame_ref": _root(0)}
    if verb == "quotient_of":
        sides["denominator_frame_ref"] = _root(0)
    tree = _node(
        verb,
        sides,
        numerator_by=["reporter"],
        numerator_unit="dcid:USDollar",
        denominator_unit="dcid:USDollar",
    )

    evaluation = evaluate(tree, {0: RootFrame(ref=_ROOT, frame=frame)})

    assert evaluation.frame.num_rows == 2


def test_two_relative_growths_compare_in_percentage_points() -> None:
    """A growth of a share is a relative growth, in `PercentChange` as the growth it is
    compared with, and the difference of two per-cent values is in `PercentagePoints`."""
    oda = _reporter_years([("dcid:USA", "2020", 100.0), ("dcid:USA", "2021", 150.0)])
    growth_of_share = _node(
        "growth",
        {"frame_ref": _SHARE},
        window_start="2020",
        window_end="2021",
        entity_by=["reporter"],
    )
    tree = _node("compare", {"frame_ref": _ODA_GROWTH, "right_frame_ref": growth_of_share})

    evaluation = evaluate(tree, {0: RootFrame(ref=_ROOT, frame=oda)})

    assert evaluation.frame.table.column("value").to_pylist() == [0.0 - 50.0]
    assert [cell["ref"] for cell in evaluation.frame.table.column("unit").to_pylist()] == [
        "PercentagePoints"
    ]


@pytest.mark.parametrize(
    ("tree", "engine_version"),
    [
        pytest.param(
            _node("rank", {"frame_ref": _ODA_GROWTH}, rank_by=["reporter"], aggregation="sum"),
            f"{ENGINE_VERSION}+growth-1",
            id="over-growth",
        ),
        pytest.param(
            _node("compare", {"frame_ref": _root(0), "right_frame_ref": _root(0)}),
            f"{ENGINE_VERSION}+compare-1",
            id="compare",
        ),
        pytest.param(
            _node(
                "rank",
                {
                    "frame_ref": _node(
                        "aggregate",
                        {"frame_ref": _root(0)},
                        aggregation="sum",
                        group_by=["reporter", "time_period"],
                    )
                },
                rank_by=["reporter"],
                aggregation="sum",
            ),
            ENGINE_VERSION,
            id="no-growth",
        ),
    ],
)
def test_a_tree_holding_a_growth_states_its_output_version(
    tree: dict[str, Any], engine_version: str
) -> None:
    """A growth's output version joins the identity of every frame computed over it, so only
    a tree holding a growth mints new `ocv_` ids (`execution_identity.VERB_OUTPUT_VERSIONS`)."""
    oda = _reporter_years([("dcid:USA", "2020", 100.0), ("dcid:USA", "2021", 150.0)])

    evaluation = evaluate(tree, {0: RootFrame(ref=_ROOT, frame=oda)})

    assert evaluation.execution_identity.engine_version == engine_version
    assert evaluation.summary["execution_identity"]["engine_version"] == engine_version
