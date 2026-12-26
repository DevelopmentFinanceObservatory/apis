"""What each verb states it read of each side (`verbs.side_read.SideRead`), and the two things
decided by it: whether a call may bring back a member an earlier sum left out, and the records and
one-year members a result keeps."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, get_args

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.identity.identity import OpSpecVariant, canonicalize_op_spec
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.calls import build_op_spec
from dfo_analysis_engine.run.evaluate import (
    REPLAYED,
    Evaluation,
    Policy,
    RootFrame,
    evaluate,
)
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.verbs.leave_out import Covered, Covers, with_coverage

_CHANNEL = "stat_var_channel"
_PURPOSE = "stat_var_purpose"
_SECTOR = "stat_var_sector"
_PLACE = "observationAbout"

type _Node = dict[str, Any]


def _ref(at: int) -> dict[str, str]:
    return {"spec_id": f"spec_{at:032x}", "content_version": f"cv_{at:032x}"}


def _step(verb: str, *inputs: _Node, slot: str = "right_frame_ref", **parameters: Any) -> _Node:
    """`verb` over `inputs`, the second in `slot`."""
    slots = dict(zip(("frame_ref", slot), inputs, strict=False))
    refs = {name: _ref(at) for at, name in enumerate(slots, start=1)}
    op_spec = build_op_spec({"verb": verb, **refs, **parameters})
    return {"op_spec": json.loads(canonicalize_op_spec(op_spec)), "inputs": slots}


def _sum(node: _Node, *group_by: str, without: Mapping[str, str] | None = None) -> _Node:
    entries = [{"column": column, "values": [name]} for column, name in (without or {}).items()]
    leave_out = {"leave_out": with_coverage(entries, _COVERS, grouped=group_by)} if entries else {}
    return _step("aggregate", node, aggregation="sum", group_by=list(group_by), **leave_out)


def _index(covered: Mapping[str, Covered]) -> Covers:
    return lambda _column, member: covered.get(member, Covered())


_COVERS = _index({"120": Covered(held_by=frozenset({"100"}))})


def _evaluated(tree: _Node, *frames: Frame, covers: Covers = _COVERS) -> Evaluation:
    roots = {
        at: RootFrame(ref=FrameRef(**_ref(100 + at)), frame=frame)
        for at, frame in enumerate(frames)
    }
    return evaluate(tree, roots, policy=Policy(covers=lambda _roots: covers))


_YEARS = ("2023", "2024")
_WINDOW = {"window_start": "2023", "window_end": "2024"}


def _rows(
    columns: Sequence[str],
    *rows: tuple[Any, ...],
    stat_var: str = "dcid:X",
    unit: str = "dcid:USDollar",
) -> Frame:
    """A frame of `(*cells of columns, value)` rows, each with a row for both years."""
    return Frame.build(
        role_keys=list(columns),
        rows=[
            {
                "stat_var": stat_var,
                "time_period": year,
                **dict(zip(columns, cells, strict=True)),
                "value": float(value),
                "unit": unit,
            }
            for *cells, value in rows
            for year in _YEARS
        ],
    )


_SIDES = [
    (str(op_spec.model_fields["verb"].default), slot)
    for op_spec in get_args(OpSpecVariant)
    for slot in op_spec.model_fields
    if slot.endswith("frame_ref")
]
"""Every frame slot of every op-spec."""

_ENTITIES = {
    ("compare", "frame_ref"): "left_entity",
    ("compare", "right_frame_ref"): "right_entity",
    ("sum_of", "frame_ref"): "left_entity",
    ("sum_of", "right_frame_ref"): "right_entity",
    ("share_of", "frame_ref"): "numerator_entity",
    ("share_of", "denominator_frame_ref"): "denominator_entity",
    ("quotient_of", "frame_ref"): "numerator_entity",
    ("quotient_of", "denominator_frame_ref"): "denominator_entity",
}
"""The parameter that binds each side that can be bound to one cell."""

_READS_ONE_ROW = {"compare", "growth", "join", "sum_of"}
"""The verbs that refuse a key with two rows, so they drop a column with one cell alone."""


def _by(verb: str, slot: str, held: _Node, whole: _Node, keys: list[str], **bound: Any) -> _Node:
    """`verb` reading the list `held` in `slot` and `whole`, another list, in its other slot, whose
    result has the columns `keys`."""
    other = _sum(whole, *keys, "time_period")
    sides = (held, other) if slot == "frame_ref" else (other, held)
    match verb:
        case "aggregate":
            return _sum(held, *keys, "time_period")
        case "rank":
            return _step(verb, held, rank_by=keys, aggregation="sum", **_WINDOW)
        case "share_of" | "quotient_of":
            by = {"numerator_by": keys, "denominator_by": {key: key for key in keys}}
            return _step(verb, *sides, slot="denominator_frame_ref", **by, **bound)
        case "sum_of" | "compare":
            return _step(verb, *sides, on={key: key for key in keys}, **bound)
        case "join":
            return _step(verb, *sides, join_keys=keys)
        case "growth":
            return _step(verb, held, entity_by=keys, change="absolute", **_WINDOW)
        case "filter":
            kept = {"kind": "category_match", "column": _CHANNEL, "values": ["C1"]}
            return _step(verb, held, predicates=[kept])
    raise AssertionError(f"{verb} has no case: give one whose result has the columns `keys`")


def _ways(verb: str, slot: str) -> list[str]:
    """What a call of `verb` can do with a column of the side in `slot`."""
    if verb == "filter":
        return ["keeps"]
    ways = ["keeps", "drops-one-row"]
    if verb not in _READS_ONE_ROW:
        ways.append("adds-two-rows")
    return [*ways, "binds"] if (verb, slot) in _ENTITIES else ways


@pytest.mark.parametrize("renamed", [False, True], ids=["same-name", "renamed"])
@pytest.mark.parametrize("stays", ["100", "200"], ids=["holder", "no-holder"])
@pytest.mark.parametrize(
    ("verb", "slot", "way"), [(*side, way) for side in _SIDES for way in _ways(*side)]
)
def test_no_verb_gives_a_left_out_member_back(
    verb: str, slot: str, way: str, stays: str, renamed: bool
) -> None:
    """The code 100 includes 120, which the list leaves out, and the code 200 does not. A result
    without the column says its figure leaves 120 out, whether the call added rows or read one."""
    codes = [stays, "110"] if way in ("adds-two-rows", "binds") else [stays]
    beside = [(channel, code, 1) for channel in ("C1", "C2") for code in codes]
    listed = [*beside, ("C1", "120", 1), ("C2", "120", 1)]
    column = _SECTOR if renamed else _PURPOSE
    held = _sum({"root": 0}, _CHANNEL, _PURPOSE, "time_period", without={_PURPOSE: "120"})
    if renamed:
        held = _step("sum_of", {"root": 1}, held, on={_CHANNEL: _CHANNEL, _SECTOR: _PURPOSE})
    frames = (
        _rows([_CHANNEL, _PURPOSE], *listed),
        _rows([_CHANNEL, column], *beside, stat_var="dcid:Y"),
    )
    keys = [_CHANNEL, column] if way == "keeps" else [_CHANNEL]
    bound = {_ENTITIES[verb, slot]: {column: stays}} if way == "binds" else {}
    tree = _by(verb, slot, held, {"root": 1}, keys, **bound)

    named = way == "binds" and verb != "sum_of"
    if stays == "200" or way == "keeps" or named:
        assert _evaluated(tree, *frames).frame.num_rows
        return
    with pytest.raises(AnalysisRefused) as refused:
        _evaluated(tree, *frames)
    assert refused.value.code == "left_out_member_held"
    assert refused.value.refusal.fix["column"] == column
    assert refused.value.refusal.fix["held_by"] == ["100"]


def _pooled(tree: _Node, *frames: Frame, covers: Covers = _COVERS) -> dict[str, float]:
    """The values by year of `tree` added across every column."""
    got = _evaluated(_sum(tree, "time_period"), *frames, covers=covers)
    return dict(
        zip(*(got.frame.table.column(c).to_pylist() for c in ("time_period", "value")), strict=True)
    )


def test_a_column_a_side_pooled_is_not_judged_for_the_members_it_left_out() -> None:
    """The denominator adds up without 120, and the shares are of a list that left nothing out,
    100 among it."""
    purposes = _rows([_PURPOSE], ("100", 5), ("110", 5))
    total = _sum({"root": 1}, "time_period", without={_PURPOSE: "120"})
    shares = _step(
        "share_of", {"root": 0}, total, slot="denominator_frame_ref", numerator_by=[_PURPOSE]
    )

    whole = _pooled(shares, purposes, _rows([_PURPOSE], ("110", 20), ("120", 1)))

    assert whole == {"2023": 50.0, "2024": 50.0}


def test_a_member_two_sides_left_out_apart_is_judged_by_each() -> None:
    """The total leaves out 100, which covers 120, and the numerator's row of 100 stays."""
    covers = _index(
        {
            "120": Covered(held_by=frozenset({"100"})),
            "100": Covered(refs=frozenset({"100", "120"})),
        }
    )
    listed = _sum({"root": 0}, _PURPOSE, "time_period", without={_PURPOSE: "120"})
    total = _sum({"root": 0}, "time_period", without={_PURPOSE: "100"})
    shares = _step("share_of", listed, total, slot="denominator_frame_ref", numerator_by=[_PURPOSE])
    frame = _rows([_PURPOSE], ("100", 5), ("110", 1), ("120", 4), ("200", 10))

    with pytest.raises(AnalysisRefused) as refused:
        _pooled(shares, frame, covers=covers)

    assert refused.value.code == "left_out_member_held"


def _places(*rows: tuple[str, str, float]) -> Frame:
    return _rows([_PLACE, f"{_PLACE}_type"], *rows)


@pytest.mark.parametrize(
    ("beside", "code"),
    [("Country", "left_out_group_without_members"), ("Continent", None)],
)
def test_a_place_the_index_does_not_know_may_include_a_country_that_stays(
    beside: str, code: str | None
) -> None:
    covers = _index({"dcid:asia": Covered(unlisted=True)})
    frame = _places(("dcid:asia", "Continent", 50), ("dcid:one", beside, 30))
    listed = _step(
        "aggregate",
        {"root": 0},
        aggregation="sum",
        group_by=[_PLACE, "time_period"],
        leave_out=with_coverage(
            [{"column": _PLACE, "values": ["dcid:asia"]}], covers, grouped=[_PLACE]
        ),
    )

    if code is None:
        assert _pooled(listed, frame, covers=covers) == {"2023": 30.0, "2024": 30.0}
        return
    with pytest.raises(AnalysisRefused) as refused:
        _pooled(listed, frame, covers=covers)
    assert refused.value.code == code


@pytest.mark.parametrize("replayed", [False, True], ids=["first-run", "stored"])
def test_a_shape_offers_no_sum_its_call_refuses(replayed: bool) -> None:
    listed = _sum({"root": 0}, _PURPOSE, "time_period", without={_PURPOSE: "120"})
    if replayed:
        listed[REPLAYED] = True
    frame = _rows([_PURPOSE], ("100", 5), ("110", 1), ("120", 4))

    facts = _evaluated(listed, frame).shape.move_facts

    assert facts is not None
    assert facts.sum_all == "left_out_member_held"


def test_a_group_and_its_members_named_one_by_one_leave_out_the_same() -> None:
    covers = _index(
        {"group": Covered(refs=frozenset({"A", "B"}), group=True)},
    )
    frames = [
        _rows([_CHANNEL, _PURPOSE], *(("C1", code, 1) for code in "ABC"), unit=unit)
        for unit in ("dcid:USDollar", "dcid:Euro")
    ]

    def total(root: int, *names: str) -> _Node:
        leave_out = with_coverage([{"column": _PURPOSE, "values": list(names)}], covers)
        by = [_CHANNEL, "time_period"]
        return _step(
            "aggregate", {"root": root}, aggregation="sum", group_by=by, leave_out=leave_out
        )

    def joined(*names: str) -> _Node:
        return _step("join", total(0, "group"), total(1, *names), join_keys=[_CHANNEL])

    assert _evaluated(joined("A", "B"), *frames, covers=covers).frame.num_rows == 4
    with pytest.raises(AnalysisRefused):
        _evaluated(joined("A"), *frames, covers=covers)
