"""A list without a member, then summed, against the sum that leaves the member out, over random
frames of the parties of the recorded code index and of places."""

from __future__ import annotations

import json
import random
from functools import cache
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.identity.identity import canonicalize_op_spec
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.calls import build_op_spec
from dfo_analysis_engine.run.evaluate import Policy, RootFrame, evaluate
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.verbs.leave_out import Covered, with_coverage
from dfo_apis.datasets.analysis.runner.covering import core_contributors, left_out_covers
from dfo_apis.datasets.analysis.runner.requests import AnalysisRequest
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets._analysis_doubles import AID, AID_V1, Stores, dataset
from tests.apis.datasets.analysis.runner.test_analysis_leave_out import (
    _DAC2A,
    _DONOR,
    _IDA,
    _INDEX,
    _described,
    _flows,
    _listed,
    _pooling,
    _reading,
    _run,
    _sum,
)

_RECIPIENT = "financingRecipient"
_PLACE = "observationAbout"
_REF = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
_YEARS = ("2023", "2024")
_NAMES = {
    _DONOR: [
        "country/GBR",
        "country/USA",
        "country/FRA",
        _IDA,
        "BloombergPhilanthropies",
        "DACOfficialDonors",
        "DACPrivateDonors",
        "DACCountriesTotal",
        "DACMultilaterals",
        "AfricanDevelopmentBankGroup",
    ],
    _RECIPIENT: [
        "country/KEN",
        "country/NGA",
        "country/IND",
        "DACAfrica",
        "DACAsia",
        "DACAllRecipients",
        "DACAfricaUnallocated",
        "DACBilateralUnallocated",
    ],
    _PLACE: ["africa", "asia", "europe", "country/KEN", "country/IND"],
}
_FIRST_REASONS = {"place_levels_mixed", "op_spec_invalid"}


@cache
def _root() -> Any:
    frame = _flows(_DONOR, ("country/GBR", "2024", 1.0))
    tree = AnalysisRequest.model_validate({"tree": _sum(dataset(AID, AID_V1))}).tree
    data: Any = tree.inputs.data  # ty: ignore[unresolved-attribute]
    return _reading(Stores(), frame, _DAC2A, _INDEX).resolve(data, latest=False, trace_id=None)


@cache
def _covers(column: str, member: str) -> Covered:
    if member == "africa":
        return Covered(refs=frozenset({"country/KEN", "country/NGA"}), group=True)
    held = left_out_covers(_INDEX, [_root()])
    assert held is not None
    return held(frozenset({0}))(column, member)


@cache
def _policy() -> Policy:
    return Policy(
        covers=lambda _: _covers,
        core_contributors=core_contributors(_INDEX, [_root()]),
        coverage_floor=0.0,
    )


@cache
def _spec(verb: str, **parameters: Any) -> dict[str, Any]:
    left_out = parameters.pop("leave_out", None)
    if left_out is not None:
        column, member = left_out
        entry = {"column": column, "values": [member]}
        parameters["leave_out"] = with_coverage(
            [entry], _covers, grouped=parameters.get("group_by", ())
        )
    stated = {name: list(v) if isinstance(v, tuple) else v for name, v in parameters.items()}
    built = build_op_spec({"verb": verb, "frame_ref": _REF.model_dump(mode="json"), **stated})
    return json.loads(canonicalize_op_spec(built))


def _over(tree: dict[str, Any], verb: str, **parameters: Any) -> dict[str, Any]:
    return {"op_spec": _spec(verb, **parameters), "inputs": {"frame_ref": tree}}


def _trees(column: str, member: str, *, growth: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """The sum without `member`, and the sum of the list without it, each of the growth of the
    figures where `growth`."""

    def grown(tree: dict[str, Any], *by: str) -> dict[str, Any]:
        window = {"window_start": _YEARS[0], "window_end": _YEARS[1], "change": "absolute"}
        return _over(tree, "growth", entity_by=by, **window) if growth else tree

    without = {"aggregation": "sum", "leave_out": (column, member)}
    listed = _over({"root": 0}, "aggregate", group_by=(column, "time_period"), **without)
    return (
        grown(_over({"root": 0}, "aggregate", group_by=("time_period",), **without)),
        _over(grown(listed, column), "aggregate", aggregation="sum", group_by=("time_period",)),
    )


def _outcome(tree: dict[str, Any], frame: Frame) -> tuple[str | dict[str, Any], dict[str, Any]]:
    """The figure by period, or the code of the refusal, and what the steps state together."""
    try:
        done = evaluate(tree, {0: RootFrame(ref=_REF, frame=frame)}, policy=_policy())
    except AnalysisRefused as refused:
        return str(refused.code), {}
    notes: dict[str, Any] = {}
    for step in (one.step for one in done.steps):
        assert step is not None and isinstance(step.params, dict)
        for said in ({**step.params, "kept": step.kept}, *step.params.get("left_out_before", [])):
            counts = said.get("kept", {})
            notes |= {name: count for name, count in counts.items() if "left" in name}
            if core := said.get("core_contributors"):
                notes["core_contributors"] = core
    table = done.frame.table
    periods, values = (table.column(name).to_pylist() for name in ("time_period", "value"))
    return dict(zip(periods, values, strict=True)), notes


def _kind(party: str) -> str | None:
    row = _INDEX.parties.get(party)
    return row and row.kind


def _by_year(rows: list[tuple[str, str, float]], *, growth: bool) -> dict[str, float]:
    """The sum of `rows` by period, or of what each changed by over the window."""
    sums: dict[str, float] = {}
    for _, year, value in rows:
        sums[year] = sums.get(year, 0.0) + value
    return {"/".join(_YEARS): sums[_YEARS[1]] - sums[_YEARS[0]]} if growth else sums


def _frame(column: str, *rows: tuple[str, str, float]) -> Frame:
    if column != _PLACE:
        return _flows(column, *rows)
    return build_frame(
        role_keys=[_PLACE, f"{_PLACE}_type"],
        rows=[
            {
                "stat_var": "dcid:X",
                _PLACE: place,
                f"{_PLACE}_type": "Country" if place.startswith("country/") else "Continent",
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for place, year, value in rows
        ],
    )


@pytest.mark.parametrize(("growth", "frames"), [(False, 220), (True, 40)])
def test_a_list_without_a_member_then_summed_is_the_sum_without_it(
    growth: bool, frames: int
) -> None:
    """The two give one figure with the same facts stated, or are both refused, with these
    differences.

    - The member's row went before the later sum settled its totals. A total that only the
      member stood beside is dropped by the first and refused `place_levels_mixed` by the second.
    - Both are refused, and the sum names what it meets first: it settles the totals with the
      member's row beside them, and finds no row left (`_FIRST_REASONS`).
    - A period only the member has a row in is in no row of the list (`groups_left_empty`).
    - The step that lists the members counts the row of a party total, which no sum adds
      (`left_out_refs`).
    - A region the sum leaves out goes with the countries it covers, and the places that stay are
      of one level. The sum meets two levels in the rows it reads and is refused
      `place_levels_mixed`. The list gives the figure of the places that stay.
    - The list leaves out the row of a party total alone, which no sum of members adds. The sum
      finds no row to leave out and is refused `left_out_member_absent`. The list gives the
      figure of the rows that stay, and its step counts the row that went.
    """
    pick = random.Random(1)
    seen: set[str] = set()
    for _ in range(frames):
        column = pick.choice([_DONOR, _RECIPIENT] if growth else list(_NAMES))
        names = pick.sample(_NAMES[column], pick.randint(2, 5))
        member = pick.choice(names)
        rows = [
            (name, year, pick.randint(1, 9) * 10.0)
            for name in names
            for year in _YEARS
            if growth or pick.random() < 0.8
        ]
        if not rows:
            continue
        frame = _frame(column, *rows)
        (figure, notes), (listed, stated) = (
            _outcome(tree, frame) for tree in _trees(column, member, growth=growth)
        )
        case = (member, rows, figure, listed)
        if isinstance(figure, dict) and isinstance(listed, dict):
            seen.add("figure")
            seen.update(notes)
            assert figure == listed, case
            assert notes.pop("left_out_refs") <= stated.pop("left_out_refs"), case
            assert notes.pop("groups_left_empty", 0) >= stated.pop("groups_left_empty", 0), case
            assert notes == stated, case
        elif isinstance(figure, dict):
            seen.add("stricter")
            assert listed == "place_levels_mixed", case
        elif isinstance(listed, dict):
            covered = {member, *_covers(column, member).refs}
            left = [row for row in rows if row[0] not in covered]
            if column == _PLACE:
                assert figure == "place_levels_mixed", case
                assert len({name.startswith("country/") for name, *_ in left}) == 1, case
                seen.add("one level left")
            else:
                assert figure == "left_out_member_absent", case
                assert _kind(member) == "total", case
                assert covered.intersection(name for name, *_ in rows) == {member}, case
                left = [row for row in left if _kind(row[0]) != "total"]
                seen.add("a total alone left out")
            assert stated["left_out_refs"] == len({name for name, *_ in rows} & covered), case
            assert listed == _by_year(left, growth=growth), case
        else:
            assert figure == listed or figure in _FIRST_REASONS, case
            seen.add(listed)
    assert seen >= {"figure", "left_out_residuals", "left_out_member_held"}
    assert "a total alone left out" in seen
    assert growth or seen >= {"core_contributors", "stricter", "one level left"}


@pytest.mark.parametrize(
    ("column", "member", "rows", "code", "said"),
    [
        pytest.param(
            _DONOR,
            "DACMultilaterals",
            [("DACMultilaterals", 30.0), ("DACOfficialDonors", 100.0)],
            "left_out_member_held",
            {},
            id="a-total-with-no-members-known",
        ),
        pytest.param(
            _PLACE,
            "africa",
            [("africa", 30.0), ("asia", 50.0), ("europe", 20.0)],
            70.0,
            {},
            id="a-region-whose-countries-have-no-row",
        ),
        pytest.param(
            _DONOR,
            "country/USA",
            [("country/USA", 30.0), ("country/FRA", 20.0), (_IDA, 50.0)],
            70.0,
            {"core_contributors": ["country/USA"]},
            id="core-contributions",
        ),
        pytest.param(
            _RECIPIENT,
            "country/KEN",
            [("country/KEN", 30.0), ("country/IND", 20.0), ("DACAfricaUnallocated", 50.0)],
            70.0,
            {"left_out_residuals": 1},
            id="an-unallocated-residual",
        ),
    ],
)
def test_the_sum_of_a_list_without_a_member_states_what_it_still_adds(
    column: str,
    member: str,
    rows: list[tuple[str, float]],
    code: str | float,
    said: dict[str, Any],
) -> None:
    frame = _frame(column, *((name, "2024", value) for name, value in rows))
    _, tree = _trees(column, member, growth=False)

    figure, notes = _outcome(tree, frame)

    notes = {name: note for name, note in notes.items() if name in said}
    assert (figure if isinstance(figure, str) else figure["2024"], notes) == (code, said)


def test_the_method_text_of_a_summed_list_states_the_notes_of_the_sum_without_the_member() -> None:
    rows = [("country/USA", "2024", 30.0), ("country/FRA", "2024", 20.0), (_IDA, "2024", 50.0)]
    without = _sum(dataset(AID, AID_V1), (_DONOR, ["country/USA"]))

    def text(tree: dict[str, Any]) -> str:
        stores = Stores()
        return _described(stores, _run(stores, tree, _frame(_DONOR, *rows), _DAC2A))[0]

    _, own = text(without).split(" covers 2 entities. ")
    _, later = text(_pooling(_listed(without, _DONOR))).split(
        "Left out before this step: United States. "
    )

    assert own == later
    assert "Core contributions" in own
