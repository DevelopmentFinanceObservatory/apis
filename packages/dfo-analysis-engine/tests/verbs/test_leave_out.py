"""`aggregate`'s `leave_out`, run as a recipe step through `evaluate`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.identity.identity import canonicalize_op_spec
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.calls import build_op_spec
from dfo_analysis_engine.run.evaluate import Evaluation, Policy, RootFrame, evaluate
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.verbs.leave_out import Covered, Covers, with_coverage

_ROOT = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
_DONOR = "financingProvider"
_SECTOR = "stat_var_purpose"
_PLACE = "observationAbout"

type _Row = tuple[str, str, float]


def _donors(*rows: tuple[str, str, float, str, str, str]) -> Frame:
    """A frame of `(donor, year, value, kind, class, whole)` rows."""
    return Frame.build(
        role_keys=[_DONOR, *(f"{_DONOR}_party_{cell}" for cell in ("kind", "class", "whole"))],
        rows=[
            {
                "stat_var": "dcid:X",
                _DONOR: donor,
                "time_period": year,
                "value": value,
                f"{_DONOR}_party_kind": kind,
                f"{_DONOR}_party_class": of_class,
                f"{_DONOR}_party_whole": whole,
            }
            for donor, year, value, kind, of_class, whole in rows
        ],
    )


def _member(donor: str, year: str, value: float, of_class: str = "official") -> tuple:
    return donor, year, value, "party", of_class, "false"


def _total(name: str, year: str, value: float, *, whole: str, of_class: str = "official") -> tuple:
    return name, year, value, "total", of_class, whole


def _cells(column: str, *rows: _Row) -> Frame:
    """A frame of `(cell, year, value)` rows whose one role is `column`."""
    return Frame.build(
        role_keys=[column],
        rows=[
            {"stat_var": "dcid:X", column: cell, "time_period": year, "value": value}
            for cell, year, value in rows
        ],
    )


def _covering(covered: Mapping[str, Covered]) -> Covers:
    return lambda _column, member: covered.get(member, Covered())


def _run(
    frame: Frame, column: str, values: Sequence[str], covers: Covers | None, **parameters: Any
) -> Evaluation:
    arguments = {
        "aggregation": "sum",
        "group_by": ["time_period"],
        "leave_out": with_coverage(
            [{"column": column, "values": list(values)}], covers or _covering({})
        ),
        **parameters,
    }
    op_spec = build_op_spec(
        {"verb": "aggregate", "frame_ref": _ROOT.model_dump(mode="json"), **arguments}
    )
    tree = {
        "op_spec": json.loads(canonicalize_op_spec(op_spec)),
        "inputs": {"frame_ref": {"root": 0}},
    }
    return evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=frame)},
        policy=Policy(covers=None if covers is None else lambda roots: covers),
    )


_UK = _member("dcid:GBR", "2024", 10)
_US = _member("dcid:USA", "2024", 100)
_FRANCE = _member("dcid:FRA", "2024", 1)
_NONE = _covering({})
_G7_MEMBERS = frozenset({"dcid:USA", "dcid:GBR", "dcid:JPN"})
_G7 = _covering(
    {
        "dcid:G7": Covered(
            refs=_G7_MEMBERS, group=True, classes=dict.fromkeys(_G7_MEMBERS, "official")
        )
    }
)


@pytest.mark.parametrize(
    ("frame", "column", "values", "covers", "sums", "refs", "emptied", "residuals"),
    [
        pytest.param(
            _donors(_US, _UK, _FRANCE, _total("dcid:G7", "2024", 111, whole="false")),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {"2024": 11},
            [("dcid:USA",)],
            (),
            (),
            id="a-group-total-beside-the-members-is-not-summed",
        ),
        pytest.param(
            _donors(
                _member("dcid:Gates", "2024", 5, "private"),
                _member("dcid:Wellcome", "2024", 3, "private"),
                _total("dcid:Official", "2024", 111, whole="true"),
            ),
            _DONOR,
            ["dcid:Gates"],
            _NONE,
            {"2024": 114},
            [("dcid:Gates",)],
            (),
            (),
            id="a-whole-total-of-another-class-stays",
        ),
        pytest.param(
            _donors(_member("dcid:FCDO", "2024", 4), _member("dcid:DHSC", "2024", 6), _FRANCE),
            _DONOR,
            ["dcid:GBR"],
            _covering({"dcid:GBR": Covered(refs=frozenset({"dcid:FCDO", "dcid:DHSC"}))}),
            {"2024": 1},
            [("dcid:DHSC", "dcid:FCDO")],
            (),
            (),
            id="a-party-goes-with-its-own-bodies",
        ),
        pytest.param(
            _donors(_US, _UK, ("dcid:Unallocated", "2024", 2, "residual", "residual", "false")),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {"2024": 12},
            [("dcid:USA",)],
            (),
            ((_DONOR, 1),),
            id="a-residual-stays-and-is-counted",
        ),
        pytest.param(
            _donors(_US, _UK, _member("dcid:GBR", "2025", 20), _member("dcid:USA", "2023", 9)),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {"2024": 10, "2025": 20},
            [("dcid:USA",)],
            ((("time_period", "2023"),),),
            (),
            id="years-without-the-member-are-summed-and-its-lone-year-has-no-row",
        ),
        pytest.param(
            _cells(_SECTOR, ("120", "2024", 1), ("122", "2024", 2), ("110", "2024", 4)),
            _SECTOR,
            ["120", "122"],
            _covering({"120": Covered(refs=frozenset({"122"}))}),
            {"2024": 4},
            [("120", "122"), ("122",)],
            (),
            (),
            id="a-sector-goes-with-its-children-and-names-overlap",
        ),
        pytest.param(
            _cells(_SECTOR, ("120", "2024", 1), ("122", "2024", 2)),
            _SECTOR,
            ["122"],
            _covering({"122": Covered(held_by=frozenset({"100"}))}),
            {"2024": 1},
            [("122",)],
            (),
            (),
            id="a-holder-with-no-row-refuses-nothing",
        ),
        pytest.param(
            _donors(_US, _UK, _FRANCE, _total("dcid:G7", "2024", 111, whole="false")),
            _DONOR,
            ["dcid:G7"],
            _G7,
            {"2024": 1},
            [("dcid:GBR", "dcid:USA")],
            (),
            (),
            id="a-group-goes-by-its-members-and-one-has-no-row",
        ),
        pytest.param(
            _donors(
                _US,
                _UK,
                _FRANCE,
                _total("dcid:Private", "2024", 5, whole="true", of_class="private"),
            ),
            _DONOR,
            ["dcid:G7"],
            _G7,
            {"2024": 6},
            [("dcid:GBR", "dcid:USA")],
            (),
            (),
            id="a-total-of-another-class-stays-beside-a-group-member-with-no-row",
        ),
    ],
)
def test_a_sum_leaves_out_all_a_name_covers(
    frame: Frame,
    column: str,
    values: list[str],
    covers: Covers,
    sums: dict[str, float],
    refs: list[tuple[str, ...]],
    emptied: tuple[object, ...],
    residuals: tuple[tuple[str, int], ...],
) -> None:
    evaluation = _run(frame, column, values, covers)

    rows = evaluation.frame.table
    assert (
        dict(
            zip(
                rows.column("time_period").to_pylist(),
                rows.column("value").to_pylist(),
                strict=True,
            )
        )
        == sums
    )
    (step,) = evaluation.steps
    assert step.leaving_out is not None
    assert [one.refs for one in step.leaving_out.members] == refs
    assert [one.group for one in step.leaving_out.members] == [
        covers(column, value).group for value in sorted(values)
    ]
    assert step.leaving_out.groups_left_empty == emptied
    assert step.leaving_out.residuals_kept == residuals
    # A member left out on request is no data gap.
    assert step.step is not None
    years = {period for one in step.leaving_out.members for period in one.periods}
    counts = {
        "left_out_refs": len({ref for one in refs for ref in one}),
        "left_out_groups": sum(covers(column, value).group for value in values),
        "periods_short_of_left_out": len(sums.keys() - years),
        "left_out_residuals": sum(count for _, count in residuals),
        "groups_left_empty": len(emptied),
    }
    assert step.step.kept == {
        "groups": len(sums),
        "periods": len(sums),
        **{name: count for name, count in counts.items() if count},
    }
    assert {gap.reason for gap in step.step.left_out} <= {"party_total"}


@pytest.mark.parametrize(
    ("frame", "column", "values", "covers", "parameters", "code", "fix"),
    [
        pytest.param(
            _donors(_total("dcid:Official", "2024", 111, whole="true")),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {},
            "left_out_member_absent",
            {"member": "dcid:USA"},
            id="a-total-alone",
        ),
        pytest.param(
            _donors(
                _member("dcid:Gates", "2024", 5, "private"),
                _total("dcid:Official", "2024", 111, whole="true"),
            ),
            _DONOR,
            ["dcid:Gates", "dcid:USA"],
            _NONE,
            {},
            "left_out_member_absent",
            {"member": "dcid:USA"},
            id="a-member-inside-a-total-that-stays",
        ),
        pytest.param(
            _donors(_US, _UK, _total("dcid:Official", "2025", 111, whole="true")),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {},
            "place_levels_mixed",
            {"whole_total": "dcid:Official"},
            id="a-whole-total-of-another-year-may-hold-the-member",
        ),
        pytest.param(
            _donors(_US, _UK, _total("dcid:G7", "2024", 110, whole="false")),
            _DONOR,
            ["dcid:G7"],
            _NONE,
            {},
            "left_out_group_without_members",
            {"member": "dcid:G7", "group": "dcid:G7"},
            id="a-group-with-no-members-stated",
        ),
        pytest.param(
            _donors(_FRANCE, _total("dcid:G7", "2024", 111, whole="false")),
            _DONOR,
            ["dcid:G7"],
            _G7,
            {},
            "left_out_member_absent",
            {"member": "dcid:G7"},
            id="a-group-whose-members-have-no-row",
        ),
        pytest.param(
            _donors(
                _member("dcid:USA", "2024", 5, "private"),
                _member("dcid:Gates", "2024", 5, "private"),
                _total("dcid:Official", "2024", 111, whole="true"),
            ),
            _DONOR,
            ["dcid:G7"],
            _G7,
            {},
            "left_out_member_held",
            {"member": "dcid:G7", "held_by": ["dcid:Official"]},
            id="a-total-that-may-hold-a-group-member-with-no-row",
        ),
        pytest.param(
            _cells(_SECTOR, ("A01", "2024", 1), ("A", "2025", 3), ("B", "2024", 3)),
            _SECTOR,
            ["A01"],
            _covering({"A01": Covered(held_by=frozenset({"A"}))}),
            {},
            "left_out_member_held",
            {"member": "A01", "held_by": ["A"]},
            id="an-ancestor-that-includes-the-code",
        ),
        pytest.param(
            _donors(_US), _DONOR, ["dcid:USA"], _NONE, {}, "op_spec_invalid", {}, id="none-left"
        ),
        pytest.param(
            _donors(_US, _UK), _DONOR, ["dcid:USA"], None, {}, "op_spec_invalid", {}, id="no-covers"
        ),
        pytest.param(
            _donors(_US, _UK),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {"aggregation": "mean"},
            "op_spec_invalid",
            {},
            id="a-mean",
        ),
        pytest.param(
            _donors(_US, _UK),
            _DONOR,
            ["dcid:USA"],
            _NONE,
            {"group_by": [_DONOR]},
            "op_spec_invalid",
            {},
            id="a-grouped-column",
        ),
        pytest.param(
            _donors(_US, _UK),
            f"{_DONOR}_party_class",
            ["official"],
            _NONE,
            {},
            "op_spec_invalid",
            {},
            id="a-column-describing-the-member",
        ),
        pytest.param(
            _cells(_PLACE, ("dcid:africa", "2024", 9), ("dcid:country/KEN", "2024", 4)),
            _PLACE,
            ["dcid:country/KEN"],
            _NONE,
            {},
            "op_spec_invalid",
            {},
            id="places-with-no-types",
        ),
    ],
)
def test_a_sum_that_could_still_include_the_member_is_refused(
    frame: Frame,
    column: str,
    values: list[str],
    covers: Covers | None,
    parameters: dict[str, Any],
    code: str,
    fix: dict[str, object],
) -> None:
    with pytest.raises(AnalysisRefused) as refused:
        _run(frame, column, values, covers, **parameters)

    assert refused.value.code == code
    assert fix.items() <= refused.value.refusal.fix.items()
