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
from dfo_analysis_engine.run.evaluate import REPLAYED, Evaluation, Policy, RootFrame, evaluate
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import AggregateOpSpec
from dfo_analysis_engine.verbs.aggregate import run_aggregate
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


def _by_sector(*rows: tuple[str, str, float], kind: str | None = None) -> Frame:
    """A frame of `(donor, sector, value)` rows of 2024, each donor of `kind` when given."""
    kinds = {} if kind is None else {f"{_DONOR}_party_kind": kind}
    return Frame.build(
        role_keys=[_DONOR, _SECTOR, *kinds],
        rows=[
            {
                "stat_var": "dcid:X",
                _DONOR: donor,
                _SECTOR: sector,
                "time_period": "2024",
                "value": value,
                **kinds,
            }
            for donor, sector, value in rows
        ],
    )


def _covering(covered: Mapping[str, Covered]) -> Covers:
    return lambda _column, member: covered.get(member, Covered())


def _run(
    frame: Frame,
    column: str,
    values: Sequence[str],
    covers: Covers | None,
    *,
    replayed: bool = False,
    **parameters: Any,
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
        **({REPLAYED: True} if replayed else {}),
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
    assert tuple((name, len(cells)) for name, cells in step.leaving_out.residuals_kept) == residuals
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
    ("frame", "column", "name", "covered", "cells", "kept"),
    [
        pytest.param(
            _donors(
                _member("dcid:USA", "2023", 100),
                *(_member("dcid:FRA", year, 1) for year in ("2024", "2025")),
                *(_member("dcid:GBR", year, 10) for year in ("2024", "2025")),
                *(_total("dcid:DAC", year, 111, whole="true") for year in ("2024", "2025")),
                *(
                    ("dcid:Unallocated", year, 2, "residual", "residual", "false")
                    for year in ("2024", "2025")
                ),
            ),
            _DONOR,
            "dcid:USA",
            Covered(),
            {"dcid:FRA", "dcid:GBR", "dcid:DAC", "dcid:Unallocated"},
            {"periods": 2, "left_out_refs": 1},
            id="a-donor-beside-a-total-that-includes-it",
        ),
        pytest.param(
            _donors(
                _US,
                _UK,
                _FRANCE,
                _total("dcid:G7Total", "2024", 110, whole="false"),
                _total("dcid:DAC", "2024", 111, whole="false"),
            ),
            _DONOR,
            "dcid:G7",
            Covered(
                refs=_G7_MEMBERS,
                held_by=frozenset({"dcid:G7Total"}),
                group=True,
                classes=dict.fromkeys(_G7_MEMBERS, "official"),
            ),
            {"dcid:FRA", "dcid:DAC"},
            {"periods": 1, "left_out_refs": 3, "left_out_groups": 1},
            id="a-group-goes-with-its-own-total",
        ),
        pytest.param(
            _cells(_SECTOR, ("A01", "2024", 1), ("A", "2024", 3), ("998", "2024", 3)),
            _SECTOR,
            "A01",
            Covered(held_by=frozenset({"A"}), unstated=frozenset({"998"})),
            {"A", "998"},
            {"periods": 1, "left_out_refs": 1},
            id="a-code-beside-its-parents-row",
        ),
        pytest.param(
            _cells(_PLACE, ("dcid:africa", "2024", 9), ("dcid:country/KEN", "2024", 4)),
            _PLACE,
            "dcid:country/KEN",
            Covered(),
            {"dcid:africa"},
            {"periods": 1, "left_out_refs": 1},
            id="places-with-no-types",
        ),
    ],
)
def test_a_sum_that_lists_a_column_lists_every_member_but_those_named(
    frame: Frame, column: str, name: str, covered: Covered, cells: set[str], kept: dict[str, int]
) -> None:
    """Each row is its own cell's figure, so a total stays beside those it includes, and a
    member not listed is reported as no gap. The stored sum lists the same rows again."""
    covers = _covering({name: covered})
    listed = {"group_by": [column, "time_period"]}
    stated = with_coverage([{"column": column, "values": [name]}], covers, grouped=[column])
    first = _run(frame, column, [name], covers, leave_out=stated, **listed)
    replayed = _run(frame, column, [name], _NONE, leave_out=stated, **listed)

    for evaluation in (first, replayed):
        assert set(evaluation.frame.table.column(column).to_pylist()) == cells
        (step,) = evaluation.steps
        assert step.leaving_out is not None and step.step is not None
        assert (step.leaving_out.groups_left_empty, step.leaving_out.cells_kept) == ((), ())
        assert step.step.kept == {
            "groups": evaluation.frame.num_rows,
            "entities": len(cells),
            **kept,
        }


def test_a_year_only_a_member_not_listed_fills_is_no_gap_of_one_the_sum_adds_up_without() -> None:
    frame = Frame.build(
        role_keys=[_PLACE, _SECTOR],
        rows=[
            {
                "stat_var": "dcid:X",
                _PLACE: place,
                _SECTOR: sector,
                "time_period": year,
                "value": 1,
            }
            for place, sector, year in (
                ("dcid:country/KEN", "B01", "2023"),
                ("dcid:country/UGA", "A01", "2024"),
                ("dcid:country/UGA", "B01", "2024"),
            )
        ],
    )
    named = [
        {"column": _PLACE, "values": ["dcid:country/KEN"]},
        {"column": _SECTOR, "values": ["A01"]},
    ]
    evaluation = _run(
        frame,
        _PLACE,
        [],
        _NONE,
        group_by=[_PLACE, "time_period"],
        leave_out=with_coverage(named, _NONE, grouped=[_PLACE]),
    )

    (step,) = evaluation.steps
    assert step.step is not None
    assert "periods_short_of_left_out" not in step.step.kept


def test_a_year_or_a_gap_of_a_member_not_listed_lowers_no_coverage() -> None:
    """The one figure of the United States is alone in its year, which fills half the grid."""
    frame = _donors(_UK, _FRANCE, _member("dcid:USA", "2023", 100))
    stated = with_coverage([{"column": _DONOR, "values": ["dcid:USA"]}], _NONE, grouped=[_DONOR])
    op_spec = build_op_spec(
        {
            "verb": "aggregate",
            "frame_ref": _ROOT.model_dump(mode="json"),
            "aggregation": "sum",
            "group_by": [_DONOR, "time_period"],
            "leave_out": stated,
        }
    )
    assert isinstance(op_spec, AggregateOpSpec)

    result = run_aggregate(
        frame,
        group_by=op_spec.group_by,
        aggregation="sum",
        leave_out=op_spec.leave_out,
        covers=_NONE,
    )

    assert (result.expected_cell_count, result.present_cell_count) == (2, 2)


@pytest.mark.parametrize("group_by", [["time_period"], [_DONOR, "time_period"]])
def test_a_name_with_no_row_takes_nothing_out_and_is_named_once(group_by: list[str]) -> None:
    """France has no figure in 2025, Japan none at all. The stored sum states the same again."""
    frame = _donors(_UK, _FRANCE, _member("dcid:GBR", "2025", 20))
    covers = _covering({one: Covered(classes={one: "official"}) for one in ("dcid:JPN",)})
    stated = with_coverage([{"column": _DONOR, "values": ["dcid:JPN", "dcid:FRA"]}], covers)
    first = _run(frame, _DONOR, [], covers, leave_out=stated, group_by=group_by)
    replayed = _run(frame, _DONOR, [], None, leave_out=stated, group_by=group_by, replayed=True)

    for evaluation in (first, replayed):
        assert _yearly(evaluation) == {"2024": 10, "2025": 20}
        (step,) = evaluation.steps
        assert step.step is not None and isinstance(step.step.params, dict)
        assert step.step.params["left_out_without_figures"] == [
            {"column": _DONOR, "values": ["dcid:JPN"]}
        ]
        assert step.step.kept is not None
        assert step.step.kept.get("periods_short_of_left_out") == (
            None if _DONOR in group_by else 1
        )
        assert step.step.kept["left_out_refs"] == 1


def _yearly(evaluation: Evaluation) -> dict[str, float]:
    rows = evaluation.frame.table
    periods, values = rows.column("time_period"), rows.column("value")
    return dict(zip(periods.to_pylist(), values.to_pylist(), strict=True))


@pytest.mark.parametrize(
    ("frame", "column", "name", "covered", "sums", "refs", "group"),
    [
        pytest.param(
            _donors(_US, _UK, _total("dcid:Private", "2024", 5, whole="true", of_class="private")),
            _DONOR,
            "dcid:Private",
            Covered(),
            {"2024": 110},
            ("dcid:Private",),
            False,
            id="a-total-with-no-members-stated",
        ),
        pytest.param(
            _donors(_US, _total("dcid:Private", "2024", 5, whole="true", of_class="private")),
            _DONOR,
            "dcid:Private",
            Covered(refs=frozenset({"dcid:Gates"}), group=True, classes={"dcid:Gates": "private"}),
            {"2024": 100},
            ("dcid:Private",),
            False,
            id="a-total-whose-stated-members-have-no-row",
        ),
    ],
)
def test_a_group_whose_members_have_no_row_leaves_by_its_own(
    frame: Frame,
    column: str,
    name: str,
    covered: Covered,
    sums: dict[str, float],
    refs: tuple[str, ...],
    group: bool,
) -> None:
    """A name's own row covers it where its members have none, and it is no group then."""
    evaluation = _run(frame, column, [name], _covering({name: covered}))

    assert _yearly(evaluation) == sums
    (step,) = evaluation.steps
    assert step.leaving_out is not None
    (member,) = step.leaving_out.members
    assert (member.refs, member.group) == (refs, group)


def test_a_sum_counts_the_codes_that_name_no_code_and_a_stored_sum_counts_them_again() -> None:
    """The codes a system declares for amounts with no stated code stay in the sum and are
    counted, by the coverage a step stores as by the code index's."""
    frame = _cells(_SECTOR, ("120", "2024", 1), ("998", "2024", 2), ("110", "2024", 4))
    covers = _covering({"120": Covered(unstated=frozenset({"998", "997"}))})
    first = _run(frame, _SECTOR, ["120"], covers)
    stated = with_coverage([{"column": _SECTOR, "values": ["120"]}], covers)

    replayed = _run(frame, _SECTOR, ["120"], _NONE, leave_out=stated)

    for evaluation in (first, replayed):
        assert _yearly(evaluation) == {"2024": 6}
        (step,) = evaluation.steps
        assert step.leaving_out is not None and step.step is not None
        assert step.leaving_out.residuals_kept == ((_SECTOR, ("998",)),)
        assert step.step.kept is not None
        assert step.step.kept["left_out_unstated"] == 1
        assert "left_out_residuals" not in step.step.kept


def test_a_leave_out_names_at_most_a_hundred_members() -> None:
    frame = _donors(_US, _UK)
    names = [f"dcid:P{number}" for number in range(100)]

    with pytest.raises(AnalysisRefused) as within:
        _run(frame, _DONOR, names, _NONE)
    with pytest.raises(AnalysisRefused) as over:
        _run(frame, _DONOR, [*names, "dcid:P100"], _NONE)

    assert within.value.code == "left_out_member_absent"
    assert over.value.code == "op_spec_invalid"


@pytest.mark.parametrize(
    ("other", "covered", "refused"),
    [(["110"], (), True), ([], (), True), (["120"], (), False), (["120"], ("130",), True)],
    ids=["another-member", "none", "the-same-member", "the-same-name-over-another-cell"],
)
def test_two_sums_of_one_variable_join_only_where_they_leave_out_the_same_members(
    other: list[str], covered: tuple[str, ...], refused: bool
) -> None:
    """Two units of one variable join, and a joined row cannot say who its side leaves out. A
    name covers `covered` too on the side that names `other`."""

    def priced(unit: str) -> Frame:
        return Frame.build(
            role_keys=[_SECTOR],
            rows=[
                {
                    "stat_var": "dcid:X",
                    _SECTOR: code,
                    "time_period": "2024",
                    "value": value,
                    "unit": unit,
                }
                for code, value in (("120", 100.0), ("110", 10.0), ("130", 1.0))
            ],
        )

    def summed(root: int, values: list[str], *refs: str) -> dict[str, Any]:
        covers = _covering(dict.fromkeys(values, Covered(refs=frozenset(refs))))
        leave_out = (
            with_coverage([{"column": _SECTOR, "values": values}], covers) if values else None
        )
        arguments: dict[str, Any] = {"aggregation": "sum", "group_by": ["time_period"]}
        if leave_out:
            arguments["leave_out"] = leave_out
        op_spec = build_op_spec(
            {"verb": "aggregate", "frame_ref": _ROOT.model_dump(mode="json"), **arguments}
        )
        return {
            "op_spec": json.loads(canonicalize_op_spec(op_spec)),
            "inputs": {"frame_ref": {"root": root}},
        }

    ref = _ROOT.model_dump(mode="json")
    join = build_op_spec({"verb": "join", "frame_ref": ref, "right_frame_ref": ref})
    tree = {
        "op_spec": json.loads(canonicalize_op_spec(join)),
        "inputs": {"frame_ref": summed(0, ["120"]), "right_frame_ref": summed(1, other, *covered)},
    }
    roots = {
        at: RootFrame(ref=_ROOT, frame=priced(unit)) for at, unit in enumerate(("USDollar", "Euro"))
    }
    policy = Policy(covers=lambda _: _NONE)

    if not refused:
        assert evaluate(tree, roots, policy=policy).frame.table.num_rows == 2
        return
    with pytest.raises(AnalysisRefused) as raised:
        evaluate(tree, roots, policy=policy)
    assert raised.value.code == "join_output_collision"
    assert raised.value.refusal.fix == {"left_stat_var": "dcid:X", "right_stat_var": "dcid:X"}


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
            ["dcid:Gates", "dcid:USA", "dcid:Wellcome"],
            _NONE,
            {},
            "left_out_member_held",
            {"member": "dcid:USA", "held_by": ["dcid:Official"]},
            id="a-name-with-no-row-inside-a-total-that-stays",
        ),
        pytest.param(
            _donors(_US, _UK),
            _DONOR,
            ["dcid:USA", "dcid:SomeRegion"],
            _covering({"dcid:SomeRegion": Covered(unlisted=True)}),
            {},
            "left_out_group_without_members",
            {"member": "dcid:SomeRegion"},
            id="a-name-with-no-row-that-may-be-a-group",
        ),
        pytest.param(
            _donors(_US, _UK),
            _DONOR,
            ["dcid:JPN", "dcid:FRA"],
            _NONE,
            {},
            "left_out_member_absent",
            {
                "members": [
                    {"column": _DONOR, "member": "dcid:FRA"},
                    {"column": _DONOR, "member": "dcid:JPN"},
                ]
            },
            id="every-name-with-no-row",
        ),
        pytest.param(
            Frame.build(
                role_keys=[_PLACE, f"{_PLACE}_type"],
                rows=[
                    {
                        "stat_var": "dcid:X",
                        _PLACE: place,
                        f"{_PLACE}_type": "Continent",
                        "time_period": "2024",
                        "value": 1,
                    }
                    for place in ("dcid:africa", "dcid:asia")
                ],
            ),
            _PLACE,
            ["dcid:asia", "dcid:country/KEN"],
            _NONE,
            {},
            "left_out_member_held",
            {"member": "dcid:country/KEN", "held_by": ["dcid:africa"]},
            id="a-country-with-no-row-beside-a-region",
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
            id="a-group-with-no-members-stated-whose-total-was-dropped",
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
            _donors(_US, _UK, _total("dcid:G7", "2024", 110, whole="false")),
            _DONOR,
            ["dcid:G7"],
            _covering({"dcid:G7": Covered(group=True, held_by=frozenset({"dcid:G7"}))}),
            {"group_by": [_DONOR]},
            "left_out_group_without_members",
            {"member": "dcid:G7", "group": "dcid:G7"},
            id="a-listed-group-whose-members-would-stay-listed",
        ),
        pytest.param(
            _donors(_US, _UK),
            _DONOR,
            ["dcid:JPN"],
            _NONE,
            {"group_by": [_DONOR]},
            "left_out_member_absent",
            {"member": "dcid:JPN"},
            id="a-listed-member-with-no-row",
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
            _by_sector(("dcid:Official", "110", 11), ("dcid:Official", "120", 100)),
            _DONOR,
            [],
            _NONE,
            {
                "leave_out": with_coverage(
                    [
                        {"column": _DONOR, "values": ["dcid:USA"]},
                        {"column": _SECTOR, "values": ["120"]},
                    ],
                    _NONE,
                )
            },
            "op_spec_invalid",
            {},
            id="one-party-with-no-kind-beside-a-code-with-a-row",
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


@pytest.mark.parametrize("pools", [True, False], ids=["across-codes", "by-code"])
def test_a_summed_rank_of_a_list_is_refused_only_where_it_pools_the_member_left_out(
    pools: bool,
) -> None:
    """The list keeps the row of a code that includes the one left out."""
    listed = build_op_spec(
        {
            "verb": "aggregate",
            "frame_ref": _ROOT.model_dump(mode="json"),
            "aggregation": "sum",
            "group_by": [_DONOR, _SECTOR, "time_period"],
            "leave_out": with_coverage([{"column": _SECTOR, "values": ["120"]}], _NONE),
        }
    )
    rank = build_op_spec(
        {
            "verb": "rank",
            "frame_ref": _ROOT.model_dump(mode="json"),
            "rank_by": [_DONOR] if pools else [_SECTOR],
            "aggregation": "sum",
        }
    )
    tree = {
        "op_spec": json.loads(canonicalize_op_spec(rank)),
        "inputs": {
            "frame_ref": {
                "op_spec": json.loads(canonicalize_op_spec(listed)),
                "inputs": {"frame_ref": {"root": 0}},
            }
        },
    }
    frame = _by_sector(
        ("dcid:FRA", "100", 5), ("dcid:FRA", "120", 4), ("dcid:FRA", "110", 1), kind="party"
    )
    policy = Policy(covers=lambda _: _covering({"120": Covered(held_by=frozenset({"100"}))}))
    roots = {0: RootFrame(ref=_ROOT, frame=frame)}

    if not pools:
        assert evaluate(tree, roots, policy=policy).frame.num_rows == 2
        return
    with pytest.raises(AnalysisRefused) as refused:
        evaluate(tree, roots, policy=policy)
    assert refused.value.code == "left_out_member_held"


def _listed_then_pooled(frame: Frame, column: str, name: str, listed: Covers, now: Covers) -> Any:
    """The sum over `frame` listed by `column` without `name`, which covers what `listed` says,
    then pooled across `column` where the index says `now`."""
    ref = _ROOT.model_dump(mode="json")
    leave_out = with_coverage([{"column": column, "values": [name]}], listed, grouped=[column])
    tree: dict[str, Any] = {"root": 0}
    for parameters in (
        {"group_by": [column, "time_period"], "leave_out": leave_out},
        {"group_by": ["time_period"]},
    ):
        op_spec = build_op_spec(
            {"verb": "aggregate", "frame_ref": ref, "aggregation": "sum", **parameters}
        )
        tree = {
            "op_spec": json.loads(canonicalize_op_spec(op_spec)),
            "inputs": {"frame_ref": tree},
        }
    roots = {0: RootFrame(ref=_ROOT, frame=frame)}
    return evaluate(tree, roots, policy=Policy(covers=lambda _: now))


def test_a_pooled_list_is_refused_under_the_name_left_out() -> None:
    """The index no longer puts `B1` in the group, and gives the code that includes it."""
    frame = _cells(_SECTOR, ("A1", "2024", 1), ("B1", "2024", 2), ("B", "2024", 5))
    listed = _covering({"group": Covered(refs=frozenset({"A1", "B1"}), group=True)})
    now = _covering(
        {
            "group": Covered(refs=frozenset({"A1"}), group=True),
            "B1": Covered(held_by=frozenset({"B"})),
        }
    )

    with pytest.raises(AnalysisRefused) as refused:
        _listed_then_pooled(frame, _SECTOR, "group", listed, now)

    assert refused.value.code == "left_out_member_held"
    assert {"member": "group", "held_by": ["B"]}.items() <= refused.value.refusal.fix.items()


_ASIA_AND_KENYA = Covered(refs=frozenset({"dcid:asia", "dcid:country/KEN"}), group=True)


@pytest.mark.parametrize(
    ("name", "covered", "level", "held_by"),
    [
        ("dcid:asia", Covered(), "Continent", None),
        ("dcid:asia", Covered(), "UNGeoRegion", ["dcid:africa"]),
        ("dcid:both", _ASIA_AND_KENYA, "Continent", ["dcid:africa"]),
    ],
    ids=["one-level", "no-shared-level", "a-group-with-a-member-that-has-no-row"],
)
def test_a_list_of_regions_without_one_is_pooled_only_beside_regions_of_its_level(
    name: str, covered: Covered, level: str, held_by: list[str] | None
) -> None:
    rows = [("dcid:africa", level, 1.0), ("dcid:asia", "Continent", 2.0)]
    frame = Frame.build(
        role_keys=[_PLACE, f"{_PLACE}_type"],
        rows=[
            {
                "stat_var": "dcid:X",
                _PLACE: place,
                f"{_PLACE}_type": of_type,
                "time_period": "2024",
                "value": value,
            }
            for place, of_type, value in rows
        ],
    )
    covers = _covering({name: covered})

    if held_by is None:
        assert _yearly(_listed_then_pooled(frame, _PLACE, name, covers, covers)) == {"2024": 1}
        return
    with pytest.raises(AnalysisRefused) as refused:
        _listed_then_pooled(frame, _PLACE, name, covers, covers)
    assert refused.value.code == "left_out_member_held"
    assert {"member": name, "held_by": held_by}.items() <= refused.value.refusal.fix.items()
