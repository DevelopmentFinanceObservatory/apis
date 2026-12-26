"""The members a change over a sum has a figure for in one of its two years, through `evaluate`."""

from __future__ import annotations

from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.evaluate import Policy, RootFrame, evaluate
from dfo_analysis_engine.run.one_year import MAX_GROUPS, OneYearMembers, RootRead
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.verbs.leave_out import Covered, with_coverage

_ROOT = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
_READ = RootRead(
    spec_id=_ROOT.spec_id,
    content_version="cv_" + "2" * 32,
    base_content_version="cv_" + "3" * 32,
)
_DONOR, _RECIPIENT = "financingProvider", "financingRecipient"

type _Row = tuple[str, str, str, float]


def _flows(*rows: _Row, kinds: dict[str, str] | None = None) -> Frame:
    """A frame of `(donor, recipient, year, value)` rows, each party of the kind `kinds` gives."""
    kinds = kinds or {}
    return Frame.build(
        role_keys=[
            name
            for role in (_DONOR, _RECIPIENT)
            for name in (role, *(f"{role}_party_{cell}" for cell in ("kind", "class", "whole")))
        ],
        rows=[
            {
                "stat_var": "dcid:X",
                "time_period": year,
                "value": value,
                "unit": "dcid:USDollar",
                **{
                    name: cell
                    for role, party in ((_DONOR, donor), (_RECIPIENT, recipient))
                    for name, cell in (
                        (role, party),
                        (f"{role}_party_kind", kinds.get(party, "party")),
                        (f"{role}_party_class", "official"),
                        (f"{role}_party_whole", "false"),
                    )
                },
            }
            for donor, recipient, year, value in rows
        ],
    )


def _step(verb: str, data: dict[str, Any], **parameters: Any) -> dict[str, Any]:
    return {"op_spec": {"verb": verb, "parameters": parameters}, "inputs": {"frame_ref": data}}


def _sum(data: dict[str, Any], *group_by: str, leave_out: tuple[str, ...] = ()) -> dict[str, Any]:
    entries = with_coverage(
        [{"column": _DONOR, "values": list(leave_out)}] if leave_out else [],
        lambda _column, _member: Covered(),
    )
    return _step(
        "aggregate",
        data,
        aggregation="sum",
        group_by=[*group_by, "time_period"],
        **({"leave_out": entries} if entries else {}),
    )


def _change(data: dict[str, Any], *entity_by: str, change: str = "absolute") -> dict[str, Any]:
    return _step(
        "growth",
        data,
        window_start="2024",
        window_end="2025",
        entity_by=list(entity_by),
        change=change,
    )


def _entries(
    tree: dict[str, Any], frame: Frame, *, newest_year: int | None = None
) -> tuple[OneYearMembers, ...] | None:
    return evaluate(
        tree,
        {0: RootFrame(ref=_ROOT, frame=frame, read=_READ)},
        policy=Policy(
            covers=lambda _roots: lambda _column, _member: Covered(),
            newest_year=lambda roots: newest_year if roots == {0} else None,
        ),
    ).one_year_members


def _stated(entry: OneYearMembers) -> dict[tuple[str, ...], tuple[Any, ...]]:
    """Each group's start-only and end-only members, as `(count, amount, names)`."""
    return {
        tuple(group.key.values()): tuple(
            (year.count, year.amount, [one.member for one in year.largest])
            for year in (group.start_only, group.end_only)
        )
        for group in entry.groups
    }


_ROOT_NODE = {"root": 0}
_NONE = (0, 0.0, [])
_SMALL = tuple((f"dcid:S{n}", "dcid:KEN", "2024", float(n)) for n in range(1, 41))
_ROWS: tuple[_Row, ...] = (
    ("dcid:GAVI", "dcid:KEN", "2024", 30.0),
    ("dcid:GAVI", "dcid:NGA", "2024", 10.0),
    ("dcid:NEW", "dcid:KEN", "2025", 5.0),
    ("dcid:USA", "dcid:KEN", "2024", 100.0),
    ("dcid:USA", "dcid:KEN", "2025", 60.0),
    ("dcid:USA", "dcid:NGA", "2023", 7.0),
    ("dcid:USA", "dcid:NGA", "2024", 20.0),
    ("dcid:USA", "dcid:NGA", "2025", 25.0),
)
_GONE = (1, 40.0, ["dcid:GAVI"])
_CAME = (1, 5.0, ["dcid:NEW"])
_PER_RECIPIENT = {
    ("dcid:KEN",): ((1, 30.0, ["dcid:GAVI"]), _CAME),
    ("dcid:NGA",): ((1, 10.0, ["dcid:GAVI"]), _NONE),
}
_BY_RECIPIENT = _sum(_ROOT_NODE, _RECIPIENT)
_KENYA_CHANGE = _step(
    "filter",
    _change(_BY_RECIPIENT, _RECIPIENT),
    predicates=[{"kind": "category_match", "column": _RECIPIENT, "values": ["dcid:KEN"]}],
)
_STEADY: tuple[_Row, ...] = (
    ("dcid:USA", "dcid:TCD", "2024", 9.0),
    ("dcid:USA", "dcid:TCD", "2025", 8.0),
)
_BOTH_CHANGES = _change(_BY_RECIPIENT, _RECIPIENT)
_REGION: tuple[_Row, ...] = (
    ("dcid:GAVI", "dcid:AFR", "2024", 40.0),
    ("dcid:USA", "dcid:AFR", "2024", 120.0),
    ("dcid:USA", "dcid:AFR", "2025", 85.0),
)


@pytest.mark.parametrize(
    ("tree", "frame", "stated"),
    [
        pytest.param(
            _change(_sum(_ROOT_NODE)), _flows(*_ROWS), {_DONOR: {(): (_GONE, _CAME)}}, id="one-sum"
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE, leave_out=("dcid:GAVI",))),
            _flows(*_ROWS),
            {_DONOR: {(): (_NONE, _CAME)}},
            id="less-the-first-years-donor",
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE, leave_out=("dcid:GAVI", "dcid:NEW"))),
            _flows(*_ROWS),
            {},
            id="every-donor-in-both-years",
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE)),
            _flows(*_ROWS, *_SMALL),
            {
                _DONOR: {
                    (): (
                        (41, 860.0, ["dcid:GAVI", "dcid:S40", "dcid:S39"]),
                        _CAME,
                    )
                }
            },
            id="many-small-donors",
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE)),
            _flows(*_ROWS, ("dcid:REST", "dcid:KEN", "2024", 9.0), kinds={"dcid:REST": "residual"}),
            {_DONOR: {(): (_GONE, _CAME)}},
            id="a-residual-is-no-member",
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE)),
            _flows(
                ("dcid:USA", "dcid:KEN", "2024", 3.0),
                ("dcid:USA", "dcid:KEN", "2025", 2.0),
                ("dcid:USA", "dcid:NGA", "2024", 1.0),
            ),
            {_RECIPIENT: {(): ((1, 1.0, ["dcid:NGA"]), _NONE)}},
            id="a-recipient",
        ),
        pytest.param(
            _change(_BY_RECIPIENT, _RECIPIENT),
            _flows(*_ROWS),
            {_DONOR: _PER_RECIPIENT},
            id="per-recipient",
        ),
        pytest.param(
            _change(_BY_RECIPIENT, _RECIPIENT, f"{_RECIPIENT}_party_kind"),
            _flows(*_ROWS),
            {_DONOR: {(*key, "party"): stated for key, stated in _PER_RECIPIENT.items()}},
            id="per-recipient-and-its-kind",
        ),
        pytest.param(
            _change(_BY_RECIPIENT, _RECIPIENT, f"{_RECIPIENT}_party_class"),
            _flows(*_ROWS),
            {_DONOR: {(*key, "official"): stated for key, stated in _PER_RECIPIENT.items()}},
            id="per-recipient-and-its-class",
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE)),
            _flows(
                *_ROWS,
                ("dcid:OLD", "dcid:KEN", "2023", 50.0),
                ("dcid:GAVI", "dcid:KEN", "2023", 8.0),
                ("dcid:NEW", "dcid:KEN", "2026", 6.0),
            ),
            {_DONOR: {(): (_GONE, _CAME)}},
            id="figures-of-other-years-count-nowhere",
        ),
        pytest.param(
            _step(
                "rank",
                _change(_BY_RECIPIENT, _RECIPIENT),
                rank_by=[_RECIPIENT],
                aggregation="sum",
                ascending=True,
                limit=1,
            ),
            _flows(*_ROWS),
            {_DONOR: {("dcid:KEN",): _PER_RECIPIENT["dcid:KEN",]}},
            id="per-recipient-the-ranking-keeps",
        ),
        pytest.param(
            _change(_sum(_BY_RECIPIENT)),
            _flows(*_ROWS),
            {_DONOR: {(): (_GONE, _CAME)}},
            id="a-sum-of-sums",
        ),
        pytest.param(
            _change(
                _sum(
                    _step(
                        "filter",
                        _BY_RECIPIENT,
                        predicates=[
                            {
                                "kind": "category_match",
                                "column": _RECIPIENT,
                                "values": ["dcid:NGA"],
                            }
                        ],
                    )
                )
            ),
            _flows(*_ROWS),
            {_DONOR: {(): (_PER_RECIPIENT["dcid:NGA",])}},
            id="a-sum-of-the-sums-a-filter-keeps",
        ),
        pytest.param(
            _sum(_change(_BY_RECIPIENT, _RECIPIENT)),
            _flows(*_ROWS),
            {_DONOR: _PER_RECIPIENT},
            id="a-total-of-the-changes",
        ),
        pytest.param(
            _sum(_KENYA_CHANGE),
            _flows(*_ROWS),
            {_DONOR: {("dcid:KEN",): _PER_RECIPIENT["dcid:KEN",]}},
            id="a-total-of-the-changes-a-filter-keeps",
        ),
        pytest.param(
            _step(
                "compare",
                _change(_BY_RECIPIENT, _RECIPIENT),
                left_entity={_RECIPIENT: "dcid:NGA"},
                right_entity={_RECIPIENT: "dcid:TCD"},
            ),
            _flows(*_ROWS, *_STEADY),
            {_DONOR: {("dcid:NGA",): _PER_RECIPIENT["dcid:NGA",]}},
            id="the-changes-of-the-two-recipients-compared",
        ),
        pytest.param(
            {
                "op_spec": {
                    "verb": "share_of",
                    "parameters": {"numerator_by": [_RECIPIENT]},
                },
                "inputs": {
                    "frame_ref": _KENYA_CHANGE,
                    "denominator_frame_ref": _change(_BY_RECIPIENT, _RECIPIENT),
                },
            },
            _flows(*_ROWS),
            {_DONOR: _PER_RECIPIENT},
            id="a-filtered-change-over-the-total-of-all",
        ),
        *(
            pytest.param(
                {
                    "op_spec": {"verb": verb, "parameters": {"numerator_by": by}},
                    "inputs": {"frame_ref": _BOTH_CHANGES, "denominator_frame_ref": below},
                },
                _flows(*_ROWS, *_REGION, kinds={"dcid:AFR": "total"}),
                {_DONOR: _PER_RECIPIENT},
                id=f"{verb}-without-the-total-its-{side}-dropped",
            )
            for verb, side, by, below in (
                ("quotient_of", "numerator", [], _KENYA_CHANGE),
                ("share_of", "denominator", [_RECIPIENT], _BOTH_CHANGES),
            )
        ),
    ],
)
def test_a_change_states_the_members_with_a_figure_in_one_year(
    tree: dict[str, Any], frame: Frame, stated: dict[str, Any]
) -> None:
    entries = _entries(tree, frame)

    assert entries is not None
    assert {entry.role: _stated(entry) for entry in entries} == stated


@pytest.mark.parametrize(
    ("tree", "frame"),
    [
        pytest.param(_change(_ROOT_NODE, _DONOR, _RECIPIENT), _flows(*_ROWS), id="no-sum"),
        pytest.param(_sum(_ROOT_NODE), _flows(*_ROWS), id="no-change"),
        pytest.param(
            _change(_BY_RECIPIENT, f"{_RECIPIENT}_party_kind"),
            _flows(*_ROWS, kinds={"dcid:NGA": "residual"}),
            id="entities-the-sum-did-not-group-by",
        ),
        pytest.param(
            _change(_step("aggregate", _ROOT_NODE, aggregation="mean", group_by=["time_period"])),
            _flows(*_ROWS),
            id="a-mean",
        ),
        pytest.param(
            _change(_sum(_ROOT_NODE)),
            Frame.build(
                role_keys=["observationAbout"],
                rows=[
                    {
                        "stat_var": "dcid:X",
                        "observationAbout": place,
                        "time_period": year,
                        "value": 1.0,
                    }
                    for place, year in (
                        ("dcid:KEN", "2024"),
                        ("dcid:KEN", "2025"),
                        ("dcid:A", "2024"),
                    )
                ],
            ),
            id="places-of-no-stated-type",
        ),
    ],
)
def test_nothing_is_stated_where_the_rows_do_not_show_the_members(
    tree: dict[str, Any], frame: Frame
) -> None:
    assert _entries(tree, frame) is None


def test_two_changes_of_one_total_are_one_entry_with_its_totals_and_roots() -> None:
    joined = {
        "op_spec": {"verb": "join", "parameters": {"join_keys": [_RECIPIENT]}},
        "inputs": {
            "frame_ref": _change(_BY_RECIPIENT, _RECIPIENT),
            "right_frame_ref": _change(_BY_RECIPIENT, _RECIPIENT, change="relative"),
        },
    }

    entries = _entries(joined, _flows(*_ROWS))

    assert entries is not None
    (entry,) = entries
    totals = {group.key[_RECIPIENT]: (group.value_start, group.value_end) for group in entry.groups}
    assert totals == {"dcid:KEN": (130.0, 65.0), "dcid:NGA": (30.0, 25.0)}
    assert entry.unit == "dcid:USDollar"
    assert entry.roots == [_READ]


@pytest.mark.parametrize(
    ("later", "newest_year", "end_is_latest"),
    [
        pytest.param((), 2025, True, id="the-newest-year"),
        pytest.param((), 2026, False, id="a-window-whose-dataset-has-a-later-year"),
        pytest.param(("2026",), 2025, True, id="a-later-year-the-source-does-not-report"),
        pytest.param((), 2024, False, id="a-window-past-the-last-year-reported"),
        pytest.param((), None, False, id="unknown"),
    ],
)
def test_the_end_is_latest_by_the_years_the_source_reports_not_those_read(
    later: tuple[str, ...], newest_year: int | None, end_is_latest: bool
) -> None:
    rows = [*_ROWS, *(("dcid:USA", "dcid:KEN", year, 1.0) for year in later)]

    entries = _entries(_change(_sum(_ROOT_NODE)), _flows(*rows), newest_year=newest_year)

    assert entries is not None
    assert [entry.end_is_latest for entry in entries] == [end_is_latest]


@pytest.mark.parametrize(
    ("purposes", "stated"),
    [(["health", "education"], False), (["education"], None)],
    ids=["every-variable", "one-of-two"],
)
def test_a_year_that_may_be_that_of_a_variable_not_read_is_not_stated(
    purposes: list[str], stated: bool | None
) -> None:
    """The sources report 2026 for one of the two purposes, which only the caller knows."""
    kind = f"{_DONOR}_party_kind"
    frame = Frame.build(
        role_keys=["stat_var_purpose", _DONOR, kind],
        rows=[
            {
                "stat_var": "dcid:X",
                "stat_var_purpose": purpose,
                "time_period": year,
                "value": 1.0,
                _DONOR: donor,
                kind: "party",
            }
            for purpose in ("health", "education")
            for donor, year in (("dcid:A", "2024"), ("dcid:A", "2025"), ("dcid:B", "2024"))
        ],
    )
    kept = {"kind": "category_match", "column": "stat_var_purpose", "values": purposes}

    entries = _entries(
        _change(_sum(_step("filter", _ROOT_NODE, predicates=[kept]))), frame, newest_year=2026
    )

    assert entries
    assert entries[0].end_is_latest is stated
    assert ("end_is_latest" in entries[0].model_dump(mode="json")) == (stated is not None)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            (("dcid:GAVI", "dcid:KEN", "2024", 1e308), ("dcid:OPEC", "dcid:KEN", "2024", 1e308)),
            id="over-two-members",
        ),
        pytest.param(
            (("dcid:GAVI", "dcid:KEN", "2024", 1e308), ("dcid:GAVI", "dcid:NGA", "2024", 1e308)),
            id="over-one-members-rows",
        ),
    ],
)
def test_a_one_year_amount_past_the_float_range_is_refused(rows: tuple[_Row, ...]) -> None:
    """The totals compared are finite, since the donor of both years offsets the others."""
    steady = (("dcid:USA", "dcid:KEN", "2024", -1e308), ("dcid:USA", "dcid:KEN", "2025", 1.0))

    with pytest.raises(AnalysisRefused) as refused:
        _entries(_change(_sum(_ROOT_NODE)), _flows(*rows, *steady))

    assert refused.value.code == "non_finite_result"


def test_a_change_counts_the_groups_it_compares_beside_those_with_a_one_year_member() -> None:
    steady = [
        ("dcid:USA", recipient, year, 9.0)
        for recipient in ("dcid:MLI", "dcid:TCD")
        for year in ("2024", "2025")
    ]

    entries = _entries(_change(_BY_RECIPIENT, _RECIPIENT), _flows(*_ROWS, *steady))

    assert entries is not None
    (entry,) = entries
    assert (entry.groups_compared, len(entry.groups), entry.groups_omitted) == (4, 2, 0)


def test_a_cut_list_keeps_the_groups_whose_change_the_missing_years_weigh_on_most() -> None:
    count = MAX_GROUPS + 5
    rows = [
        row
        for n in range(count)
        for row in (
            ("dcid:USA", f"dcid:R{n:03}", "2024", 1000.0),
            ("dcid:USA", f"dcid:R{n:03}", "2025", 500.0),
            ("dcid:GAVI", f"dcid:R{n:03}", "2024", float(n + 1)),
        )
    ]

    entries = _entries(_change(_BY_RECIPIENT, _RECIPIENT), _flows(*rows))

    assert entries is not None
    (entry,) = entries
    assert entry.groups_omitted == 5
    assert [group.key[_RECIPIENT] for group in entry.groups] == [
        f"dcid:R{n:03}" for n in reversed(range(5, count))
    ]
