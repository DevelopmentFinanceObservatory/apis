"""Every verb reads `reporting_organisation`, the member provenance that reported a row of a
declared dataset, as an attribute: it names no entity, an output row keeps the member its input
rows share and has a null value where it folds rows of two members, and a join's row keeps its
side's member. A frame without the column builds an output without it.

The root is a two-member Ledger: `dataset/Ledger` has the observation groups of `provenance/LedgerNorth`
and `provenance/LedgerSouth`, one member per provider.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN

from dfo_analysis_engine.kernel.columnar import reporter_sets
from dfo_analysis_engine.paired_verbs.paired import run_paired_sum_of
from dfo_analysis_engine.paired_verbs.quotient_of import run_quotient_of
from dfo_analysis_engine.paired_verbs.share_of import run_share_of
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.anchor import latest_period
from dfo_analysis_engine.run.calls import admit
from dfo_analysis_engine.spec.op_spec import PairingPopulation, RootPopulation
from dfo_analysis_engine.verbs.aggregate import UnknownGroupByColumnError, run_aggregate
from dfo_analysis_engine.verbs.compare import run_compare
from dfo_analysis_engine.verbs.filter import run_filter
from dfo_analysis_engine.verbs.growth import run_growth
from dfo_analysis_engine.verbs.join import run_join
from dfo_analysis_engine.verbs.rank import run_rank
from dfo_analysis_engine.verbs.sum_of import run_sum_of

_LEDGER = "dataset/Ledger"
_NORTH = "provenance/LedgerNorth"
_SOUTH = "provenance/LedgerSouth"
_MEMBER_OF = {"dcid:A": _NORTH, "dcid:B": _SOUTH}


def _root(
    stat_var: str = "dcid:X", *, members: bool = True, member_of: dict[str, str] = _MEMBER_OF
) -> Frame:
    """A root over the Ledger, as the observation read builds one, each provider's rows reported
    by its `member_of` member, or, without `members`, the same rows of a plain table, which
    have no member column."""
    donors, periods, values = [], [], []
    for donor in _MEMBER_OF:
        for period, value in (("2020", 1.0), ("2021", 2.0)):
            donors.append(donor)
            periods.append(period)
            values.append(value)
    count = len(donors)
    columns: dict[str, list[object]] = {
        "stat_var": [stat_var] * count,
        "donor": donors,
        "time_period": periods,
        "value": values,
        "unit": ["dcid:USDollar"] * count,
        "provenance": [_LEDGER if members else "provenance/Plain"] * count,
    }
    if members:
        columns[REPORTING_ORGANISATION_COLUMN] = [member_of[donor] for donor in donors]
    return build_frame_from_arrow(pa.table(columns), role_keys=["donor"])


def _members(frame: Frame) -> list[object]:
    return frame.table.column(REPORTING_ORGANISATION_COLUMN).to_pylist()


def _members_by_donor(frame: Frame) -> dict[str, object]:
    return dict(
        zip(
            frame.table.column("donor").to_pylist(),
            _members(frame),
            strict=True,
        )
    )


_A, _B = {"donor": "dcid:A"}, {"donor": "dcid:B"}

# Each verb over the Ledger root, and the member every output row has: the provider's
# where a row reads one provider's rows, and null where it reads both providers'.
_VERBS: dict[str, tuple[Callable[[Frame], Frame], list[object] | dict[str, object]]] = {
    "filter": (lambda f: run_filter(f, predicates=[]).frame, [_NORTH, _NORTH, _SOUTH, _SOUTH]),
    "aggregate": (
        lambda f: run_aggregate(f, group_by=["donor"], aggregation="sum").frame,
        _MEMBER_OF,
    ),
    "rank": (
        lambda f: (
            run_rank(
                f,
                rank_by=["donor"],
                aggregation="sum",
                window_start=None,
                window_end=None,
                ascending=False,
            ).frame
        ),
        _MEMBER_OF,
    ),
    "rank per period": (
        lambda f: (
            run_rank(
                f,
                rank_by=["donor"],
                aggregation="sum",
                window_start=None,
                window_end=None,
                ascending=False,
                per_period=True,
            ).frame
        ),
        [_NORTH, _NORTH, _SOUTH, _SOUTH],
    ),
    "growth": (
        lambda f: run_growth(f, window_start="2020", window_end="2021", entity_by=["donor"]).frame,
        _MEMBER_OF,
    ),
    "compare across members": (
        lambda f: run_compare(f, f, stat_var="dcid:X", left_entity=_A, right_entity=_B).frame,
        [None, None],
    ),
    "sum_of within a member": (
        lambda f: run_sum_of(f, f, stat_var="dcid:X", left_entity=_A, right_entity=_A).frame,
        [_NORTH, _NORTH],
    ),
    "share_of over every member": (
        lambda f: (
            run_share_of(f, f, stat_var="dcid:X", numerator_entity=_A, denominator_entity={}).frame
        ),
        [None, None],
    ),
    "share_of within a member": (
        lambda f: (
            run_share_of(f, f, stat_var="dcid:X", numerator_entity=_B, denominator_entity=_B).frame
        ),
        [_SOUTH, _SOUTH],
    ),
    "quotient_of keyed by donor": (
        lambda f: (
            run_quotient_of(
                f,
                f,
                stat_var="dcid:X",
                numerator_entity={},
                denominator_entity={},
                numerator_by=["donor"],
                denominator_by={"donor": "donor"},
            ).frame
        ),
        [_NORTH, _NORTH, _SOUTH, _SOUTH],
    ),
    "paired sum_of": (
        lambda f: (
            run_paired_sum_of(
                f, f, stat_var="dcid:X", on={"donor": "donor"}, left_entity={}, right_entity={}
            ).frame
        ),
        [_NORTH, _NORTH, _SOUTH, _SOUTH],
    ),
}


@pytest.mark.parametrize("verb", list(_VERBS))
def test_a_verb_over_a_ledger_root_carries_each_row_s_shared_member(verb: str) -> None:
    run, expected = _VERBS[verb]

    output = run(_root())

    assert (
        REPORTING_ORGANISATION_COLUMN not in output.columns[: output.columns.index("time_period")]
    )
    if isinstance(expected, dict):
        assert _members_by_donor(output) == expected
    else:
        assert _members(output) == expected


@pytest.mark.parametrize("verb", list(_VERBS))
def test_a_verb_over_a_plain_table_writes_no_member_column(verb: str) -> None:
    run, _ = _VERBS[verb]

    assert REPORTING_ORGANISATION_COLUMN not in run(_root(members=False)).columns


@pytest.mark.parametrize(
    ("group_by", "expected"),
    [((), [None]), (("donor",), [_NORTH, _SOUTH]), (("time_period",), [None, None])],
)
def test_an_aggregate_keeps_a_member_only_within_it(
    group_by: tuple[str, ...], expected: list[object]
) -> None:
    output = run_aggregate(_root(), group_by=group_by, aggregation="sum").frame

    assert _members(output) == expected


def test_the_member_column_keys_no_group() -> None:
    with pytest.raises(UnknownGroupByColumnError) as raised:
        run_aggregate(_root(), group_by=[REPORTING_ORGANISATION_COLUMN], aggregation="sum")

    assert raised.value.columns == (REPORTING_ORGANISATION_COLUMN,)


@pytest.mark.parametrize(
    ("right", "expected_right"),
    [
        (_root("dcid:Y", member_of={"dcid:A": _SOUTH, "dcid:B": _NORTH}), [_SOUTH, _NORTH]),
        (_root("dcid:Y", members=False), [None, None]),
    ],
    ids=["other members", "plain table"],
)
def test_a_join_row_keeps_its_own_side_s_member(right: Frame, expected_right: list[object]) -> None:
    output = run_join(_root(), right).frame

    members: dict[tuple[str, str], set[object]] = {}
    for stat_var, donor, member in zip(
        output.table.column("stat_var").to_pylist(),
        output.table.column("donor").to_pylist(),
        _members(output),
        strict=True,
    ):
        members.setdefault((stat_var, donor), set()).add(member)
    assert members == {
        ("dcid:X", "dcid:A"): {_NORTH},
        ("dcid:X", "dcid:B"): {_SOUTH},
        ("dcid:Y", "dcid:A"): {expected_right[0]},
        ("dcid:Y", "dcid:B"): {expected_right[1]},
    }


def test_a_series_two_members_report_in_turn_is_one_series_to_the_rolling_anchor() -> None:
    """Provider A's 2021 row is North's and its 2022 row South's: one observation group ending in 2022, so the
    anchor at 2022 does not leave any observation group out."""
    spec = "spec_" + "0" * 32
    table = pa.table(
        {
            "stat_var": ["dcid:X"] * 4,
            "donor": ["dcid:A", "dcid:A", "dcid:B", "dcid:B"],
            "time_period": ["2021", "2022", "2021", "2022"],
            "value": [1.0, 2.0, 3.0, 4.0],
            "unit": ["dcid:USDollar"] * 4,
            "provenance": [_LEDGER] * 4,
            REPORTING_ORGANISATION_COLUMN: [_NORTH, _SOUTH, _NORTH, _NORTH],
        }
    )
    root = admit(build_frame_from_arrow(table, role_keys=["donor"]), content_version="v1")

    anchor = latest_period([RootPopulation(spec_id=spec)], [(spec, root)])

    assert anchor.period == "2022"
    assert anchor.left_out == ()


@pytest.mark.parametrize(
    ("first", "latest"),
    [("2023", {"keys": {"donor": "donor"}, "latest_periods": ["2024", "2022"]}), ("2022", {})],
    ids=["no-common-year", "one-of-three-donors-shares-a-year"],
)
def test_a_pair_with_no_latest_period_states_the_latest_of_each_side_where_they_share_none(
    first: str, latest: dict[str, Any]
) -> None:
    def root(*years: tuple[str, str]) -> Any:
        table = pa.table(
            {
                "stat_var": ["dcid:X"] * len(years),
                "donor": [donor for donor, _ in years],
                "time_period": [year for _, year in years],
                "value": [1.0] * len(years),
                "unit": ["dcid:USDollar"] * len(years),
            }
        )
        return admit(build_frame_from_arrow(table, role_keys=["donor"]), content_version="v1")

    left, right = ("spec_" + digit * 32 for digit in "01")
    donors = ("dcid:A", "dcid:B", "dcid:C")
    roots = [
        (left, root(("dcid:A", first), *((donor, "2024") for donor in donors))),
        (right, root(*((donor, year) for donor in donors for year in ("2021", "2022")))),
    ]
    sides = tuple((RootPopulation(spec_id=spec),) for spec in (left, right))

    with pytest.raises(AnalysisRefused) as refused:
        latest_period([PairingPopulation(pair=sides, keys={"donor": "donor"})], roots)

    # A client of version 1 reads this detail to tell that the data cannot meet the request.
    assert refused.value.refusal.fix == {"detail": "no_qualifying_period", **latest}
    assert "no period is held by at least 1/2 of the series" in refused.value.refusal.message


@pytest.mark.parametrize(
    ("left", "right", "states"),
    [
        (
            [("A", "2024", "X"), ("B", "2022", "X")],
            [("A", "2022", "X"), ("B", "2024", "X")],
            {
                "keys": {"donor": "donor"},
                "latest_periods": ["2024", "2024"],
                "latest_shared_period": "2024",
            },
        ),
        # The donor has 2022 on both sides, though under half of its variables on the left do.
        ([("A", "2024", "X"), ("A", "2024", "Y"), ("A", "2022", "Z")], [("A", "2022", "X")], {}),
    ],
    ids=["unlike-donors", "under-half-of-one-donor"],
)
def test_a_pair_whose_sides_have_a_year_in_common_is_not_said_to_have_none(
    left: list[tuple[str, str, str]], right: list[tuple[str, str, str]], states: dict[str, Any]
) -> None:
    specs = ("spec_" + "0" * 32, "spec_" + "1" * 32)
    roots = []
    for spec, rows in zip(specs, (left, right), strict=True):
        table = pa.table(
            {
                "stat_var": [f"dcid:{variable}" for *_, variable in rows],
                "donor": [f"dcid:{donor}" for donor, *_ in rows],
                "time_period": [year for _, year, _ in rows],
                "value": [1.0] * len(rows),
                "unit": ["dcid:USDollar"] * len(rows),
            }
        )
        frame = build_frame_from_arrow(table, role_keys=["donor"])
        roots.append((spec, admit(frame, content_version="v1")))
    sides = tuple((RootPopulation(spec_id=spec),) for spec in specs)

    with pytest.raises(AnalysisRefused) as refused:
        latest_period([PairingPopulation(pair=sides, keys={"donor": "donor"})], roots)

    assert refused.value.refusal.fix == {"detail": "no_qualifying_period", **states}


# `reporters_summed`: the most overlapping reporters one output value adds together. Provider A's
# 2022 row is North's 100 and provider B's South's 80, so a total over both providers adds two
# members' accounts.
_OVERLAPPING = frozenset({_NORTH, _SOUTH})


def _overlap_root(member_of: dict[str, str] = _MEMBER_OF, *, over_years: bool = False) -> Frame:
    """The overlap root, or, `over_years`, its two rows as provider A's 2021 and 2022 rows, each
    reported by the member reporting it on the overlap root."""
    table = pa.table(
        {
            "stat_var": ["dcid:X"] * 2,
            "donor": ["dcid:A"] * 2 if over_years else ["dcid:A", "dcid:B"],
            "time_period": ["2021", "2022"] if over_years else ["2022"] * 2,
            "value": [100.0, 80.0],
            "unit": ["dcid:USDollar"] * 2,
            "provenance": [_LEDGER] * 2,
            REPORTING_ORGANISATION_COLUMN: [member_of["dcid:A"], member_of["dcid:B"]],
        }
    )
    return build_frame_from_arrow(table, role_keys=["donor"])


def test_a_sum_over_two_overlapping_members_counts_both() -> None:
    result = run_aggregate(
        _overlap_root(), group_by=(), aggregation="sum", overlapping_reporters=_OVERLAPPING
    )

    assert result.frame.table.column("value").to_pylist() == [180.0]
    assert result.reporters_summed == 2
    assert reporter_sets(result.summed_reporters) == {_OVERLAPPING}


@pytest.mark.parametrize(
    ("overlapping", "member_of", "aggregation"),
    [
        (frozenset(), _MEMBER_OF, "sum"),
        (frozenset({"provenance/Elsewhere"}), _MEMBER_OF, "sum"),
        (frozenset({_NORTH}), _MEMBER_OF, "sum"),
        (_OVERLAPPING, {"dcid:A": _NORTH, "dcid:B": _NORTH}, "sum"),
        (_OVERLAPPING, _MEMBER_OF, "mean"),
    ],
    ids=["no set", "members outside the set", "one member in the set", "one member", "mean"],
)
def test_a_total_adding_fewer_than_two_overlapping_members_counts_none(
    overlapping: frozenset[str], member_of: dict[str, str], aggregation: str
) -> None:
    result = run_aggregate(
        _overlap_root(member_of),
        group_by=(),
        aggregation=aggregation,
        overlapping_reporters=overlapping,
    )

    assert result.reporters_summed == 0
    assert reporter_sets(result.summed_reporters) == frozenset()


def test_a_sum_kept_within_each_member_counts_none() -> None:
    result = run_aggregate(
        _overlap_root(), group_by=("donor",), aggregation="sum", overlapping_reporters=_OVERLAPPING
    )

    assert result.reporters_summed == 0


def test_sum_of_across_two_roots_of_different_members_counts_both() -> None:
    north, south = _overlap_root(), _overlap_root({"dcid:A": _SOUTH, "dcid:B": _SOUTH})

    result = run_sum_of(
        north,
        south,
        stat_var="dcid:X",
        left_entity=_A,
        right_entity=_A,
        overlapping_reporters=_OVERLAPPING,
    )

    assert [entry.value for entry in result.period_sums] == [200.0]
    assert result.reporters_summed == 2
    assert reporter_sets(result.summed_reporters) == {_OVERLAPPING}
    same = run_sum_of(
        north,
        north,
        stat_var="dcid:X",
        left_entity=_A,
        right_entity=_A,
        overlapping_reporters=_OVERLAPPING,
    )
    assert same.reporters_summed == 0


# Each other adding verb over the overlap root, adding both providers' rows into one value.
_ADDING: dict[str, Callable[[Frame, frozenset[str]], Any]] = {
    "rank under sum": lambda f, o: run_rank(
        _overlap_root(over_years=True),
        rank_by=["donor"],
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
        overlapping_reporters=o,
    ),
    "paired sum_of": lambda f, o: run_paired_sum_of(
        f,
        _overlap_root({"dcid:A": _SOUTH, "dcid:B": _NORTH}),
        stat_var="dcid:X",
        on={"donor": "donor"},
        left_entity={},
        right_entity={},
        overlapping_reporters=o,
    ),
    "share_of over every member": lambda f, o: run_share_of(
        f,
        f,
        stat_var="dcid:X",
        numerator_entity=_A,
        denominator_entity={},
        overlapping_reporters=o,
    ),
    "quotient_of over every member": lambda f, o: run_quotient_of(
        f,
        f,
        stat_var="dcid:X",
        numerator_entity={},
        denominator_entity={},
        overlapping_reporters=o,
    ),
}


@pytest.mark.parametrize("verb", list(_ADDING))
def test_every_adding_verb_counts_the_overlapping_members_it_adds(verb: str) -> None:
    """Each counts North and South on the value adding both, and names them as the set the
    count rests on."""
    run = _ADDING[verb]
    declared, undeclared = run(_overlap_root(), _OVERLAPPING), run(_overlap_root(), frozenset())

    assert (declared.reporters_summed, undeclared.reporters_summed) == (2, 0)
    assert (
        reporter_sets(declared.summed_reporters),
        reporter_sets(undeclared.summed_reporters),
    ) == ({_OVERLAPPING}, set())
