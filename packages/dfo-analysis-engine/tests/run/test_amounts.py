"""What the values of an evaluation count twice (`Evaluation.counted_twice.found`)."""

from __future__ import annotations

import dataclasses
import json
import random
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from itertools import chain, combinations
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from known_rules import KnownRules

from dfo_analysis_engine.identity.identity import canonicalize_op_spec
from dfo_analysis_engine.kernel.memberships import (
    AddedOverYears,
    Amounts,
    AtOneDate,
    Checked,
    CountedRows,
    CountedTwice,
    Cut,
    Divisors,
    Memberships,
    PartOfNoWhole,
    PassesOn,
    Pays,
    PlaceOverlap,
    PlacesNotTold,
    ReadFailed,
    SeriesFacts,
    SeriesRelated,
    SeriesRelation,
    ShareFault,
)
from dfo_analysis_engine.kernel.party_totals import PartyCells, TotalGap
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run import checked_calls, shared_amounts
from dfo_analysis_engine.run.amounts import (
    NOT_KNOWN,
    Feed,
    added_over_years,
    counted_twice,
    fed,
    onto,
    part_of_no_whole,
    summed_from,
)
from dfo_analysis_engine.run.evaluate import Evaluation, Policy, RootFrame, evaluate
from dfo_analysis_engine.run.shared_amounts import Added, SeriesCheck
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import OpSpecRequestAdapter

_W, _A, _EAST, _K, _U, _N, _F = "Earth", "africa", "EasternAfrica", "KEN", "UGA", "NGA", "FRA"
_DAC, _G7, _GERMANY = "DACCountriesTotal", "GroupOfSeven", "DEU"
_BANK, _OFFICIAL = "WorldBank", "DACOfficialDonors"
_DONORS = "financingProvider"
_GROUPS = {
    _W: {_K, _U, _N, _F, _GERMANY},
    _A: {_K, _U, _N},
    _EAST: {_K, _U},
    _DAC: {_F, _GERMANY, "NLD"},
    _G7: {_F, _GERMANY},
    _OFFICIAL: {_F, _GERMANY, "NLD", _BANK},
}
_ONE = FrameRef(spec_id="spec_" + "1" * 32, content_version="cv_" + "1" * 32)
_OTHER = FrameRef(spec_id="spec_" + "2" * 32, content_version="cv_" + "2" * 32)


def _inside(ref: str) -> set[str]:
    return _GROUPS.get(ref, {ref})


def _shared(one: str, other: str) -> str | None:
    """The one of the two that the other includes, or a country in both."""
    mine, theirs = _inside(one), _inside(other)
    if mine <= theirs:
        return one
    return other if theirs <= mine else min(mine & theirs, default=None)


def _overlaps(refs: Collection[str]) -> list[PlaceOverlap]:
    pairs = combinations(sorted(refs), 2)
    return [
        PlaceOverlap(places=(one, other), shared=shared)
        for one, other in pairs
        if (shared := _shared(one, other)) is not None
    ]


def _left_over(
    role: str, one: str, other: str, taken: Collection[str], period: str | None
) -> str | None:
    left = (_inside(one) & _inside(other)).difference(*(_inside(ref) for ref in taken))
    return min(left, default=None)


_KNOWN = Memberships(
    parties=lambda ref: frozenset(_GROUPS[ref]) if ref in _GROUPS else None,
    places=_overlaps,
    party=lambda role, ref, period, provenance: PartyCells(
        kind="total" if ref in _GROUPS else "party"
    ),
    left_over=_left_over,
    may_meet=lambda role, one, other: bool(_inside(one) & _inside(other)),
    series=None,
    single=lambda role, ref: False,
    inside=lambda role, ref, total: False,
)


_EITHER = (True, True)


def _knowing(**known: Any) -> Memberships:
    """`_KNOWN` with `known`, of which the fields of `SeriesFacts` make one. Where a test gives some
    of those alone, two series share nothing, no donor passes money on and no stock is held."""
    facts: dict[str, Any] = {
        "relate": lambda one, other: SeriesRelated(
            SeriesRelation.EQUAL if one == other else SeriesRelation.APART
        ),
        "relate_sums": lambda ones, others: SeriesRelated(
            SeriesRelation.NOT_KNOWN, gives=_EITHER, core=_EITHER, imputes=_EITHER
        ),
        "passes_on": lambda donor: PassesOn.NO,
        "receives_core": lambda recipient, donor: False,
        "gives_bilaterally": lambda donor: False,
        "funds": lambda donor, passer, period: Pays.NOT_KNOWN,
        "counts_payment": lambda *asked: False,
        "at_one_date": lambda ref: AtOneDate.NO,
        "part_of": lambda party: (),
    }
    given = {name: known.pop(name) for name in facts if name in known}
    series = SeriesFacts(**{**facts, **given}) if given else None
    return dataclasses.replace(_KNOWN, series=series, **known)


_NO_ROLES = {
    "stat_var",
    "time_period",
    "value",
    "unit",
    "status",
    "measurementMethod",
    "provenance",
}


def _built(table: pa.Table) -> Frame:
    table = table.drop_columns([name for name in table.column_names if name == "status"])
    roles = [name for name in table.column_names if name not in _NO_ROLES]
    return build_frame_from_arrow(table, role_keys=roles)


def _frame(rows: list[dict[str, Any]]) -> Frame:
    texts = [name for name in rows[0] if name not in ("unit", "value")]
    cells = {name: pa.array([row[name] for row in rows], pa.string()) for name in texts}
    units = pa.array([row.get("unit", "USDollar") for row in rows], pa.string())
    values = pa.array([row["value"] for row in rows], pa.float64())
    return _built(pa.table({**cells, "unit": units, "value": values}))


def _places(*rows: tuple[Any, ...]) -> Frame:
    """The figures of places, each `(place, value)` or `(place, value, year)`."""
    return _frame(
        [
            {
                "stat_var": "dcid:Aid",
                "observationAbout": place,
                "stat_var_gender": "Female",
                "time_period": year[0] if year else "2021",
                "value": value,
            }
            for place, value, *year in rows
        ]
    )


def _flows(*rows: tuple[str, float], **more: str) -> Frame:
    """The aid of donors to Kenya, each `(donor, value)`."""
    return _frame(
        [
            {
                "stat_var": "dcid:Aid",
                "financingProvider": donor,
                "financingProvider_party_kind": "total" if donor in _GROUPS else "party",
                "financingRecipient": _K,
                "time_period": "2021",
                **more,
                "value": value,
            }
            for donor, value in rows
        ]
    )


def _step(verb: str, *inputs: Any, **parameters: Any) -> dict[str, Any]:
    second = "denominator_frame_ref" if verb in ("share_of", "quotient_of") else "right_frame_ref"
    slots = dict(zip(("frame_ref", second), inputs, strict=False))
    pair = {"spec_id": _ONE.spec_id, "content_version": _ONE.content_version}
    op_spec = OpSpecRequestAdapter.validate_python(
        {"verb": verb, **parameters, **dict.fromkeys(slots, pair)}
    )
    return {"op_spec": json.loads(canonicalize_op_spec(op_spec)), "inputs": slots}


def _total(data: Any, aggregation: str = "sum", by: str = "time_period") -> dict[str, Any]:
    return _step("aggregate", data, aggregation=aggregation, group_by=[by])


def _kept(data: Any, column: str, *values: str) -> dict[str, Any]:
    predicate = {"kind": "category_match", "column": column, "values": list(values)}
    return _step("filter", data, predicates=[predicate])


_ROOT, _SECOND = {"root": 0}, {"root": 1}


def _only(*places: str, root: Mapping[str, int] = _ROOT) -> dict[str, Any]:
    return _total(_kept(root, "observationAbout", *places))


def _both(one: Any, other: Any) -> dict[str, Any]:
    return _step("sum_of", one, other)


def _less(one: Any, other: Any) -> dict[str, Any]:
    """`compare` gives its right side less its left."""
    return _step("compare", other, one)


def _run(
    tree: Any, *frames: Frame, by_members: bool = False, unmade: bool = False, **known: Any
) -> Evaluation:
    """The evaluation of `tree`. With no `unmade`, each of its checks was made."""
    memberships = _knowing(**known)
    roots = {
        at: RootFrame(ref=ref, frame=frame)
        for at, (ref, frame) in enumerate(zip((_ONE, _OTHER), frames, strict=False))
    }
    policy = Policy(
        memberships=memberships,
        rules=KnownRules() if by_members else None,
        coverage_floor=0.0,
    )
    result = evaluate(tree, roots, policy=policy)
    checks = (result.counted_twice, result.added_over_years, result.part_of_no_whole)
    assert unmade or all(each.found is not None or each.cut is None for each in checks)
    return result


def _values(evaluation: Evaluation) -> list[float]:
    return evaluation.frame.table.column("value").to_pylist()


_TREE_PLACES = (_W, _A, _K, _N, _EAST, _F)


@pytest.mark.parametrize(
    ("tree", "named"),
    [
        (_both(_only(_W), _only(_K)), {_W, _K}),
        (_both(_only(_W), _only(_K, root=_SECOND)), {_W, _K}),
        (_both(_only(_K), _only(_N)), None),
        (_both(_only(_K, _N), _only(_K)), {_K}),
        (_both(_only(_K, _N), _only(_K, _N)), None),
        (_both(_only(_W), _both(_only(_K), _only(_K))), {_W, _K}),
        (_both(_less(_only(_W), _only(_A)), _only(_K)), None),
        (_both(_only(_K), _less(_only(_W), _only(_A))), None),
        (_both(_less(_only(_W), _only(_K)), _only(_A)), {_W, _A}),
        (_both(_less(_only(_W), _only(_A)), _only(_F)), {_W, _F}),
        (_both(_less(_only(_W), _only(_A)), _only(_W)), {_W}),
        (_less(_both(_only(_W), _only(_K)), _only(_K)), None),
        (_less(_both(_only(_W), _only(_K)), _only(_N)), {_W, _K}),
        (_less(_both(_both(_only(_A), _only(_EAST)), _only(_K)), _only(_W)), {_A, _EAST}),
        (_less(_both(_both(_only(_A), _only(_EAST)), _only(_K, _N)), _only(_W, _K)), None),
        (_both(_only(_A), _both(_less(_only(_A), _only(_W)), _only(_A))), {_A}),
        (_less(_both(_only(_A), _both(_only(_EAST), _only(_EAST))), _only(_W)), None),
        (_less(_only(_N), _less(_only(_K), _only(_W))), {_W, _N}),
        (_less(_only(_W), _only(_K)), None),
    ],
    ids=[
        "a-place-and-its-world",
        "of-two-datasets",
        "two-countries",
        "a-sum-and-a-part-of-it",
        "a-sum-and-itself",
        "a-figure-and-itself-beside-the-world",
        "member-back",
        "member-first",
        "whole-after-member",
        "not-in-what-was-taken",
        "world-again",
        "member-taken-later",
        "another-taken-later",
        "three-times-less-once",
        "three-times-less-twice",
        "one-region-three-times-less-once",
        "a-region-and-a-figure-and-itself-less-both",
        "less-a-difference",
        "a-difference",
    ],
)
def test_a_place_is_counted_as_often_as_it_is_added_less_what_is_taken_away(tree, named):
    data = _places(*((place, float(at + 1)) for at, place in enumerate(_TREE_PLACES)))
    found = _run(tree, data, data).counted_twice.found

    assert (found and set(found.refs)) == named


_WORLD_LESS_KENYA = _less(_only(_W), _only(_K))


@pytest.mark.parametrize(
    ("tree", "named"),
    [
        (_less(_WORLD_LESS_KENYA, _only(_K)), {_K}),
        (_less(_WORLD_LESS_KENYA, _only(_EAST)), {_K, _EAST}),
        (_less(_only(_W), _only(_K, _EAST)), {_K, _EAST}),
        (_less(_WORLD_LESS_KENYA, _only(_N)), None),
        (_less(_less(_both(_only(_A), _only(_EAST)), _only(_K, _U)), _only(_K, _U)), None),
        (
            _less(
                _less(_both(_only(_A), _only(_A, root=_SECOND)), _only(_EAST, _N)),
                _only(_EAST, _N, root=_SECOND),
            ),
            None,
        ),
        (_less(_less(_only(_A), _only(_K)), _less(_only(_EAST), _only(_K))), None),
        (_less(_only(_W), _both(_only(_K), _only(_K))), None),
        (_less(_only(_K), _only(_N)), None),
    ],
    ids=[
        "a-place-twice",
        "a-place-and-its-region",
        "both-in-one-sum",
        "two-countries",
        "added-twice-too",
        "one-region-added-twice",
        "two-differences-from-one-place",
        "a-figure-and-itself",
        "a-difference",
    ],
)
def test_a_place_taken_away_twice_is_named_unless_it_is_added_as_often(tree, named):
    places = (*_TREE_PLACES, _U)
    data = _places(*((place, float(at + 1)) for at, place in enumerate(places)))
    found = _run(tree, data, data).counted_twice.found

    assert (found and (set(found.refs), found.taken_away)) == (named and (named, True))


_YEARS = _places((_W, 9.0, "2020"), (_K, 1.0, "2020"), (_K, 2.0, "2021"))
_SHARE = _step("share_of", _kept(_ROOT, "observationAbout", _K), _total(_ROOT))


@pytest.mark.parametrize(
    ("tree", "period"),
    [
        (_total(_ROOT), "2020"),
        (_total(_ROOT, "mean"), "2020"),
        (_kept(_total(_ROOT), "time_period", "2021"), None),
        (_SHARE, "2020"),
        (_kept(_SHARE, "time_period", "2021"), None),
    ],
    ids=["sum", "mean", "the-year-left-out", "divided-by", "divided-by-and-left-out"],
)
def test_only_what_the_values_of_the_last_step_count_is_checked(tree, period):
    found = _run(tree, _YEARS, by_members=True).counted_twice.found

    assert (found and found.period) == period
    assert found is None or (set(found.refs), found.member) == ({_W, _K}, _K)


@pytest.mark.parametrize("verb", ["aggregate", "rank"])
@pytest.mark.parametrize(
    ("uganda", "nigeria", "refs"),
    [(45.0, 200.0, None), (200.0, 45.0, (_U, _U)), (200.0, 200.0, ())],
    ids=["of-another", "its-own", "tied"],
)
def test_a_largest_value_counts_the_place_it_is_taken_from(uganda, nigeria, refs, verb):
    """Aid to Uganda, plus the largest of three countries' aid."""
    by = "stat_var_gender"
    largest = (
        _total(_ROOT, "max", by=by)
        if verb == "aggregate"
        else _step("rank", _ROOT, rank_by=[by], aggregation="max")
    )
    tree = _step("sum_of", largest, _total(_SECOND, by=by), on=[by])
    checked = _run(
        tree,
        _places((_K, 20.0), (_U, uganda), (_N, nigeria)),
        _places((_U, uganda)),
        unmade=refs == (),
    ).counted_twice

    assert (checked.found and checked.found.refs) == (refs or None)
    assert checked.cut == (Cut.LASTING if refs == () else None)


@pytest.mark.parametrize(
    ("africa", "kenya", "found"),
    [
        ({}, {}, False),
        ({"time_period": "2020"}, {}, True),
        ({"stat_var_gender": "Male"}, {"stat_var_gender": "Female"}, True),
        ({"stat_var_gender": "Female"}, {"stat_var_gender": "Female"}, False),
        ({"stat_var": "dcid:Deaths"}, {}, True),
        ({"in_part": True}, {}, False),
    ],
    ids=["alike", "another-year", "another-gender", "one-gender", "another-variable", "in-part"],
)
def test_only_an_amount_of_its_kind_and_year_takes_another_away(africa, kenya, found):
    """The World less Africa, and Kenya. A gender the World's figure does not state is one it
    includes."""

    def added(place: str, side: int, *, taken: bool = False, in_part: bool = False, **own: str):
        cells = {"stat_var": "dcid:Aid", "time_period": "2021", "observationAbout": place}
        cells |= {"stat_var_gender": None}
        schema = pa.schema([(name, pa.string()) for name in cells])
        zero = pa.array([0], pa.int32())
        source = pa.Table.from_pylist([cells | own], schema=schema)
        counted = CountedRows(
            source=source, rows=zero, values=zero, sides=zero, in_part=in_part, taken=taken
        )
        return shared_amounts.Added(counted=counted, cells=zero, sides=pa.array([side], pa.int32()))

    parts = [added(_W, 0), added(_A, 0, taken=True, **africa), added(_K, 1, **kenya)]

    assert (shared_amounts.shared_amount(parts, memberships=_KNOWN) != Checked()) is found


def test_the_overlaps_a_search_takes_of_one_column_are_limited(monkeypatch):
    """A pair read before the limit is still found, and a search that finds none says so."""
    monkeypatch.setattr(shared_amounts, "_MOST_PAIRS", 5)
    read: list[int] = []

    def pairs(*refs: str) -> Any:
        for at in range(100):
            read.append(at)
            yield PlaceOverlap(places=(refs[at % 2], refs[2]), shared=refs[2])

    rows = [(_K, 1.0, "2020"), (_U, 1.0, "2021"), (_W, 1.0, "2022"), (_N, 1.0, "2021")]
    data, tree = _places(*rows), _total(_ROOT, by="stat_var")

    found = _run(tree, data, places=lambda _: pairs(_U, _U, _N)).counted_twice.found
    assert found is not None and set(found.refs) == {_U, _N}
    many = _run(tree, data, places=lambda _: pairs(_K, _K, _W), unmade=True)
    assert many.counted_twice == Checked(cut=Cut.LASTING)
    assert max(read) == 5


def test_two_periods_meet_when_they_have_a_day_in_common():
    months = {"2020": (1, 12), "2020-02": (2, 2), "2021": (13, 24), "2019/2020": (-11, 12)}
    months |= {"2020-12/2021-01": (12, 13), "2021-01": (13, 13), "2020-02-09": (2, 2)}
    met = [frozenset(pair) for pair in shared_amounts._periods_that_meet(list(months))]

    assert len(met) == len(set(met))
    assert set(met) == {
        frozenset((one, other))
        for one, other in combinations(months, 2)
        if months[one][0] <= months[other][1] and months[other][0] <= months[one][1]
    }


def test_a_search_that_would_take_too_long_could_not_be_checked(monkeypatch):
    monkeypatch.setattr(shared_amounts, "_MOST_STEPS", 1)
    data = _places((_W, 9.0), (_A, 5.0), (_K, 1.0))

    result = _run(_both(_only(_W, _K), _only(_A)), data, unmade=True)
    assert result.counted_twice == Checked(cut=Cut.LASTING)


_FOUR = _places(*((ref, 1.0, year) for ref in (_K, _N) for year in ("2020", "2021")))


@pytest.mark.parametrize(
    ("tree", "rows"),
    [
        (
            _step(
                "growth",
                _total(_ROOT),
                window_start="2020",
                window_end="2021",
                entity_by=[],
                change="absolute",
            ),
            4,
        ),
        (_total(_total(_ROOT), "max", by="stat_var"), 4),
        (_step("share_of", _ROOT, _ROOT, numerator_by=["observationAbout"]), 4),
        (_kept(_SHARE, "time_period", "2020", "2021"), 4),
        (_less(_only(_K), _only(_N)), 4),
        (_both(_total(_ROOT), _total(_ROOT)), 8),
    ],
    ids=["growth", "largest", "share", "share-kept", "difference", "added-to-itself"],
)
def test_a_result_is_checked_up_to_the_rows_of_its_largest_sum(tree, rows):
    """An input that two steps' feeds read counts once, as do the two sides of a share, each a sum
    of its own."""
    held = [
        _run(tree, _FOUR, most_rows=most, unmade=True).counted_twice for most in (rows, rows - 1)
    ]

    assert held == [Checked(), Checked(cut=Cut.LASTING)]


@pytest.mark.parametrize("broken", ["amounts", "check", "stored"])
def test_a_check_that_fails_leaves_the_figure_and_tells_the_caller(broken, monkeypatch):
    def fails(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(broken)

    told: list[None] = []
    known: dict[str, Any] = {"failed": lambda: told.append(None)}
    if broken == "amounts":
        monkeypatch.setattr(checked_calls, "fed", fails)
    else:
        known |= {"places" if broken == "check" else "stored": fails}
    result = _run(_total(_ROOT), _places((_W, 9.0), (_K, 1.0)), unmade=True, **known)

    assert result.counted_twice == Checked(cut=Cut.AGAIN)
    assert told and _values(result) == [10.0]


def test_a_sum_over_place_levels_is_added_up_only_by_the_members():
    """Without `Policy.rules` a sum over the levels its frame types is refused."""
    rows = _places((_W, 9.0), (_K, 1.0)).table
    types = pa.array(["Planet", "Country"])
    data = _built(rows.append_column("observationAbout_type", types))

    with pytest.raises(AnalysisRefused) as refused:
        _run(_total(_ROOT), data)
    assert refused.value.refusal.code == RefusalCode.PLACE_LEVELS_MIXED
    result = _run(_total(_ROOT), data, by_members=True)
    assert result.counted_twice.found is not None and set(result.counted_twice.found.refs) == {
        _W,
        _K,
    }


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
@pytest.mark.parametrize(
    ("total", "short"), [(7.0, False), (7.014, True), (50.0, True)], ids=["equal", "near", "far"]
)
def test_a_total_beside_its_members_is_left_out_with_what_the_sum_then_lacks(
    total, short, aggregation
):
    """France and Germany give 7, and a G7 of another amount leaves a gap."""
    result = _run(
        _total(_ROOT, aggregation),
        _flows((_G7, total), (_F, 3.0), (_GERMANY, 4.0)),
        by_members=True,
    )

    assert _values(result) == [7.0 if aggregation == "sum" else 3.5]
    assert result.counted_twice.found is None
    [record] = result.steps[-1].exclusions.records
    assert record.parties == (_G7,)
    gap = TotalGap(
        total=_G7,
        value=total,
        counted=7.0,
        unit="USDollar",
        series="dcid:Aid",
        period="2021",
        beside=(_K,),
        lacking=(total - 7.0) / total,
    )
    assert record.gap == (gap if short else None)


def _by_donor(result: Evaluation) -> set[str]:
    return set(result.frame.table.column(_DONORS).to_pylist())


@pytest.mark.parametrize(
    ("rows", "counted"),
    [
        (((_G7, 5.0), (_DAC, 60.0)), {_DAC}),
        (((_G7, 5.0), (_OFFICIAL, 90.0)), {_G7, _OFFICIAL}),
        (((_OFFICIAL, 90.0), (_F, 3.0)), {_F}),
        (((_DAC, 60.0), (_BANK, 7.0)), {_DAC, _BANK}),
        (((_DAC, 60.0), (_G7, 5.0), (_F, 3.0)), {_F}),
    ],
    ids=["widest-first", "not-known", "not-known-beside-a-party", "apart", "a-member"],
)
def test_one_rule_says_what_counts_whether_a_step_sums_donors_or_lists_them(rows, counted):
    """The members of the official donors are not declared."""

    def members(total: str) -> frozenset[str] | None:
        return None if total == _OFFICIAL else _KNOWN.parties(total)

    known: dict[str, Any] = {"parties": members, "by_members": True}

    total = _run(_total(_ROOT), _flows(*rows), **known)
    shares = _run(_step("share_of", _ROOT, _ROOT, numerator_by=[_DONORS]), _flows(*rows), **known)

    assert _values(total) == [sum(value for donor, value in rows if donor in counted)]
    assert _by_donor(shares) == counted
    assert sum(_values(shares)) == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("cells", "gap"),
    [
        # The members of the third pass their total.
        (
            [
                ({"time_period": "2020"}, ((_DAC, 20.0), (_F, 10.0))),
                ({"time_period": "2019"}, ((_DAC, 60.0), (_F, 3.0))),
                ({}, ((_DAC, 5.0), (_F, 100.0))),
            ],
            ("2019", "dcid:Aid", "USDollar", _DAC, 60.0, 3.0),
        ),
        # The sum reads dollars alone.
        (
            [({}, ((_DAC, 60.0), (_F, 50.0))), ({"unit": "Euro"}, ((_DAC, 9000.0), (_F, 3.0)))],
            ("2021", "dcid:Aid", "USDollar", _DAC, 60.0, 50.0),
        ),
        # Of two variables, the one that lacks the larger share of its total.
        (
            [
                ({"stat_var": "dcid:Loans"}, ((_DAC, 900.0), (_F, 800.0))),
                ({}, ((_DAC, 60.0), (_F, 3.0))),
            ],
            ("2021", "dcid:Aid", "USDollar", _DAC, 60.0, 3.0),
        ),
        ([({}, ((_DAC, -30.0), (_F, -3.0)))], ("2021", "dcid:Aid", "USDollar", _DAC, -30.0, -3.0)),
        # A total of declared members comes before one that lacks more.
        (
            [({}, ((_OFFICIAL, 90.0), (_DAC, 60.0), (_F, 50.0)))],
            ("2021", "dcid:Aid", "USDollar", _DAC, 60.0, 50.0),
        ),
        (
            [({}, ((_OFFICIAL, 90.0), (_F, 50.0)))],
            ("2021", "dcid:Aid", "USDollar", _OFFICIAL, 90.0, None),
        ),
    ],
    ids=["years", "units", "variables", "negative", "declared-first", "not-declared"],
)
def test_the_largest_gap_of_a_sum_is_stated(cells, gap):
    def members(total: str) -> frozenset[str] | None:
        return None if total == _OFFICIAL else _KNOWN.parties(total)

    tables = [_flows(*rows, **more).table for more, rows in cells]
    step = _step(
        "aggregate",
        _ROOT,
        aggregation="sum",
        group_by=["time_period", "stat_var"],
        unit="USDollar",
    )
    result = _run(step, _built(pa.concat_tables(tables)), by_members=True, parties=members)

    [found] = (each.gap for each in result.steps[-1].exclusions.records if each.gap is not None)
    stated = (found.period, found.series, found.unit, found.total, found.value, found.counted)
    assert stated == gap


def test_a_filter_by_class_states_the_gap_of_the_totals_it_asks_for():
    """The private total lacks more, and no row of its class is asked for."""
    rows = {
        _DAC: ("total", "official", 60.0),
        _F: ("party", "official", 3.0),
        "AllPrivate": ("total", "private", 900.0),
        "Gates": ("party", "private", 1.0),
    }
    data = _frame(
        [
            {
                "stat_var": "dcid:Aid",
                _DONORS: donor,
                f"{_DONORS}_party_kind": kind,
                f"{_DONORS}_party_class": of_class,
                "provider_party_class": of_class,
                "financingRecipient": _K,
                "financingRecipient_party_kind": "party",
                "time_period": "2021",
                "value": value,
            }
            for donor, (kind, of_class, value) in rows.items()
        ]
    )
    result = _run(
        _kept(_ROOT, "provider_party_class", "official"),
        data,
        by_members=True,
        parties=lambda total: {_DAC: frozenset({_F}), "AllPrivate": frozenset({"Gates"})}[total],
    )

    assert _values(result) == [3.0]
    [gap] = (each.gap for each in result.steps[-1].exclusions.records if each.gap is not None)
    assert (gap.total, gap.value, gap.counted) == (_DAC, 60.0, 3.0)


_AID = (_DAC, 60.0), (_OFFICIAL, 90.0), (_F, 3.0), (_GERMANY, 5.0), (_BANK, 7.0)
_FRENCH, _GERMAN, _DAC_AID, _OFFICIAL_AID = (
    _total(_kept(_ROOT, _DONORS, each)) for each in (_F, _GERMANY, _DAC, _OFFICIAL)
)
_ALL_BUT_THE_DAC = _both(_OFFICIAL_AID, _total(_kept(_ROOT, _DONORS, _F, _GERMANY)))
_ALL = _both(_ALL_BUT_THE_DAC, _DAC_AID)


@pytest.mark.parametrize(
    ("tree", "groups"),
    [
        (_ALL, (_DAC, _OFFICIAL)),
        (_ALL_BUT_THE_DAC, (_OFFICIAL,)),
        (_total(_kept(_ROOT, _DONORS, _DAC, _BANK)), None),
        (_both(_both(_DAC_AID, _FRENCH), _GERMAN), (_DAC,)),
        (_less(_ALL, _DAC_AID), (_OFFICIAL,)),
        (_less(_less(_less(_GERMAN, _DAC_AID), _FRENCH), _FRENCH), (_DAC,)),
    ],
    ids=["all", "one-left-out", "apart", "added-by-steps", "taken-back", "taken-away"],
)
def test_every_group_kept_beside_a_party_it_may_include_is_named(tree, groups):
    """Official donors include the DAC countries, and either may include any other donor but those
    known to be outside it."""
    result = _run(tree, _flows(*_AID), by_members=True)

    found = result.counted_twice.found
    assert (found and found.groups) == groups


def test_a_group_beside_none_of_the_parties_it_may_include_is_not_named():
    """France beside the DAC countries in 2019, the bank beside the G7 in 2020, and Japan
    beside the official donors, who do not include it here, in 2021."""
    years = (
        ((_DAC, 9.0), (_F, 3.0)),
        ((_G7, 8.0), (_BANK, 7.0)),
        ((_OFFICIAL, 9.0), ("JPN", 2.0)),
    )
    groups, others = (
        _total(_kept(_ROOT, _DONORS, *refs))
        for refs in ((_DAC, _G7, _OFFICIAL), (_F, _BANK, "JPN"))
    )
    tables = [_flows(*rows, time_period=str(2019 + at)).table for at, rows in enumerate(years)]
    data = _built(pa.concat_tables(tables))
    found = _run(_both(groups, others), data, by_members=True).counted_twice.found

    assert (found and found.groups) == (_DAC,)


def test_only_the_group_found_is_named_once_the_time_is_over(monkeypatch):
    """The time ends when the sets of parties are read, before any is compared."""
    over = False
    read = shared_amounts._masks

    def last(*args: Any, **known: Any) -> Any:
        nonlocal over
        found = read(*args, **known)
        over = True
        return found

    monkeypatch.setattr(shared_amounts, "_masks", last)
    result = _run(_ALL, _flows(*_AID), by_members=True, spent=lambda: over)

    found = result.counted_twice.found
    assert found is not None
    assert (over, found.dimension) == (True, _DONORS)
    assert found.groups == tuple(ref for ref in found.refs if ref in (_DAC, _OFFICIAL)) != ()


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-another-group"])
def test_the_group_of_two_series_is_named(beside):
    """Outflows of the DAC countries and grants of France share no amount of one series. The
    members of the official donors are not known, so they may include Germany."""

    def members(total: str) -> frozenset[str] | None:
        return None if total == _OFFICIAL else _KNOWN.parties(total)

    tree = _both(_by("Outflows", _DAC), _by("Grants", _F))
    if beside:
        tree = _both(tree, _both(_by("Core", _OFFICIAL), _by("Core", _GERMANY)))
    known = {"relate": _related_of_donors, "parties": members}
    found = _run(tree, _by_donors(_DONOR_SERIES), **known).counted_twice.found

    assert found is not None
    assert (set(found.refs), len(found.series)) == ({_DAC, _F}, 2)
    assert found.groups == ((_DAC, _OFFICIAL) if beside else (_DAC,))


def test_two_places_that_overlap_name_no_group():
    found = _run(_total(_ROOT), _places((_W, 9.0), (_K, 1.0))).counted_twice.found

    assert found is not None
    assert (set(found.refs), found.groups) == ({_W, _K}, ())


def test_totals_on_two_roles_that_cross_are_named():
    """All of the G7 to Kenya, and Germany to Africa: neither row has the other's parties."""
    rows = [(_G7, _K, 50.0), (_GERMANY, _A, 40.0)]
    data = _frame(
        [
            {
                "stat_var": "dcid:Aid",
                "financingProvider": donor,
                "financingProvider_party_kind": "total" if donor in _GROUPS else "party",
                "financingRecipient": recipient,
                "financingRecipient_party_kind": "total" if recipient in _GROUPS else "party",
                "time_period": "2021",
                "value": value,
            }
            for donor, recipient, value in rows
        ]
    )
    result = _run(_total(_ROOT), data, by_members=True)

    assert _values(result) == [90.0]
    assert result.counted_twice.found is not None and result.counted_twice.found.refs


def _summed(frame: Frame) -> tuple[Frame, Amounts | None]:
    """The total of `frame`, and what it adds up."""
    result = _run(_total(_ROOT), frame, with_result=True)
    assert result.counted_twice.found is None
    return result.frame, result.amounts


@pytest.mark.parametrize(
    ("place", "refs"), [(_K, (_K, _K)), (_N, None)], ids=["one-of-its-rows", "another"]
)
def test_a_stored_sum_counts_the_rows_it_was_summed_from(place, refs):
    """The stored total of Kenya and Uganda, plus the figure of a place."""
    computed, amounts = _summed(_places((_K, 1.0), (_U, 2.0)))
    assert amounts is not None and amounts.counted_rows == 2 and amounts.nbytes > 0
    stored = _built(computed.table)
    read = {_ONE.content_version: onto(stored, computed, amounts)}
    found = _run(
        _both(_ROOT, _total(_SECOND)),
        stored,
        _places((place, 1.0)),
        stored=lambda version, frame, most: read.get(version),
    ).counted_twice.found

    assert (found and found.refs) == refs


def test_a_stored_sum_counts_twice_what_it_adds_with_no_step_that_adds():
    data = _places((_W, 9.0), (_K, 1.0))
    computed, amounts = _summed(data)
    found = _run(
        _kept(_ROOT, "time_period", "2021"), computed, stored=lambda version, frame, most: amounts
    ).counted_twice.found

    assert found is not None and set(found.refs) == {_W, _K}


def test_a_stored_result_that_differs_from_its_definition_could_not_be_checked(caplog):
    """A result adds it, so what the result counts twice could not be checked. One that adds nothing
    has nothing to check."""
    computed, amounts = _summed(_places((_K, 1.0, "2020"), (_U, 2.0, "2021")))
    stored = _built(computed.table.slice(0, 1))
    assert onto(stored, computed, amounts) == NOT_KNOWN
    other = _places((_N, 1.0, "2020"))

    def found(tree: Any) -> Checked[CountedTwice]:
        return _run(
            tree,
            stored,
            other,
            unmade=True,
            stored=lambda version, frame, most: (
                NOT_KNOWN if version == _ONE.content_version else None
            ),
        ).counted_twice

    assert found(_both(_ROOT, _total(_SECOND))) == Checked(cut=Cut.LASTING)
    assert (1, _ONE.content_version) in [record.args for record in caplog.records]
    assert found(_kept(_ROOT, "time_period", "2020")) == Checked()


def test_a_root_summed_under_its_own_variable_counts_the_rows_of_its_source():
    source = _places((_W, 9.0), (_K, 1.0))
    frame = _frame(
        [
            {
                "stat_var": "dcid:Sum",
                "stat_var_gender": "Female",
                "time_period": "2021",
                "value": 10.0,
            }
        ]
    )
    amounts = summed_from(frame, source, coded=source.table)
    found = counted_twice(amounts, memberships=_KNOWN).found

    assert found is not None and set(found.refs) == {_W, _K}
    other_year = _places((_W, 9.0, "2020"))
    assert summed_from(frame, other_year, coded=other_year.table) == NOT_KNOWN


def test_amounts_are_told_apart_past_what_one_number_holds():
    """Nine columns of 256 cells, a null being one, make 2**72 combinations. In 64 bits the first
    column's part is lost, and an amount added twice would cancel with another taken away that only
    that column tells from it."""
    names = [f"stat_var_dimension{at}" for at in range(9)]
    cells = [(f"v{at}",) * 9 for at in range(255)]
    cells.append(("v1", *cells[0][1:]))
    fixed = {"stat_var": "dcid:Aid", "observationAbout": _K, "time_period": "2021", "value": 1.0}
    source = _frame([{**fixed, **dict(zip(names, each, strict=True))} for each in cells])
    numbers = [
        source.table.column(names[0]).to_pylist().index(cells[0][0]),
        next(
            at
            for at, row in enumerate(source.table.select(names).to_pylist())
            if tuple(row.values()) == cells[-1]
        ),
    ]
    twice, other = (source.table.slice(at, 1) for at in numbers)

    def feed(rows: pa.Table, **more: bool) -> Feed:
        return Feed(frame=source, amounts=None, rows=rows, on={"stat_var": "stat_var"}, **more)

    feeds = [feed(source.table), feed(twice, adds=True), feed(other, taken=True, adds=True)]
    amounts = fed(pa.table({"stat_var": ["dcid:Aid"]}), feeds)
    found = counted_twice(amounts, memberships=_KNOWN).found

    assert found is not None and found.refs == (_K, _K)


_ATOMS = {
    "Total": {"grants to health", "grants to schools", "loans to health", "loans to schools"},
    "Net": {"grants to health", "grants to schools", "loans to health", "loans to schools"},
    "Grants": {"grants to health", "grants to schools"},
    "Loans": {"loans to health", "loans to schools"},
    "Health": {"grants to health", "loans to health"},
    "HealthGrants": {"grants to health"},
    "Survey": {"grants to schools"},
    "Debt": {"debt"},
}
"""What each series counts, no part of which the check is told but by `_related`."""

_WEAK = {frozenset({"Grants", "Health"}), frozenset({"Grants", "HealthGrants"})}
"""Pairs whose relation is known on a fact that may not refuse."""


def _related(one: str, other: str) -> SeriesRelated:
    first, second = (_ATOMS[each.removeprefix("dcid:")] for each in (one, other))
    names = frozenset(each.removeprefix("dcid:") for each in (one, other))
    if "Survey" in names and "Debt" not in names:
        return SeriesRelated(SeriesRelation.NOT_KNOWN)
    if not first & second:
        return SeriesRelated(SeriesRelation.APART, True)
    refuses = names not in _WEAK
    if first == second:
        return SeriesRelated(SeriesRelation.EQUAL, refuses)
    if first > second:
        return SeriesRelated(SeriesRelation.INCLUDES, refuses)
    if first < second:
        return SeriesRelated(SeriesRelation.INSIDE, refuses)
    return SeriesRelated(SeriesRelation.OVERLAPS, refuses)


def _series(*rows: tuple[str, str, float]) -> Frame:
    """The figures of 2021, each `(series, place, value)`."""
    return _frame(
        [
            {
                "stat_var": f"dcid:{series}",
                "observationAbout": place,
                "time_period": "2021",
                "value": value,
            }
            for series, place, value in rows
        ]
    )


def _of(series: str, *places: str, by: str = "sum") -> dict[str, Any]:
    kept = _kept(_ROOT, "stat_var", f"dcid:{series}")
    return _total(_kept(kept, "observationAbout", *places), by)


_EVERY_SERIES = _series(
    *(
        (series, place, float(10 * at + beside + 1))
        for at, series in enumerate(_ATOMS)
        for beside, place in enumerate((_W, _K, _N))
    )
)
_INCLUDES, _NOT_KNOWN = SeriesRelation.INCLUDES, SeriesRelation.NOT_KNOWN
_APART = SeriesRelation.APART
_TOTAL_LESS_GRANTS = _less(_of("Total", _K), _of("Grants", _K))


@pytest.mark.parametrize(
    ("tree", "series", "relation", "certain"),
    [
        (_both(_of("Grants", _K), _of("Total", _K)), ("Total", "Grants"), _INCLUDES, True),
        (_both(_of("Total", _K), _of("Net", _K)), ("Net", "Total"), SeriesRelation.EQUAL, True),
        (_both(_of("Grants", _K), _of("Loans", _K)), None, None, False),
        (_both(_of("Total", _K), _of("Debt", _K)), None, None, False),
        (_both(_of("Total", _K), _of("Grants", _N)), None, None, False),
        (_both(_of("Total", _K), _of("Survey", _K)), ("Survey", "Total"), _NOT_KNOWN, False),
        (
            _both(_of("Grants", _K), _of("HealthGrants", _K)),
            ("Grants", "HealthGrants"),
            _INCLUDES,
            False,
        ),
        (
            _both(_of("Total", _W, _K), _of("Grants", _K)),
            ("Total", "Grants"),
            _INCLUDES,
            True,
        ),
        (
            _both(_both(_of("Total", _K), _of("Survey", _K)), _of("Loans", _K)),
            ("Total", "Loans"),
            _INCLUDES,
            True,
        ),
        (_TOTAL_LESS_GRANTS, None, None, False),
        (_both(_TOTAL_LESS_GRANTS, _of("Grants", _K)), None, None, False),
        (
            _both(_TOTAL_LESS_GRANTS, _of("HealthGrants", _K)),
            ("Total", "HealthGrants"),
            _INCLUDES,
            False,
        ),
        (
            _less(_both(_of("Total", _K), _of("Loans", _K)), _of("Debt", _K)),
            ("Total", "Loans"),
            _INCLUDES,
            True,
        ),
        (
            _both(_less(_of("Total", _K), _of("Debt", _K)), _of("Loans", _K)),
            ("Total", "Loans"),
            _INCLUDES,
            False,
        ),
        (
            _less(_of("Total", _K), _less(_of("Debt", _K), _of("Health", _K))),
            ("Total", "Health"),
            _INCLUDES,
            False,
        ),
        (
            _both(
                _less(_of("Total", _K), _of("Debt", _K)), _less(_of("Loans", _K), _of("Debt", _N))
            ),
            ("Total", "Loans"),
            _INCLUDES,
            False,
        ),
        (
            _less(
                _of("Debt", _K), _less(_of("Debt", _K), _both(_of("Total", _K), _of("Loans", _K)))
            ),
            ("Total", "Loans"),
            _INCLUDES,
            True,
        ),
        (
            _both(_of("Total", _K), _of("Health", _K, by="mean")),
            ("Total", "Health"),
            _INCLUDES,
            False,
        ),
        (
            _total(_both(_of("Total", _K), _of("Health", _K)), "mean"),
            ("Total", "Health"),
            _INCLUDES,
            True,
        ),
    ],
    ids=[
        "a-part-and-its-total",
        "equal",
        "two-parts",
        "unrelated",
        "another-place",
        "not-known",
        "a-weak-fact",
        "before-two-places",
        "before-one-not-known",
        "a-difference",
        "a-part-back",
        "a-part-of-what-was-taken",
        "an-unrelated-taken",
        "beside-a-difference",
        "taken-from-what-is-taken",
        "in-two-differences",
        "added-before-two-differences",
        "beside-a-mean",
        "in-a-mean",
    ],
)
def test_two_series_that_share_amounts_are_named(tree, series, relation, certain):
    found = _run(tree, _EVERY_SERIES, relate=_related).counted_twice.found

    named = None if series is None else tuple(f"dcid:{each}" for each in series)
    assert (found and found.series) == named
    if found is not None:
        assert (found.relation, found.certain, found.dimension) == (relation, certain, "stat_var")
        assert (found.refs, found.taken_away) == ((), False)


@pytest.mark.parametrize(
    "taken",
    ["HealthGrants", "Survey", "Loans"],
    ids=["a-part-of-it", "not-known", "another-part"],
)
def test_a_series_taken_away_beside_a_part_of_it_may_be_taken_twice(taken):
    """Total aid less health aid, less a series. The difference may be meant: total aid less
    bilateral aid is multilateral aid, from which a reader may take bilateral grants."""
    tree = _less(
        _less(_of("Total", _K), _of("Grants" if taken == "Loans" else "Health", _K)), _of(taken, _K)
    )
    found = _run(tree, _EVERY_SERIES, relate=_related).counted_twice.found

    assert (found and (found.certain, found.taken_away)) == (
        None if taken == "Loans" else (False, True)
    )


@pytest.mark.parametrize("unit", ["EUR", None])
@pytest.mark.parametrize("paired", [False, True], ids=["one-place", "by-place"])
@pytest.mark.parametrize("verb", ["sum_of", "compare"])
def test_rows_that_a_side_leaves_out_by_their_unit_are_not_counted(verb, paired, unit):
    """Total aid in dollars and grants in another unit, with debt in dollars."""
    fixed = {"observationAbout": _K, "time_period": "2021"}
    aid = _frame(
        [
            {"stat_var": "dcid:Total", **fixed, "unit": "USDollar", "value": 100.0},
            {"stat_var": "dcid:Grants", **fixed, "unit": unit, "value": 60.0},
        ]
    )
    debt = _frame([{"stat_var": "dcid:Debt", **fixed, "value": 7.0}])
    more = {"on": ["observationAbout"]} if paired else {}
    # A sum over the result, since a difference of two roots alone is not checked.
    tree = _total(_step(verb, _ROOT, _SECOND, left_unit="USDollar", **more))
    ran = _run(tree, aid, debt, relate=_related)

    assert _values(ran) == [107.0 if verb == "sum_of" else -93.0]
    assert ran.counted_twice.found is None


def _by_series(cells: Sequence[Sequence[str]], **known: Any) -> SeriesCheck:
    """The check of sums that each add the 2021 amounts of some series in Kenya."""
    names = sorted({name for held in cells for name in held})
    source = pa.table(
        {
            "stat_var": [f"dcid:{name}" for name in names],
            "observationAbout": [_K] * len(names),
            "time_period": ["2021"] * len(names),
        }
    )
    rows = [(names.index(name), cell) for cell, held in enumerate(cells) for name in held]
    numbers, values = (pa.array(column, pa.int32()) for column in zip(*rows, strict=True))
    sides = pa.array(range(len(rows)), pa.int32())
    counted = CountedRows(source=source, rows=numbers, values=values, sides=sides)
    added = [Added(counted=counted, cells=values, sides=sides)]
    return SeriesCheck(added, memberships=_knowing(**known))


def test_a_check_by_series_ends_with_its_time_though_every_pair_was_asked():
    """Five sums, each without one of five series, so the last has only pairs asked before."""
    names = [f"Series{at}" for at in range(5)]
    cells = [[name for name in names if name != without] for without in names]
    asked: set[frozenset[str]] = set()

    def apart(one: str, other: str) -> SeriesRelated:
        asked.add(frozenset((one, other)))
        return SeriesRelated(_APART)

    whole = _by_series(cells, relate=apart).possible()
    pairs = len(asked)
    asked.clear()
    cut = _by_series(cells, relate=apart, spent=lambda: len(asked) == pairs).possible()

    assert (whole, cut, pairs) == (Checked(), Checked(cut=Cut.AGAIN), 10)


def test_no_certain_finding_is_looked_for_once_the_time_is_over():
    over = False
    check = _by_series([("Total", "Grants")], relate=_related, spent=lambda: over)

    found = check.certain().found
    over = True

    assert found is not None
    assert found.certain
    assert check.certain() == Checked(cut=Cut.AGAIN)


def test_two_series_of_two_places_that_overlap_are_named_by_the_places():
    """The series surely share amounts, and that a country is in a group is the weaker fact."""
    tree = _both(_of("Health", _W), _of("Total", _K))
    found = _run(tree, _EVERY_SERIES, relate=_related).counted_twice.found

    assert found == CountedTwice(
        refs=(_W, _K),
        member=_K,
        period="2021",
        dimension="observationAbout",
        series=("dcid:Total", "dcid:Health"),
        relation=_INCLUDES,
    )


def test_a_place_is_not_counted_twice_where_another_series_may_take_it_away():
    """Aid to the World and to Kenya, less Kenya's aid under a second series of equal amounts."""
    both = _both(_of("Total", _W), _of("Total", _K))
    placed = _run(_less(both, _of("Debt", _K)), _EVERY_SERIES, relate=_related).counted_twice.found
    less = _less(both, _of("Net", _K))
    netted = _run(less, _EVERY_SERIES, relate=_related, unmade=True).counted_twice

    assert placed is not None and (set(placed.refs), placed.doubt) == ({_W, _K}, 0)
    assert netted == Checked(cut=Cut.LASTING)


def test_a_place_taken_away_twice_from_another_series_is_named():
    """Total aid less grants, less grants again."""
    twice = _less(_TOTAL_LESS_GRANTS, _of("Grants", _K))
    found = _run(twice, _EVERY_SERIES, relate=_related).counted_twice.found

    assert found is not None
    assert (found.refs, found.taken_away, found.doubt) == ((_K, _K), True, 0)


_DONOR_SERIES = ("Outflows", "Grants", "Imputed", "Core", "WithCore")
"""What a donor gives, the grants in it, its imputed share of what a bank gives, its core
contributions to the bank, and its outflows with those."""


def _paid(series: str, donor: str) -> set[Hashable]:
    """The money a series counts of one donor, each as who paid it, through whom, and its form."""
    bank = {("bank", _BANK)} | {(giver, _BANK) for giver in (_F, _GERMANY, "NLD")}
    outflows = bank if donor == _BANK else {(donor, "itself")}
    through = {(donor, "another bank" if donor == _BANK else _BANK)}
    counted = {"Imputed": through, "Core": through, "WithCore": outflows | through}.get(
        series, outflows
    )
    forms = ("grant",) if series == "Grants" else ("grant", "loan")
    return {(*each, form) for each in counted for form in forms}


def _related_of_donors(one: str, other: str) -> SeriesRelated:
    first, second = (each.removeprefix("dcid:") for each in (one, other))
    through = ("Imputed", "Core", "WithCore")
    gives = first in through, second in through
    if first == second:
        return SeriesRelated(SeriesRelation.EQUAL, True, gives)
    if "Imputed" in (first, second):
        return SeriesRelated(_NOT_KNOWN if all(gives) else _APART, not all(gives), gives)
    if "Core" in (first, second) and "WithCore" not in (first, second):
        return SeriesRelated(_APART, True, gives)
    size = ("Grants", "Outflows", "Core", "WithCore")
    inside = size.index(first) < size.index(second)
    return SeriesRelated(SeriesRelation.INSIDE if inside else _INCLUDES, True, gives)


def _passes_on(donor: str) -> PassesOn:
    return {_BANK: PassesOn.ITSELF, _OFFICIAL: PassesOn.SOME}.get(donor, PassesOn.NO)


def _by_donors(series: Sequence[str], *, years: Sequence[str] = ("2021",)) -> Frame:
    donors = (_F, _GERMANY, _DAC, _BANK, _OFFICIAL)
    return _frame(
        [
            {
                "stat_var": f"dcid:{name}",
                _DONORS: donor,
                f"{_DONORS}_party_kind": "total" if donor in _GROUPS else "party",
                "financingRecipient": _K,
                "stat_var_gender": "Female",
                "time_period": year,
                "value": float(100 * at + 10 * beside + later + 1),
            }
            for at, name in enumerate(series)
            for beside, donor in enumerate(donors)
            for later, year in enumerate(years)
        ]
    )


def _by(series: str, donor: str) -> dict[str, Any]:
    return _total(_kept(_kept(_ROOT, "stat_var", f"dcid:{series}"), _DONORS, donor))


_IMPUTED = _by("Imputed", _F)


@pytest.mark.parametrize(
    ("tree", "series", "donors"),
    [
        (_both(_IMPUTED, _by("Outflows", _BANK)), {"Imputed", "Outflows"}, {_F, _BANK}),
        (_both(_by("Outflows", _BANK), _IMPUTED), {"Imputed", "Outflows"}, {_F, _BANK}),
        (_both(_IMPUTED, _by("Outflows", _F)), None, None),
        (_both(_IMPUTED, _by("Outflows", _GERMANY)), None, None),
        (_both(_by("Outflows", _F), _by("Grants", _GERMANY)), None, None),
        (_both(_by("Outflows", _F), _by("Outflows", _BANK)), None, None),
        (_both(_by("Outflows", _F), _by("Grants", _BANK)), None, None),
        (_both(_by("Imputed", _BANK), _by("Outflows", _BANK)), None, None),
        (_both(_by("WithCore", _BANK), _by("Outflows", _F)), None, None),
        (_both(_by("WithCore", _F), _by("WithCore", _BANK)), {"WithCore"}, {_F, _BANK}),
        (_both(_by("Imputed", _DAC), _by("Outflows", _DAC)), None, None),
        (
            _both(_by("Imputed", _OFFICIAL), _by("Outflows", _OFFICIAL)),
            {"Imputed", "Outflows"},
            {_OFFICIAL},
        ),
        (_less(_IMPUTED, _by("Outflows", _BANK)), None, None),
    ],
    ids=[
        "imputed-and-the-bank",
        "the-bank-first",
        "imputed-and-its-donors-own",
        "imputed-and-another-countrys",
        "two-countries",
        "a-country-and-the-bank",
        "a-country-and-the-banks-grants",
        "the-bank-alone",
        "the-bank-gives-nothing-to-a-country",
        "one-series-of-two-donors",
        "a-group-of-countries",
        "a-group-that-has-the-bank",
        "a-difference",
    ],
)
def test_money_that_a_donor_gives_through_another_may_be_counted_twice(tree, series, donors):
    data = _by_donors(_DONOR_SERIES)
    found = _run(tree, data, relate=_related_of_donors, passes_on=_passes_on).counted_twice.found

    if series is None:
        assert found is None
        return
    assert found is not None
    assert {each.removeprefix("dcid:") for each in found.series} == series
    assert (set(found.donors), found.dimension) == (donors, _DONORS)
    assert (found.relation, found.certain, found.doubt, found.refs) == (_NOT_KNOWN, False, 2, ())
    if len(series) > 1 and len(donors) > 1:
        assert dict(zip(found.donors, found.series, strict=True))[_BANK] == "dcid:Outflows"


@pytest.mark.parametrize("funder", [_F, _GERMANY])
@pytest.mark.parametrize("year", ["2021", "2020"])
def test_a_donor_that_pays_for_what_the_other_gives_is_named_before_the_rest(funder, year):
    """Money of France, Germany and the bank, which one of the two is known to pay for in 2021."""

    def named(**known: Any) -> frozenset[str]:
        data = _by_donors(("WithCore",), years=(year,))
        tree = _total(_kept(_ROOT, _DONORS, _F, _GERMANY, _BANK))
        found = _run(
            tree, data, relate=_related_of_donors, passes_on=_passes_on, **known
        ).counted_twice.found
        assert found is not None
        return frozenset(found.donors)

    told = named(
        funds=lambda *asked: Pays.YES if asked == (funder, _BANK, "2021") else Pays.NOT_KNOWN
    )
    assert told == ({funder, _BANK} if year == "2021" else named())


@pytest.mark.parametrize(
    ("pays", "less", "funded"),
    [(Pays.YES, False, True), (Pays.YES, True, False), (Pays.NO, False, None)],
    ids=["it-pays", "beside-one-taken-away", "it-gives-nothing"],
)
def test_a_donor_that_surely_pays_is_a_sure_finding_and_one_that_never_does_is_none(
    pays, less, funded
):
    both = _both(_by("WithCore", _F), _by("WithCore", _BANK))
    tree = _less(both, _by("WithCore", _GERMANY)) if less else both
    found = _run(
        tree,
        _by_donors(("WithCore",)),
        relate=_related_of_donors,
        passes_on=_passes_on,
        funds=lambda *asked: pays if asked == (_F, _BANK, "2021") else Pays.NOT_KNOWN,
        counts_payment=lambda given, to, passed, by: given == passed == {"dcid:WithCore"},
    ).counted_twice.found

    if funded is None:
        assert found is None
        return
    assert found is not None
    assert (set(found.donors), found.funded, found.certain) == ({_F, _BANK}, funded, False)
    assert not funded or (found.donors, found.doubt) == ((_F, _BANK), 0)


def test_what_a_bank_passed_on_may_take_away_what_two_series_of_a_donor_share():
    """France's aid with its core contributions, and those again, less the bank's outflows."""
    both = _both(_by("WithCore", _F), _by("Core", _F))
    data = _by_donors(_DONOR_SERIES)
    known = {"relate": _related_of_donors, "passes_on": _passes_on}

    alone = _run(both, data, **known).counted_twice.found
    less = _run(_less(both, _by("Outflows", _BANK)), data, **known).counted_twice.found

    assert alone is not None
    assert less is not None
    assert (alone.certain, less.certain, less.series) == (True, False, alone.series)


def _aid(series: str, donor: str, recipient: str, tree: dict[str, Any] = _ROOT) -> dict[str, Any]:
    kept = _kept(_kept(tree, "stat_var", f"dcid:{series}"), _DONORS, donor)
    return _kept(kept, "financingRecipient", recipient)


def _aid_related(one: str, other: str) -> SeriesRelated:
    """Aid, the relief in it by a definition of bilateral aid, and imputed aid."""
    names = tuple(each.removeprefix("dcid:") for each in (one, other))
    first, second = (name == "Imputed" for name in names)
    known: dict[str, Any] = {
        "gives": (first, second),
        "core": (not first, not second),
        "imputes": (second and not first, first and not second),
    }
    if one == other:
        return SeriesRelated(SeriesRelation.EQUAL, True, **known)
    if first or second:
        return SeriesRelated(_APART, True, **known)
    relation = SeriesRelation.INSIDE if names[0] == "Relief" else _INCLUDES
    return SeriesRelated(relation, bilateral=True, **known)


_AID_KNOWN: dict[str, Any] = {
    "relate": _aid_related,
    "passes_on": _passes_on,
    "receives_core": lambda recipient, donor: recipient in (_BANK, "Everyone"),
    "gives_bilaterally": lambda donor: donor in (_F, _GERMANY, _DAC),
}
_AID_ROWS = _frame(
    [
        {
            "stat_var": f"dcid:{series}",
            _DONORS: donor,
            f"{_DONORS}_party_kind": "total" if donor in _GROUPS else "party",
            "financingRecipient": recipient,
            "financingRecipient_party_kind": "total" if recipient == "Everyone" else "party",
            "time_period": "2021",
            "value": 1.0,
        }
        for series in ("Aid", "Relief", "Imputed")
        for donor in (_F, _GERMANY, _DAC, _BANK, _OFFICIAL)
        for recipient in (_K, _N, _BANK, "Everyone")
    ]
)


@pytest.mark.parametrize(
    ("one", "other", "dimension"),
    [
        (("Aid", _F, "Everyone"), ("Imputed", _F, _K), "stat_var"),
        (("Imputed", _F, _K), ("Aid", _F, _BANK), "stat_var"),
        (("Aid", _DAC, _BANK), ("Imputed", _F, _K), "stat_var"),
        (("Aid", _F, _BANK), ("Aid", _BANK, _K), _DONORS),
        (("Aid", _BANK, _K), ("Aid", _F, "Everyone"), _DONORS),
        (("Aid", _OFFICIAL, _BANK), ("Aid", _OFFICIAL, _K), _DONORS),
        (("Aid", _F, _K), ("Imputed", _F, _K), None),
        (("Aid", _F, _BANK), ("Imputed", _GERMANY, _K), None),
        (("Aid", _F, _BANK), ("Aid", _F, _K), None),
        (("Aid", _F, _BANK), ("Aid", _GERMANY, _K), None),
        (("Aid", _F, _K), ("Aid", _BANK, _N), None),
        (("Aid", _BANK, _BANK), ("Aid", _BANK, _K), None),
    ],
)
def test_money_given_to_an_organisation_may_be_counted_again(one, other, dimension):
    """As its donor's imputed aid, or as what the organisation gives, to whatever recipient."""
    tree = _both(_total(_aid(*one)), _total(_aid(*other)))
    found = _run(tree, _AID_ROWS, by_members=True, **_AID_KNOWN).counted_twice.found

    if dimension is None:
        assert found is None
        return
    assert found is not None
    assert (found.dimension, found.relation, found.certain) == (dimension, _NOT_KNOWN, False)
    assert {each.removeprefix("dcid:") for each in found.series} == {one[0], other[0]}
    assert set(found.donors) == ({one[1], other[1]} if dimension == _DONORS else set())


@pytest.mark.parametrize("own", [False, True])
def test_an_organisation_that_gives_as_itself_is_asked_about_beside_each_donor(own):
    """France's aid to the bank, and what a group gives, which does not have the bank with `own`. No
    share is refused for that."""
    asked = set()

    def receives(recipient: str, donor: str | None) -> bool:
        asked.add((recipient, donor))
        return recipient == _BANK and (donor is None or not own)

    known = {**_AID_KNOWN, "receives_core": receives, "single": lambda role, ref: True}
    one, other = _aid("Aid", _F, _BANK), _aid("Aid", _OFFICIAL, _K)
    added = _run(_both(_total(one), _total(other)), _AID_ROWS, by_members=True, **known)
    share = _run(_share(other, one), _AID_ROWS, by_members=True, **known).part_of_no_whole.found

    assert (added.counted_twice.found is None) is own
    assert (_BANK, _OFFICIAL) in asked
    assert share is not None
    assert not share.certain


def test_one_figure_of_aid_to_all_recipients_counts_nothing_twice():
    tree = _total(_aid("Aid", _OFFICIAL, "Everyone"))

    assert _run(tree, _AID_ROWS, by_members=True, **_AID_KNOWN).counted_twice.found is None


@pytest.mark.parametrize(
    ("donor", "certain"), [(_F, True), (_DAC, True), (_BANK, False), (_OFFICIAL, False)]
)
def test_a_definition_of_bilateral_aid_refuses_only_that(donor, certain):
    both = _both(_total(_aid("Aid", donor, _K)), _total(_aid("Relief", donor, _K)))
    share = _share(_aid("Aid", donor, _K), _aid("Relief", donor, _K))
    found = _run(both, _AID_ROWS, by_members=True, **_AID_KNOWN).counted_twice.found
    fault = _run(share, _AID_ROWS, by_members=True, **_AID_KNOWN).part_of_no_whole.found

    assert found is not None
    assert (found.certain, found.relation) == (certain, _INCLUDES)
    assert fault is not None
    assert fault.certain is certain


@pytest.mark.parametrize(
    ("part", "whole", "refused"),
    [
        (("Imputed", _F, _K), ("Aid", _F, "Everyone"), False),
        (("Aid", _BANK, _K), ("Aid", _F, "Everyone"), False),
        (("Aid", _BANK, _K), ("Aid", _F, _BANK), False),
        (("Imputed", _F, _K), ("Aid", _F, _K), True),
        (("Imputed", _F, _K), ("Aid", _GERMANY, _BANK), True),
        (("Aid", _BANK, _K), ("Aid", _F, _N), True),
    ],
)
def test_a_share_of_money_given_to_an_organisation_is_not_refused(part, whole, refused):
    known = {**_AID_KNOWN, "single": lambda role, ref: ref not in (*_GROUPS, "Everyone")}
    tree = _share(_aid(*part), _aid(*whole))
    found = _run(tree, _AID_ROWS, by_members=True, **known).part_of_no_whole.found

    assert found is not None
    assert found.certain is refused


type _Counted = Sequence[tuple[tuple[object, ...], int, str, str, str]]
"""What a value adds up: the sides of the differences it is on, a sign, a series, a place and a year
each."""

type _Boxes = dict[str, _Counted]
"""What the value of each period adds up."""


@dataclasses.dataclass(frozen=True)
class _Tree:
    """A random tree and what its values add up."""

    recipe: dict[str, Any]
    boxes: _Boxes


@dataclasses.dataclass(frozen=True)
class _World:
    """What random trees are drawn from: series of the `groups` that `column` names. `holds` gives
    every atom a series has of a group, and `related` and `passes_on` what the check is told."""

    column: str
    groups: tuple[str, ...]
    series: tuple[str, ...]
    data: Callable[[Sequence[str]], Frame]
    holds: Callable[[str, str], set[Hashable]]
    related: Callable[[str, str], SeriesRelated]
    passes_on: Callable[[str], PassesOn] = lambda donor: PassesOn.NO
    most: int = 1
    """The most groups one figure sums."""

    def staged(self, one: tuple[str, ...], other: tuple[str, ...]) -> bool:
        """Whether one of two amounts may be money that the other's donor passed on."""
        gives = self.related(one[0], other[0]).gives
        return one[2] == other[2] and any(
            given
            and (held := self.passes_on(passer)) is not PassesOn.NO
            and (one[1] != other[1] or (held is PassesOn.SOME and one[0] != other[0]))
            for given, passer in zip(gives, (other[1], one[1]), strict=True)
        )

    def meet(self, one: tuple[str, ...], other: tuple[str, ...]) -> bool:
        """Whether two amounts may share an atom as those of one group, or of two that overlap."""
        apart = one[0] != other[0] and self.related(one[0], other[0]).relation is _APART
        return one[2] == other[2] and bool(_inside(one[1]) & _inside(other[1])) and not apart

    def touch(self, one: tuple[str, ...], other: tuple[str, ...]) -> bool:
        return self.meet(one, other) or self.staged(one, other)


_YEAR_PAIR = ("2020", "2021")
_BY_GENDER = "stat_var_gender"


def _random_tree(rng: random.Random, world: _World, series: Sequence[str], terms: int) -> _Tree:
    if terms == 1:
        name, places = (
            rng.choice(series),
            rng.sample(world.groups, min(world.most, rng.choice((1, 1, 1, 2)))),
        )
        kept = _kept(_kept(_ROOT, "stat_var", f"dcid:{name}"), world.column, *places)
        by = ["time_period", _BY_GENDER]
        recipe = _step("aggregate", kept, aggregation="sum", group_by=by)
        return _Tree(recipe, {y: [((), 1, name, place, y) for place in places] for y in _YEAR_PAIR})
    left = rng.randrange(1, terms)
    one, other = (_random_tree(rng, world, series, each) for each in (left, terms - left))
    less = rng.random() < 0.4
    # `compare` gives its right side less its left.
    recipe = _step(
        "compare" if less else "sum_of",
        *((other.recipe, one.recipe) if less else (one.recipe, other.recipe)),
        on=[_BY_GENDER],
    )
    ours, theirs = ((object(),), (object(),)) if less else ((), ())
    boxes = {
        period: [(ours + on, *box) for on, *box in one.boxes[period]]
        + [(theirs + on, -sign if less else sign, *box) for on, sign, *box in other.boxes[period]]
        for period in one.boxes.keys() & other.boxes.keys()
    }
    return _Tree(recipe, boxes)


def _chosen(rng: random.Random, tree: _Tree) -> _Tree:
    """`tree`, or a filter or a rank over it."""
    kind = rng.choice(("whole", "filter", "rank"))
    if kind == "filter":
        year = rng.choice(_YEAR_PAIR)
        kept = _kept(tree.recipe, "time_period", year)
        return dataclasses.replace(tree, recipe=kept, boxes={year: tree.boxes[year]})
    if kind == "rank":
        recipe = _step("rank", tree.recipe, rank_by=[_BY_GENDER], aggregation="sum")
        return dataclasses.replace(tree, recipe=recipe, boxes={"": [*chain(*tree.boxes.values())]})
    return tree


def _wrong(world: _World, tree: _Tree, checked: Checked[CountedTwice]) -> str | None:
    """What is wrong with `checked` by a count of every atom, a part of a series in a country and a
    year, or `None`."""
    twice: list[tuple[set[str], bool]] = []
    must_refuse = may_refuse = excused = passed_on = False
    for boxes in tree.boxes.values():
        counts: Counter[tuple[str, ...]] = Counter()
        added: dict[tuple[str, ...], Counter[tuple[object, ...]]] = {}
        settled = set()
        for on, sign, *box in boxes:
            counts[tuple(box)] += sign
            if sign > 0:
                added.setdefault(tuple(box), Counter())[on] += 1
            else:
                settled.add(tuple(box))
        for taken in (False, True):
            ours = [box for box, count in counts.items() for _ in range(-count if taken else count)]
            against = [
                box for box, count in counts.items() for _ in range(count if taken else -count)
            ]
            having: dict[tuple[Hashable, str], list[str]] = {}
            for name, place, year in ours:
                for atom in world.holds(name, place):
                    having.setdefault((atom, year), []).append(name)
            for (atom, year), names in having.items():
                less = sum(
                    year == when and atom in world.holds(name, place)
                    for name, place, when in against
                )
                if len(names) >= 2 and len(names) - less >= (1 if taken else 2):
                    twice.append((set(names), taken))
            for one, other in combinations(ours, 2):
                if not world.touch(one, other):
                    continue
                between = sum(
                    world.touch(each, one) and world.touch(each, other) for each in against
                )
                stands = between <= int(taken)
                known = one[0] == other[0] or world.related(one[0], other[0]).refuses
                if not world.meet(one, other):
                    passed_on, known = True, False
                excused |= not (stands and known)
                if taken or not (stands and known) or one[1:] != other[1:]:
                    continue
                if one == other:
                    again = max(added[one].values()) > 1
                    may_refuse |= again
                    must_refuse |= again and not against and one not in settled
                elif added[one] & added[other]:
                    may_refuse = True
                    # Which of several an equal amount taken away leaves is no part of the rule.
                    must_refuse |= not {one, other} & settled
    if (found := checked.found) is None:
        if checked.cut is not None:
            return None if twice or excused else "a false caution"
        across = any(len(names) > 1 for names, _ in twice) or (passed_on and bool(twice))
        return "a silent double" if across or must_refuse or (twice and not excused) else None
    if found.certain and not may_refuse:
        return "refused without cause"
    if must_refuse and not found.certain:
        return "a certain double not refused"
    if found.doubt:
        return None if twice or excused else "a false caution"
    names = {each.removeprefix("dcid:") for each in found.series}
    if any(names <= held and taken == found.taken_away for held, taken in twice):
        return None
    return "a false alarm"


def _fails() -> None:
    raise AssertionError("the check failed")


def _of_places(years: Sequence[str]) -> Frame:
    return _frame(
        [
            {
                "stat_var": f"dcid:{series}",
                "observationAbout": place,
                "stat_var_gender": "Female",
                "time_period": year,
                "value": float(100 * at + 10 * beside + later + 1),
            }
            for at, series in enumerate(_ATOMS)
            for beside, place in enumerate((_W, _A, _K, _N))
            for later, year in enumerate(years)
        ]
    )


_WORLDS = {
    "places": _World(
        column="observationAbout",
        groups=(_W, _A, _K, _N),
        series=tuple(_ATOMS),
        data=_of_places,
        holds=lambda name, place: {
            (atom, country) for atom in _ATOMS[name] for country in _inside(place)
        },
        related=_related,
        most=2,
    ),
    "donors": _World(
        column=_DONORS,
        groups=(_F, _GERMANY, _DAC, _BANK, _OFFICIAL),
        series=_DONOR_SERIES,
        data=lambda years: _by_donors(_DONOR_SERIES, years=years),
        holds=lambda name, donor: {atom for each in _inside(donor) for atom in _paid(name, each)},
        related=_related_of_donors,
        passes_on=_passes_on,
    ),
}


def _random_faults(world: _World, *, seed: int, trees: int) -> list[str]:
    rng = random.Random(seed)
    data = world.data(_YEAR_PAIR)
    known = {"relate": world.related, "passes_on": world.passes_on, "failed": _fails}
    faults = []
    while trees:
        series = rng.sample(world.series, rng.choice((1, 2, 3, 3, 4)))
        tree = _chosen(rng, _random_tree(rng, world, series, rng.choice((2, 2, 3, 4, 5))))
        trees -= 1
        found = _run(tree.recipe, data, unmade=True, **known).counted_twice
        if (wrong := _wrong(world, tree, found)) is not None:
            faults.append(f"{wrong}: {tree.boxes} gave {found}")
    return faults


@pytest.mark.parametrize("world", _WORLDS)
def test_random_trees_name_a_double_where_a_count_of_every_atom_has_one(world):
    assert _random_faults(_WORLDS[world], seed=5, trees=60) == []


_HELD = {
    "Owed": AtOneDate.MONEY,
    "People": AtOneDate.PEOPLE,
    "Other": AtOneDate.NOT_KNOWN,
    "Service": AtOneDate.NO,
}


def _at_one_date(stat_var: str) -> AtOneDate:
    return _HELD.get(stat_var.removeprefix("dcid:"), AtOneDate.NO)


_HELD_YEARS = _frame(
    [
        {
            "stat_var": f"dcid:{series}",
            "observationAbout": place,
            "time_period": year,
            "value": float(100 * at + 10 * beside + later + 1),
        }
        for at, series in enumerate(_HELD)
        for beside, place in enumerate((_K, _N))
        for later, year in enumerate(("2019", "2020", "2021"))
    ]
)


def _years(
    series: str, *years: str, places: Sequence[str] = (_K,), by: str = "sum", over: str = "stat_var"
) -> dict[str, Any]:
    """The figures of some years, reduced over them."""
    return _total(_in_years(series, *years, places=places), by, over)


def _in_years(series: str, *years: str, places: Sequence[str] = (_K,)) -> dict[str, Any]:
    kept = _kept(_kept(_ROOT, "stat_var", f"dcid:{series}"), "observationAbout", *places)
    return _kept(kept, "time_period", *years)


def _ranked_over(series: str, by: str) -> dict[str, Any]:
    data = _in_years(series, "2020", "2021", places=(_K, _N))
    return _step("rank", data, rank_by=["observationAbout"], aggregation=by)


_OWED = _years("Owed", "2020", "2021")


@pytest.mark.parametrize(
    ("tree", "series", "certain"),
    [
        (_OWED, "Owed", True),
        (_ranked_over("Owed", "sum"), "Owed", True),
        (_total(_ranked_over("Owed", "sum"), "sum", "stat_var"), "Owed", True),
        (_years("Owed", "2020", "2021", by="mean"), None, False),
        (_ranked_over("Owed", "mean"), None, False),
        (
            _both(
                _years("Owed", "2019", "2021", by="mean"),
                _years("Owed", "2019", "2020", "2021", by="mean"),
            ),
            "Owed",
            False,
        ),
        (_years("Owed", "2020", "2021", by="max"), None, False),
        (_years("Owed", "2020", "2021", places=(_K, _N), by="mean"), None, False),
        (_total(_ranked_over("Owed", "sum"), "mean", "stat_var"), "Owed", False),
        (_years("Owed", "2020", places=(_K, _N)), None, False),
        (_total(_in_years("Owed", "2020", "2021")), None, False),
        (_years("Service", "2020", "2021"), None, False),
        (_years("People", "2020", "2021"), "People", False),
        (_years("Other", "2020", "2021"), "Other", False),
        (_years("Other", "2020", "2021", by="mean"), None, False),
    ],
    ids=[
        "sum",
        "rank-by-sum",
        "a-sum-of-sums",
        "mean",
        "rank-by-mean",
        "two-means",
        "largest",
        "mean-over-places-too",
        "a-mean-of-sums",
        "places-of-one-year",
        "each-year-on-its-own",
        "a-flow",
        "people",
        "not-known",
        "a-mean-of-one-not-known",
    ],
)
def test_money_owed_at_one_date_is_not_added_over_years(tree, series, certain):
    found = _run(tree, _HELD_YEARS, at_one_date=_at_one_date).added_over_years.found

    if series is None:
        assert found is None
        return
    assert found is not None
    assert (found.series, found.at_one_date) == (f"dcid:{series}", _HELD[series])
    assert found.certain is certain


def test_the_first_two_years_added_are_named():
    found = _run(_OWED, _HELD_YEARS, at_one_date=_at_one_date).added_over_years.found

    assert found == AddedOverYears(
        series="dcid:Owed",
        at_one_date=AtOneDate.MONEY,
        periods=("2020", "2021"),
        certain=True,
        node=0,
    )


def _parts_over_years(*parts: tuple[str, str, Mapping[str, Any]]) -> AddedOverYears | None:
    """What a value adds of debts, each `(place, year, marks)`."""
    source = pa.table(
        {
            "stat_var": ["dcid:Owed"] * len(parts),
            "observationAbout": [place for place, _, _ in parts],
            "time_period": [year for _, year, _ in parts],
        }
    )
    nought = pa.array([0], pa.int32())
    amounts = Amounts(
        parts=tuple(
            CountedRows(
                source=source, rows=pa.array([at], pa.int32()), values=nought, sides=nought, **marks
            )
            for at, (_, _, marks) in enumerate(parts)
        )
    )
    known = _knowing(at_one_date=_at_one_date, single=lambda role, ref: ref not in _GROUPS)
    checked = added_over_years(amounts, memberships=known)
    assert checked.cut is None
    return checked.found


_LESS: Mapping[str, Any] = {"taken": True}


@pytest.mark.parametrize(
    ("parts", "found"),
    [
        ([(_K, "2021", {}), (_K, "2020", _LESS)], None),
        ([(_K, "2021", {}), (_K, "2020", {}), (_K, "2020", _LESS)], None),
        ([(_K, "2021", {}), (_K, "2020", {}), (_K, "2019", _LESS)], (False, False)),
        ([(_K, "2021", {}), (_K, "2020", {}), (_N, "2020", _LESS)], (True, False)),
        ([(_K, "2021", {}), (_K, "2020", {}), (_A, "2020", _LESS)], (False, False)),
        ([(_N, "2021", {}), (_K, "2021", _LESS), (_K, "2020", _LESS)], (True, True)),
        ([(_K, "2021", {"difference": 1}), (_K, "2020", {"difference": 2})], (False, False)),
        ([(_K, "2021", {}), (_N, "2020", {})], None),
        (
            [(_K, year, {"in_part": True, "averaged": 1}) for year in ("2021", "2020")],
            None,
        ),
        (
            [
                (_K, "2021", {"in_part": True, "averaged": 1}),
                (_K, "2020", {"in_part": True, "averaged": 2}),
            ],
            (False, False),
        ),
        ([(_K, "2021", {"in_doubt": True}), (_K, "2020", {"in_doubt": True})], (False, False)),
    ],
    ids=[
        "a-change",
        "one-taken-back",
        "less-a-third-year",
        "less-another-country",
        "less-a-group",
        "taken-away",
        "on-two-sides-of-a-difference",
        "of-two-countries",
        "one-mean",
        "two-means",
        "in-doubt",
    ],
)
def test_two_years_are_added_unless_something_takes_one_back(parts, found):
    """Each `found` is whether it is certain, and whether the two are taken away."""
    result = _parts_over_years(*parts)

    assert (result and (result.certain, result.taken_away)) == found


def test_years_of_which_a_value_counts_one_are_not_added():
    """The largest of three equal debts is one of them, though not known which."""
    data = _frame(
        [
            {
                "stat_var": "dcid:Owed",
                "observationAbout": _K,
                "time_period": year,
                "value": 5.0,
            }
            for year in ("2019", "2020", "2021")
        ]
    )
    result = _run(_total(_ROOT, "max", "stat_var"), data, at_one_date=_at_one_date)

    assert _values(result) == [5.0]
    assert result.added_over_years.found is None


_SERVICE_MEAN = _years("Service", "2020", "2021", by="mean")
_SERVED = _years("Service", "2020", "2021")
_SERVED_BY_BOTH = _years("Service", "2020", "2021", places=(_K, _N))


def _without(data: Frame, series: str, place: str, year: str) -> Frame:
    table = data.table
    one = pc.and_(
        pc.and_(
            pc.equal(table["stat_var"], f"dcid:{series}"),
            pc.equal(table["observationAbout"], place),
        ),
        pc.equal(table["time_period"], year),
    )
    return _built(table.filter(pc.invert(one)))


_A_GAP = _without(_HELD_YEARS, "Service", _N, "2020")
_OWED_BY_BOTH = _years("Owed", "2020", "2021", places=(_K, _N))


@pytest.mark.parametrize("verb", ["share_of", "quotient_of"])
@pytest.mark.parametrize(
    ("debt", "by", "data", "certain"),
    [
        (_OWED, _SERVED, _HELD_YEARS, None),
        (_SERVED, _OWED, _HELD_YEARS, None),
        (_OWED_BY_BOTH, _SERVED_BY_BOTH, _HELD_YEARS, None),
        (_years("Owed", "2020", "2021", by="mean"), _SERVED, _HELD_YEARS, None),
        (_OWED, _SERVICE_MEAN, _HELD_YEARS, True),
        (_SERVICE_MEAN, _OWED, _HELD_YEARS, True),
        (_OWED_BY_BOTH, _SERVED_BY_BOTH, _A_GAP, True),
        (_OWED_BY_BOTH, _SERVED_BY_BOTH, _without(_HELD_YEARS, "Owed", _N, "2020"), True),
        (_total(_ranked_over("Owed", "sum"), "mean", "stat_var"), _SERVED, _HELD_YEARS, False),
    ],
    ids=[
        "the-same-years",
        "beneath-it",
        "of-two-countries",
        "a-mean",
        "over-a-mean",
        "a-mean-over-it",
        "one-lacks-a-year",
        "one-of-the-debts-does",
        "a-mean-of-sums",
    ],
)
def test_years_that_both_sides_of_a_ratio_add_cancel(verb, debt, by, data, certain):
    """Debt over what a country earns, each over the same years, is an average, and so is what it is
    taken to further."""
    tree = _step(verb, debt, by)
    for each in (tree, _total(tree, "max", "stat_var")):
        found = _run(each, data, at_one_date=_at_one_date).added_over_years.found

        assert (found and (found.series, found.certain)) == (
            None if certain is None else ("dcid:Owed", certain)
        )


def test_as_many_years_that_are_not_the_same_do_not_cancel():
    years = ("2018", "2019", "2020", "2021")
    data = _frame(
        [
            {
                "stat_var": f"dcid:{series}",
                "observationAbout": _K,
                "time_period": year,
                "value": 1.0 + at,
            }
            for series, lacking in (("Owed", "2019"), ("Service", "2020"))
            for at, year in enumerate(years)
            if year != lacking
        ]
    )
    tree = _step("share_of", _years("Owed", *years), _years("Service", *years))
    found = _run(tree, data, at_one_date=_at_one_date).added_over_years.found

    assert found is not None and found.certain


def test_the_average_ratios_of_two_spans_are_not_one():
    """Each cancels its years, and adding them adds the debt of both spans."""
    spans = [
        _step("share_of", _years("Owed", *years), _years("Service", *years))
        for years in (("2019", "2021"), ("2019", "2020", "2021"))
    ]
    found = _run(
        _total(_both(*spans)), _HELD_YEARS, at_one_date=_at_one_date
    ).added_over_years.found

    assert found is not None
    assert not found.certain


@pytest.mark.parametrize("verb", ["share_of", "quotient_of"])
def test_two_series_of_one_amount_that_are_divided_are_found(verb):
    counted = _step(verb, _both(_of("Grants", _K), _of("Total", _K)), _of("Loans", _K))
    found = _run(counted, _EVERY_SERIES, relate=_related).counted_twice.found
    mean = _total(_both(_of("Grants", _K), _of("Total", _K)), "mean")
    averaged = _run(_step(verb, mean, _of("Loans", _K)), _EVERY_SERIES, relate=_related)

    assert found is not None
    assert (found.series, found.certain) == (("dcid:Total", "dcid:Grants"), True)
    assert averaged.counted_twice.found is not None
    assert averaged.counted_twice.found.certain


def test_two_shares_that_are_added_surely_count_nothing_twice():
    """Grants and all aid, each over loans, are two shares, and the money of one is in the other."""
    tree = _both(
        _share(_of("Grants", _K), _of("Loans", _K)),
        _share(_of("Total", _K), _of("Loans", _K)),
    )
    found = _run(tree, _EVERY_SERIES, relate=_related).counted_twice.found

    assert found is not None
    assert (found.series, found.certain) == (("dcid:Total", "dcid:Grants"), False)


@pytest.mark.parametrize(("place", "certain"), [(_K, True), (_N, None)])
def test_only_a_ratio_that_is_read_tells_what_it_divides(place, certain):
    """Kenya's debt is added over two years, and Nigeria's is of one."""
    kept = _HELD_YEARS.table.filter(
        pc.or_(
            pc.equal(_HELD_YEARS.table["observationAbout"], _K),
            pc.equal(_HELD_YEARS.table["time_period"], "2020"),
        )
    )
    both_years = _kept(_ROOT, "time_period", "2020", "2021")
    each = [
        _total(_kept(both_years, "stat_var", f"dcid:{series}"), by, "observationAbout")
        for series, by in (("Owed", "sum"), ("Service", "mean"))
    ]
    ratio = _step(
        "quotient_of",
        *each,
        numerator_by=["observationAbout"],
        denominator_by={"observationAbout": "observationAbout"},
    )
    tree = _total(_kept(ratio, "observationAbout", place), "max", "stat_var")
    found = _run(tree, _built(kept), at_one_date=_at_one_date).added_over_years.found

    assert (found and found.certain) == certain


def _debts(one: str, other: str) -> SeriesRelated:
    names = [each.removeprefix("dcid:") for each in (one, other)]
    if "AllDebt" not in names:
        return SeriesRelated(_APART, True)
    return SeriesRelated(_INCLUDES if names[0] == "AllDebt" else SeriesRelation.INSIDE, True)


@pytest.mark.parametrize(
    ("kept", "part", "certain"),
    [
        ([("AllDebt", _K, "2020"), ("LongDebt", _K, "2021")], "LongDebt", True),
        ([("AllDebt", _K, "2021"), ("LongDebt", _K, "2020")], "LongDebt", True),
        ([("LongDebt", _K, "2020"), ("ShortDebt", _K, "2021")], None, None),
        ([("AllDebt", _K, "2021"), ("LongDebt", _K, "2021")], None, None),
        ([("AllDebt", _K, "2020"), ("LongDebt", _N, "2021")], None, None),
        (
            [("AllDebt", _N, "2020"), ("LongDebt", _K, "2020"), ("ShortDebt", _K, "2021")],
            None,
            None,
        ),
    ],
)
def test_a_debt_and_a_part_of_it_are_added_over_years(kept, part, certain):
    source = pa.table(
        {
            "stat_var": [f"dcid:{series}" for series, _, _ in kept],
            "observationAbout": [place for _, place, _ in kept],
            "time_period": [year for _, _, year in kept],
        }
    )
    count = len(kept)
    rows, nought = pa.array(range(count), pa.int32()), pa.array([0] * count, pa.int32())
    counted = CountedRows(source=source, rows=rows, values=nought, sides=rows)
    known = _knowing(relate=_debts, at_one_date=lambda ref: AtOneDate.MONEY)
    found = added_over_years(Amounts(parts=(counted,)), memberships=known).found
    uncited = _knowing(
        relate=lambda *pair: dataclasses.replace(_debts(*pair), refuses=False),
        at_one_date=lambda ref: AtOneDate.MONEY,
    )

    assert (found and (found.series, found.part, found.certain, found.periods)) == (
        None if part is None else ("dcid:AllDebt", f"dcid:{part}", certain, ("2020", "2021"))
    )
    assert added_over_years(Amounts(parts=(counted,)), memberships=uncited) == Checked()


def test_a_failure_of_several_checks_is_told_once():
    def unreadable(*refs: str) -> Any:
        raise RuntimeError("no relation")

    told: list[None] = []
    known = {"relate": unreadable, "at_one_date": unreadable, "failed": lambda: told.append(None)}
    tree = _share(_of("Health", _K), _of("Total", _K))
    result = _run(tree, _EVERY_SERIES, unmade=True, **known)

    assert result.added_over_years == result.part_of_no_whole == Checked(cut=Cut.AGAIN)
    assert len(told) == 1


@pytest.mark.parametrize("check", ["added_over_years", "part_of_no_whole"])
def test_a_check_with_no_time_left_says_so(check, caplog):
    tree = _step("share_of", _of("Health", _K), _of("Total", _K))
    known = {"relate": _related, "at_one_date": lambda ref: AtOneDate.MONEY}
    result = _run(tree, _EVERY_SERIES, unmade=True, **known, spent=lambda: True)

    assert getattr(result, check) == Checked(cut=Cut.AGAIN)
    assert [record.args[0] for record in caplog.records].count(check) == 1


def _same(one: str, other: str) -> SeriesRelated:
    return SeriesRelated(SeriesRelation.EQUAL, True)


def _share(one: Any, other: Any) -> dict[str, Any]:
    return _step("share_of", one, other)


def _given(data: Any, *donors: str) -> dict[str, Any]:
    return _total(_kept(data, _DONORS, *donors))


def _aid_from(series: Sequence[str], *donors: str) -> Frame:
    """Each series of each donor to Kenya in 2021."""
    tables = [
        _flows(*((donor, float(10 * at + beside + 1)) for beside, donor in enumerate(donors)))
        .table.drop_columns(["stat_var", "status"])
        .append_column("stat_var", pa.array([f"dcid:{name}"] * len(donors)))
        for at, name in enumerate(series)
    ]
    return _built(pa.concat_tables(tables))


_SINGLE = {"single": lambda role, ref: ref not in _GROUPS}
_OUTSIDE, _REVERSED = ShareFault.OUTSIDE, ShareFault.REVERSED
_PARTLY, _UNKNOWN = ShareFault.PARTLY, ShareFault.NOT_KNOWN
_SERIES, _PLACE = "stat_var", "observationAbout"


@pytest.mark.parametrize(
    ("part", "whole", "fault", "dimension"),
    [
        (_of("Health", _K), _of("Total", _K), None, None),
        (_of("Total", _K), _of("Total", _W), None, None),
        (_of("Health", _K), _of("Total", _W), None, None),
        (_of("Total", _K), _of("Net", _K), None, None),
        (_both(_of("Health", _K), _of("Grants", _K)), _of("Total", _K), None, None),
        (_of("Total", _K, _N), _of("Total", _K, _N), None, None),
        (_of("Grants", _K), _of("Loans", _K), _OUTSIDE, _SERIES),
        (_of("Grants", _K), _of("Loans", _W), _OUTSIDE, _SERIES),
        (_of("Total", _K), _of("Total", _N), _OUTSIDE, _PLACE),
        (_of("Total", _K), _of("Health", _K), _REVERSED, _SERIES),
        (_of("Total", _K, _N), _of("Health", _K, _N), _REVERSED, _SERIES),
        (_of("Total", _K), _of("Health", _K, _N), _UNKNOWN, _SERIES),
        (_of("Total", _K), _both(_of("Grants", _K), _of("Loans", _K)), _UNKNOWN, _SERIES),
        (_of("Grants", _K), _of("HealthGrants", _K), _PARTLY, _SERIES),
        (_of("Health", _K), _of("Grants", _K), _PARTLY, _SERIES),
        (_both(_of("Grants", _K), _of("Loans", _K)), _of("Loans", _K), _PARTLY, _SERIES),
        (_of("Total", _K, _N), _of("Total", _K), _PARTLY, _PLACE),
        (_of("Total", _W), _of("Total", _K), _PARTLY, _PLACE),
        (_of("Survey", _K), _of("Total", _K), _UNKNOWN, _SERIES),
        (_both(_of("Loans", _K), _of("Survey", _K)), _of("Grants", _K), _PARTLY, _SERIES),
        (_of("Total", _K), _of("Health", _W), _PARTLY, _SERIES),
        (_of("Total", _K), _less(_of("Health", _K), _of("Survey", _K)), _UNKNOWN, _SERIES),
        (_of("Health", _K), _TOTAL_LESS_GRANTS, _UNKNOWN, ""),
        (_of("Loans", _K), _TOTAL_LESS_GRANTS, None, None),
        (_TOTAL_LESS_GRANTS, _of("Total", _K), None, None),
    ],
)
def test_a_share_is_of_a_whole_that_has_its_part(part, whole, fault, dimension):
    known = {**_SINGLE, "relate": _related}
    found = _run(_share(part, whole), _EVERY_SERIES, **known).part_of_no_whole.found

    assert (found and (found.fault, found.dimension)) == (fault and (fault, dimension))


@pytest.mark.parametrize(
    ("related", "fault"),
    [
        (SeriesRelated(_APART, True), _OUTSIDE),
        (SeriesRelated(_APART), _UNKNOWN),
        (SeriesRelated(_INCLUDES, True), _REVERSED),
        (SeriesRelated(_INCLUDES), _PARTLY),
        (SeriesRelated(SeriesRelation.INSIDE), None),
        (SeriesRelated(SeriesRelation.OVERLAPS, True, forms=True), None),
        (SeriesRelated(SeriesRelation.OVERLAPS, True), _PARTLY),
    ],
)
def test_a_share_is_refused_on_a_fact_that_may_refuse(related, fault):
    tree = _share(_of("Grants", _K), _of("Loans", _K))
    found = _run(tree, _EVERY_SERIES, relate=lambda one, other: related).part_of_no_whole.found

    assert (found and found.fault) == fault


def test_a_part_outside_its_whole_is_named():
    known = {**_SINGLE, "relate": _related}
    of_series = _run(_share(_of("Grants", _K), _of("Loans", _K)), _EVERY_SERIES, **known)
    of_places = _run(_share(_of("Total", _K), _of("Total", _N)), _EVERY_SERIES, **known)

    assert of_series.part_of_no_whole.found == PartOfNoWhole(
        _OUTSIDE, series=("dcid:Grants", "dcid:Loans"), dimension=_SERIES, period="2021", node=0
    )
    assert of_places.part_of_no_whole.found == PartOfNoWhole(
        _OUTSIDE,
        series=("dcid:Total", "dcid:Total"),
        refs=(_K, _N),
        dimension=_PLACE,
        period="2021",
        node=0,
    )


@pytest.mark.parametrize(("nigeria", "fault"), [(4.0, None), (5.0, _UNKNOWN)])
def test_a_share_of_the_largest_of_two_is_known_where_one_is_larger(nigeria, fault):
    data = _places((_K, 5.0), (_N, nigeria))
    tree = _share(_only(_K), _total(_ROOT, "max"))
    found = _run(tree, data, **_SINGLE, relate=_same).part_of_no_whole.found

    assert (found and found.fault) == fault


def test_a_ratio_is_never_compared_with_its_whole():
    tree = _step("quotient_of", _of("Grants", _K), _of("Loans", _K))
    assert _run(tree, _EVERY_SERIES, **_SINGLE, relate=_related).part_of_no_whole.found is None


def test_a_share_is_not_compared_without_a_way_to_relate_series():
    tree = _share(_of("Grants", _K), _of("Loans", _K))
    assert _run(tree, _EVERY_SERIES, **_SINGLE).part_of_no_whole.found is None


_LATER = _places((_K, 1.0, "2020"), (_N, 2.0, "2020"), (_K, 1.0, "2021"), (_W, 4.0, "2021"))
_TWO_YEARS = _share(_only(_K), _only(_N, _W))


@pytest.mark.parametrize(
    ("tree", "fault"),
    [
        (_TWO_YEARS, _OUTSIDE),
        (_kept(_TWO_YEARS, "time_period", "2020"), _OUTSIDE),
        (_kept(_TWO_YEARS, "time_period", "2021"), None),
    ],
    ids=["both", "the-year-outside", "the-sound-year"],
)
def test_a_share_that_a_later_step_leaves_out_is_not_compared(tree, fault):
    found = _run(tree, _LATER, **_SINGLE, relate=_same).part_of_no_whole.found

    assert (found and found.fault) == fault


@pytest.mark.parametrize(
    ("series", "part", "whole", "fault"),
    [
        ("Outflows", (_F,), (_DAC,), None),
        ("Outflows", (_G7,), (_OFFICIAL,), None),
        ("Outflows", (_F,), (_F, _GERMANY, _BANK), None),
        ("Outflows", (_F,), (_GERMANY,), _OUTSIDE),
        ("Outflows", (_BANK,), (_DAC,), _UNKNOWN),
        ("Outflows", (_DAC,), (_F,), _PARTLY),
        ("WithCore", (_F,), (_BANK,), _UNKNOWN),
        ("WithCore", (_F,), (_GERMANY,), _OUTSIDE),
    ],
    ids=[
        "a-donor-of-its-group",
        "a-group-of-a-group",
        "a-donor-of-all",
        "a-donor-of-another",
        "a-donor-its-group-lacks",
        "a-group-of-its-donor",
        "money-that-the-other-passes-on",
        "money-that-the-other-does-not",
    ],
)
def test_a_share_of_what_donors_give(series, part, whole, fault):
    data = _aid_from((series,), _F, _GERMANY, _BANK, _DAC, _G7, _OFFICIAL)
    known = {**_SINGLE, "relate": _related_of_donors, "passes_on": _passes_on}
    tree = _share(_given(_ROOT, *part), _given(_ROOT, *whole))
    found = _run(tree, data, **known).part_of_no_whole.found

    assert (found and found.fault) == fault


@pytest.mark.parametrize(
    ("part", "refs"),
    [((_F, _BANK), (_BANK,)), ((_F, _GERMANY), ())],
    ids=["a-donor-the-whole-lacks", "each-in-the-whole"],
)
def test_a_donor_of_the_part_that_the_whole_has_nothing_of_is_named(part, refs):
    data = _aid_from(("Outflows",), _F, _GERMANY, _BANK)
    known = {**_SINGLE, "relate": _related_of_donors, "passes_on": _passes_on}
    tree = _share(_given(_ROOT, *part), _given(_ROOT, _F, _GERMANY))
    found = _run(tree, data, **known).part_of_no_whole.found

    assert (found.refs if found else ()) == refs
    assert found is None or (found.fault, found.dimension, found.lacking) == (
        _PARTLY,
        _DONORS,
        True,
    )


def test_a_donor_that_the_whole_has_in_another_year_is_named_for_its_own():
    rows = [(_F, "2020"), (_BANK, "2020"), (_F, "2021"), (_BANK, "2021")]
    part, whole = (
        _built(
            pa.concat_tables(
                [
                    _flows((donor, 1.0), time_period=year).table.drop_columns(["status"])
                    for donor, year in held
                ]
            )
        )
        for held in (rows, rows[:3])
    )
    tree = _share(*(_total(root, by="financingRecipient") for root in (_ROOT, _SECOND)))
    found = _run(tree, part, whole, **_SINGLE, relate=_same).part_of_no_whole.found

    assert found is not None and found.lacking
    assert (found.refs, found.period) == ((_BANK,), "2021")


@pytest.mark.parametrize(
    ("whole", "refs"), [((_F,), (_BANK, _F)), ((_F, _GERMANY), (_BANK,))], ids=["one", "several"]
)
def test_one_of_several_donors_of_the_whole_is_not_named(whole, refs):
    data = _aid_from(("Outflows",), _BANK, _F, _GERMANY)
    tree = _share(_given(_ROOT, _BANK), _given(_ROOT, *whole))
    found = _run(tree, data, relate=_related_of_donors).part_of_no_whole.found

    assert found is not None and (found.fault, found.refs) == (_UNKNOWN, refs)


_MANY = frozenset(f"dcid:Line{at}" for at in range(400))


@pytest.mark.parametrize("told", [SeriesRelation.APART, SeriesRelation.NOT_KNOWN])
@pytest.mark.parametrize("verb", [_both, _share])
def test_two_sums_of_many_variables_are_not_compared_one_by_one(verb, told):
    asked = []

    def relate(one: str, other: str) -> SeriesRelated:
        asked.append((one, other))
        same = one == other
        return SeriesRelated(SeriesRelation.EQUAL if same else SeriesRelation.NOT_KNOWN)

    data = _series(("Mine", _K, 1.0), ("Theirs", _K, 2.0))
    sums = {"dcid:Mine": _MANY, "dcid:Theirs": frozenset(f"{ref}b" for ref in _MANY)}
    result = _run(
        verb(_of("Mine", _K), _of("Theirs", _K)),
        data,
        **_SINGLE,
        relate=relate,
        relate_sums=lambda ones, others: SeriesRelated(told, refuses=True),
        variables=lambda ref: sums.get(ref, frozenset({ref})),
    )

    found = result.counted_twice.found or result.part_of_no_whole.found
    assert (found is None or found.certain) is (told is SeriesRelation.APART)
    assert len(asked) < 5 * len(_MANY)


def _share_of_lines(part: Collection[str], whole: Collection[str]) -> Amounts:
    """What the share of one sum of series in another adds up, both in Kenya in 2021."""
    counted, divisor = (
        Feed(frame=frame, amounts=None, rows=frame.table, on={"time_period": "time_period"})
        for frame in (_series(*((name, _K, 1.0) for name in names)) for names in (part, whole))
    )
    result = pa.table({"time_period": ["2021"]})
    return fed(result, [counted], divisor=dataclasses.replace(divisor, whole=True))


@pytest.mark.parametrize("doubled", [False, True])
def test_a_whole_of_many_series_is_checked_in_its_time(doubled):
    """The aid to a country has hundreds of series, and its part some of the same. The whole alone
    has 19,900 pairs, and the check has the time to relate 2,000. The two series that share amounts
    are the first and the last by name."""
    names = [f"Line{at:03}" for at in range(200)]
    pair = {f"dcid:{names[0]}", f"dcid:{names[-1]}"} if doubled else set()
    asked = []

    def relate(one: str, other: str) -> SeriesRelated:
        asked.append((one, other))
        if one == other:
            return SeriesRelated(SeriesRelation.EQUAL)
        return SeriesRelated(SeriesRelation.EQUAL if {one, other} == pair else _APART, True)

    def relate_sums(ones: frozenset[str], others: frozenset[str]) -> SeriesRelated:
        meet = ones & others or (pair & ones and pair & others)
        return SeriesRelated(_NOT_KNOWN if meet else _APART)

    checked = counted_twice(
        _share_of_lines(names[-1:], names),
        memberships=_knowing(
            relate=relate, relate_sums=relate_sums, spent=lambda: len(asked) > 2_000
        ),
    )

    assert checked.cut is None
    assert set(checked.found.series if checked.found else ()) == pair


def test_a_share_relates_no_two_series_where_its_whole_has_each_of_its_part():
    names = [f"Line{at:03}" for at in range(40)]
    asked = set()

    def relate(one: str, other: str) -> SeriesRelated:
        asked.add(frozenset((one, other)))
        return SeriesRelated(SeriesRelation.EQUAL if one == other else _APART)

    amounts = _share_of_lines(names[20:], names)

    assert part_of_no_whole(amounts, memberships=_knowing(relate=relate)) == Checked()
    # Each series of the part is asked once whether it is a ratio of the whole.
    assert len(asked) <= 20


def test_the_time_of_a_check_ends_while_two_sums_are_compared():
    asked = []

    def relate(one: str, other: str) -> SeriesRelated:
        asked.append((one, other))
        return SeriesRelated(SeriesRelation.APART, refuses=True)

    sums = {"dcid:Mine": _MANY, "dcid:Theirs": frozenset(f"{ref}b" for ref in _MANY)}
    result = _run(
        _share(_of("Mine", _K), _of("Theirs", _K)),
        _series(("Mine", _K, 1.0), ("Theirs", _K, 2.0)),
        **_SINGLE,
        relate=relate,
        spent=lambda: bool(asked),
        variables=lambda ref: sums.get(ref, frozenset({ref})),
        unmade=True,
    )

    assert result.part_of_no_whole == Checked(cut=Cut.AGAIN)
    assert len(asked) < len(_MANY)


def test_a_member_that_joined_later_is_not_known_to_be_in_the_whole():
    def joined(role: str, one: str, other: str, shared: str, period: str) -> PlaceOverlap:
        return PlaceOverlap(places=(one, other), shared=shared, in_some_years=_DAC)

    known = {**_SINGLE, "relate": _related_of_donors, "shared_in": joined}
    tree = _share(_given(_ROOT, _F), _given(_ROOT, _DAC))
    found = _run(tree, _aid_from(("Outflows",), _F, _DAC), **known).part_of_no_whole.found

    assert found is not None
    assert (found.fault, found.refs, found.dimension) == (_UNKNOWN, (_F, _DAC), _DONORS)


def _shared_aid(**aid: Mapping[str, Sequence[float]]) -> Frame:
    """The aid of donors to each recipient."""
    tables = [
        _flows(
            *((donor, value) for donor, values in given.items() for value in values),
            financingRecipient=recipient,
            financingRecipient_party_kind="party",
        ).table
        for recipient, given in aid.items()
    ]
    return _built(pa.concat_tables(tables))


_TO = "financingRecipient"
_KEYED, _POOLED = {"numerator_by": [_TO], "denominator_by": {_TO: _TO}}, {"numerator_by": [_TO]}


@pytest.mark.parametrize("by", [_KEYED, _POOLED, {}], ids=["keyed", "pooled", "one-figure"])
@pytest.mark.parametrize(
    ("others", "outside"),
    [
        ({_GERMANY: [3.0]}, True),
        ({_GERMANY: [3.0], _BANK: [200.0]}, False),
        # The bank takes back more than it gives, so that a member can be more than the whole.
        ({_GERMANY: [30.0], _BANK: [-20.0]}, False),
        ({_GERMANY: [3.0], _BANK: [-1.0]}, True),
        ({_GERMANY: [-3.0]}, False),
    ],
    ids=["larger", "smaller", "less-than-the-gifts", "more-than-the-gifts", "other-sign"],
)
def test_a_total_larger_than_the_whole_that_left_it_out_is_no_share_of_it(by, others, outside):
    data = _shared_aid(KEN={_DAC: [30.0], **others}, NGA={_DAC: [30.0], **others})
    share = _step("share_of", _kept(_ROOT, _DONORS, _DAC), _ROOT, **by)
    found = _run(share, data, by_members=True, **_SINGLE, relate=_same).part_of_no_whole.found

    assert found is not None
    told = (found.fault, found.refs, found.dimension, found.period, found.node)
    assert (told == (ShareFault.LARGER, (_DAC,), _DONORS, "2021", 0)) is outside
    assert found.certain is outside


@pytest.mark.parametrize(
    ("relation", "refuses", "certain"),
    [
        (SeriesRelation.INSIDE, True, True),
        (SeriesRelation.INSIDE, False, False),
        (SeriesRelation.INCLUDES, False, False),
        (SeriesRelation.NOT_KNOWN, False, False),
    ],
)
def test_a_total_of_another_series_may_be_larger_than_the_whole(relation, refuses, certain):
    part = _aid_from(("Grants",), _GERMANY, _BANK, _DAC)
    whole = _aid_from(("Outflows",), _GERMANY, _DAC)
    share = _step("share_of", _kept(_ROOT, _DONORS, _DAC), _SECOND)
    known = {**_SINGLE, "relate": lambda one, other: SeriesRelated(relation, refuses)}
    found = _run(share, part, whole, by_members=True, **known)

    assert _values(found) == [300.0]
    assert found.part_of_no_whole.certain is certain


def test_a_figure_that_a_later_step_leaves_out_refuses_no_share():
    data = _shared_aid(
        KEN={_DAC: [30.0], _GERMANY: [3.0]}, NGA={_DAC: [30.0], _GERMANY: [3.0], _BANK: [200.0]}
    )
    share = _step("share_of", _kept(_ROOT, _DONORS, _DAC), _ROOT, **_KEYED)
    for recipient, certain in ((_K, True), (_N, False)):
        kept = _run(_kept(share, _TO, recipient), data, by_members=True, **_SINGLE, relate=_same)
        assert kept.part_of_no_whole.certain is certain


@pytest.mark.parametrize(("inside", "fault"), [(True, None), (False, _UNKNOWN)])
def test_a_total_may_have_a_party_though_its_members_are_not_declared(inside, fault):
    asked = []

    def told(role: str, ref: str, total: str) -> bool:
        asked.append((role, ref, total))
        return inside

    known = {**_SINGLE, "relate": _related_of_donors, "inside": told, "parties": lambda ref: None}
    tree = _share(_given(_ROOT, _F), _given(_ROOT, _DAC))
    found = _run(tree, _aid_from(("Outflows",), _F, _DAC), **known).part_of_no_whole.found

    assert (found and found.fault) == fault
    assert asked == [(_DONORS, _F, _DAC)]


def _by_subject(one: str, other: str) -> SeriesRelated:
    """Loans count another subject than the rest."""
    if ("Loans" in one) != ("Loans" in other):
        return SeriesRelated(_NOT_KNOWN, ratio=True)
    return _related(one, other)


@pytest.mark.parametrize(
    ("part", "whole", "fault"),
    [
        (_of("Health", _K), _of("Loans", _K), None),
        (_of("Health", _K), _of("Loans", _N), None),
        (_of("Health", _K), _less(_of("Loans", _K), _of("Loans", _N)), None),
        (_of("Health", _K), _less(_of("Loans", _K), _of("Survey", _K)), _UNKNOWN),
        (_of("Health", _K), _both(_of("Loans", _K), _of("Survey", _K)), _UNKNOWN),
        (_both(_of("Grants", _K), _of("Survey", _K)), _of("Loans", _K), None),
    ],
)
def test_an_amount_over_one_of_another_subject_is_no_share_to_ask_about(part, whole, fault):
    known = {**_SINGLE, "relate": _by_subject}
    found = _run(_share(part, whole), _EVERY_SERIES, **known).part_of_no_whole.found

    assert (found and found.fault) == fault


def test_each_donor_as_a_share_of_a_group_refuses_nothing():
    """The table lists a bank that is no DAC country beside France, which is one."""
    known = {**_SINGLE, "relate": _related_of_donors}
    whole = _given(_ROOT, _DAC)
    tree = _step(
        "share_of",
        _kept(_ROOT, _DONORS, _F, _BANK),
        whole,
        numerator_by=[_DONORS],
    )
    found = _run(tree, _aid_from(("Outflows",), _F, _BANK, _DAC), **known).part_of_no_whole.found

    assert found is not None
    assert (found.certain, found.refs) == (False, (_BANK, _DAC))


def _by_year(data: Any) -> dict[str, Any]:
    by = ["time_period", _BY_GENDER]
    return _step("aggregate", data, aggregation="sum", group_by=by)


def _changed(data: Any, start: str, end: str) -> dict[str, Any]:
    window = {"window_start": start, "window_end": end}
    return _step("growth", data, **window, change="absolute", entity_by=[_BY_GENDER])


def _share_by_gender(part: Any, whole: Any) -> dict[str, Any]:
    return _step("share_of", part, whole, numerator_by=[_BY_GENDER])


def _amounts_of(*cells: tuple[str, str, str]) -> Frame:
    """An amount for each series, place and period."""
    return _frame(
        [
            {
                "stat_var": f"dcid:{series}",
                "observationAbout": place,
                _BY_GENDER: "Female",
                "time_period": period,
                "value": float(at * at + 1),
            }
            for at, (series, place, period) in enumerate(cells)
        ]
    )


def _aid_in(*held: tuple[str, str], years: Sequence[str] = ("2019", "2021")) -> Frame:
    return _amounts_of(*((*each, year) for year in years for each in held))


def _only_by_year(place: str, *, series: str = "Total") -> dict[str, Any]:
    kept = _kept(_ROOT, "stat_var", f"dcid:{series}")
    return _by_year(_kept(kept, "observationAbout", place))


_KENYA_2021, _KENYA_2019 = ("Total", _K, "2021"), ("Total", _K, "2019")
_OF_NIGERIA = [("Total", _N, year) for year in ("2019", "2021")]
_TWO_CHANGES = _share_by_gender(
    _changed(_by_year(_ROOT), "2019", "2021"), _changed(_by_year(_SECOND), "2019", "2021")
)


@pytest.mark.parametrize(
    ("part", "whole", "fault", "lacking"),
    [
        (_aid_in(("Total", _K)), _aid_in(("Total", _K), ("Total", _N)), None, None),
        (_aid_in(("Total", _K)), _aid_in(("Total", _N)), _OUTSIDE, None),
        (
            _aid_in(("Total", _K), ("Total", _N)),
            _aid_in(("Total", _K)),
            _PARTLY,
            (_N, "2021"),
        ),
        (
            _aid_in(("Total", _K)),
            _amounts_of(_KENYA_2021, *_OF_NIGERIA),
            _PARTLY,
            (_K, "2019"),
        ),
        (
            _aid_in(("Total", _K)),
            _amounts_of(_KENYA_2019, *_OF_NIGERIA),
            _OUTSIDE,
            None,
        ),
        (_aid_in(("Survey", _K)), _aid_in(("Total", _K)), _UNKNOWN, None),
    ],
    ids=[
        "in-both-years",
        "in-neither-year",
        "one-place-of-two",
        "not-in-the-first-year",
        "not-in-the-last-year",
        "of-a-series-not-known",
    ],
)
def test_a_share_of_a_change_is_asked_for_each_of_its_years(part, whole, fault, lacking):
    known = {**_SINGLE, "relate": _related}
    found = _run(_TWO_CHANGES, part, whole, **known).part_of_no_whole.found

    assert (found and found.fault) == fault
    assert ((*found.refs, found.period) if found and found.lacking else None) == lacking


@pytest.mark.parametrize(
    "whole", [_only_by_year(_A), _only_by_year(_W)], ids=["its-total", "the-world"]
)
@pytest.mark.parametrize("member", [("Total", _K), ("Health", _A)], ids=["a-place", "a-series"])
@pytest.mark.parametrize("first", ["less", "change"])
def test_a_total_less_a_member_changes_within_the_change_of_the_total(whole, member, first):
    def change(tree: Any) -> dict[str, Any]:
        return _changed(tree, "2019", "2021")

    total, less = _only_by_year(_A), _only_by_year(member[1], series=member[0])
    part = (
        change(_step("compare", less, total, on=[_BY_GENDER]))
        if first == "less"
        else _step("compare", change(less), change(total), on=[_BY_GENDER])
    )
    data = _aid_in(*((series, place) for series in ("Total", "Health") for place in (_W, _A, _K)))
    found = _run(_share_by_gender(part, change(whole)), data, **_SINGLE, relate=_related)

    assert found.part_of_no_whole == Checked()


def _change_between(
    place: str, start: str | None, end: str, *, first: str = "Total"
) -> tuple[CountedRows, ...]:
    """The amount of `end` less that of `start`, of the series `first`."""
    row = pa.array([0], pa.int32())
    return tuple(
        CountedRows(
            source=pa.table(
                {
                    "stat_var": [f"dcid:{series}"],
                    "observationAbout": [place],
                    "time_period": [period],
                }
            ),
            rows=row,
            values=row,
            sides=row,
            taken=taken,
        )
        for series, period, taken in (("Total", end, False), (first, start, True))
        if period is not None
    )


@pytest.mark.parametrize(
    ("start", "taken", "first", "fault"),
    [
        ("2019", "2019", "Total", None),
        ("2019/2020", "2019/2020", "Total", None),
        ("2019", "2018/2019", "Total", _UNKNOWN),
        ("2019", "2019/2021", "Total", _UNKNOWN),
        ("2019/2021", "2019/2021", "Total", _UNKNOWN),
        ("2019", None, "Total", None),
        ("2019", "2019", "Survey", _UNKNOWN),
    ],
    ids=[
        "a-year",
        "a-span",
        "a-longer-start",
        "to-the-end",
        "both-to-the-end",
        "no-start",
        "a-start-not-known",
    ],
)
def test_what_a_whole_takes_away_is_of_a_part_where_their_periods_meet(start, taken, first, fault):
    row = pa.array([0], pa.int32())
    part = _change_between(_K, start, "2021", first=first)
    whole = Divisors(
        parts=_change_between(_W, taken, "2021"),
        sums=row,
        values=row,
        counted=part,
        quotients=row,
        whole=True,
    )
    amounts = Amounts(parts=part, divisors=(whole,))
    found = part_of_no_whole(amounts, memberships=_knowing(**_SINGLE, relate=_related)).found

    assert (found and found.fault) == fault


_IN_A_WHOLE = [
    (("Total", _K), ("Total", _W)),
    (("Health", _K), ("Total", _K)),
    (("Health", _K), ("Total", _W)),
]


@pytest.mark.parametrize(("part", "whole"), _IN_A_WHOLE, ids=["place", "series", "both"])
@pytest.mark.parametrize(
    "tree", [_TWO_CHANGES, _share_by_gender(_by_year(_ROOT), _by_year(_SECOND))]
)
def test_a_share_of_a_total_needs_no_two_amounts_compared(part, whole, tree, monkeypatch):
    monkeypatch.setattr(shared_amounts, "_MOST_STEPS", 0)
    checked = _run(tree, _aid_in(part), _aid_in(whole), **_SINGLE, relate=_related)

    assert checked.part_of_no_whole == Checked()


@pytest.mark.parametrize(("part", "whole"), _IN_A_WHOLE, ids=["place", "series", "both"])
@pytest.mark.parametrize(("steps", "cut"), [(1000, None), (0, Cut.LASTING)])
def test_a_part_that_too_many_totals_have_is_compared_in_pairs(
    part, whole, steps, cut, monkeypatch
):
    monkeypatch.setattr(shared_amounts, "_MOST_WIDENED", 0)
    monkeypatch.setattr(shared_amounts, "_MOST_STEPS", steps)
    known = {**_SINGLE, "relate": _related}
    checked = _run(_TWO_CHANGES, _aid_in(part), _aid_in(whole), unmade=True, **known)

    assert checked.part_of_no_whole == Checked(cut=cut)


def _atoms_of(boxes: Sequence[tuple[Any, ...]]) -> set[Hashable]:
    return {
        (atom, country, period)
        for name, place, period in boxes
        for atom in _ATOMS[name]
        for country in _inside(place)
    }


def _wrong_share(
    part: Mapping[str, _Counted], whole: Mapping[str, _Counted], checked: Checked[PartOfNoWhole]
) -> str | None:
    """What is wrong with `checked` by the parts of every series in every country and year, given
    what each value of the two adds and takes away. What a value adds back of an amount it takes away
    is of neither in a year that the whole only takes away."""
    refusable = set()
    sound = True
    for value in part:
        counted, less, held, taken = (
            [tuple(box) for box, count in counts.items() for _ in range(sign * count)]
            for counts in (_settled_boxes(part[value]), _settled_boxes(whole[value]))
            for sign in (1, -1)
        )
        mine, theirs, away = _atoms_of(counted), _atoms_of(held), _atoms_of(taken)
        gone = {year for *_, year in away} - {year for *_, year in theirs}
        mine -= {atom for atom in mine & _atoms_of(less) if atom[-1] in gone}
        sound = sound and mine <= theirs - away
        if held and taken:
            years = {year for *_, year in mine}
            starts = _atoms_of([box for box in less if box[-1] not in years])
            sound = sound and starts <= away - theirs
        if not mine & theirs:
            refusable.add(_OUTSIDE)
        if theirs < mine:
            refusable.add(_REVERSED)
    if (found := checked.found) is None:
        return None if sound or checked.cut is not None else "an unsound share in silence"
    return "refused without cause" if found.certain and found.fault not in refusable else None


def _settled_boxes(boxes: _Counted) -> Counter[tuple[Any, ...]]:
    counts: Counter[tuple[Any, ...]] = Counter()
    for _, sign, *box in boxes:
        counts[tuple(box)] += sign
    return counts


def _change_of(tree: _Tree) -> _Tree:
    """What `tree` has in the last year less what it has in the first."""
    start, end = _YEAR_PAIR
    less = [(on, -sign, *box) for on, sign, *box in tree.boxes[start]]
    return _Tree(_changed(tree.recipe, start, end), {"": [*tree.boxes[end], *less]})


def _random_share_faults(
    *, seed: int, trees: int, of_changes: bool
) -> tuple[list[str], Counter[str]]:
    rng, world = random.Random(seed), _WORLDS["places"]
    data = world.data(_YEAR_PAIR)
    faults: list[str] = []
    seen: Counter[str] = Counter()
    for _ in range(trees):
        series = rng.sample(world.series, rng.choice((1, 2, 3)))
        part, whole = (_random_tree(rng, world, series, rng.choice((1, 1, 2, 3))) for _ in "ab")
        if of_changes:
            part, whole = _change_of(part), _change_of(whole)
        tree = _share_by_gender(part.recipe, whole.recipe)
        try:
            found = _run(
                tree, data, **_SINGLE, relate=_related, failed=_fails, unmade=True
            ).part_of_no_whole
        except AnalysisRefused:
            # A whole that adds up to zero.
            continue
        seen[found.found.fault if found.found else found.cut or "sound"] += 1
        if (wrong := _wrong_share(part.boxes, whole.boxes, found)) is not None:
            faults.append(f"{wrong}: {part.boxes} of {whole.boxes} gave {found}")
    return faults, seen


@pytest.mark.parametrize(
    ("of_changes", "seen"),
    [
        # No tree has a group total that its whole leaves out.
        (False, {"sound", Cut.LASTING, *ShareFault} - {ShareFault.LARGER}),
        (True, {"sound", _OUTSIDE, _PARTLY, _UNKNOWN}),
    ],
    ids=["amounts", "changes"],
)
def test_random_shares_are_refused_only_where_a_count_of_every_atom_is(of_changes, seen):
    faults, ends = _random_share_faults(seed=11, trees=80, of_changes=of_changes)

    assert faults == []
    assert ends.keys() == seen


def _broken_down(series: str, axis: str | None) -> Frame:
    row = {
        "stat_var": f"dcid:{series}",
        "observationAbout": _K,
        "time_period": "2021",
        "value": 1.0,
    }
    return _frame([row if axis is None else {**row, axis: "Code1"}])


@pytest.mark.parametrize("axis", [None, "stat_var_line", "stat_var_purpose"])
def test_a_series_broken_down_is_compared_with_one_that_is_not(axis):
    """The code of a variable that is one alone says nothing the variable does not."""
    frames = _broken_down("Total", "stat_var_line"), _broken_down("Grants", axis)
    known = {**_SINGLE, "relate": _related}
    both = _run(_both(_total(_ROOT), _total(_SECOND)), *frames, **known).counted_twice.found
    share = _run(_share(_total(_SECOND), _total(_ROOT)), *frames, **known).part_of_no_whole.found

    assert both is not None and both.certain
    assert share is None


@pytest.mark.parametrize(
    ("part", "whole", "fault"),
    [("stat_var_line", None, None), (None, "stat_var_line", _UNKNOWN)],
    ids=["a-code-of-all", "all-of-a-code"],
)
def test_a_code_of_a_sum_is_in_the_sum_of_every_code(part, whole, fault):
    sums = {"dcid:Total": frozenset({"dcid:Grants", "dcid:Loans"})}
    known = {
        **_SINGLE,
        "relate": _related,
        "variables": lambda ref: sums.get(ref, frozenset({ref})),
    }
    frames = _broken_down("Total", part), _broken_down("Total", whole)
    found = _run(_share(_total(_ROOT), _total(_SECOND)), *frames, **known).part_of_no_whole.found

    assert (found and found.fault) == fault


_TWICE = _both(_of("Grants", _K), _of("Total", _K))
_ADDED_YEARS = _years("Owed", "2020", "2021")


def _over(tree: dict[str, Any], steps: int) -> dict[str, Any]:
    for _ in range(steps):
        tree = _total(tree, "max", "time_period")
    return tree


@pytest.mark.parametrize("after", [0, 1, 2])
@pytest.mark.parametrize(
    ("name", "tree", "data", "verb"),
    [
        ("counted_twice", _TWICE, _EVERY_SERIES, "sum_of"),
        ("counted_twice", _both(_TWICE, _of("Loans", _K)), _EVERY_SERIES, "sum_of"),
        ("added_over_years", _ADDED_YEARS, _HELD_YEARS, "aggregate"),
        (
            "part_of_no_whole",
            _share(_of("Loans", _K), _of("Grants", _K)),
            _EVERY_SERIES,
            "share_of",
        ),
    ],
)
def test_a_certain_fault_names_the_first_step_that_has_it(name, tree, data, verb, after):
    known = {**_SINGLE, "relate": _related, "at_one_date": _at_one_date}
    evaluation = _run(_over(tree, after), data, **known)
    found = getattr(evaluation, name).found
    deepest = max(step.node for step in evaluation.steps if step.verb == verb)

    assert found is not None and found.certain
    assert found.node == deepest


def test_of_two_faults_the_one_of_the_first_step_is_named():
    """A sum of grants and all aid, above one of all aid and loans."""
    below = _both(_of("Total", _K), _of("Loans", _K))
    found = _run(
        _both(below, _of("Grants", _K)), _EVERY_SERIES, relate=_related
    ).counted_twice.found

    assert found is not None
    assert (found.series, found.node) == (("dcid:Total", "dcid:Loans"), 1)


def test_a_fault_whose_step_is_not_found_in_time_names_none():
    """However many times the check may ask before its time is over."""
    nodes = set[int | None]()
    for most in range(40):
        asked = iter(range(most))
        known = {"relate": _related, "spent": lambda asked=asked: next(asked, None) is None}
        found = _run(_over(_TWICE, 2), _EVERY_SERIES, unmade=True, **known).counted_twice.found
        if found is not None and found.certain:
            nodes.add(found.node)

    assert nodes == {None, 2}


_MADE_UP = {"at_one_date": _at_one_date, "relate": _related}


@pytest.mark.parametrize(
    ("check", "tree", "data"),
    [
        (
            "counted_twice",
            _both(_both(_of("Survey", _K), _of("Total", _K)), _of("Health", _W)),
            _EVERY_SERIES,
        ),
        ("added_over_years", _years("Other", "2019", "2020"), _HELD_YEARS),
        ("part_of_no_whole", _share(_of("Survey", _K), _of("Total", _K)), _EVERY_SERIES),
    ],
)
def test_a_possible_finding_says_that_a_surer_one_was_not_looked_for_to_the_end(check, tree, data):
    """However many times the check may ask before its time is over, it ends in one outcome."""
    ends = set[tuple[bool, Cut | None]]()
    for most in range(80):
        asked = iter(range(most))
        known = {**_MADE_UP, "spent": lambda asked=asked: next(asked, None) is None}
        checked = getattr(_run(tree, data, unmade=True, **known), check)
        assert not checked.certain
        ends.add((checked.found is not None, checked.cut))

    assert ends >= {(False, Cut.AGAIN), (True, None)}
    assert ends <= {(False, Cut.AGAIN), (True, Cut.AGAIN), (True, None)}
    assert (True, Cut.AGAIN) in ends or check == "part_of_no_whole"


@pytest.mark.parametrize("check", ["counted_twice", "part_of_no_whole"])
def test_a_search_past_its_steps_is_cut_for_good(check, monkeypatch):
    several = _both(_both(_of("Total", _K), _of("Survey", _K)), _of("Health", _W))
    tree = several if check == "counted_twice" else _share(several, _of("Loans", _K))
    ends = set[tuple[bool, Cut | None]]()
    for most in range(60):
        monkeypatch.setattr(shared_amounts, "_MOST_STEPS", most)
        checked = getattr(_run(tree, _EVERY_SERIES, relate=_related, unmade=True), check)
        ends.add((checked.found is not None, checked.cut))
    assert (False, Cut.LASTING) in ends
    assert {cut for _, cut in ends} == {Cut.LASTING, None}


def test_a_sum_of_more_amounts_than_the_check_may_hold_is_not_checked():
    names = ["stat_var", "observationAbout", "time_period"]
    source = _places((_W, 1.0), (_K, 1.0)).table.select(names)
    rows, nought = pa.array([0, 1], pa.int32()), pa.array([0, 0], pa.int32())
    amounts = Amounts(parts=(CountedRows(source=source, rows=rows, values=nought, sides=rows),))
    held = [counted_twice(amounts, memberships=_knowing(most_rows=most)).cut for most in (2, 1)]

    assert held == [None, Cut.LASTING]


def test_an_overlap_of_places_says_that_the_search_for_a_certain_one_was_cut(monkeypatch):
    tree = _of("Total", _W, _K)
    whole = _run(tree, _EVERY_SERIES, relate=_related).counted_twice
    monkeypatch.setattr(SeriesCheck, "certain", lambda self: Checked(cut=Cut.LASTING))
    short = _run(tree, _EVERY_SERIES, relate=_related).counted_twice

    assert whole.found is not None
    assert (short.found, whole.cut, short.cut) == (whole.found, None, Cut.LASTING)


def test_two_places_that_nobody_could_read_are_checked_again():
    known = {"places": lambda _: [PlacesNotTold(frozenset({_W}), frozenset({_K}), named=False)]}
    result = _run(_both(_only(_W), _only(_K)), _places((_W, 9.0), (_K, 1.0)), unmade=True, **known)

    assert result.counted_twice == Checked(cut=Cut.AGAIN)


def _breaks(*_: Any) -> Any:
    raise ReadFailed


_EVERY_PLACE = _places((_W, 9.0), (_A, 4.0), (_K, 1.0), (_N, 2.0))


def _but_kenya_and_nigeria(refs: Collection[str]) -> list[PlaceOverlap | PlacesNotTold]:
    """Every overlap of `refs`, with those two not read."""
    unread = PlacesNotTold(frozenset({_K}), frozenset({_N}), named=False)
    return [*_overlaps(refs), *([unread] if {_K, _N} <= set(refs) else [])]


_AFRICA_LESS_KENYA = _less(_both(_only(_W), _only(_A)), _only(_K))
_DONOR_ROWS = _by_donors(("Core",))
_OF_KENYA = _share(_of("Total", _K), _of("Total", _W))


@pytest.mark.parametrize(
    ("check", "tree", "data", "broken"),
    [
        ("counted_twice", _AFRICA_LESS_KENYA, _EVERY_PLACE, "left_over"),
        ("counted_twice", _AFRICA_LESS_KENYA, _EVERY_PLACE, "places"),
        ("counted_twice", _AFRICA_LESS_KENYA, _EVERY_PLACE, "shared_in"),
        (
            "counted_twice",
            _less(_less(_only(_W), _only(_K)), _only(_A)),
            _EVERY_PLACE,
            "ahead",
        ),
        (
            "counted_twice",
            _less(_of("Total", _W, _K), _of("Health", _N)),
            _EVERY_SERIES,
            {"places": _but_kenya_and_nigeria},
        ),
        ("counted_twice", _both(_of("Health", _K), _of("Total", _K)), _EVERY_SERIES, "relate"),
        ("counted_twice", _both(_by("Core", _F), _by("Core", _DAC)), _DONOR_ROWS, "party"),
        ("added_over_years", _years("Owed", "2019", "2020"), _HELD_YEARS, "at_one_date"),
        ("part_of_no_whole", _share(_of("Total", _K), _of("Total", _N)), _EVERY_SERIES, "single"),
        ("part_of_no_whole", _OF_KENYA, _EVERY_SERIES, "shared_in"),
        ("part_of_no_whole", _OF_KENYA, _EVERY_SERIES, "places"),
    ],
)
def test_a_check_with_a_read_that_fails_is_one_to_make_again(check, tree, data, broken):
    told: list[None] = []
    known = {} if data is _EVERY_PLACE else _MADE_UP
    broken = {broken: _breaks} if isinstance(broken, str) else broken
    known = {**known, **broken, "failed": lambda: told.append(None)}
    checked = getattr(_run(tree, data, unmade=True, **known), check)

    assert (checked.certain, checked.cut, len(told)) == (False, Cut.AGAIN, 1)


def test_places_that_could_not_be_read_are_not_taken_for_apart():
    """Two series of Kenya that share amounts, less one of Africa, which may have them."""
    tree = _less(_both(_of("Total", _K), _of("Net", _K)), _of("Total", _A))
    data = _series(("Total", _K, 5.0), ("Net", _K, 3.0), ("Total", _A, 9.0))
    whole = _run(tree, data, **_MADE_UP).counted_twice
    failed = _run(tree, data, unmade=True, **_MADE_UP, places=_breaks).counted_twice

    assert whole.found is not None
    assert not whole.certain
    assert (failed.certain, failed.cut) == (False, Cut.AGAIN)


def test_an_overlap_found_beside_a_failed_read_may_be_told_better_again():
    """Aid of the World and of a place that nobody could read."""
    known = {
        "places": lambda _: [PlacesNotTold(frozenset({_W}), frozenset({_K}), named=False)],
        "relate": _related,
    }
    checked = _run(
        _both(_of("Health", _W), _of("Total", _K)), _EVERY_SERIES, unmade=True, **known
    ).counted_twice

    assert checked.found is not None
    assert (checked.certain, checked.cut) == (False, Cut.AGAIN)


_K_AND_N = _of("Grants", _K, _N)
_GRANTS_K = _of("Grants", _K)
_SPAN = _years("Service", "2019", "2020", "2021")
_ITS_ENDS = _years("Service", "2019", "2021")


@pytest.mark.parametrize(
    ("tree", "data", "series", "place", "periods"),
    [
        (_both(_K_AND_N, _GRANTS_K), _EVERY_SERIES, "Grants", _K, ("2021",)),
        (_both(_GRANTS_K, _K_AND_N), _EVERY_SERIES, "Grants", _K, ("2021",)),
        (_both(_K_AND_N, _of("Grants", _N)), _EVERY_SERIES, "Grants", _N, ("2021",)),
        (
            _both(_both(_of("Debt", _W), _GRANTS_K), _K_AND_N),
            _EVERY_SERIES,
            "Grants",
            _K,
            ("2021",),
        ),
        (
            _less(_both(_of("Grants", _K, _W), _GRANTS_K), _of("Grants", _W)),
            _EVERY_SERIES,
            "Grants",
            _K,
            ("2021",),
        ),
        (_both(_ITS_ENDS, _SPAN), _HELD_YEARS, "Service", _K, ("2019", "2021")),
        (
            _step("quotient_of", _both(_ITS_ENDS, _SPAN), _years("Other", "2019", "2020", "2021")),
            _HELD_YEARS,
            "Service",
            _K,
            ("2019", "2021"),
        ),
        (
            _step("quotient_of", _of("Debt", _K), _both(_K_AND_N, _GRANTS_K)),
            _EVERY_SERIES,
            "Grants",
            _K,
            ("2021",),
        ),
    ],
    ids=[
        "a-country-of-two",
        "the-country-first",
        "the-other-country",
        "beside-another-series",
        "less-the-other-of-the-two",
        "two-years-of-three",
        "over-the-same-years",
        "in-what-a-ratio-divides-by",
    ],
)
def test_one_amount_in_two_sums_that_are_added_is_certain(tree, data, series, place, periods):
    found = _run(tree, data, **_SINGLE, relate=_related_or_same).counted_twice.found

    assert found is not None
    assert (found.certain, found.relation) == (True, SeriesRelation.EQUAL)
    assert (found.series, found.refs, found.dimension) == (
        (f"dcid:{series}", f"dcid:{series}"),
        (place, place),
        _PLACE,
    )
    assert (found.periods, found.period, found.member) == (periods, periods[0], place)


def _related_or_same(one: str, other: str) -> SeriesRelated:
    names = {each.removeprefix("dcid:") for each in (one, other)}
    return _related(one, other) if names <= _ATOMS.keys() else _same(one, other)


@pytest.mark.parametrize(
    ("tree", "silent"),
    [
        (_less(_K_AND_N, _GRANTS_K), True),
        (_less(_both(_K_AND_N, _GRANTS_K), _GRANTS_K), True),
        (_less(_both(_K_AND_N, _GRANTS_K), _of("Grants", _W)), None),
        (_share(_GRANTS_K, _K_AND_N), True),
        (_step("quotient_of", _K_AND_N, _GRANTS_K), True),
        (_both(_less(_K_AND_N, _of("Debt", _N)), _less(_GRANTS_K, _of("Debt", _N))), False),
        (_both(_of("Grants", _K, _N, by="mean"), _GRANTS_K), False),
        (_both(_of("Grants", _K, _N, by="max"), _of("Grants", _N)), False),
    ],
    ids=[
        "a-sum-less-its-part",
        "added-twice-and-taken-once",
        "less-one-that-may-have-it",
        "a-share",
        "a-ratio",
        "two-differences",
        "a-mean",
        "the-largest",
    ],
)
def test_one_amount_that_may_be_counted_once_is_not_certain(tree, silent):
    found = _run(tree, _EVERY_SERIES, **_SINGLE, relate=_related).counted_twice.found

    assert found is None or not found.certain
    if silent is not None:
        assert (found is None) is silent


_SERVICE = _kept(_ROOT, "stat_var", "dcid:Service")


@pytest.mark.parametrize(
    ("one", "other", "place", "periods", "every"),
    [
        (_SPAN, _SPAN, _K, ("2019", "2020", "2021"), True),
        (_ITS_ENDS, _SPAN, _K, ("2019", "2021"), False),
        (_total(_SERVICE), _total(_SERVICE), None, ("2019", "2020", "2021"), True),
        (_total(_SERVICE), _total(_in_years("Service", "2019", "2020", "2021")), _K, None, True),
        (_total(_SERVICE), _total(_in_years("Service", "2019")), _K, ("2019",), True),
    ],
    ids=[
        "itself",
        "two-of-its-years",
        "of-two-places",
        "one-of-its-places",
        "in-one-year",
    ],
)
def test_a_figure_added_to_itself_is_certain(one, other, place, periods, every):
    """As one input named twice, or as two results of one definition."""
    for second in (other, json.loads(json.dumps(other).replace('"root": 0', '"root": 1'))):
        known = {**_SINGLE, "relate": _same}
        found = _run(_both(one, second), _HELD_YEARS, _HELD_YEARS, **known).counted_twice.found

        assert found is not None and found.certain
        assert found.refs == (() if place is None else (place, place))
        assert found.periods == (periods or ("2019", "2020", "2021"))
        assert found.in_every_period is every


def test_every_period_is_that_of_the_amount_added_twice_alone():
    """Kenya has no figure for 2020, and Nigeria has one."""
    years = ("2019", "2020", "2021")
    tree = _both(_years("Service", *years, places=(_K, _N)), _years("Service", *years))
    data = _without(_HELD_YEARS, "Service", _K, "2020")
    found = _run(tree, data, **_SINGLE, relate=_same).counted_twice.found

    assert found is not None
    assert (found.periods, found.in_every_period) == (("2019", "2021"), True)


def test_of_several_places_of_a_sum_that_are_added_twice_one_is_named():
    tree = _both(_of("Grants", _K, _N, _W), _K_AND_N)
    found = _run(tree, _EVERY_SERIES, **_SINGLE, relate=_related).counted_twice.found

    assert found is not None
    assert (found.certain, found.refs) == (True, (_K, _K))


def test_the_role_that_tells_the_amount_added_twice_is_named():
    """One donor's aid to two countries, plus its aid to one of them."""
    both = _both(_aid("Aid", _F, _K), _aid("Aid", _F, _N))
    tree = _both(_total(both), _total(_aid("Aid", _F, _N)))
    found = _run(tree, _AID_ROWS, **_AID_KNOWN).counted_twice.found

    assert found is not None
    assert (found.certain, found.refs, found.dimension) == (
        True,
        (_N, _N),
        "financingRecipient",
    )


_BY_YEAR = _both(_total(_SERVICE), _total(_in_years("Service", "2019", "2020", "2021")))


def _over_years(tree: dict[str, Any], by: str) -> dict[str, Any]:
    return _total(tree, by, "stat_var")


@pytest.mark.parametrize("by", ["mean", "max", "min"])
def test_a_value_read_from_sums_that_count_twice_has_the_fault_of_their_step(by):
    evaluation = _run(_over_years(_BY_YEAR, by), _HELD_YEARS, **_SINGLE, relate=_same)
    found = evaluation.counted_twice.found

    assert found is not None and found.certain
    assert found.periods == ("2019", "2020", "2021")
    assert [step.verb for step in evaluation.steps if step.node == found.node] == ["sum_of"]


@pytest.mark.parametrize("by", ["mean", "max"])
@pytest.mark.parametrize(
    "tree",
    [
        lambda by: _less(_over_years(_BY_YEAR, by), _over_years(_total(_SERVICE), by)),
        lambda by: _both(_over_years(_total(_SERVICE), by), _over_years(_total(_SERVICE), by)),
    ],
    ids=["what-is-double-taken-away", "the-rows-themselves"],
)
def test_a_value_over_sums_that_may_count_once_is_not_certain(tree, by):
    found = _run(tree(by), _HELD_YEARS, **_SINGLE, relate=_same).counted_twice.found

    assert found is None or not found.certain


@pytest.mark.parametrize(
    ("kenya", "certain"), [(0.0, None), (1.0, True)], ids=["nothing", "something"]
)
def test_an_amount_of_0_is_counted_twice_by_nothing(kenya, certain):
    data = _places((_K, kenya), (_N, 5.0))
    found = _run(_both(_only(_K, _N), _only(_K)), data, **_SINGLE, relate=_same).counted_twice.found

    assert (found and found.certain) == certain


def test_a_total_whose_parts_may_come_to_0_keeps_its_caution():
    data = _places((_W, 0.0), (_K, 1.0))
    found = _run(_both(_only(_W), _only(_K)), data, **_SINGLE, relate=_same).counted_twice.found

    assert found is not None
    assert set(found.refs) == {_W, _K}


@pytest.mark.parametrize(("lacking", "certain"), [(None, None), ("2020", True)])
def test_years_cancel_only_where_each_code_of_a_sum_has_them(lacking, certain):
    """Long-term and short-term debt, two codes of one sum, over what a country earns."""
    rows = [
        {
            "stat_var": f"dcid:{series}",
            "observationAbout": _K,
            "stat_var_term": code,
            "time_period": year,
            "value": 1.0 + at,
        }
        for at, year in enumerate(("2019", "2020", "2021"))
        for series, code in (("Owed", "Long"), ("Owed", "Short"), ("Service", "Every"))
        if (code, year) != ("Short", lacking)
    ]
    years = ("2019", "2020", "2021")
    tree = _step("quotient_of", _years("Owed", *years), _years("Service", *years))
    found = _run(tree, _frame(rows), at_one_date=_at_one_date).added_over_years.found

    assert (found and found.certain) == certain


@pytest.mark.parametrize(
    ("role", "party_class", "fault"),
    [
        (_DONORS, "private", _UNKNOWN),
        (_DONORS, "official", None),
        (_DONORS, None, None),
        ("financingRecipient", "private", None),
    ],
)
def test_a_whole_that_names_no_party_has_each_but_a_private_donor(role, party_class, fault):
    row = {"stat_var": "dcid:Outflows", "time_period": "2021", "value": 1.0}
    other = "financingRecipient" if role == _DONORS else _DONORS
    whole = _frame([{**row, other: _K}])
    part = _frame([{**row, other: _K, role: _F}])
    tree = _share(_total(_ROOT), _total(_SECOND))
    cells = PartyCells(kind="party", party_class=party_class)
    known = {**_SINGLE, "relate": _same, "party": lambda *asked: cells}
    found = _run(tree, part, whole, **known).part_of_no_whole.found

    assert (found and found.fault) == fault
