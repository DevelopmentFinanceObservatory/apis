"""What the values of an evaluation count twice (`Evaluation.counted_twice`)."""

from __future__ import annotations

import dataclasses
import json
import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from itertools import chain, combinations
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow

from dfo_analysis_engine.identity.identity import canonicalize_op_spec
from dfo_analysis_engine.kernel.memberships import (
    Amounts,
    CountedRows,
    CountedTwice,
    Memberships,
    PlaceOverlap,
    SeriesRelated,
    SeriesRelation,
)
from dfo_analysis_engine.kernel.party_totals import PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run import checked_calls, shared_amounts
from dfo_analysis_engine.run.amounts import NOT_KNOWN, Feed, counted_twice, fed, onto, summed_from
from dfo_analysis_engine.run.evaluate import Evaluation, Policy, RootFrame, evaluate
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import OpSpecRequestAdapter

_W, _A, _EAST, _K, _U, _N, _F = "Earth", "africa", "EasternAfrica", "KEN", "UGA", "NGA", "FRA"
_DAC, _G7, _GERMANY = "DACCountriesTotal", "GroupOfSeven", "DEU"
_GROUPS = {
    _W: {_K, _U, _N, _F, _GERMANY},
    _A: {_K, _U, _N},
    _EAST: {_K, _U},
    _DAC: {_F, _GERMANY, "NLD"},
    _G7: {_F, _GERMANY},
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
)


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
    texts = [name for name in rows[0] if name != "value"]
    cells = {name: pa.array([row[name] for row in rows], pa.string()) for name in texts}
    units = pa.repeat("USDollar", len(rows))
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
    second = "denominator_frame_ref" if verb == "share_of" else "right_frame_ref"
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


def _run(tree: Any, *frames: Frame, by_members: bool = False, **known: Any) -> Evaluation:
    memberships = dataclasses.replace(_KNOWN, **known)
    roots = {
        at: RootFrame(ref=ref, frame=frame)
        for at, (ref, frame) in enumerate(zip((_ONE, _OTHER), frames, strict=False))
    }
    policy = Policy(memberships=memberships, sums_by_members=by_members, coverage_floor=0.0)
    return evaluate(tree, roots, policy=policy)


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
    found = _run(tree, data, data).counted_twice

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
    found = _run(tree, data, data).counted_twice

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
    found = _run(tree, _YEARS, by_members=True).counted_twice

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
    found = _run(
        tree, _places((_K, 20.0), (_U, uganda), (_N, nigeria)), _places((_U, uganda))
    ).counted_twice

    assert (found and found.refs) == refs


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

    assert (shared_amounts.shared_amount(parts, memberships=_KNOWN) is not None) is found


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

    found = _run(tree, data, places=lambda _: pairs(_U, _U, _N)).counted_twice
    assert found is not None and set(found.refs) == {_U, _N}
    assert _run(tree, data, places=lambda _: pairs(_K, _K, _W)).counted_twice == CountedTwice()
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

    assert _run(_both(_only(_W, _K), _only(_A)), data).counted_twice == CountedTwice()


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
    held = [_run(tree, _FOUR, most_rows=most).counted_twice for most in (rows, rows - 1)]

    assert held == [None, CountedTwice()]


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
    result = _run(_total(_ROOT), _places((_W, 9.0), (_K, 1.0)), **known)

    assert result.counted_twice == CountedTwice()
    assert told and _values(result) == [10.0]


def test_a_sum_over_place_levels_is_added_up_only_by_the_members():
    """Without `Policy.sums_by_members` a sum over the levels its frame types is refused."""
    rows = _places((_W, 9.0), (_K, 1.0)).table
    types = pa.array(["Planet", "Country"])
    data = _built(rows.append_column("observationAbout_type", types))

    with pytest.raises(AnalysisRefused) as refused:
        _run(_total(_ROOT), data)
    assert refused.value.refusal.code == RefusalCode.PLACE_LEVELS_MIXED
    result = _run(_total(_ROOT), data, by_members=True)
    assert result.counted_twice is not None and set(result.counted_twice.refs) == {_W, _K}


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
@pytest.mark.parametrize(
    ("total", "kept"), [(7.0, False), (50.0, True)], ids=["settled", "unsettled"]
)
def test_a_total_its_members_do_not_settle_is_added_and_named(total, kept, aggregation):
    """France and Germany add up to a G7 of 7. One of 50 stays beside them, and the finding names
    it."""
    result = _run(
        _total(_ROOT, aggregation),
        _flows((_G7, total), (_F, 3.0), (_GERMANY, 4.0)),
        by_members=True,
    )

    figures = [3.0, 4.0, total] if kept else [3.0, 4.0]
    expected = sum(figures) / (1 if aggregation == "sum" else len(figures))
    assert _values(result) == [pytest.approx(expected)]
    found = result.counted_twice
    assert (found is not None) is kept
    assert found is None or (_G7 in found.refs and found.member in (_F, _GERMANY))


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
    assert result.counted_twice is not None and result.counted_twice.refs


def _summed(frame: Frame) -> tuple[Frame, Amounts | None]:
    """The total of `frame`, and what it adds up."""
    result = _run(_total(_ROOT), frame, with_result=True)
    assert result.counted_twice is None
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
    ).counted_twice

    assert (found and found.refs) == refs


def test_a_stored_sum_counts_twice_what_it_adds_with_no_step_that_adds():
    data = _places((_W, 9.0), (_K, 1.0))
    computed, amounts = _summed(data)
    found = _run(
        _kept(_ROOT, "time_period", "2021"), computed, stored=lambda version, frame, most: amounts
    ).counted_twice

    assert found is not None and set(found.refs) == {_W, _K}


def test_a_stored_result_that_differs_from_its_definition_could_not_be_checked():
    """A result adds it, so what the result counts twice could not be checked. One that adds nothing
    has nothing to check."""
    computed, amounts = _summed(_places((_K, 1.0, "2020"), (_U, 2.0, "2021")))
    stored = _built(computed.table.slice(0, 1))
    assert onto(stored, computed, amounts) == NOT_KNOWN
    other = _places((_N, 1.0, "2020"))

    def found(tree: Any) -> CountedTwice | None:
        return _run(
            tree,
            stored,
            other,
            stored=lambda version, frame, most: (
                NOT_KNOWN if version == _ONE.content_version else None
            ),
        ).counted_twice

    assert found(_both(_ROOT, _total(_SECOND))) == CountedTwice()
    assert found(_kept(_ROOT, "time_period", "2020")) is None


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
    found = counted_twice(amounts, memberships=_KNOWN)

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
    found = counted_twice(amounts, memberships=_KNOWN)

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
        return SeriesRelated(SeriesRelation.APART)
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
            _both(_less(_of("Total", _K), _of("Debt", _K)), _of("Loans", _K)),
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
            False,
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
        "beside-a-mean",
        "in-a-mean",
    ],
)
def test_two_series_that_share_amounts_are_named(tree, series, relation, certain):
    found = _run(tree, _EVERY_SERIES, series=_related).counted_twice

    named = None if series is None else tuple(f"dcid:{each}" for each in series)
    assert (found and found.series) == named
    if found is not None:
        assert (found.relation, found.certain, found.dimension) == (relation, certain, "stat_var")
        assert (found.refs, found.taken_away) == ((), False)


@pytest.mark.parametrize(
    ("taken", "certain"),
    [("HealthGrants", True), ("Survey", False), ("Loans", None)],
    ids=["a-part-of-it", "not-known", "another-part"],
)
def test_a_series_taken_away_beside_a_part_of_it_is_taken_twice(taken, certain):
    """Total aid less health aid, less a series."""
    tree = _less(
        _less(_of("Total", _K), _of("Grants" if taken == "Loans" else "Health", _K)), _of(taken, _K)
    )
    found = _run(tree, _EVERY_SERIES, series=_related).counted_twice

    assert (found and (found.certain, found.taken_away)) == (
        None if certain is None else (certain, True)
    )


def test_two_series_of_two_places_that_overlap_are_named_by_the_places():
    """The series surely share amounts, and that a country is in a group is the weaker fact."""
    tree = _both(_of("Health", _W), _of("Total", _K))
    found = _run(tree, _EVERY_SERIES, series=_related).counted_twice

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
    placed = _run(_less(both, _of("Debt", _K)), _EVERY_SERIES, series=_related).counted_twice
    netted = _run(_less(both, _of("Net", _K)), _EVERY_SERIES, series=_related).counted_twice

    assert placed is not None and (set(placed.refs), placed.doubt) == ({_W, _K}, 0)
    assert netted == CountedTwice()


def test_a_place_taken_away_twice_from_another_series_is_named():
    """Total aid less grants, less grants again."""
    twice = _less(_TOTAL_LESS_GRANTS, _of("Grants", _K))
    found = _run(twice, _EVERY_SERIES, series=_related).counted_twice

    assert found is not None
    assert (found.refs, found.taken_away, found.doubt) == ((_K, _K), True, 0)


type _Boxes = dict[str, list[tuple[int, str, str, str]]]
"""What the value of each period adds up: a sign, a series, a place and a year each."""


@dataclasses.dataclass(frozen=True)
class _Tree:
    """A random tree, what its values add up, and whether a sum in it adds a figure to itself."""

    recipe: dict[str, Any]
    boxes: _Boxes
    repeats: bool


_YEAR_PAIR = ("2020", "2021")
_BY_GENDER = "stat_var_gender"


def _random_tree(rng: random.Random, series: Sequence[str], terms: int) -> _Tree:
    if terms == 1:
        name, places = rng.choice(series), rng.sample((_W, _A, _K, _N), rng.choice((1, 1, 1, 2)))
        kept = _kept(_kept(_ROOT, "stat_var", f"dcid:{name}"), "observationAbout", *places)
        by = ["time_period", _BY_GENDER]
        recipe = _step("aggregate", kept, aggregation="sum", group_by=by)
        return _Tree(
            recipe, {y: [(1, name, place, y) for place in places] for y in _YEAR_PAIR}, False
        )
    left = rng.randrange(1, terms)
    one, other = (_random_tree(rng, series, each) for each in (left, terms - left))
    less = rng.random() < 0.4
    # `compare` gives its right side less its left.
    recipe = _step(
        "compare" if less else "sum_of",
        *((other.recipe, one.recipe) if less else (one.recipe, other.recipe)),
        on=[_BY_GENDER],
    )
    boxes = {
        period: one.boxes[period]
        + [((-sign if less else sign), *box) for sign, *box in other.boxes[period]]
        for period in one.boxes.keys() & other.boxes.keys()
    }
    same = any(sorted(one.boxes[period]) == sorted(other.boxes[period]) for period in boxes)
    return _Tree(recipe, boxes, one.repeats or other.repeats or (same and not less))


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


def _touch(one: tuple[str, ...], other: tuple[str, ...]) -> bool:
    """Whether two amounts may share an atom by what the check is told."""
    apart = one[0] != other[0] and _related(one[0], other[0]).relation is SeriesRelation.APART
    return one[2] == other[2] and bool(_inside(one[1]) & _inside(other[1])) and not apart


def _wrong(tree: _Tree, found: CountedTwice | None) -> str | None:
    """What is wrong with `found` by a count of every atom, a part of a series in a country and a
    year, or `None`."""
    twice: list[tuple[set[str], bool]] = []
    must_refuse = excused = False
    for boxes in tree.boxes.values():
        counts: Counter[tuple[str, ...]] = Counter()
        for sign, *box in boxes:
            counts[tuple(box)] += sign
        for taken in (False, True):
            ours = [box for box, count in counts.items() for _ in range(-count if taken else count)]
            against = [
                box for box, count in counts.items() for _ in range(count if taken else -count)
            ]
            having: dict[tuple[str, str, str], list[str]] = {}
            for name, place, year in ours:
                for atom in _ATOMS[name]:
                    for country in _inside(place):
                        having.setdefault((atom, country, year), []).append(name)
            for (atom, country, year), names in having.items():
                less = sum(
                    atom in _ATOMS[name] and country in _inside(place) and year == when
                    for name, place, when in against
                )
                if len(names) >= 2 and len(names) - less >= (1 if taken else 2):
                    twice.append((set(names), taken))
            for one, other in combinations(ours, 2):
                if not _touch(one, other):
                    continue
                between = sum(_touch(each, one) and _touch(each, other) for each in against)
                stands = between <= int(taken)
                known = one[0] == other[0] or _related(one[0], other[0]).refuses
                excused |= not (stands and known)
                must_refuse |= stands and known and one[0] != other[0] and one[1:] == other[1:]
    if found is None:
        across = any(len(names) > 1 for names, _ in twice)
        return "a silent double" if across or must_refuse or (twice and not excused) else None
    if found.certain != must_refuse:
        return "refused without cause" if found.certain else "a certain double not refused"
    if found.doubt or not found.dimension:
        return None if twice or excused else "a false caution"
    names = {each.removeprefix("dcid:") for each in found.series}
    if any(names <= held and taken == found.taken_away for held, taken in twice):
        return None
    return "a false alarm"


def _fails() -> None:
    raise AssertionError("the check failed")


def _random_faults(seed: int, trees: int) -> list[str]:
    rng = random.Random(seed)
    data = _frame(
        [
            {
                "stat_var": f"dcid:{series}",
                "observationAbout": place,
                "stat_var_gender": "Female",
                "time_period": year,
                "value": float(rng.randrange(1, 1000)),
            }
            for series in _ATOMS
            for place in (_W, _A, _K, _N)
            for year in _YEAR_PAIR
        ]
    )
    faults = []
    while trees:
        series = rng.sample(sorted(_ATOMS), rng.choice((1, 2, 3, 3, 4)))
        tree = _chosen(rng, _random_tree(rng, series, rng.choice((2, 2, 3, 4, 5))))
        if tree.repeats:
            continue
        trees -= 1
        found = _run(tree.recipe, data, series=_related, failed=_fails).counted_twice
        if (wrong := _wrong(tree, found)) is not None:
            faults.append(f"{wrong}: {tree.boxes} gave {found}")
    return faults


def test_random_trees_name_a_double_where_a_count_of_every_atom_has_one():
    assert _random_faults(seed=5, trees=120) == []
