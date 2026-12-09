"""`calls.move_facts`: each refusal code it states is the one `calls.call_verb` gives.

Differential over frames that refuse for every reason the checks name, and controls that
pass: each case calls `call_verb` in the shapes `move_facts` describes, as dfo-ai renders
them, and compares the call's refusal code with the fact's, and runs every call the facts
state, with exactly its arguments. The same differential runs over the `move_facts` of a
verb call's summary, against the call over its result.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from dfo_frame_grammar import Frame
from pydantic import TypeAdapter

from dfo_analysis_engine import calls
from dfo_analysis_engine.calls import (
    CarriedFacts,
    DerivedMarker,
    Input,
    VerbCall,
    admit,
    build_op_spec,
    call_verb,
    move_facts,
)
from dfo_analysis_engine.engine.move_facts import MoveFacts, StatedCall
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode

_ODA = "dcid:Oda"
_GNI = "dcid:GrossNationalIncome"
_USD = "dcid:USDollar"
_YEARS = ("2021", "2022", "2023")
_PLACE = "observationAbout"
_PROVIDER = "financingProvider"
_RECIPIENT = "recipient"


def _places(types: dict[str, str], *, stat_vars: tuple[str, ...] = (_ODA,)) -> Frame:
    return Frame.build(
        role_keys=[_PLACE, f"{_PLACE}_type"],
        rows=[
            {
                "stat_var": stat_var,
                _PLACE: place,
                f"{_PLACE}_type": place_type,
                "time_period": year,
                "value": 1.0 + at,
                "unit": _USD,
            }
            for stat_var in stat_vars
            for at, (place, place_type) in enumerate(types.items())
            for year in _YEARS
        ],
    )


def _parties(parties: dict[str, tuple[str, str, str]], **cells: str) -> Frame:
    """Providers keyed by name to their kind, class and whole cells, each giving to two
    sectors over `_YEARS` under one `measurementMethod`, with `cells` set on the rows of
    the first provider."""
    first = next(iter(parties))
    rows = [
        {
            "stat_var": _ODA,
            _PROVIDER: party,
            f"{_PROVIDER}_party_kind": kind,
            f"{_PROVIDER}_party_class": party_class,
            f"{_PROVIDER}_party_whole": whole,
            "sector": sector,
            "time_period": year,
            "value": 1.0 + at,
            "unit": _USD,
            "measurementMethod": "dcid:Reported",
            **(cells if party == first else {}),
        }
        for at, (party, (kind, party_class, whole)) in enumerate(parties.items())
        for sector in ("dcid:Health", "dcid:Education")
        for year in _YEARS
    ]
    return Frame.build(
        role_keys=[
            _PROVIDER,
            f"{_PROVIDER}_party_kind",
            f"{_PROVIDER}_party_class",
            f"{_PROVIDER}_party_whole",
            "sector",
        ],
        rows=rows,
    )


def _sparse_panel() -> Frame:
    """Four recipients, each reporting in one year of four: a grid of a quarter."""
    return Frame.build(
        role_keys=[_RECIPIENT],
        rows=[
            {
                "stat_var": _ODA,
                _RECIPIENT: f"dcid:R{at}",
                "time_period": str(2020 + at),
                "value": 1.0,
                "unit": _USD,
            }
            for at in range(4)
        ],
    )


_MEMBERS = {
    "dcid:USA": ("party", "official", "false"),
    "dcid:GBR": ("party", "official", "false"),
}

# Each case: a frame and the refusal code each shape's call gives, which the
# differential checks the call against so a fixture that stops refusing shows.
_CASES: dict[str, tuple[Callable[[], Frame], dict[str, RefusalCode | None]]] = {
    "control_places": (
        lambda: _places({"dcid:KEN": "Country", "dcid:ETH": "Country"}),
        {"sum_all": None, "rank:observationAbout": None, "sum_over:observationAbout": None},
    ),
    "mixed_place_levels": (
        lambda: _places({"dcid:KEN": "Country", "dcid:africa": "Continent"}),
        {
            "sum_all": RefusalCode.PLACE_LEVELS_MIXED,
            "rank:observationAbout": RefusalCode.PLACE_LEVELS_MIXED,
            "sum_over:observationAbout": None,
        },
    ),
    "several_stat_vars": (
        lambda: _places({"dcid:KEN": "Country", "dcid:ETH": "Country"}, stat_vars=(_ODA, _GNI)),
        {
            "sum_all": RefusalCode.STAT_VAR_UNRESOLVED,
            "rank:observationAbout": RefusalCode.STAT_VAR_UNRESOLVED,
        },
    ),
    "sparse_panel": (
        _sparse_panel,
        {
            "sum_all": None,
            "sum_over:recipient": RefusalCode.COVERAGE_INSUFFICIENT,
            # The rank reads the last complete year alone, which every ranked recipient has.
            "rank:recipient": None,
        },
    ),
    "control_totals_beside_members": (
        lambda: _parties({**_MEMBERS, "dcid:DAC": ("total", "official", "false")}),
        # Each provider gives to two sectors, and the frame states no additivity, so the
        # rank reduces nothing and refuses a provider of two rows.
        {
            "sum_all": None,
            "rank:financingProvider": RefusalCode.ROLE_AMBIGUOUS,
            "sum_over:sector": None,
        },
    ),
    "whole_total_beside_members": (
        lambda: _parties({**_MEMBERS, "dcid:OfficialDonors": ("total", "official", "true")}),
        {
            "sum_all": RefusalCode.PLACE_LEVELS_MIXED,
            "sum_over:sector": RefusalCode.PLACE_LEVELS_MIXED,
            "rank:financingProvider": RefusalCode.ROLE_AMBIGUOUS,
            "sum_over:financingProvider": None,
        },
    ),
    "totals_only": (
        lambda: _parties(
            {
                "dcid:DAC": ("total", "official", "false"),
                "dcid:G7": ("total", "official", "false"),
            }
        ),
        {
            "sum_all": RefusalCode.PLACE_LEVELS_MIXED,
            "rank:sector": RefusalCode.PLACE_LEVELS_MIXED,
            "rank:financingProvider": RefusalCode.ROLE_AMBIGUOUS,
        },
    ),
    "mixed_facets": (
        lambda: _parties(_MEMBERS, measurementMethod="dcid:Modelled"),
        {
            "sum_all": RefusalCode.FACET_HETEROGENEOUS,
            "rank:financingProvider": RefusalCode.FACET_HETEROGENEOUS,
        },
    ),
    "mixed_units": (
        lambda: _parties(_MEMBERS, unit="dcid:Percent"),
        {
            "sum_all": RefusalCode.UNIT_HETEROGENEOUS,
            "sum_over:financingProvider": RefusalCode.UNIT_HETEROGENEOUS,
        },
    ),
}

_FRAME_REF = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32}


def _call_code(arguments: dict[str, object], frame: Input) -> RefusalCode | None:
    """The code `call_verb` refuses the call `arguments` over `frame` with, None when it
    runs."""
    pair = {"spec_id": _FRAME_REF["spec_id"], "content_version": frame.content_version}
    try:
        call_verb(build_op_spec({**arguments, "frame_ref": pair}), {"frame_ref": frame})
    except AnalysisRefused as refused:
        return refused.code
    return None


def _call_codes(
    frame: Input,
    roles: Sequence[str],
    complete_through: str | None,
    additive: bool | None,
) -> dict[str, RefusalCode | None]:
    """The refusal code of each shape the facts describe, from `call_verb` itself, run as
    dfo-ai renders it: the sums, and a top five of each role in `complete_through`, the last
    complete period, when it is a calendar year, summing an entity's rows only when the
    measure is `additive`."""
    year = complete_through if complete_through and complete_through.isdigit() else None
    codes = {
        "sum_all": _call_code(
            {"verb": "aggregate", "group_by": ["time_period"], "aggregation": "sum"}, frame
        )
    }
    for column in roles:
        if year is not None:
            codes[f"rank:{column}"] = _call_code(
                {
                    "verb": "rank",
                    "rank_by": [column],
                    **({"aggregation": "sum"} if additive is True else {}),
                    "ascending": False,
                    "limit": 5,
                    "window_start": year,
                    "window_end": year,
                },
                frame,
            )
        codes[f"sum_over:{column}"] = _call_code(
            {"verb": "aggregate", "group_by": [column, "time_period"], "aggregation": "sum"},
            frame,
        )
    return codes


def _fact_codes(facts: MoveFacts) -> dict[str, RefusalCode | None]:
    codes = {"sum_all": facts.sum_all}
    for role in facts.roles:
        codes[f"sum_over:{role.column}"] = role.sum_over
    for call in facts.calls:
        if call.verb == "rank":
            (column,) = call.arguments["rank_by"]
            codes[f"rank:{column}"] = call.code
    return codes


def _stated_codes(facts: MoveFacts, frame: Input) -> list[tuple[StatedCall, RefusalCode | None]]:
    """Each call `facts` state, with the code `call_verb` gives it, sent with exactly its
    arguments."""
    return [
        (call, _call_code({"verb": call.verb, **call.arguments}, frame)) for call in facts.calls
    ]


# A shape no stated call covers.
_ABSENT = "absent"


@pytest.mark.parametrize("case", list(_CASES))
def test_fact_codes_match_the_calls(case: str) -> None:
    build, expected = _CASES[case]
    frame = build()
    facts = move_facts(frame, partial_periods=())
    admitted = admit(frame, content_version=_FRAME_REF["content_version"])

    called = _call_codes(
        admitted,
        [role.column for role in facts.roles],
        facts.periods.complete_through,
        facts.additive_across_entities,
    )
    assert _fact_codes(facts) == called
    assert {shape: called.get(shape, _ABSENT) for shape in expected} == expected
    assert [(call, call.code) for call in facts.calls] == _stated_codes(facts, admitted)


def test_counts_and_periods() -> None:
    frame = _parties({**_MEMBERS, "dcid:DAC": ("total", "official", "false")})
    facts = move_facts(frame, partial_periods={"2023"}, dimensionless=False)

    assert facts.rows == frame.num_rows == 18
    assert dataclasses.asdict(facts.periods) == {
        "count": 3,
        "first": "2021",
        "last": "2023",
        "complete_through": "2022",
    }
    assert (facts.units, facts.stat_vars, facts.facets_uniform) == (1, 1, True)
    assert (facts.dimensionless, facts.ordinal, facts.composed_unit) == (False, False, False)
    assert (facts.additive_across_entities, facts.summed_read) == (None, None)
    assert [(role.column, role.count) for role in facts.roles] == [
        ("financingProvider", 3),
        ("sector", 2),
    ]


@pytest.mark.parametrize(
    ("partial", "complete_through"),
    [
        pytest.param({"2021"}, None, id="first_partial"),
        pytest.param(None, None, id="unstated"),
        pytest.param(set(), "2023", id="none_partial"),
    ],
)
def test_complete_through_needs_the_partial_periods_stated(
    partial: set[str] | None, complete_through: str | None
) -> None:
    facts = move_facts(_places({"dcid:KEN": "Country"}), partial_periods=partial)
    assert facts.periods.complete_through == complete_through


def _series(values: dict[str, dict[str, float]]) -> Frame:
    """One `StatVar` over places, each place's value in each year it names."""
    return Frame.build(
        role_keys=[_PLACE],
        rows=[
            {
                "stat_var": _ODA,
                _PLACE: place,
                "time_period": year,
                "value": value,
                "unit": _USD,
            }
            for place, years in values.items()
            for year, value in years.items()
        ],
    )


def _growths(
    facts: MoveFacts, frame: Input
) -> list[tuple[str | list[str], RefusalCode | None, float | None]]:
    """Each stated growth's change and code, with the one value the growth computes over
    `frame` when it runs (`call_verb`), None when it refuses."""
    stated = []
    for call in facts.calls:
        if call.verb != "growth":
            continue
        value = None
        if call.code is None:
            pair = {"spec_id": _FRAME_REF["spec_id"], "content_version": frame.content_version}
            answered = call_verb(
                build_op_spec({"verb": "growth", **call.arguments, "frame_ref": pair}),
                {"frame_ref": frame},
            )
            (value,) = answered.frame.table.column("value").to_pylist()
        stated.append((call.arguments["change"], call.code, value))
    return stated


@pytest.mark.parametrize(
    ("values", "dimensionless", "measure_is_count", "growths"),
    [
        # A money measure prefers a relative change and states the absolute one too.
        pytest.param(
            {"dcid:KEN": {"2023": 2.0, "2024": 8.0}},
            False,
            None,
            [("relative", None, 3.0), ("absolute", None, 6.0)],
            id="money",
        ),
        # A count with no unit, as a population, prefers a relative change.
        pytest.param(
            {"dcid:KEN": {"2023": 2.0, "2024": 8.0}},
            None,
            True,
            [("relative", None, 3.0), ("absolute", None, 6.0)],
            id="count",
        ),
        # A measure not known to have dimension, such as a share, prefers an absolute change.
        pytest.param(
            {"dcid:KEN": {"2023": 2.0, "2024": 8.0}},
            None,
            None,
            [("absolute", None, 6.0), ("relative", None, 3.0)],
            id="share",
        ),
        pytest.param(
            {"dcid:KEN": {"2023": 2.0, "2024": 8.0}},
            True,
            False,
            [("absolute", None, 6.0), ("relative", None, 3.0)],
            id="percent",
        ),
        # An observation group from 0 has no base for a relative change, which refuses.
        pytest.param(
            {"dcid:KEN": {"2023": 0.0, "2024": 8.0}},
            False,
            True,
            [("relative", RefusalCode.NON_FINITE_RESULT, None), ("absolute", None, 8.0)],
            id="zero",
        ),
        # Kenya has no 2024 row and Ethiopia no 2023 one, so neither change computes.
        pytest.param(
            {"dcid:KEN": {"2023": 1.0}, "dcid:ETH": {"2024": 1.0}},
            False,
            None,
            [
                ("relative", RefusalCode.GROWTH_GAP_YEAR, None),
                ("absolute", RefusalCode.GROWTH_GAP_YEAR, None),
            ],
            id="gap",
        ),
    ],
)
def test_both_growths_are_stated_preferred_first_with_the_code_each_runs_to(
    values: dict[str, dict[str, float]],
    dimensionless: bool | None,
    measure_is_count: bool | None,
    growths: list[tuple[str, RefusalCode | None, float | None]],
) -> None:
    frame = _series(values)
    facts = move_facts(
        frame,
        partial_periods=(),
        dimensionless=dimensionless,
        measure_is_count=measure_is_count,
    )
    admitted = admit(frame, content_version=_FRAME_REF["content_version"])

    assert _growths(facts, admitted) == growths
    assert [(call, call.code) for call in facts.calls] == _stated_codes(facts, admitted)


def _growth_frame(
    rows: list[tuple[str, str, float]], *, stat_vars: tuple[str, ...] = (_ODA,)
) -> Frame:
    """`(place, period, value)` rows, one per StatVar of `stat_vars`."""
    return Frame.build(
        role_keys=[_PLACE],
        rows=[
            {
                "stat_var": stat_var,
                _PLACE: place,
                "time_period": period,
                "value": value,
                "unit": _USD,
            }
            for stat_var in stat_vars
            for place, period, value in rows
        ],
    )


def _endpoints(start: float, end: float) -> list[tuple[str, str, float]]:
    return [("dcid:KEN", "2023", start), ("dcid:KEN", "2024", end)]


_NON_FINITE = RefusalCode.NON_FINITE_RESULT


@pytest.mark.parametrize(
    ("frame", "marker", "entity_by", "relative", "absolute"),
    [
        # The money, count, share and percent cases differ only in which change comes first.
        pytest.param(_growth_frame(_endpoints(2.0, 8.0)), None, [], None, None, id="money"),
        pytest.param(_growth_frame(_endpoints(0.0, 8.0)), None, [], _NON_FINITE, None, id="zero"),
        pytest.param(
            _growth_frame(_endpoints(2.0, 0.0)), None, [], _NON_FINITE, None, id="to_zero"
        ),
        pytest.param(
            _growth_frame(_endpoints(-2.0, 8.0)), None, [], _NON_FINITE, None, id="sign_crossing"
        ),
        pytest.param(_growth_frame(_endpoints(-2.0, -8.0)), None, [], None, None, id="negative"),
        pytest.param(
            _growth_frame(_endpoints(1e-300, 1e300)),
            None,
            [],
            _NON_FINITE,
            None,
            id="rate_overflow",
        ),
        pytest.param(
            _growth_frame(_endpoints(-1.7e308, 1.7e308)),
            None,
            [],
            _NON_FINITE,
            _NON_FINITE,
            id="difference_overflow",
        ),
        # Kenya's base is zero and Ethiopia's is not, so a relative change computes Ethiopia.
        pytest.param(
            _growth_frame(
                [*_endpoints(0.0, 8.0), ("dcid:ETH", "2023", 1.0), ("dcid:ETH", "2024", 2.0)]
            ),
            None,
            [_PLACE],
            None,
            None,
            id="one_base_zero",
        ),
        pytest.param(
            _growth_frame([("dcid:KEN", "2023", 1.0), ("dcid:ETH", "2024", 1.0)]),
            None,
            [_PLACE],
            RefusalCode.GROWTH_GAP_YEAR,
            RefusalCode.GROWTH_GAP_YEAR,
            id="gap",
        ),
        # Two places and no `entity_by`: one period holds two rows of the one entity.
        pytest.param(
            _growth_frame(
                [*_endpoints(1.0, 2.0), ("dcid:ETH", "2023", 1.0), ("dcid:ETH", "2024", 2.0)]
            ),
            None,
            [],
            RefusalCode.ROLE_AMBIGUOUS,
            RefusalCode.ROLE_AMBIGUOUS,
            id="ambiguous",
        ),
        pytest.param(
            _growth_frame(_endpoints(1.0, 2.0), stat_vars=(_ODA, _GNI)),
            None,
            [],
            RefusalCode.STAT_VAR_UNRESOLVED,
            RefusalCode.STAT_VAR_UNRESOLVED,
            id="two_stat_vars",
        ),
        pytest.param(
            _growth_frame([("dcid:KEN", "2023/2024", 1.0)]),
            None,
            [],
            RefusalCode.DERIVED_INPUT_UNUSABLE,
            RefusalCode.DERIVED_INPUT_UNUSABLE,
            id="span",
        ),
        # Rank positions refuse a relative change alone.
        pytest.param(
            _growth_frame(_endpoints(1.0, 2.0)),
            DerivedMarker(ordinal=True),
            [],
            RefusalCode.DERIVED_INPUT_ORDINAL,
            None,
            id="ordinal",
        ),
    ],
)
@pytest.mark.parametrize("order", [("relative", "absolute"), ("absolute", "relative")])
def test_both_growth_codes_from_one_read_match_a_run_of_each_change(
    frame: Frame,
    marker: DerivedMarker | None,
    entity_by: list[str],
    relative: RefusalCode | None,
    absolute: RefusalCode | None,
    order: tuple[Any, Any],
) -> None:
    """The codes `_growth_codes` reads for both changes from one read of the rows are the
    codes `call_verb` gives a growth of each change, in either order."""
    admitted = admit(frame, content_version=_FRAME_REF["content_version"], marker=marker)
    window = {"window_start": "2023", "window_end": "2024", "entity_by": entity_by}
    expected = {"relative": relative, "absolute": absolute}

    derived = calls._growth_codes(window, order, admitted)

    assert derived == [expected[change] for change in order]
    assert derived == [
        _call_code({"verb": "growth", **window, "change": change}, admitted) for change in order
    ]


@pytest.mark.parametrize("passed_after", ["rank", "growth"])
def test_a_deadline_before_the_growths_ends_the_checks_and_one_read_states_both(
    monkeypatch: pytest.MonkeyPatch, passed_after: str
) -> None:
    """A clock that passes the deadline once the rank has run ends the checks before any
    growth. Both growths' codes come from one read of the rows, so one that passes once that
    read has run still states both."""
    frame = _series({"dcid:KEN": {"2023": 2.0, "2024": 8.0}})
    ran: list[str] = []
    run_rank, read_growths = calls._rank, calls.growth_refusals

    def ranked(*args: Any, **kwargs: Any) -> Any:
        ran.append("rank")
        return run_rank(*args, **kwargs)

    def read(*args: Any, **kwargs: Any) -> Any:
        ran.append("growth")
        return read_growths(*args, **kwargs)

    monkeypatch.setattr(calls, "_rank", ranked)
    monkeypatch.setattr(calls, "growth_refusals", read)

    def facts() -> MoveFacts:
        return move_facts(
            frame,
            partial_periods=(),
            dimensionless=False,
            deadline=1.0,
            clock=lambda: 2.0 if passed_after in ran else 0.0,
        )

    if passed_after == "rank":
        with pytest.raises(TimeoutError):
            facts()
        assert ran == ["rank"]
        return
    stated = facts()
    assert [(call.verb, call.arguments.get("change")) for call in stated.calls] == [
        ("rank", None),
        ("growth", "relative"),
        ("growth", "absolute"),
    ]
    assert ran == ["rank", "growth"]


@pytest.mark.parametrize(
    ("partial", "windows"),
    [
        pytest.param(
            set(),
            [("rank", "2023", "2023"), ("growth", "2021", "2023"), ("growth", "2021", "2023")],
            id="none",
        ),
        pytest.param(
            {"2023"},
            [("rank", "2022", "2022"), ("growth", "2021", "2022"), ("growth", "2021", "2022")],
            id="last_partial",
        ),
        # The first complete year is the last one, so no growth window fits.
        pytest.param({"2022", "2023"}, [("rank", "2021", "2021")], id="one_complete"),
        pytest.param({"2021"}, [], id="first_partial"),
        pytest.param(None, [], id="unstated"),
    ],
)
def test_every_stated_window_ends_at_the_last_complete_period(
    partial: set[str] | None, windows: list[tuple[str, str, str]]
) -> None:
    frame = _places({"dcid:KEN": "Country"})
    facts = move_facts(frame, partial_periods=partial, dimensionless=False)
    admitted = admit(frame, content_version=_FRAME_REF["content_version"])

    assert [
        (call.verb, call.arguments["window_start"], call.arguments["window_end"])
        for call in facts.calls
    ] == windows
    assert [code for _, code in _stated_codes(facts, admitted)] == [None] * len(windows)


def test_a_month_bound_states_no_windowed_call() -> None:
    frame = Frame.build(
        role_keys=[_PLACE],
        rows=[
            {
                "stat_var": _ODA,
                _PLACE: "dcid:KEN",
                "time_period": month,
                "value": 1.0,
                "unit": _USD,
            }
            for month in ("2024-01", "2024-02")
        ],
    )
    facts = move_facts(frame, partial_periods=())

    assert facts.periods.complete_through == "2024-02"
    assert facts.calls == ()


def test_mixed_facets_read_not_uniform() -> None:
    facts = move_facts(_parties(_MEMBERS, measurementMethod="dcid:Modelled"), partial_periods=())
    assert facts.facets_uniform is False


_DENOMINATOR_REF = {"spec_id": "spec_" + "b" * 32, "content_version": "cv_" + "2" * 32}
_ROOT_FACTS = CarriedFacts(
    additive_across_entities=True, dimensionless=False, complete_through="2022"
)
_COUNTRIES = {"dcid:KEN": "Country", "dcid:ETH": "Country"}
_FACTS: TypeAdapter[MoveFacts] = TypeAdapter(MoveFacts)


def _called(
    arguments: dict[str, object], frame: Frame, denominator: Frame | None = None
) -> VerbCall:
    """The call of `arguments` over `frame`, and `denominator` in the denominator slot when
    given, each a root stating `_ROOT_FACTS`."""
    slots: dict[str, object] = {"frame_ref": _FRAME_REF}
    inputs = {
        "frame_ref": admit(
            frame, content_version=_FRAME_REF["content_version"], carried=_ROOT_FACTS
        )
    }
    if denominator is not None:
        slots["denominator_frame_ref"] = _DENOMINATOR_REF
        inputs["denominator_frame_ref"] = admit(
            denominator, content_version=_DENOMINATOR_REF["content_version"], carried=_ROOT_FACTS
        )
    return call_verb(build_op_spec({**arguments, **slots}), inputs)


def _summary_facts(call: VerbCall) -> MoveFacts:
    return _FACTS.validate_python(call.summary()["move_facts"])


# Each case: a call and the refusal code each shape's call gives over its result, which
# the differential checks the call against so a result that stops refusing shows.
_CALLS: dict[str, tuple[Callable[[], VerbCall], dict[str, RefusalCode | None]]] = {
    "aggregate_keeping_mixed_levels": (
        lambda: _called(
            {
                "verb": "aggregate",
                "group_by": [_PLACE, f"{_PLACE}_type", "time_period"],
                "aggregation": "sum",
            },
            _places({"dcid:KEN": "Country", "dcid:africa": "Continent"}),
        ),
        {
            "sum_all": RefusalCode.PLACE_LEVELS_MIXED,
            "rank:observationAbout": RefusalCode.PLACE_LEVELS_MIXED,
            "sum_over:observationAbout": None,
        },
    ),
    "rank_leaving_out_a_total": (
        lambda: _called(
            {"verb": "rank", "rank_by": [_PROVIDER], "aggregation": "sum"},
            _parties({**_MEMBERS, "dcid:DAC": ("total", "official", "false")}),
        ),
        # Its one period spans every year, so no period is complete and no rank is stated.
        {"sum_all": None, "rank:financingProvider": _ABSENT},
    ),
    "rank_positions": (
        lambda: _called(
            {"verb": "rank", "rank_by": [_PLACE], "aggregation": "sum", "per_period": True},
            _places(_COUNTRIES),
        ),
        {
            "sum_all": None,
            "rank:observationAbout": RefusalCode.DERIVED_INPUT_ORDINAL,
            "sum_over:observationAbout": None,
        },
    ),
    "growth": (
        lambda: _called(
            {
                "verb": "growth",
                "window_start": "2021",
                "window_end": "2023",
                "entity_by": [_PLACE],
            },
            _places(_COUNTRIES),
        ),
        # Its one period, the window as a span, ends past the roots' bound, so no period is
        # complete and no rank is stated.
        {"sum_all": None, "rank:observationAbout": _ABSENT},
    ),
    "share_of": (
        lambda: _called({"verb": "share_of"}, _places(_COUNTRIES)),
        {"sum_all": None},
    ),
    "quotient_of": (
        lambda: _called(
            {
                "verb": "quotient_of",
                "numerator_by": [_PLACE],
                "denominator_by": {_PLACE: _PLACE},
            },
            _places(_COUNTRIES),
            _places(_COUNTRIES, stat_vars=(_GNI,)),
        ),
        # A quotient is not additive, so its rank reduces nothing and ranks each place's
        # one value.
        {"sum_all": RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED, "rank:observationAbout": None},
    ),
}


@pytest.mark.parametrize("case", list(_CALLS))
def test_a_call_summary_states_the_codes_the_calls_give_over_its_result(case: str) -> None:
    run, expected = _CALLS[case]
    call = run()
    facts = _summary_facts(call)

    called = _call_codes(
        call.as_input(),
        [role.column for role in facts.roles],
        facts.periods.complete_through,
        facts.additive_across_entities,
    )
    assert _fact_codes(facts) == called
    assert {shape: called.get(shape, _ABSENT) for shape in expected} == expected
    assert [(stated, stated.code) for stated in facts.calls] == _stated_codes(
        facts, call.as_input()
    )
    assert facts.rows == call.frame.num_rows


def test_a_call_asked_for_no_move_facts_states_none() -> None:
    frame = _places(_COUNTRIES)
    call = call_verb(
        build_op_spec(
            {
                "verb": "aggregate",
                "group_by": [_PLACE, "time_period"],
                "aggregation": "sum",
                "frame_ref": _FRAME_REF,
            }
        ),
        {"frame_ref": admit(frame, content_version=_FRAME_REF["content_version"])},
        with_move_facts=False,
    )
    assert "move_facts" not in call.summary()


@pytest.mark.parametrize("bound", ["cells", "budget"])
def test_a_result_past_its_cell_cap_or_budget_states_its_unchecked_move_facts(
    monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    """A result of six rows states its checked facts under the cap and the budget, its growth
    among them, with no `checked` member. Past a cap of five cells, or with each clock reading
    1.5 s after the last so the second check starts past the 2 s budget, it states the facts
    its columns give: those same facts, with `checked` false, no calls and no sum's code, and
    no growth runs for them."""
    arguments = {"verb": "aggregate", "group_by": [_PLACE, "time_period"], "aggregation": "sum"}
    within = _called(arguments, _places(_COUNTRIES)).summary()["move_facts"]
    read_growths = calls.growth_refusals
    growths: list[object] = []

    def counted(*args: Any, **kwargs: Any) -> Any:
        growths.append(args)
        return read_growths(*args, **kwargs)

    monkeypatch.setattr(calls, "growth_refusals", counted)
    if bound == "cells":
        monkeypatch.setattr(calls, "RESULT_FACTS_MAX_CELLS", 5)
    else:
        readings = itertools.count(0.0, 1.5)
        monkeypatch.setattr(calls, "monotonic", lambda: next(readings))

    call = _called(arguments, _places(_COUNTRIES))

    assert call.frame.num_rows == 6
    assert "checked" not in within
    assert [entry["verb"] for entry in within["calls"]] == ["rank", "growth", "growth"]
    assert call.summary()["move_facts"] == {
        **within,
        "sum_all": None,
        "roles": [{**role, "sum_over": None} for role in within["roles"]],
        "calls": [],
        "checked": False,
    }
    assert growths == []


def _sparse_sectors(value: float) -> Frame:
    """Kenya's two sectors in 2021 and 2022, each `value`, and Ethiopia's one in 2021, so a
    grid of place and year has three of four cells."""
    return Frame.build(
        role_keys=[_PLACE, "sector"],
        rows=[
            {
                "stat_var": _ODA,
                _PLACE: place,
                "sector": sector,
                "time_period": year,
                "value": value,
                "unit": _USD,
            }
            for place, sector, year in [
                ("dcid:KEN", "dcid:Health", "2021"),
                ("dcid:KEN", "dcid:Education", "2021"),
                ("dcid:KEN", "dcid:Health", "2022"),
                ("dcid:KEN", "dcid:Education", "2022"),
                ("dcid:ETH", "dcid:Health", "2021"),
            ]
        ],
    )


_SUM_BY_PLACE_AND_YEAR = {
    "verb": "aggregate",
    "group_by": [_PLACE, "time_period"],
    "aggregation": "sum",
}
_UNREDUCED_RANK = {"verb": "rank", "rank_by": [_PLACE]}


@pytest.mark.parametrize(
    ("arguments", "value", "floor", "code"),
    [
        pytest.param(_SUM_BY_PLACE_AND_YEAR, 1.0, 0.9, "coverage_insufficient", id="sparse"),
        pytest.param(_SUM_BY_PLACE_AND_YEAR, 1.7e308, 0.0, "non_finite_result", id="overflow"),
        pytest.param(
            _SUM_BY_PLACE_AND_YEAR, 1.7e308, 0.9, "non_finite_result", id="sparse-overflow"
        ),
        pytest.param(_UNREDUCED_RANK, 1.0, 0.0, "role_ambiguous", id="unreduced"),
        pytest.param(_UNREDUCED_RANK, 1.0, 0.9, "role_ambiguous", id="sparse-unreduced"),
    ],
)
def test_a_fault_in_the_rows_refuses_ahead_of_the_coverage_floor(
    arguments: dict[str, object], value: float, floor: float, code: str
) -> None:
    """A non-finite total and a rank entity of several rows with no aggregation name the
    fault in the rows, so a call over a grid below its floor refuses them first."""
    frame = admit(_sparse_sectors(value), content_version=_FRAME_REF["content_version"])

    with pytest.raises(AnalysisRefused) as refused:
        call_verb(
            build_op_spec({**arguments, "frame_ref": _FRAME_REF}),
            {"frame_ref": frame},
            coverage_floor=floor,
        )

    assert refused.value.code == code


def test_a_root_whose_stored_bound_is_no_period_leaves_its_periods_incomplete(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A root's stored `complete_through` that is no time period is read as none, logged,
    so the call answers and states every period of its result incomplete."""
    frame = admit(
        _places(_COUNTRIES),
        content_version=_FRAME_REF["content_version"],
        carried=dataclasses.replace(_ROOT_FACTS, complete_through="not a period"),
    )

    with caplog.at_level(logging.WARNING, logger=calls.__name__):
        call = call_verb(
            build_op_spec({**_SUM_BY_PLACE_AND_YEAR, "frame_ref": _FRAME_REF}),
            {"frame_ref": frame},
        )

    facts = _summary_facts(call)
    assert call.carried.complete_through is None
    assert facts.periods.complete_through is None
    assert facts.additive_across_entities is _ROOT_FACTS.additive_across_entities
    assert any("not a period" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(("change", "additive"), [("absolute", True), ("relative", False)])
def test_an_absolute_growth_keeps_additivity_and_a_relative_one_drops_it(
    change: str, additive: bool
) -> None:
    """An absolute growth is a difference of two values of the measure, so its sum over
    places is the difference of their totals. A relative one is a ratio."""
    call = _called(
        {
            "verb": "growth",
            "window_start": "2021",
            "window_end": "2023",
            "entity_by": [_PLACE],
            "change": change,
        },
        _places(_COUNTRIES),
    )

    assert call.carried.additive_across_entities is additive
    assert _summary_facts(call).additive_across_entities is additive


def test_a_sum_carries_additivity_and_a_share_drops_it() -> None:
    summed = _called(
        {"verb": "aggregate", "group_by": [_PLACE, "time_period"], "aggregation": "sum"},
        _places(_COUNTRIES),
    )
    share = call_verb(
        build_op_spec({"verb": "share_of", "frame_ref": summed.ref.model_dump()}),
        {"frame_ref": summed.as_input()},
    )

    summed_facts, share_facts = _summary_facts(summed), _summary_facts(share)
    assert (summed_facts.additive_across_entities, summed_facts.dimensionless) == (True, False)
    assert (share_facts.additive_across_entities, share_facts.dimensionless) == (False, True)
    assert summed_facts.periods.complete_through == share_facts.periods.complete_through == "2022"


def test_a_mean_and_rank_positions_are_not_additive() -> None:
    mean = _called(
        {"verb": "aggregate", "group_by": ["time_period"], "aggregation": "mean"},
        _places(_COUNTRIES),
    )
    positions = _called(
        {"verb": "rank", "rank_by": [_PLACE], "per_period": True}, _places(_COUNTRIES)
    )

    assert _summary_facts(mean).additive_across_entities is False
    assert _summary_facts(positions).ordinal is True
    assert _summary_facts(positions).additive_across_entities is False


def _rates(additive: bool | None) -> tuple[MoveFacts, Input]:
    """A rate over two places in 2023: Kenya's 10 under no provenance and 20 under a
    declared one, Ethiopia's 25 under that one, with `additive` stated."""
    frame = Frame.build(
        role_keys=[_PLACE],
        rows=[
            {
                "stat_var": _ODA,
                _PLACE: place,
                "time_period": "2023",
                "value": value,
                "unit": "dcid:Percent",
                **({"provenance": provenance} if provenance else {}),
            }
            for place, value, provenance in [
                ("dcid:KEN", 10.0, None),
                ("dcid:KEN", 20.0, "dcid:Survey"),
                ("dcid:ETH", 25.0, "dcid:Survey"),
            ]
        ],
    )
    facts = move_facts(frame, partial_periods=(), additive_across_entities=additive)
    return facts, admit(frame, content_version=_FRAME_REF["content_version"])


@pytest.mark.parametrize("additive", [False, None])
def test_a_stated_rank_combines_no_rows_of_a_measure_not_known_additive(
    additive: bool | None,
) -> None:
    """A null provenance and a declared one read as uniform facets, so a rank that sums
    would rank Kenya's 10 and 20 as 30, ahead of Ethiopia's 25. The stated rank reduces
    nothing, so it refuses Kenya's two rows."""
    facts, admitted = _rates(additive)

    (rank,) = [call for call in facts.calls if call.verb == "rank"]
    assert "aggregation" not in rank.arguments
    assert [(rank, rank.code)] == _stated_codes(dataclasses.replace(facts, calls=(rank,)), admitted)
    assert rank.code == RefusalCode.ROLE_AMBIGUOUS


def test_a_stated_rank_sums_a_measure_known_additive() -> None:
    facts, admitted = _rates(True)

    (rank,) = [call for call in facts.calls if call.verb == "rank"]
    assert (rank.arguments["aggregation"], rank.code) == ("sum", None)
    assert [(rank, None)] == _stated_codes(dataclasses.replace(facts, calls=(rank,)), admitted)
