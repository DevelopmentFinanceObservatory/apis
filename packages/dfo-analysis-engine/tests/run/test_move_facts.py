"""`calls.move_facts` states the refusal code `calls.call_verb` gives, checked by running every call
it states.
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

from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run import calls, checked_calls
from dfo_analysis_engine.run.calls import (
    CarriedFacts,
    Input,
    VerbCall,
    admit,
    build_op_spec,
)
from dfo_analysis_engine.run.checked_calls import (
    call_verb,
    move_facts,
)
from dfo_analysis_engine.run.move_facts import MoveFacts, StatedCall
from dfo_analysis_engine.run.policy import Policy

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
        # No additivity is stated, so the rank reduces nothing and refuses a provider of two rows.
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
    """Run as dfo-ai renders it: the sums, and a top five of each role in the last complete period,
    summing an entity's rows only when the measure is `additive`.
    """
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
    return [
        (call, _call_code({"verb": call.verb, **call.arguments}, frame)) for call in facts.calls
    ]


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


def _growth(facts: MoveFacts) -> StatedCall:
    (growth,) = [call for call in facts.calls if call.verb == "growth"]
    return growth


@pytest.mark.parametrize(
    ("values", "dimensionless", "change", "value"),
    [
        # No relative change from a base of 0.
        pytest.param({"dcid:KEN": {"2023": 0.0, "2024": 8.0}}, False, "absolute", 8.0, id="zero"),
        pytest.param(
            {"dcid:KEN": {"2023": 2.0, "2024": 8.0}}, False, "relative", 3.0, id="control"
        ),
        pytest.param({"dcid:KEN": {"2023": 2.0, "2024": 8.0}}, None, "absolute", 6.0, id="share"),
    ],
)
def test_the_stated_growth_is_one_the_verb_computes(
    values: dict[str, dict[str, float]], dimensionless: bool | None, change: str, value: float
) -> None:
    frame = _series(values)
    facts = move_facts(frame, partial_periods=(), dimensionless=dimensionless)
    admitted = admit(frame, content_version=_FRAME_REF["content_version"])

    growth = _growth(facts)
    assert (growth.arguments, growth.code) == (
        {"window_start": "2023", "window_end": "2024", "entity_by": [], "change": change},
        None,
    )
    pair = {"spec_id": _FRAME_REF["spec_id"], "content_version": admitted.content_version}
    answered = call_verb(
        build_op_spec({"verb": "growth", **growth.arguments, "frame_ref": pair}),
        {"frame_ref": admitted},
    )
    assert answered.frame.table.column("value").to_pylist() == [value]


def test_a_growth_no_change_computes_states_the_first_tried_with_its_code() -> None:
    frame = _series({"dcid:KEN": {"2023": 1.0}, "dcid:ETH": {"2024": 1.0}})
    facts = move_facts(frame, partial_periods=(), dimensionless=False)

    growth = _growth(facts)
    assert growth.arguments["change"] == "relative"
    assert growth.code == RefusalCode.GROWTH_GAP_YEAR


@pytest.mark.parametrize(
    ("partial", "windows"),
    [
        pytest.param(set(), [("rank", "2023", "2023"), ("growth", "2021", "2023")], id="none"),
        pytest.param(
            {"2023"}, [("rank", "2022", "2022"), ("growth", "2021", "2022")], id="last_partial"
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


def _stated_facts(call: VerbCall) -> MoveFacts:
    return _FACTS.validate_python(call.shape.model_dump(mode="json")["move_facts"])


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
        # One period spans every year, so none is complete.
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
        # The period ends past the roots' bound, so none is complete.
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
        {"sum_all": RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED, "rank:observationAbout": None},
    ),
}


@pytest.mark.parametrize("case", list(_CALLS))
def test_a_calls_facts_state_the_codes_the_calls_give_over_its_result(case: str) -> None:
    run, expected = _CALLS[case]
    call = run()
    facts = _stated_facts(call)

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
    assert call.shape.move_facts is None


@pytest.mark.parametrize("bound", ["cells", "budget"])
def test_a_result_past_its_cell_cap_or_budget_states_its_unchecked_move_facts(
    monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    """A clock step of 1.5 s puts the second check past the 2 s budget."""
    arguments = {"verb": "aggregate", "group_by": [_PLACE, "time_period"], "aggregation": "sum"}
    within = _called(arguments, _places(_COUNTRIES)).shape.model_dump(mode="json")["move_facts"]
    call_growth = checked_calls.growth
    growths: list[object] = []

    def counted(op_spec: Any, frame: Input) -> Any:
        growths.append(op_spec)
        return call_growth(op_spec, frame)

    monkeypatch.setattr(checked_calls, "growth", counted)
    if bound == "cells":
        monkeypatch.setattr(checked_calls, "RESULT_FACTS_MAX_CELLS", 5)
    else:
        readings = itertools.count(0.0, 1.5)
        monkeypatch.setattr(checked_calls, "monotonic", lambda: next(readings))

    call = _called(arguments, _places(_COUNTRIES))

    assert call.frame.num_rows == 6
    assert "checked" not in within
    assert [entry["verb"] for entry in within["calls"]] == ["rank", "growth"]
    assert call.shape.model_dump(mode="json")["move_facts"] == {
        **within,
        "sum_all": None,
        "roles": [{**role, "sum_over": None} for role in within["roles"]],
        "calls": [],
        "checked": False,
    }
    assert growths == []


def _sparse_sectors(value: float) -> Frame:
    """A grid of place and year with three of four cells."""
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
    """A fault in the rows is refused ahead of the coverage floor."""
    frame = admit(_sparse_sectors(value), content_version=_FRAME_REF["content_version"])

    with pytest.raises(AnalysisRefused) as refused:
        call_verb(
            build_op_spec({**arguments, "frame_ref": _FRAME_REF}),
            {"frame_ref": frame},
            policy=Policy(coverage_floor=floor),
        )

    assert refused.value.code == code


def test_a_root_whose_stored_bound_is_no_period_leaves_its_periods_incomplete(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Such a bound is read as none and logged."""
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

    facts = _stated_facts(call)
    assert call.carried.complete_through is None
    assert facts.periods.complete_through is None
    assert facts.additive_across_entities is _ROOT_FACTS.additive_across_entities
    assert any("not a period" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(("change", "additive"), [("absolute", True), ("relative", False)])
def test_an_absolute_growth_keeps_additivity_and_a_relative_one_drops_it(
    change: str, additive: bool
) -> None:
    """An absolute growth sums over places as the difference of totals; a relative one is a ratio."""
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
    assert _stated_facts(call).additive_across_entities is additive


def test_a_sum_carries_additivity_and_a_share_drops_it() -> None:
    summed = _called(
        {"verb": "aggregate", "group_by": [_PLACE, "time_period"], "aggregation": "sum"},
        _places(_COUNTRIES),
    )
    share = call_verb(
        build_op_spec({"verb": "share_of", "frame_ref": summed.ref.model_dump()}),
        {"frame_ref": summed.as_input()},
    )

    summed_facts, share_facts = _stated_facts(summed), _stated_facts(share)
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

    assert _stated_facts(mean).additive_across_entities is False
    assert _stated_facts(positions).ordinal is True
    assert _stated_facts(positions).additive_across_entities is False


def _rates(additive: bool | None) -> tuple[MoveFacts, Input]:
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
    """A null and a declared provenance read as uniform facets, so a summing rank would put Kenya's
    10 and 20 ahead of Ethiopia's 25.
    """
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
