"""A call's summary states its result bounded (`dfo_analysis_engine.summary`): exactly what
analysis-mcp's `reduce_raw` (`summary_oracle`) gives from the full result, over the cases
its fixtures were recorded from (`bounded_summary_cases`) and over seeded inputs whose
measures tie at the cut, and built without serialising an entry it leaves out.

The full summary is the one a call stated before the bound, every field of the engine
result as `facts_json` gives it, read by running the call with `summary_result` swapped
for `facts_json`.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from unittest.mock import patch

import pytest
import summary_oracle
from bounded_summary_cases import CASES, PAIRED_CASES
from dfo_frame_grammar import Frame

from dfo_analysis_engine import calls, summary
from dfo_analysis_engine.calls import admit, build_op_spec, call_verb, derive_frame_content_version
from dfo_analysis_engine.engine import rank as rank_module
from dfo_analysis_engine.engine.join import MatchedKeys
from dfo_analysis_engine.summary import LIST_CAP, LIST_CAP_STAMP, NAMED_CAP, facts_json

type Case = Callable[[], tuple[dict[str, Frame], dict[str, Any]]]

_ODA = "dcid:Oda"
_GNI = "dcid:Gni"


def _call(verb: str, frames: Mapping[str, Frame], parameters: Mapping[str, Any]) -> calls.VerbCall:
    refs = {
        slot: {
            "spec_id": f"spec_{index + 1:032x}",
            "content_version": derive_frame_content_version(frame),
        }
        for index, (slot, frame) in enumerate(frames.items())
    }
    inputs = {
        slot: admit(frame, content_version=refs[slot]["content_version"])
        for slot, frame in frames.items()
    }
    return call_verb(build_op_spec({**parameters, **refs, "verb": verb}), inputs)


def _full_result(result: object, *, partition_by: Sequence[str] = ()) -> object:
    """`result` as a call stated it before the bound: every field, every entry."""
    return facts_json(result, top=True)


def _summaries(verb: str, case: Case) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full summary of the call `case` builds, and the bounded one it states, as JSON."""
    frames, parameters = case()
    with patch.object(calls, "summary_result", _full_result):
        full = json.loads(json.dumps(_call(verb, frames, parameters).summary))
    full.pop(LIST_CAP_STAMP)
    bounded = json.loads(json.dumps(_call(verb, frames, parameters).summary))
    return full, bounded


_RECORDED = {**CASES, **PAIRED_CASES}


@pytest.mark.parametrize("name", sorted(_RECORDED))
def test_a_recorded_case_states_the_reduction_of_its_full_summary(name: str) -> None:
    verb, case = _RECORDED[name]
    full, bounded = _summaries(verb, case)

    assert bounded[LIST_CAP_STAMP] == LIST_CAP
    assert bounded == summary_oracle.reduce_raw(full)
    assert summary_oracle.reduce_raw(bounded) == bounded


# Seeded inputs whose measures take few values, so many entries tie at the cut, each
# list several times longer than its cap.


def _row(
    key: Mapping[str, str], year: str, value: float, *, stat_var: str = _ODA
) -> dict[str, object]:
    return {"stat_var": stat_var, **key, "time_period": year, "value": value, "unit": "USD"}


def _frame(rows: list[dict[str, object]], *roles: str) -> Frame:
    return Frame.build(role_keys=list(roles or ("reporter",)), rows=rows)


def _tied(rng: random.Random) -> float:
    return rng.choice((-3.0, -2.0, 0.0, 2.0, 3.0, 7.0))


def _reporter(index: int) -> dict[str, str]:
    return {"reporter": f"dcid:R{index:04d}"}


def _years(count: int, *, start: int = 1800) -> list[str]:
    return [str(start + index) for index in range(count)]


def _aggregate(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [_row(_reporter(i), year, _tied(rng)) for i in range(400) for year in ("2020", "2021")]
    return {"frame_ref": _frame(rows)}, {"group_by": ["reporter"], "aggregation": "sum"}


def _growth(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        row
        for i in range(300)
        for row in (_row(_reporter(i), "2010", 10.0), _row(_reporter(i), "2020", 10.0 + _tied(rng)))
    ]
    return {"frame_ref": _frame(rows)}, {
        "window_start": "2010",
        "window_end": "2020",
        "entity_by": ["reporter"],
    }


def _compare(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame([_row(_reporter(0), year, 100.0) for year in _years(150)])
    right = _frame([_row(_reporter(1), year, 100.0 + _tied(rng)) for year in _years(150)])
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _sum_of(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame([_row(_reporter(0), year, _tied(rng)) for year in _years(200)])
    right = _frame(
        [_row(_reporter(0), year, _tied(rng), stat_var=_GNI) for year in _years(150, start=1850)]
    )
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _two_sided(
    rng: random.Random, *, zeros: bool
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Keyed numerator and denominator rows: matched keys over three years with one side's
    extra years, keys that share no year, keys with no denominator, and with `zeros`
    denominators that are zero."""
    numerator: list[dict[str, object]] = []
    denominator: list[dict[str, object]] = []
    for i in range(160):
        key = _reporter(i)
        if i < 120:
            for year in ("2018", "2019", "2020"):
                numerator.append(_row(key, year, abs(_tied(rng)) + 1))
                low = zeros and rng.random() < 0.3
                denominator.append(_row(key, year, 0.0 if low else 50.0, stat_var=_GNI))
            if i % 3 == 0:
                numerator.append(_row(key, "2021", 1.0))
            if i % 4 == 0:
                denominator.append(_row(key, "2017", 1.0, stat_var=_GNI))
        elif i < 140:
            numerator.append(_row(key, "2015", 1.0))
            denominator.append(_row(key, "2021", 1.0, stat_var=_GNI))
        else:
            numerator.append(_row(key, "2019", 1.0))
    return numerator, denominator


_KEYED = {"numerator_by": ["reporter"], "denominator_by": {"reporter": "reporter"}}


def _share_of_keyed(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator, denominator = _two_sided(rng, zeros=False)
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, _KEYED


def _share_of_unkeyed(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator = _frame([_row(_reporter(0), year, abs(_tied(rng)) + 1) for year in _years(120)])
    denominator = _frame([_row(_reporter(0), year, 100.0, stat_var=_GNI) for year in _years(120)])
    return {"frame_ref": numerator, "denominator_frame_ref": denominator}, {}


def _quotient_of_keyed(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator, denominator = _two_sided(rng, zeros=True)
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, _KEYED


def _join(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame([_row(_reporter(i), "2021", _tied(rng)) for i in range(300)])
    right = _frame([_row(_reporter(i), "2021", _tied(rng), stat_var=_GNI) for i in range(10, 310)])
    return {"frame_ref": left, "right_frame_ref": right}, {"join_keys": ["reporter"]}


def _filter(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [_row(_reporter(i), "2021", _tied(rng)) for i in range(300)]
    return {"frame_ref": _frame(rows)}, {
        "predicates": [{"kind": "ordered_threshold", "column": "value", "op": "ne", "value": 0.5}]
    }


def _ranked_rows(rng: random.Random, *, partitions: int, members: int, years: int) -> Frame:
    rows = [
        _row({"destination": f"dcid:D{p:03d}", **_reporter(m)}, year, _tied(rng))
        for p in range(partitions)
        for m in range(members)
        for year in _years(years, start=2000)
    ]
    return _frame(rows, "destination", "reporter")


def _rank(**parameters: Any) -> Callable[[random.Random], tuple[dict[str, Frame], dict[str, Any]]]:
    """A rank of reporters over a frame of 30 destinations by 12 reporters over 4 years."""

    def case(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
        frame = _ranked_rows(rng, partitions=30, members=12, years=4)
        return {"frame_ref": frame}, {"aggregation": "sum", **parameters}

    return case


def _paired(verb: str) -> Callable[[random.Random], tuple[dict[str, Frame], dict[str, Any]]]:
    def case(rng: random.Random) -> tuple[dict[str, Frame], dict[str, Any]]:
        aid = _frame(
            [
                _row({"recipient": f"c/{i:03d}"}, year, _tied(rng))
                for i in range(140)
                for year in ("2021", "2022")
            ]
            + [_row({"recipient": f"c/{i:03d}"}, "2023", 1.0) for i in range(0, 140, 3)],
            "recipient",
        )
        gdp = _frame(
            [
                _row({"place": f"c/{i:03d}"}, year, _tied(rng), stat_var=_GNI)
                for i in range(8, 150)
                for year in ("2021", "2022")
            ]
            + [_row({"place": f"c/{i:03d}"}, "2020", 1.0, stat_var=_GNI) for i in range(9, 150, 4)],
            "place",
        )
        left, right = (gdp, aid) if verb == "compare" else (aid, gdp)
        return {"frame_ref": left, "right_frame_ref": right}, {"on": {"recipient": "place"}}

    return case


_TIED: Mapping[
    str, tuple[str, Callable[[random.Random], tuple[dict[str, Frame], dict[str, Any]]]]
] = {
    "aggregate": ("aggregate", _aggregate),
    "growth": ("growth", _growth),
    "compare": ("compare", _compare),
    "sum_of": ("sum_of", _sum_of),
    "share_of_keyed": ("share_of", _share_of_keyed),
    "share_of_unkeyed": ("share_of", _share_of_unkeyed),
    "quotient_of_keyed": ("quotient_of", _quotient_of_keyed),
    "join": ("join", _join),
    "filter": ("filter", _filter),
    "rank_overall": ("rank", _rank(rank_by=["destination", "reporter"])),
    "rank_limit": ("rank", _rank(rank_by=["destination", "reporter"], limit=30)),
    "rank_per_period": ("rank", _rank(rank_by=["destination", "reporter"], per_period=True)),
    "rank_per_period_limit": (
        "rank",
        _rank(rank_by=["destination", "reporter"], per_period=True, limit=25),
    ),
    "rank_partitioned": ("rank", _rank(rank_by=["reporter"], partition_by=["destination"])),
    "rank_partitioned_per_period_limit": (
        "rank",
        _rank(rank_by=["reporter"], partition_by=["destination"], per_period=True, limit=2),
    ),
    "rank_partitioned_by_reporter": (
        "rank",
        _rank(rank_by=["destination"], partition_by=["reporter"]),
    ),
    "paired_compare": ("compare", _paired("compare")),
    "paired_sum_of": ("sum_of", _paired("sum_of")),
}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("name", sorted(_TIED))
def test_a_result_tied_at_the_cut_states_the_reduction_of_its_full_summary(
    name: str, seed: int
) -> None:
    verb, case = _TIED[name]
    full, bounded = _summaries(verb, lambda: case(random.Random(seed)))

    assert bounded == summary_oracle.reduce_raw(full)
    listed = {name: value for name, value in full["result"].items() if isinstance(value, list)}
    cut = {
        name for name, value in listed.items() if len(bounded["result"].get(name, ())) < len(value)
    }
    assert cut, "no list of the case reaches its cap"


# The entry types of the lists a summary bounds, and the lists.
_ENTRY_TYPES = {
    "GroupSummary",
    "EntityGrowth",
    "PeriodComparison",
    "PeriodSum",
    "PeriodLeftOut",
    "PeriodShare",
    "PeriodQuotient",
    "ZeroDenominatorCell",
    "FilterRowSummary",
    "EntityRank",
    "PairedCell",
    "MatchedKey",
}
# The lists a summary bounds, each by the count of the whole list.
_BOUNDED_LISTS = {
    "group_summaries": "group_summary_count",
    "entity_growths": "entity_growth_count",
    "period_comparisons": "period_comparison_count",
    "period_sums": "period_sum_count",
    "left_out": "left_out_count",
    "period_shares": "period_share_count",
    "period_quotients": "period_quotient_count",
    "kept_row_summaries": "kept_row_summary_count",
    "entity_ranks": "entity_rank_count",
    "cells": "cell_count",
    "matched_keys": "matched_key_count",
}


@pytest.mark.parametrize("name", sorted(_TIED))
def test_a_summary_serialises_no_entry_it_leaves_out(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    verb, case = _TIED[name]
    frames, parameters = case(random.Random(0))
    serialised: list[str] = []
    real = summary.facts_json

    def counting(value: object, *, top: bool = False) -> object:
        if type(value).__name__ in _ENTRY_TYPES:
            serialised.append(type(value).__name__)
        return real(value, top=top)

    monkeypatch.setattr(summary, "facts_json", counting)
    stated = _call(verb, frames, parameters).summary["result"]

    held = sum(len(stated.get(name, ())) for name in _BOUNDED_LISTS)
    whole = sum(stated.get(count, 0) for count in _BOUNDED_LISTS.values())
    assert len(serialised) == held + ("first_share" in stated) + ("latest_share" in stated)
    assert held < whole


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param({"rank_by": ["destination", "reporter"]}, id="overall"),
        pytest.param({"rank_by": ["destination", "reporter"], "per_period": True}, id="per-period"),
        pytest.param(
            {"rank_by": ["reporter"], "partition_by": ["destination"], "per_period": True},
            id="partitioned-per-period",
        ),
        pytest.param(
            {"rank_by": ["reporter"], "partition_by": ["destination"], "limit": 3}, id="limit"
        ),
    ],
)
def test_a_rank_builds_an_entity_rank_only_for_each_rank_its_summary_shows(
    parameters: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ranking is held as columns through the call, the output frame and its step
    record included, so the only `EntityRank`s built are those the summary states."""
    frame = _ranked_rows(random.Random(0), partitions=60, members=40, years=6)
    built: list[object] = []
    real = rank_module.EntityRank

    def counted(**fields: Any) -> object:
        built.append(fields)
        return real(**fields)

    monkeypatch.setattr(rank_module, "EntityRank", counted)
    stated = _call("rank", {"frame_ref": frame}, {"aggregation": "sum", **parameters}).summary[
        "result"
    ]

    assert len(built) == len(stated["entity_ranks"]) < stated["entity_rank_count"]


def test_a_join_summary_reads_rows_only_for_the_keys_it_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames, parameters = _join(random.Random(0))
    asked: list[int | None] = []
    rows = MatchedKeys.rows

    def recording(self: MatchedKeys, positions: Any = None) -> Any:
        asked.append(None if positions is None else len(positions))
        return rows(self, positions)

    monkeypatch.setattr(MatchedKeys, "rows", recording)
    stated = _call("join", frames, parameters).summary["result"]

    assert stated["matched_key_count"] == 290
    assert asked == [LIST_CAP]


def test_a_named_list_holds_its_head() -> None:
    _, bounded = _summaries("quotient_of", lambda: _quotient_of_keyed(random.Random(1)))
    result = bounded["result"]

    assert len(result["unmatched_keys"]) == NAMED_CAP < result["unmatched_key_count"]
    assert "zero_denominator_cells" not in result
    assert result["zero_denominator_cell_count"] > NAMED_CAP
