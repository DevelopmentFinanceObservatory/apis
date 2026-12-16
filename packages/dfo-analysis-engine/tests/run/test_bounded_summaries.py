"""A call's summary states its result bounded (`dfo_analysis_engine.run.summary`): exactly what
the client contract's `bound_result` gives from the full summary, over the cases
analysis-mcp's fixtures were recorded from (`bounded_summary_cases`) and over seeded inputs
whose measures tie at the cut, and built without serialising an entry it leaves out but
those its `series_points` name. The
contract's table declares every field of every engine result, and a field it states whole
has no list.

The full summary states every field of the engine result as `facts_json` gives it under
`result`, read by running the call with `bounded_summary` swapped for that form.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import random
import types
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import islice
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pytest
from bounded_summary_cases import CASES, PAIRED_CASES
from dfo_client_contract.analysis_summary import (
    BOUNDED_MEMBER,
    CAP_STAMPS,
    FULL_MEMBER,
    LIST_CAP,
    NAMED_CAP,
    PAIRED,
    PERIOD_CAP,
    SERIES_POINTS_MEMBER,
    SUMMARY_TABLE,
    FieldBound,
    bound_result,
    check_wire_summary,
)
from dfo_frame_grammar import Frame

from dfo_analysis_engine.paired_verbs.paired import PairedResult
from dfo_analysis_engine.paired_verbs.quotient_of import QuotientOfResult
from dfo_analysis_engine.paired_verbs.share_of import ShareOfResult
from dfo_analysis_engine.run import calls, summary
from dfo_analysis_engine.run.calls import (
    admit,
    build_op_spec,
    derive_frame_content_version,
)
from dfo_analysis_engine.run.checked_calls import (
    call_verb,
)
from dfo_analysis_engine.run.summary import facts_json
from dfo_analysis_engine.verbs import rank as rank_module
from dfo_analysis_engine.verbs.aggregate import AggregateResult
from dfo_analysis_engine.verbs.compare import CompareResult
from dfo_analysis_engine.verbs.filter import FilterResult
from dfo_analysis_engine.verbs.growth import GrowthResult
from dfo_analysis_engine.verbs.join import JoinResult, MatchedKeys
from dfo_analysis_engine.verbs.rank import RankResult
from dfo_analysis_engine.verbs.sum_of import SumOfResult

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


def _full_summary(
    header: Mapping[str, Any], result: object, *, partition_by: Sequence[str] = ()
) -> dict[str, Any]:
    """The full summary: `header` and every field, every entry of `result`."""
    return {**header, FULL_MEMBER: facts_json(result, top=True)}


def _summaries(verb: str, case: Case) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full summary of the call `case` builds, and the bounded one it states, as JSON."""
    frames, parameters = case()
    with patch.object(calls, "bounded_summary", _full_summary):
        full = json.loads(json.dumps(_call(verb, frames, parameters).summary()))
    bounded = json.loads(json.dumps(_call(verb, frames, parameters).summary()))
    return full, bounded


_RECORDED = {**CASES, **PAIRED_CASES}


@pytest.mark.parametrize("name", sorted(_RECORDED))
def test_a_recorded_case_states_the_bound_of_its_full_summary(name: str) -> None:
    verb, case = _RECORDED[name]
    full, bounded = _summaries(verb, case)

    assert {stamp: bounded[stamp] for stamp in CAP_STAMPS} == CAP_STAMPS
    assert bounded == bound_result(full)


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
    extra years, keys that do not share any year, keys with no denominator, and with `zeros`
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
def test_a_result_tied_at_the_cut_states_the_bound_of_its_full_summary(
    name: str, seed: int
) -> None:
    verb, case = _TIED[name]
    full, bounded = _summaries(verb, lambda: case(random.Random(seed)))

    assert bounded == bound_result(full)
    listed = {name: value for name, value in full[FULL_MEMBER].items() if isinstance(value, list)}
    cut = {
        name
        for name, value in listed.items()
        if len(bounded[BOUNDED_MEMBER].get(name, ())) < len(value)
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
def test_a_summary_serialises_only_the_entries_it_keeps_or_its_series_points_name(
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
    stated = _call(verb, frames, parameters).summary()[BOUNDED_MEMBER]

    held = sum(len(stated.get(name, ())) for name in _BOUNDED_LISTS)
    whole = sum(stated.get(count, 0) for count in _BOUNDED_LISTS.values())
    # The entries a list's `series_points` name are stated beside the cut, four per key.
    points = 4 * len(stated.get(SERIES_POINTS_MEMBER, ()))
    shares = ("first_share" in stated) + ("latest_share" in stated)
    assert len(serialised) == held + shares + points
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
    """The ranking stays as columns through the call, the output frame and its step
    record included, so the only `EntityRank`s built are those the summary states."""
    frame = _ranked_rows(random.Random(0), partitions=60, members=40, years=6)
    built: list[object] = []
    real = rank_module.EntityRank

    def counted(**fields: Any) -> object:
        built.append(fields)
        return real(**fields)

    monkeypatch.setattr(rank_module, "EntityRank", counted)
    stated = _call("rank", {"frame_ref": frame}, {"aggregation": "sum", **parameters}).summary()[
        BOUNDED_MEMBER
    ]

    assert len(built) == len(stated["entity_ranks"]) < stated["entity_rank_count"]


@pytest.mark.parametrize(
    ("aggregation", "additive", "summable"),
    [("sum", True, True), (None, True, True), ("mean", True, False), ("sum", None, None)],
    ids=["sum", "no-reduction", "mean", "measure-unknown"],
)
def test_a_rank_is_summable_where_its_input_measure_is_and_its_reduction_keeps_it(
    aggregation: str | None, additive: bool | None, summable: bool | None
) -> None:
    """The rank engine reads the input's `additive_across_entities` through the reduction:
    a mean is no total whatever the measure, and an unknown measure states nothing."""
    call = _provider_rank([1.0, 2.0, 3.0], aggregation=aggregation, additive=additive)

    assert call.result.entities_summable is summable


def _provider_rank(
    values: Sequence[float],
    *,
    aggregation: str | None,
    additive: bool | None,
    years: Sequence[str] = ("2024",),
    **parameters: Any,
) -> calls.VerbCall:
    """A rank of one party provider per value in each of `years`, its measure's
    additivity `additive`, with the rank's other `parameters`."""
    rows: list[dict[str, object]] = [
        {
            "stat_var": _ODA,
            "financingProvider": f"country/P{at}",
            "financingProvider_party_kind": "party",
            "time_period": year,
            "value": value,
        }
        for at, value in enumerate(values)
        for year in years
    ]
    frame = _frame(rows, "financingProvider", "financingProvider_party_kind")
    content_version = derive_frame_content_version(frame)
    op_spec = build_op_spec(
        {
            "verb": "rank",
            "rank_by": ["financingProvider"],
            "aggregation": aggregation,
            "frame_ref": {"spec_id": f"spec_{1:032x}", "content_version": content_version},
            **parameters,
        }
    )
    carried = calls.CarriedFacts(additive_across_entities=additive)
    return call_verb(
        op_spec, {"frame_ref": admit(frame, content_version=content_version, carried=carried)}
    )


@pytest.mark.parametrize(
    ("values", "limit"),
    [
        pytest.param([1.5e308, 1.5e308], None, id="both-overflow"),
        pytest.param([1.5e308, 1.4e308, 1.0], 1, id="ranked-overflows-kept-finite"),
    ],
)
def test_a_rank_total_that_overflows_is_null(values: list[float], limit: int | None) -> None:
    """Values that add past the largest float state neither total, though the kept ranks
    alone add to a finite number, and the counts still are stated, so the summary passes the
    contract's wire check."""
    served = _provider_rank(values, aggregation="sum", additive=True, limit=limit).summary()

    (block,) = served[BOUNDED_MEMBER]["rank_blocks"]
    assert block == {
        "time_period": None,
        "count": len(values) if limit is None else limit,
        "ranked_total": None,
        "kept_total": None,
        "negative_count": 0,
        "ranked_count": len(values),
    }
    check_wire_summary(served)


def test_partitions_ranking_places_at_different_levels_state_their_totals() -> None:
    """One provider gives to two countries and another to two continents. Each partition
    ranks places at one level, and the providers keep apart, so each partition and the
    block state their totals, and the summary passes the contract's wire check."""
    rows: list[dict[str, object]] = [
        {
            "stat_var": _ODA,
            "financingProvider": provider,
            "financingProvider_party_kind": "party",
            "observationAbout": place,
            "observationAbout_type": level,
            "time_period": "2024",
            "value": value,
        }
        for provider, level, places in (
            ("country/P0", "Country", (("country/KEN", 20.0), ("country/TZA", 30.0))),
            ("country/P1", "Continent", (("africa", 10.0), ("europe", 40.0))),
        )
        for place, value in places
    ]
    frame = _frame(
        rows,
        "financingProvider",
        "financingProvider_party_kind",
        "observationAbout",
        "observationAbout_type",
    )
    content_version = derive_frame_content_version(frame)
    op_spec = build_op_spec(
        {
            "verb": "rank",
            "rank_by": ["observationAbout"],
            "partition_by": ["financingProvider"],
            "aggregation": "sum",
            "frame_ref": {"spec_id": f"spec_{1:032x}", "content_version": content_version},
        }
    )
    carried = calls.CarriedFacts(additive_across_entities=True)
    served = call_verb(
        op_spec, {"frame_ref": admit(frame, content_version=content_version, carried=carried)}
    ).summary()

    (block,) = served[BOUNDED_MEMBER]["rank_blocks"]
    assert block["ranked_total"] == 100.0
    assert [partition["ranked_total"] for partition in block["partitions"]] == [50.0, 50.0]
    check_wire_summary(served)


def test_a_rank_totals_only_the_blocks_its_summary_shows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partitioned per-period rank over more periods than a summary shows reads, past the
    two period columns, only the shown blocks: their partition runs, found once each, and
    their values, as Arrow slices summed once for the block and once for its partitions."""
    runs_read: list[int] = []
    summed: list[pa.Array] = []
    real_runs, real_sum = summary.equal_value_runs, summary.finite_sum

    def counted_runs(column: pa.Array) -> list[tuple[Any, int, int]]:
        runs_read.append(len(column))
        return real_runs(column)

    def counted_sum(values: pa.Array) -> float | None:
        summed.append(values)
        return real_sum(values)

    monkeypatch.setattr(summary, "equal_value_runs", counted_runs)
    monkeypatch.setattr(summary, "finite_sum", counted_sum)
    years = [str(1900 + year) for year in range(PERIOD_CAP + 3)]
    rows: list[dict[str, object]] = [
        {
            "stat_var": _ODA,
            "financingProvider": f"country/P{provider}",
            "financingProvider_party_kind": "party",
            "financingRecipient": recipient,
            "financingRecipient_party_kind": "party",
            "time_period": year,
            "value": float(provider + 1),
        }
        for provider in range(3)
        for recipient in ("country/KEN", "country/TZA")
        for year in years
    ]
    frame = _frame(
        rows,
        "financingProvider",
        "financingProvider_party_kind",
        "financingRecipient",
        "financingRecipient_party_kind",
    )
    content_version = derive_frame_content_version(frame)
    op_spec = build_op_spec(
        {
            "verb": "rank",
            "rank_by": ["financingProvider"],
            "partition_by": ["financingRecipient"],
            "per_period": True,
            "limit": 3,
            "aggregation": "sum",
            "frame_ref": {"spec_id": f"spec_{1:032x}", "content_version": content_version},
        }
    )
    carried = calls.CarriedFacts(additive_across_entities=True)
    stated = call_verb(
        op_spec, {"frame_ref": admit(frame, content_version=content_version, carried=carried)}
    ).summary()[BOUNDED_MEMBER]

    blocks = stated["rank_blocks"]
    shown = sum(block["ranked_count"] for block in blocks)
    assert len(blocks) == PERIOD_CAP < stated["rank_block_count"]
    assert all(block["ranked_total"] is not None for block in blocks)
    # Each period column once, then each shown block's kept and ranked partition runs.
    assert sum(runs_read) == 2 * len(rows) + 2 * shown
    assert all(isinstance(values, pa.Array) for values in summed)
    assert sum(len(values) for values in summed) == 4 * shown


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
    stated = _call("join", frames, parameters).summary()[BOUNDED_MEMBER]

    assert stated["matched_key_count"] == 290
    assert asked == [LIST_CAP]


def test_a_period_aggregate_states_its_series_points_beyond_its_cut() -> None:
    """A sum by year over 30 years keeps its 20 largest sums, 2000 to 2019, and states the
    list's first (1990), latest, lowest (2004, left out) and highest entries, the
    highest tying in 2011 and 2016 and going to the earlier."""
    years = [str(1990 + at) for at in range(30)]
    values = {year: 100.0 + 10 * at for at, year in enumerate(years)}
    values |= {"2004": 5.0, "2011": 900.0, "2016": 900.0}
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _ODA,
                "reporter": "dcid:R00",
                "time_period": year,
                "value": value,
                "unit": "USD",
            }
            for year, value in values.items()
        ],
    )
    parameters = {"group_by": ["time_period"], "aggregation": "sum"}
    served = json.loads(json.dumps(_call("aggregate", {"frame_ref": frame}, parameters).summary()))
    check_wire_summary(served)
    stated = served[BOUNDED_MEMBER]

    def group(year: str) -> dict[str, Any]:
        return {
            "group_key": [["time_period", year]],
            "value": values[year],
            "row_count": 1,
            "time_period_min": year,
            "time_period_max": year,
            "value_period": None,
        }

    kept = [entry["group_key"][0][1] for entry in stated["group_summaries"]]
    assert stated["group_summary_count"] == 30
    assert len(kept) == LIST_CAP
    assert "1990" not in kept
    assert "2004" not in kept
    assert stated[SERIES_POINTS_MEMBER] == [
        {
            "key": [],
            "count": 30,
            "first": group("1990"),
            "latest": group("2019"),
            "lowest": group("2004"),
            "highest": group("2011"),
        }
    ]


def _period_aggregate_by_reporter(
    rng: random.Random,
) -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [_row(_reporter(i), year, _tied(rng)) for i in range(50) for year in _years(3)]
    return {"frame_ref": _frame(rows)}, {
        "group_by": ["reporter", "time_period"],
        "aggregation": "sum",
    }


@pytest.mark.parametrize(
    ("verb", "case"),
    [
        pytest.param("aggregate", _period_aggregate_by_reporter, id="aggregate"),
        pytest.param("share_of", _share_of_keyed, id="share_of"),
    ],
)
def test_a_list_of_more_keys_than_its_cap_holds_no_point_state_past_its_cap(
    verb: str, case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A per-period list of more than `LIST_CAP` keys states no `series_points`, and the
    state its reader holds stops growing at the key past the cap."""
    frames, parameters = case(random.Random(0))
    held: list[int] = []
    read = summary.SeriesPoints.read

    def recording(self: summary.SeriesPoints, *args: Any) -> None:
        read(self, *args)
        held.append(-1 if self.held is None else len(self.held))

    monkeypatch.setattr(summary.SeriesPoints, "read", recording)
    stated = _call(verb, frames, parameters).summary()[BOUNDED_MEMBER]

    assert SERIES_POINTS_MEMBER not in stated
    assert max(held) == LIST_CAP
    assert held[-1] == -1


def test_a_group_past_the_cap_naming_two_periods_is_refused() -> None:
    """Every group of a per-period aggregate names one `time_period`, past `LIST_CAP` keys
    too, where the list states no points."""
    groups = [
        types.SimpleNamespace(group_key=(("donor", f"d{n}"), ("time_period", "2020")), value=1.0)
        for n in range(LIST_CAP + 5)
    ]
    groups.append(
        types.SimpleNamespace(
            group_key=(("donor", "dx"), ("time_period", "2020"), ("time_period", "2021")),
            value=1.0,
        )
    )
    bound = FieldBound(name="groups", rule="largest", measure="value", series="group_key")

    with pytest.raises(ValueError, match="time_period"):
        summary.rule_largest({"groups": groups}, bound, None)


def test_a_named_list_holds_its_head() -> None:
    _, bounded = _summaries("quotient_of", lambda: _quotient_of_keyed(random.Random(1)))
    result = bounded[BOUNDED_MEMBER]

    assert len(result["unmatched_keys"]) == NAMED_CAP < result["unmatched_key_count"]
    assert "zero_denominator_cells" not in result
    assert result["zero_denominator_cell_count"] > NAMED_CAP


# Each engine result, by the kind of the contract's table it is bounded under.
_RESULT_KINDS: Mapping[type, str] = {
    AggregateResult: "aggregate",
    GrowthResult: "growth",
    CompareResult: "compare",
    SumOfResult: "sum_of",
    ShareOfResult: "share_of",
    QuotientOfResult: "quotient_of",
    JoinResult: "join",
    FilterResult: "filter",
    RankResult: "rank",
    PairedResult: PAIRED,
}


def _stated_fields(result_type: type) -> dict[str, Any]:
    """The type of each field of `result_type` a full summary can state."""
    hints = typing.get_type_hints(result_type)
    return {
        item.name: hints[item.name]
        for item in dataclasses.fields(result_type)
        if hints[item.name] is not Frame and not item.metadata.get(summary.NOT_A_FACT)
    }


def _types_within(hint: Any) -> Iterator[Any]:
    """`hint` and every type it is built of: its arguments, a type alias's value, and a
    dataclass's field types, at any depth."""
    seen: set[int] = set()
    pending = [hint]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, typing.TypeAliasType):
            pending.append(current.__value__)
        pending.extend(typing.get_args(current))
        if dataclasses.is_dataclass(current) and isinstance(current, type):
            pending.extend(typing.get_type_hints(current).values())


_LISTS = (tuple, list, collections.abc.Sequence, collections.abc.Set, frozenset, set)


def _holds_a_list(hint: Any) -> bool:
    return any(
        (typing.get_origin(within) or within) in _LISTS
        for within in _types_within(hint)
        if not isinstance(within, types.UnionType) and within is not str
    )


def _whole_fields(table: Sequence[FieldBound]) -> set[str]:
    return {bound.name for bound in table if bound.rule == "whole"}


@pytest.mark.parametrize("result_type", list(_RESULT_KINDS), ids=lambda kind: kind.__name__)
def test_the_contract_declares_every_field_of_each_engine_result(result_type: type) -> None:
    """A field the table leaves undeclared is not stated, so a new field of an engine
    result must be declared in the contract before a summary states it, and a field stated
    whole has no list at any depth, so the table bounds every list a summary states."""
    table = SUMMARY_TABLE[_RESULT_KINDS[result_type]]
    fields = _stated_fields(result_type)
    objects = {bound.name: bound.fields for bound in table if bound.rule == "object"}

    assert set(fields) <= {bound.name for bound in table}
    assert [
        name for name in _whole_fields(table) & set(fields) if _holds_a_list(fields[name])
    ] == []
    for name, inner in objects.items():
        inner_fields = _stated_fields(fields[name])
        assert set(inner_fields) <= {bound.name for bound in inner}
        assert [field for field in _whole_fields(inner) if _holds_a_list(inner_fields[field])] == []


def _ranking(**parameters: Any) -> rank_module.RankResult:
    frame = _ranked_rows(random.Random(0), partitions=60, members=40, years=6)
    return rank_module.run_rank(
        frame, aggregation="sum", window_start=None, window_end=None, ascending=False, **parameters
    )


def test_iterating_a_ranking_builds_its_entity_ranks_a_batch_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ranking = _ranking(rank_by=["destination", "reporter"], per_period=True).entity_ranks
    built: list[object] = []
    real = rank_module.EntityRank

    def counted(**fields: Any) -> object:
        built.append(fields)
        return real(**fields)

    monkeypatch.setattr(rank_module, "EntityRank", counted)
    head = list(islice(ranking, 3))

    assert len(ranking) > 2 * rank_module.ITERATION_BATCH
    assert head == list(ranking.at(range(3)))
    assert len(built) == rank_module.ITERATION_BATCH + 3
    built.clear()
    assert list(ranking) == list(ranking.at(range(len(ranking))))
    assert len(built) == 2 * len(ranking)


@pytest.mark.parametrize("limit", [2**63, 2**64, -(2**63) - 1])
def test_a_limit_past_int64_keeps_what_its_rank_numbers_say(limit: int) -> None:
    result = _ranking(rank_by=["destination", "reporter"], limit=limit)
    every = _ranking(rank_by=["destination", "reporter"])

    kept = list(result.kept_ranks)
    assert kept == (list(every.entity_ranks) if limit > 0 else [])
    assert result.frame.num_rows == len(kept)
