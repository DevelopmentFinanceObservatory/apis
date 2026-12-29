"""A rank's `Ranking`: its `EntityRank`s built a batch at a time, its limit, and whether its
values add up to a total."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from itertools import islice
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.run import calls
from dfo_analysis_engine.run.calls import admit, build_op_spec, derive_frame_content_version
from dfo_analysis_engine.run.checked_calls import call_verb
from dfo_analysis_engine.verbs import rank as rank_module

_ODA = "dcid:Oda"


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


def _ranked_rows(rng: random.Random, *, partitions: int, members: int, years: int) -> Frame:
    rows = [
        _row({"destination": f"dcid:D{p:03d}", **_reporter(m)}, year, _tied(rng))
        for p in range(partitions)
        for m in range(members)
        for year in _years(years, start=2000)
    ]
    return _frame(rows, "destination", "reporter")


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
def test_a_rank_call_builds_no_entity_rank(
    parameters: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ranking stays as columns through the call, the output frame and its step record
    included. An `EntityRank` is built only when a caller reads one."""
    frame = _ranked_rows(random.Random(0), partitions=60, members=40, years=6)
    content_version = derive_frame_content_version(frame)
    op_spec = build_op_spec(
        {
            "verb": "rank",
            "aggregation": "sum",
            "frame_ref": {"spec_id": f"spec_{1:032x}", "content_version": content_version},
            **parameters,
        }
    )
    built: list[object] = []
    real = rank_module.EntityRank

    def counted(**fields: Any) -> object:
        built.append(fields)
        return real(**fields)

    monkeypatch.setattr(rank_module, "EntityRank", counted)
    call = call_verb(op_spec, {"frame_ref": admit(frame, content_version=content_version)})

    assert built == []
    assert call.result.entity_ranks[0] is not None
    assert len(built) == 1


@pytest.mark.parametrize("limit", [2**63, 2**64, -(2**63) - 1])
def test_a_limit_past_int64_keeps_what_its_rank_numbers_say(limit: int) -> None:
    result = _ranking(rank_by=["destination", "reporter"], limit=limit)
    every = _ranking(rank_by=["destination", "reporter"])

    kept = list(result.kept_ranks)
    assert kept == (list(every.entity_ranks) if limit > 0 else [])
    assert result.frame.num_rows == len(kept)
