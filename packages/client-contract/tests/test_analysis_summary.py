"""`dfo_client_contract.analysis_summary` reproduces every vector of
`rules/analysis-summary.json`, every bounded vector is within its caps and
`SUMMARY_MAX_BYTES` and passes `check_wire_summary`, every `fitted` vector fits as
stated, and every `refused` vector is refused with its code at its member.

A vector's `full` summary may hold `$expand` objects in place of long values, which
`expand` builds, so the reviewer's 219,140 shares are stored as their rule.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import jsonschema
import pytest

from dfo_client_contract import bounded_summary_schema, rule
from dfo_client_contract.analysis_summary import (
    BOUNDED_MEMBER,
    CAP_STAMPS,
    DETAIL_OMITTED_MEMBER,
    LIST_CAP,
    PAIRED,
    PERIOD_CAP,
    SERIES_POINTS_MEMBER,
    SUMMARY_MAX_BYTES,
    SUMMARY_TABLE,
    FieldBound,
    MalformedSummaryError,
    bound_result,
    bound_summary,
    check_wire_summary,
    envelope_kind,
    exclusion_counts,
    fit_summary,
    summary_bytes,
    summary_kind,
)


def _days(start: str, count: int) -> list[str]:
    first = dt.date.fromisoformat(start)
    return [(first + dt.timedelta(days=at)).isoformat() for at in range(count)]


def _share_grid(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every share of `keys` keys over `days` days, key by key: the numerator
    `(key * k + day * d) % modulus + offset`, over a constant denominator."""
    numerator = spec["numerator"]
    shares = []
    for key in range(spec["keys"]):
        pairs = [[spec["column"], spec["key_format"].format(key)]]
        for day, period in enumerate(_days(spec["start"], spec["days"])):
            value = float(
                (numerator["key"] * key + numerator["day"] * day) % numerator["modulus"]
                + numerator["offset"]
            )
            shares.append(
                {
                    "time_period": period,
                    "numerator_value": value,
                    "denominator_value": spec["denominator"],
                    "percent": (value / spec["denominator"] + 0.0) * 100.0,
                    "key": pairs,
                }
            )
    return shares


_EXPANSIONS: dict[str, Any] = {
    "days": lambda spec: _days(spec["start"], spec["count"]),
    "day_counts": lambda spec: [
        [day, spec["value"]] for day in _days(spec["start"], spec["count"])
    ],
    "share_grid": _share_grid,
    "text": lambda spec: spec["prefix"] + spec["repeat"] * spec["count"],
}


def expand(value: Any) -> Any:
    """`value` with each `$expand` object built by its `_EXPANSIONS` entry."""
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$expand" in value:
        return _EXPANSIONS[value["$expand"]](value)
    return {name: expand(item) for name, item in value.items()}


_SUITE = rule("analysis-summary")
_VECTORS = _SUITE["vectors"]
_IDS = [vector["name"] for vector in _VECTORS]
_FITTED = _SUITE["fitted"]
_REFUSED = _SUITE["refused"]

# The schema's bounded summary, its three envelopes, as the contract exports it.
_ENVELOPE_SCHEMA = jsonschema.Draft202012Validator(bounded_summary_schema())


@pytest.fixture(scope="module")
def fulls() -> dict[str, dict[str, Any]]:
    return {vector["name"]: expand(vector["full"]) for vector in _VECTORS}


@pytest.mark.parametrize("vector", _VECTORS, ids=_IDS)
def test_the_bound_reproduces_the_vector(
    vector: dict[str, Any], fulls: dict[str, dict[str, Any]]
) -> None:
    bounded = bound_summary(fulls[vector["name"]])

    assert bounded == vector["bounded"]
    assert bound_summary(bounded) == bounded


def _check_list(bound: FieldBound, bounded: Mapping[str, Any]) -> None:
    listed = bounded[bound.name]
    assert bound.cap is not None, bound.name
    assert len(listed) <= bound.cap, bound.name
    if bound.count is not None:
        assert len(listed) <= bounded[bound.count], bound.name


def _within_caps(table: Sequence[FieldBound], bounded: Mapping[str, Any]) -> None:
    """Each list the table bounds holds at most its cap and its count, and the bounded
    result states no field the table does not name."""
    named = {bound.name for bound in table} | {
        bound.count for bound in table if bound.count is not None
    }
    assert set(bounded) <= named, set(bounded) - named
    for bound in table:
        if bound.name not in bounded or bound.rule in ("whole", "dropped"):
            assert bound.rule != "dropped" or bound.name not in bounded
            continue
        if bound.rule == "object":
            _within_caps(bound.fields, bounded[bound.name])
        elif bound.rule not in ("every", "named_parties") and isinstance(
            bounded[bound.name], list
        ):
            _check_list(bound, bounded)


def _lists(value: Any, path: str = "") -> Iterator[tuple[str, list[Any]]]:
    if isinstance(value, list):
        yield path, value
        for item in value:
            yield from _lists(item, path)
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from _lists(item, f"{path}/{name}")


@pytest.mark.parametrize("vector", _VECTORS, ids=_IDS)
def test_a_bounded_vector_is_within_its_caps(vector: dict[str, Any]) -> None:
    bounded = vector["bounded"]
    assert summary_bytes(bounded) <= SUMMARY_MAX_BYTES
    assert {name: bounded[name] for name in CAP_STAMPS} == CAP_STAMPS
    assert "result" not in bounded
    assert check_wire_summary(bounded) == envelope_kind(bounded) != "full"
    assert _ENVELOPE_SCHEMA.is_valid(bounded)
    assert fit_summary(bounded) == bounded
    if DETAIL_OMITTED_MEMBER in bounded:
        assert BOUNDED_MEMBER not in bounded
        return
    _within_caps(SUMMARY_TABLE[summary_kind(bounded)], bounded[BOUNDED_MEMBER])
    for block in bounded[BOUNDED_MEMBER].get("rank_blocks", []):
        assert len(block.get("partitions", [])) <= LIST_CAP
        assert len(block.get("omitted_partitions", [])) <= LIST_CAP
    for path, listed in _lists(bounded[BOUNDED_MEMBER]):
        assert len(listed) <= LIST_CAP * PERIOD_CAP, path


@pytest.mark.parametrize("vector", _VECTORS, ids=_IDS)
def test_the_table_declares_every_field_of_a_full_result(
    vector: dict[str, Any], fulls: dict[str, dict[str, Any]]
) -> None:
    full = fulls[vector["name"]]
    declared = {bound.name for bound in SUMMARY_TABLE[summary_kind(full)]}
    assert set(full["result"]) <= declared, set(full["result"]) - declared


def test_the_vectors_cover_every_kind_and_the_budget() -> None:
    kinds = {summary_kind(vector["bounded"]) for vector in _VECTORS}
    over = [vector for vector in _VECTORS if DETAIL_OMITTED_MEMBER in vector["bounded"]]

    assert kinds == set(SUMMARY_TABLE)
    assert sorted("exclusion_counts" in vector["bounded"] for vector in over) == [
        False,
        True,
    ]


# The member counting a two-sided result's cells, by summary kind.
_CELL_COUNTS = {
    "compare": "period_comparison_count",
    "sum_of": "period_sum_count",
    "paired": "cell_count",
}


def test_the_same_stat_var_count_reads_cells_not_lists() -> None:
    """The vectors hold a two-sided result whose cells pair one StatVar with itself in
    every cell, in none and in some, and a crossed pair whose StatVar lists are whole and
    equal while no cell pairs one StatVar with itself, so a count read off the lists
    fails a vector."""
    states = set()
    for vector in _VECTORS:
        kind = summary_kind(vector["bounded"])
        if kind not in _CELL_COUNTS:
            continue
        bounded = vector["bounded"][BOUNDED_MEMBER]
        cells, same = bounded[_CELL_COUNTS[kind]], bounded["same_stat_var_cell_count"]
        assert 0 <= same <= cells, vector["name"]
        states.add("all" if same == cells else "none" if same == 0 else "some")
    crossed = next(
        vector["bounded"][BOUNDED_MEMBER]
        for vector in _VECTORS
        if vector["name"] == "paired-compare-crossed-stat-vars"
    )

    assert states == {"all", "none", "some"}
    assert len(crossed["left_stat_vars"]) == crossed["left_stat_vars_count"]
    assert crossed["left_stat_vars"] == crossed["right_stat_vars"]
    assert (crossed["same_stat_var_cell_count"], crossed["cell_count"]) == (0, 4)


def test_a_minimal_header_too_large_is_refused(
    fulls: dict[str, dict[str, Any]],
) -> None:
    full = _vector_full("aggregate-over-budget", fulls)
    full["spec_id"] = "x" * SUMMARY_MAX_BYTES

    with pytest.raises(MalformedSummaryError) as excinfo:
        bound_summary(full)
    assert (excinfo.value.code, excinfo.value.loc) == ("summary_too_large", ())


def _vector_full(name: str, fulls: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return copy.deepcopy(fulls[name])


def test_a_field_the_table_does_not_declare_is_not_stated(
    fulls: dict[str, dict[str, Any]],
) -> None:
    full = _vector_full("aggregate-by-reporter", fulls)
    full["result"]["new_list"] = list(range(1000))

    assert "new_list" not in bound_summary(full)[BOUNDED_MEMBER]


@pytest.mark.parametrize(
    ("name", "change", "loc"),
    [
        (
            "aggregate-by-reporter",
            lambda result: result.update(group_summary_count=32),
            ("result", "group_summary_count"),
        ),
        (
            "aggregate-by-reporter",
            lambda result: result["group_summaries"][3].update(value=True),
            ("result", "group_summaries", 3, "value"),
        ),
        (
            "aggregate-by-reporter",
            lambda result: result.update(period_label=["2020"]),
            ("result", "period_label"),
        ),
        (
            "rank-limit",
            lambda result: result["entity_ranks"][0].update(rank="1"),
            ("result", "entity_ranks", 0, "rank"),
        ),
        (
            "rank-totals-limit",
            lambda result: result.update(entities_summable="yes"),
            ("result", "entities_summable"),
        ),
        (
            "rank-totals-limit",
            lambda result: result["entity_ranks"][30].update(value=None),
            ("result", "entity_ranks", 30, "value"),
        ),
        (
            "aggregate-by-year",
            lambda result: result["group_summaries"][0].update(value=math.nan),
            ("result", "group_summaries", 0, "value"),
        ),
        (
            "compare-one-period",
            lambda result: result["period_comparisons"][0].update(delta=None),
            ("result", "period_comparisons", 0, "delta"),
        ),
    ],
    ids=[
        "states-a-count",
        "measure-not-a-number",
        "whole-field-a-list",
        "rank-not-int",
        "summable-not-a-boolean",
        "ranked-value-past-limit-not-a-number",
        "series-measure-not-finite",
        "short-series-measure-null",
    ],
)
def test_a_malformed_full_result_is_refused_at_its_field(
    name: str, change: Any, loc: tuple[str | int, ...], fulls: dict[str, dict[str, Any]]
) -> None:
    full = _vector_full(name, fulls)
    change(full["result"])

    with pytest.raises(MalformedSummaryError) as excinfo:
        bound_summary(full)
    assert excinfo.value.loc == loc


@pytest.mark.parametrize(
    "values",
    [
        [1.5e308, 1.5e308, 1.0e308, 0.0],
        [math.inf, 1.0, 2.0, 0.0],
        [math.inf, -math.inf, 0.0, 0.0],
        [math.nan, 1.0, 2.0, 0.0],
    ],
    ids=[
        "finite-sum-past-float-range",
        "infinite-value",
        "infinities-of-both-signs",
        "nan-value",
    ],
)
def test_a_summable_rank_whose_sum_is_not_finite_states_null_totals(
    values: list[float], fulls: dict[str, dict[str, Any]]
) -> None:
    """`math.fsum` raises `OverflowError` on finite values past the float range and
    `ValueError` on infinities of both signs; both totals are null and the ranking
    stays."""
    full = _vector_full("rank-totals-all-zero", fulls)
    for entry, value in zip(full["result"]["entity_ranks"], values, strict=True):
        entry["value"] = value

    bounded = bound_result(full)[BOUNDED_MEMBER]
    (block,) = bounded["rank_blocks"]

    assert (block["ranked_total"], block["kept_total"]) == (None, None)
    assert (block["count"], block["ranked_count"]) == (4, 4)
    assert len(bounded["entity_ranks"]) == 4


@pytest.mark.parametrize(
    ("name", "block", "ranked_total", "kept_total"),
    [
        ("rank-totals-all-zero", 0, 0.0, 1e-12),
        ("rank-totals-all-zero", 0, 0.0, -1e-12),
        ("rank-totals-partitioned-per-period", 1, 482.0, 482.0 * (1 + 1e-12)),
    ],
    ids=["kept-total-off-equal", "kept-total-off-zero", "kept-total-off-ranked-total"],
)
def test_rank_totals_off_by_rounding_pass(
    name: str, block: int, ranked_total: float, kept_total: float
) -> None:
    """A producer may sum in another order than `math.fsum`, so totals that differ in
    their last bits agree."""
    summary = _vector_bounded(name)
    holder = summary[BOUNDED_MEMBER]["rank_blocks"][block]
    holder["ranked_total"], holder["kept_total"] = ranked_total, kept_total

    check_wire_summary(summary)


class _Entry(Mapping[str, Any]):
    """An entry that records each field read of it."""

    def __init__(self, entry: Mapping[str, Any], reads: set[str]) -> None:
        self._entry = entry
        self._reads = reads

    def __getitem__(self, name: str) -> Any:
        self._reads.add(name)
        return self._entry[name]

    def __iter__(self) -> Iterator[str]:
        self._reads.add("*")
        return iter(self._entry)

    def __len__(self) -> int:
        return len(self._entry)


@pytest.mark.parametrize(
    ("name", "field", "fields"),
    [
        ("aggregate-ties", "group_summaries", {"value"}),
        ("aggregate-by-year-long", "group_summaries", {"group_key", "value"}),
        ("sum-of-long", "period_sums", {"key", "time_period", "value"}),
        ("paired-compare-series", "cells", {"key", "time_period", "value"}),
    ],
    ids=["no-series", "period-groups", "per-period-list", "keyed-cells"],
)
def test_an_entry_left_out_is_read_only_for_its_measure_and_period(
    name: str, field: str, fields: set[str], fulls: dict[str, dict[str, Any]]
) -> None:
    """An entry the cut leaves out is read for its measure and, in a per-period list,
    for its key and period, which the series points read."""
    full = _vector_full(name, fulls)
    entries = full["result"][field]
    reads: list[set[str]] = [set() for _ in entries]
    full["result"][field] = tuple(
        _Entry(entry, read) for entry, read in zip(entries, reads, strict=True)
    )

    bounded = bound_summary(full)[BOUNDED_MEMBER]
    shown = bounded[field]
    pointed = [
        point[entry]
        for point in bounded.get(SERIES_POINTS_MEMBER, [])
        for entry in ("first", "latest", "lowest", "highest")
    ]
    left_out = [
        read
        for entry, read in zip(entries, reads, strict=True)
        if entry not in shown and entry not in pointed
    ]

    assert len(left_out) >= len(entries) - LIST_CAP - len(pointed) > 0
    assert all(read <= fields for read in left_out)


_SERIES_VECTORS = [
    vector
    for vector in _VECTORS
    if SERIES_POINTS_MEMBER in vector["bounded"].get(BOUNDED_MEMBER, {})
]


@pytest.mark.parametrize(
    "vector", _SERIES_VECTORS, ids=[vector["name"] for vector in _SERIES_VECTORS]
)
def test_a_summary_without_series_points_passes(vector: dict[str, Any]) -> None:
    """A producer that predates the series points states none, and its summaries
    stay valid."""
    summary = _vector_bounded(vector["name"])
    del summary[BOUNDED_MEMBER][SERIES_POINTS_MEMBER]

    assert check_wire_summary(summary) == "normal"


def test_the_vectors_cover_the_series_points() -> None:
    """The vectors state series points for every kind with a per-period list, cut and
    whole, keyed and not, and leave them out past the key cap and with no period."""
    stated = {summary_kind(vector["bounded"]) for vector in _SERIES_VECTORS}
    keyed = {
        summary_kind(vector["bounded"])
        for vector in _SERIES_VECTORS
        if len(vector["bounded"][BOUNDED_MEMBER][SERIES_POINTS_MEMBER]) > 1
    }

    assert stated == {
        "aggregate",
        "compare",
        "sum_of",
        "share_of",
        "quotient_of",
        PAIRED,
    }
    assert keyed >= {"aggregate", "quotient_of", PAIRED}
    for name in ("aggregate-by-reporter", "aggregate-by-reporter-and-year-wide"):
        assert SERIES_POINTS_MEMBER not in _vector_bounded(name)[BOUNDED_MEMBER]


def test_series_points_tie_to_the_earliest_period() -> None:
    (point,) = _vector_bounded("aggregate-by-year-ties")[BOUNDED_MEMBER][
        SERIES_POINTS_MEMBER
    ]

    assert (point["lowest"]["value"], point["lowest"]["group_key"]) == (
        50.0,
        [["time_period", "1995"]],
    )
    assert (point["highest"]["value"], point["highest"]["group_key"]) == (
        200.0,
        [["time_period", "1992"]],
    )


def test_a_latest_share_the_cut_drops_from_an_unordered_key_passes(
    fulls: dict[str, dict[str, Any]],
) -> None:
    """A key whose shares are out of period order may lose its latest period to the
    cut, and its points still state it."""
    full = copy.deepcopy(fulls["share-of-keyed-monthly"])
    shares = full["result"]["period_shares"]
    first_key = shares[0]["key"]
    run = [at for at, share in enumerate(shares) if share["key"] == first_key]
    latest = max(run, key=lambda at: shares[at]["time_period"])
    moved = shares.pop(latest)
    shares.insert(run[2], moved)

    bounded = bound_summary(full)
    shown = bounded[BOUNDED_MEMBER]["period_shares"]

    assert moved not in shown
    assert check_wire_summary(bounded) == "normal"


def test_a_latest_share_tied_and_cut_passes(
    fulls: dict[str, dict[str, Any]],
) -> None:
    """Two shares of a key tie for its latest period, and the cut hides the earlier
    one in the list, which the points state as the latest."""
    full = copy.deepcopy(fulls["share-of-keyed-monthly"])
    shares = full["result"]["period_shares"]
    first_key = shares[0]["key"]
    run = [at for at, share in enumerate(shares) if share["key"] == first_key]
    latest = shares[run[-1]]["time_period"]
    tied = shares[run[2]]
    tied["time_period"] = latest

    bounded = bound_summary(full)
    (point, _) = bounded[BOUNDED_MEMBER][SERIES_POINTS_MEMBER]

    assert point["latest"] == tied
    assert tied not in bounded[BOUNDED_MEMBER]["period_shares"]
    assert check_wire_summary(bounded) == "normal"


@pytest.mark.parametrize("vector", _FITTED, ids=[v["name"] for v in _FITTED])
def test_a_stamped_summary_past_the_ceiling_is_fitted(vector: dict[str, Any]) -> None:
    stamped = expand(vector["stamped"])
    fitted = fit_summary(stamped)

    assert summary_bytes(stamped) > SUMMARY_MAX_BYTES
    assert fitted == vector["fitted"]
    assert bound_summary(stamped) == fitted
    assert fit_summary(fitted) == fitted
    assert check_wire_summary(fitted) == envelope_kind(fitted)


@pytest.mark.parametrize("vector", _REFUSED, ids=[v["name"] for v in _REFUSED])
def test_a_refused_vector_is_refused_at_its_member(vector: dict[str, Any]) -> None:
    summary = expand(vector["summary"])

    with pytest.raises(MalformedSummaryError) as excinfo:
        check_wire_summary(summary)
    assert (excinfo.value.code, list(excinfo.value.loc)) == (
        vector["code"],
        vector["loc"],
    )
    assert _ENVELOPE_SCHEMA.is_valid(summary) == (vector["code"] != "envelope_invalid")


def _vector_bounded(name: str) -> dict[str, Any]:
    return copy.deepcopy(next(v for v in _VECTORS if v["name"] == name)["bounded"])


def _drop(summary: dict[str, Any], *path: str | int) -> None:
    *head, last = path
    for step in head:
        summary = summary[step]
    del summary[last]


def _set(summary: dict[str, Any], value: Any, *path: str | int) -> None:
    *head, last = path
    for step in head:
        summary = summary[step]
    summary[last] = value


def _swap_extremes(point: dict[str, Any]) -> None:
    point["lowest"], point["highest"] = point["highest"], point["lowest"]


def _skew_shares(summary: dict[str, Any]) -> None:
    """Move one share from the first key to the second, keeping the total."""
    shares = summary[BOUNDED_MEMBER]["period_shares"]
    shares[0]["key"] = shares[3]["key"]


@pytest.mark.parametrize(
    ("name", "change", "code", "loc"),
    [
        (
            "growth",
            lambda s: _set(s, 3, "warning_count"),
            "envelope_invalid",
            ("warning_count",),
        ),
        (
            "growth",
            lambda s: _drop(s, "named_cap"),
            "envelope_invalid",
            ("named_cap",),
        ),
        (
            "rank-party-totals-long-keys",
            lambda s: _set(s, {}, "parameters"),
            "envelope_invalid",
            ("parameters",),
        ),
        (
            "aggregate-over-budget",
            lambda s: _set(s, 1, "role_key_count"),
            "envelope_invalid",
            ("role_key_count",),
        ),
        (
            "growth",
            lambda s: s.pop(BOUNDED_MEMBER),
            "envelope_invalid",
            (),
        ),
        (
            "growth",
            lambda s: _set(s, 25, "list_cap"),
            "cap_stamp_invalid",
            ("list_cap",),
        ),
        (
            "aggregate-over-budget",
            lambda s: _set(s, {"code": "other"}, DETAIL_OMITTED_MEMBER),
            "envelope_invalid",
            (DETAIL_OMITTED_MEMBER,),
        ),
        (
            "growth",
            lambda s: _set(s, [], BOUNDED_MEMBER, "exclusions"),
            "field_undeclared",
            (BOUNDED_MEMBER, "exclusions"),
        ),
        (
            "growth",
            lambda s: _drop(s, BOUNDED_MEMBER, "observed_periods_count"),
            "list_cut_invalid",
            (BOUNDED_MEMBER, "observed_periods_count"),
        ),
        (
            "share-of-keyed",
            lambda s: s[BOUNDED_MEMBER]["period_shares"].pop(),
            "list_cut_invalid",
            (BOUNDED_MEMBER, "period_shares"),
        ),
        (
            "rank-per-period",
            lambda s: s[BOUNDED_MEMBER]["entity_ranks"].pop(),
            "list_cut_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 2),
        ),
        (
            "rank-per-period",
            lambda s: _set(
                s, ["2019"], BOUNDED_MEMBER, "entity_ranks", 0, "time_period"
            ),
            "list_cut_invalid",
            (BOUNDED_MEMBER, "entity_ranks", 0, "time_period"),
        ),
        (
            "rank-per-period",
            lambda s: _set(
                s, ["2019"], BOUNDED_MEMBER, "rank_blocks", 0, "time_period"
            ),
            "list_cut_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "time_period"),
        ),
        (
            "share-of-keyed",
            _skew_shares,
            "list_cut_invalid",
            (BOUNDED_MEMBER, "period_shares"),
        ),
        (
            "rank-partitioned-deep",
            lambda s: s[BOUNDED_MEMBER]["entity_ranks"].pop(),
            "list_cut_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "partitions", 2),
        ),
        (
            "rank",
            lambda s: _set(s, 30, BOUNDED_MEMBER, "rank_blocks", 0, "partition_count"),
            "partition_cut_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "partition_count"),
        ),
        (
            "rank-party-totals-long-keys",
            lambda s: s["warnings"].append("one more"),
            "list_cut_invalid",
            ("warnings",),
        ),
        (
            "rank-totals-partitioned-per-period",
            lambda s: _drop(
                s, BOUNDED_MEMBER, "rank_blocks", 0, "partitions", 3, "ranked_count"
            ),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "partitions", 3, "ranked_count"),
        ),
        (
            "rank-totals-partitioned-per-period",
            lambda s: [
                _drop(s, BOUNDED_MEMBER, "rank_blocks", 0, "partitions", 3, member)
                for member in (
                    "ranked_total",
                    "kept_total",
                    "ranked_count",
                    "negative_count",
                )
            ],
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "partitions", 3),
        ),
        (
            "rank-totals-limit",
            lambda s: _set(
                s, "15787.5", BOUNDED_MEMBER, "rank_blocks", 0, "ranked_total"
            ),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "ranked_total"),
        ),
        (
            "rank-totals-limit",
            lambda s: _set(s, None, BOUNDED_MEMBER, "rank_blocks", 0, "ranked_total"),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "kept_total"),
        ),
        (
            "rank-totals-limit",
            lambda s: _set(s, -1, BOUNDED_MEMBER, "rank_blocks", 0, "negative_count"),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "negative_count"),
        ),
        (
            "rank-totals-limit",
            lambda s: _set(s, 33, BOUNDED_MEMBER, "rank_blocks", 0, "negative_count"),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "negative_count"),
        ),
        (
            "rank-totals-limit",
            lambda s: _set(s, 24, BOUNDED_MEMBER, "rank_blocks", 0, "ranked_count"),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "count"),
        ),
        (
            "rank-totals-all-zero",
            lambda s: _set(s, 10.0, BOUNDED_MEMBER, "rank_blocks", 0, "ranked_total"),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 0, "kept_total"),
        ),
        (
            "rank-totals-partitioned-per-period",
            lambda s: _set(
                s, 25.0, BOUNDED_MEMBER, "rank_blocks", 1, "partitions", 0, "kept_total"
            ),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 1, "partitions", 0, "kept_total"),
        ),
        (
            "rank-totals-partitioned-per-period",
            lambda s: _set(s, -1.0, BOUNDED_MEMBER, "rank_blocks", 1, "kept_total"),
            "rank_totals_invalid",
            (BOUNDED_MEMBER, "rank_blocks", 1, "kept_total"),
        ),
        (
            "aggregate-by-reporter",
            lambda s: _set(
                s,
                _vector_bounded("aggregate-by-year")[BOUNDED_MEMBER][
                    SERIES_POINTS_MEMBER
                ],
                BOUNDED_MEMBER,
                SERIES_POINTS_MEMBER,
            ),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER),
        ),
        (
            "quotient-of-keyed-series",
            lambda s: s[BOUNDED_MEMBER][SERIES_POINTS_MEMBER].append(
                s[BOUNDED_MEMBER][SERIES_POINTS_MEMBER][0]
            ),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER, 3, "key"),
        ),
        (
            "aggregate-by-year-long",
            lambda s: _swap_extremes(s[BOUNDED_MEMBER][SERIES_POINTS_MEMBER][0]),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER, 0),
        ),
        (
            "paired-compare-series",
            lambda s: _set(
                s,
                [["financingRecipient", "country/C01"]],
                BOUNDED_MEMBER,
                SERIES_POINTS_MEMBER,
                0,
                "key",
            ),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER, 0),
        ),
        (
            "sum-of-long",
            lambda s: [
                _drop(s, BOUNDED_MEMBER, name)
                for name in ("period_sums", "period_sum_count")
            ],
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER),
        ),
        (
            "compare-one-period",
            lambda s: _drop(s, BOUNDED_MEMBER, SERIES_POINTS_MEMBER, 0, "latest"),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER, 0),
        ),
        (
            "compare-one-period",
            lambda s: _set(
                s,
                2020,
                BOUNDED_MEMBER,
                SERIES_POINTS_MEMBER,
                0,
                "lowest",
                "time_period",
            ),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER, 0, "lowest", "time_period"),
        ),
        (
            "aggregate-by-year-long",
            lambda s: s[BOUNDED_MEMBER][SERIES_POINTS_MEMBER][0]["highest"].update(
                value=1e9
            ),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER),
        ),
        (
            "share-of-keyed-review",
            lambda s: _set(s, LIST_CAP + 1, BOUNDED_MEMBER, "key_count"),
            "series_points_invalid",
            (BOUNDED_MEMBER, SERIES_POINTS_MEMBER),
        ),
    ],
    ids=[
        "normal-states-warning-count",
        "normal-misses-a-stamp",
        "minimal-states-parameters",
        "omitted-states-role-key-count",
        "no-envelope-member",
        "stamp-not-its-cap",
        "detail-omitted-other-code",
        "bounded-states-a-dropped-field",
        "cut-list-without-its-count",
        "keyed-shares-cut-short",
        "per-period-block-cut-short",
        "rank-time-period-an-array",
        "rank-block-time-period-an-array",
        "keyed-shares-skewed-between-keys",
        "partition-shows-fewer-than-its-preview",
        "unpartitioned-block-states-partitions",
        "minimal-warnings-past-warning-count",
        "partition-totals-without-ranked-count",
        "one-partition-states-no-totals",
        "ranked-total-a-string",
        "one-total-null",
        "negative-count-below-zero",
        "negative-count-past-ranked-count",
        "kept-count-past-ranked-count",
        "kept-total-short-of-ranked-total-with-every-rank-kept",
        "kept-total-past-ranked-total-without-negatives",
        "kept-total-below-zero-without-negatives",
        "series-points-of-a-list-with-no-period",
        "series-points-name-a-key-twice",
        "series-points-lowest-above-highest",
        "series-points-of-another-key",
        "series-points-without-their-list",
        "series-points-miss-an-entry",
        "series-points-period-not-a-string",
        "series-points-highest-past-the-largest-shown",
        "keyed-share-points-past-the-key-cap",
    ],
)
def test_a_summary_off_the_rule_is_refused_at_its_member(
    name: str, change: Any, code: str, loc: tuple[str | int, ...]
) -> None:
    summary = _vector_bounded(name)
    change(summary)

    with pytest.raises(MalformedSummaryError) as excinfo:
        check_wire_summary(summary)
    assert (excinfo.value.code, excinfo.value.loc) == (code, loc)
    if code == "envelope_invalid" and loc != (DETAIL_OMITTED_MEMBER,):
        assert not _ENVELOPE_SCHEMA.is_valid(summary)


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (bound_result, "growth"),
        (fit_summary, "full"),
        (check_wire_summary, "full"),
    ],
    ids=["bound-a-bounded-summary", "fit-a-full-summary", "check-a-full-summary"],
)
def test_an_operation_refuses_an_envelope_it_does_not_take(
    operation: Any, name: str, fulls: dict[str, dict[str, Any]]
) -> None:
    summary = fulls["growth"] if name == "full" else _vector_bounded(name)

    with pytest.raises(MalformedSummaryError) as excinfo:
        operation(summary)
    assert excinfo.value.code == "envelope_unexpected"


def test_a_full_summary_stating_a_stamp_fits_no_envelope(
    fulls: dict[str, dict[str, Any]],
) -> None:
    full = {**fulls["growth"], **CAP_STAMPS}

    with pytest.raises(MalformedSummaryError) as excinfo:
        bound_summary(full)
    assert (excinfo.value.code, excinfo.value.loc) == (
        "envelope_invalid",
        ("list_cap",),
    )


def test_the_exported_envelope_schema_embeds_whole() -> None:
    assert "$ref" not in json.dumps(bounded_summary_schema())


def test_a_negative_exclusion_row_count_is_refused() -> None:
    with pytest.raises(MalformedSummaryError) as excinfo:
        exclusion_counts([{"reason": "party_total", "side": None, "rows": -1}])

    assert excinfo.value.loc == ("exclusions", 0, "rows")
