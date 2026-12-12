"""The summary of a verb call (`calls.VerbCall.summary`) in its normal envelope, the form the
client contract's `dfo_client_contract.analysis_summary` states.

`bounded_summary` gives the summary of a call from its header (every member but the engine
result) and its engine result. The result is stated under `bounded`: each field
`SUMMARY_TABLE` declares for the summary's kind (`summary_kind`), bounded by the field's
rule, and no other, so every list a bounded summary contains has a declared bound. The
summary includes `CAP_STAMPS`. No byte ceiling applies here: the summary served is fitted
within `SUMMARY_MAX_BYTES` by the contract's `fit_summary`, after every member is added to
it. The contract module's docstring states each rule.

The contract's `bound_result` applies the rules to a full summary as JSON. This module
applies the same rules to the engine's result as it has it, so a rule reads the field it
ranks or groups on from the entries it leaves out, off the Arrow columns where the engine
has them (a join's matched keys, a rank's `Ranking`), and serialises only the entries it
keeps (`facts_json`). The two give equal summaries: `tests/test_summary_vectors.py` replays
the contract's vectors through the engine, and `tests/test_bounded_summaries.py` checks
the engine's summary against `bound_result` of the full one.
"""

from __future__ import annotations

import dataclasses
import heapq
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import pyarrow as pa
from dfo_client_contract.analysis_summary import (
    BOUNDED_MEMBER,
    CAP_STAMPS,
    LIST_CAP,
    NAMED_CAP,
    PERIOD_CAP,
    SERIES_POINT_ENTRIES,
    SERIES_POINTS_MEMBER,
    SUMMABLE_MEMBER,
    SUMMARY_TABLE,
    FieldBound,
    period_window,
    preview_counts,
    summary_kind,
)
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest

from dfo_analysis_engine.kernel.columnar import positions
from dfo_analysis_engine.kernel.common import FACT_WHEN_KNOWN, FACT_WHEN_SET, NOT_A_FACT
from dfo_analysis_engine.paired_verbs.two_sided import KeyPairs, KeyPeriods
from dfo_analysis_engine.verbs.join import MatchedKeys
from dfo_analysis_engine.verbs.rank import Ranking


def facts_json(value: object, *, top: bool = False) -> object:
    """`value`, an engine result or a part of one, as JSON. A frame is left out
    of the top-level result. A unit is its pin form. Join's matched keys are
    their rows, and a rank's `Ranking` its `EntityRank`s."""
    if isinstance(value, MatchedKeys):
        value = value.rows()
    if isinstance(value, Ranking):
        value = tuple(value)
    if isinstance(value, UnitRequest | ComposedUnit):
        return value.as_json()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {name: facts_json(item) for name, item in _fact_fields(value, top=top)}
    if isinstance(value, Mapping):
        return {str(key): facts_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [facts_json(item) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"no JSON form for {type(value)!r}")


def _fact_fields(value: object, *, top: bool) -> list[tuple[str, object]]:
    """The fields of the dataclass `value` its full JSON states, in field order: all but
    those marked `NOT_A_FACT`, those marked `FACT_WHEN_SET` while empty, those marked
    `FACT_WHEN_KNOWN` while None, and, in the top-level result, its frame."""
    assert dataclasses.is_dataclass(value)
    fields: list[tuple[str, object]] = []
    for item in dataclasses.fields(value):
        held = getattr(value, item.name)
        if top and isinstance(held, Frame):
            continue
        if (
            item.metadata.get(NOT_A_FACT)
            or (item.metadata.get(FACT_WHEN_SET) and not held)
            or (item.metadata.get(FACT_WHEN_KNOWN) and held is None)
        ):
            continue
        fields.append((item.name, held))
    return fields


def bounded_summary(
    header: Mapping[str, Any], result: object, *, partition_by: Sequence[str] = ()
) -> dict[str, Any]:
    """The summary of a call whose summary members but the result are `header` and whose
    engine result is `result`, in its normal envelope (see the module docstring).
    `partition_by` is a rank's, which its blocks are cut by."""
    table = SUMMARY_TABLE[summary_kind(header)]
    context = _Context(partition_by=frozenset(partition_by))
    bounded = _bounded(dict(_fact_fields(result, top=True)), table, context)
    return {**header, BOUNDED_MEMBER: bounded, **CAP_STAMPS}


@dataclass(kw_only=True)
class _Context:
    """What one rule passes to a later one: the key pairs a rank's shown ranks and named
    partitions name, which `named_parties` keeps."""

    partition_by: frozenset[str]
    named: set[tuple[str, str]] = field(default_factory=set)


type _Facts = Mapping[str, object]
type _Rule = Callable[[_Facts, FieldBound, _Context], dict[str, Any]]


def _bounded(facts: _Facts, table: Sequence[FieldBound], context: _Context) -> dict[str, Any]:
    """`facts`, a result's fields by name, bounded by `table`: a field the result states is
    stated by its rule, and a fact read from other fields when the result states them."""
    bounded: dict[str, Any] = {}
    for bound in table:
        if bound.rule in ("stated", "unmatched_periods"):
            if all(name in facts for name in bound.source):
                bounded |= _RULES[bound.rule](facts, bound, context)
        elif bound.name in facts:
            bounded |= _RULES[bound.rule](facts, bound, context)
    return bounded


def _listed(facts: _Facts, name: str) -> Sequence[Any]:
    return cast("Sequence[Any]", facts[name])


def _kept(entries: Sequence[Any], bound: FieldBound, positions: Iterable[int]) -> dict[str, Any]:
    assert bound.count is not None
    return {
        bound.name: [facts_json(entries[position]) for position in positions],
        bound.count: len(entries),
    }


def _largest_positions(sizes: Sequence[float], cap: int) -> list[int]:
    """The positions of the `cap` largest `sizes`, ties going to the earlier, in order.
    `heapq.nlargest` has `cap` positions, and breaks ties as a stable descending sort
    does."""
    if len(sizes) <= cap:
        return list(range(len(sizes)))
    return sorted(heapq.nlargest(cap, range(len(sizes)), key=sizes.__getitem__))


def _rule_whole(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    return {bound.name: facts_json(facts[bound.name])}


def _rule_dropped(_facts: _Facts, _bound: FieldBound, _: _Context) -> dict[str, Any]:
    return {}


def _rule_head(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    entries = _listed(facts, bound.name)
    assert bound.cap is not None
    return _kept(entries, bound, range(min(bound.cap, len(entries))))


def _rule_window(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    entries = _listed(facts, bound.name)
    return _kept(entries, bound, period_window(len(entries)))


def rule_largest(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    """The `LIST_CAP` entries largest in magnitude, and, for a per-period list
    (`FieldBound.series`), its `series_points`, read in the same pass over the entries."""
    entries = facts[bound.name]
    if isinstance(entries, MatchedKeys):
        return _largest_matched_keys(entries, bound)
    entries = cast("Sequence[Any]", entries)
    measure = bound.measure
    assert measure is not None
    points = None if bound.series is None else SeriesPoints()
    sizes: list[float] = []
    for position, entry in enumerate(entries):
        value = getattr(entry, measure)
        sizes.append(abs(value))
        if points is None:
            continue
        if bound.series == "group_key":
            pairs: KeyPairs = entry.group_key
            periods = [cell for column, cell in pairs if column == "time_period"]
            if not periods and position == 0:
                # An aggregate grouped by no period: it has no period column.
                points = None
                continue
            if len(periods) != 1:
                raise ValueError(f"group {pairs!r} names other than one time_period")
            if points.held is not None:
                key = tuple(pair for pair in pairs if pair[0] != "time_period")
                points.read(position, key, periods[0], value)
        elif points.held is not None:
            points.read(position, getattr(entry, "key", ()), entry.time_period, value)
    kept = _kept(entries, bound, _largest_positions(sizes, LIST_CAP))
    return kept if points is None else kept | points.stated(entries)


class SeriesPoints:
    """The `series_points` of a per-period list, read an entry at a time: per key, in the
    order keys first appear, its entry count and its first, latest, lowest and highest
    entries, ties going to the earliest period and then the earlier entry; nothing for an
    empty list or one of more than `LIST_CAP` keys. The contract README's `series_points`
    section states the rule.

    `held` maps each key to its count, then the position and period of its first and
    latest entries and the position, value and period of its lowest and highest. It is
    `None` once a key past `LIST_CAP` is read, so a wide list holds at most `LIST_CAP + 1`
    keys' state and the reader stops reading keys."""

    def __init__(self) -> None:
        self.held: dict[KeyPairs, list[Any]] | None = {}

    def read(self, position: int, key: KeyPairs, period: str, value: float) -> None:
        """Read the entry at `position`: its key, period and measure."""
        held = self.held
        if held is None:
            return
        at = held.get(key)
        if at is None:
            held[key] = [
                *(1, position, period, position, period),
                *(position, value, period, position, value, period),
            ]
            if len(held) > LIST_CAP:
                self.held = None
            return
        at[0] += 1
        if period < at[2]:
            at[1:3] = position, period
        if period > at[4]:
            at[3:5] = position, period
        if (value, period) < (at[6], at[7]):
            at[5:8] = position, value, period
        if (-value, period) < (-at[9], at[10]):
            at[8:11] = position, value, period

    def stated(self, entries: Sequence[Any]) -> dict[str, Any]:
        """The `series_points` member of the list `entries` read, if it states one."""
        if not self.held:
            return {}
        points = [
            {
                "key": facts_json(key),
                "count": at[0],
                **{
                    entry: facts_json(entries[position])
                    for entry, position in zip(
                        SERIES_POINT_ENTRIES, (at[1], at[3], at[5], at[8]), strict=True
                    )
                },
            }
            for key, at in self.held.items()
        ]
        return {SERIES_POINTS_MEMBER: points}


def _largest_matched_keys(matched: MatchedKeys, bound: FieldBound) -> dict[str, Any]:
    """The `LIST_CAP` matched keys whose larger side is largest in magnitude, read off the
    Arrow arrays, so only the keys kept become rows."""
    count = len(matched)
    if count <= LIST_CAP:
        kept = list(range(count))
    else:
        larger = array_kernel(
            "max_element_wise",
            array_kernel("abs", matched.left_values),
            array_kernel("abs", matched.right_values),
        )
        # The top `LIST_CAP` by size, the position breaking ties so the earlier of two
        # equal sizes is kept: `select_k_unstable` has only `LIST_CAP` candidates and
        # orders ties by no key it is not given.
        order = array_kernel(
            "select_k_unstable",
            pa.table({"size": larger, "position": positions(count)}),
            k=LIST_CAP,
            sort_keys=[("size", "descending"), ("position", "ascending")],
        )
        kept = sorted(cast("list[int]", order.to_pylist()))
    assert bound.count is not None
    return {bound.name: [facts_json(row) for row in matched.rows(kept)], bound.count: count}


def _key_window(positions: Sequence[int], sizes: Sequence[float]) -> list[int]:
    """Of one key's shares at `positions`, those a `key_periods` cut keeps: every one up to
    `PERIOD_CAP`, else the first, the largest (the earliest of equal ones), and the latest
    up to `PERIOD_CAP`, in list order."""
    if len(positions) <= PERIOD_CAP:
        return list(positions)
    largest = max(range(len(positions)), key=lambda i: (sizes[positions[i]], -i))
    chosen = {0, largest}
    at = len(positions) - 1
    while len(chosen) < PERIOD_CAP:
        chosen.add(at)
        at -= 1
    return [positions[i] for i in sorted(chosen)]


def _rule_key_periods(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    """A `share_of`'s shares: keyed, the shares `_key_window` keeps of each of the
    `LIST_CAP` keys whose largest share is largest, with each one's share count; un-keyed,
    the `LIST_CAP` largest shares, with the first and the latest share."""
    shares = _listed(facts, bound.name)
    points = SeriesPoints()
    sizes: list[float] = []
    by_key: dict[KeyPairs, list[int]] = {}
    for position, share in enumerate(shares):
        sizes.append(abs(share.percent))
        by_key.setdefault(share.key, []).append(position)
        points.read(position, share.key, share.time_period, share.percent)
    stated: dict[str, Any] = {"key_count": len(by_key)}
    stated |= points.stated(shares)
    if not any(by_key):
        if shares:
            stated |= {
                "first_share": facts_json(shares[0]),
                "latest_share": facts_json(shares[-1]),
            }
        kept = _largest_positions(sizes, LIST_CAP)
        return _kept(shares, bound, kept) | stated | {"key_share_counts": []}
    ordered = list(by_key)
    largest = [max(0.0, *(sizes[position] for position in by_key[key])) for key in ordered]
    shown = [ordered[i] for i in _largest_positions(largest, LIST_CAP)]
    kept = sorted(position for key in shown for position in _key_window(by_key[key], sizes))
    counts = [{"key": facts_json(key), "count": len(by_key[key])} for key in shown]
    return _kept(shares, bound, kept) | stated | {"key_share_counts": counts}


def _rule_pairs(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    """Each (key, periods) pair one side alone reports as its key, period count, first and
    last period, the first `NAMED_CAP`, each cut first to the periods `bound.source`
    reports when it names a list, and left out when none is left."""
    reported = set(_listed(facts, bound.source[0])) if bound.source else None
    stated: list[dict[str, Any]] = []
    count = 0
    pairs = cast("Sequence[KeyPeriods]", facts[bound.name])
    for key, periods in pairs:
        if reported is not None:
            periods = [period for period in periods if period in reported]
        if not periods:
            continue
        count += 1
        if len(stated) < NAMED_CAP:
            stated.append(
                {
                    "key": facts_json(key),
                    "period_count": len(periods),
                    "first": min(periods),
                    "last": max(periods),
                }
            )
    assert bound.count is not None
    return {bound.name: stated, bound.count: count}


def _rule_unmatched(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    """The periods of `bound.source[0]` that `bound.source[1]` does not report, the first
    `NAMED_CAP` in list order."""
    own, other = bound.source
    reported = set(_listed(facts, other))
    unmatched = [period for period in _listed(facts, own) if period not in reported]
    assert bound.count is not None
    return {bound.name: unmatched[:NAMED_CAP], bound.count: len(unmatched)}


def _rule_object(facts: _Facts, bound: FieldBound, context: _Context) -> dict[str, Any]:
    inner = dict(_fact_fields(facts[bound.name], top=False))
    return {bound.name: _bounded(inner, bound.fields, context)}


def _rule_rank_blocks(facts: _Facts, bound: FieldBound, context: _Context) -> dict[str, Any]:
    """The ranks within `limit` in blocks, one per period under `per_period` and one
    otherwise, of which the first period's and the latest `PERIOD_CAP - 1` are shown
    (`_rank_block`), the ranks the shown blocks show in ranked order, and the counts.

    The ranking's cells are columns (`Ranking`), sorted by period, then partition, then
    rank, so each block is a run of the kept cells and each partition a run of its block;
    the rule reads the runs and builds an `EntityRank` for each rank it shows. When the
    result states `entities_summable`, each shown block and partition states its totals
    (`_RankTotals`)."""
    ranking = cast("Ranking", facts[bound.name])
    kept = ranking.within(cast("int | None", facts["limit"]))
    spans = equal_value_runs(kept.periods) if facts["per_period"] else [(None, 0, len(kept))]
    codes = (
        pa.array(_partition_codes(ranking.entity_keys, context.partition_by), type=pa.int64())
        if context.partition_by
        else None
    )
    totals = (
        _RankTotals.of(
            ranking,
            kept,
            summable=cast("bool", facts[SUMMABLE_MEMBER]),
            per_period=cast("bool", facts["per_period"]),
            codes=codes,
        )
        if SUMMABLE_MEMBER in facts
        else None
    )
    order = sorted(range(len(spans)), key=lambda i: spans[i][0] or "")
    shown_spans = {order[i] for i in period_window(len(order))}
    partitions = codes.take(kept.entities) if codes is not None else None
    blocks: list[dict[str, Any]] = []
    shown: list[int] = []
    for index, (period, start, end) in enumerate(spans):
        if index not in shown_spans:
            continue
        block, block_shown = _rank_block(
            ranking,
            kept,
            partitions,
            period=period,
            start=start,
            end=end,
            totals=totals,
            context=context,
        )
        blocks.append(block)
        shown.extend(block_shown)
    ranks = kept.at(sorted(shown))
    context.named |= {pair for rank in ranks for pair in rank.entity_key}
    assert bound.count is not None
    return {
        bound.name: [facts_json(rank) for rank in ranks],
        bound.count: len(ranking),
        "kept_rank_count": len(kept),
        "rank_blocks": blocks,
        "rank_block_count": len(spans),
    }


def equal_value_runs(column: pa.Array) -> list[tuple[Any, int, int]]:
    """Each run of equal entries of `column`: its value, start and end."""
    if not len(column):
        return []
    encoded = array_kernel("run_end_encode", column)
    assert isinstance(encoded, pa.RunEndEncodedArray)
    ends = cast("list[int]", encoded.run_ends.to_pylist())
    values = encoded.values.to_pylist()
    return list(zip(values, [0, *ends[:-1]], ends, strict=True))


def _partition_codes(entity_keys: Sequence[KeyPairs], within: frozenset[str]) -> list[int]:
    """Each entity's partition, the pairs of its key on a column of `within`, as a code
    that two entities share exactly when they share the partition."""
    codes: dict[KeyPairs, int] = {}
    return [
        codes.setdefault(tuple(pair for pair in key if pair[0] in within), len(codes))
        for key in entity_keys
    ]


def _partition_key(
    ranking: Ranking, kept: Ranking, position: int, within: frozenset[str]
) -> KeyPairs:
    """The partition of the kept cell at `position`."""
    (entity,) = cast("list[int]", kept.entities.slice(position, 1).to_pylist())
    return tuple(pair for pair in ranking.entity_keys[entity] if pair[0] in within)


@dataclass(frozen=True, kw_only=True)
class _RankTotals:
    """A rank's totals, read when its result states `entities_summable`, for each block and
    partition a summary shows: `ranked_total` over every rank, those past `limit` included,
    `kept_total` over the ranks within `limit`, both null when the values do not add up
    (`summable`) or either sum is not a finite number, `negative_count`, the ranks with a
    negative value, and `ranked_count`, the ranks totalled.

    `kept_values` are the values of the ranks within `limit`, and `period_runs` maps each
    block's period to its run of `ranking`. `codes` numbers each
    entity's partition (`_partition_codes`), as the kept ranks' partitions are numbered, and
    is `None` for an unpartitioned rank. A partition's run is read only for the blocks a
    summary shows (`_partition_runs`), and only the shown runs' values are read."""

    summable: bool
    ranking: Ranking
    kept_values: pa.Array
    period_runs: Mapping[str | None, tuple[int, int]]
    codes: pa.Array | None
    _partition_runs_by_period: dict[str | None, dict[int, tuple[int, int]]] = field(
        default_factory=dict
    )

    @classmethod
    def of(
        cls,
        ranking: Ranking,
        kept: Ranking,
        *,
        summable: bool,
        per_period: bool,
        codes: pa.Array | None,
    ) -> _RankTotals:
        periods = equal_value_runs(ranking.periods) if per_period else [(None, 0, len(ranking))]
        return cls(
            summable=summable,
            ranking=ranking,
            kept_values=kept.values,
            period_runs={period: (start, end) for period, start, end in periods},
            codes=codes,
        )

    def stated(
        self, period: str | None, kept: tuple[int, int], *, code: int | None = None
    ) -> dict[str, Any]:
        """The totals of the ranks of `period`'s block, or of its partition `code`, `kept`
        the run of the kept ranks among them, and how many ranks they total."""
        start, end = (
            self.period_runs[period] if code is None else self._partition_runs(period)[code]
        )
        ranked = self.ranking.values.slice(start, end - start)
        ranked_total = kept_total = None
        if self.summable:
            ranked_total = finite_sum(ranked)
            kept_total = finite_sum(self.kept_values.slice(kept[0], kept[1] - kept[0]))
            # The contract states both totals or neither (`check_wire_summary`).
            if ranked_total is None or kept_total is None:
                ranked_total = kept_total = None
        return {
            "ranked_total": ranked_total,
            "kept_total": kept_total,
            "negative_count": cast(
                "pa.BooleanArray", array_kernel("less", ranked, pa.scalar(0.0))
            ).true_count,
            "ranked_count": end - start,
        }

    def _partition_runs(self, period: str | None) -> dict[int, tuple[int, int]]:
        """Each partition's run of `ranking` within `period`'s block, read once per block."""
        if period not in self._partition_runs_by_period:
            assert self.codes is not None
            start, end = self.period_runs[period]
            codes = self.codes.take(self.ranking.entities.slice(start, end - start))
            self._partition_runs_by_period[period] = {
                code: (start + run_start, start + run_end)
                for code, run_start, run_end in equal_value_runs(codes)
            }
        return self._partition_runs_by_period[period]


def finite_sum(values: pa.Array) -> float | None:
    """The correctly rounded sum of `values` (`math.fsum`, as the contract sums them), None
    when it is not a finite number: past the float range, or over a non-finite value."""
    try:
        total = math.fsum(cast("list[float]", values.to_pylist()))
    except (OverflowError, ValueError):
        return None
    return total if math.isfinite(total) else None


def _rank_block(
    ranking: Ranking,
    kept: Ranking,
    partitions: pa.Array | None,
    *,
    period: str | None,
    start: int,
    end: int,
    totals: _RankTotals | None,
    context: _Context,
) -> tuple[dict[str, Any], list[int]]:
    """One rank block's facts as JSON and the positions in `kept` of the ranks it shows:
    the block of kept cells `start` to `end`. Unpartitioned, a block shows its first
    `LIST_CAP` ranks; partitioned, the ranks `preview_counts` shares across its
    partitions, and names the first `LIST_CAP` partitions it omits, whose key pairs join
    `context.named`. With `totals`, the block and each partition it shows state their
    totals."""
    block: dict[str, Any] = {"time_period": period, "count": end - start}
    if totals is not None:
        block |= totals.stated(period, (start, end))
    if partitions is None:
        return block, list(range(start, min(end, start + LIST_CAP)))
    runs = equal_value_runs(partitions.slice(start, end - start))
    counts = preview_counts([run_end - run_start for _, run_start, run_end in runs], LIST_CAP)
    shown: list[int] = []
    shown_partitions: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    omitted_count = 0
    for (code, run_start, run_end), count in zip(runs, counts, strict=True):
        if count:
            shown.extend(range(start + run_start, start + run_start + count))
            key = _partition_key(ranking, kept, start + run_start, context.partition_by)
            partition = {"key": facts_json(key), "count": run_end - run_start}
            if totals is not None:
                partition |= totals.stated(period, (start + run_start, start + run_end), code=code)
            shown_partitions.append(partition)
            continue
        omitted_count += 1
        if len(omitted) < LIST_CAP:
            key = _partition_key(ranking, kept, start + run_start, context.partition_by)
            context.named.update(key)
            omitted.append({"key": facts_json(key), "count": run_end - run_start})
    block |= {
        "partition_count": len(runs),
        "partitions": shown_partitions,
        "omitted_partitions": omitted,
        "omitted_partition_count": omitted_count,
    }
    return block, shown


def _rule_named_parties(facts: _Facts, bound: FieldBound, context: _Context) -> dict[str, Any]:
    """A rank's private parties that its shown ranks and named omitted partitions name."""
    parties = cast("Sequence[tuple[str, str]]", facts[bound.name])
    return {bound.name: [list(party) for party in parties if party in context.named]}


def _rule_stated(facts: _Facts, bound: FieldBound, _: _Context) -> dict[str, Any]:
    """A stated fact with a separate reading. The others are stated by the rule of the
    field they come from (`key_periods`, `rank_blocks`)."""
    reading = _STATED.get((bound.name, bound.source[0]))
    return {} if reading is None else reading(facts)


def _quotient_key_count(facts: _Facts) -> dict[str, Any]:
    return {"key_count": len({quotient.key for quotient in _listed(facts, "period_quotients")})}


def _member_count(facts: _Facts) -> dict[str, Any]:
    members = {cell.key for cell in _listed(facts, "cells")}
    return {"member_count": len(members) + len(_listed(facts, "keys_without_shared_period"))}


def _zero_denominator_cell_count(facts: _Facts) -> dict[str, Any]:
    return {"zero_denominator_cell_count": len(_listed(facts, "zero_denominator_cells"))}


def _zero_denominator_periods(facts: _Facts) -> dict[str, Any]:
    periods = sorted({cell.time_period for cell in _listed(facts, "zero_denominator_cells")})
    return {
        "zero_denominator_periods": periods[:NAMED_CAP],
        "zero_denominator_period_count": len(periods),
    }


_STATED: Mapping[tuple[str, str], Callable[[_Facts], dict[str, Any]]] = {
    ("key_count", "period_quotients"): _quotient_key_count,
    ("member_count", "cells"): _member_count,
    ("zero_denominator_cell_count", "zero_denominator_cells"): _zero_denominator_cell_count,
    ("zero_denominator_periods", "zero_denominator_cells"): _zero_denominator_periods,
}


_RULES: Mapping[str, _Rule] = {
    "whole": _rule_whole,
    "every": _rule_whole,
    "dropped": _rule_dropped,
    "head": _rule_head,
    "largest": rule_largest,
    "period_window": _rule_window,
    "key_periods": _rule_key_periods,
    "rank_blocks": _rule_rank_blocks,
    "pairs": _rule_pairs,
    "unmatched_periods": _rule_unmatched,
    "named_parties": _rule_named_parties,
    "object": _rule_object,
    "stated": _rule_stated,
}
