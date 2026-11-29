"""The `result` of a verb call's summary (`calls.VerbCall.summary`): its engine result as
JSON, every list that grows with the frame bounded.

`summary_result` serialises every field of the engine's result dataclass but its frame,
as `facts_json` does, and cuts each list that grows with rows, groups or members to the
entries a digest shows, stating the length of the whole list beside it. A summary whose
result is bounded carries `LIST_CAP` under `LIST_CAP_STAMP`. The bound is the one the
client contract states for `summary.list_cap`, and analysis-mcp's `summary.reduce_raw`
gives the same result when it reduces the full one:

- a per-row list holds at most `LIST_CAP` entries, those whose magnitude on the verb's
  own measure is largest (`abs` of the value, growth rate, delta, share or quotient,
  and a join key's larger side), ties going to the earlier entry, kept in list order;
- a rank's `entity_ranks` holds the head of each block of `rank_blocks`, one block for
  a ranking overall or one per period, up to `LIST_CAP` ranks in rank order, shared
  across the partitions of `partition_by` one rank depth at a time (`preview_counts`);
- a keyed `share_of`'s `period_shares` holds every share of the `LIST_CAP` keys whose
  largest share is largest, with each key's share count in `key_share_counts`, and an
  un-keyed one states its first and latest share beside the largest;
- a `sum_of`'s `left_out` holds its first `LIST_CAP` entries;
- each list of what a two-sided or paired result leaves out holds its first
  `NAMED_CAP` entries, a `share_of` or `quotient_of`'s one-sided (key, periods) pairs
  each cut first to the periods the other side reports and dropped when none is left;
- a `quotient_of`'s `zero_denominator_cells` is left out, stated by its count and the
  first `NAMED_CAP` of its sorted periods.

Each cut reads only the field it ranks or groups on from the entries it leaves out, and
serialises only those it keeps, so a summary costs the frame one pass over each list and
`LIST_CAP` entries of JSON however long the list is.
"""

from __future__ import annotations

import dataclasses
import heapq
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest

from dfo_analysis_engine.engine.aggregate import AggregateResult
from dfo_analysis_engine.engine.common import FACT_WHEN_SET, NOT_A_FACT
from dfo_analysis_engine.engine.compare import CompareResult
from dfo_analysis_engine.engine.filter import FilterResult
from dfo_analysis_engine.engine.growth import GrowthResult
from dfo_analysis_engine.engine.join import JoinResult, MatchedKeys
from dfo_analysis_engine.engine.paired import PairedResult
from dfo_analysis_engine.engine.quotient_of import QuotientOfResult
from dfo_analysis_engine.engine.rank import Ranking, RankResult
from dfo_analysis_engine.engine.share_of import ShareOfResult
from dfo_analysis_engine.engine.sum_of import SumOfResult
from dfo_analysis_engine.engine.two_sided import KeyPairs, KeyPeriods

# The most entries of one per-row list a bounded summary holds.
LIST_CAP = 20

# The most entries of a list of what a two-sided or paired result leaves out a bounded
# summary holds.
NAMED_CAP = 5

# The summary member that states a bounded result's `LIST_CAP`.
LIST_CAP_STAMP = "list_cap"


def facts_json(value: object, *, top: bool = False) -> object:
    """`value`, an engine result or a part of one, as JSON. A frame is left out
    of the top-level result; a unit is its pin form; join's matched keys are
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
    """The fields of the dataclass `value` its JSON states, in field order."""
    assert dataclasses.is_dataclass(value)
    fields: list[tuple[str, object]] = []
    for item in dataclasses.fields(value):
        held = getattr(value, item.name)
        if top and isinstance(held, Frame):
            continue
        if item.metadata.get(NOT_A_FACT) or (item.metadata.get(FACT_WHEN_SET) and not held):
            continue
        fields.append((item.name, held))
    return fields


@dataclass(frozen=True, kw_only=True)
class _Cut:
    """How a bounded summary cuts one result: the JSON of each list it bounds (`lists`),
    the lists it leaves out (`dropped`), and the counts and other facts it states."""

    lists: Mapping[str, list[object]] = field(default_factory=dict)
    dropped: tuple[str, ...] = ()
    stated: Mapping[str, object] = field(default_factory=dict)


def _merged(*cuts: _Cut) -> _Cut:
    return _Cut(
        lists={name: listed for cut in cuts for name, listed in cut.lists.items()},
        dropped=tuple(name for cut in cuts for name in cut.dropped),
        stated={name: value for cut in cuts for name, value in cut.stated.items()},
    )


def summary_result(result: object, *, partition_by: Sequence[str] = ()) -> dict[str, Any]:
    """`result`, an engine result, as a bounded summary states it (see the module
    docstring). `partition_by` is the call's, which a rank's blocks are cut by."""
    if isinstance(result, RankResult):
        cut = _rank_cut(result, within=frozenset(partition_by))
    else:
        cut = _CUTS[type(result)](result)
    bounded: dict[str, Any] = {}
    for name, value in _fact_fields(result, top=True):
        if name in cut.dropped:
            continue
        bounded[name] = cut.lists[name] if name in cut.lists else facts_json(value)
    return bounded | dict(cut.stated)


def _positions_of_largest(count: int, size: Callable[[int], float]) -> list[int]:
    """The positions of the `LIST_CAP` of `count` entries of largest `size`, ties going
    to the earlier, in order; every position when `count` is at most `LIST_CAP`.
    `heapq.nlargest` holds `LIST_CAP` positions, and breaks ties as a stable descending
    sort does."""
    if count <= LIST_CAP:
        return list(range(count))
    return sorted(heapq.nlargest(LIST_CAP, range(count), key=size))


def _largest_cut(entries: Sequence[Any], name: str, count: str, measure: str) -> _Cut:
    """`entries`, the list `name`, cut to the `LIST_CAP` of largest `abs` of `measure`."""
    kept = _positions_of_largest(len(entries), lambda i: abs(getattr(entries[i], measure)))
    return _Cut(lists={name: [facts_json(entries[i]) for i in kept]}, stated={count: len(entries)})


def _head(entries: Sequence[object], name: str, count: str, cap: int) -> _Cut:
    """`entries`, the list `name`, cut to its first `cap`."""
    return _Cut(
        lists={name: [facts_json(entry) for entry in entries[:cap]]},
        stated={count: len(entries)},
    )


def _aggregate_cut(result: AggregateResult) -> _Cut:
    return _largest_cut(result.group_summaries, "group_summaries", "group_summary_count", "value")


def _growth_cut(result: GrowthResult) -> _Cut:
    return _largest_cut(
        result.entity_growths, "entity_growths", "entity_growth_count", "growth_rate"
    )


def _compare_cut(result: CompareResult) -> _Cut:
    return _largest_cut(
        result.period_comparisons, "period_comparisons", "period_comparison_count", "delta"
    )


def _sum_of_cut(result: SumOfResult) -> _Cut:
    return _merged(
        _largest_cut(result.period_sums, "period_sums", "period_sum_count", "value"),
        _head(result.left_out, "left_out", "left_out_count", LIST_CAP),
    )


def _filter_cut(result: FilterResult) -> _Cut:
    return _largest_cut(
        result.kept_row_summaries, "kept_row_summaries", "kept_row_summary_count", "value"
    )


def _join_cut(result: JoinResult) -> _Cut:
    """The `LIST_CAP` matched keys whose larger side is largest in magnitude, read off
    the Arrow arrays, so only the keys kept become rows."""
    matched = result.matched_keys
    count = len(matched)
    if count <= LIST_CAP:
        kept = list(range(count))
    else:
        larger = array_kernel(
            "max_element_wise",
            array_kernel("abs", matched.left_values),
            array_kernel("abs", matched.right_values),
        )
        # A stable sort, so the earlier of two equal sizes comes first.
        order = array_kernel(
            "sort_indices", pa.table({"size": larger}), sort_keys=[("size", "descending")]
        )
        kept = sorted(cast("list[int]", order.slice(0, LIST_CAP).to_pylist()))
    return _Cut(
        lists={"matched_keys": [facts_json(row) for row in matched.rows(kept)]},
        stated={"matched_key_count": count},
    )


def _one_sided_cut(
    pairs: Sequence[KeyPeriods], name: str, count: str, reported: Sequence[str]
) -> _Cut:
    """`pairs`, the list `name` of (key, periods) one side alone reports under a key,
    each cut to the periods the other side `reported` under some key, those left with
    none dropped, then to the first `NAMED_CAP`."""
    other = set(reported)
    kept: list[tuple[KeyPairs, list[str]]] = []
    for key, periods in pairs:
        shown = [period for period in periods if period in other]
        if shown:
            kept.append((key, shown))
    return _Cut(
        lists={name: [[facts_json(key), shown] for key, shown in kept[:NAMED_CAP]]},
        stated={count: len(kept)},
    )


def _two_sided_cut(result: ShareOfResult | QuotientOfResult, keys: Sequence[KeyPairs]) -> _Cut:
    """The lists of what `share_of` and `quotient_of` leave out, and the key count of
    `keys`, those of the result's shares or quotients."""
    return _merged(
        _head(result.unmatched_keys, "unmatched_keys", "unmatched_key_count", NAMED_CAP),
        _head(
            result.keys_without_shared_period,
            "keys_without_shared_period",
            "key_without_shared_period_count",
            NAMED_CAP,
        ),
        _one_sided_cut(
            result.numerator_only_periods,
            "numerator_only_periods",
            "numerator_only_key_count",
            result.denominator_periods,
        ),
        _one_sided_cut(
            result.denominator_only_periods,
            "denominator_only_periods",
            "denominator_only_key_count",
            result.numerator_periods,
        ),
        _Cut(stated={"key_count": len(set(keys))}),
    )


def _share_of_cut(result: ShareOfResult) -> _Cut:
    """Keyed, every share of the `LIST_CAP` keys whose largest share is largest, each
    key's share count beside them; un-keyed, the `LIST_CAP` largest shares, with the
    first and the latest share."""
    shares = result.period_shares
    keys = [share.key for share in shares]
    two_sided = _two_sided_cut(result, keys)
    if any(keys):
        largest: dict[KeyPairs, float] = {}
        for share in shares:
            largest[share.key] = max(largest.get(share.key, 0.0), abs(share.percent))
        ordered = list(largest)
        shown = {
            ordered[i] for i in _positions_of_largest(len(ordered), lambda i: largest[ordered[i]])
        }
        counts: dict[KeyPairs, int] = {}
        for key in keys:
            if key in shown:
                counts[key] = counts.get(key, 0) + 1
        return _merged(
            two_sided,
            _Cut(
                lists={
                    "period_shares": [facts_json(share) for share in shares if share.key in shown]
                },
                stated={
                    "period_share_count": len(shares),
                    "key_share_counts": [
                        {"key": facts_json(key), "count": n} for key, n in counts.items()
                    ],
                },
            ),
        )
    ends = (
        {"first_share": facts_json(shares[0]), "latest_share": facts_json(shares[-1])}
        if shares
        else {}
    )
    return _merged(
        two_sided,
        _Cut(stated={"key_share_counts": []}),
        _largest_cut(shares, "period_shares", "period_share_count", "percent"),
        _Cut(stated=ends),
    )


def _quotient_of_cut(result: QuotientOfResult) -> _Cut:
    """The `LIST_CAP` largest quotients over every (key, period), and the
    zero-denominator cells as their count and the first `NAMED_CAP` of their sorted
    periods."""
    quotients = result.period_quotients
    cells = result.zero_denominator_cells
    periods = sorted({cell.time_period for cell in cells})
    return _merged(
        _two_sided_cut(result, [quotient.key for quotient in quotients]),
        _largest_cut(quotients, "period_quotients", "period_quotient_count", "quotient"),
        _head(
            result.keys_with_zero_denominator,
            "keys_with_zero_denominator",
            "key_with_zero_denominator_count",
            NAMED_CAP,
        ),
        _Cut(
            dropped=("zero_denominator_cells",),
            stated={
                "zero_denominator_cell_count": len(cells),
                "zero_denominator_periods": periods[:NAMED_CAP],
                "zero_denominator_period_count": len(periods),
            },
        ),
    )


def _paired_cut(result: PairedResult) -> _Cut:
    """The `LIST_CAP` largest cells by magnitude, the first `NAMED_CAP` of each list of
    what the pairing leaves out, and `member_count`: the members the cells name and
    those sharing no period."""
    members = {cell.key for cell in result.cells}
    return _merged(
        _largest_cut(result.cells, "cells", "cell_count", "value"),
        _head(
            result.left_unmatched_keys, "left_unmatched_keys", "left_unmatched_key_count", NAMED_CAP
        ),
        _head(
            result.right_unmatched_keys,
            "right_unmatched_keys",
            "right_unmatched_key_count",
            NAMED_CAP,
        ),
        _head(
            result.keys_without_shared_period,
            "keys_without_shared_period",
            "key_without_shared_period_count",
            NAMED_CAP,
        ),
        _head(result.left_only_periods, "left_only_periods", "left_only_key_count", NAMED_CAP),
        _head(result.right_only_periods, "right_only_periods", "right_only_key_count", NAMED_CAP),
        _Cut(stated={"member_count": len(members) + len(result.keys_without_shared_period)}),
    )


def preview_counts(sizes: Sequence[int], cap: int) -> list[int]:
    """How many of each partition's `sizes` entries a preview of `cap` shows: each
    partition's first entry in order while the cap allows, then each one's next, and so
    on, so every rank depth is shown across partitions before the next."""
    counts = [0] * len(sizes)
    left = cap
    while left:
        grown = False
        for index, size in enumerate(sizes):
            if left and counts[index] < size:
                counts[index] += 1
                left -= 1
                grown = True
        if not grown:
            break
    return counts


def _rank_cut(result: RankResult, *, within: frozenset[str]) -> _Cut:
    """The ranks within `limit` in blocks, one per period when ranked per period and one
    otherwise (`_rank_block`), the ranks the blocks show in ranked order, and the
    private parties among the pairs they name.

    The ranking's cells are columns (`Ranking`), sorted by period, then partition, then
    rank, so each block is a run of the kept cells and each partition a run of its
    block; the cut reads the runs and builds an `EntityRank` for each rank it shows."""
    ranking = result.entity_ranks
    kept = ranking.within(result.limit)
    # Ranked overall, one block holds every rank within the limit, if none.
    spans = _runs(kept.periods) if result.per_period else [(None, 0, len(kept))]
    partitions = (
        None
        if not within
        else pa.array(_partition_codes(ranking.entity_keys, within), type=pa.int64()).take(
            kept.entities
        )
    )
    blocks: list[dict[str, Any]] = []
    shown: list[int] = []
    named: set[tuple[str, str]] = set()
    for period, start, end in spans:
        block, block_shown, omitted = _rank_block(
            ranking, kept, partitions, period=period, start=start, end=end, within=within
        )
        blocks.append(block)
        shown.extend(block_shown)
        named |= omitted
    ranks = kept.at(sorted(shown))
    named |= {pair for rank in ranks for pair in rank.entity_key}
    return _Cut(
        lists={
            "entity_ranks": [facts_json(rank) for rank in ranks],
            "private_parties": [
                facts_json(party) for party in result.private_parties if party in named
            ],
        },
        stated={
            "entity_rank_count": len(ranking),
            "kept_rank_count": len(kept),
            "rank_blocks": blocks,
        },
    )


def _runs(column: pa.Array) -> list[tuple[Any, int, int]]:
    """Each run of equal entries of `column`: its value, start and end."""
    if not len(column):
        return []
    encoded = array_kernel("run_end_encode", column)
    assert isinstance(encoded, pa.RunEndEncodedArray)
    ends = cast("list[int]", encoded.run_ends.to_pylist())  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    values = encoded.values.to_pylist()  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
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


def _rank_block(
    ranking: Ranking,
    kept: Ranking,
    partitions: pa.Array | None,
    *,
    period: str | None,
    start: int,
    end: int,
    within: frozenset[str],
) -> tuple[dict[str, Any], list[int], set[tuple[str, str]]]:
    """One rank block's facts as JSON, the positions in `kept` of the ranks it shows, and
    the key pairs its omitted partitions name: the block of kept cells `start` to `end`.
    Unpartitioned, a block shows its first `LIST_CAP` ranks; partitioned, the ranks
    `preview_counts` shares across partitions, and names the first `LIST_CAP`
    partitions it omits."""
    block: dict[str, Any] = {"time_period": period, "count": end - start}
    if partitions is None:
        return block, list(range(start, min(end, start + LIST_CAP))), set()
    runs = _runs(partitions.slice(start, end - start))
    # A preview of `LIST_CAP` shows a rank of each of the first `LIST_CAP` partitions
    # before a second rank of any, so the partitions past them are omitted and only the
    # first `LIST_CAP` partitions' sizes decide how many ranks each shows.
    showing = runs[:LIST_CAP]
    counts = preview_counts([run_end - run_start for _, run_start, run_end in showing], LIST_CAP)
    shown: list[int] = []
    shown_partitions: list[dict[str, Any]] = []
    for (_, run_start, run_end), count in zip(showing, counts, strict=True):
        shown.extend(range(start + run_start, start + run_start + count))
        key = _partition_key(ranking, kept, start + run_start, within)
        shown_partitions.append({"key": facts_json(key), "count": run_end - run_start})
    omitted: list[dict[str, Any]] = []
    named: set[tuple[str, str]] = set()
    for _, run_start, run_end in runs[LIST_CAP : 2 * LIST_CAP]:
        key = _partition_key(ranking, kept, start + run_start, within)
        named.update(key)
        omitted.append({"key": facts_json(key), "count": run_end - run_start})
    block |= {
        "partition_count": len(runs),
        "partitions": shown_partitions,
        "omitted_partitions": omitted,
        "omitted_partition_count": len(runs) - len(showing),
    }
    return block, shown, named


_CUTS: Mapping[type, Callable[[Any], _Cut]] = {
    AggregateResult: _aggregate_cut,
    GrowthResult: _growth_cut,
    CompareResult: _compare_cut,
    SumOfResult: _sum_of_cut,
    ShareOfResult: _share_of_cut,
    QuotientOfResult: _quotient_of_cut,
    JoinResult: _join_cut,
    FilterResult: _filter_cut,
    PairedResult: _paired_cut,
}
