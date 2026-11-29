"""analysis-mcp's reduction of a full verb summary to its bounded shape, the oracle the
engine's bounded summaries (`dfo_analysis_engine.summary`) are checked against.

The cuts below are `analysis_mcp.summary` of DevelopmentFinanceObservatory/ai at
f9b151e7, copied from `LIST_CAP` to `preview_counts` and from `_MalformedError`
to `_applied` and formatted to this repository's line length. `reduce_raw` is that module's, reading a rank's `partition_by` from the
summary's parameters where analysis-mcp reads them through its parameters model, and
raising `MalformedSummaryError` where it raises a pydantic `ValidationError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

type KeyPairs = tuple[tuple[str, str], ...]


class MalformedSummaryError(Exception):
    """A summary the reduction refuses, at `loc`."""

    def __init__(self, loc: tuple[str | int, ...], message: str) -> None:
        self.loc = loc
        super().__init__(f"{loc}: {message}")


# The most entries of one list a digest shows.
LIST_CAP = 20

# The most entries of a list of what a two-sided result leaves out a digest names.
NAMED_CAP = 5

# The stamp a reduced summary carries: the `LIST_CAP` its lists were cut to.
LIST_CAP_STAMP = "list_cap"


def capped[T](items: Sequence[T], *, magnitude: Callable[[T], float]) -> Sequence[T]:
    """Up to `LIST_CAP` entries of `items`, chosen by descending
    `abs(magnitude(entry))` rather than by position -- for a renderer whose
    order is not the caller's stated criterion, the largest-magnitude
    entries are the most likely to be what a model needs from a truncated
    digest. Ties go to the earlier entry.

    Kept entries are returned in `items`' own original order, not sorted by
    magnitude, so the shown block still reads in the order its verb
    promises.
    """
    if len(items) <= LIST_CAP:
        return items
    return [items[i] for i in _largest([abs(magnitude(item)) for item in items])]


def _largest(sizes: Sequence[float]) -> list[int]:
    """The positions of the `LIST_CAP` largest `sizes`, ties to the earlier, in order.
    `heapq.nlargest` keeps only the `LIST_CAP` it holds, and breaks ties as a stable
    descending sort does."""
    return sorted(heapq.nlargest(LIST_CAP, range(len(sizes)), key=sizes.__getitem__))


def preview_counts(sizes: Sequence[int], cap: int) -> list[int]:
    """How many of each partition's `sizes` entries a preview of `cap` lines shows:
    each partition's first entry in order while the cap allows, then each one's
    next, and so on, so every rank depth is shown across partitions before the
    next."""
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


class _MalformedError(Exception):
    """A full result whose reduction cannot read the value at `loc`."""

    def __init__(self, loc: tuple[str | int, ...], message: str, value: object) -> None:
        self.loc = loc
        self.message = message
        self.value = value
        super().__init__(message)


def _listed(result: Mapping[str, Any], name: str) -> Sequence[Any] | None:
    """`result`'s list `name`, `None` when absent."""
    if name not in result:
        return None
    value = result[name]
    if not isinstance(value, list | tuple):
        raise _MalformedError((name,), "a list of a result is a JSON array", value)
    return value


def _entry(listed: Sequence[Any], name: str, position: int) -> Mapping[str, Any]:
    entry = listed[position]
    if not isinstance(entry, Mapping):
        raise _MalformedError((name, position), "an entry of a result's list is an object", entry)
    return entry


_NUMBER = (int, float)


def _values(
    listed: Sequence[Any], name: str, field_name: str, kinds: tuple[type, ...]
) -> list[Any]:
    """The `field_name` of every entry of `name`, each of exactly a type of `kinds`, so
    a JSON boolean is no number. Read in one pass, and again entry by entry only to
    place a malformed one."""
    try:
        values = [entry[field_name] for entry in listed]
    except (KeyError, TypeError, IndexError):
        values = None
    if values is not None and all(type(value) in kinds for value in values):
        return values
    for position in range(len(listed)):
        value = _entry(listed, name, position).get(field_name)
        if type(value) not in kinds:
            kind = " or ".join(kind.__name__ for kind in kinds)
            raise _MalformedError(
                (name, position, field_name), f"the value is a JSON {kind}", value
            )
    raise _MalformedError((name,), "an entry of a result's list is an object", listed)


def _integer(value: object, loc: tuple[str | int, ...]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _MalformedError(loc, "the value is an integer", value)
    return value


def _text(value: object, loc: tuple[str | int, ...]) -> str:
    if not isinstance(value, str):
        raise _MalformedError(loc, "the value is a string", value)
    return value


def _pair(value: object, loc: tuple[str | int, ...]) -> tuple[str, str]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise _MalformedError(loc, "a key pair is a [column, value] array", value)
    return _text(value[0], loc), _text(value[1], loc)


def _key(value: object, loc: tuple[str | int, ...]) -> KeyPairs:
    if not isinstance(value, list | tuple):
        raise _MalformedError(loc, "a key is an array of [column, value] pairs", value)
    return tuple(_pair(pair, loc) for pair in value)


def _entry_key(listed: Sequence[Any], name: str, position: int, field_name: str) -> KeyPairs:
    """The key `field_name` of `name`'s entry at `position`, `()` when absent."""
    return _key(_entry(listed, name, position).get(field_name, ()), (name, position, field_name))


def _periods(result: Mapping[str, Any], name: str) -> list[str]:
    return [_text(period, (name, i)) for i, period in enumerate(_listed(result, name) or ())]


@dataclass(frozen=True, kw_only=True)
class _Cut:
    """How a reduction cuts one full result.

    `kept` holds the positions kept of each list, in list order. `pairs` holds,
    for each one-sided pairs list, the position of each pair kept and the periods
    kept of it. `picked` names, for a field holding one entry of a list, the list
    and the position. `dropped` are the lists emptied, and `stated` the counts and
    other facts the reduction states, as JSON."""

    kept: Mapping[str, Sequence[int]] = field(default_factory=dict)
    pairs: Mapping[str, Sequence[tuple[int, Sequence[str]]]] = field(default_factory=dict)
    picked: Mapping[str, tuple[str, int]] = field(default_factory=dict)
    dropped: tuple[str, ...] = ()
    stated: Mapping[str, Any] = field(default_factory=dict)


def _merged(*cuts: _Cut) -> _Cut:
    return _Cut(
        kept={name: kept for cut in cuts for name, kept in cut.kept.items()},
        pairs={name: pairs for cut in cuts for name, pairs in cut.pairs.items()},
        picked={name: picked for cut in cuts for name, picked in cut.picked.items()},
        dropped=tuple(name for cut in cuts for name in cut.dropped),
        stated={name: value for cut in cuts for name, value in cut.stated.items()},
    )


def _head(result: Mapping[str, Any], name: str, count: str, cap: int) -> _Cut:
    listed = _listed(result, name) or ()
    return _Cut(kept={name: range(min(cap, len(listed)))}, stated={count: len(listed)})


def _magnitude_cut(
    result: Mapping[str, Any],
    name: str,
    count: str,
    sizes: Callable[[Sequence[Any]], Sequence[float]],
) -> _Cut:
    """`name` cut to the `LIST_CAP` entries of largest `sizes` (`capped`), which are
    read only of a list longer than the cap."""
    listed = _listed(result, name) or ()
    kept = range(len(listed)) if len(listed) <= LIST_CAP else _largest(sizes(listed))
    return _Cut(kept={name: kept}, stated={count: len(listed)})


def _field_cut(result: Mapping[str, Any], name: str, count: str, field_name: str) -> _Cut:
    """`name` cut by the magnitude of each entry's `field_name`."""
    return _magnitude_cut(
        result,
        name,
        count,
        lambda listed: [abs(value) for value in _values(listed, name, field_name, _NUMBER)],
    )


def _aggregate_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "group_summaries", "group_summary_count", "value")


def _growth_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "entity_growths", "entity_growth_count", "growth_rate")


def _compare_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "period_comparisons", "period_comparison_count", "delta")


def _sum_of_cut(result: Mapping[str, Any]) -> _Cut:
    return _merged(
        _field_cut(result, "period_sums", "period_sum_count", "value"),
        _head(result, "left_out", "left_out_count", LIST_CAP),
    )


def _join_cut(result: Mapping[str, Any]) -> _Cut:
    name = "matched_keys"

    def larger_side(listed: Sequence[Any]) -> list[float]:
        lefts = _values(listed, name, "left_value", _NUMBER)
        rights = _values(listed, name, "right_value", _NUMBER)
        return [max(abs(left), abs(right)) for left, right in zip(lefts, rights, strict=True)]

    return _magnitude_cut(result, name, "matched_key_count", larger_side)


def _filter_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "kept_row_summaries", "kept_row_summary_count", "value")


def _one_sided_cut(result: Mapping[str, Any], name: str, count: str, reported: str) -> _Cut:
    """The pairs of `name`, each (key, periods) one side alone reports under a key,
    cut to the periods the other side `reported` under some key, those left with none
    dropped, then to the first `NAMED_CAP`."""
    other = set(_periods(result, reported))
    kept: list[tuple[int, list[str]]] = []
    for position, pair in enumerate(_listed(result, name) or ()):
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            raise _MalformedError(
                (name, position), "a one-sided pair is a [key, periods] array", pair
            )
        periods = pair[1] if isinstance(pair[1], list | tuple) else None
        if periods is None:
            raise _MalformedError(
                (name, position, 1), "a one-sided pair's periods are an array", pair
            )
        shown = [p for i, p in enumerate(periods) if _text(p, (name, position, 1, i)) in other]
        if shown:
            kept.append((position, shown))
    return _Cut(pairs={name: kept[:NAMED_CAP]}, stated={count: len(kept)})


def _two_sided_cut(result: Mapping[str, Any], keys: Sequence[KeyPairs]) -> _Cut:
    """The lists of what `share_of` and `quotient_of` leave out, and the key count of
    `keys`, those of the result's shares or quotients."""
    return _merged(
        _head(result, "unmatched_keys", "unmatched_key_count", NAMED_CAP),
        _head(result, "keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
        _one_sided_cut(
            result, "numerator_only_periods", "numerator_only_key_count", "denominator_periods"
        ),
        _one_sided_cut(
            result, "denominator_only_periods", "denominator_only_key_count", "numerator_periods"
        ),
        _Cut(stated={"key_count": len(set(keys))}),
    )


def _share_of_cut(result: Mapping[str, Any]) -> _Cut:
    """Keyed, the shares of the `LIST_CAP` keys whose largest share is largest, every
    period of each; un-keyed, the `LIST_CAP` largest shares, with the first and the
    latest share beside them."""
    name = "period_shares"
    shares = _listed(result, name) or ()
    keys = [_entry_key(shares, name, position, "key") for position in range(len(shares))]
    two_sided = _two_sided_cut(result, keys)
    counted = _Cut(stated={"period_share_count": len(shares)})
    if any(keys):
        largest: dict[KeyPairs, float] = {}
        for key, percent in zip(keys, _values(shares, name, "percent", _NUMBER), strict=True):
            largest[key] = max(largest.get(key, 0.0), abs(percent))
        shown = set(capped(list(largest), magnitude=largest.__getitem__))
        kept = [position for position, key in enumerate(keys) if key in shown]
        counts: dict[KeyPairs, int] = {}
        for key in keys:
            if key in shown:
                counts[key] = counts.get(key, 0) + 1
        key_share_counts = [{"key": _key_json(key), "count": n} for key, n in counts.items()]
        stated = _Cut(kept={name: kept}, stated={"key_share_counts": key_share_counts})
        return _merged(two_sided, counted, stated)
    picked = {"first_share": (name, 0), "latest_share": (name, len(shares) - 1)} if shares else {}
    return _merged(
        two_sided,
        counted,
        _Cut(stated={"key_share_counts": []}),
        _field_cut(result, name, "period_share_count", "percent"),
        _Cut(picked=picked),
    )


def _quotient_of_cut(result: Mapping[str, Any]) -> _Cut:
    """The `LIST_CAP` largest quotients over every (key, period), and the zero-denominator
    cells as their count and the first `NAMED_CAP` of their sorted periods."""
    name = "period_quotients"
    quotients = _listed(result, name) or ()
    keys = [_entry_key(quotients, name, position, "key") for position in range(len(quotients))]
    cells = _listed(result, "zero_denominator_cells") or ()
    periods = sorted(
        {
            _text(
                _entry(cells, "zero_denominator_cells", position).get("time_period"),
                ("zero_denominator_cells", position, "time_period"),
            )
            for position in range(len(cells))
        }
    )
    return _merged(
        _two_sided_cut(result, keys),
        _field_cut(result, name, "period_quotient_count", "quotient"),
        _head(result, "keys_with_zero_denominator", "key_with_zero_denominator_count", NAMED_CAP),
        _Cut(
            dropped=("zero_denominator_cells",),
            stated={
                "zero_denominator_cell_count": len(cells),
                "zero_denominator_periods": periods[:NAMED_CAP],
                "zero_denominator_period_count": len(periods),
            },
        ),
    )


def _paired_cut(result: Mapping[str, Any]) -> _Cut:
    """The `LIST_CAP` largest cells by magnitude, the first `NAMED_CAP` of each list of
    what the pairing leaves out, and `member_count`: the members the cells name and
    those sharing no period. Every cell's key is read, to count the members."""
    name = "cells"
    cells = _listed(result, name) or ()
    for position in range(len(cells)):
        if "key" not in _entry(cells, name, position):
            raise _MalformedError((name, position, "key"), "a paired cell states its key", None)
    keys = {_entry_key(cells, name, position, "key") for position in range(len(cells))}
    unshared = _listed(result, "keys_without_shared_period") or ()
    return _merged(
        _field_cut(result, name, "cell_count", "value"),
        _head(result, "left_unmatched_keys", "left_unmatched_key_count", NAMED_CAP),
        _head(result, "right_unmatched_keys", "right_unmatched_key_count", NAMED_CAP),
        _head(result, "keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
        _head(result, "left_only_periods", "left_only_key_count", NAMED_CAP),
        _head(result, "right_only_periods", "right_only_key_count", NAMED_CAP),
        _Cut(stated={"member_count": len(keys) + len(unshared)}),
    )


def _key_json(key: KeyPairs) -> list[list[str]]:
    return [list(pair) for pair in key]


def _rank_block(
    keys: Mapping[int, KeyPairs],
    positions: Sequence[int],
    *,
    period: str | None,
    within: frozenset[str],
) -> tuple[dict[str, Any], list[int], set[tuple[str, str]]]:
    """One rank block's facts as JSON, the positions of the entries it shows, and the
    key pairs its omitted partitions name. Unpartitioned, a block shows its first
    `LIST_CAP` entries; partitioned, the entries `preview_counts` shares across
    partitions, and names the first `LIST_CAP` partitions it omits."""
    block: dict[str, Any] = {"time_period": period, "count": len(positions)}
    if not within:
        return block, list(positions[:LIST_CAP]), set()
    groups: dict[KeyPairs, list[int]] = {}
    for position in positions:
        key = tuple(pair for pair in keys[position] if pair[0] in within)
        groups.setdefault(key, []).append(position)
    counts = preview_counts([len(group) for group in groups.values()], LIST_CAP)
    shown: list[int] = []
    partitions: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    named: set[tuple[str, str]] = set()
    for (key, group), count in zip(groups.items(), counts, strict=True):
        if count:
            shown.extend(group[:count])
            partitions.append({"key": _key_json(key), "count": len(group)})
        else:
            if len(omitted) < LIST_CAP:
                named.update(key)
            omitted.append({"key": _key_json(key), "count": len(group)})
    block |= {
        "partition_count": len(groups),
        "partitions": partitions,
        "omitted_partitions": omitted[:LIST_CAP],
        "omitted_partition_count": len(omitted),
    }
    return block, shown, named


def _rank_cut(result: Mapping[str, Any], *, partition_by: Sequence[str]) -> _Cut:
    """The ranks within `limit`, one block per period when ranked per period and one
    block otherwise (`_rank_block`), the entries the blocks show kept in list order,
    and the private parties among the pairs they name."""
    name = "entity_ranks"
    ranks = _listed(result, name) or ()
    per_period = result.get("per_period")
    if not isinstance(per_period, bool):
        raise _MalformedError(("per_period",), "per_period is a boolean", per_period)
    limit = result.get("limit")
    if limit is not None:
        limit = _integer(limit, ("limit",))
    if limit is None:
        kept = list(range(len(ranks)))
    else:
        numbers = _values(ranks, name, "rank", (int,))
        kept = [position for position, rank in enumerate(numbers) if rank <= limit]
    # Ranked overall, one block holds every rank within the limit, if none.
    by_period: dict[str | None, list[int]] = {} if per_period else {None: []}
    for position in kept:
        period = (
            _text(_entry(ranks, name, position).get("time_period"), (name, position, "time_period"))
            if per_period
            else None
        )
        by_period.setdefault(period, []).append(position)
    within = frozenset(partition_by)
    keys: dict[int, KeyPairs] = (
        {position: _entry_key(ranks, name, position, "entity_key") for position in kept}
        if within
        else {}
    )
    blocks: list[dict[str, Any]] = []
    shown: set[int] = set()
    named: set[tuple[str, str]] = set()
    for period, positions in by_period.items():
        block, block_shown, omitted = _rank_block(keys, positions, period=period, within=within)
        blocks.append(block)
        shown.update(block_shown)
        named |= omitted
    named |= {
        pair for position in shown for pair in _entry_key(ranks, name, position, "entity_key")
    }
    private = _listed(result, "private_parties") or ()
    return _Cut(
        kept={
            name: sorted(shown),
            "private_parties": [
                position
                for position, party in enumerate(private)
                if _pair(party, ("private_parties", position)) in named
            ],
        },
        stated={
            "entity_rank_count": len(ranks),
            "kept_rank_count": len(kept),
            "rank_blocks": blocks,
        },
    )


# The kind of a `compare` or `sum_of` call whose parameters set `on`: its result is
# `PairedFacts`, cut and checked under this kind in place of its verb.
PAIRED = "paired"
_PAIRED_VERBS = frozenset({"compare", "sum_of"})


def _kind(summary: Mapping[str, Any]) -> str:
    """The facts `summary`'s result is read as: `PAIRED` for a `compare` or `sum_of`
    whose parameters set `on`, else its verb."""
    verb = str(summary.get("verb"))
    parameters = summary.get("parameters")
    if verb in _PAIRED_VERBS and isinstance(parameters, Mapping) and parameters.get("on"):
        return PAIRED
    return verb


_CUTS: Mapping[str, Callable[[Mapping[str, Any]], _Cut]] = {
    "aggregate": _aggregate_cut,
    "growth": _growth_cut,
    "compare": _compare_cut,
    "sum_of": _sum_of_cut,
    "share_of": _share_of_cut,
    "quotient_of": _quotient_of_cut,
    "join": _join_cut,
    "filter": _filter_cut,
    PAIRED: _paired_cut,
}

# The fields only a bounded result states, by verb: a full result stating one is
# malformed.
_TWO_SIDED_STATED = (
    "unmatched_key_count",
    "key_without_shared_period_count",
    "numerator_only_key_count",
    "denominator_only_key_count",
    "key_count",
)
_BOUNDED_ONLY: Mapping[str, tuple[str, ...]] = {
    "aggregate": ("group_summary_count",),
    "growth": ("entity_growth_count",),
    "compare": ("period_comparison_count",),
    "sum_of": ("period_sum_count", "left_out_count"),
    "share_of": (
        *_TWO_SIDED_STATED,
        "period_share_count",
        "key_share_counts",
        "first_share",
        "latest_share",
    ),
    "quotient_of": (
        *_TWO_SIDED_STATED,
        "period_quotient_count",
        "key_with_zero_denominator_count",
        "zero_denominator_cell_count",
        "zero_denominator_periods",
        "zero_denominator_period_count",
    ),
    "join": ("matched_key_count",),
    "filter": ("kept_row_summary_count",),
    "rank": ("entity_rank_count", "kept_rank_count", "rank_blocks"),
    PAIRED: (
        "cell_count",
        "member_count",
        "left_unmatched_key_count",
        "right_unmatched_key_count",
        "key_without_shared_period_count",
        "left_only_key_count",
        "right_only_key_count",
    ),
}


def _applied(result: Mapping[str, Any], cut: _Cut) -> dict[str, Any]:
    """`result` cut by `cut`, each entry kept as stated. A list `result` does not hold
    stays absent."""
    reduced = {name: value for name, value in result.items() if name not in cut.dropped}
    for name, kept in cut.kept.items():
        if name in result:
            reduced[name] = [result[name][position] for position in kept]
    for name, pairs in cut.pairs.items():
        if name in result:
            listed = result[name]
            reduced[name] = [[listed[position][0], list(shown)] for position, shown in pairs]
    for name, (listed, position) in cut.picked.items():
        reduced[name] = result[listed][position]
    return reduced | dict(cut.stated)


def reduce_raw(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    """`summary`, a verb call's summary as JSON, in the bounded shape: a stamped summary
    as sent, and a full one with each list of its result a digest caps cut to the entries
    it shows, its count the length of the whole list, stamped with `LIST_CAP` under
    `LIST_CAP_STAMP`."""
    kind = _kind(summary)
    if summary.get(LIST_CAP_STAMP) is not None or kind not in _BOUNDED_ONLY:
        return summary
    result = summary.get("result")
    if not isinstance(result, Mapping):
        return summary
    if stated := [name for name in _BOUNDED_ONLY[kind] if name in result]:
        raise MalformedSummaryError(("result", stated[0]), "a full result states a count")
    parameters = summary.get("parameters") or {}
    partition_by = tuple(parameters.get("partition_by", ())) if kind == "rank" else ()
    try:
        cut = (
            _rank_cut(result, partition_by=partition_by) if kind == "rank" else _CUTS[kind](result)
        )
    except _MalformedError as exc:
        raise MalformedSummaryError(("result", *exc.loc), exc.message) from None
    return {**summary, "result": _applied(result, cut), LIST_CAP_STAMP: LIST_CAP}
