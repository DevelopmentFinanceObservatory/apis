"""The bounded summary of an analysis answer: the rule that turns the full summary of
a verb call into the bounded one `POST /datasets/analysis` serves.

A full summary states its engine result under `result`, every list whole. Its bounded
form (`bound_result`) states the result under `bounded`, each field declared in
`SUMMARY_TABLE` for the summary's kind and bounded by the field's rule, and carries
the three caps under `CAP_STAMPS`. A field the table does not declare is not stated,
so every list in a bounded summary has a declared bound. Every other member of the
summary is kept as given.

The caps:

- `LIST_CAP` (20) entries of a per-row list, and of a list with one entry per column,
  role or party;
- `NAMED_CAP` (5) entries of a list of what a two-sided or paired result leaves out;
- `PERIOD_CAP` (100) periods of a list with one entry per period, rank blocks
  included, and shares per key of a keyed `share_of`.

The rules, each `FieldBound.rule`:

- `whole`: stated as the full result states it. Never a list.
- `every`: the list stated whole. Only `warnings`, one entry per condition.
- `dropped`: not stated. `exclusions` is stated at the top level of the summary, and a
  rank's `entities_summable` through its blocks' totals.
- `head`: the first `cap` entries.
- `largest`: the `LIST_CAP` entries of largest `abs` of the entry's `measure` (for a
  join's `larger_side`, the larger of `abs(left_value)` and `abs(right_value)`), ties
  going to the earlier entry, kept in list order.
- `period_window`: the first entry and the latest `PERIOD_CAP - 1`, in list order
  (`period_window`).
- `key_periods`: a keyed `share_of`'s shares of the `LIST_CAP` keys whose largest
  `abs(percent)` is largest, ties going to the earlier key, and of each such key its
  first share, its largest share (the earliest of equal ones) and its latest shares up
  to `PERIOD_CAP`, in list order. `key_share_counts` gives each shown key's whole share
  count. An un-keyed `share_of` keeps its `LIST_CAP` largest shares and states its
  first and latest share apart (`first_share`, `latest_share`).
- `rank_blocks`: a rank's ranks within `limit` fall in blocks, one per period under
  `per_period` and one otherwise. `rank_blocks` states `PERIOD_CAP` of them, the first
  period and the latest `PERIOD_CAP - 1`, and `rank_block_count` all of them. A shown
  block states its `count` of ranks and shows its first `LIST_CAP`; under
  `partition_by` it shows the ranks `preview_counts` shares across its partitions,
  states `partition_count` and `omitted_partition_count`, and names its first
  `LIST_CAP` shown and omitted partitions with each one's count. `entity_ranks` holds
  the ranks the shown blocks show, in list order, and `kept_rank_count` counts the
  ranks within `limit`. When the full result states `entities_summable`
  (`SUMMABLE_MEMBER`), each shown block, and each partition it shows, states the
  totals of its ranks (see "Rank totals").
- `pairs`: the (key, periods) pairs one side alone reports, each stated as
  `{key, period_count, first, last}` with no period list, the first `NAMED_CAP` of
  them. A `share_of` or `quotient_of` pair is first cut to the periods the other side
  reports under some key (`source`), and dropped when none is left.
- `unmatched_periods`: the periods of `source[0]` that `source[1]` does not report,
  the first `NAMED_CAP` in list order.
- `named_parties`: a rank's private parties, those the shown ranks and the named
  omitted partitions name.
- `stated`: a fact the bound states and the full result does not: a count, or an
  entry of a list the bound picks out, such as a per-period list's `series_points`.

Rank totals: a rank's engine states `entities_summable` true when its ranked values
add up to a total: the measure is additive across entities and no two ranked entities
overlap. No party total (such as "DAC countries") is ranked beside another party of its
column, and places sit at one level. One entity overlaps nothing, so a lone party total
is summable. The
bound states it nowhere (`dropped`) and gives each shown block and each partition a
block shows four members, over the ranks the block or partition holds, those past
`limit` included:

- `ranked_total`: the correctly rounded sum (`math.fsum`) of the `value` of every rank;
- `kept_total`: the same sum over the ranks within `limit`;
- `ranked_count`: how many ranks `ranked_total` sums. A block's `count` counts its
  ranks within `limit`, so `ranked_count` is at least `count`. A block's ranks are
  (entity, partition) entries, so under `partition_by` one entity may appear in
  several and count once in each;
- `negative_count`: how many of those ranks hold a negative `value`.

Both totals are null when `entities_summable` is false, and both are null when either
sum is not a finite number: past the float range, where `math.fsum` raises
`OverflowError`, or over a non-finite value. The ranking is stated as when the totals
are numbers.

A share of `ranked_total` reads as a share of the whole only when `negative_count` is 0
and `ranked_total` is greater than 0. The whole is the ranked population of the block or
partition the total belongs to, every rank past `limit` included, and nothing outside
it, so a share of a block's `ranked_total` is a share of that period's ranked values
across all its partitions. `entities_summable` vouches for additivity and no overlap
among exactly the values that enter that denominator: across partitions for a block's
total, within the partition for a partition's. When `ranked_total` is 0, negative or
null, or `negative_count` is above 0, a reader states the totals without shares.

A result that does not state `entities_summable` gives no block or partition these
members, so a reader takes an absent member as null. `check_wire_summary` refuses
(`rank_totals_invalid`) a block or partition stating some of the four members and not
the others, a summary where some blocks or partitions state them and others do not,
totals other than two finite numbers or two nulls, a count other than an integer of at
least 0, a `negative_count` or `count` above `ranked_count`, and two numeric totals
that contradict the counts: a `kept_total` other than `ranked_total` when `count`
equals `ranked_count`, and a `kept_total` below 0 or above `ranked_total` when
`negative_count` is 0. Both comparisons allow a difference within a relative tolerance
of 1e-9 or an absolute one of 1e-9.

Series points: a per-period list (`FieldBound.series`) states `series_points` beside
it, read from the whole list in the pass that cuts it: an aggregate's
`group_summaries` when it groups by `time_period`, a `compare`'s `period_comparisons`,
a `sum_of`'s `period_sums`, a `quotient_of`'s `period_quotients`, a `share_of`'s
`period_shares` and a paired result's `cells`. The entries fall into series by key: an
entry's `key`, `[]` when it states none, or, for an aggregate, the pairs of its
`group_key` other than `time_period`. `series_points` holds one object per key, in the
order the keys first appear in the list:

- `key`: the series' key;
- `count`: how many entries of the list the key holds;
- `first` and `latest`: its entries of the earliest and the latest period;
- `lowest` and `highest`: its entries of the least and the greatest measure, signed
  (`value`, `delta`, `quotient` or `percent`).

Each of the four is an entry of the list as the list states it, so a reader prints the
series' figures however the list is cut, and derives a change from the first and
latest it prints. Periods compare as strings. An extreme that ties goes to the
earliest period, as `get_data`'s series statistics pick it, and two entries of one key
and period to the earlier in the list. The points are stated for 1 to `LIST_CAP` keys
and not stated for an empty list, past `LIST_CAP` keys, or for an aggregate that
groups by no period. An un-keyed `share_of` states `first_share` and `latest_share` as
well, its list's first and last entries, which are the points' `first` and `latest`
when the shares are in period order, as the engine lists them.

A list's entries state a string `time_period` (or a `time_period` pair in an
aggregate's `group_key`) and a finite measure, as the engine types them, so the bound
refuses (`summary_malformed`) a per-period entry without them, a list of 20 entries or
fewer included.

`check_wire_summary` accepts a summary with or without `series_points`, so a
summary from a producer that predates them stays valid. A checker that predates them
refuses every summary stating them (`field_undeclared`), so a consumer that runs
`check_wire_summary` takes this rule before any producer it reads states the points.
It refuses (`series_points_invalid`) points stated beside no list; an empty list of
points, one of more than `LIST_CAP` keys or one naming a key twice; points beside a
`key_count` above `LIST_CAP`; a point missing a member or holding an entry of another
key; a count below the distinct entries its point names or below the entries the list
shows of its key, and counts that do not add up to the list's count; a point whose `first` and `latest` periods do not bound its
four periods, or whose `lowest` and `highest` measures do not bound its four measures;
a shown entry of a key the points do not name, of another shape than the points'
entries, or outside its key's `first` and `latest` periods or its `lowest` and
`highest` measures; a largest measure in magnitude among the points other than the
largest shown, which a `largest` cut always keeps, per key for a `share_of`'s
`key_periods` cut; for a keyed `share_of`, a `count` other than the key's
`key_share_counts` count; when the list is whole, points other than those the list
gives; and, for a key whose `count` is the number of entries the list shows of it, a
point other than the one those entries give. A key the cut hides entries of is checked
only against the entries shown, since a hidden entry may tie a shown one for its
period and be the point. A cut list other than a keyed `share_of`'s hides how many
entries each key holds beyond those it shows, so counts moved between keys within
those bounds pass.

A `compare` or `sum_of`, paired or not, states `same_stat_var_cell_count` whole: the
number of the result's cells whose left row and right row carry the same StatVar. A cell
is one result row, a period of an un-keyed call or a (member, period) of a paired one, so
the count reads against the result's cell count (`period_comparison_count`,
`period_sum_count` or `cell_count`): every cell pairs one StatVar with itself when the count
equals the cell count, none when it is 0, and some otherwise. `left_stat_vars` and `right_stat_vars`
cannot state it, cut or whole: two sides holding the same StatVars can pair them
crosswise.

Every list a rule cuts is stated with the length of the whole list under its `count`,
so a list is cut exactly when it holds fewer entries than its count. A field the full
result does not state is not stated, nor its count.

A summary takes one of four envelopes (`envelope_kind`), each defined by the members it
requires and the members it forbids, so no summary fits two:

- `full`: `result`, and none of `bounded`, `detail_omitted`, the stamps, top-level
  `warnings`, `warning_count`, `role_key_count` or `exclusion_counts`;
- `normal`: `bounded` and the stamps, and none of `result`, `detail_omitted`, top-level
  `warnings`, `warning_count`, `role_key_count` or `exclusion_counts`;
- `omitted`: `detail_omitted`, the result's `warnings` and the stamps, and none of
  `bounded`, `result`, `warning_count`, `role_key_count` or `exclusion_counts`;
- `minimal`: `detail_omitted`, `warnings`, `warning_count`, `exclusion_counts` and the
  stamps, `role_key_count` when the summary states role keys, and no member outside
  those and `MINIMAL_HEADER_MEMBERS`.

The last three are the bounded envelopes, the ones `POST /datasets/analysis` serves.

Bounding and the byte ceiling are separate steps. `bound_result` turns a full summary
into its normal envelope and applies no ceiling. `fit_summary` measures a bounded
envelope's compact UTF-8 JSON (`summary_bytes`) and, past `SUMMARY_MAX_BYTES`, states it
by its header alone: every member but `bounded`, the result's `warnings`, and
`detail_omitted: {"code": "summary_over_budget"}`. A header that still passes the
ceiling, such as one whose `exclusions` names keys of megabytes, is stated by its
minimal header: `MINIMAL_HEADER_MEMBERS` as given, `role_key_count`, the first
`LIST_CAP` warnings each cut to `WARNING_TEXT_CAP` characters with `warning_count`,
`exclusion_counts` in place of `exclusions`, one `{reason, side, rows}` per reason and
side (`exclusion_counts`), `detail_omitted` and the stamps. `fit_summary` is the only
builder of the omitted and minimal envelopes, measures every summary it is given,
stamped or not, and returns a summary within the ceiling unchanged. `bound_summary` is
the two in turn.

`check_wire_summary` validates a summary as served and changes nothing: its envelope,
its stamps, the ceiling, and what `SUMMARY_TABLE` implies for a normal envelope's
`bounded` (each list a rule cuts holds the entries the rule gives for its count,
each rank block shows the partitions and ranks `preview_counts` gives, its rank
totals follow "Rank totals", and its series points follow "Series points"). A summary
`fit_summary` returns passes it by construction.

`bound_result` reads only the field each cut ranks or groups on from the entries it
leaves out, a rank's `value` when it states totals, and a per-period list's key and
period, and copies only those it keeps and those its series points name. A list may
be any sequence and an entry any mapping, so a producer can pass views that build an
entry when it is read.
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeGuard

__all__ = [
    "BOUNDED_MEMBER",
    "CAP_STAMPS",
    "DETAIL_OMITTED_MEMBER",
    "FULL_MEMBER",
    "LIST_CAP",
    "MINIMAL_HEADER_MEMBERS",
    "NAMED_CAP",
    "OVER_BUDGET_CODE",
    "PAIRED",
    "PERIOD_CAP",
    "SERIES_POINTS_MEMBER",
    "SERIES_POINT_ENTRIES",
    "SUMMABLE_MEMBER",
    "SUMMARY_MAX_BYTES",
    "SUMMARY_TABLE",
    "WARNING_TEXT_CAP",
    "EnvelopeKind",
    "FieldBound",
    "MalformedSummaryError",
    "SummaryErrorCode",
    "bound_result",
    "bound_summary",
    "check_wire_summary",
    "envelope_kind",
    "exclusion_counts",
    "fit_summary",
    "is_bounded",
    "period_window",
    "preview_counts",
    "summary_bytes",
    "summary_kind",
]

LIST_CAP = 20
NAMED_CAP = 5
PERIOD_CAP = 100
SUMMARY_MAX_BYTES = 4 * 1024 * 1024

# The stamps a bounded summary carries, each cap under its name.
CAP_STAMPS: Mapping[str, int] = {
    "list_cap": LIST_CAP,
    "named_cap": NAMED_CAP,
    "period_cap": PERIOD_CAP,
}

# The summary member of a full result, and of a bounded one.
FULL_MEMBER = "result"
BOUNDED_MEMBER = "bounded"

# The member of a full rank result that says whether its ranked values add up, from
# which each rank block's totals are stated (see "Rank totals" in the module docstring).
SUMMABLE_MEMBER = "entities_summable"

# The member stating the series points of a per-period list (see "Series points" in
# the module docstring), and the four entries each point names.
SERIES_POINTS_MEMBER = "series_points"
SERIES_POINT_ENTRIES = ("first", "latest", "lowest", "highest")

# The member, and its code, that replace `bounded` past `SUMMARY_MAX_BYTES`.
DETAIL_OMITTED_MEMBER = "detail_omitted"
OVER_BUDGET_CODE = "summary_over_budget"

# The members of a summary its minimal header keeps as given: identity and counts.
MINIMAL_HEADER_MEMBERS = (
    "verb",
    "spec_id",
    "content_version",
    "frame_content_version",
    "execution_identity",
    "rows",
    "stat_var_count",
    "dropped_key_count",
    "right_dropped_key_count",
    "ranked_before_limit",
)

# The most characters of one warning a minimal header states.
WARNING_TEXT_CAP = 200

# The kind of a `compare` or `sum_of` whose parameters set `on`: its result pairs
# members of the two sides and is bounded under this kind in place of its verb.
PAIRED = "paired"

type Rule = Literal[
    "whole",
    "every",
    "dropped",
    "head",
    "largest",
    "period_window",
    "key_periods",
    "rank_blocks",
    "pairs",
    "unmatched_periods",
    "named_parties",
    "stated",
    "object",
]

type KeyPairs = tuple[tuple[str, str], ...]


type EnvelopeKind = Literal["full", "normal", "omitted", "minimal"]

# Why a summary is refused, `MalformedSummaryError.code`:
# - `summary_malformed`: a full result the bound cannot read;
# - `envelope_invalid`: the summary's members fit no envelope (`envelope_kind`);
# - `envelope_unexpected`: an envelope the operation does not take;
# - `cap_stamp_invalid`: a stamp is not its cap (`CAP_STAMPS`);
# - `summary_too_large`: the summary passes `SUMMARY_MAX_BYTES`;
# - `field_undeclared`: `bounded` states a field the table does not declare or drops;
# - `list_cut_invalid`: a cut list holds other than the entries its rule gives;
# - `partition_cut_invalid`: a rank block shows other partitions than its rule gives;
# - `rank_totals_invalid`: a rank block or partition states its totals in part, or
#   out of their types (see "Rank totals" in the module docstring);
# - `series_points_invalid`: a list's series points are out of their shape, or
#   disagree with the list (see "Series points" in the module docstring).
type SummaryErrorCode = Literal[
    "summary_malformed",
    "envelope_invalid",
    "envelope_unexpected",
    "cap_stamp_invalid",
    "summary_too_large",
    "field_undeclared",
    "list_cut_invalid",
    "partition_cut_invalid",
    "rank_totals_invalid",
    "series_points_invalid",
]


class MalformedSummaryError(ValueError):
    """A summary the rule cannot read or that breaks it, at `loc` within the summary,
    refused for `code` (`SummaryErrorCode`)."""

    def __init__(
        self,
        loc: tuple[str | int, ...],
        message: str,
        *,
        code: SummaryErrorCode = "summary_malformed",
    ) -> None:
        self.loc = loc
        self.code = code
        super().__init__(f"{'/'.join(map(str, loc))}: {message}")


@dataclass(frozen=True, kw_only=True)
class FieldBound:
    """How a bounded summary states one field of a result: its `rule` (see the module
    docstring), the member stating the whole list's length (`count`), the most entries
    the bounded list holds (`cap`), the entry field a `largest` cut ranks on
    (`measure`), the fields a rule reads beside its own (`source`), an `object`'s own
    fields (`fields`), and, for a per-period list, where an entry states its period
    (`series`): in its `time_period`, its key under `key`, or as the `time_period` pair
    of its `group_key`, the other pairs its key. A list with a `series` states its
    series points beside it (see "Series points" in the module docstring)."""

    name: str
    rule: Rule
    count: str | None = None
    cap: int | None = None
    measure: str | None = None
    source: tuple[str, ...] = ()
    fields: tuple[FieldBound, ...] = ()
    series: Literal["time_period", "group_key"] | None = None


def _whole(*names: str) -> tuple[FieldBound, ...]:
    return tuple(FieldBound(name=name, rule="whole") for name in names)


def _head(name: str, cap: int = LIST_CAP, count: str | None = None) -> FieldBound:
    return FieldBound(name=name, rule="head", count=count or f"{name}_count", cap=cap)


def _heads(*names: str) -> tuple[FieldBound, ...]:
    return tuple(_head(name) for name in names)


def _window(*names: str) -> tuple[FieldBound, ...]:
    return tuple(
        FieldBound(
            name=name, rule="period_window", count=f"{name}_count", cap=PERIOD_CAP
        )
        for name in names
    )


def _largest(
    name: str,
    count: str,
    measure: str,
    series: Literal["time_period", "group_key"] | None = None,
) -> FieldBound:
    return FieldBound(
        name=name,
        rule="largest",
        count=count,
        cap=LIST_CAP,
        measure=measure,
        series=series,
    )


def _series(
    name: str, count: str, measure: str, series: Literal["time_period", "group_key"]
) -> tuple[FieldBound, ...]:
    """A per-period list cut to its `largest` entries, and its stated series points."""
    return (
        _largest(name, count, measure, series),
        _stated(SERIES_POINTS_MEMBER, name, cap=LIST_CAP),
    )


def _stated(
    name: str, *source: str, cap: int | None = None, count: str | None = None
) -> FieldBound:
    return FieldBound(name=name, rule="stated", cap=cap, count=count, source=source)


_WARNINGS = FieldBound(name="warnings", rule="every")
_EXCLUSIONS = FieldBound(name="exclusions", rule="dropped")


def _pairs(name: str, count: str, other: str | None) -> FieldBound:
    return FieldBound(
        name=name,
        rule="pairs",
        count=count,
        cap=NAMED_CAP,
        source=() if other is None else (other,),
    )


def _unmatched(own: str, other: str, side: str) -> FieldBound:
    return FieldBound(
        name=f"{side}_unmatched_periods",
        rule="unmatched_periods",
        count=f"{side}_unmatched_period_count",
        cap=NAMED_CAP,
        source=(own, other),
    )


_AGGREGATE = (
    *_whole("resolved_unit"),
    _head("facet_selections"),
    _WARNINGS,
    *_whole(
        "realised_coverage_fraction",
        "skipped_cell_count",
        "expected_cell_count",
        "present_cell_count",
    ),
    *_series("group_summaries", "group_summary_count", "value", "group_key"),
    *_window("collapsed_periods"),
    *_whole("period_label", "entity_count"),
    *_window("period_entities"),
    _EXCLUSIONS,
    _head("pooled_parties"),
)

_GROWTH = (
    *_whole("resolved_unit"),
    _head("facet_selections"),
    _WARNINGS,
    *_whole("window_start", "window_end"),
    _largest("entity_growths", "entity_growth_count", "growth_rate"),
    *_window("observed_periods"),
    *_whole("change"),
    _EXCLUSIONS,
    *_whole("entities_left_out"),
)

# What each side of a `compare` or `sum_of` measures and holds. `same_stat_var_cell_count`
# counts the result's cells whose two sides carry one StatVar (see the module docstring).
_SIDES = (
    *_heads("left_stat_vars", "right_stat_vars"),
    *_whole("same_stat_var_cell_count", "left_entities", "right_entities"),
)

_COMPARE = (
    *_whole("stat_var"),
    *_SIDES,
    *_whole("left_resolved_unit", "right_resolved_unit"),
    *_heads("left_facet_selections", "right_facet_selections"),
    _WARNINGS,
    *_window("left_periods", "right_periods", "intersected_periods"),
    *_whole("left_coverage_fraction", "right_coverage_fraction"),
    *_series("period_comparisons", "period_comparison_count", "delta", "time_period"),
    _EXCLUSIONS,
)

_SUM_OF = (
    *_whole("stat_var"),
    *_SIDES,
    *_whole("unit"),
    *_heads("facet_selections", "left_facet_selections", "right_facet_selections"),
    _WARNINGS,
    *_window("left_periods", "right_periods", "intersected_periods"),
    *_whole("left_coverage_fraction", "right_coverage_fraction"),
    *_series("period_sums", "period_sum_count", "value", "time_period"),
    _head("left_out", LIST_CAP, "left_out_count"),
    _EXCLUSIONS,
)

_TWO_SIDED = (
    *_whole(
        "stat_var",
        "numerator_stat_var",
        "denominator_stat_var",
        "numerator_resolved_unit",
        "denominator_resolved_unit",
    ),
    *_heads("numerator_facet_selections", "denominator_facet_selections"),
    _WARNINGS,
    *_window("numerator_periods", "denominator_periods", "matched_periods"),
    *_whole("numerator_coverage_fraction", "denominator_coverage_fraction"),
    _head("unmatched_keys", NAMED_CAP, "unmatched_key_count"),
    _head("keys_without_shared_period", NAMED_CAP, "key_without_shared_period_count"),
    _pairs("numerator_only_periods", "numerator_only_key_count", "denominator_periods"),
    _pairs(
        "denominator_only_periods", "denominator_only_key_count", "numerator_periods"
    ),
    FieldBound(
        name="coverage",
        rule="object",
        fields=(
            *_whole("entities", "entities_with_fewer_periods", "periods"),
            *_window("period_entities"),
        ),
    ),
    _EXCLUSIONS,
    *_heads("numerator_pooled", "denominator_pooled"),
    _unmatched("numerator_periods", "denominator_periods", "numerator"),
    _unmatched("denominator_periods", "numerator_periods", "denominator"),
)

_SHARE_OF = (
    *_TWO_SIDED,
    FieldBound(
        name="period_shares",
        rule="key_periods",
        count="period_share_count",
        cap=LIST_CAP * PERIOD_CAP,
        measure="percent",
        series="time_period",
    ),
    _stated(SERIES_POINTS_MEMBER, "period_shares", cap=LIST_CAP),
    _stated("key_count", "period_shares"),
    _stated("key_share_counts", "period_shares", cap=LIST_CAP),
    _stated("first_share", "period_shares"),
    _stated("latest_share", "period_shares"),
)

_QUOTIENT_OF = (
    *_TWO_SIDED,
    *_whole("unit"),
    _head("facet_selections"),
    *_series("period_quotients", "period_quotient_count", "quotient", "time_period"),
    _stated("key_count", "period_quotients"),
    _head("keys_with_zero_denominator", NAMED_CAP, "key_with_zero_denominator_count"),
    FieldBound(name="zero_denominator_cells", rule="dropped"),
    _stated("zero_denominator_cell_count", "zero_denominator_cells"),
    _stated(
        "zero_denominator_periods",
        "zero_denominator_cells",
        cap=NAMED_CAP,
        count="zero_denominator_period_count",
    ),
)

_JOIN = (
    *_whole("left_resolved_unit", "right_resolved_unit"),
    *_heads("left_facet_selections", "right_facet_selections"),
    _WARNINGS,
    *_heads("join_keys", "right_key_columns"),
    _largest("matched_keys", "matched_key_count", "larger_side"),
    *_whole(
        "left_dropped_key_count",
        "right_dropped_key_count",
        "left_unmatched_entity_count",
        "right_unmatched_entity_count",
    ),
    _EXCLUSIONS,
)

_FILTER = (
    *_whole("total_row_count", "kept_row_count", "dropped_row_count"),
    _largest("kept_row_summaries", "kept_row_summary_count", "value"),
    _EXCLUSIONS,
    *_heads("units", "unmatched_breakdown_values"),
)

_PAIRED = (
    *_whole("stat_var", "data_side"),
    *_SIDES,
    *_whole("unit", "left_resolved_unit", "right_resolved_unit"),
    *_heads("facet_selections", "left_facet_selections", "right_facet_selections"),
    _WARNINGS,
    *_window("left_periods", "right_periods", "intersected_periods"),
    *_whole("left_coverage_fraction", "right_coverage_fraction"),
    *_series("cells", "cell_count", "value", "time_period"),
    _head("left_unmatched_keys", NAMED_CAP, "left_unmatched_key_count"),
    _head("right_unmatched_keys", NAMED_CAP, "right_unmatched_key_count"),
    _head("keys_without_shared_period", NAMED_CAP, "key_without_shared_period_count"),
    _pairs("left_only_periods", "left_only_key_count", None),
    _pairs("right_only_periods", "right_only_key_count", None),
    _EXCLUSIONS,
    _stated("member_count", "cells", "keys_without_shared_period"),
)

_RANK = (
    *_whole("resolved_unit"),
    _head("facet_selections"),
    _WARNINGS,
    *_whole("aggregation", "window_start", "window_end"),
    *_window("periods_in_window"),
    *_whole("expected_cell_count", "present_cell_count", "overall_coverage_fraction"),
    FieldBound(
        name="entity_ranks",
        rule="rank_blocks",
        count="entity_rank_count",
        cap=PERIOD_CAP * LIST_CAP,
        source=("per_period", "limit"),
    ),
    _stated("kept_rank_count", "entity_ranks"),
    _stated("rank_blocks", "entity_ranks", cap=PERIOD_CAP, count="rank_block_count"),
    *_whole("per_period", "limit"),
    _EXCLUSIONS,
    *_whole("window_period_count"),
    FieldBound(name=SUMMABLE_MEMBER, rule="dropped"),
    FieldBound(name="private_parties", rule="named_parties", source=("entity_ranks",)),
    _head("pooled_parties"),
)

# Every field a bounded result states or leaves out, by summary kind (`summary_kind`).
SUMMARY_TABLE: Mapping[str, tuple[FieldBound, ...]] = {
    "aggregate": _AGGREGATE,
    "growth": _GROWTH,
    "compare": _COMPARE,
    "sum_of": _SUM_OF,
    "share_of": _SHARE_OF,
    "quotient_of": _QUOTIENT_OF,
    "join": _JOIN,
    "filter": _FILTER,
    "rank": _RANK,
    PAIRED: _PAIRED,
}

_PAIRED_VERBS = frozenset({"compare", "sum_of"})


def summary_kind(summary: Mapping[str, Any]) -> str:
    """The `SUMMARY_TABLE` kind `summary` is bounded under: `PAIRED` for a `compare`
    or `sum_of` whose parameters set `on`, else its verb."""
    verb = summary.get("verb")
    parameters = summary.get("parameters")
    if (
        verb in _PAIRED_VERBS
        and isinstance(parameters, Mapping)
        and parameters.get("on")
    ):
        return PAIRED
    return str(verb)


# The counts only a minimal envelope states, in place of its lists.
_HEADER_COUNTS = ("warning_count", "role_key_count", "exclusion_counts")


@dataclass(frozen=True, kw_only=True)
class _Envelope:
    """The members an envelope requires, those it forbids, and, when not `None`, the
    only members it may state."""

    required: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    allowed: frozenset[str] | None = None


_ENVELOPES: Mapping[EnvelopeKind, _Envelope] = {
    "full": _Envelope(
        required=(FULL_MEMBER,),
        forbidden=(
            BOUNDED_MEMBER,
            DETAIL_OMITTED_MEMBER,
            *CAP_STAMPS,
            "warnings",
            *_HEADER_COUNTS,
        ),
    ),
    "normal": _Envelope(
        required=(BOUNDED_MEMBER, *CAP_STAMPS),
        forbidden=(FULL_MEMBER, DETAIL_OMITTED_MEMBER, "warnings", *_HEADER_COUNTS),
    ),
    "omitted": _Envelope(
        required=(DETAIL_OMITTED_MEMBER, "warnings", *CAP_STAMPS),
        forbidden=(FULL_MEMBER, BOUNDED_MEMBER, *_HEADER_COUNTS),
    ),
    "minimal": _Envelope(
        required=(
            DETAIL_OMITTED_MEMBER,
            "warnings",
            "warning_count",
            "exclusion_counts",
            *CAP_STAMPS,
        ),
        allowed=frozenset(
            {
                *MINIMAL_HEADER_MEMBERS,
                DETAIL_OMITTED_MEMBER,
                "warnings",
                *_HEADER_COUNTS,
                *CAP_STAMPS,
            }
        ),
    ),
}


def _claimed_kind(summary: Mapping[str, Any]) -> EnvelopeKind | None:
    """The envelope the member that tells the envelopes apart names, `None` when the
    summary states none of them."""
    if FULL_MEMBER in summary:
        return "full"
    if BOUNDED_MEMBER in summary:
        return "normal"
    if "warning_count" in summary or "exclusion_counts" in summary:
        return "minimal"
    if DETAIL_OMITTED_MEMBER in summary:
        return "omitted"
    return None


def envelope_kind(summary: Mapping[str, Any]) -> EnvelopeKind:
    """The envelope `summary` takes: `full`, `normal`, `omitted` or `minimal` (see the
    module docstring). The envelopes share no summary, so at most one fits.

    Raises:
        MalformedSummaryError: `envelope_invalid`: the summary's members fit no
            envelope. The envelope it claims is the one its `result`, else its
            `bounded`, else its `warning_count` or `exclusion_counts`, else its
            `detail_omitted` names, and the error is at the first member that keeps it
            from that envelope: a required member missing, in the envelope's order,
            else a forbidden one stated, in the envelope's order, else, for a minimal
            envelope, the first other member by name.
    """
    kind = _claimed_kind(summary)
    if kind is None:
        raise MalformedSummaryError(
            (),
            f"a summary states {FULL_MEMBER}, {BOUNDED_MEMBER} or "
            f"{DETAIL_OMITTED_MEMBER}",
            code="envelope_invalid",
        )
    envelope = _ENVELOPES[kind]
    for name in envelope.required:
        if name not in summary:
            raise MalformedSummaryError(
                (name,), f"a {kind} summary states {name}", code="envelope_invalid"
            )
    stated = [name for name in envelope.forbidden if name in summary]
    if envelope.allowed is not None:
        stated += sorted(name for name in summary if name not in envelope.allowed)
    if stated:
        raise MalformedSummaryError(
            (stated[0],),
            f"a {kind} summary states no {stated[0]}",
            code="envelope_invalid",
        )
    return kind


def is_bounded(summary: Mapping[str, Any]) -> bool:
    """Whether `summary` is bounded: it states `bounded`, or `detail_omitted` in its
    place. `envelope_kind` tells which envelope, and refuses a summary that fits
    none."""
    return BOUNDED_MEMBER in summary or DETAIL_OMITTED_MEMBER in summary


def summary_bytes(summary: Mapping[str, Any]) -> int:
    """The length of `summary` as compact UTF-8 JSON, which `SUMMARY_MAX_BYTES`
    bounds."""
    text = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    return len(text.encode("utf-8"))


def period_window(count: int, cap: int = PERIOD_CAP) -> list[int]:
    """The positions a `period_window` cut keeps of `count` entries: every one when
    `count` is at most `cap`, else the first and the latest `cap - 1`."""
    if count <= cap:
        return list(range(count))
    return [0, *range(count - cap + 1, count)]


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


def bound_result(summary: Mapping[str, Any]) -> dict[str, Any]:
    """`summary`, a full summary, in its normal envelope: its result under `bounded`,
    each field bounded by its rule (see the module docstring), and `CAP_STAMPS`. No
    byte ceiling applies; `fit_summary` applies it.

    Raises:
        MalformedSummaryError: The summary is no full summary (`envelope_invalid` or
            `envelope_unexpected`), or `summary_malformed`: it names no kind
            `SUMMARY_TABLE` holds, its result is not an object, the result states a
            fact only a bounded result states, or a field a cut reads is not of its
            type.
    """
    if (kind := envelope_kind(summary)) != "full":
        raise MalformedSummaryError(
            (),
            f"bound_result takes a full summary, not a {kind} one",
            code="envelope_unexpected",
        )
    table_kind = summary_kind(summary)
    table = SUMMARY_TABLE.get(table_kind)
    if table is None:
        raise MalformedSummaryError(
            ("verb",), f"no bounded form for the kind {table_kind!r}"
        )
    result = summary[FULL_MEMBER]
    if not isinstance(result, Mapping):
        raise MalformedSummaryError((FULL_MEMBER,), "the result is an object")
    if stated := [name for name in _bounded_only(table) if name in result]:
        raise MalformedSummaryError(
            (FULL_MEMBER, stated[0]), "a full result states a fact of a bounded one"
        )
    parameters = summary.get("parameters")
    partition_by = (
        _partition_by(parameters)
        if table_kind == "rank" and isinstance(parameters, Mapping)
        else ()
    )
    try:
        bounded = _bounded(result, table, partition_by=partition_by)
    except _MalformedError as exc:
        raise MalformedSummaryError((FULL_MEMBER, *exc.loc), exc.message) from None
    header = {name: value for name, value in summary.items() if name != FULL_MEMBER}
    return {**header, BOUNDED_MEMBER: bounded, **CAP_STAMPS}


def fit_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """`summary`, a bounded envelope of any kind, within `SUMMARY_MAX_BYTES`: as given
    when it is within, else its omitted envelope, else its minimal one (see the module
    docstring). Every summary is measured, stamped or not, so the result is the same
    whether it was fitted before or not: `fit_summary(fit_summary(s)) ==
    fit_summary(s)`.

    Raises:
        MalformedSummaryError: The summary is full (`envelope_unexpected`) or fits no
            envelope (`envelope_invalid`); `summary_too_large`: its minimal envelope
            still passes the ceiling, its identity members alone; or
            `summary_malformed`: a member the smaller envelope reads is not of its
            type.
    """
    kind = envelope_kind(summary)
    if kind == "full":
        raise MalformedSummaryError(
            (FULL_MEMBER,),
            "fit_summary takes a bounded summary; bound_result bounds a full one",
            code="envelope_unexpected",
        )
    if summary_bytes(summary) <= SUMMARY_MAX_BYTES:
        return dict(summary)
    if kind == "normal":
        summary = _omitted(summary)
        if summary_bytes(summary) <= SUMMARY_MAX_BYTES:
            return summary
        kind = "omitted"
    if kind == "omitted":
        summary = _minimal_header(summary)
        if summary_bytes(summary) <= SUMMARY_MAX_BYTES:
            return summary
    raise MalformedSummaryError(
        (), "the minimal header passes SUMMARY_MAX_BYTES", code="summary_too_large"
    )


def bound_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """`summary` bounded and fitted: a full summary through `bound_result` then
    `fit_summary`, a bounded one through `fit_summary`. The summary returned never
    passes `SUMMARY_MAX_BYTES`.

    Raises:
        MalformedSummaryError: As `bound_result` and `fit_summary` raise.
    """
    if envelope_kind(summary) == "full":
        summary = bound_result(summary)
    return fit_summary(summary)


def check_wire_summary(summary: Mapping[str, Any]) -> EnvelopeKind:
    """The envelope of `summary`, a bounded summary as served, once it is checked
    against the rule; it changes nothing. The checks: the envelope (`envelope_kind`),
    each stamp its cap, `detail_omitted` its code, the byte ceiling, and what
    `SUMMARY_TABLE` implies for a normal envelope's `bounded` or a minimal envelope's
    warnings: no field the table does not state, each list a rule cuts holding the
    entries the rule gives for its count, each rank block showing the partitions
    and ranks `preview_counts` gives, each rank block and shown partition stating
    all four rank totals members or none, each of its type (`_check_rank_totals`),
    and series points, when stated, agreeing with their list (`_check_series_points`).

    Raises:
        MalformedSummaryError: At the first member that breaks the rule, with its
            `code` (`SummaryErrorCode`).
    """
    kind = envelope_kind(summary)
    if kind == "full":
        raise MalformedSummaryError(
            (FULL_MEMBER,),
            "a served summary is bounded",
            code="envelope_unexpected",
        )
    for name, cap in CAP_STAMPS.items():
        stamp = summary[name]
        if isinstance(stamp, bool) or stamp != cap:
            raise MalformedSummaryError(
                (name,), f"{name} is {cap}", code="cap_stamp_invalid"
            )
    if kind != "normal" and summary[DETAIL_OMITTED_MEMBER] != {
        "code": OVER_BUDGET_CODE
    }:
        raise MalformedSummaryError(
            (DETAIL_OMITTED_MEMBER,),
            f"detail_omitted is {{'code': {OVER_BUDGET_CODE!r}}}",
            code="envelope_invalid",
        )
    if summary_bytes(summary) > SUMMARY_MAX_BYTES:
        raise MalformedSummaryError(
            (), "the summary passes SUMMARY_MAX_BYTES", code="summary_too_large"
        )
    if not _is_list(summary.get("warnings", [])):
        raise MalformedSummaryError(
            ("warnings",), "warnings is a JSON array", code="envelope_invalid"
        )
    try:
        if kind == "normal":
            _check_normal(summary)
        elif kind == "minimal":
            _check_exclusion_counts(summary["exclusion_counts"])
            _check_minimal_warnings(summary["warnings"], summary["warning_count"])
    except _MalformedError as exc:
        raise MalformedSummaryError(exc.loc, exc.message, code=exc.code) from None
    return kind


def _omitted(summary: Mapping[str, Any]) -> dict[str, Any]:
    """A normal envelope's omitted envelope: every member but `bounded`, the result's
    `warnings`, `detail_omitted` and the stamps."""
    bounded = summary[BOUNDED_MEMBER]
    if not isinstance(bounded, Mapping):
        raise MalformedSummaryError(
            (BOUNDED_MEMBER,), "the bounded result is an object"
        )
    header = {
        name: value
        for name, value in summary.items()
        if name != BOUNDED_MEMBER and name not in CAP_STAMPS
    }
    return {
        **header,
        "warnings": bounded.get("warnings", []),
        DETAIL_OMITTED_MEMBER: {"code": OVER_BUDGET_CODE},
        **CAP_STAMPS,
    }


def _minimal_header(summary: Mapping[str, Any]) -> dict[str, Any]:
    """An omitted envelope's minimal one: `MINIMAL_HEADER_MEMBERS` as given, the count
    of its role keys, its first `LIST_CAP` warnings cut to `WARNING_TEXT_CAP`
    characters, and its exclusions as rows per reason and side."""
    warnings = summary["warnings"]
    if not _is_list(warnings):
        raise MalformedSummaryError(("warnings",), "warnings is a JSON array")
    minimal = {
        name: summary[name] for name in MINIMAL_HEADER_MEMBERS if name in summary
    }
    role_keys = summary.get("role_keys")
    if _is_list(role_keys):
        minimal["role_key_count"] = len(role_keys)
    return {
        **minimal,
        "warnings": [
            str(warning)[:WARNING_TEXT_CAP] for warning in warnings[:LIST_CAP]
        ],
        "warning_count": len(warnings),
        "exclusion_counts": exclusion_counts(summary.get("exclusions") or ()),
        DETAIL_OMITTED_MEMBER: {"code": OVER_BUDGET_CODE},
        **CAP_STAMPS,
    }


def exclusion_counts(exclusions: object) -> list[dict[str, Any]]:
    """The rows `exclusions`, a summary's exclusions, leaves out per reason and side,
    `{reason, side, rows}` in the order each pair first appears: the minimal
    envelope's `exclusion_counts`.

    Raises:
        MalformedSummaryError: `exclusions` is not a list of objects each naming its
            reason, side and rows.
    """
    if not _is_list(exclusions):
        raise MalformedSummaryError(("exclusions",), "exclusions is a JSON array")
    rows: dict[tuple[object, object], int] = {}
    for position, exclusion in enumerate(exclusions):
        loc = ("exclusions", position)
        if not isinstance(exclusion, Mapping):
            raise MalformedSummaryError(loc, "an exclusion is an object")
        reason, side = exclusion.get("reason"), exclusion.get("side")
        if not isinstance(reason, str) or not (side is None or isinstance(side, str)):
            raise MalformedSummaryError(loc, "an exclusion names its reason and side")
        try:
            counted = _row_count(exclusion.get("rows"), (*loc, "rows"))
        except _MalformedError as exc:
            raise MalformedSummaryError(exc.loc, exc.message) from None
        rows[reason, side] = rows.get((reason, side), 0) + counted
    return [
        {"reason": reason, "side": side, "rows": count}
        for (reason, side), count in rows.items()
    ]


def _bounded_only(table: Iterable[FieldBound]) -> list[str]:
    """The members only a bounded result states: each count and each stated fact."""
    names: list[str] = []
    for bound in table:
        if bound.rule in ("stated", "unmatched_periods"):
            names.append(bound.name)
        if bound.count is not None:
            names.append(bound.count)
    return names


def _partition_by(parameters: Mapping[str, Any]) -> tuple[str, ...]:
    partition_by = parameters.get("partition_by") or ()
    if not isinstance(partition_by, list | tuple) or not all(
        isinstance(column, str) for column in partition_by
    ):
        raise MalformedSummaryError(
            ("parameters", "partition_by"), "partition_by is a list of columns"
        )
    return tuple(partition_by)


class _MalformedError(Exception):
    """A value at `loc` the rule cannot read, or that breaks it for `code`."""

    def __init__(
        self,
        loc: tuple[str | int, ...],
        message: str,
        code: SummaryErrorCode = "summary_malformed",
    ) -> None:
        self.loc = loc
        self.message = message
        self.code: SummaryErrorCode = code
        super().__init__(message)


# --- reading the full result -------------------------------------------------------


def _plain(value: Any) -> Any:
    """`value` as plain JSON: a mapping a dict, a sequence other than text a list."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [_plain(item) for item in value]
    return value


def _is_list(value: object) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes)


def _listed(result: Mapping[str, Any], name: str) -> Sequence[Any]:
    value = result[name]
    if not _is_list(value):
        raise _MalformedError((name,), "a list of a result is a JSON array")
    return value


def _entry(listed: Sequence[Any], name: str, position: int) -> Mapping[str, Any]:
    entry = listed[position]
    if not isinstance(entry, Mapping):
        raise _MalformedError(
            (name, position), "an entry of a result's list is an object"
        )
    return entry


def _number(value: object, loc: tuple[str | int, ...]) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _MalformedError(loc, "the value is a JSON number")
    return value


def _integer(value: object, loc: tuple[str | int, ...]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _MalformedError(loc, "the value is an integer")
    return value


def _row_count(value: object, loc: tuple[str | int, ...]) -> int:
    count = _integer(value, loc)
    if count < 0:
        raise _MalformedError(loc, "a count of rows is an integer of at least 0")
    return count


def _text(value: object, loc: tuple[str | int, ...]) -> str:
    if not isinstance(value, str):
        raise _MalformedError(loc, "the value is a string")
    return value


def _field(listed: Sequence[Any], name: str, position: int, field_name: str) -> object:
    return _entry(listed, name, position).get(field_name)


def _numbers(listed: Sequence[Any], name: str, field_name: str) -> list[float]:
    return [
        _number(
            _field(listed, name, position, field_name), (name, position, field_name)
        )
        for position in range(len(listed))
    ]


def _pair(value: object, loc: tuple[str | int, ...]) -> tuple[str, str]:
    if not _is_list(value) or len(value) != 2:
        raise _MalformedError(loc, "a key pair is a [column, value] array")
    column, cell = value
    return _text(column, loc), _text(cell, loc)


def _key(value: object, loc: tuple[str | int, ...]) -> KeyPairs:
    if not _is_list(value):
        raise _MalformedError(loc, "a key is an array of [column, value] pairs")
    return tuple(_pair(pair, loc) for pair in value)


def _entry_key(
    listed: Sequence[Any], name: str, position: int, field_name: str
) -> KeyPairs:
    """The key `field_name` of `name`'s entry at `position`, `()` when absent."""
    entry = _entry(listed, name, position)
    return _key(entry.get(field_name, ()), (name, position, field_name))


def _period_list(result: Mapping[str, Any], name: str) -> list[str]:
    listed = _listed(result, name)
    return [_text(period, (name, position)) for position, period in enumerate(listed)]


def _largest_positions(sizes: Sequence[float], cap: int) -> list[int]:
    """The positions of the `cap` largest `sizes`, ties going to the earlier, in order.
    `heapq.nlargest` breaks ties as a stable descending sort does."""
    if len(sizes) <= cap:
        return list(range(len(sizes)))
    return sorted(heapq.nlargest(cap, range(len(sizes)), key=sizes.__getitem__))


def _key_json(key: KeyPairs) -> list[list[str]]:
    return [list(pair) for pair in key]


# --- the rules ---------------------------------------------------------------------


@dataclass(kw_only=True)
class _Context:
    """What one rule passes to a later one: the key pairs a rank's shown ranks and named
    partitions name, for `named_parties`."""

    partition_by: tuple[str, ...]
    named: set[tuple[str, str]] = field(default_factory=set)


def _bounded(
    result: Mapping[str, Any],
    table: Sequence[FieldBound],
    *,
    partition_by: tuple[str, ...],
) -> dict[str, Any]:
    context = _Context(partition_by=partition_by)
    bounded: dict[str, Any] = {}
    for bound in table:
        if bound.rule in ("stated", "unmatched_periods"):
            if all(name in result for name in bound.source):
                bounded |= _RULES[bound.rule](result, bound, context)
        elif bound.name in result:
            bounded |= _RULES[bound.rule](result, bound, context)
    return bounded


def _rule_whole(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    value = result[bound.name]
    if _is_list(value):
        raise _MalformedError((bound.name,), "the field is stated whole and is no list")
    return {bound.name: _plain(value)}


def _rule_every(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    return {bound.name: _plain(_listed(result, bound.name))}


def _rule_dropped(
    _result: Mapping[str, Any], _bound: FieldBound, _: _Context
) -> dict[str, Any]:
    return {}


def _kept(
    listed: Sequence[Any], bound: FieldBound, positions: Iterable[int]
) -> dict[str, Any]:
    assert bound.count is not None
    return {
        bound.name: [_plain(listed[position]) for position in positions],
        bound.count: len(listed),
    }


def _rule_head(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    listed = _listed(result, bound.name)
    assert bound.cap is not None
    return _kept(listed, bound, range(min(bound.cap, len(listed))))


def _rule_window(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    listed = _listed(result, bound.name)
    return _kept(listed, bound, period_window(len(listed)))


def _sizes(listed: Sequence[Any], name: str, measure: str) -> list[float]:
    if measure == "larger_side":
        lefts = _numbers(listed, name, "left_value")
        rights = _numbers(listed, name, "right_value")
        return [
            max(abs(left), abs(right))
            for left, right in zip(lefts, rights, strict=True)
        ]
    return [abs(value) for value in _numbers(listed, name, measure)]


type _Cell = tuple[KeyPairs, str, float]


def _series_cells(
    listed: Sequence[Any],
    name: str,
    measure: str,
    series: Literal["time_period", "group_key"],
) -> list[_Cell] | None:
    """Each entry's key, period and `measure`, read in one pass, or `None` for a
    `group_key` list whose first entry's key holds no `time_period` pair: a list grouped
    by no period, which is no series."""
    cells: list[_Cell] = []
    for position in range(len(listed)):
        entry = _entry(listed, name, position)
        if series == "group_key":
            loc = (name, position, "group_key")
            pairs = _key(entry.get("group_key", ()), loc)
            periods = [cell for column, cell in pairs if column == "time_period"]
            if not periods and position == 0:
                return None
            if len(periods) != 1:
                raise _MalformedError(loc, "a period group's key names one time_period")
            key = tuple(pair for pair in pairs if pair[0] != "time_period")
            period = periods[0]
        else:
            key = _key(entry.get("key", ()), (name, position, "key"))
            period = _text(entry.get("time_period"), (name, position, "time_period"))
        value = _number(entry.get(measure), (name, position, measure))
        if not math.isfinite(value):
            raise _MalformedError(
                (name, position, measure), "a series' measure is a finite number"
            )
        cells.append((key, period, value))
    return cells


def _series_points(listed: Sequence[Any], cells: Sequence[_Cell]) -> dict[str, Any]:
    """The series points of `listed`, whose entries hold `cells`: for each key, in the
    order keys first appear, its entry count and its first, latest, lowest and highest
    entries (see "Series points" in the module docstring). Nothing for an empty list or
    one of more than `LIST_CAP` keys."""
    # Per key: its entry count, then the positions of its first, latest, lowest and
    # highest entries.
    held: dict[KeyPairs, list[int]] = {}
    for position, (key, period, value) in enumerate(cells):
        at = held.get(key)
        if at is None:
            held[key] = [1, position, position, position, position]
            continue
        at[0] += 1
        if period < cells[at[1]][1]:
            at[1] = position
        if period > cells[at[2]][1]:
            at[2] = position
        if (value, period) < (cells[at[3]][2], cells[at[3]][1]):
            at[3] = position
        if (-value, period) < (-cells[at[4]][2], cells[at[4]][1]):
            at[4] = position
    if not held or len(held) > LIST_CAP:
        return {}
    points = [
        {
            "key": _key_json(key),
            "count": count,
            **{
                entry: _plain(listed[position])
                for entry, position in zip(SERIES_POINT_ENTRIES, positions, strict=True)
            },
        }
        for key, (count, *positions) in held.items()
    ]
    return {SERIES_POINTS_MEMBER: points}


def _rule_largest(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    listed = _listed(result, bound.name)
    assert bound.measure is not None
    cells = (
        None
        if bound.series is None
        else _series_cells(listed, bound.name, bound.measure, bound.series)
    )
    if len(listed) <= LIST_CAP:
        kept: Iterable[int] = range(len(listed))
    elif cells is None:
        kept = _largest_positions(_sizes(listed, bound.name, bound.measure), LIST_CAP)
    else:
        kept = _largest_positions([abs(cell[2]) for cell in cells], LIST_CAP)
    stated = {} if cells is None else _series_points(listed, cells)
    return _kept(listed, bound, kept) | stated


def _key_window(positions: Sequence[int], sizes: Sequence[float]) -> list[int]:
    """Of one key's shares at `positions`, those a `key_periods` cut keeps: every one up
    to `PERIOD_CAP`, else the first, the largest (the earliest of equal ones), and the
    latest up to `PERIOD_CAP`, in list order."""
    if len(positions) <= PERIOD_CAP:
        return list(positions)
    largest = max(range(len(positions)), key=lambda i: (sizes[positions[i]], -i))
    chosen = {0, largest}
    at = len(positions) - 1
    while len(chosen) < PERIOD_CAP:
        chosen.add(at)
        at -= 1
    return [positions[i] for i in sorted(chosen)]


def _rule_key_periods(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    name = bound.name
    shares = _listed(result, name)
    cells = _series_cells(shares, name, "percent", "time_period")
    assert cells is not None
    keys = [cell[0] for cell in cells]
    sizes = [abs(cell[2]) for cell in cells]
    stated: dict[str, Any] = {"key_count": len(set(keys))}
    stated |= _series_points(shares, cells)
    if not any(keys):
        kept = _largest_positions(sizes, LIST_CAP)
        if shares:
            stated |= {
                "first_share": _plain(shares[0]),
                "latest_share": _plain(shares[-1]),
            }
        return _kept(shares, bound, kept) | stated | {"key_share_counts": []}
    by_key: dict[KeyPairs, list[int]] = {}
    for position, key in enumerate(keys):
        by_key.setdefault(key, []).append(position)
    ordered = list(by_key)
    largest = [
        max(0.0, *(sizes[position] for position in by_key[key])) for key in ordered
    ]
    shown = [ordered[i] for i in _largest_positions(largest, LIST_CAP)]
    kept = sorted(
        position for key in shown for position in _key_window(by_key[key], sizes)
    )
    counts = [{"key": _key_json(key), "count": len(by_key[key])} for key in shown]
    return _kept(shares, bound, kept) | stated | {"key_share_counts": counts}


def _rule_pairs(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    """Each (key, periods) pair of `bound.name` as its facts, cut first to the periods
    `bound.source` reports when it names a list."""
    name = bound.name
    other = set(_period_list(result, bound.source[0])) if bound.source else None
    facts: list[dict[str, Any]] = []
    count = 0
    for position, pair in enumerate(_listed(result, name)):
        if not _is_list(pair) or len(pair) != 2:
            raise _MalformedError(
                (name, position), "a one-sided pair is a [key, periods] array"
            )
        key = _key(pair[0], (name, position, 0))
        if not _is_list(pair[1]):
            raise _MalformedError(
                (name, position, 1), "a one-sided pair's periods are an array"
            )
        periods = [
            _text(period, (name, position, 1, i)) for i, period in enumerate(pair[1])
        ]
        if other is not None:
            periods = [period for period in periods if period in other]
        if not periods:
            continue
        count += 1
        if len(facts) < NAMED_CAP:
            facts.append(
                {
                    "key": _key_json(key),
                    "period_count": len(periods),
                    "first": min(periods),
                    "last": max(periods),
                }
            )
    assert bound.count is not None
    return {name: facts, bound.count: count}


def _rule_unmatched(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    own, other = bound.source
    reported = set(_period_list(result, other))
    unmatched = [
        period for period in _period_list(result, own) if period not in reported
    ]
    assert bound.count is not None
    return {bound.name: unmatched[:NAMED_CAP], bound.count: len(unmatched)}


def _rule_object(
    result: Mapping[str, Any], bound: FieldBound, context: _Context
) -> dict[str, Any]:
    value = result[bound.name]
    if not isinstance(value, Mapping):
        raise _MalformedError((bound.name,), "the field is an object")
    try:
        inner = _bounded(value, bound.fields, partition_by=context.partition_by)
    except _MalformedError as exc:
        raise _MalformedError((bound.name, *exc.loc), exc.message) from None
    return {bound.name: inner}


@dataclass(frozen=True, kw_only=True)
class _Totals:
    """A rank's values, read when its result states `entities_summable`: every rank's
    `value`, and whether the values add up across the ranked entities."""

    values: Sequence[float]
    summable: bool

    def stated(self, ranked: Sequence[int], kept: Iterable[int]) -> dict[str, Any]:
        """The totals of the ranks at `ranked`, those at `kept` within them, as
        `ranked_total`, `kept_total`, `ranked_count` and `negative_count`. Both totals
        are null unless the values are summable and both sums are finite numbers."""
        ranked_values = [self.values[position] for position in ranked]
        ranked_total = kept_total = None
        if self.summable:
            ranked_total = _finite_sum(ranked_values)
            kept_total = _finite_sum([self.values[position] for position in kept])
            if ranked_total is None or kept_total is None:
                ranked_total = kept_total = None
        return {
            "ranked_total": ranked_total,
            "kept_total": kept_total,
            "ranked_count": len(ranked),
            "negative_count": sum(1 for value in ranked_values if value < 0),
        }


def _finite_sum(values: Sequence[float]) -> float | None:
    """The correctly rounded sum of `values`, `None` when it is not a finite number:
    a sum past the float range, which `math.fsum` raises on as `OverflowError`, or a
    non-finite value among them, on which it returns one or raises `ValueError`."""
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError):
        return None
    return total if math.isfinite(total) else None


def _rank_block(
    keys: Mapping[int, KeyPairs],
    positions: Sequence[int],
    *,
    ranked: Sequence[int],
    totals: _Totals | None,
    period: str | None,
    within: frozenset[str],
) -> tuple[dict[str, Any], list[int], set[tuple[str, str]]]:
    """One rank block's facts as JSON, the positions of the ranks it shows, and the key
    pairs its named omitted partitions name. Unpartitioned, a block shows its first
    `LIST_CAP` ranks; partitioned, the ranks `preview_counts` shares across its
    partitions, and names the first `LIST_CAP` partitions it omits. `positions` are the
    block's ranks within `limit` and `ranked` all of them; with `totals` the block and
    each shown partition state their totals (`_Totals.stated`)."""
    block: dict[str, Any] = {"time_period": period, "count": len(positions)}
    if totals is not None:
        block |= totals.stated(ranked, positions)
    if not within:
        return block, list(positions[:LIST_CAP]), set()
    groups: dict[KeyPairs, list[int]] = {}
    for position in positions:
        key = tuple(pair for pair in keys[position] if pair[0] in within)
        groups.setdefault(key, []).append(position)
    ranked_groups: dict[KeyPairs, list[int]] = {}
    if totals is not None:
        for position in ranked:
            key = tuple(pair for pair in keys[position] if pair[0] in within)
            ranked_groups.setdefault(key, []).append(position)
    counts = preview_counts([len(group) for group in groups.values()], LIST_CAP)
    shown: list[int] = []
    partitions: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    named: set[tuple[str, str]] = set()
    for (key, group), count in zip(groups.items(), counts, strict=True):
        if count:
            shown.extend(group[:count])
            partition = {"key": _key_json(key), "count": len(group)}
            if totals is not None:
                partition |= totals.stated(ranked_groups[key], group)
            partitions.append(partition)
            continue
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


def _rule_rank_blocks(
    result: Mapping[str, Any], bound: FieldBound, context: _Context
) -> dict[str, Any]:
    """The ranks within `limit` in blocks, one per period under `per_period` and one
    otherwise; the first block and the latest `PERIOD_CAP - 1` by period are shown."""
    name = bound.name
    ranks = _listed(result, name)
    per_period = result.get("per_period")
    if not isinstance(per_period, bool):
        raise _MalformedError(("per_period",), "per_period is a boolean")
    totals = _rank_totals(result, ranks, name)
    limit = result.get("limit")
    if limit is None:
        kept = list(range(len(ranks)))
    else:
        limit = _integer(limit, ("limit",))
        kept = [
            position
            for position in range(len(ranks))
            if _integer(_field(ranks, name, position, "rank"), (name, position, "rank"))
            <= limit
        ]
    by_period: dict[str | None, list[int]] = {} if per_period else {None: []}
    for position in kept:
        by_period.setdefault(
            _rank_period(ranks, name, position, per_period), []
        ).append(position)
    ranked_by_period: dict[str | None, list[int]] = {}
    if totals is not None:
        for position in range(len(ranks)):
            ranked_by_period.setdefault(
                _rank_period(ranks, name, position, per_period), []
            ).append(position)
    periods = list(by_period)
    order = sorted(range(len(periods)), key=lambda i: periods[i] or "")
    shown_blocks = {order[i] for i in period_window(len(order))}
    within = frozenset(context.partition_by)
    blocks: list[dict[str, Any]] = []
    shown: list[int] = []
    for index, period in enumerate(periods):
        if index not in shown_blocks:
            continue
        positions = by_period[period]
        keys = (
            {
                position: _entry_key(ranks, name, position, "entity_key")
                for position in positions
            }
            if within
            else {}
        )
        ranked = ranked_by_period.get(period, [])
        if within and totals is not None:
            keys |= {
                position: _entry_key(ranks, name, position, "entity_key")
                for position in ranked
            }
        block, block_shown, named = _rank_block(
            keys,
            positions,
            ranked=ranked,
            totals=totals,
            period=period,
            within=within,
        )
        blocks.append(block)
        shown.extend(block_shown)
        context.named |= named
    shown.sort()
    context.named |= {
        pair
        for position in shown
        for pair in _entry_key(ranks, name, position, "entity_key")
    }
    assert bound.count is not None
    return {
        name: [_plain(ranks[position]) for position in shown],
        bound.count: len(ranks),
        "kept_rank_count": len(kept),
        "rank_blocks": blocks,
        "rank_block_count": len(periods),
    }


def _rank_period(
    ranks: Sequence[Any], name: str, position: int, per_period: bool
) -> str | None:
    """The block the rank at `position` falls in: its period under `per_period`."""
    if not per_period:
        return None
    return _text(
        _field(ranks, name, position, "time_period"), (name, position, "time_period")
    )


def _rank_totals(
    result: Mapping[str, Any], ranks: Sequence[Any], name: str
) -> _Totals | None:
    """The values a rank's blocks total, `None` when the result does not state
    `entities_summable`."""
    if SUMMABLE_MEMBER not in result:
        return None
    summable = result[SUMMABLE_MEMBER]
    if not isinstance(summable, bool):
        raise _MalformedError((SUMMABLE_MEMBER,), f"{SUMMABLE_MEMBER} is a boolean")
    return _Totals(values=_numbers(ranks, name, "value"), summable=summable)


def _rule_named_parties(
    result: Mapping[str, Any], bound: FieldBound, context: _Context
) -> dict[str, Any]:
    parties = _listed(result, bound.name)
    named = [
        _key_json((pair,))[0]
        for position, party in enumerate(parties)
        if (pair := _pair(party, (bound.name, position))) in context.named
    ]
    return {bound.name: named}


def _rule_stated(
    result: Mapping[str, Any], bound: FieldBound, _: _Context
) -> dict[str, Any]:
    """A stated fact with a reading of its own. The others are stated by the rule of
    the field they come from (`key_periods`, `rank_blocks`)."""
    reading = _STATED.get((bound.name, bound.source[0]))
    return {} if reading is None else reading(result)


def _member_count(result: Mapping[str, Any]) -> dict[str, Any]:
    cells = _listed(result, "cells")
    for position in range(len(cells)):
        if "key" not in _entry(cells, "cells", position):
            raise _MalformedError(
                ("cells", position, "key"), "a paired cell states its key"
            )
    keys = {
        _entry_key(cells, "cells", position, "key") for position in range(len(cells))
    }
    unshared = _listed(result, "keys_without_shared_period")
    return {"member_count": len(keys) + len(unshared)}


def _quotient_key_count(result: Mapping[str, Any]) -> dict[str, Any]:
    quotients = _listed(result, "period_quotients")
    keys = {
        _entry_key(quotients, "period_quotients", position, "key")
        for position in range(len(quotients))
    }
    return {"key_count": len(keys)}


def _zero_denominator_cells(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "zero_denominator_cell_count": len(_listed(result, "zero_denominator_cells"))
    }


def _zero_denominator_periods(result: Mapping[str, Any]) -> dict[str, Any]:
    name = "zero_denominator_cells"
    cells = _listed(result, name)
    periods = sorted(
        {
            _text(
                _field(cells, name, position, "time_period"),
                (name, position, "time_period"),
            )
            for position in range(len(cells))
        }
    )
    return {
        "zero_denominator_periods": periods[:NAMED_CAP],
        "zero_denominator_period_count": len(periods),
    }


_STATED: Mapping[tuple[str, str], Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    ("key_count", "period_quotients"): _quotient_key_count,
    ("member_count", "cells"): _member_count,
    ("zero_denominator_cell_count", "zero_denominator_cells"): _zero_denominator_cells,
    ("zero_denominator_periods", "zero_denominator_cells"): _zero_denominator_periods,
}


_RULES: Mapping[
    str, Callable[[Mapping[str, Any], FieldBound, _Context], dict[str, Any]]
] = {
    "whole": _rule_whole,
    "every": _rule_every,
    "dropped": _rule_dropped,
    "head": _rule_head,
    "largest": _rule_largest,
    "period_window": _rule_window,
    "key_periods": _rule_key_periods,
    "rank_blocks": _rule_rank_blocks,
    "pairs": _rule_pairs,
    "unmatched_periods": _rule_unmatched,
    "named_parties": _rule_named_parties,
    "object": _rule_object,
    "stated": _rule_stated,
}


# --- checking a served summary -----------------------------------------------------

# The rules whose lists hold `min(count, cap)` entries: every rule with a count and a
# cap but a keyed share_of's (`key_periods`) and a rank's (`rank_blocks`), whose lists
# hold a number of entries per key or per block.
_HELD_RULES = frozenset(
    {"head", "largest", "period_window", "pairs", "unmatched_periods", "stated"}
)

# The members a partitioned rank block states, and only a partitioned one.
_PARTITION_MEMBERS = (
    "partition_count",
    "partitions",
    "omitted_partitions",
    "omitted_partition_count",
)


def _check_normal(summary: Mapping[str, Any]) -> None:
    """Refuse a normal envelope's `bounded` unless it holds what the table gives."""
    bounded = summary[BOUNDED_MEMBER]
    if not isinstance(bounded, Mapping):
        raise _MalformedError(
            (BOUNDED_MEMBER,), "the bounded result is an object", "envelope_invalid"
        )
    kind = summary_kind(summary)
    table = SUMMARY_TABLE.get(kind)
    if table is None:
        raise _MalformedError(("verb",), f"no bounded form for the kind {kind!r}")
    try:
        _check_fields(bounded, table)
        if kind == "rank":
            parameters = summary.get("parameters")
            partition_by = (
                _partition_by(parameters) if isinstance(parameters, Mapping) else ()
            )
            _check_rank_blocks(bounded, frozenset(partition_by))
    except _MalformedError as exc:
        raise _MalformedError(
            (BOUNDED_MEMBER, *exc.loc), exc.message, exc.code
        ) from None


def _check_fields(bounded: Mapping[str, Any], table: Sequence[FieldBound]) -> None:
    """Refuse a field `table` does not state, and a list a rule cuts holding other
    than the entries the rule gives for its count."""
    stated = {bound.name for bound in table if bound.rule != "dropped"} | {
        bound.count for bound in table if bound.count is not None
    }
    if undeclared := [name for name in bounded if name not in stated]:
        raise _MalformedError(
            (undeclared[0],),
            "a bounded result states only the fields the table states",
            "field_undeclared",
        )
    for bound in table:
        if bound.rule == "object" and bound.name in bounded:
            value = bounded[bound.name]
            if not isinstance(value, Mapping):
                raise _MalformedError((bound.name,), "the field is an object")
            try:
                _check_fields(value, bound.fields)
            except _MalformedError as exc:
                raise _MalformedError(
                    (bound.name, *exc.loc), exc.message, exc.code
                ) from None
        elif (
            bound.rule in _HELD_RULES
            and bound.count is not None
            and bound.cap is not None
        ):
            _check_held(bounded, bound.name, bound.count, bound.cap)
        elif bound.rule == "key_periods" and bound.name in bounded:
            _check_key_periods(bounded, bound)
        if bound.series is not None and SERIES_POINTS_MEMBER in bounded:
            try:
                _check_series_points(bounded, bound)
            except _MalformedError as exc:
                raise _MalformedError(
                    exc.loc, exc.message, "series_points_invalid"
                ) from None


def _cut_list(value: object, loc: tuple[str | int, ...]) -> Sequence[Any]:
    if not _is_list(value):
        raise _MalformedError(loc, "a cut list is a JSON array", "list_cut_invalid")
    return value


def _count(value: object, loc: tuple[str | int, ...]) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _MalformedError(
            loc, "a count is an integer of at least 0", "list_cut_invalid"
        )
    return value


def _period(value: object, loc: tuple[str | int, ...]) -> str:
    if not isinstance(value, str):
        raise _MalformedError(loc, "a time period is a string", "list_cut_invalid")
    return value


def _check_held(bounded: Mapping[str, Any], name: str, count: str, cap: int) -> None:
    """Refuse `name` unless it is stated with `count` and holds `min(count, cap)`
    entries."""
    if name not in bounded and count not in bounded:
        return
    for member in (name, count):
        if member not in bounded:
            raise _MalformedError(
                (member,),
                f"{name} and {count} are stated together",
                "list_cut_invalid",
            )
    listed = _cut_list(bounded[name], (name,))
    whole = _count(bounded[count], (count,))
    if len(listed) != min(whole, cap):
        raise _MalformedError(
            (name,),
            f"{name} holds {len(listed)} entries, and a list of {whole} cut to {cap} "
            f"holds {min(whole, cap)}",
            "list_cut_invalid",
        )


def _key_token(key: object) -> str:
    """A key as a hashable token: its JSON text."""
    return json.dumps(key, sort_keys=True, default=str)


def _check_key_periods(bounded: Mapping[str, Any], bound: FieldBound) -> None:
    """Refuse a share_of's shares unless, keyed, they are those of `min(key_count,
    LIST_CAP)` keys, each `min(count, PERIOD_CAP)` of its `key_share_counts` count, or,
    un-keyed, `min(period_share_count, LIST_CAP)` of them."""
    assert bound.count is not None
    shares = _cut_list(bounded[bound.name], (bound.name,))
    counts = _cut_list(bounded.get("key_share_counts", []), ("key_share_counts",))
    if counts:
        key_count = _count(bounded.get("key_count"), ("key_count",))
        if len(counts) != min(key_count, LIST_CAP):
            raise _MalformedError(
                ("key_share_counts",),
                f"key_share_counts names {len(counts)} keys of {key_count}",
                "list_cut_invalid",
            )
        expected = 0
        per_key: dict[str, int] = {}
        for position, entry in enumerate(counts):
            loc = ("key_share_counts", position, "count")
            if not isinstance(entry, Mapping):
                raise _MalformedError(loc[:2], "a key's share count is an object")
            capped = min(_count(entry.get("count"), loc), PERIOD_CAP)
            expected += capped
            per_key[_key_token(entry.get("key"))] = capped
        shown: dict[str, int] = {}
        for share in shares:
            token = _key_token(share.get("key") if isinstance(share, Mapping) else None)
            shown[token] = shown.get(token, 0) + 1
        if shown != {token: n for token, n in per_key.items() if n}:
            raise _MalformedError(
                (bound.name,),
                f"{bound.name} holds each key's shares up to its key_share_counts "
                f"count cut to {PERIOD_CAP}",
                "list_cut_invalid",
            )
    else:
        expected = min(_count(bounded.get(bound.count), (bound.count,)), LIST_CAP)
    if len(shares) != expected:
        raise _MalformedError(
            (bound.name,),
            f"{bound.name} holds {len(shares)} shares, and its rule gives {expected}",
            "list_cut_invalid",
        )


_SERIES_POINT_MEMBERS = frozenset({"key", "count", *SERIES_POINT_ENTRIES})


@dataclass(frozen=True, kw_only=True)
class _Point:
    """One key's stated series points as the check reads them: its position in
    `series_points`, its count, its four entries and their cells."""

    position: int
    count: int
    entries: list[Any]
    cells: list[_Cell]


def _check_series_points(bounded: Mapping[str, Any], bound: FieldBound) -> None:
    """Refuse `series_points` unless they are points some cut of the list gives (see
    "Series points" in the module docstring) and, when the list is whole, the points
    the list gives, and for each key the list shows whole, the point its entries
    give."""
    assert bound.series is not None and bound.measure is not None
    assert bound.count is not None
    name = SERIES_POINTS_MEMBER
    if bound.name not in bounded:
        raise _MalformedError((name,), f"{name} is stated beside {bound.name}")
    points = bounded[name]
    if not _is_list(points) or not 1 <= len(points) <= LIST_CAP:
        raise _MalformedError(
            (name,), f"{name} is an array of 1 to {LIST_CAP} keys' points"
        )
    if (
        "key_count" in bounded
        and (key_count := _count(bounded["key_count"], ("key_count",))) > LIST_CAP
    ):
        raise _MalformedError(
            (name,), f"{name} are stated for at most {LIST_CAP} of {key_count} keys"
        )
    read: dict[KeyPairs, _Point] = {}
    for position, point in enumerate(points):
        key, read_point = _read_point(point, position, bound)
        if key in read:
            raise _MalformedError(
                (name, position, "key"), f"{name} names each key once"
            )
        read[key] = read_point
    listed = _cut_list(bounded[bound.name], (bound.name,))
    whole = _count(bounded.get(bound.count), (bound.count,))
    if (total := sum(point.count for point in read.values())) != whole:
        raise _MalformedError(
            (name,), f"{name} counts {total} entries of a list of {whole}"
        )
    cells = _series_cells(listed, bound.name, bound.measure, bound.series)
    if cells is None or any(cell[0] not in read for cell in cells):
        raise _MalformedError(
            (name,), f"{name} name the key of every entry {bound.name} shows"
        )
    _check_points_hold_shown(listed, cells, read, bound)
    if bound.rule == "key_periods":
        _check_keyed_share_points(bounded, read)
    if len(listed) == whole:
        stated = _series_points(listed, cells)
        if stated.get(name) != _plain(points):
            raise _MalformedError(
                (name,), f"{name} are the points the whole {bound.name} gives"
            )
    _check_whole_key_points(points, listed, cells, read)


def _check_keyed_share_points(
    bounded: Mapping[str, Any], read: Mapping[KeyPairs, _Point]
) -> None:
    """Refuse a keyed share_of's points that contradict its counts: a point for a key
    `key_share_counts` does not name, or no point for one it names; and a point whose
    count is not its key's `key_share_counts` count."""
    counts = _cut_list(bounded.get("key_share_counts", []), ("key_share_counts",))
    if not counts:
        return
    counted: set[KeyPairs] = set()
    for position, entry in enumerate(counts):
        loc = ("key_share_counts", position)
        if not isinstance(entry, Mapping):
            raise _MalformedError(loc, "a key's share count is an object")
        key = _key(entry.get("key"), (*loc, "key"))
        counted.add(key)
        point = read.get(key)
        if point is None:
            raise _MalformedError(
                (SERIES_POINTS_MEMBER,), "series_points name every key counted"
            )
        if point.count != _count(entry.get("count"), (*loc, "count")):
            raise _MalformedError(
                (SERIES_POINTS_MEMBER, point.position, "count"),
                "a key's count is its key_share_counts count",
            )
    for key, point in read.items():
        if key not in counted:
            raise _MalformedError(
                (SERIES_POINTS_MEMBER, point.position, "key"),
                "series_points name only keys key_share_counts counts",
            )


def _check_whole_key_points(
    points: Sequence[Any],
    listed: Sequence[Any],
    cells: Sequence[_Cell],
    read: Mapping[KeyPairs, _Point],
) -> None:
    """Refuse a key's point other than the one its shown entries give, when the list
    shows every entry the point counts. The shown entries are then the key's whole
    series in list order, so `_series_points` gives its point by the same tie rules as
    the bound. A key the cut hides entries of is checked only against the shown
    entries, by `_check_points_hold_shown`, since a hidden entry may tie a shown one."""
    by_key: dict[KeyPairs, list[int]] = {}
    for position, cell in enumerate(cells):
        by_key.setdefault(cell[0], []).append(position)
    for key, positions in by_key.items():
        point = read[key]
        if point.count != len(positions):
            continue
        (own,) = _series_points(
            [listed[at] for at in positions], [cells[at] for at in positions]
        )[SERIES_POINTS_MEMBER]
        if own != _plain(points[point.position]):
            raise _MalformedError(
                (SERIES_POINTS_MEMBER, point.position),
                "a key whose entries are all shown has the points they give",
            )


def _read_point(
    point: object, position: int, bound: FieldBound
) -> tuple[KeyPairs, _Point]:
    """One key's points read and checked on their own: its members, its count, four
    entries of its key, its first and latest periods bounding the four periods and its
    lowest and highest measures bounding the four measures."""
    assert bound.series is not None and bound.measure is not None
    loc = (SERIES_POINTS_MEMBER, position)
    if not isinstance(point, Mapping) or set(point) != _SERIES_POINT_MEMBERS:
        raise _MalformedError(
            loc, f"a key's points state {', '.join(sorted(_SERIES_POINT_MEMBERS))}"
        )
    key = _key(point["key"], (*loc, "key"))
    count = _count(point["count"], (*loc, "count"))
    entries = [point[entry] for entry in SERIES_POINT_ENTRIES]
    try:
        cells = _series_cells(
            entries, SERIES_POINTS_MEMBER, bound.measure, bound.series
        )
    except _MalformedError as exc:
        _, at, *rest = exc.loc
        assert isinstance(at, int)
        raise _MalformedError(
            (*loc, SERIES_POINT_ENTRIES[at], *rest), exc.message
        ) from None
    if cells is None or any(cell[0] != key for cell in cells):
        raise _MalformedError(loc, "a key's points are entries of that key")
    if count < len({_key_token(entry) for entry in entries}):
        raise _MalformedError(
            (*loc, "count"), "a key's count is at least its distinct points"
        )
    periods = [cell[1] for cell in cells]
    values = [cell[2] for cell in cells]
    if min(periods) != periods[0] or max(periods) != periods[1]:
        raise _MalformedError(
            loc, "a key's first and latest periods bound its points' periods"
        )
    if min(values) != values[2] or max(values) != values[3]:
        raise _MalformedError(
            loc, "a key's lowest and highest measures bound its points' measures"
        )
    return key, _Point(position=position, count=count, entries=entries, cells=cells)


def _check_points_hold_shown(
    listed: Sequence[Any],
    cells: Sequence[_Cell],
    read: Mapping[KeyPairs, _Point],
    bound: FieldBound,
) -> None:
    """Refuse points no cut of the list could give, in one pass over the shown
    entries: a shown entry of another shape than the points' entries, or outside its
    key's first and latest periods or its lowest and highest measures; a key counting
    fewer entries than it shows; and a largest measure in magnitude among the points
    other than the largest shown, which a `largest` cut keeps for the list and a
    `key_periods` cut for each key."""
    shown: dict[KeyPairs, int] = {}
    largest: dict[KeyPairs, float] = {}
    for position, (key, period, value) in enumerate(cells):
        point = read[key]
        loc = (SERIES_POINTS_MEMBER, point.position)
        entry = _entry(listed, bound.name, position)
        if any(set(stated) != set(entry) for stated in point.entries):
            raise _MalformedError(loc, f"a key's points are entries of {bound.name}")
        first, latest, lowest, highest = point.cells
        if not (first[1] <= period <= latest[1] and lowest[2] <= value <= highest[2]):
            raise _MalformedError(
                loc, f"a key's points bound every entry {bound.name} shows of it"
            )
        shown[key] = shown.get(key, 0) + 1
        largest[key] = max(largest.get(key, 0.0), abs(value))
    for key, count in shown.items():
        if read[key].count < count:
            raise _MalformedError(
                (SERIES_POINTS_MEMBER, read[key].position, "count"),
                "a key's count is at least the entries shown of it",
            )
    pointed = {
        key: max(abs(point.cells[2][2]), abs(point.cells[3][2]))
        for key, point in read.items()
    }
    if bound.rule == "key_periods":
        for key, size in largest.items():
            if pointed[key] != size:
                raise _MalformedError(
                    (SERIES_POINTS_MEMBER, read[key].position),
                    "a key's largest point in magnitude is its largest share shown",
                )
    elif largest and max(pointed.values()) != max(largest.values()):
        raise _MalformedError(
            (SERIES_POINTS_MEMBER,),
            f"the largest point in magnitude is the largest entry {bound.name} shows",
        )


def _check_rank_blocks(bounded: Mapping[str, Any], within: frozenset[str]) -> None:
    """Refuse a rank's shown blocks unless each shows the ranks its rule gives: the
    first `LIST_CAP` of its count, or, ranked within `within`, the first `LIST_CAP`
    partitions and the ranks `preview_counts` gives each, and unless every shown rank
    falls in a shown block."""
    if "rank_blocks" not in bounded:
        return
    blocks = _cut_list(bounded["rank_blocks"], ("rank_blocks",))
    ranks = _cut_list(bounded.get("entity_ranks", []), ("entity_ranks",))
    per_period = bounded.get("per_period") is True
    by_period: dict[object, list[int]] = {}
    for position in range(len(ranks)):
        period = (
            _period(
                _field(ranks, "entity_ranks", position, "time_period"),
                ("entity_ranks", position, "time_period"),
            )
            if per_period
            else None
        )
        by_period.setdefault(period, []).append(position)
    shown = 0
    totals_stated: bool | None = None
    for index, block in enumerate(blocks):
        loc = ("rank_blocks", index)
        if not isinstance(block, Mapping):
            raise _MalformedError(loc, "a rank block is an object")
        block_period = (
            _period(block.get("time_period"), (*loc, "time_period"))
            if per_period
            else None
        )
        positions = by_period.get(block_period, [])
        shown += len(positions)
        totals_stated = _check_rank_totals(block, loc, totals_stated)
        stated = [name for name in _PARTITION_MEMBERS if name in block]
        if not within:
            if stated:
                raise _MalformedError(
                    (*loc, stated[0]),
                    "a rank block of a call ranked within no partition states none",
                    "partition_cut_invalid",
                )
            count = _count(block.get("count"), (*loc, "count"))
            if len(positions) != min(count, LIST_CAP):
                raise _MalformedError(
                    loc,
                    f"a rank block of {count} shows {len(positions)} ranks, not "
                    f"{min(count, LIST_CAP)}",
                    "list_cut_invalid",
                )
            continue
        _check_partitions(block, loc)
        for position, partition in enumerate(block["partitions"]):
            if isinstance(partition, Mapping):
                totals_stated = _check_rank_totals(
                    partition, (*loc, "partitions", position), totals_stated
                )
        _check_partition_ranks(ranks, positions, block, loc, within)
    if shown != len(ranks):
        raise _MalformedError(
            ("entity_ranks",),
            f"{len(ranks) - shown} shown ranks fall in no shown block",
            "list_cut_invalid",
        )


_RANK_TOTALS_MEMBERS = ("ranked_total", "kept_total", "ranked_count", "negative_count")


def _check_rank_totals(
    holder: Mapping[str, Any], loc: tuple[str | int, ...], stated: bool | None
) -> bool:
    """Whether `holder`, a rank block or a partition it shows, states its totals,
    refused unless it states all of `_RANK_TOTALS_MEMBERS` or none, as every block and
    partition before it did (`stated`, `None` for the first): both totals finite
    numbers or both null, the counts integers of at least 0, `negative_count` and the
    holder's `count` within `ranked_count`, and two numeric totals agreeing with the
    counts (`_check_totals_agree`)."""
    present = [name for name in _RANK_TOTALS_MEMBERS if name in holder]
    holds = bool(present)
    if holds and len(present) != len(_RANK_TOTALS_MEMBERS):
        missing = next(name for name in _RANK_TOTALS_MEMBERS if name not in holder)
        raise _MalformedError(
            (*loc, missing),
            f"{', '.join(_RANK_TOTALS_MEMBERS)} are stated together",
            "rank_totals_invalid",
        )
    if stated is not None and holds != stated:
        raise _MalformedError(
            (*loc, present[0]) if holds else loc,
            "every rank block and shown partition states the rank totals, or none does",
            "rank_totals_invalid",
        )
    if not holds:
        return False
    totals = [holder["ranked_total"], holder["kept_total"]]
    for name, total in zip(("ranked_total", "kept_total"), totals, strict=True):
        if total is not None and (
            isinstance(total, bool)
            or not isinstance(total, int | float)
            or not math.isfinite(total)
        ):
            raise _MalformedError(
                (*loc, name),
                f"{name} is a finite number or null",
                "rank_totals_invalid",
            )
    if (totals[0] is None) != (totals[1] is None):
        raise _MalformedError(
            (*loc, "kept_total"),
            "ranked_total and kept_total are both numbers or both null",
            "rank_totals_invalid",
        )
    counts: dict[str, int] = {}
    for name in ("ranked_count", "negative_count"):
        value = holder[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _MalformedError(
                (*loc, name),
                f"{name} is an integer of at least 0",
                "rank_totals_invalid",
            )
        counts[name] = value
    count = holder.get("count")
    for name, within in (
        ("negative_count", counts["negative_count"]),
        ("count", count),
    ):
        if isinstance(within, int) and within > counts["ranked_count"]:
            raise _MalformedError(
                (*loc, name),
                f"{name} is at most ranked_count, {counts['ranked_count']}",
                "rank_totals_invalid",
            )
    ranked_total, kept_total = totals
    if ranked_total is not None and kept_total is not None:
        _check_totals_agree(
            ranked_total=ranked_total,
            kept_total=kept_total,
            all_kept=isinstance(count, int)
            and not isinstance(count, bool)
            and count == counts["ranked_count"],
            no_negative=counts["negative_count"] == 0,
            loc=loc,
        )
    return True


# The totals are sums a producer computes, possibly in another order or precision than
# `math.fsum`, so two totals over the same ranks may differ in their last bits. A
# relative tolerance absorbs that for large totals and an absolute one for totals
# near 0, where a relative tolerance alone accepts no difference at all.
_TOTALS_REL_TOL = 1e-9
_TOTALS_ABS_TOL = 1e-9


def _totals_close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOTALS_REL_TOL, abs_tol=_TOTALS_ABS_TOL)


def _check_totals_agree(
    *,
    ranked_total: float,
    kept_total: float,
    all_kept: bool,
    no_negative: bool,
    loc: tuple[str | int, ...],
) -> None:
    """Refuse two numeric totals that contradict the counts: `kept_total` other than
    `ranked_total` when every rank is within `limit` (`all_kept`), and `kept_total`
    outside 0 to `ranked_total` when no rank is negative (`no_negative`)."""
    if all_kept and not _totals_close(kept_total, ranked_total):
        raise _MalformedError(
            (*loc, "kept_total"),
            "kept_total equals ranked_total when count equals ranked_count",
            "rank_totals_invalid",
        )
    if no_negative and (
        (kept_total < 0 and not _totals_close(kept_total, 0.0))
        or (kept_total > ranked_total and not _totals_close(kept_total, ranked_total))
    ):
        raise _MalformedError(
            (*loc, "kept_total"),
            "kept_total is within 0 and ranked_total when negative_count is 0",
            "rank_totals_invalid",
        )


def _check_partitions(block: Mapping[str, Any], loc: tuple[str | int, ...]) -> None:
    """Refuse a partitioned block unless it shows its first `LIST_CAP` partitions and
    names its first `LIST_CAP` omitted ones, the two adding to its partition count."""
    for name in _PARTITION_MEMBERS:
        if name not in block:
            raise _MalformedError(
                (*loc, name),
                f"a rank block of a partitioned call states {name}",
                "partition_cut_invalid",
            )
    partitions = _cut_list(block["partitions"], (*loc, "partitions"))
    omitted = _cut_list(block["omitted_partitions"], (*loc, "omitted_partitions"))
    total = _count(block["partition_count"], (*loc, "partition_count"))
    omitted_count = _count(
        block["omitted_partition_count"], (*loc, "omitted_partition_count")
    )
    if len(partitions) != min(total, LIST_CAP):
        raise _MalformedError(
            (*loc, "partitions"),
            f"a rank block of {total} partitions shows {len(partitions)}, not "
            f"{min(total, LIST_CAP)}",
            "partition_cut_invalid",
        )
    if total != len(partitions) + omitted_count:
        raise _MalformedError(
            (*loc, "partition_count"),
            f"partition_count is {total}, not the {len(partitions)} shown and "
            f"{omitted_count} omitted",
            "partition_cut_invalid",
        )
    if len(omitted) != min(omitted_count, LIST_CAP):
        raise _MalformedError(
            (*loc, "omitted_partitions"),
            f"a rank block names {len(omitted)} of {omitted_count} omitted "
            f"partitions, not {min(omitted_count, LIST_CAP)}",
            "partition_cut_invalid",
        )


def _check_partition_ranks(
    ranks: Sequence[Any],
    positions: Sequence[int],
    block: Mapping[str, Any],
    loc: tuple[str | int, ...],
    within: frozenset[str],
) -> None:
    """Refuse a partitioned block's shown ranks unless each falls in a partition it
    shows and each partition shows the ranks `preview_counts` gives it."""
    partitions = block["partitions"]
    sizes: dict[KeyPairs, int] = {}
    for index, partition in enumerate(partitions):
        at = (*loc, "partitions", index)
        if not isinstance(partition, Mapping):
            raise _MalformedError(at, "a partition is an object")
        key = _key(partition.get("key"), (*at, "key"))
        sizes[key] = _count(partition.get("count"), (*at, "count"))
    held: dict[KeyPairs, int] = {}
    for position in positions:
        key = tuple(
            pair
            for pair in _entry_key(ranks, "entity_ranks", position, "entity_key")
            if pair[0] in within
        )
        if key not in sizes:
            raise _MalformedError(
                ("entity_ranks", position),
                "a shown rank falls in no partition its block shows",
                "partition_cut_invalid",
            )
        held[key] = held.get(key, 0) + 1
    expected = preview_counts(list(sizes.values()), LIST_CAP)
    for index, (key, wanted) in enumerate(zip(sizes, expected, strict=True)):
        if held.get(key, 0) != wanted:
            raise _MalformedError(
                (*loc, "partitions", index),
                f"a partition of {sizes[key]} shows {held.get(key, 0)} ranks, not the "
                f"{wanted} a preview of {LIST_CAP} gives it",
                "list_cut_invalid",
            )


def _check_exclusion_counts(exclusion_counts: object) -> None:
    """Refuse a minimal envelope's `exclusion_counts` unless each entry states a
    count of rows of at least 0, as the schema requires."""
    if not _is_list(exclusion_counts):
        raise _MalformedError(
            ("exclusion_counts",),
            "exclusion_counts is a JSON array",
            "envelope_invalid",
        )
    for position, entry in enumerate(exclusion_counts):
        loc = ("exclusion_counts", position, "rows")
        try:
            _row_count(entry.get("rows") if isinstance(entry, Mapping) else None, loc)
        except _MalformedError as exc:
            raise _MalformedError(exc.loc, exc.message, "envelope_invalid") from None


def _check_minimal_warnings(warnings: Sequence[Any], warning_count: object) -> None:
    """Refuse a minimal envelope's warnings unless they are the first `LIST_CAP` of
    `warning_count`, each at most `WARNING_TEXT_CAP` characters."""
    whole = _count(warning_count, ("warning_count",))
    if len(warnings) != min(whole, LIST_CAP):
        raise _MalformedError(
            ("warnings",),
            f"warnings holds {len(warnings)} of {whole}, not {min(whole, LIST_CAP)}",
            "list_cut_invalid",
        )
    for position, warning in enumerate(warnings):
        if not isinstance(warning, str) or len(warning) > WARNING_TEXT_CAP:
            raise _MalformedError(
                ("warnings", position),
                f"a minimal warning is text of at most {WARNING_TEXT_CAP} characters",
                "list_cut_invalid",
            )
