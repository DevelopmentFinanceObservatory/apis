from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.series_coverage.coverage_types import Role
from dfo_data_tools.indexes.series_coverage.kernels.bits import popcount64
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    ROLE_COLUMNS,
    code_run,
    decode_codes,
    dictionary_codes,
    int_values,
    key_is_in,
    key_values,
)
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import window_words
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    LAST_YEAR_COLUMN,
    MASK_WORD_BITS,
    N_OBS_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    YearHorizon,
)

__all__ = [
    "PairGroup",
    "PairRows",
]


type _GroupRead = tuple[str, str, int | None, int | None]
"""A `(variable, facet_id)` group and the first and last year read of it."""


@dataclass(frozen=True, slots=True)
class PairGroup:
    """One (variable, facet_id)'s rows in a `PairRows`: how many (provider,
    recipient) pairs it includes, the latest of their last years with data, and
    the distinct dcids on each role. A one-role variable's set for the role it
    lacks is empty."""

    variable: str
    facet_id: str
    pair_count: int
    last_year: int
    donors: frozenset[str]
    recipients: frozenset[str]


class PairRows:
    """Stores filtered rows as a dictionary-encoded Arrow table.

    Sorted `(variable, facet_id)` codes keep groups contiguous. `groups`
    summarises them. Other lookups read one group, found by binary search the first time
    it is read and kept for as long as these rows are. So are each group's year span and row
    count, and its members in the years last read, which the steps of one answer ask for again.
    """

    def __init__(
        self,
        table: pa.Table,
        *,
        horizon: YearHorizon,
        variable_codes: Mapping[str, int],
        facet_codes: Mapping[str, int],
    ) -> None:
        """`variable_codes`/`facet_codes` map each value to its code in the
        `CoverageIndex` table's `variable`/`facet_id` dictionaries,
        which `table` (a filter's output) keeps unchanged."""
        self._table = table
        self._horizon = horizon
        self._variable_codes = variable_codes
        self._facet_codes = facet_codes
        self._excluding: dict[tuple[Role, frozenset[str]], PairRows] = {}
        self._group_rows: dict[tuple[int, int], slice | None] = {}
        self._with_data: dict[_GroupRead, int] = {}
        self._spans: dict[_GroupRead, tuple[int, int] | None] = {}
        # Only the latest years per group and role: a read of every year in turn would pile up.
        self._members: dict[tuple[str, str, bool], tuple[_GroupRead, frozenset[str]]] = {}

    @property
    def num_rows(self) -> int:
        return self._table.num_rows

    def excluding(self, *, role: Role, dcids: frozenset[str]) -> PairRows:
        """These rows without those binding one of `dcids` on `role`, kept in the same
        sorted order, so every lookup reads only the remaining rows. Each `(role, dcids)`
        filters the table once. Later calls reuse it."""
        if not dcids or self._table.num_rows == 0:
            return self
        key = (role, dcids)
        if (kept := self._excluding.get(key)) is None:
            mask = pc.invert(key_is_in(self._table[ROLE_COLUMNS[role]], dcids))
            kept = self._excluding[key] = PairRows(
                self._table.filter(mask).combine_chunks(),
                horizon=self._horizon,
                variable_codes=self._variable_codes,
                facet_codes=self._facet_codes,
            )
        return kept

    def groups(self) -> list[PairGroup]:
        """One `PairGroup` per (variable, facet_id) these rows include, in
        (variable, facet_id) order. The distinct-dcid sets are computed on
        the dictionary indices and decoded once per distinct value."""
        if self._table.num_rows == 0:
            return []
        donor = cast("pa.DictionaryArray", self._table[DONOR_COLUMN].chunk(0))
        recipient = cast("pa.DictionaryArray", self._table[RECIPIENT_COLUMN].chunk(0))
        keyed = pa.table(
            {
                VARIABLE_COLUMN: self._table[VARIABLE_COLUMN],
                FACET_COLUMN: self._table[FACET_COLUMN],
                DONOR_COLUMN: donor.indices,
                RECIPIENT_COLUMN: recipient.indices,
                LAST_YEAR_COLUMN: self._table[LAST_YEAR_COLUMN],
            }
        )
        grouped = (
            keyed.group_by([VARIABLE_COLUMN, FACET_COLUMN], use_threads=False)
            .aggregate(
                (
                    (DONOR_COLUMN, "distinct"),
                    (RECIPIENT_COLUMN, "distinct"),
                    (LAST_YEAR_COLUMN, "max"),
                    (LAST_YEAR_COLUMN, "count"),
                )
            )
            .combine_chunks()
        )
        # Arrow's `group_by` states no output order. The index's dictionaries are sorted
        # (`_dictionary_encode_keys`), so ordering by codes orders by value.
        grouped = grouped.take(
            np.lexsort(
                (
                    dictionary_codes(grouped[FACET_COLUMN]),
                    dictionary_codes(grouped[VARIABLE_COLUMN]),
                )
            )
        )
        donor_names = cast("list[str]", donor.dictionary.to_pylist())
        recipient_names = cast("list[str]", recipient.dictionary.to_pylist())
        donor_ids = cast("list[list[int]]", grouped[f"{DONOR_COLUMN}_distinct"].to_pylist())
        recipient_ids = cast("list[list[int]]", grouped[f"{RECIPIENT_COLUMN}_distinct"].to_pylist())
        return [
            PairGroup(
                variable=variable,
                facet_id=facet_id,
                pair_count=count,
                last_year=last_year,
                donors=frozenset(donor_names[i] for i in donors) - {ABSENT_ENTITY},
                recipients=frozenset(recipient_names[i] for i in recipients) - {ABSENT_ENTITY},
            )
            for variable, facet_id, count, last_year, donors, recipients in zip(
                key_values(grouped[VARIABLE_COLUMN]),
                key_values(grouped[FACET_COLUMN]),
                int_values(grouped[f"{LAST_YEAR_COLUMN}_count"]),
                int_values(grouped[f"{LAST_YEAR_COLUMN}_max"]),
                donor_ids,
                recipient_ids,
                strict=True,
            )
        ]

    @cached_property
    def _views(self) -> _RowViews:
        """Zero-copy numpy views over Arrow buffers. A buffer that requires a
        copy raises, avoiding row-sized allocations.
        """
        return _RowViews(
            variables=dictionary_codes(self._table[VARIABLE_COLUMN]),
            facets=dictionary_codes(self._table[FACET_COLUMN]),
            donors=dictionary_codes(self._table[DONOR_COLUMN]),
            recipients=dictionary_codes(self._table[RECIPIENT_COLUMN]),
            n_obs=self._table[N_OBS_COLUMN].chunk(0).to_numpy(),
            year_masks=tuple(
                self._table[name].chunk(0).to_numpy() for name in self._horizon.mask_columns
            ),
            donor_dictionary=cast(
                "pa.DictionaryArray", self._table[DONOR_COLUMN].chunk(0)
            ).dictionary,
            recipient_dictionary=cast(
                "pa.DictionaryArray", self._table[RECIPIENT_COLUMN].chunk(0)
            ).dictionary,
        )

    def _group(self, variable: str, facet_id: str) -> slice | None:
        """Returns a row slice or `None`. Sorted codes bound each group with four binary
        searches in O(log rows). Each pair of codes is searched once and later calls reuse
        the slice, so the storage follows the groups read, not the rows.
        """
        variable_code = self._variable_codes.get(variable)
        facet_code = self._facet_codes.get(facet_id)
        if variable_code is None or facet_code is None or self._table.num_rows == 0:
            return None
        key = (variable_code, facet_code)
        if key not in self._group_rows:
            views = self._views
            low, high = code_run(views.variables, variable_code)
            start, stop = code_run(views.facets[low:high], facet_code)
            self._group_rows[key] = slice(low + start, low + stop) if start < stop else None
        return self._group_rows[key]

    def _counts(self, rows: slice, *, first_year: int | None, last_year: int | None) -> np.ndarray:
        """Each of `rows`' `n_obs`, the years with data, counted inside `[first_year,
        last_year]` as well as this lookup's window."""
        views = self._views
        if first_year is None and last_year is None:
            return views.n_obs[rows]
        wmasks = window_words(self._horizon, first_year=first_year, last_year=last_year)
        counts = popcount64(views.year_masks[0][rows] & wmasks[0])
        for word, wmask in zip(views.year_masks[1:], wmasks[1:], strict=True):
            counts += popcount64(word[rows] & wmask)
        return counts

    def pairs(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> list[tuple[str | None, str | None, int]]:
        """`(donor, recipient, n_obs)` for every row of one (variable,
        facet_id), in row order, with `None` for the role a one-role
        variable lacks. `n_obs` counts only the years inside `[first_year,
        last_year]` as well as this lookup's window, and is 0 when a row
        has no observations in the requested range. Every pair row remains
        listed."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return []
        views = self._views
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        return [
            (donor or None, recipient or None, n_obs)
            for donor, recipient, n_obs in zip(
                decode_codes(views.donor_dictionary, views.donors[rows]),
                decode_codes(views.recipient_dictionary, views.recipients[rows]),
                cast("list[int]", counts.tolist()),
                strict=True,
            )
        ]

    def n_obs(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """Summed `n_obs` over every row of one (variable, facet_id),
        counted inside `[first_year, last_year]` as well as this lookup's window."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return 0
        return int(self._counts(rows, first_year=first_year, last_year=last_year).sum())

    def rows_with_data(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """Count pair rows for `variable` and `facet_id` with at least one year
        inside `[first_year, last_year]` and the lookup's window. Uses the year
        masks without decoding the keys.
        """
        read = (variable, facet_id, first_year, last_year)
        if (found := self._with_data.get(read)) is None:
            rows = self._group(variable, facet_id)
            found = self._with_data[read] = (
                0
                if rows is None
                else int(
                    np.count_nonzero(self._counts(rows, first_year=first_year, last_year=last_year))
                )
            )
        return found

    def max_n_obs(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """The largest one row's `n_obs` among one (variable, facet_id)'s rows, counted
        inside `[first_year, last_year]` as well as this lookup's window. 0 with no
        row."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return 0
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        return int(counts.max()) if counts.size else 0

    def year_span(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> tuple[int, int] | None:
        """The earliest and latest years any row of one (variable, facet_id) has data inside
        `[first_year, last_year]` as well as this lookup's window; None with no data."""
        read = (variable, facet_id, first_year, last_year)
        if read not in self._spans:
            self._spans[read] = self._year_span(*read)
        return self._spans[read]

    def _year_span(
        self, variable: str, facet_id: str, first_year: int | None, last_year: int | None
    ) -> tuple[int, int] | None:
        rows = self._group(variable, facet_id)
        if rows is None:
            return None
        wmasks = window_words(self._horizon, first_year=first_year, last_year=last_year)
        words = [
            int(np.bitwise_or.reduce(masks[rows] & wmask)) if rows.stop > rows.start else 0
            for masks, wmask in zip(self._views.year_masks, wmasks, strict=True)
        ]
        occupied = [index for index, word in enumerate(words) if word]
        if not occupied:
            return None
        first_word, last_word = occupied[0], occupied[-1]
        lowest = (words[first_word] & -words[first_word]).bit_length() - 1
        highest = words[last_word].bit_length() - 1
        epoch = self._horizon.epoch_year
        return (
            epoch + MASK_WORD_BITS * first_word + lowest,
            epoch + MASK_WORD_BITS * last_word + highest,
        )

    def members_with_data(
        self,
        *,
        variable: str,
        facet_id: str,
        member_is_donor: bool,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> frozenset[str]:
        """The distinct dcids on one role (the provider with `member_is_donor`, else the
        recipient) among one (variable, facet_id)'s rows with an observation inside
        `[first_year, last_year]`, decoding only those distinct codes."""
        read = (variable, facet_id, first_year, last_year)
        latest = self._members.get((variable, facet_id, member_is_donor))
        if latest is not None and latest[0] == read:
            return latest[1]
        rows = self._group(variable, facet_id)
        if rows is None:
            return frozenset()
        views = self._views
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        codes, names = (
            (views.donors[rows], views.donor_dictionary)
            if member_is_donor
            else (views.recipients[rows], views.recipient_dictionary)
        )
        found = frozenset(decode_codes(names, np.unique(codes[counts > 0]))) - {ABSENT_ENTITY}
        self._members[variable, facet_id, member_is_donor] = (read, found)
        return found

    def head_pairs(
        self,
        *,
        variable: str,
        facet_id: str,
        limit: int,
        first_year: int | None = None,
        last_year: int | None = None,
        member_is_donor: bool,
        has_opposite: bool,
        member_sorts_first: bool = True,
        with_data: bool = False,
    ) -> list[tuple[str, str | None, int]]:
        """Returns the first `limit` rows ranked as caller-built role tuples,
        decoding strings only for the returned rows. `with_data` skips rows, or
        summed members, with no observations inside `[first_year, last_year]`
        before the cut.

        `member_is_donor` selects the returned role. With no opposite role,
        rows sharing a member are summed and sorted by member. With both
        roles, `member_sorts_first` selects the primary key, and the role a
        one-role variable lacks reads as a `None` opposite. Sorted dictionary
        codes preserve string order, so each group needs one numpy sort.
        """
        rows = self._group(variable, facet_id)
        if rows is None:
            return []
        views = self._views
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        if member_is_donor:
            member_codes, opposite_codes = views.donors[rows], views.recipients[rows]
            member_names, opposite_names = views.donor_dictionary, views.recipient_dictionary
        else:
            member_codes, opposite_codes = views.recipients[rows], views.donors[rows]
            member_names, opposite_names = views.recipient_dictionary, views.donor_dictionary

        if not has_opposite:
            head_codes, inverse = np.unique(member_codes, return_inverse=True)
            summed = np.zeros(head_codes.size, dtype=np.int64)
            np.add.at(summed, inverse, counts)
            if with_data:
                head_codes, summed = head_codes[summed > 0], summed[summed > 0]
            return [
                (name, None, n)
                for name, n in zip(
                    decode_codes(member_names, head_codes[:limit]),
                    cast("list[int]", summed[:limit].tolist()),
                    strict=True,
                )
            ]

        if with_data:
            kept = counts > 0
            member_codes, opposite_codes, counts = (
                member_codes[kept],
                opposite_codes[kept],
                counts[kept],
            )
        primary, secondary = (
            (member_codes, opposite_codes) if member_sorts_first else (opposite_codes, member_codes)
        )
        order = np.lexsort((secondary, primary))[:limit]
        return [
            (member_name, opposite_name or None, n)
            for member_name, opposite_name, n in zip(
                decode_codes(member_names, member_codes[order]),
                decode_codes(opposite_names, opposite_codes[order]),
                cast("list[int]", counts[order].tolist()),
                strict=True,
            )
        ]

    def pair_year_counts(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
        member_is_donor: bool,
        has_opposite: bool,
    ) -> list[tuple[str, str | None, tuple[tuple[int, int], ...]]]:
        """Each row of one (variable, facet_id) with data inside `[first_year, last_year]`
        as well as this lookup's window, keyed as `head_pairs` keys it, with each year
        it has data in and the observations there, ascending: one a row, summed over the
        rows sharing a member when there is no opposite role, as a one-year `head_pairs`
        window counts them. Unordered, and read in one pass over the rows' year masks."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return []
        views = self._views
        wmasks = window_words(self._horizon, first_year=first_year, last_year=last_year)
        words = np.stack(
            [masks[rows] & wmask for masks, wmask in zip(views.year_masks, wmasks, strict=True)],
            axis=1,
        )
        # Bit `b` of word `w` marks year `epoch_year + 64 * w + b`: little-endian bytes
        # unpacked least significant bit first keep that order.
        bits = np.unpackbits(words.astype("<u8").view(np.uint8), axis=1, bitorder="little")
        held = np.flatnonzero(bits.any(axis=0))
        counts = bits[:, held].astype(np.int64)
        if member_is_donor:
            member_codes, opposite_codes = views.donors[rows], views.recipients[rows]
            member_names, opposite_names = views.donor_dictionary, views.recipient_dictionary
        else:
            member_codes, opposite_codes = views.recipients[rows], views.donors[rows]
            member_names, opposite_names = views.recipient_dictionary, views.donor_dictionary
        if not has_opposite:
            member_codes, inverse = np.unique(member_codes, return_inverse=True)
            summed = np.zeros((member_codes.size, held.size), dtype=np.int64)
            np.add.at(summed, inverse, counts)
            counts = summed
        kept = counts.any(axis=1)
        years = (self._horizon.epoch_year + held).tolist()
        by_row = [
            tuple((years[i], int(row[i])) for i in np.flatnonzero(row)) for row in counts[kept]
        ]
        opposites = (
            decode_codes(opposite_names, opposite_codes[kept])
            if has_opposite
            else [""] * len(by_row)
        )
        return [
            (member, opposite or None, year_counts)
            for member, opposite, year_counts in zip(
                decode_codes(member_names, member_codes[kept]), opposites, by_row, strict=True
            )
        ]


@dataclass(frozen=True, slots=True)
class _RowViews:
    """`PairRows`' numpy views over its table's buffers, and the provider and
    recipient dictionaries (Arrow arrays, decoded per returned code)."""

    variables: np.ndarray
    facets: np.ndarray
    donors: np.ndarray
    recipients: np.ndarray
    n_obs: np.ndarray
    year_masks: tuple[np.ndarray, ...]
    donor_dictionary: pa.Array
    recipient_dictionary: pa.Array
