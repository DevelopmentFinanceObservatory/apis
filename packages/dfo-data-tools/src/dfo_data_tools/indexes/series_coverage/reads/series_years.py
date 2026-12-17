from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
import pyarrow as pa

from dfo_data_tools.indexes.series_coverage.kernels.bits import popcount64
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    SERIES_COLUMNS,
    decode_codes,
    dictionary_codes,
    key_values,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    DONOR_COLUMN,
    FACET_COLUMN,
    MASK_WORD_BITS,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    FacetMetadata,
    YearHorizon,
)


@dataclass(frozen=True, slots=True)
class KeptFacets:
    """The facets one variable's kept rows sit in (`SeriesYears.variables`).

    `groups` counts their collapse groups, the distinct `(provenance, method, unit)` of
    their metadata, the grain at which materialise collapses facets
    (`dfo_data_tools.materialise.frames.facet_collapse`) and a per-observation group read elects one group per member.
    """

    facet_ids: frozenset[str]
    groups: int


@dataclass(frozen=True, slots=True)
class FacetYears:
    """Each coverage row a read keeps (`CoverageIndex.series_years` with `with_facets`): its
    `variable`, `facet_id`, `recipient` and `donor` key columns (`rows`, one-chunk dictionary
    columns) and its `(rows, mask_words)` uint64 year `masks`, each the row's years among those
    its observation group serves. A row left with no year is not listed."""

    rows: pa.Table
    masks: np.ndarray
    # The horizon the masks are read on, where the reader states it.
    horizon: YearHorizon | None = None


@dataclass(frozen=True, slots=True)
class SeriesYears:
    """The observation group a read serves and the years each serves (`CoverageIndex.series_years`).

    One entry per `(variable, recipient, donor)` observation group, in one order: `masks` has its
    `(series, mask_words)` uint64 year masks on the index's horizon, and `key_rows` its
    key columns, which `keys` decodes. `variables` maps each variable to the facets its
    kept rows sit in, before `latest` reduces them. `facets` has the read's coverage rows and
    their years where the read asked for them (`FacetYears`).
    """

    masks: np.ndarray
    key_rows: pa.Table
    variables: Mapping[str, KeptFacets]
    facets: FacetYears | None = None

    @property
    def series(self) -> int:
        """How many observation groups the read serves."""
        return int(self.masks.shape[0])

    @property
    def rows(self) -> int:
        """The points the read serves: each observation group's distinct years, summed."""
        return int(popcount64(self.masks).sum())

    def keys(self) -> list[tuple[str, str, str]]:
        """Each observation group's `(variable, recipient, donor)`, in order."""
        columns = (key_values(self.key_rows[column]) for column in SERIES_COLUMNS)
        return list(zip(*columns, strict=True))

    def year_bits(self) -> list[int]:
        """Each observation group's year mask as one integer, word `w` at bit `64 * w`, in order."""
        bits = [0] * self.series
        for word in range(self.masks.shape[1]):
            shift = MASK_WORD_BITS * word
            for i, value in enumerate(self.masks[:, word].tolist()):
                bits[i] |= value << shift
        return bits


@dataclass(frozen=True, slots=True)
class SeriesRead:
    """The one-chunk `rows` an observation group read keeps (`CoverageIndex._series_read`), and per
    `(variable, recipient, donor)` observation group, in key order, its `(series, mask_words)` year
    `masks` and the position in `rows` of its first row (`firsts`). `row_masks` has each row's
    own year masks and `row_keys` its observation group's key (`series_codes`)."""

    rows: pa.Table
    masks: np.ndarray
    firsts: np.ndarray
    row_masks: np.ndarray
    row_keys: np.ndarray


def series_codes(table: pa.Table) -> np.ndarray:
    """One int64 key per row of `table` for its `(variable, recipient, donor)` observation
    group, from its one-chunk dictionary columns. Tables whose columns share dictionaries key
    alike."""
    keys = np.zeros(table.num_rows, dtype=np.int64)
    for column in SERIES_COLUMNS:
        width = len(cast("pa.DictionaryArray", table[column].chunk(0)).dictionary)
        keys = keys * width + dictionary_codes(table[column]).astype(np.int64)
    return keys


def facet_years(read: SeriesRead, found: SeriesYears) -> FacetYears:
    """The coverage rows of `read` with each row's years narrowed to those its observation
    group serves in `found`, which `read` selected (`FacetYears`)."""
    final = series_codes(found.key_rows.combine_chunks()) if found.series else np.empty(0, np.int64)
    order = np.argsort(final, kind="stable")
    ordered = final[order]
    at = np.minimum(np.searchsorted(ordered, read.row_keys), max(len(ordered) - 1, 0))
    hit = ordered[at] == read.row_keys if len(ordered) else np.zeros(len(read.row_keys), bool)
    masks = np.zeros_like(read.row_masks)
    masks[hit] = read.row_masks[hit] & found.masks[order[at[hit]]]
    held = masks.any(axis=1)
    return FacetYears(
        rows=read.rows.select(list(_FACET_KEY_COLUMNS)).filter(pa.array(held)),
        masks=masks[held],
    )


_FACET_KEY_COLUMNS = (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)

type KeptYears = Callable[[str, str], Collection[int] | None]
"""The years a series keeps, given its recipient and donor dcids (`ABSENT_ENTITY` for a role
it does not bind), None for every year it serves (`CoverageIndex.series_years`)."""


def keeping(
    found: SeriesYears, kept_years: KeptYears, *, horizon: YearHorizon
) -> SeriesYears | None:
    """`found` with each observation group's years narrowed to `kept_years`, less the observation group left
    with none. None when none is left."""
    masks = found.masks.copy()
    by_pair: dict[tuple[str, str], np.ndarray | None] = {}
    for i, (_variable, recipient, donor) in enumerate(found.keys()):
        pair = (recipient, donor)
        if pair not in by_pair:
            years = kept_years(recipient, donor)
            by_pair[pair] = (
                None
                if years is None
                else np.array(
                    horizon.masks_from_years(
                        y for y in years if horizon.epoch_year <= y <= horizon.max_year
                    ),
                    dtype=np.uint64,
                )
            )
        if (mask := by_pair[pair]) is not None:
            masks[i] &= mask
    held = masks.any(axis=1)
    if not held.any():
        return None
    return SeriesYears(
        masks=masks[held],
        key_rows=found.key_rows.filter(pa.array(held)),
        variables=found.variables,
    )


def kept_facets(
    rows: pa.Table, *, facet_metadata: Mapping[str, FacetMetadata]
) -> dict[str, KeptFacets]:
    """The facets each variable of one-chunk `rows` sits in (`KeptFacets`)."""
    variable_column = cast("pa.DictionaryArray", rows[VARIABLE_COLUMN].chunk(0))
    facet_column = cast("pa.DictionaryArray", rows[FACET_COLUMN].chunk(0))
    width = len(facet_column.dictionary)
    pairs = np.unique(
        dictionary_codes(rows[VARIABLE_COLUMN]).astype(np.int64) * width
        + dictionary_codes(rows[FACET_COLUMN])
    )
    by_variable: dict[str, set[str]] = {}
    for variable, facet in zip(
        decode_codes(variable_column.dictionary, pairs // width),
        decode_codes(facet_column.dictionary, pairs % width),
        strict=True,
    ):
        by_variable.setdefault(variable, set()).add(facet)
    result: dict[str, KeptFacets] = {}
    for variable, facet_ids in by_variable.items():
        metadata = [facet_metadata.get(f) for f in facet_ids]
        groups = {
            (m.provenance_id, m.measurement_method, m.unit) if m is not None else None
            for m in metadata
        }
        result[variable] = KeptFacets(facet_ids=frozenset(facet_ids), groups=len(groups))
    return result
