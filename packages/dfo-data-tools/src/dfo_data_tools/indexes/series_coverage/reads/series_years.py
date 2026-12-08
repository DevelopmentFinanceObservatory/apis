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
    FACET_COLUMN,
    MASK_WORD_BITS,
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
class SeriesYears:
    """The observation group a read serves and the years each serves (`CoverageIndex.series_years`).

    One entry per `(variable, recipient, donor)` observation group, in one order: `masks` has its
    `(series, mask_words)` uint64 year masks on the index's horizon, and `key_rows` its
    key columns, which `keys` decodes. `variables` maps each variable to the facets its
    kept rows sit in, before `latest` reduces them.
    """

    masks: np.ndarray
    key_rows: pa.Table
    variables: Mapping[str, KeptFacets]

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
    `masks` and the position in `rows` of its first row (`firsts`)."""

    rows: pa.Table
    masks: np.ndarray
    firsts: np.ndarray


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
