from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    _ROLE_COLUMNS,
    _SERIES_KEY_COLUMNS,
    _code_lookup,
    _codes,
    _dictionary_encode_keys,
    _group_rows,
    _runs,
)
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import _pair_year_masks, _PairYears
from dfo_data_tools.indexes.series_coverage.schema import FACET_COLUMN, VARIABLE_COLUMN, YearHorizon


@dataclass(frozen=True, slots=True, eq=False)
class CoverageRows:
    """The row store of a `CoverageIndex`: the coverage table dictionary-encoded and sorted by
    `(variable, facet_id)` codes (`table`), the code lookups and code columns read off it,
    and each `(variable, facet_id)` pair's OR-ed year masks (`pair_years`)."""

    table: pa.Table
    horizon: YearHorizon
    variable_codes: dict[str, int]
    variable_code_column: np.ndarray
    role_code_columns: dict[Role, np.ndarray]
    facet_codes: dict[str, int]
    facet_ids: pa.Array
    pair_years: _PairYears

    @classmethod
    def from_table(cls, table: pa.Table, horizon: YearHorizon) -> CoverageRows:
        """Dictionary-encodes `table`'s key columns, sorts its rows by `(variable, facet_id)`
        and ORs each pair's year masks into one (`_pair_year_masks`).

        Raises `ValueError` if mask columns differ from `horizon` or a
        `(variable, facet_id, donor, recipient)` key repeats.
        """
        mask_columns = tuple(name for name in table.column_names if name.startswith("year_mask"))
        if mask_columns != horizon.mask_columns:
            raise ValueError(
                f"coverage table carries year-mask columns {list(mask_columns)}, but its "
                f"horizon ({horizon.mask_words} word(s) from {horizon.epoch_year}) names "
                f"{list(horizon.mask_columns)}"
            )
        table = _group_rows(_dictionary_encode_keys(table))
        variable_codes = _code_lookup(table[VARIABLE_COLUMN])
        # Non-decreasing after `_group_rows`, so `_run` finds a variable's rows.
        variable_code_column = _codes(table[VARIABLE_COLUMN])
        # Each row's code on each role column, which `positions` reads.
        role_code_columns = {role: _codes(table[column]) for role, column in _ROLE_COLUMNS.items()}
        facet_codes = _code_lookup(table[FACET_COLUMN])
        facet_ids = cast("pa.DictionaryArray", table[FACET_COLUMN].chunk(0)).dictionary
        pair_years = _pair_year_masks(table, horizon)
        distinct = table.group_by(list(_SERIES_KEY_COLUMNS)).aggregate([]).num_rows
        if distinct != table.num_rows:
            raise ValueError(
                f"coverage table has {table.num_rows - distinct} row(s) repeating a "
                f"(variable, facet_id, donor, recipient) key already present; the building "
                "job writes one row per series"
            )
        return cls(
            table=table,
            horizon=horizon,
            variable_codes=variable_codes,
            variable_code_column=variable_code_column,
            role_code_columns=role_code_columns,
            facet_codes=facet_codes,
            facet_ids=facet_ids,
            pair_years=pair_years,
        )

    def positions(self, variables: Collection[str], bound: BoundRoles) -> np.ndarray:
        """The positions of the rows of `variables` surviving `bound`, in table order.

        Takes each known variable's row positions in code order and keeps those whose
        code on each bound role is one of the role's dcids, read off the role column's
        codes, so only the surviving rows are copied. Unknown variables contribute no
        rows."""
        codes = {self.variable_codes[v] for v in variables if v in self.variable_codes}
        positions = _runs(self.variable_code_column, codes)
        for role, column in _ROLE_COLUMNS.items():
            if role in bound and len(positions):
                encoded = cast("pa.DictionaryArray", self.table[column].chunk(0))
                wanted = pc.is_in(
                    encoded.dictionary, value_set=pa.array(list(bound[role]), pa.string())
                ).to_numpy(zero_copy_only=False)
                hits = wanted[self.role_code_columns[role][positions]]
                positions = positions[np.flatnonzero(hits)]
        return positions
