from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.series_coverage.coverage_types import Role
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    ROLE_COLUMNS,
    decode_codes,
    dictionary_codes,
    key_is_in,
    key_values,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    DONOR_COLUMN,
    FACET_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)


def served_row_mask(
    rows: pa.Table,
    served: Iterable[tuple[str, str, str | None, str | None]],
    *,
    variable_codes: Mapping[str, int],
    facet_codes: Mapping[str, int],
) -> np.ndarray:
    """Whether each of `rows` matches a `served` pattern. A pattern naming no role tests
    one combined (variable, facet) code per row; a pattern naming a recipient, or a
    recipient and a provider, also tests those rows' dcids."""
    width = len(facet_codes) + 1
    any_pair: list[int] = []
    by_pair: set[tuple[int, str | None, str | None]] = set()
    for variable, facet_id, recipient, donor in served:
        variable_code = variable_codes.get(variable)
        facet_code = facet_codes.get(facet_id)
        if variable_code is None or facet_code is None:
            continue
        key = variable_code * width + facet_code
        if recipient is None and donor is None:
            any_pair.append(key)
        else:
            by_pair.add((key, recipient, donor))
    rows = rows.combine_chunks()
    keys = dictionary_codes(rows[VARIABLE_COLUMN]).astype(np.int64) * width + dictionary_codes(
        rows[FACET_COLUMN]
    ).astype(np.int64)
    mask = np.isin(keys, np.array(any_pair, dtype=np.int64))
    if by_pair:
        recipients = key_values(rows[RECIPIENT_COLUMN])
        donors = key_values(rows[DONOR_COLUMN])
        for row, key in enumerate(keys.tolist()):
            if mask[row]:
                continue
            mask[row] = any(
                (key, recipient, donor) in by_pair
                for recipient in (recipients[row], None)
                for donor in (donors[row], None)
            )
    return mask


def excluded_row_mask(
    rows: pa.Table, excluded: Iterable[tuple[str, Role, str]], *, variable_codes: Mapping[str, int]
) -> np.ndarray:
    """Whether each of `rows` binds, for its variable, an `excluded` dcid on that role.
    Each role's dictionary is tested once per variable naming it, into a table of
    `(variable, dictionary entry)` hits that every row then reads in one lookup."""
    by_role: dict[Role, dict[int, set[str]]] = {}
    for variable, role, dcid in excluded:
        if (code := variable_codes.get(variable)) is not None:
            by_role.setdefault(role, {}).setdefault(code, set()).add(dcid)
    mask = np.zeros(rows.num_rows, dtype=bool)
    if not by_role or rows.num_rows == 0:
        return mask
    rows = rows.combine_chunks()
    variables = dictionary_codes(rows[VARIABLE_COLUMN]).astype(np.int64)
    for role, by_variable in by_role.items():
        column = rows[ROLE_COLUMNS[role]]
        chunk = column.chunk(0) if column.num_chunks == 1 else None
        if chunk is None or not pa.types.is_dictionary(chunk.type) or chunk.null_count:
            for code, dcids in by_variable.items():
                hit = (
                    key_is_in(column, dcids)
                    .fill_null(pa.scalar(False))
                    .to_numpy(zero_copy_only=False)
                )
                mask |= (variables == code) & hit
            continue
        encoded = cast("pa.DictionaryArray", chunk)
        # Each excluded variable's row in `hits`, -1 for a variable excluding nothing here.
        slot = np.full(max(int(variables.max()), *by_variable) + 1, -1, dtype=np.int64)
        hits = np.zeros((len(by_variable), len(encoded.dictionary)), dtype=bool)
        for i, (code, dcids) in enumerate(by_variable.items()):
            slot[code] = i
            hits[i] = pc.is_in(
                encoded.dictionary, value_set=pa.array(sorted(dcids), pa.string())
            ).to_numpy(zero_copy_only=False)
        row_slots = slot[variables]
        named = np.flatnonzero(row_slots >= 0)
        entries = encoded.indices.to_numpy(zero_copy_only=False)
        mask[named] |= hits[row_slots[named], entries[named]]
    return mask


def admitted_row_mask(rows: pa.Table, admits: Callable[[str, str], bool]) -> np.ndarray:
    """Whether `admits` admits each of `rows`' variable and facet, asked once per
    distinct pair."""
    rows = rows.combine_chunks()
    variable_column = cast("pa.DictionaryArray", rows[VARIABLE_COLUMN].chunk(0))
    facet_column = cast("pa.DictionaryArray", rows[FACET_COLUMN].chunk(0))
    width = len(facet_column.dictionary)
    keys = dictionary_codes(rows[VARIABLE_COLUMN]).astype(np.int64) * width + dictionary_codes(
        rows[FACET_COLUMN]
    )
    pairs = np.unique(keys)
    variables = decode_codes(variable_column.dictionary, pairs // width)
    facets = decode_codes(facet_column.dictionary, pairs % width)
    admitted = [
        int(key)
        for key, variable, facet in zip(pairs.tolist(), variables, facets, strict=True)
        if admits(variable, facet)
    ]
    return np.isin(keys, np.array(admitted, dtype=np.int64))
