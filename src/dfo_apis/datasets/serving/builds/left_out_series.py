"""The series that a `latest` read leaves out of the one year it serves, each with its last year.

`coverage.held_back` counts them all, and `resolved_periods.left_out` names the first `LISTED`, those
with the newest last year first, less those of a variable that served nothing, which it names itself.
Both leave out the group totals that the definition leaves out.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import array_kernel

from dfo_apis.datasets.versions.manifests.coverage import LatestServedFacts, groups_left_out
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.party_kinds import party_kind_of
from dfo_data_tools.indexes.series_coverage.coverage_types import MissingYear, Role
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import decode_codes
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.run.served_rows import bare_stat_var_ref
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis

LISTED = 100
_ROLES: tuple[tuple[Role, str], ...] = (("donor", DONOR_COLUMN), ("recipient", RECIPIENT_COLUMN))
# No graph name has it, and it sorts first, so joined names sort as their tuples do.
_JOIN = "\0"
_SORTED_AT_ONCE = 65_536


@dataclass(frozen=True)
class SeriesLeftOut:
    """A series by the `refs` that tell it from the others the definition reads."""

    refs: tuple[str, ...]
    last_year: int


@dataclass(frozen=True)
class LeftOut:
    counted: MissingYear | None = None
    listed: tuple[SeriesLeftOut, ...] = ()


NONE_LEFT_OUT: Final = LeftOut()


def series_left_out(
    result: LatestServedFacts,
    *,
    requests: Sequence[MaterialisationRequest],
    index: CoverageIndex | None,
    code_index: CodeIndex,
    totals_left_out: bool,
) -> LeftOut:
    """The series that the `latest` read `result` left out. `totals_left_out` says that the
    definition leaves the totals of its open parties out."""
    datasets = functools.cache(lambda variable: code_index.statvar_provenances([variable]))

    def is_total(axis: RoleAxis, party: str, variable: str) -> bool:
        kind = party_kind_of(
            party, axis=axis, parties=code_index.parties, datasets=datasets(variable)
        )
        return kind == "total"

    unserved = pa.array(
        [
            bare_stat_var_ref(each)
            for each, year in result.latest_years.items()
            if year.served is None
        ],
        pa.string(),
    )
    years: list[np.ndarray] = []
    listed: list[SeriesLeftOut] = []
    for groups, selection, names in groups_left_out(result, requests=requests, index=index):
        keys = {name: _encoded(groups.keys[name]) for name in groups.keys.column_names}
        kept = np.ones(len(groups.latest), dtype=bool)
        for role, column in _ROLES if totals_left_out else ():
            name = names[role]
            if name is None or role in selection.bound or not is_party_role(name):
                continue
            if (axis := role_key_axis(name)) is not None:
                kept &= ~_pairs_where(
                    keys[column], keys[VARIABLE_COLUMN], functools.partial(is_total, axis)
                )
        years.append(groups.latest[kept])
        variables = keys[VARIABLE_COLUMN]
        served = ~pc.is_in(variables.dictionary, value_set=unserved).to_numpy(zero_copy_only=False)
        listed += _newest(
            keys,
            groups.latest,
            np.flatnonzero(kept & served[variables.indices.to_numpy()]),
            named=[column for role, column in _ROLES if len(selection.bound.get(role, ())) != 1],
            several=len(requests) > 1,
        )
    latest = np.concatenate(years) if years else np.empty(0, dtype=np.int64)
    if not latest.size:
        return NONE_LEFT_OUT
    listed.sort(key=lambda series: (-series.last_year, series.refs))
    return LeftOut(
        MissingYear(series=latest.size, start_year=int(latest.min()), end_year=int(latest.max())),
        tuple(listed[:LISTED]),
    )


def _encoded(column: pa.ChunkedArray) -> pa.DictionaryArray:
    whole = column.combine_chunks()
    return cast(
        "pa.DictionaryArray",
        whole if pa.types.is_dictionary(whole.type) else pc.dictionary_encode(whole),
    )


def _pairs_where(
    left: pa.DictionaryArray, right: pa.DictionaryArray, holds: Callable[[str, str], bool]
) -> np.ndarray:
    """The rows whose pair of names `holds`, asked once for each pair."""
    width = len(right.dictionary)
    pairs = left.indices.to_numpy().astype(np.int64) * width + right.indices.to_numpy()
    distinct = np.unique(pairs)
    lefts = decode_codes(left.dictionary, distinct // width)
    rights = decode_codes(right.dictionary, distinct % width)
    found = [
        pair for pair, *names in zip(distinct.tolist(), lefts, rights, strict=True) if holds(*names)
    ]
    return np.isin(pairs, found)


def _newest(
    keys: Mapping[str, pa.DictionaryArray],
    latest: np.ndarray,
    rows: np.ndarray,
    *,
    named: Sequence[str],
    several: bool,
) -> list[SeriesLeftOut]:
    """The first `LISTED` series of `rows`, named by the columns `named` and, where there are
    `several` variables or no party to name, by the variable."""
    if rows.size > LISTED:
        rows = rows[latest[rows] >= np.partition(latest[rows], -LISTED)[-LISTED]]

    def text(column: str, part: np.ndarray) -> pa.Array:
        return keys[column].take(part).dictionary_decode().cast(pa.string())

    found: list[SeriesLeftOut] = []
    for start in range(0, rows.size, _SORTED_AT_ONCE):
        part = rows[start : start + _SORTED_AT_ONCE]
        variable = text(VARIABLE_COLUMN, part)
        parties = [
            array_kernel("if_else", array_kernel("equal", each, ABSENT_ENTITY), None, each)
            for each in (text(column, part) for column in named)
        ]
        refs = [*parties, variable] if several or not parties else parties
        joined = array_kernel("binary_join_element_wise", *refs, _JOIN, null_handling="skip")
        joined = array_kernel("if_else", array_kernel("equal", joined, ""), variable, joined)
        table = pa.table({"year": latest[part], "refs": joined})
        first = array_kernel(
            "select_k_unstable",
            table,
            k=LISTED,
            sort_keys=[("year", "descending"), ("refs", "ascending")],
        )
        found += [
            SeriesLeftOut(tuple(row["refs"].split(_JOIN)), row["year"])
            for row in table.take(first).to_pylist()
        ]
    return found
