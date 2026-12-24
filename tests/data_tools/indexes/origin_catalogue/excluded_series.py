"""A catalogue snapshot with single series excluded, as the loader leaves one."""

from collections.abc import Iterable, Mapping
from dataclasses import replace

from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CatalogueSnapshot,
    without_series,
)


def without_excluded(
    snapshot: CatalogueSnapshot, excluded: Mapping[str, Iterable[str]]
) -> CatalogueSnapshot:
    """`snapshot` with each variable of `excluded` taken out of its tables under the provenances
    it maps to (`without_series`). The registry the graph reads admit by is left as it is."""
    pairs = {variable: frozenset(held) for variable, held in excluded.items()}
    return replace(snapshot, tables=without_series(snapshot.tables, pairs), excluded_series=pairs)
