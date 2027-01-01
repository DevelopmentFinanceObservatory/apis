"""Facts the registry supplies for a UN System shape when the graph omits them."""

from __future__ import annotations

import functools
from collections.abc import Mapping

from dfo_apis.search.families.shape import ShapeDraft
from dfo_data_tools.indexes.origin_catalogue.tables.registry import (
    SeriesDeclaration,
    SeriesSide,
    load_registry,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

_SIDE_AXES: Mapping[SeriesSide, RoleAxis] = {"provider": "origin", "recipient": "destination"}


@functools.cache
def _declarations() -> Mapping[str, SeriesDeclaration]:
    return load_registry().series_declarations()


def declared_side(population_type: str | None) -> RoleAxis | None:
    """`origin` for finance the place provides, `destination` for finance it receives."""
    declaration = _declarations().get(population_type or "")
    if declaration is None or declaration.side is None:
        return None
    return _SIDE_AXES[declaration.side]


def declared_measurement_qualifier(shape: ShapeDraft) -> str | None:
    """Not set on the shape, as it would put a qualifier no member passes into its identity."""
    declaration = _declarations().get(shape.pop_type_dcid)
    return None if declaration is None else declaration.measurement_qualifier
