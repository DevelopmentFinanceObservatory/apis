"""Facts the registry supplies for a UN System shape when the graph omits them.

Look up the shape's population type (`undata/<segment>/SERIES-<code>`) in the
registry's `SeriesDeclaration` entries. Other population types and unlisted
UN codes contribute no facts.
"""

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
    """The flow axis of the place in a one-way UN reading: `origin` for finance the place
    provides ("climate-specific financial support provided"), `destination` for finance it
    receives ("gross receipts by developing countries"), by the reading's `population_type`.
    `None` when undeclared."""
    declaration = _declarations().get(population_type or "")
    if declaration is None or declaration.side is None:
        return None
    return _SIDE_AXES[declaration.side]


def declared_measurement_qualifier(shape: ShapeDraft) -> str | None:
    """The `measurementQualifier` of the UN observations ("RealValue" for one at
    constant prices), or `None` when undeclared. The UN variable omits the `measurementQualifier` arc, so the shape's `meas_qual_dcid` stays empty: setting it
    would put a qualifier no member passes into the shape's identity (`spec_build`)."""
    declaration = _declarations().get(shape.pop_type_dcid)
    return None if declaration is None else declaration.measurement_qualifier
