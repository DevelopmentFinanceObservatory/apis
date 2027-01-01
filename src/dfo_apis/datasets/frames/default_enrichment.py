"""The enrichment columns a client's frame of a version has by default, chosen from its roles.

`enrichment = "default"` is resolved into `columns` and dropped, so the rendering, its key and the
frame name are those of a request naming the columns. The flow identity is not read: a total over a
role's members binds no role yet still has its flow roles.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, TYPED_ROLES, type_column
from dfo_apis.datasets.frames.party_totals import YEARS_DIMENSION
from dfo_apis.datasets.models.manifest import CoverageModel
from dfo_apis.datasets.models.options import MintOptions

__all__ = [
    "KIND_COLUMNS",
    "coverage_roles",
    "enrichment_columns",
    "resolve_enrichment",
    "with_default_enrichment",
]

KIND_COLUMNS: tuple[str, ...] = ("party_kind", "party_class", "party_whole")


def coverage_roles(coverage: CoverageModel) -> tuple[str, ...]:
    """The coverage dimensions, one per role the frame declares, less the years."""
    return tuple(
        dimension.label for dimension in coverage.dimensions if dimension.label != YEARS_DIMENSION
    )


def enrichment_columns(roles: Collection[str]) -> tuple[str, ...]:
    typed = {type_column(role) for role in roles if role in TYPED_ROLES}
    kinds = KIND_COLUMNS if not PARTY_ROLES.isdisjoint(roles) else ()
    return tuple(sorted({*typed, *kinds}))


def with_default_enrichment(
    columns: Sequence[str] | None, *, roles: Collection[str]
) -> list[str] | None:
    """`None` when both are empty."""
    added = [column for column in enrichment_columns(roles) if column not in (columns or ())]
    if columns is None:
        return added or None
    return [*columns, *added]


def resolve_enrichment(options: MintOptions, *, coverage: CoverageModel) -> MintOptions:
    if options.enrichment is None:
        return options
    columns = with_default_enrichment(options.columns, roles=coverage_roles(coverage))
    return options.model_copy(update={"enrichment": None, "columns": columns})
