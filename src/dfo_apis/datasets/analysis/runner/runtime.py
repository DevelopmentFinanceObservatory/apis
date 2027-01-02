"""What a verification of an analysis runs with."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

from dfo_apis.datasets.admission.admission import (
    bounded_materialise_slot,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.runner.computing import (
    Permit,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisStores,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.dataset_records.snapshot import stamped_reader

if TYPE_CHECKING:
    from dfo_apis.datasets.execution.deps import Deps


def analysis_stores(current: Deps, *, deps: DefinitionDeps) -> AnalysisStores:
    """The reader is stamped with the facts stamp of `deps`, whether or not `current` is served, so
    a code index read twice in a request cannot split the stores from the roots.
    """
    return AnalysisStores(
        snapshot_reader=stamped_reader(current.snapshot_reader, deps.facts_stamp),
        artifact_store=current.artifact_store,
        recipe_store=current.recipe_store,
        site=current.settings.site,
        now=current.now,
        ledger=current.materialise_ledger,
    )


def analysis_bounds(current: Deps) -> AnalysisBounds:
    settings = current.settings
    return AnalysisBounds(
        max_nodes=settings.analysis_max_nodes,
        max_root_rows=settings.analysis_max_root_rows,
        max_join_rows=settings.analysis_max_join_rows,
    )


def analysis_permit(current: Deps, deps: DefinitionDeps) -> Permit:
    """Reserves a price, which must already be checked against the caller's class cap."""

    def permit(price: Price) -> AbstractContextManager[object]:
        return bounded_materialise_slot(
            current.materialise_ledger,
            charge=price,
            wait_seconds=current.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        )

    return permit
