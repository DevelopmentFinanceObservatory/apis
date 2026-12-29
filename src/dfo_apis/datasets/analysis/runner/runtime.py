"""Dependencies for running or checking an analysis."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

from dfo_apis.datasets.admission.admission import (
    bounded_materialise_slot,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.runner.computing import (
    Permit,
    derived_facts_stamp,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisStores,
)
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.dataset_records.snapshot import stamped_reader

if TYPE_CHECKING:
    from dfo_apis.datasets.execution.deps import Deps


def analysis_stores(current: Deps, *, deps: DefinitionDeps | None = None) -> AnalysisStores:
    """What a run over the surface's `Deps` stores its frame and recipe through, reading and
    writing move facts under the facts stamp of `deps`, the request's retrieval view
    (`DefinitionDeps.facts_stamp`), read here as the stores are built, else the stamp of
    `current`'s code index and the bound release. The reader is stamped here whether or not
    `current` is served (`Deps.serving`), and with `deps` the stamp is the one the run's roots
    read, so a code index read twice in a request cannot split them."""
    stamp = deps.facts_stamp if deps is not None else serving_facts_stamp(current.code_index)
    return AnalysisStores(
        snapshot_reader=stamped_reader(current.snapshot_reader, stamp),
        version_writer=current.version_writer,
        artifact_store=current.artifact_store,
        recipe_store=current.recipe_store,
        enrichment=current.enrichment,
        site=current.settings.site,
        now=current.now,
        ledger=current.materialise_ledger,
        facts_stamp=derived_facts_stamp(stamp),
    )


def analysis_bounds(current: Deps) -> AnalysisBounds:
    """The tree-size, root-row and join-row bounds the settings give a run, whether its
    inferred sums read the codes their filters keep, and whether it refuses a derived root on a
    recipe not yet at the canonical form."""
    settings = current.settings
    return AnalysisBounds(
        max_nodes=settings.analysis_max_nodes,
        max_root_rows=settings.analysis_max_root_rows,
        max_join_rows=settings.analysis_max_join_rows,
        sum_selected_codes=settings.analysis_sum_selected_codes,
        refuse_unmigrated_recipes=settings.analysis_refuse_unmigrated_recipes,
    )


def analysis_permit(current: Deps, deps: DefinitionDeps) -> Permit:
    """Reserve bytes while a run reads its root frames, computes and stores its result.
    Use the supplied price (`analysis.run_price`), which refuses past the caller's
    class cap before it gets here."""

    def permit(price: Price) -> AbstractContextManager[object]:
        return bounded_materialise_slot(
            current.materialise_ledger,
            charge=price,
            wait_seconds=current.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        )

    return permit
