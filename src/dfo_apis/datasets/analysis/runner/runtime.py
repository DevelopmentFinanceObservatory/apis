"""Dependencies and process-local leases for running or checking an analysis."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING

import cachetools

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.admission.admission import (
    bounded_materialise_slot,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.runner.answers import (
    UNCHECKED_FOR,
)
from dfo_apis.datasets.analysis.runner.computing import (
    Permit,
    derived_facts_stamp,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisPending,
    AnalysisStores,
)
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.codes.analysis import ANALYSIS_STATUSES
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.stores.dataset_records.snapshot import stamped_reader
from dfo_data_tools.platform.wire.problem import ProblemSpec

if TYPE_CHECKING:
    from dfo_apis.datasets.execution.deps import Deps


def classify_analysis_exception(exc: BaseException) -> ProblemSpec | None:
    """An analysis refusal raised outside the routes' refusal handling, at its status, else the
    Datasets refusals."""
    if isinstance(exc, AnalysisRefused):
        return ProblemSpec(
            status=ANALYSIS_STATUSES[exc.refusal.code.value],
            code=exc.refusal.code.value,
            retryable=False,
            detail=exc.refusal.message,
        )
    return classify_datasets_refusal(exc)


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


# The `Retry-After` of a request that joins a run already computing its key.
_JOIN_RETRY_AFTER_S = 5.0

# The most keys of failed checks one process has, the oldest leaving first.
_MOST_FAILED_CHECKS = 4_096


class RunningAnalyses:
    """The request keys this process is computing.

    One instance serves every caller that runs a keyed analysis in the process: the analysis
    door, and the live share slot check (`dfo_apis.presentation.reads.newest_frames`) when the app mounts
    both surfaces. So a key computes once, and every other caller answers pending meanwhile.
    It also has the keys whose run to check a stored answer again failed in the last
    `UNCHECKED_FOR` by `timer`, which answer as stored until then.
    """

    def __init__(self, *, timer: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._keys: set[str] = set()
        self._failed_checks: cachetools.TTLCache[str, bool] = cachetools.TTLCache(
            maxsize=_MOST_FAILED_CHECKS, ttl=UNCHECKED_FOR.total_seconds(), timer=timer
        )

    def note_failed_check(self, key: str) -> None:
        """Let the answer stored under `key` stand for `UNCHECKED_FOR` more."""
        with self._lock:
            self._failed_checks[key] = True

    def check_failed(self, key: str) -> bool:
        """Whether a run to check the answer of `key` again failed in the last `UNCHECKED_FOR`."""
        with self._lock:
            return key in self._failed_checks

    @contextmanager
    def claim(self, key: str) -> Generator[None]:
        """Have `key` while the block runs, and release it however the block ends.

        Raises:
            AnalysisPending: Another request has `key`, with no operations and
                `_JOIN_RETRY_AFTER_S`.
        """
        with self._lock:
            if key in self._keys:
                raise AnalysisPending(operations=(), retry_after_s=_JOIN_RETRY_AFTER_S)
            self._keys.add(key)
        try:
            yield
        finally:
            with self._lock:
                self._keys.discard(key)
