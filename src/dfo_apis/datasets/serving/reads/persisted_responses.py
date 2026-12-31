from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import cast

from dfo_apis.datasets.models.manifest import (
    CitationModel,
    CitationSource,
)
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.manifests.manifest import healed_citation
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader

logger = logging.getLogger(__name__)


# Logs an output profile recorded without its labels because their graph read failed, with the
# subject, `content_version` and the reason (`LabelsIncomplete`). The next write of that version
# whose read succeeds replaces the profile (`version_store._refresh_labelled_profile`).
PROFILE_LABELS_INCOMPLETE_MARKER = "profile_labels_incomplete"


_RAW_FETCH_GUARD_MARGIN = 1.5
"""The 1.5 margin covers rows added between the exact coverage snapshot and live SDMX fetch.
Coverage is exact for covered StatVars and overestimates `latest` windows or `ContainedIn`-bounded
roles. Admission runs before fetch. The 50% mid-fetch backstop targets genuine response growth.
"""


def raw_fetch_guard(estimate: Estimate, *, floor: int) -> int:
    """Returns `max(floor, ceil(estimate.rows * _RAW_FETCH_GUARD_MARGIN))` for the materialiser's
    mid-fetch row guard and post-fetch ceiling. `floor` covers uncovered requests and calls lacking
    an estimate. A zero estimate can mean missing coverage or a covered request with no data.
    Definition option rerenders use the floor: `refuse_inline_over_ceiling` admits only an estimate
    at or below it."""
    return max(floor, math.ceil(estimate.rows * _RAW_FETCH_GUARD_MARGIN))


def refs_from_resolved_stat_vars(entries: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    """Extracts refs from live or stored `resolved_stat_vars` trace entries. Both materialised and
    stored-rendering paths use this function."""
    return tuple(cast(str, entry["ref"]) for entry in entries)


@dataclass(frozen=True)
class ServeDeps:
    """What materialising a definition and describing the result read."""

    sdmx: SdmxClient
    graph: GraphReader
    materialiser_build: str
    capability_version: str
    # Default mid-fetch row guard. `raw_fetch_guard` scales it to each coverage estimate.
    ceiling: int
    member_concurrency: int
    enrichment: EnrichmentLookup
    # The code index this request reads, used by rendering and manifest assembly.
    code_index: CodeIndex
    # One process-wide rate-table cache shared by materialisations.
    rate_cache: RateTableCache
    # Absolute monotonic deadline for SDMX fetches and every graph read: the citation read and the
    # code label read. `None` means no deadline.
    deadline: float | None = None
    # Supplies the capability limits embedded in manifests. The application passes it explicitly.
    # The default serves direct construction.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)


def bundle_citations(
    citation: CitationModel,
    *,
    options: MintOptions,
    graph: GraphReader,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
) -> tuple[dict[str, CitationSource], bool]:
    """The sources a render of `options` from the recorded version whose citation is `citation`
    cites by ref, and whether the graph reads behind them answered.

    Only a bundle includes documentation and licences. Its sources come from `healed_citation`,
    which fills the stored citation's empty fields with a read within `deadline`. Any other
    rendering cites the stored citation as it is.
    """
    if not options.bundle:
        return citation.sources_by_ref(), True
    healed, complete = healed_citation(
        citation,
        graph=graph,
        deadline=deadline,
        coverage_index=coverage_index,
    )
    return healed.sources_by_ref(), complete
