from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import cast

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader

logger = logging.getLogger(__name__)


PROFILE_LABELS_INCOMPLETE_MARKER = "profile_labels_incomplete"


_RAW_FETCH_GUARD_MARGIN = 1.5
"""Covers rows added between the coverage snapshot and the live fetch."""


def raw_fetch_guard(estimate: Estimate, *, floor: int) -> int:
    """The mid-fetch row guard and post-fetch ceiling. A zero estimate can mean missing coverage, so
    `floor` applies.
    """
    return max(floor, math.ceil(estimate.rows * _RAW_FETCH_GUARD_MARGIN))


def refs_from_resolved_stat_vars(entries: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    """Used by both the materialised and the stored-rendering path."""
    return tuple(cast(str, entry["ref"]) for entry in entries)


@dataclass(frozen=True)
class ServeDeps:
    """What materialising a definition and describing the result read."""

    sdmx: SdmxClient
    graph: GraphReader
    materialiser_build: str
    capability_version: str
    ceiling: int
    member_concurrency: int
    enrichment: EnrichmentLookup
    code_index: CodeIndex
    rate_cache: RateTableCache
    # Monotonic, bounds SDMX and every graph read. `None` means no deadline.
    deadline: float | None = None
    # The default serves direct construction.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)
