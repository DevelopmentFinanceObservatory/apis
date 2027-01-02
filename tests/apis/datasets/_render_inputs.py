from __future__ import annotations

from datetime import UTC, datetime

from dfo_apis.datasets.frames.move_facts import coverage_key, facts_stamp
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from tests.apis.datasets._graph_doubles import FakeMintGraphReader

PREPARED_AT = datetime(2026, 10, 4, 9, 0, tzinfo=UTC)
SITE = PublicSiteSettings(public_site_url="https://site.example")
ENRICHMENT = EnrichmentLookup(FakeMintGraphReader())


def serving_facts_stamp(index: CodeIndex) -> str:
    return facts_stamp(index, coverage_key(current_release()))
