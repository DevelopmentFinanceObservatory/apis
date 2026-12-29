"""Builds and describes a mint over test doubles, with the dependencies a mint door supplies."""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads.persisted_responses import (
    ServeDeps,
)
from dfo_apis.datasets.serving.reads.serve import (
    DescribedVersion,
    build_version,
    describe_version,
)
from dfo_apis.datasets.wire.records.versions import BuildStart
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.facets.candidates import CollectionFacetProbe
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.ceiling import DEFAULT_SYNC_CEILING_ROWS
from tests.apis.datasets._artifact_doubles import FakeArtifactStore


def prewrite(
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    sdmx: SdmxClient,
    precomputed_probe: CollectionFacetProbe | None = None,
) -> DescribedVersion:
    """`build_version` then `describe_version` for `requests` under a fixture definition,
    reading `graph` and `sdmx` and storing into a fake artifact store, without documentation.
    `precomputed_probe` is the probe a mint door makes before the build."""
    stored = StoredDefinition(
        spec_id="spec_fixture",
        schema_version=1,
        identity={},
        identity_bytes=b"{}",
        identity_digest="sha256:fixture",
    )
    deps = ServeDeps(
        sdmx=sdmx,
        graph=graph,
        artifact_store=FakeArtifactStore(),
        materialiser_build="build-1",
        capability_version="cap-1",
        ceiling=DEFAULT_SYNC_CEILING_ROWS,
        member_concurrency=2,
        enrichment=EnrichmentLookup(graph),
        code_index=get_index(),
        rate_cache=RateTableCache(),
        settings=DatasetsBuildSettings(),
    )
    built = build_version(
        stored=stored,
        requests=requests,
        deps=deps,
        ceiling=DEFAULT_SYNC_CEILING_ROWS,
        start=BuildStart(read_at=utc_now()),
        precomputed_probe=precomputed_probe,
    )
    return describe_version(built, stored=stored, requests=requests, deps=deps, documented=False)
