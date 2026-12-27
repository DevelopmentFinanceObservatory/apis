"""Store real versions for maintenance tests without starting an HTTP service."""

from dataclasses import replace
from typing import Any

from dfo_apis.datasets.models.definition import CanonicalDefinition
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.serving.heads.kinds.spec_id import mint_spec_id
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from tests.apis.datasets._app_factories import mint_deps
from tests.apis.datasets._release_doubles import bound_index
from tests.apis.datasets.support.fixtures import FakeDatasetStore


def recording_dependencies(
    *, store, artifacts, graph, transport, coverage, code_index=None
) -> MintDeps:
    # The snapshot test seeds its own spec row after the version has been written.
    specs = FakeDatasetStore()
    deps = mint_deps(
        registry=LiveSpecRegistry(store=specs),
        spec_reader=LiveSpecReader(store=specs),
        graph=graph,
        sdmx=SdmxClient(base_url="https://datacommons.one.org/core/api", transport=transport),
        artifact_store=artifacts,
        coverage=coverage,
        code_index=code_index,
        version_writer=LiveVersionRecordWriter(store=store),
    )
    return replace(
        deps, snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    )


def mint_record(deps: MintDeps, *, spec_id: str, sidecar: dict, options: dict) -> dict[str, Any]:
    with bound_index(deps.code_index):
        manifest = mint_spec_id(
            spec_id=spec_id,
            definition=CanonicalDefinition.model_validate(sidecar),
            scope=None,
            options=MintOptions.model_validate(options),
            deps=deps,
        )
    return manifest.model_dump(mode="json", exclude_none=True)
