"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import httpx
import pytest

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.search.models.terms.statvar import ResolvedStatVars
from dfo_apis.search.scope.composite import served_components, stat_vars
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from tests.apis.datasets import _composite_coverage_doubles as coverage_fixtures
from tests.apis.datasets import _definition_feed as definition_fixture
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._composite_doubles import (
    _PROVIDER,
    _RECIPIENT,
    _identity,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore, _RenderableArtifactStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_mint_composite import _csv_rows, _mint
from tests.apis.datasets.render.test_family_sum_matches_summable import (
    _COMPOSITE_CASES,
)
from tests.apis.datasets.runtime import test_composite_download as download
from tests.apis.datasets.runtime.test_legacy_composite_download import _sdmx_response
from tests.apis.datasets.support.fixtures import FakeDatasetStore


@pytest.mark.parametrize(("identity", "populated"), _COMPOSITE_CASES)
def test_search_states_how_the_mints_time_sum_collapses_every_composite(
    monkeypatch: pytest.MonkeyPatch, identity: dict, populated: download._Populated
):
    """Search's restated StatVar counts (`stat_vars`) serve `sums_components` true on a
    stacked composite and `splices_components` true on the spliced headline, and the mint's sum
    over time collapses each one's components with no `rollup_not_summable` refusal: a
    stacked composite adds them, and the headline serves each year from the one component
    holding it."""
    refused: list[str] = []
    refusal_init = RollupNotSummableError.__init__

    def recording_init(self, *args, axis: str, precondition: str) -> None:
        refused.append(precondition)
        refusal_init(self, *args, axis=axis, precondition=precondition)

    coverage = download._coverage(populated)
    client = _client(
        graph=FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}),
        sdmx_transport=httpx.MockTransport(lambda request: _sdmx_response(populated, request)),
        coverage=coverage,
        artifact_store=FakeArtifactStore(),
        settings=DatasetsBuildSettings.from_env(),
    )
    facts = ScopeFacts(identity_version="spec1", index=get_index(), coverage=coverage.snapshot())
    declaration = get_index().composite(identity["facets"]["provenance"]["ref"])
    assert declaration is not None

    served = stat_vars(
        served_components(identity, facts=facts),
        ResolvedStatVars(member_count=0),
        declaration,
        facts=facts,
    )
    # The client's construction builds exemplar refusals of its own, so the recording
    # starts once it is built.
    monkeypatch.setattr(RollupNotSummableError, "__init__", recording_init)
    minted = _mint(
        client, identity=identity, options={"groupby": {"by": ["time_period"], "op": "sum"}}
    )

    assert (served.sums_components, served.splices_components) == (
        declaration.kind == "stacked",
        declaration.kind == "spliced",
    )
    assert minted.status_code == 200, minted.text
    assert refused == []


def test_a_time_sum_of_the_headline_serves_each_year_from_the_component_holding_it():
    """Net flows hold 100 and grant equivalents 90 in every year from 2012 to 2022. The
    headline keeps net flows to 2017 and grant equivalents from 2018, so its sum over time
    is one line per year of the window, each year valued as its own component."""
    populated = coverage_fixtures._spliced_headline()
    artifacts = FakeArtifactStore()
    client = _client(
        graph=FakeMintGraphReader(labels={_PROVIDER: "France"}),
        sdmx_transport=httpx.MockTransport(lambda request: _sdmx_response(populated, request)),
        coverage=download._coverage(populated),
        artifact_store=artifacts,
        settings=DatasetsBuildSettings.from_env(),
    )

    minted = _mint(
        client,
        identity=coverage_fixtures._headline_identity(),
        options={"groupby": {"by": ["time_period"], "op": "sum"}},
    )

    assert minted.status_code == 200, minted.text
    rows = _csv_rows(artifacts, minted.json())
    assert sorted((row["time_period"], float(row["value"])) for row in rows) == [
        ("2014", 100.0),
        ("2015", 100.0),
        ("2016", 100.0),
        ("2017", 100.0),
        ("2018", 90.0),
        ("2019", 90.0),
        ("2020", 90.0),
    ]


def _time_sum_description(identity: dict, populated: download._Populated) -> dict:
    """The description record of the version a sum over time of `identity` mints over the
    rows `populated` holds."""
    store = FakeVersionRecordDatasetStore()
    registry = FakeDatasetStore()
    client = make_client(
        registry=LiveSpecRegistry(store=registry),
        spec_reader=LiveSpecReader(store=registry),
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        graph=FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}),
        sdmx=SdmxClient(
            base_url=definition_fixture._BASE_URL,
            transport=httpx.MockTransport(lambda request: _sdmx_response(populated, request)),
        ),
        artifact_store=_RenderableArtifactStore(inventory=LiveArtifactInventory(store=store)),
        version_writer=LiveVersionRecordWriter(store=store),
        head_writer=_FakeHeadStore(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=download._coverage(populated),
        description_store=LiveDescriptionStore(store=store),
    )
    minted = _mint(
        client, identity=identity, options={"groupby": {"by": ["time_period"], "op": "sum"}}
    )
    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    described = client.get(
        f"/api/datasets/{manifest['definition']['spec_id']}/{manifest['content_version']}"
        "/description"
    )
    assert described.status_code == 200, described.text
    return described.json()


def test_a_headline_time_sum_records_no_sum_and_a_stacked_one_records_its_sum():
    """The headline's splice adds no two values, so its version records no `sum_variables`
    step; the CRS inclusive composite's sum adds its components and records one."""
    spliced = _time_sum_description(
        coverage_fixtures._headline_identity(), coverage_fixtures._spliced_headline()
    )
    stacked = _time_sum_description(_identity(), download._stacked_crs())

    assert [step["op"] for step in spliced["steps"]] == []
    assert [step["op"] for step in stacked["steps"]] == ["sum_variables"]
