"""One process issues identity version 1 on `/api` and version 2 on `/v2`, with
`DFO_V2_IDENTITY` on. The requests run where no version is stated, so each surface states its
own (`dfo_apis.stores.specs.issued`)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.stores.specs.issued import (
    IdentityVersion,
    admitting,
)
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from search.engine.app import create_app
from search.engine.core import ResolveRecord, resolve_events
from search.engine.deps import SEARCH_DEPS_SLOT, SearchDepsCell
from search.engine.response_cache_memo import PartMemo
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    member_walk_reader,
    offline_events,
    offline_resolve,
)
from tests.apis.search.test_dataset_resubmit import gender_entry
from tests.apis.search.test_response_cache_flow import _new_cache
from tests.apis.v2.answer.offline import offline_app
from tests.apis.v2.answer.recorded_questions import QuestionLLM
from tests.fixtures import FakeGraph
from tests.version_2 import version_2, with_no_admission_policy

_QUESTION = "fertility rate in Kenya"
_FERTILITY = "FertilityRate_Person_Female"
_KENYA = "country/KEN"
_SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")
_EVENTS = {"accept": "text/event-stream"}


@pytest.fixture(autouse=True)
def _version_2() -> Generator[None]:
    with version_2():
        yield


def api_client(cell: SearchDepsCell) -> TestClient:
    api = create_app()
    SEARCH_DEPS_SLOT.set(api, cell.get())
    return TestClient(api)


@contextmanager
def _surfaces() -> Generator[tuple[Callable[[bool], str], Callable[[bool], str], SearchDepsCell]]:
    """`/api` and `/v2` over one set of Search dependencies, with one response cache and one part
    memo. Each surface is a function that asks `_QUESTION`, streamed or not, and returns the
    answer's text."""
    cell = SearchDepsCell()
    with offline_app(cell=cell, response_cache=_new_cache(), part_memo=PartMemo()) as v2:
        api = api_client(cell)

        def ask(client: TestClient, path: str, body: Mapping[str, object], streamed: bool) -> str:
            answer = client.post(path, json=body, headers=_EVENTS if streamed else {})
            assert answer.status_code == 200, answer.text
            assert "event: error" not in answer.text
            return answer.text

        with TestClient(v2) as v2_client:
            yield (
                lambda streamed: ask(
                    api,
                    "/api/search/resolve",
                    {"input": {"kind": "raw_text", "query": _QUESTION}},
                    streamed,
                ),
                lambda streamed: ask(
                    v2_client, "/v2/search/resolve", {"question": _QUESTION}, streamed
                ),
                cell,
            )


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("first", ["api", "v2"])
def test_each_surface_issues_its_own_version_from_warm_caches(first: str, streamed: bool) -> None:
    """Each surface names the ids it names alone, whichever was asked first, and none of the
    other's, from a cold cache and from a warm one."""

    def alone(surface: int) -> set[str]:
        with _surfaces() as asked:
            return set(_SPEC_ID.findall(asked[surface](streamed)))

    def both() -> tuple[list[tuple[int, set[str]]], int]:
        order = [0, 1] if first == "api" else [1, 0]
        with _surfaces() as asked:
            found = [(n, set(_SPEC_ID.findall(asked[n](streamed)))) for n in order * 2]
            cache = asked[2].get().response_cache
            assert cache is not None
            return found, cache.stats().hits

    ids = [with_no_admission_policy(lambda n=n: alone(n)) for n in (0, 1)]
    found, hits = with_no_admission_policy(both)

    assert ids[0] and ids[1]
    assert ids[0].isdisjoint(ids[1])
    assert found == [(n, ids[n]) for n, _ in found]
    assert hits >= 2


def test_a_cached_answer_and_a_kept_part_serve_the_version_they_were_issued_at_alone() -> None:
    """`/v2` runs the engine with more settings than the version, and they key its entries apart
    too. Here the version is the one thing that differs."""
    cache, memo, graph = _new_cache(), PartMemo(), FakeGraph()
    walk = member_walk_reader(graph)
    with admitting("spec1"):
        given = offline_resolve(make_request(_QUESTION)).parts[0].spec.definition.identity
    again = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[ResubmitIdentityEntry(variable_text="fertility", identity=given)]
        )
    )
    records: list[ResolveRecord] = []

    def versions(version: IdentityVersion) -> list[object]:
        asked = offline_events(
            make_request(_QUESTION),
            identity_version=version,
            graph=graph,
            llm=QuestionLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=walk,
            response_cache=cache,
        )
        (answer,) = [event.response for event in asked if hasattr(event, "response")]
        records.append(ResolveRecord())
        kept = offline_resolve(again, identity_version=version, part_memo=memo, record=records[-1])
        return [
            response.parts[0].spec.definition.identity.identity_version
            for response in (answer, kept)
        ]

    for version in ("spec1", 2, "spec1", 2):
        with admitting(version):
            assert versions(version) == [version, version]
    assert cache.stats().hits == 2
    assert [record.memo_hits for record in records] == [0, 0, 1, 1]


def test_work_that_states_no_version_fails() -> None:
    with pytest.raises(TypeError, match="identity_version"):
        resolve_events(make_request(_QUESTION))  # type: ignore[call-arg]


def test_an_unknown_version_fails_before_the_search_starts() -> None:
    async def run() -> None:
        events = resolve_events(make_request(_QUESTION), identity_version=3)  # type: ignore[arg-type]
        await anext(events)

    with pytest.raises(ValueError, match="unsupported identity version"):
        asyncio.run(run())


def test_a_definition_api_search_gives_out_builds_on_api_datasets() -> None:
    facet = Facet(
        facet_id="facet1",
        provenance_id="WDI",
        measurement_method="NotApplicable",
        unit="NotApplicable",
        obs_count=1,
        earliest_date="2015",
        latest_date="2015",
    )
    arcs = {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("fertilityRate",),
        "statType": ("measuredValue",),
        "constraintProperties": ("gender",),
        "gender": ("Female",),
    }
    rows = (
        "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,observationAbout,unit,measurementMethod,"
        "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
        f"dataflow,DC:DF_OBS(1.0.0),I,{_FERTILITY},{_KENYA},NotApplicable,NotApplicable,"
        "NotApplicable,WDI,2015,3.5,,facet1\r\n"
    )
    store = FakeDatasetStore()
    datasets = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=FakeMintGraphReader(
            arcs={_FERTILITY: arcs},
            facets={(_FERTILITY, _KENYA): [facet]},
            labels={"WDI": "World Development Indicators", _KENYA: "Kenya"},
        ),
        sdmx=SdmxClient(
            base_url="https://datacommons.one.org/core/api",
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    text=rows,
                    headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
                )
            ),
        ),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=FakeCoverageService(
            build_coverage_index(
                [(_FERTILITY, "facet1", ABSENT_ENTITY, _KENYA, [2015])],
                role_names={_FERTILITY: RoleNames(donor=None, recipient="observationAbout")},
                facet_metadata={
                    "facet1": FacetMetadata(
                        provenance_id="WDI",
                        measurement_method="NotApplicable",
                        unit="NotApplicable",
                    )
                },
            )
        ),
    )

    def journey() -> tuple[dict, httpx.Response]:
        with offline_app(cell=(cell := SearchDepsCell())):
            answer = api_client(cell).post(
                "/api/search/resolve", json={"input": {"kind": "raw_text", "query": _QUESTION}}
            )
        definition = answer.json()["parts"][0]["spec"]["definition"]
        source = {"kind": "spec_id", "spec_id": definition["spec_id"], "definition": definition}
        return definition, datasets.post(
            "/api/datasets",
            json={"schema_version": 1, "input": source, "options": {"bundle": False}},
        )

    definition, built = with_no_admission_policy(journey)

    assert definition["identity"]["identity_version"] == "spec1"
    assert built.status_code == 200, built.text
    assert built.json()["definition"]["spec_id"] == definition["spec_id"]


def test_the_api_document_names_nothing_of_version_2() -> None:
    """FastAPI lists every model a field's annotation holds, whatever schema the field gives."""
    schemas = create_app().openapi()["components"]["schemas"]

    assert "IdentityBindingUnbound" in schemas
    assert "IdentityBindingAbsent" not in schemas
    assert not {"family", "party_totals"} & schemas["BaseIdentity"]["properties"].keys()


@pytest.mark.parametrize(
    ("change", "status", "code", "pointer"),
    [
        pytest.param(
            {"identity_version": 2},
            422,
            "unsupported_schema_version",
            "/identity/identity_version",
            id="version-2",
        ),
        pytest.param(
            {"family": "@Person"}, 400, "request_invalid", "/identity/family", id="family"
        ),
        pytest.param(
            {"party_totals": "kept"},
            400,
            "request_invalid",
            "/identity/party_totals",
            id="party-totals",
        ),
        pytest.param(
            {"slots": [{"property": "gender", "binding": {"state": "absent"}}]},
            400,
            "request_invalid",
            "/identity/slots/0/binding",
            id="absent-slot",
        ),
    ],
)
def test_api_refuses_what_only_version_2_holds(
    change: dict, status: int, code: str, pointer: str
) -> None:
    with admitting("spec1"):
        identity = gender_entry("Female", "Count_Person_Female", window=None).identity
    posted = identity.model_dump(mode="json", exclude_none=True) | change

    def post() -> httpx.Response:
        with offline_app(cell=(cell := SearchDepsCell())):
            return api_client(cell).post(
                "/api/search/resolve",
                json={
                    "input": {
                        "kind": "dataset_resubmit",
                        "entries": [
                            {"entry_kind": "identity", "variable_text": "women", "identity": posted}
                        ],
                    }
                },
            )

    answer = with_no_admission_policy(post)

    assert answer.status_code == status, answer.text
    problem = answer.json()
    assert (problem["code"], problem["pointer"]) == (code, f"/input/entries/0{pointer}")
