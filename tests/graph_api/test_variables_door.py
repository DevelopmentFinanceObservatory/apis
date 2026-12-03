"""`GET /api/graph/variables` over the origin catalogue sample build and the coverage fixture:
a paged walk of the whole list, each filter, the total against the catalogue counts, the cursor's
binding to the filters, the gaps and the refusals."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_platform.app import Surface, create_app
from dfo_platform.doors import combine_classifiers, flatten
from entity_resolution.shared import SharedResolver
from graph_api.codes import GRAPH_CODE_CATALOGUE
from graph_api.deps import GRAPH_DEPS_SLOT, DcpReadExecutor, GraphDeps, new_check_executor
from graph_api.doors import members, variables
from graph_api.doors.schema import new_schema_cache
from graph_api.doors.sources import new_provenance_doc_cache
from graph_api.doors.variables import build_variables_door
from graph_api.version import GRAPH_CAPABILITY_VERSION
from graph_generation import UNKNOWN_GENERATION
from origin_catalogue import Catalogue, CatalogueSnapshot, bound_catalogue
from origin_catalogue.catalogue import UnTables
from search.catalogue.counts import catalogue_counts
from series_coverage.index import CoverageIndex
from series_coverage.schema import CoverageManifest
from series_coverage.shared import CoverageSnapshot
from tests.datasets_api._release_doubles import bound_index
from tests.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.origin_catalogue.support import (
    CRS,
    CRS_VARIABLE,
    EUROSTAT_GDP,
    GDP,
    POPULATION,
    UN_VARIABLE,
    UN_VARIABLE_FEMALE,
    WDI,
    WDI_DATASET,
    sample_un_mirror,
)
from tests.search_catalogue.support import origin_snapshot
from tests.series_coverage.support import V1, V2, V3, V5, build_test_index
from tests.series_coverage.test_served_variables import _ledger_catalogue, _ledger_code_index

from .conftest import FakeGraphNodeReader, make_resolver

_COVERED = sorted((V1, V2, V3, V5))


@dataclass
class _StaticCoverage:
    """Serves `index` as the coverage of one build, as `ReleaseCoverage` serves the bound
    release's."""

    index: CoverageIndex
    build_id: str = "coverage-0"

    def current(self) -> CoverageIndex:
        return self.index

    @property
    def stamp(self) -> str:
        return self.build_id

    @property
    def manifest(self) -> CoverageManifest:
        return self.snapshot().manifest

    def snapshot(self) -> CoverageSnapshot:
        manifest = CoverageManifest(
            stamp=self.build_id,
            build_id=self.build_id,
            built_at="2026-09-30T00:00:00Z",
            horizon=self.index.horizon,
        )
        return CoverageSnapshot(index=self.index, manifest=manifest, stamp=self.build_id)


def _app(
    shared: SharedResolver, catalogue: Catalogue, coverage: CoverageIndex | None = None
) -> FastAPI:
    graph = FakeGraphNodeReader()
    doors = (build_variables_door(),)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with DcpReadExecutor(max_workers=1, thread_name_prefix="test-dcp") as dcp:
            GRAPH_DEPS_SLOT.set(
                app,
                GraphDeps(
                    graph=graph,
                    resolver=make_resolver(shared, graph=graph),
                    dcp_executor=dcp,
                    generation=UNKNOWN_GENERATION,
                    provenance_docs=new_provenance_doc_cache(
                        executor=dcp, generation=UNKNOWN_GENERATION
                    ),
                    coverage=_StaticCoverage(coverage or build_test_index()),
                    schema=new_schema_cache(entries=2, executor=dcp, generation=UNKNOWN_GENERATION),
                    dataset_usage=new_schema_cache(
                        entries=1, executor=dcp, generation=UNKNOWN_GENERATION
                    ),
                    origin_usage=new_schema_cache(
                        entries=2, executor=dcp, generation=UNKNOWN_GENERATION
                    ),
                    check_executor=new_check_executor(),
                ),
            )
            yield

    return create_app(
        [
            Surface(
                name="graph",
                prefix="/api/graph",
                router=flatten(doors),
                capability_version=GRAPH_CAPABILITY_VERSION,
                codes=GRAPH_CODE_CATALOGUE,
                classify=combine_classifiers(*(door.classify for door in doors)),
                exception_types=tuple(t for door in doors for t in door.exception_types),
                exception_exemplars=tuple(e for door in doors for e in door.exception_exemplars),
                lifespan=lifespan,
                request_scope=lambda: bound_catalogue(catalogue),
            )
        ]
    )


@pytest.fixture(autouse=True)
def _fresh_caches() -> Iterator[None]:
    """The door keeps its rows, and the members door its lists, per build id, which every
    sample shares."""
    variables._LATEST.clear()
    members._catalogue_lists.cache_clear()
    yield
    variables._LATEST.clear()
    members._catalogue_lists.cache_clear()


@pytest.fixture
def snapshot(tmp_path: Path) -> CatalogueSnapshot:
    return replace(origin_snapshot(tmp_path), un=UnTables(mirror=sample_un_mirror()))


@pytest.fixture
def serve(shared_resolver: SharedResolver) -> Callable[..., TestClient]:
    def serve(catalogue: Catalogue, coverage: CoverageIndex | None = None) -> TestClient:
        return TestClient(_app(shared_resolver, catalogue, coverage), raise_server_exceptions=False)

    return serve


@pytest.fixture
def client(serve, snapshot) -> Iterator[TestClient]:
    with serve(snapshot) as client:
        yield client


def _get(client: TestClient, **params: str | int) -> Any:
    return client.get("/api/graph/variables", params=params)


def _page(client: TestClient, **params: str | int) -> dict[str, Any]:
    response = _get(client, **params)
    assert response.status_code == 200, response.text
    return response.json()


def _walk(client: TestClient, **params: str | int) -> tuple[list[str], list[dict[str, Any]]]:
    page = _page(client, **params)
    pages = [page]
    while page["next_cursor"] is not None:
        page = _page(client, **{**params, "cursor": page["next_cursor"]})
        pages.append(page)
    return [item["ref"] for page in pages for item in page["items"]], pages


def _assert_refused(response: Any, status: int, code: str, pointer: str | None) -> None:
    assert response.status_code == status, response.text
    assert response.json()["code"] == code
    assert response.json().get("pointer") == pointer


def test_a_paged_walk_holds_the_whole_list_once_in_dcid_order(client):
    whole = _page(client)
    refs, pages = _walk(client, limit=2)

    assert refs == [item["ref"] for item in whole["items"]]
    assert refs == sorted(set(refs))
    assert len(pages) == (len(refs) + 1) // 2
    assert [page["complete"] for page in pages] == [False] * (len(pages) - 1) + [True]
    assert {page["total"] for page in pages} == {len(refs)}


def test_each_item_carries_its_label_origins_and_datasets(client):
    items = {item["ref"]: item for item in _page(client)["items"]}

    assert items[GDP] == {
        "ref": GDP,
        "label": "Gross domestic product",
        "origins": ["data_commons"],
        "datasets": [EUROSTAT_GDP, WDI_DATASET],
    }
    assert items[POPULATION]["origins"] == ["dfo", "data_commons"]
    assert items[UN_VARIABLE]["label"] == "Under-five mortality rate"


@pytest.mark.parametrize("un_system_enabled", [True, False], ids=["un-on", "un-off"])
def test_the_unfiltered_total_is_the_catalogue_s_indicators(serve, snapshot, un_system_enabled):
    catalogue = replace(snapshot, un_system_enabled=un_system_enabled)
    coverage = build_test_index()
    counts = catalogue_counts(
        catalogue=catalogue, coverage=coverage, datasets=set(), parties={}
    ).counts

    with serve(catalogue, coverage) as client:
        totals = {
            origin: _page(client, origin=origin, limit=1)["total"]
            for origin in ("dfo", "data_commons")
        }
        page = _page(client, limit=1)

    assert page["total"] == counts.indicators
    assert totals == {
        "dfo": counts.by_origin.dfo.indicators,
        "data_commons": counts.by_origin.data_commons.indicators,
    }


@pytest.mark.parametrize(
    ("params", "refs"),
    [
        pytest.param({"origin": "un"}, [UN_VARIABLE, UN_VARIABLE_FEMALE], id="origin"),
        pytest.param({"dataset": WDI_DATASET}, [GDP, POPULATION], id="dataset"),
        pytest.param({"dataset": CRS}, _COVERED, id="dataset-of-coverage"),
        pytest.param({"dataset": WDI_DATASET, "origin": "dfo"}, [POPULATION], id="combined"),
        pytest.param({"origin": "dfo"}, sorted((CRS_VARIABLE, POPULATION, *_COVERED)), id="dfo"),
    ],
)
def test_a_filter_keeps_its_variables(client, params, refs):
    walked, pages = _walk(client, limit=1, **params)

    assert walked == refs
    assert pages[-1]["complete"] is True
    assert pages[-1]["total"] == len(refs)


def test_a_source_keeps_the_variables_of_its_datasets(client, snapshot):
    source = snapshot.provenance(WDI)
    assert source is not None

    walked, _ = _walk(client, source=source.source.ref)

    assert GDP in walked
    assert POPULATION in walked
    assert UN_VARIABLE not in walked


def test_a_cursor_reused_under_other_filters_is_refused(client):
    page = _page(client, origin="dfo", limit=1)

    response = _get(client, origin="data_commons", limit=1, cursor=page["next_cursor"])

    _assert_refused(response, 400, "request_invalid", "/cursor")


@pytest.mark.parametrize(
    ("params", "status", "code", "pointer"),
    [
        pytest.param({"origin": "base"}, 400, "request_invalid", "/origin", id="origin"),
        pytest.param({"limit": 0}, 400, "request_invalid", "/limit", id="limit-0"),
        pytest.param({"limit": 5001}, 400, "request_invalid", "/limit", id="limit-past-max"),
        pytest.param({"source": "dc/s/Nothing"}, 404, "node_not_held", "/source", id="source"),
        pytest.param({"dataset": "dc/d/Nothing"}, 404, "node_not_held", "/dataset", id="dataset"),
        pytest.param({"cursor": "not-a-cursor"}, 400, "request_invalid", "/cursor", id="cursor"),
    ],
)
def test_a_request_the_list_cannot_take_is_refused_at_its_member(
    client, params, status, code, pointer
):
    _assert_refused(_get(client, **params), status, code, pointer)


def test_a_member_provenance_is_refused_naming_its_dataset(client):
    response = _get(client, dataset=WDI)

    _assert_refused(response, 400, "request_invalid", "/dataset")
    assert WDI_DATASET in response.json()["detail"]


def test_a_catalogue_holding_no_tables_is_refused_as_not_served(serve):
    with serve(FakeCatalogue()) as client:
        response = _get(client)

    _assert_refused(response, 404, "not_found", None)
    assert response.json()["cause"]["code"] == "origin_not_served"


def test_the_un_origin_off_answers_a_partial_list(serve, snapshot):
    with serve(replace(snapshot, un_system_enabled=False)) as client:
        page = _page(client, origin="un")

    assert page["items"] == []
    assert page["complete"] is False
    assert page["total"] is None
    assert page["gaps"] == ["origin_not_served"]


@pytest.mark.parametrize(
    ("params", "gaps"),
    [
        # The CRS variable and the coverage variables have no table naming them.
        pytest.param({}, ["labels_not_held"], id="unlabelled"),
        # A held variable with no name is no gap.
        pytest.param({"dataset": WDI_DATASET}, [], id="labelled"),
    ],
)
def test_a_list_holding_a_variable_no_table_names_carries_a_gap(client, params, gaps):
    page = _page(client, **params)

    assert page["gaps"] == gaps
    assert page["complete"] is True


def test_a_page_is_public_with_an_etag_and_names_its_builds(client):
    response = _get(client)

    assert response.headers["cache-control"] == "public, max-age=300"
    assert "etag" in response.headers
    assert set(response.json()["built_from"]) == {
        "origin_catalogue",
        "coverage_index",
        "code_index",
    }


def test_each_dataset_lists_what_the_members_route_lists_for_it(serve, tmp_path):
    index = _ledger_code_index()
    catalogue = _ledger_catalogue(tmp_path, index)
    with bound_catalogue(catalogue):
        datasets = {
            *members._catalogue_lists(catalogue.build_id).provenances_by_dataset,
            *(d for d in index.variables_by_provenance if catalogue.provenance(d) is None),
        }
        listed = {dataset: members._variables(dataset, index).rows for dataset in datasets}
    assert any(listed.values())

    with bound_index(index), serve(catalogue) as client:
        walked = {dataset: set(_walk(client, dataset=dataset)[0]) for dataset in datasets}

    assert {d: set(v) - walked[d] for d, v in listed.items() if set(v) - walked[d]} == {}


def test_the_rows_are_built_once_per_key(client, monkeypatch):
    built: list[int] = []
    build = variables._build

    def counted(*args: Any) -> Any:
        built.append(1)
        return build(*args)

    monkeypatch.setattr(variables, "_build", counted)
    _walk(client, limit=3)
    _page(client, origin="dfo")

    assert len(built) == 1
